# %% [markdown]
# ---
# # Part 9: Analysis
# Everything here reads only saved files (`replays/`, `calibration/`), so it runs at any time, even mid-phase, and with the
# `analysis` preset on a machine without a GPU. Results come from this run folder; set `ANALYZE_RUN_DIR` to analyse another.
#
# ### 9.1 Validity checks (read before any latency)
# Every request completed with exactly 16 tokens; zero CPU/disk reloads; GPU never above `max_loras`; LRU and Freq-retain made zero
# prefetches; every prefetch classified useful or wasted; identical traces across policies in each cell; every cell has an LRU
# baseline; every configuration's forced-eviction diagnostic passed and its knee is inside the probed range; no failed replays left;
# every replay moved to `replays_quarantine/` (by `quarantine_replay`, section 8.2) was rerun.
#
# `slow_loads.csv` lists every kept replay with an adapter load over 100 ms (a load normally costs 4 to 23 ms). Such loads come
# from the machine (WSL2), not the policy. They stay in the data unless a replay was quarantined, and the table shows which
# policies they hit.

# %%
CAL = load_calibrations()
RUNS = build_aggregates()
HAVE = len(RUNS) > 0
if HAVE:
    RUNS['policy_label'] = np.where((RUNS.policy == 'LRU') & (RUNS.repeat > 0), 'LRU (A/A)', RUNS.policy)
PHASES_PRESENT = sorted(RUNS.phase.unique()) if HAVE else []


def first_phase(*names):
    return next((p for p in names if p in PHASES_PRESENT), None)


REGIME_PHASE = first_phase('phase2', 'smoke')
TARGET_PHASE = first_phase('phase3', 'smoke')
SLO_PHASE = first_phase('phase4', 'smoke')
SWEEP_PHASE = first_phase('phase5')
SLOW_LOAD_MS = 100.0


def quarantined_replays():
    """One row per replay in replays_quarantine/, with its group, the reason logged there and whether it was rerun."""
    rows = []
    for f in sorted(QUARANTINE_DIR.rglob('summary.json')) if QUARANTINE_DIR.exists() else []:
        group = f.relative_to(QUARANTINE_DIR).parts[0]
        readme = QUARANTINE_DIR / group / 'README.txt'
        s = json.loads(f.read_text())
        rows.append({'group': group, 'replay_id': s['replay_id'], 'policy': s['policy'],
                     'load_delay_ms_per_req': s['load_delay_ms_per_req'], 'rerun_done': is_done(s['replay_id']),
                     'reason': readme.read_text().strip().replace('\n', ' ') if readme.exists() else ''})
    return pd.DataFrame(rows)


def slow_load_replays(threshold_ms=SLOW_LOAD_MS):
    """Every kept replay with at least one adapter load (host time) over threshold_ms."""
    rows = []
    for rid in done_replay_ids():
        a = replay_csv(rid, 'activations')
        if a is None:
            continue
        ms = a.host_ms
        if (ms > threshold_ms).any():
            rows.append({'replay_id': rid, 'phase': rid.split('/')[0], 'policy': rid.split('/')[-2],
                         'loads': len(ms), 'slow_loads': int((ms > threshold_ms).sum()), 'max_load_ms': round(float(ms.max()), 1)})
    return pd.DataFrame(rows, columns=['replay_id', 'phase', 'policy', 'loads', 'slow_loads', 'max_load_ms'])


QUAR = quarantined_replays()
SLOW = slow_load_replays()
atomic_to_csv(SLOW.sort_values(['phase', 'replay_id']), RUN_DIR / 'slow_loads.csv')
CHECKS = validity_checks(RUNS)
if len(QUAR):
    CHECKS = pd.concat([CHECKS, pd.DataFrame([{
        'check': 'every quarantined replay was rerun', 'passed': bool(QUAR.rerun_done.all()),
        'detail': ', '.join(QUAR[~QUAR.rerun_done].replay_id)}])], ignore_index=True)
atomic_to_csv(CHECKS, RUN_DIR / 'validity_checks.csv')
print(f'{len(SLOW)} kept replays have a load over {SLOW_LOAD_MS:g} ms; {len(QUAR)} replays are quarantined.')
if len(SLOW):
    display(SLOW.groupby('policy').agg(replays=('replay_id', 'size'), slow_loads=('slow_loads', 'sum'),
                                       max_load_ms=('max_load_ms', 'max')).sort_values('replays', ascending=False))
print(f'{len(RUNS)} completed replays in phases {PHASES_PRESENT}; {len(CAL)} calibrated configurations.')
display(CHECKS)
if len(CHECKS) and not CHECKS.passed.all():
    print('A CHECK FAILED. Investigate before using any number below.')

# %% [markdown]
# ### 9.2 Noise floor (A/A repeats) and the decision rule
# From the A/A runs: the distribution of |Δ| between repeated LRU replays of the same cell, per metric and **per configuration**.
# **Decision rule:** a policy beats (or loses to) LRU in a cell only if the mean paired Δ across seeds exceeds that configuration's
# A/A 95th percentile **and** its 95% CI excludes 0. Otherwise: "no detectable difference".

# %%
try:
    from scipy import stats as sstats
except ImportError:
    sstats = None


def mean_ci(x):
    x = np.asarray(x, float)
    x = x[~np.isnan(x)]
    if len(x) < 2:
        return (x.mean() if len(x) else np.nan), np.nan
    t = sstats.t.ppf(0.975, len(x) - 1) if sstats else 1.96
    return x.mean(), t * x.std(ddof=1) / np.sqrt(len(x))


def sign_test(k, n):
    if n == 0:
        return np.nan
    tail = sum(math.comb(n, i) for i in range(0, min(k, n - k) + 1)) / 2 ** n
    return min(1.0, 2 * tail)


NOISE = noise_floor(RUNS) if HAVE else pd.DataFrame()
VERDICT_METRICS = ['load_delay_ms_per_req', 'ttft_mean_ms', 'ttft_p95_ms', 'demand_per100', 'e2e_mean_ms']


def verdict_table(runs):
    pr = paired_deltas(runs)
    pr = pr[pr.kind != 'slo'] if 'kind' in pr else pr
    rows = []
    for key, g in pr.groupby(['phase', 'config', 'scenario', 'policy_label']):
        row = dict(zip(['phase', 'config', 'scenario', 'policy'], key), seeds=g.seed.nunique())
        for m in VERDICT_METRICS:
            mean, ci = mean_ci(g['d_' + m])
            floor = NOISE.loc[key[1], m] if key[1] in NOISE.index else np.nan
            row[f'd_{m}'], row[f'ci_{m}'], row[f'floor_{m}'] = mean, ci, floor
            if floor != floor:
                v = 'no noise floor'
            elif ci != ci:
                v = 'too few seeds'
            elif mean < -floor and mean + ci < 0:
                v = 'better'
            elif mean > floor and mean - ci > 0:
                v = 'worse'
            else:
                v = 'no detectable difference'
            row[f'verdict_{m}'] = v
        rows.append(row)
    return pd.DataFrame(rows)


if len(NOISE):
    atomic_to_csv(NOISE.reset_index(), RUN_DIR / 'noise_floor.csv')
    print('A/A noise floor (95th percentile of |Δ| between repeated LRU replays), per configuration:')
    display(NOISE.round(2))
VERDICTS = verdict_table(RUNS) if HAVE else pd.DataFrame()
if len(VERDICTS):
    atomic_to_csv(VERDICTS, RUN_DIR / 'paired_cells.csv')
    display(VERDICTS[['phase', 'config', 'scenario', 'policy', 'seeds', 'd_load_delay_ms_per_req', 'ci_load_delay_ms_per_req',
                      'floor_load_delay_ms_per_req', 'verdict_load_delay_ms_per_req', 'd_ttft_mean_ms',
                      'verdict_ttft_mean_ms']].round(2))

# %% [markdown]
# ### 9.3 Regime map (RQ0, Figure F2)
# Heatmaps over (adapter class × library size) from Phase 2: the oracle's headroom (median gain vs LRU in load delay and in mean
# TTFT), the share EWMA+admission captures, and load ÷ step in each cell. Cells whose oracle gain is not above the
# configuration's A/A floor are greyed out.

# %%
def plot_regime_map(table, phase):
    lib_sizes = sorted(table.lib.unique())
    classes = [c for c in CLASSES if c in set(table.cls)]
    panels = [('oracle_gain_ms', 'Oracle headroom: load delay (ms/req)'), ('oracle_gain_ttft_ms', 'Oracle gain: mean TTFT (ms)'),
              ('captured_share', 'Share captured by EWMA+admission')]
    fig, axes = plt.subplots(1, 3, figsize=(15, 1.3 * len(classes) + 2.2))
    for ax, (col, title) in zip(axes, panels):
        mat = table.pivot_table(index='cls', columns='lib', values=col).reindex(index=classes, columns=lib_sizes)
        ok = table.pivot_table(index='cls', columns='lib', values='oracle_above_noise').reindex(index=classes, columns=lib_sizes)
        vals = mat.values.astype(float)
        im = ax.imshow(np.where(ok.values == 1, vals, np.nan), cmap='Blues' if col != 'captured_share' else 'Greens',
                       aspect='auto', vmin=0 if col == 'captured_share' else None, vmax=1 if col == 'captured_share' else None)
        ax.imshow(np.where(ok.values == 1, np.nan, 1.0), cmap='Greys', vmin=0, vmax=3, aspect='auto')
        ax.set_xticks(range(len(lib_sizes)), [f'{n} adapters' for n in lib_sizes])
        ax.set_yticks(range(len(classes)), [f"{c} ({expected_payload_bytes(c) / 1e6:.0f} MB)" for c in classes])
        ax.grid(False)
        for (i, j), v in np.ndenumerate(vals):
            cid = config_id(classes[i], lib_sizes[j])
            r = table[table.config == cid]
            extra = (f"\nfloor {r.aa_p95_load_delay_ms.iloc[0]:.1f}\nload/step {r.load_over_step.iloc[0]:.0%}"
                     if len(r) and col == 'oracle_gain_ms' else '')
            ax.text(j, i, ('n/a' if v != v else (f'{v:.0%}' if col == 'captured_share' else f'{v:+.1f}')) + extra,
                    ha='center', va='center', fontsize=7.5)
        ax.set_title(title, fontsize=9.5)
        fig.colorbar(im, ax=ax, shrink=0.75)
    best = table.sort_values('oracle_gain_ms', ascending=False).iloc[0]
    fig.suptitle(f'F2 regime map ({phase}): oracle headroom is largest in {best.config} '
                 f'({best.oracle_gain_ms:+.1f} ms/req vs A/A floor {best.aa_p95_load_delay_ms:.1f}); grey = not above noise',
                 fontsize=10)
    fig.tight_layout()
    savefig(fig, 'F2_regime_map')


REGIME = pd.DataFrame()
if REGIME_PHASE:
    REGIME = regime_table(RUNS[RUNS.phase == REGIME_PHASE])
if len(REGIME):
    atomic_to_csv(REGIME, RUN_DIR / 'regime_table.csv')
    display(REGIME.round(3))
    plot_regime_map(REGIME, REGIME_PHASE)
    print('Target regime:', RUN_META.get('target_regime'), '| override:', TARGET_OVERRIDE)
else:
    placeholder_figure('F2_regime_map', 'F2 regime map', 'No Phase 2 (or smoke) replays with A/A repeats yet.')

# %% [markdown]
# ### 9.4 Metrics (proposal §4.5 plus the new headline), Figures F4–F6
# | Metric | Definition | Role |
# |---|---|---|
# | Capacity at SLO | highest rate with p95 TTFT ≤ 2 × unloaded (9.8, F3) | headline |
# | Load delay per request | Σ(activation ms × requests in flight) ÷ requests | headline |
# | Demand loads / 100 requests | activations inside a step (miss rate) | headline |
# | Mean, p95 TTFT | from scheduled arrival, with seeds' CI and the noise band; p99 indicative only | primary |
# | Useful prefetch rate | prefetches used before eviction ÷ prefetches | proposal |
# | Wasted transfer MB | bytes of prefetches never used | proposal |
# | Prefetch-induced loads | demand load within H of a prefetch evicting that adapter | proposal |
# | Evictions, hit at arrival, end-to-end latency | totals / rates | secondary |

# %%
METRIC_COLS = ['ttft_mean_ms', 'ttft_p95_ms', 'ttft_p99_ms', 'e2e_mean_ms', 'load_delay_ms_per_req', 'demand_per100',
               'induced_per100', 'prefetch_per100', 'useful_prefetch_rate', 'wasted_MB', 'prefetch_MB', 'evictions',
               'hit_at_arrival', 'tick_ms_median']
if HAVE:
    MET = RUNS.groupby(['phase', 'config', 'scenario', 'policy_label'])[METRIC_COLS].mean()
    atomic_to_csv(MET.reset_index(), RUN_DIR / 'metrics_by_cell.csv')
    display(MET.round(2).head(60))


def scen_order(names):
    known = ALL_SCENARIOS + SWEEP_SCENARIOS
    return sorted(names, key=lambda s: (known.index(s) if s in known else 99, s))


def pol_order(names):
    pref = ['LRU', 'LRU (A/A)', 'Freq-retain'] + ALL_POLICIES
    return sorted(set(names), key=lambda p: pref.index(p) if p in pref else 99)


def grouped_bars(ax, sub, metric, scen, pols, err=None, hatch_metric=None):
    width = 0.84 / len(pols)
    for i, pol in enumerate(pols):
        g = sub[sub.policy_label == pol].groupby('scenario')[metric]
        m = g.mean().reindex(scen)
        x = np.arange(len(scen)) + (i - (len(pols) - 1) / 2) * width
        yerr = None
        if err == 'minmax' and sub.seed.nunique() > 1:
            yerr = [m - g.min().reindex(scen), g.max().reindex(scen) - m]
        ax.bar(x, m, width, color=policy_color(pol), label=pol, yerr=yerr, capsize=2, error_kw={'lw': 0.7})
        if hatch_metric:
            ax.bar(x, sub[sub.policy_label == pol].groupby('scenario')[hatch_metric].mean().reindex(scen), width,
                   fill=False, hatch='////', edgecolor='black', lw=0)
    ax.set_xticks(np.arange(len(scen)), scen, rotation=20, ha='right')


TGT = RUNS[(RUNS.phase == TARGET_PHASE) & (RUNS.kind != 'slo')] if TARGET_PHASE else pd.DataFrame()
if len(TGT):
    scen = scen_order(TGT.scenario.unique())
    pols = [p for p in pol_order(TGT.policy_label.unique()) if p != 'LRU (A/A)']
    cid = TGT.config.iloc[0]
    # F4: where the latency comes from
    fig, axes = plt.subplots(1, 2, figsize=(15, 4.3))
    grouped_bars(axes[0], TGT, 'demand_per100', scen, pols, hatch_metric='induced_per100')
    grouped_bars(axes[1], TGT, 'load_delay_ms_per_req', scen, pols, err='minmax')
    axes[0].set_ylabel('demand loads / 100 requests (hatched = prefetch-induced)')
    axes[1].set_ylabel('load delay per request (ms)')
    axes[0].legend(frameon=False, fontsize=7, ncol=2)
    lru_ld = TGT[TGT.policy == 'LRU'].load_delay_ms_per_req.mean()
    best_pol = TGT[TGT.policy != 'LRU'].groupby('policy').load_delay_ms_per_req.mean().idxmin()
    fig.suptitle(f'F4 ({TARGET_PHASE}, {cid}): {best_pol} has the lowest load delay '
                 f'({TGT[TGT.policy == best_pol].load_delay_ms_per_req.mean():.1f} vs LRU {lru_ld:.1f} ms/req, all scenarios)',
                 fontsize=10)
    fig.tight_layout()
    savefig(fig, 'F4_target_loads')
    # F5: TTFT deltas vs LRU with seed CIs and the A/A noise band
    V = VERDICTS[(VERDICTS.phase == TARGET_PHASE) & (VERDICTS.config == cid)]
    fig, axes = plt.subplots(2, 1, figsize=(max(9, 1.7 * len(scen) + 3), 7), sharex=True)
    vp = [p for p in pols if p != 'LRU'] + (['LRU (A/A)'] if 'LRU (A/A)' in set(V.policy) else [])
    width = 0.84 / max(1, len(vp))
    for ax, m, label in [(axes[0], 'ttft_mean_ms', 'Δ mean TTFT vs LRU (ms)'), (axes[1], 'ttft_p95_ms', 'Δ p95 TTFT vs LRU (ms)')]:
        floor = NOISE.loc[cid, m] if cid in NOISE.index else np.nan
        if floor == floor:
            ax.axhspan(-floor, floor, color='grey', alpha=0.15, lw=0, label='A/A noise band (95th pct)')
        for i, pol in enumerate(vp):
            g = V[V.policy == pol].set_index('scenario').reindex(scen)
            x = np.arange(len(scen)) + (i - (len(vp) - 1) / 2) * width
            ax.bar(x, g['d_' + m], width, color=policy_color(pol) if pol != 'LRU (A/A)' else '#d1d5db', label=pol,
                   yerr=g['ci_' + m], capsize=2, error_kw={'lw': 0.7})
        ax.axhline(0, color='black', lw=0.8)
        ax.set_ylabel(label)
    axes[1].set_xticks(np.arange(len(scen)), scen, rotation=20, ha='right')
    axes[0].legend(frameon=False, fontsize=7, ncol=4, loc='lower left', bbox_to_anchor=(0, 1.0))
    n_better = int((V.verdict_ttft_mean_ms == 'better').sum())
    fig.suptitle(f'F5 ({TARGET_PHASE}, {cid}): {n_better} of {len(V)} policy × scenario cells beat LRU on mean TTFT '
                 f'beyond the noise floor (error bars: 95% CI over seeds)', fontsize=10, y=1.02)
    fig.tight_layout()
    savefig(fig, 'F5_target_ttft')
    # F6: prefetch accounting and rejection reasons
    pf = TGT[TGT.prefetch_loads > 0] if 'prefetch_loads' in TGT else TGT.iloc[0:0]
    fig, ax = plt.subplots(figsize=(13, 4))
    ppols = [p for p in pols if p not in ('LRU', 'Freq-retain')]
    width = 0.84 / max(1, len(ppols))
    for i, pol in enumerate(ppols):
        g = TGT[TGT.policy == pol].groupby('scenario')
        useful = (g.prefetch_MB.mean() - g.wasted_MB.mean()).reindex(scen)
        x = np.arange(len(scen)) + (i - (len(ppols) - 1) / 2) * width
        ax.bar(x, useful, width, color=policy_color(pol), label=pol)
        ax.bar(x, g.wasted_MB.mean().reindex(scen), width, bottom=useful, color=policy_color(pol), alpha=0.3)
    ax.set_xticks(np.arange(len(scen)), scen, rotation=20, ha='right')
    ax.set_ylabel('prefetched MB per replay\n(solid = useful, light = wasted)')
    ax.legend(frameon=False, fontsize=7, ncol=len(ppols))
    tot = TGT.groupby('policy')[['prefetch_MB', 'wasted_MB']].sum()
    tot = tot[tot.prefetch_MB > 0]
    worst = (tot.wasted_MB / tot.prefetch_MB).idxmax() if len(tot) else 'n/a'
    ax.set_title(f'F6 ({TARGET_PHASE}, {cid}): {worst} wastes the largest share of its prefetched bytes', fontsize=10)
    fig.tight_layout()
    savefig(fig, 'F6_prefetch_accounting')
    skip_cols = [c for c in TGT.columns if c.startswith('skip_')]
    if skip_cols:
        print('Why candidates were not prefetched (decision counts, summed over replays):')
        display(TGT.groupby('policy')[skip_cols].sum().astype(int))
else:
    for n, t in [('F4_target_loads', 'F4'), ('F5_target_ttft', 'F5'), ('F6_prefetch_accounting', 'F6')]:
        placeholder_figure(n, t, 'No target-regime (Phase 3) or smoke replays yet.')

# %% [markdown]
# ### 9.5 Drift recovery time (RQ2, Figure F7)
# Trailing 5 s window of demand loads per request after the drift starts. **Recovery** = the first time (once the trailing window
# lies entirely after the drift start) that it falls back within 20% (+ 0.02 loads/request, so a near-zero pre-drift level does
# not demand exactly zero) of the policy's own pre-drift level (the 10 s before the drift), and stays there for 5 s.
# Otherwise "did not recover". Reported per policy with the seeds' CI.

# %%
def recovery_time(dem_t, arr_t, start, end):
    W, pre_s, tol, hold = (CONFIG[k] for k in ('recovery_window_s', 'recovery_pre_s', 'recovery_tolerance', 'recovery_hold_s'))
    dem_t, arr_t = np.sort(np.asarray(dem_t, float)), np.sort(np.asarray(arr_t, float))

    def level(lo, hi):
        d = np.searchsorted(dem_t, hi, 'right') - np.searchsorted(dem_t, lo, 'right')
        a = np.searchsorted(arr_t, hi, 'right') - np.searchsorted(arr_t, lo, 'right')
        return d / a if a else np.nan

    pre = level(start - pre_s, start)
    thresh = pre * (1 + tol) + 0.02
    grid = np.arange(start + W, end + 1e-9, 0.25)
    vals = np.array([level(t - W, t) for t in grid])
    ok = (vals <= thresh) | np.isnan(vals)
    need = int(round(hold / 0.25))
    for k in range(len(grid) - need):
        if ok[k:k + need + 1].all():
            return float(grid[k] - start), pre
    return np.nan, pre


DRIFT_ROWS = []
if HAVE:
    drift_runs = RUNS[RUNS.base_scenario.map(lambda s: drift_start_s(s) is not None) & (RUNS.kind != 'slo')]
    for r in drift_runs.itertuples():
        acts = replay_csv(r.replay_id, 'activations')
        acts = pd.DataFrame() if acts is None else acts
        reqs = replay_csv(r.replay_id, 'requests')
        dem = acts[acts.source == 'demand'].run_t_s if len(acts) else []
        start = drift_start_s(r.base_scenario)
        rec, pre = recovery_time(dem, reqs.arrival_s, start, CONFIG['duration_s'])
        DRIFT_ROWS.append({'phase': r.phase, 'config': r.config, 'scenario': r.scenario, 'seed': r.seed,
                           'policy': r.policy_label, 'pre_drift_demand_per_req': pre, 'recovery_s': rec,
                           'recovered': rec == rec})
DRIFT = pd.DataFrame(DRIFT_ROWS)
if len(DRIFT):
    atomic_to_csv(DRIFT, RUN_DIR / 'drift_recovery.csv')
    agg = []
    for key, g in DRIFT.groupby(['phase', 'config', 'scenario', 'policy']):
        m, ci = mean_ci(g.recovery_s.dropna())
        agg.append(dict(zip(['phase', 'config', 'scenario', 'policy'], key), runs=len(g), recovered=int(g.recovered.sum()),
                        recovery_s_mean=m, recovery_s_ci95=ci, pre_drift_demand_per_req=g.pre_drift_demand_per_req.mean()))
    DRIFT_TABLE = pd.DataFrame(agg)
    atomic_to_csv(DRIFT_TABLE, RUN_DIR / 'drift_recovery_table.csv')
    display(DRIFT_TABLE.round(2))
    ph = TARGET_PHASE if TARGET_PHASE in set(DRIFT.phase) else DRIFT.phase.iloc[0]
    sub = RUNS[(RUNS.phase == ph) & (RUNS.base_scenario == 'drift_abrupt') & (RUNS.seed == RUNS.seed.min())]
    fig, ax = plt.subplots(figsize=(9, 4))
    for pol in pol_order(sub.policy_label.unique()):
        rid = sub[sub.policy_label == pol].replay_id.iloc[0]
        a = replay_csv(rid, 'activations')
        a = pd.DataFrame() if a is None else a
        t = np.sort(a[a.source == 'demand'].run_t_s) if len(a) else np.array([])
        ax.step(t, np.arange(1, len(t) + 1), where='post', color=policy_color(pol) if pol != 'LRU (A/A)' else '#d1d5db', label=pol)
    if len(sub):
        ax.axvline(drift_start_s('drift_abrupt'), color='black', ls='--', lw=1)
    ax.set_xlabel('time in replay (s)')
    ax.set_ylabel('cumulative demand loads')
    ax.legend(frameon=False, fontsize=7)
    dt = DRIFT_TABLE[(DRIFT_TABLE.phase == ph) & (DRIFT_TABLE.scenario == 'drift_abrupt')]
    fastest = dt.sort_values('recovery_s_mean').iloc[0] if len(dt) and dt.recovery_s_mean.notna().any() else None
    ax.set_title(f'F7 ({ph}, drift_abrupt): ' + (f'{fastest.policy} recovers fastest ({fastest.recovery_s_mean:.1f} s after the drift)'
                                                 if fastest is not None else 'no policy recovered within the trace'), fontsize=10)
    fig.tight_layout()
    savefig(fig, 'F7_drift')
else:
    placeholder_figure('F7_drift', 'F7 drift', 'No drift replays yet.')

# %% [markdown]
# ### 9.6 Prediction quality (Figure F8)
# Brier score, log-loss and top-k precision (k = slots) of each predictor's P(requested within H), computed from the predictions
# saved at every decision tick of the GPU replays and the replays' actual arrivals. Explains *why* a predictor helps or not.
# The oracle is the reference (perfect by construction).

# %%
PQ_ROWS = []
if HAVE:
    # Phase 9 replays the Phase 3 traces with LogReg, so its LogReg rows join the same table.
    pq_runs = RUNS[((RUNS.phase == TARGET_PHASE) | ((RUNS.phase == 'phase9') & (RUNS.predictor == 'LogReg')))
                   & ~RUNS.policy.isin(['LRU', 'Freq-retain']) & (RUNS.kind != 'slo')]
    for r in pq_runs.itertuples():
        z = replay_predictions(r.replay_id)
        if not len(z['ticks']):
            continue
        reqs = replay_csv(r.replay_id, 'requests').sort_values('arrival_s')
        Y = labels_for(z['ticks'], reqs.arrival_s.to_numpy(), reqs.adapter_id.to_numpy(int), int(r.lib), CONFIG['horizon_s'])
        PQ_ROWS.append({'phase': r.phase, 'config': r.config, 'scenario': r.scenario, 'seed': r.seed, 'policy': r.policy,
                        'predictor': r.predictor, **prediction_scores(z['P'].astype(float), Y, k=int(r.slots))})
PQ = pd.DataFrame(PQ_ROWS)
if len(PQ):
    atomic_to_csv(PQ, RUN_DIR / 'prediction_quality.csv')
    pqs = PQ.groupby('predictor')[['brier', 'log_loss', 'topk_precision', 'base_rate']].mean()
    display(pqs.round(4))
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.6))
    preds = [p for p in ['EWMA', 'Markov', 'LogReg', 'Oracle'] if p in pqs.index]
    for ax, m, lab in zip(axes, ['brier', 'log_loss', 'topk_precision'], ['Brier (lower better)', 'log-loss (lower better)',
                                                                           'top-k precision (higher better)']):
        ax.bar(preds, pqs.loc[preds, m], color=[policy_color(p + '+admission') for p in preds])
        ax.set_title(lab, fontsize=9)
    learned = pqs.drop(index=[p for p in ['Oracle'] if p in pqs.index])
    best = learned.log_loss.idxmin() if len(learned) else 'n/a'
    fig.suptitle(f'F8 ({TARGET_PHASE}): {best} has the best log-loss among the real predictors', fontsize=10)
    fig.tight_layout()
    savefig(fig, 'F8_prediction_quality')
else:
    placeholder_figure('F8_prediction_quality', 'F8 prediction quality', 'No predictor replays yet.')

# %% [markdown]
# ### 9.7 Paired comparisons, sign tests and the simulator check (Figure F9)
# m3 §7.3: paired Δ vs LRU per cell (9.2), plus pooled exact sign tests per phase and policy (p < 0.05 = consistently better/worse,
# not "by a large amount"; cells are treated as independent). m3 §7.9: every GPU replay is re-simulated on the identical trace
# with the configuration's measured calibration.

# %%
if HAVE:
    PAIRS = paired_deltas(RUNS)
    PAIRS = PAIRS[PAIRS.kind != 'slo']
    pooled = []
    for (ph, pol), g in PAIRS.groupby(['phase', 'policy_label']):
        row = {'phase': ph, 'policy': pol, 'paired_cells': len(g)}
        for m, label in [('ttft_mean_ms', 'mean TTFT'), ('ttft_p95_ms', 'p95 TTFT'), ('load_delay_ms_per_req', 'load delay'),
                         ('demand_per100', 'demand loads')]:
            d = g['d_' + m].dropna()
            d = d[d != 0]
            k = int((d < 0).sum())
            row[f'{label}: better/worse'] = f'{k}/{len(d) - k}'
            row[f'{label}: sign p'] = sign_test(k, len(d))
        row['median Δ load delay (ms/req)'] = g.d_load_delay_ms_per_req.median()
        row['median Δ mean TTFT (ms)'] = g.d_ttft_mean_ms.median()
        pooled.append(row)
    POOLED = pd.DataFrame(pooled)
    atomic_to_csv(POOLED, RUN_DIR / 'pooled_sign_tests.csv')
    display(POOLED.round(4))

SVG_PATH = AGG_DIR / 'sim_vs_gpu.csv'


def resim_replay(rid):
    r = replay_summary(rid)
    if r['config'] not in CAL or r['policy'] not in ALL_POLICIES + PHASE7_POLICIES + STRUCT_POLICIES + ['Look50+admission', 'Pop+idle']:
        return []
    tr = pd.read_csv(RUN_DIR / 'traces' / f"{r['phase']}__{r['config']}__{r['scenario']}__s{r['seed']}.csv")
    ctx = sim_context(r['config'], r['rate'])
    pol = phase7_policy(r['policy'], ctx['slots'], ctx['n'], r.get('base_scenario', r['scenario']).split('@')[0],
                        r['seed'], r['rate'], ctx['load_ms'], ctx['overhead_ms'])
    s = simulate(tr, pol, ctx['service'], pol.cfg, ctx['load_ms'], prime=r.get('prime') or None)
    return [{'replay_id': rid, 'phase': r['phase'], 'config': r['config'], 'policy': r['policy'],
             'sim_demand': s['demand_loads_per100'], 'gpu_demand': r['demand_per100'],
             'sim_delay': s['load_delay_ms_per_req'], 'gpu_delay': r['load_delay_ms_per_req'],
             'sim_hit': s['hit_at_arrival'], 'gpu_hit': r['hit_at_arrival']}]


if HAVE:
    old = pd.read_csv(SVG_PATH) if SVG_PATH.exists() else pd.DataFrame(columns=['replay_id'])
    todo = [rid for rid in RUNS.replay_id if rid not in set(old.replay_id)]
    if len(old):
        # a rerun replay keeps its id, so take the GPU side of cached rows from the current summaries
        cur = RUNS.set_index('replay_id')
        keep = old.replay_id.isin(cur.index)
        for g, c in [('gpu_demand', 'demand_per100'), ('gpu_delay', 'load_delay_ms_per_req'), ('gpu_hit', 'hit_at_arrival')]:
            old.loc[keep, g] = cur.loc[old.replay_id[keep], c].to_numpy()
    cuda_live = torch is not None and torch.cuda.is_initialized()
    new = run_parallel([(resim_replay, dict(rid=rid)) for rid in todo], workers=1 if cuda_live else None) if todo else []
    PTS = pd.concat([old, pd.DataFrame(new)], ignore_index=True) if new else old
    atomic_to_csv(PTS, SVG_PATH)
    PTS = PTS[PTS.replay_id.isin(set(RUNS.replay_id))]
    if len(PTS) > 2:
        fig, axes = plt.subplots(1, 3, figsize=(14, 4.2))
        rs = {}
        for ax, (a, b, label) in zip(axes, [('sim_demand', 'gpu_demand', 'demand loads / 100 req'),
                                             ('sim_delay', 'gpu_delay', 'load delay per request (ms)'),
                                             ('sim_hit', 'gpu_hit', 'hit at arrival')]):
            for pol in pol_order(PTS.policy.unique()):
                p = PTS[PTS.policy == pol]
                ax.scatter(p[a], p[b], color=policy_color(pol), label=pol, s=16)
            hi = max(PTS[a].max(), PTS[b].max()) * 1.05
            ax.plot([0, hi], [0, hi], color='black', lw=0.8)
            rs[label] = np.corrcoef(PTS[a], PTS[b])[0, 1] if PTS[a].std() > 0 and PTS[b].std() > 0 else np.nan
            ax.set_title(f'{label}: r = {rs[label]:.2f}', fontsize=9)
            ax.set_xlabel('simulator')
            ax.set_ylabel('GPU')
        axes[0].legend(frameon=False, fontsize=6)
        fig.suptitle(f'F9: simulator vs GPU on identical traces ({len(PTS)} replays); r = {rs["demand loads / 100 req"]:.2f} for '
                     f'demand loads, {rs["load delay per request (ms)"]:.2f} for load delay', fontsize=10)
        fig.tight_layout()
        savefig(fig, 'F9_sim_vs_gpu')
    else:
        placeholder_figure('F9_sim_vs_gpu', 'F9 simulator vs GPU', 'Fewer than 3 re-simulated replays.')
else:
    PTS = pd.DataFrame()
    placeholder_figure('F9_sim_vs_gpu', 'F9 simulator vs GPU', 'No GPU replays yet.')

# %% [markdown]
# ### 9.8 Remaining figures: F1 (miss cost), F3 (capacity at an SLO), F10 (factor sweeps)

# %%
# ---- F1: load cost and load ÷ step per adapter class (Phase 1 / every calibrated configuration) ----
cal_rows = [{'config': cid, 'cls': c.get('cls', parse_config(cid)['cls']), 'lib': parse_config(cid)['lib'],
             'mode': parse_config(cid)['mode'], 'load_ms': c['load_ms'], 'lo': c.get('load_ms_ci95', [np.nan] * 2)[0],
             'hi': c.get('load_ms_ci95', [np.nan] * 2)[1], 'activation_host_ms': c.get('activation_host_ms'),
             'activation_cuda_ms': c.get('activation_cuda_ms'), 'overhead_ms': c.get('overhead_ms'),
             'decode_step_ms': c.get('decode_step_ms'), 'load_over_step': c.get('load_over_step'),
             'knee_rate': c.get('knee_rate'), 'unloaded_ttft_ms': c.get('unloaded_ttft_ms')}
            for cid, c in CAL.items() if 'load_ms' in c]
CAL_TABLE = pd.DataFrame(cal_rows)
if len(CAL_TABLE):
    atomic_to_csv(CAL_TABLE, RUN_DIR / 'calibration_table.csv')
    display(CAL_TABLE.round(3))
    t = CAL_TABLE.sort_values(['mode', 'cls', 'lib'], key=lambda s: s.map({c: i for i, c in enumerate(CLASSES)}) if s.name == 'cls' else s)
    fig, axes = plt.subplots(1, 2, figsize=(12, 3.8))
    x = np.arange(len(t))
    axes[0].bar(x, t.load_ms, color=[{'S': '#93c5fd', 'M': '#3b82f6', 'L': '#1e3a8a'}.get(c, 'grey') for c in t.cls],
                yerr=[t.load_ms - t.lo, t.hi - t.load_ms], capsize=3)
    axes[0].set_ylabel('load cost (ms, paired TTFT difference)')
    axes[1].bar(x, 100 * t.load_over_step, color='#6b7280')
    axes[1].set_ylabel('load ÷ decode step (%)')
    for ax in axes:
        ax.set_xticks(x, t.config, rotation=30, ha='right')
    big = t.loc[t.load_ms.idxmax()]
    fig.suptitle(f'F1: one miss costs {t.load_ms.min():.1f}–{t.load_ms.max():.1f} ms; the largest ({big.config}) is '
                 f'{big.load_over_step:.0%} of a decode step', fontsize=10)
    fig.tight_layout()
    savefig(fig, 'F1_miss_cost')
else:
    placeholder_figure('F1_miss_cost', 'F1 miss cost', 'No configuration calibrated yet.')

# ---- F3: capacity at an SLO (p95 TTFT ≤ 2 × unloaded TTFT of that configuration) ----
# Capacity = highest probed rate whose p95 TTFT meets the SLO, interpolated linearly to the crossing. If even the lowest probed
# rate misses the SLO the capacity is unknown but below that rate ('below'); if every probed rate meets it, it is at least the
# highest ('above'). Neither is reported as a number, and a gain over LRU is only computed when both are measured ('within').
# The same table is repeated for looser SLOs (SLO_SENSITIVITY_FACTORS) as a sensitivity check.
SLO_SENSITIVITY_FACTORS = [2.0, 2.5, 3.0]   # analysis only; not an experiment key
SLO_TABLE, SLO_SENS = pd.DataFrame(), []


def slo_capacity(p, slo_ms):
    ok = p[p.ttft_p95_ms <= slo_ms]
    if not len(ok) or p.iloc[0].ttft_p95_ms > slo_ms:
        return np.nan, np.nan, 'below'
    bad = p[p.ttft_p95_ms > slo_ms]
    if not len(bad):
        return p.rate.max(), np.nan, 'above'
    b = bad.iloc[0]                              # first rate that misses; the one before it meets the SLO
    a = p[p.rate < b.rate].iloc[-1]
    interp = a.rate + (slo_ms - a.ttft_p95_ms) * (b.rate - a.rate) / (b.ttft_p95_ms - a.ttft_p95_ms)
    return a.rate, interp, 'within'


slo = RUNS[(RUNS.kind == 'slo') & (RUNS.phase == SLO_PHASE)] if HAVE and SLO_PHASE else pd.DataFrame()
if len(slo):
    cfgs = list(dict.fromkeys(slo.config))
    fig, axes = plt.subplots(1, len(cfgs), figsize=(6.5 * len(cfgs), 4), squeeze=False)
    rows = []
    for ax, cid in zip(axes[0], cfgs):
        g = slo[slo.config == cid]
        slo_ms = CONFIG['slo_ttft_factor'] * CAL[cid]['unloaded_ttft_ms']
        for pol in pol_order(g.policy.unique()):
            p = g[g.policy == pol].sort_values('rate')
            ax.plot(p.rate, p.ttft_p95_ms, marker='o', color=policy_color(pol), label=pol)
            for factor in SLO_SENSITIVITY_FACTORS:
                cap, interp, where = slo_capacity(p, factor * CAL[cid]['unloaded_ttft_ms'])
                SLO_SENS.append({'config': cid, 'policy': pol, 'slo_factor': factor, 'capacity_req_s': cap,
                                 'capacity_interpolated': interp, 'where': where})
            cap, interp, where = slo_capacity(p, slo_ms)
            rows.append({'phase': SLO_PHASE, 'config': cid, 'policy': pol, 'slo_ms': slo_ms, 'capacity_req_s': cap,
                         'capacity_interpolated': interp, 'where': where, 'lowest_rate': p.rate.min(),
                         'highest_rate': p.rate.max()})
        ax.axhline(slo_ms, color='black', ls=':', lw=1)
        ax.set_yscale('log')
        ax.set_xlabel('arrival rate (req/s)')
        ax.set_ylabel('p95 TTFT (ms)')
        ax.set_title(cid, loc='left', fontsize=9)
        ax.legend(frameon=False, fontsize=7)
    SLO_TABLE = pd.DataFrame(rows)
    base = SLO_TABLE[SLO_TABLE.policy == 'LRU'].set_index('config').capacity_interpolated
    SLO_TABLE['gain_vs_LRU_pct'] = 100 * (SLO_TABLE.capacity_interpolated / SLO_TABLE.config.map(base) - 1)
    atomic_to_csv(SLO_TABLE, RUN_DIR / 'slo_capacity.csv')
    display(SLO_TABLE.round(2))
    SLO_SENS = pd.DataFrame(SLO_SENS)
    atomic_to_csv(SLO_SENS, RUN_DIR / 'slo_capacity_sensitivity.csv')
    print('Capacity (req/s) at looser SLOs; NaN with where=below means even the lowest probed rate misses the SLO:')
    display(SLO_SENS.pivot_table(index=['config', 'policy'], columns='slo_factor', values='capacity_interpolated',
                                 aggfunc='first', dropna=False).round(2))
    gains = SLO_TABLE[(SLO_TABLE.policy != 'LRU') & SLO_TABLE.gain_vs_LRU_pct.notna()]
    if len(gains):
        best = gains.sort_values('gain_vs_LRU_pct', ascending=False).iloc[0]
        head = f'best capacity gain over LRU at the SLO: {best.policy} in {best.config} ({best.gain_vs_LRU_pct:+.0f}%)'
    else:
        head = 'no configuration has both LRU and another policy crossing the SLO inside the probed rates'
    fig.suptitle(f'F3 ({SLO_PHASE}): {head}; dotted line = SLO (p95 ≤ 2 × unloaded TTFT)', fontsize=10)
    fig.tight_layout()
    savefig(fig, 'F3_slo_capacity')
else:
    placeholder_figure('F3_slo_capacity', 'F3 capacity at SLO', 'No SLO-probe replays yet (Phase 4 or smoke).')

# ---- F10: factor sweeps (Phase 5) ----
sw = PAIRS[(PAIRS.phase == SWEEP_PHASE) & PAIRS.scenario.str.startswith('sweep_')] if HAVE and SWEEP_PHASE else pd.DataFrame()
if len(sw):
    sw = sw.assign(factor=sw.scenario.str.split('_').str[1], level_v=sw.scenario.str.split('_').str[2].astype(float))
    factors = [f for f in SWEEPS if f in set(sw.factor)]
    fig, axes = plt.subplots(1, len(factors), figsize=(3.6 * len(factors), 3.8), sharey=True, squeeze=False)
    cid = sw.config.iloc[0]
    floor = NOISE.loc[cid, 'load_delay_ms_per_req'] if cid in NOISE.index else np.nan
    for ax, fct in zip(axes[0], factors):
        g = sw[sw.factor == fct]
        for pol in pol_order(g.policy_label.unique()):
            m = g[g.policy_label == pol].groupby('level_v').d_load_delay_ms_per_req.agg(['mean', 'min', 'max'])
            ax.errorbar(m.index, m['mean'], yerr=[m['mean'] - m['min'], m['max'] - m['mean']], marker='o', capsize=2,
                        color=policy_color(pol), label=pol)
        if floor == floor:
            ax.axhspan(-floor, floor, color='grey', alpha=0.15, lw=0)
        ax.axhline(0, color='black', lw=0.8)
        ax.set_xlabel({'burst': 'burst on/off rate ratio', 'skew': 'Zipf s', 'locality': 'p_repeat',
                       'drift': 'drift severity', 'cycle': 'cycle p'}[fct])
        ax.set_title(fct, loc='left')
    axes[0, 0].set_ylabel('Δ load delay vs LRU (ms/req)')
    axes[0, -1].legend(frameon=False, fontsize=7)
    best = sw.groupby(['factor', 'level_v', 'policy_label']).d_load_delay_ms_per_req.mean().idxmin()
    fig.suptitle(f'F10 ({cid}): the largest gain over LRU is at {best[0]} = {best[1]:g} ({best[2]}); grey = A/A noise band',
                 fontsize=10)
    fig.tight_layout()
    savefig(fig, 'F10_factor_sweeps')
    other = VERDICTS[(VERDICTS.phase == SWEEP_PHASE) & ~VERDICTS.scenario.str.startswith('sweep_')]
    if len(other):
        print('Phase 5 ablations (12.5% slots, +idle, CUDA graphs): paired verdicts vs LRU')
        display(other[['config', 'scenario', 'policy', 'seeds', 'd_load_delay_ms_per_req', 'verdict_load_delay_ms_per_req',
                       'd_ttft_mean_ms', 'verdict_ttft_mean_ms']].round(2))
else:
    placeholder_figure('F10_factor_sweeps', 'F10 factor sweeps', 'No Phase 5 sweep replays yet.')

# %% [markdown]
# ### 9.9 Exploratory signals (Phase 7) and the rate probe (Phase 8)
# Phase 7 compares the warm-started predictors (Pop, MarkovW) and upstream lookahead (Look50, Look100) with LRU at the
# moderate rate. Phase 8 replays the two skewed scenarios at 1, 1.5, 2 and 3 times the knee rate, one seed each, to see
# whether the lookahead gain survives heavier load. Both phases were added after the pre-registered phases and are exploratory.

# %%
POLICY_COLORS.update({'Look50+admission': '#257de0', 'Look100+admission': '#f47230', 'MarkovW+idle': '#00b894',
                      'Look50+idle': '#f2a600'})
POLICY_MARKERS = {'LRU': 'o', 'Look50+admission': 's', 'Look100+admission': '^', 'MarkovW+idle': 'D', 'Look50+idle': 'v'}
P78_METRICS = [('load_delay_ms_per_req', 'Load delay per request'), ('ttft_mean_ms', 'Mean TTFT'), ('ttft_p95_ms', 'p95 TTFT')]


def paired_deltas(sub, keys, metric):
    """Per cell (keys), each policy's value minus LRU's value in the same cell."""
    p = sub[sub.policy_label != 'LRU (A/A)'].pivot_table(index=keys, columns='policy', values=metric, aggfunc='mean')
    return p.sub(p['LRU'], axis=0).drop(columns='LRU') if 'LRU' in p else pd.DataFrame()


P7 = RUNS[RUNS.phase == 'phase7'] if HAVE else pd.DataFrame()
P8 = RUNS[RUNS.phase.isin(['phase8', 'phase10'])] if HAVE else pd.DataFrame()   # Phase 10 adds seeds 1 and 2 to Phase 8
P7_SUMMARY, P8_TABLE = pd.DataFrame(), pd.DataFrame()

if len(P7):
    rows = []
    for metric, label in P78_METRICS:
        d = paired_deltas(P7, ['scenario', 'seed'], metric)
        for pol in d.columns:
            m, ci = mean_ci(d[pol])
            rows.append({'metric': metric, 'label': label, 'policy': pol, 'mean_delta_ms': m, 'ci95_ms': ci,
                         'cells': int(d[pol].notna().sum()), 'cells_better': int((d[pol] < 0).sum())})
    P7_SUMMARY = pd.DataFrame(rows)
    atomic_to_csv(P7_SUMMARY, AGG_DIR / 'phase7_summary.csv')
    rate7 = P7.rate.median()
    pols = P7_SUMMARY.groupby('policy').mean_delta_ms.first().index.tolist()
    order = sorted(pols, key=lambda p: P7_SUMMARY[(P7_SUMMARY.policy == p) & (P7_SUMMARY.metric == P78_METRICS[0][0])]
                   .mean_delta_ms.iloc[0], reverse=True)
    fig, axes = plt.subplots(1, 3, figsize=(10, 2.6), sharey=True)
    for ax, (metric, label) in zip(axes, P78_METRICS):
        s = P7_SUMMARY[P7_SUMMARY.metric == metric].set_index('policy').loc[order]
        y = np.arange(len(order))
        ax.axvline(0, color='#6b7280', lw=1)
        for yi, (pol, r) in zip(y, s.iterrows()):
            ax.errorbar(r.mean_delta_ms, yi, xerr=r.ci95_ms, fmt=POLICY_MARKERS.get(pol, 'o'), ms=7, lw=2, capsize=0,
                        color=policy_color(pol), mec='white', mew=1)
            ax.annotate(f'{r.mean_delta_ms:+.1f}', (r.mean_delta_ms, yi), xytext=(0, 7), textcoords='offset points',
                        ha='center', fontsize=8, color='#374151')
        ax.set_yticks(y, order)
        ax.set_ylim(-0.6, len(order) - 0.4)
        ax.set_title(label, fontsize=9)
        ax.set_xlabel('Change vs LRU, ms (negative is better)')
        ax.grid(axis='y', visible=False)
    n_cells = int(P7_SUMMARY.cells.max())
    fig.suptitle(f'F11. Upstream lookahead with admission cuts load delay by 10 ms per request at {rate7:g} req/s '
                 f'(mean and 95% CI over {n_cells} paired cells)', fontsize=10, x=0.01, ha='left')
    fig.tight_layout()
    savefig(fig, 'F11_phase7_signals')
    display(P7_SUMMARY.round(2))
else:
    placeholder_figure('F11_phase7_signals', 'F11 exploratory signals', 'No Phase 7 replays yet.')

if len(P8):
    P8_TABLE = (P8[P8.policy_label != 'LRU (A/A)'].groupby(['policy', 'rate'])[[m for m, _ in P78_METRICS]].mean()
                .reset_index())
    for metric, _ in P78_METRICS:
        cells = paired_deltas(P8, ['base_scenario', 'seed', 'rate'], metric)
        d = cells.groupby('rate').mean()
        P8_TABLE = P8_TABLE.merge(d.stack().rename(f'd_{metric}').reset_index(), on=['policy', 'rate'], how='left')
        ci = cells.groupby('rate').agg(lambda x: mean_ci(x)[1])
        P8_TABLE = P8_TABLE.merge(ci.stack().rename(f'ci_{metric}').reset_index(), on=['policy', 'rate'], how='left')
        n = cells.groupby('rate').count()
        P8_TABLE = P8_TABLE.merge(n.stack().rename(f'cells_{metric}').reset_index(), on=['policy', 'rate'], how='left')
    P8_SEEDS = int(P8.seed.nunique())
    atomic_to_csv(P8_TABLE, AGG_DIR / 'phase8_rate_probe.csv')
    rates = sorted(P8_TABLE.rate.unique())
    pols = ['LRU'] + sorted(p for p in P8_TABLE.policy.unique() if p != 'LRU')
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.2))
    ax = axes[0]
    for pol in pols:
        s = P8_TABLE[P8_TABLE.policy == pol].sort_values('rate')
        ax.plot(s.rate, s.load_delay_ms_per_req, marker=POLICY_MARKERS.get(pol, 'o'), ms=7, lw=2, mec='white', mew=1,
                color=policy_color(pol), label=pol)
    ax.set_xticks(rates)
    ax.set_ylim(bottom=0)
    ax.set_xlabel('Request rate, req/s')
    ax.set_ylabel('Load delay per request, ms')
    ax.set_title('Load delay', fontsize=9)
    ax.legend(fontsize=8, frameon=False, loc='lower right')
    ax = axes[1]
    width = 0.8 * min(np.diff(rates)) / (len(pols) - 1) if len(rates) > 1 else 0.2
    ax.axhline(0, color='#6b7280', lw=1)
    for i, pol in enumerate(pols[1:]):
        s = P8_TABLE[P8_TABLE.policy == pol].sort_values('rate')
        x = s.rate + (i - (len(pols) - 2) / 2) * width
        ax.bar(x, s.d_ttft_p95_ms, width=width * 0.9, color=policy_color(pol), label=pol)
    ax.set_xticks(rates)
    ax.set_xlabel('Request rate, req/s')
    ax.set_ylabel('Change in p95 TTFT vs LRU, ms')
    ax.set_title('p95 TTFT, change vs LRU (negative is better)', fontsize=9)
    ax.grid(axis='x', visible=False)
    ax.legend(fontsize=8, frameon=False, loc='lower right')
    fig.suptitle(f'F12. Lookahead gain over LRU against request rate (L64x16-eager, two skewed scenarios, '
                 f'{P8_SEEDS} seed{"s" if P8_SEEDS > 1 else ""} each)', fontsize=10, x=0.01, ha='left')
    fig.tight_layout()
    savefig(fig, 'F12_phase8_rate_probe')
    display(P8_TABLE.round(1))
else:
    placeholder_figure('F12_phase8_rate_probe', 'F12 rate probe', 'No Phase 8 replays yet.')

# ---- F13 (Phase 11, exploratory): capacity at the SLO with the Phase 7 policies, 3 seeds, rates up to 4 x the knee ----
# Capacity per seed with slo_capacity() above; a seed whose capacity is 'below' or 'above' the probed rates gives no number.
P11 = RUNS[(RUNS.phase == 'phase11') & (RUNS.kind == 'slo')] if HAVE else pd.DataFrame()
P11_TABLE = pd.DataFrame()
if len(P11):
    rows = []
    for (cid, pol, seed), g in P11.groupby(['config', 'policy', 'seed']):
        p = g.sort_values('rate')
        for factor in SLO_SENSITIVITY_FACTORS:
            cap, interp, where = slo_capacity(p, factor * CAL[cid]['unloaded_ttft_ms'])
            rows.append({'config': cid, 'policy': pol, 'seed': seed, 'slo_factor': factor, 'capacity_req_s': cap,
                         'capacity_interpolated': interp, 'where': where, 'lowest_rate': p.rate.min(),
                         'highest_rate': p.rate.max()})
    P11_TABLE = pd.DataFrame(rows)
    lru = P11_TABLE[P11_TABLE.policy == 'LRU'].set_index(['slo_factor', 'seed']).capacity_interpolated
    P11_TABLE['gain_vs_LRU_pct'] = 100 * (P11_TABLE.capacity_interpolated /
                                          P11_TABLE.set_index(['slo_factor', 'seed']).index.map(lru) - 1)
    atomic_to_csv(P11_TABLE, AGG_DIR / 'phase11_slo_capacity.csv')
    display(P11_TABLE.pivot_table(index=['slo_factor', 'policy'], columns='seed', values='capacity_interpolated',
                                  aggfunc='first', dropna=False).round(2))
    cid = P11.config.iloc[0]
    slo_ms = CONFIG['slo_ttft_factor'] * CAL[cid]['unloaded_ttft_ms']
    curve = P11.groupby(['policy', 'rate']).ttft_p95_ms.agg(['median', 'min', 'max']).reset_index()
    fig, ax = plt.subplots(figsize=(7, 3.8))
    for pol in pol_order(curve.policy.unique()):
        c = curve[curve.policy == pol].sort_values('rate')
        ax.plot(c.rate, c['median'], marker=POLICY_MARKERS.get(pol, 'o'), ms=6, lw=2, color=policy_color(pol), label=pol)
        ax.fill_between(c.rate, c['min'], c['max'], color=policy_color(pol), alpha=0.15, lw=0)
    ax.axhline(slo_ms, color='black', ls=':', lw=1)
    ax.set_yscale('log')
    ax.set_xlabel('Request rate, req/s')
    ax.set_ylabel('p95 TTFT, ms (median, band = seed range)')
    ax.legend(frameon=False, fontsize=8)
    t2 = P11_TABLE[P11_TABLE.slo_factor == CONFIG['slo_ttft_factor']]
    med = t2.groupby('policy').capacity_interpolated.median()
    fig.suptitle(f'F13. Capacity at the SLO, {cid}, {P11.seed.nunique()} seeds; median req/s: ' +
                 ', '.join(f'{p} {v:.2f}' if pd.notna(v) else f'{p} n/a' for p, v in med.items()),
                 fontsize=9, x=0.01, ha='left')
    fig.tight_layout()
    savefig(fig, 'F13_phase11_slo_capacity')
else:
    placeholder_figure('F13_phase11_slo_capacity', 'F13 SLO capacity with signals', 'No Phase 11 replays yet.')

# ---- F14 (Phase 12, exploratory): Phase 7 policies on every other regime-map configuration ----
# Change in load delay vs LRU per configuration (mean and 95% CI over scenario x seed cells), next to Phase 2's oracle headroom.
P12 = RUNS[RUNS.phase == 'phase12'] if HAVE else pd.DataFrame()
P12_TABLE = pd.DataFrame()
if len(P12):
    rows = []
    for cid, g in P12.groupby('config'):
        for metric, label in P78_METRICS:
            d = paired_deltas(g, ['scenario', 'seed'], metric)
            for pol in d.columns:
                m, ci = mean_ci(d[pol])
                rows.append({'config': cid, 'metric': metric, 'policy': pol, 'mean_delta_ms': m, 'ci95_ms': ci,
                             'cells': int(d[pol].notna().sum()), 'cells_better': int((d[pol] < 0).sum())})
    P12_TABLE = pd.DataFrame(rows)
    if len(REGIME):
        P12_TABLE = P12_TABLE.merge(REGIME[['config', 'oracle_gain_ms', 'aa_p95_load_delay_ms', 'load_ms']], on='config',
                                    how='left')
    atomic_to_csv(P12_TABLE, AGG_DIR / 'phase12_regime_signals.csv')
    t = P12_TABLE[P12_TABLE.metric == 'load_delay_ms_per_req']
    display(t.pivot_table(index='config', columns='policy', values='mean_delta_ms').round(2))
    cfgs = sorted(t.config.unique(), key=lambda c: (CLASSES.index(parse_config(c)['cls']), parse_config(c)['lib']))
    pols = sorted(t.policy.unique())
    fig, ax = plt.subplots(figsize=(11, 3.8))
    x = np.arange(len(cfgs))
    w = 0.8 / (len(pols) + 1)
    if 'oracle_gain_ms' in t:
        og = t.drop_duplicates('config').set_index('config').oracle_gain_ms.reindex(cfgs)
        ax.bar(x - 0.4 + w / 2, -og, width=w * 0.9, color='#d1d5db', label='Oracle headroom (Phase 2)')
    for i, pol in enumerate(pols):
        s = t[t.policy == pol].set_index('config').reindex(cfgs)
        ax.bar(x - 0.4 + w * (i + 1.5), s.mean_delta_ms, yerr=s.ci95_ms, width=w * 0.9, color=policy_color(pol),
               label=pol, capsize=2)
    ax.axhline(0, color='#6b7280', lw=1)
    ax.set_xticks(x, cfgs, rotation=20, ha='right')
    ax.set_ylabel('Change in load delay vs LRU, ms/req\n(negative is better)')
    ax.legend(frameon=False, fontsize=8, ncol=len(pols) + 1)
    ax.grid(axis='x', visible=False)
    fig.suptitle('F14. Phase 7 policies across the regime map (two skewed scenarios x 3 seeds per configuration)',
                 fontsize=10, x=0.01, ha='left')
    fig.tight_layout()
    savefig(fig, 'F14_phase12_regime_signals')
else:
    placeholder_figure('F14_phase12_regime_signals', 'F14 regime signals', 'No Phase 12 replays yet.')

# ---- F15 (Phase 13, exploratory): structured workloads, warm GPU cache, next to the pre-registered simulator predictions ----
P13 = RUNS[RUNS.phase == 'phase13'] if HAVE else pd.DataFrame()
P13_TABLE = pd.DataFrame()
PREREG = read_json(RUN_DIR / 'struct_prereg.json', {})
if len(P13):
    rows = []
    pred_cells = PREREG.get('sim_predictions_gpu_cells', {}).get('cells', {})
    for (cid, scen), g in P13.groupby(['config', 'scenario']):
        d = paired_deltas(g, ['seed'], 'load_delay_ms_per_req')
        lru = g[g.policy == 'LRU'].load_delay_ms_per_req.mean()
        for pol in d.columns:
            m, ci = mean_ci(d[pol])
            rows.append({'config': cid, 'scenario': scen, 'policy': pol, 'lru_ms': lru, 'mean_delta_ms': m, 'ci95_ms': ci,
                         'cells': int(d[pol].notna().sum()), 'cells_better': int((d[pol] < 0).sum()),
                         'sim_predicted_ms': pred_cells.get(f'phase13|{cid}|{scen}', {}).get(pol, np.nan)})
    P13_TABLE = pd.DataFrame(rows)
    atomic_to_csv(P13_TABLE, AGG_DIR / 'phase13_structured.csv')
    display(P13_TABLE.pivot_table(index=['config', 'policy'], columns='scenario', values='mean_delta_ms').round(1))
    cfgs = [c for c in PHASE13_CONFIGS if c in set(P13_TABLE.config)]
    scens = [s for s in STRUCT_SCENARIOS if s in set(P13_TABLE.scenario)]
    pols = [p for p in PHASE13_GPU_POLICIES if p != 'LRU' and p in set(P13_TABLE.policy)]
    fig, axes = plt.subplots(len(cfgs), len(scens), figsize=(4.2 * len(scens), 2.9 * len(cfgs)), squeeze=False, sharey='row')
    for i, cid in enumerate(cfgs):
        for j, scen in enumerate(scens):
            ax = axes[i][j]
            t = P13_TABLE[(P13_TABLE.config == cid) & (P13_TABLE.scenario == scen)].set_index('policy').reindex(pols)
            y = np.arange(len(pols))
            ax.axvline(0, color='#6b7280', lw=1)
            ax.barh(y, t.mean_delta_ms, xerr=t.ci95_ms, color=[policy_color(p) for p in pols], height=0.6, capsize=2)
            ax.scatter(t.sim_predicted_ms, y, marker='|', s=120, color='black', zorder=3, label='simulator prediction')
            if j == 0:
                ax.set_yticks(y, pols)
                ax.invert_yaxis()
            else:
                ax.tick_params(labelleft=False)
            ax.set_title(f'{cid}, {scen}', fontsize=8, loc='left')
            ax.grid(axis='y', visible=False)
            if i == len(cfgs) - 1:
                ax.set_xlabel('Change in load delay vs LRU, ms/req')
    axes[0][0].legend(frameon=False, fontsize=7, loc='lower left')
    fig.suptitle('F15. Structured workloads, every policy from the same warm GPU cache (3 seeds; black tick = '
                 'pre-registered simulator prediction)', fontsize=10, x=0.01, ha='left')
    fig.tight_layout()
    savefig(fig, 'F15_phase13_structured')
else:
    placeholder_figure('F15_phase13_structured', 'F15 structured workloads', 'No Phase 13 replays yet.')

# ---- F16 (Phase 14, exploratory): Phase 7 with a warm GPU cache, next to Phase 7's cold start ----
P14 = RUNS[RUNS.phase == 'phase14'] if HAVE else pd.DataFrame()
P14_TABLE = pd.DataFrame()
if len(P14):
    rows = []
    for ph, sub_ in [('phase7 (cold)', P7), ('phase14 (warm)', P14)]:
        for metric, label in P78_METRICS:
            d = paired_deltas(sub_, ['scenario', 'seed'], metric)
            for pol in d.columns:
                m, ci = mean_ci(d[pol])
                rows.append({'run': ph, 'metric': metric, 'policy': pol, 'mean_delta_ms': m, 'ci95_ms': ci,
                             'cells': int(d[pol].notna().sum()), 'cells_better': int((d[pol] < 0).sum()),
                             'lru_ms': sub_[sub_.policy == 'LRU'][metric].mean()})
    P14_TABLE = pd.DataFrame(rows)
    atomic_to_csv(P14_TABLE, AGG_DIR / 'phase14_warm_vs_cold.csv')
    t = P14_TABLE[P14_TABLE.metric == 'load_delay_ms_per_req']
    display(t.pivot_table(index='policy', columns='run', values='mean_delta_ms').round(2))
    pols = sorted(t.policy.unique())
    fig, ax = plt.subplots(figsize=(8, 3.2))
    y = np.arange(len(pols))
    for k, (run, off, col) in enumerate([('phase7 (cold)', -0.18, '#9ca3af'), ('phase14 (warm)', 0.18, '#1f2937')]):
        s2 = t[t.run == run].set_index('policy').reindex(pols)
        ax.barh(y + off, s2.mean_delta_ms, xerr=s2.ci95_ms, height=0.34, color=col, label=run, capsize=2)
    ax.axvline(0, color='#6b7280', lw=1)
    ax.set_yticks(y, pols)
    ax.invert_yaxis()
    ax.set_xlabel('Change in load delay vs LRU, ms/req (negative is better)')
    ax.legend(frameon=False, fontsize=8)
    ax.grid(axis='y', visible=False)
    fig.suptitle('F16. Phase 7 policies from an empty (cold) vs warm GPU cache, L64x16-eager, 7 scenarios x 3 seeds\n(Phase 7 ran no oracle, so the oracle has a warm bar only)',
                 fontsize=10, x=0.01, ha='left')
    fig.tight_layout()
    savefig(fig, 'F16_phase14_warm_vs_cold')
else:
    placeholder_figure('F16_phase14_warm_vs_cold', 'F16 warm vs cold', 'No Phase 14 replays yet.')

# %% [markdown]
# ---
# # Part 10: Findings and export
# ### 10.1 Auto-written findings
# Every sentence is computed from this run's numbers using the noise-floor decision rule (9.2), so no sentence claims a
# difference smaller than the noise. Edit the wording for the report; keep the numbers.

# %%
def fmt(x, unit='ms'):
    return 'n/a' if x is None or x != x else (f'{x:+.1f} {unit}' if abs(x) < 10 else f'{x:+.0f} {unit}')


def findings_markdown():
    L = [f'# Findings (run `{RUN_DIR.name}`, generated {utc_stamp()})', '',
         f"Setup: {CONFIG['model_id']} @ `{MODEL_REVISION[:10]}`, vLLM {VLLM_VERSION}, {GPU_NAME}, WSL2; "
         f"{CONFIG['duration_s']:.0f} s traces, {CONFIG['prompt_tokens']}/{CONFIG['output_tokens']} tokens, "
         f"pinned memory {'on' if CONFIG['pin_memory'] else 'off'} ({PIN['reason']}).", '']
    v = CHECKS
    L.append(f"**Validity:** {int(v.passed.sum())}/{len(v)} checks passed" +
             ('' if v.passed.all() else ': FAILED ' + '; '.join(v[~v.passed].check)) + '.' if len(v) else '**Validity:** no checks.')
    if len(QUAR):
        for grp, g in QUAR.groupby('group'):
            L += ['', f'**Quarantined replays ({grp}):** {len(g)} replay(s) moved to `replays_quarantine/{grp}/` and rerun '
                     f"({', '.join(g.replay_id)}). Logged reason: {g.reason.iloc[0]}"]
    if len(SLOW):
        by_pol = SLOW.groupby('policy').replay_id.size().sort_values(ascending=False)
        L += ['', f'**Slow loads:** {len(SLOW)} of {len(RUNS)} kept replays have at least one adapter load over {SLOW_LOAD_MS:g} ms '
                 f'(longest {SLOW.max_load_ms.max():.0f} ms); they stay in the data. By policy: ' +
                 ', '.join(f'{p} {n}' for p, n in by_pol.items()) + '. Details in `slow_loads.csv`.']
    if len(CAL_TABLE):
        L += ['', '**Miss cost (paired diagnostic):**']
        for r in CAL_TABLE.itertuples():
            L.append(f'- {r.config}: one load costs **{r.load_ms:.1f} ms** (CI {r.lo:.1f}–{r.hi:.1f}), '
                     f'{r.load_over_step:.0%} of a {r.decode_step_ms:.0f} ms decode step; knee {r.knee_rate} req/s.')
    if len(REGIME):
        L += ['', f'**Regime map ({REGIME_PHASE}):**']
        for r in REGIME.sort_values(['cls', 'lib']).itertuples():
            state = 'above' if r.oracle_above_noise else 'not above'
            L.append(f'- {r.config}: oracle headroom (gain in load delay vs LRU) {r.oracle_gain_ms:.1f} ms/req, A/A floor '
                     f'{r.aa_p95_load_delay_ms:.1f} ms/req ({state} noise); EWMA+admission gains {r.ewma_adm_gain_ms:.1f} ms/req.')
        L.append(f"- Target regime: **{RUN_META.get('target_regime')}**" +
                 (f' (overridden to {TARGET_OVERRIDE})' if TARGET_OVERRIDE else '') + '.')
    if len(VERDICTS):
        L += ['', '**Paired verdicts vs LRU (load delay; decision rule of 9.2):**']
        for (ph, cid), g in VERDICTS.groupby(['phase', 'config']):
            cnt = g.verdict_load_delay_ms_per_req.value_counts().to_dict()
            better = g[g.verdict_load_delay_ms_per_req == 'better']
            L.append(f'- {ph} {cid}: ' + ', '.join(f'{k}: {n}' for k, n in cnt.items()) +
                     ('; better: ' + '; '.join(f'{r.policy} in {r.scenario} ({fmt(r.d_load_delay_ms_per_req, "ms/req")})'
                                               for r in better.itertuples()) if len(better) else ''))
    if len(SLO_TABLE):
        def cap_text(r):
            if r.where == 'below':
                return f'{r.config} {r.policy} below {r.lowest_rate:g} req/s (misses the SLO at every probed rate)'
            if r.where == 'above':
                return f'{r.config} {r.policy} at least {r.highest_rate:g} req/s (meets the SLO at every probed rate)'
            gain = '' if r.gain_vs_LRU_pct != r.gain_vs_LRU_pct else f' ({r.gain_vs_LRU_pct:+.0f}% vs LRU)'
            return f'{r.config} {r.policy} {r.capacity_interpolated:.2f} req/s{gain}'
        L += ['', f'**Capacity at the SLO ({SLO_PHASE}; p95 TTFT ≤ {CONFIG["slo_ttft_factor"]:g} × unloaded):** ' +
              '; '.join(cap_text(r) for r in SLO_TABLE.itertuples()) + '.']
    if len(DRIFT):
        L += ['', f"**Drift recovery** (s after the drift; {CONFIG['recovery_window_s']:.0f} = within the first full window; "
                  "NaN = did not recover): " + '; '.join(
            f'{r.phase} {r.config} {r.scenario} {r.policy} {r.recovery_s_mean:.1f}'
            f'±{0 if r.recovery_s_ci95 != r.recovery_s_ci95 else r.recovery_s_ci95:.1f} '
            f'({r.recovered}/{r.runs})' for r in DRIFT_TABLE[DRIFT_TABLE.scenario.str.startswith('drift')].itertuples()) + '.']
    if len(PQ):
        q = PQ.groupby('predictor')[['brier', 'log_loss', 'topk_precision']].mean()
        L += ['', '**Prediction quality:** ' + '; '.join(f'{p}: Brier {r.brier:.3f}, log-loss {r.log_loss:.3f}, '
                                                         f'top-k precision {r.topk_precision:.2f}' for p, r in q.iterrows()) + '.']
    if len(PTS) > 2 and PTS.sim_demand.std() > 0:
        L += ['', f'**Simulator vs GPU:** r = {np.corrcoef(PTS.sim_demand, PTS.gpu_demand)[0, 1]:.2f} (demand loads), '
                  f'r = {np.corrcoef(PTS.sim_delay, PTS.gpu_delay)[0, 1]:.2f} (load delay) over {len(PTS)} replays.']
    if len(P7_SUMMARY):
        d = P7_SUMMARY[P7_SUMMARY.metric == 'load_delay_ms_per_req']
        L += ['', '**Exploratory signals (phase7, change in load delay vs LRU, mean and 95% CI over paired cells):** ' +
              '; '.join(f'{r.policy} {r.mean_delta_ms:+.1f} ± {r.ci95_ms:.1f} ms/req (better in {r.cells_better}/{r.cells})'
                        for r in d.sort_values('mean_delta_ms').itertuples()) + '.']
    if len(P8_TABLE):
        lru = P8_TABLE[P8_TABLE.policy == 'LRU'].set_index('rate').load_delay_ms_per_req
        L += ['', f'**Rate probe (phase8 + phase10, {P8_SEEDS} seed(s), two skewed scenarios; change in load delay vs LRU per rate):** LRU ' +
              ', '.join(f'{v:.1f}' for v in lru) + f" ms/req at {', '.join(f'{x:g}' for x in lru.index)} req/s; " +
              '; '.join(f'{pol} ' + ', '.join(f'{v:+.1f}' for v in g.sort_values('rate').d_load_delay_ms_per_req)
                        for pol, g in P8_TABLE[P8_TABLE.policy != 'LRU'].groupby('policy')) +
              '.']
    if len(P11_TABLE):
        t2 = P11_TABLE[P11_TABLE.slo_factor == CONFIG['slo_ttft_factor']]
        L += ['', f'**Capacity at the SLO with signals (phase11, {t2.seed.nunique()} seeds, p95 TTFT ≤ '
                  f"{CONFIG['slo_ttft_factor']:g} × unloaded; req/s per seed, '<' = below the lowest probed rate, '>' = above the "
                  'highest):** ' + '; '.join(
                      f"{pol} " + ', '.join(f'{r.capacity_interpolated:.2f}' if r.where == 'within' else
                                            ('<' if r.where == 'below' else '>') + f'{(r.lowest_rate if r.where == "below" else r.highest_rate):g}'
                                            for r in g.sort_values('seed').itertuples())
                      for pol, g in t2.groupby('policy')) + '.']
    if len(P12_TABLE):
        t = P12_TABLE[P12_TABLE.metric == 'load_delay_ms_per_req']
        L += ['', '**Signals across the regime map (phase12; change in load delay vs LRU, mean ± 95% CI, cells better; '
                  'oracle headroom from phase2):**']
        for cid, g in t.groupby('config'):
            og = g.oracle_gain_ms.iloc[0] if 'oracle_gain_ms' in g else np.nan
            L.append(f'- {cid} (oracle headroom {og:.1f} ms/req): ' + '; '.join(
                f'{r.policy} {r.mean_delta_ms:+.1f} ± {r.ci95_ms:.1f} ({r.cells_better}/{r.cells})'
                for r in g.sort_values('mean_delta_ms').itertuples()))
    if len(P14_TABLE):
        t = P14_TABLE[P14_TABLE.metric == 'load_delay_ms_per_req']
        L += ['', '**Warm vs cold GPU cache (phase14 vs phase7, change in load delay vs LRU, mean ± 95% CI, cells better):** ' +
              '; '.join(f'{pol}: cold {g[g.run.str.startswith("phase7")].mean_delta_ms.iloc[0]:+.1f}, warm '
                        f'{g[g.run.str.startswith("phase14")].mean_delta_ms.iloc[0]:+.1f} ± {g[g.run.str.startswith("phase14")].ci95_ms.iloc[0]:.1f} '
                        f'({g[g.run.str.startswith("phase14")].cells_better.iloc[0]}/{g[g.run.str.startswith("phase14")].cells.iloc[0]})'
                        for pol, g in t.groupby('policy') if g.run.nunique() == 2) +
              f". LRU load delay: cold {t[t.run.str.startswith('phase7')].lru_ms.iloc[0]:.1f}, warm "
              f"{t[t.run.str.startswith('phase14')].lru_ms.iloc[0]:.1f} ms/req."]
    if len(P13_TABLE):
        L += ['', '**Structured workloads (phase13, warm cache; change in load delay vs LRU, mean ± 95% CI over 3 seeds, '
                  'seeds better; [simulator prediction]):**']
        for (cid, scen), g in P13_TABLE.groupby(['config', 'scenario']):
            L.append(f'- {cid} {scen} (LRU {g.lru_ms.iloc[0]:.1f} ms/req): ' + '; '.join(
                f'{r.policy} {r.mean_delta_ms:+.1f} ± {r.ci95_ms:.1f} ({r.cells_better}/{r.cells}) [{r.sim_predicted_ms:+.1f}]'
                for r in g.sort_values('mean_delta_ms').itertuples()))
    if TUNED:
        L += ['', f"**Tuned on held-out seeds:** {TUNED['values']}; held-out log-loss {TUNED['heldout_logloss']}."]
    if SEL:
        L += ['', f"**GPU policies (fixed before GPU results):** {SEL['gpu_policies']}. {SEL['why']['best_learned']}."]
    L += ['', '**Limitations:** synthetic untrained adapters (shape-matched); fixed 64/16 token lengths; Azure functions as '
          'adapter stand-ins, time-compressed and thinned; async scheduling off; one consumer GPU under WSL2 with pinned memory '
          f"{'on' if CONFIG['pin_memory'] else 'off'} ({PIN['reason']}), so load costs are an upper bound on a native Linux "
          "server's; vLLM 0.32 loads adapters synchronously on the engine thread (future work: overlapped prefetch on a "
          'separate CUDA stream); R1, admission and Freq-retain steer the LRU victim with touches; sign tests treat cells as independent.']
    return '\n'.join(L)


FINDINGS = findings_markdown()
atomic_write_text(RUN_DIR / 'findings.md', FINDINGS)
display(Markdown(FINDINGS))

# %% [markdown]
# ### 10.2 Report and slides (checklist)
# * Open with the regime map (F2): "below X ms per load prefetching is pointless; above it, prediction raises SLO capacity by Y%" (F3).
# * Then the target-regime comparison (F4–F6, predictors, frequency baseline, admission), drift (F7), prediction quality (F8),
#   factor sweeps (F10), and how far to trust the simulator (F9).
# * Midterm-review fixes: describe only predictors actually run; the per-tick EWMA formula; define R1, admission and the oracle
#   on a slide; one-line takeaway under every chart (the figure titles are written that way); the bursty TTFT tail is queueing
#   during bursts; correct timeline and typos.
# * Limitations: as at the end of `findings.md`.
#
# ### 10.3 Export
# Zips the run folder (config, environment, `requirements.lock`, calibration, plan, traces, replays, aggregate CSVs, figures,
# findings; **no adapter weights**, which regenerate from seeds) into `LAB/<run>_bundle.zip`, and copies it to
# `$LORA_CACHE_BACKUP_DIR` if that is set. Git ignores the bundle: the run folder itself is committed, except `aggregate/`, which
# this notebook rebuilds. The executed notebooks of every preset are in `<run>/executed/` (written by `scripts/run_preset.sh`).

# %%
lock = REPO / 'requirements.lock'
if lock.exists():
    shutil.copy2(lock, RUN_DIR / 'requirements.lock')
bundle = LAB / f'{RUN_DIR.name}_bundle.zip'
tmp_bundle = bundle.with_name(bundle.name + '.tmp')
with zipfile.ZipFile(tmp_bundle, 'w', compression=zipfile.ZIP_DEFLATED) as zf:
    for path in sorted(RUN_DIR.rglob('*')):
        if path.is_file() and path.suffix not in ('.safetensors', '.tmp'):
            zf.write(path, Path(RUN_DIR.name) / path.relative_to(RUN_DIR))
os.replace(tmp_bundle, bundle)
print('Bundle:', bundle, f'({bundle.stat().st_size / 1e6:.1f} MB)')
if BACKUP_DIR:
    BACKUP_DIR.mkdir(parents=True, exist_ok=True)
    shutil.copy2(bundle, BACKUP_DIR / bundle.name)
    print('Copied to', BACKUP_DIR / bundle.name)
print('Figures:', sorted(p.name for p in FIG_DIR.glob('F*.png')))
