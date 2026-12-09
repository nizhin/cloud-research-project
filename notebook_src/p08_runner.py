# %% [markdown]
# ---
# # Part 8: Experiment phases and runner
# ### 8.1 Phases
# Each replay = 60 s trace + ≈ 5 s overhead. Every policy in a cell replays the **identical** trace; replays of one configuration
# run in a seeded shuffled order, so slow GPU drift cannot favour one policy.
#
# | Phase | Configurations | Scenarios | Seeds | Policies | Replays |
# |---|---|---|---|---|---|
# | smoke | S8x2 | drift_abrupt (+ 2-rate SLO probe) | 0 | LRU, LRU A/A, Freq-retain, EWMA+R1, EWMA+admission, Markov+admission, LogReg+admission, Oracle+admission | ≈ 12 |
# | 1 (gate) | S8x2, M8x2, L8x2 | – | – | diagnostic (20 paired trials) + calibration; headroom estimate | 0 |
# | 2 (regime map) | 9 = 3 classes × 3 library sizes | skewed_steady, skewed_bursty | 3 | LRU, LRU A/A, EWMA+admission, Oracle+admission (+ naive EWMA in S8x2) | 222 |
# | 3 (target) | target regime | all 7 | 3 | the 6 GPU policies of 5.3 | ≤ 126 |
# | 4 (SLO) | target + midterm-like (S8x2) | slo_scenario × 6 rates | 1 | LRU, best learned+admission, EWMA+R1, Oracle+admission | 48 |
# | 5 (sweeps) | target (+ 12.5% slots, + CUDA graphs) | 17 sweep points; skewed_steady/bursty | 2–3 | see 5.4 | ≈ 200 |
#
# **Target regime** (fixed rule, applied automatically at the end of Phase 2): the configuration with the largest median oracle gain
# in load delay whose gain exceeds **that configuration's** A/A 95th percentile; ties go to the smaller library. Written to
# `config.json`; `TARGET_OVERRIDE` replaces it.
#
# ### 8.2 Reading results back
# Every analysis reads only saved files, so it can run at any time, even mid-phase. Aggregate CSVs in `aggregate/` are rebuilt from
# `replays/` and never edited in place.

# %%
REPLAY_DIR = RUN_DIR / 'replays'
PLAN_PATH = RUN_DIR / 'plan.json'
PROGRESS_PATH = RUN_DIR / 'progress.json'
AGG_DIR = RUN_DIR / 'aggregate'


# Replay storage. While a phase runs, each replay is a folder replays/<phase>/<config>/<scenario>/s<seed>/<policy>/r<repeat>/,
# written atomically and marked DONE, so a crash never leaves half a replay. When the phase completes, pack_phase() moves its
# folders into one archive, replays/<phase>.zip, with the same paths inside, and deletes the folders. The readers below look in
# the folder first, then in the archive, so a replay rerun after packing (for example after quarantine) replaces the packed copy.
def replay_folder(rid):
    return REPLAY_DIR / rid


_PACKS = {}


def _pack(phase):
    """(ZipFile, member names) of replays/<phase>.zip, or None; reopened when the archive changes."""
    path = REPLAY_DIR / f'{phase}.zip'
    if not path.exists():
        if phase in _PACKS:
            _PACKS.pop(phase)[1].close()
        return None
    # The process id is part of the key: a worker forked by run_parallel must open its own handle, because a shared file
    # offset makes concurrent reads from parent and child return the wrong member.
    key = (path.stat().st_mtime_ns, path.stat().st_size, os.getpid())
    hit = _PACKS.get(phase)
    if hit is None or hit[0] != key:
        if hit and hit[0][2] == os.getpid():
            hit[1].close()
        z = zipfile.ZipFile(path)
        hit = _PACKS[phase] = (key, z, set(z.namelist()))
    return hit[1], hit[2]


def replay_bytes(rid, name):
    f = replay_folder(rid) / name
    if f.exists():
        return f.read_bytes()
    pk = _pack(rid.split('/')[0])
    if pk and f'{rid}/{name}' in pk[1]:
        return pk[0].read(f'{rid}/{name}')
    raise FileNotFoundError(f'{rid}/{name}')


def is_done(rid):
    if (replay_folder(rid) / 'DONE').exists():
        return True
    pk = _pack(rid.split('/')[0])
    return bool(pk) and f'{rid}/DONE' in pk[1]


def replay_csv(rid, name):
    """One of a replay's CSVs (requests, activations, decisions); None if it is empty (no rows and no header)."""
    b = replay_bytes(rid, f'{name}.csv')
    if len(b) <= 1:
        return None
    try:
        return pd.read_csv(io.BytesIO(b))
    except pd.errors.EmptyDataError:
        return None


def replay_summary(rid):
    return json.loads(replay_bytes(rid, 'summary.json'))


def replay_predictions(rid):
    return np.load(io.BytesIO(replay_bytes(rid, 'predictions.npz')))


def done_replay_ids():
    """Every finished replay, packed or not, in path order."""
    ids = {str(d.parent.relative_to(REPLAY_DIR)) for d in REPLAY_DIR.rglob('DONE')}
    for z in REPLAY_DIR.glob('*.zip'):
        ids |= {n[:-len('/DONE')] for n in _pack(z.stem)[1] if n.endswith('/DONE')}
    return sorted(ids, key=lambda rid: rid.split('/'))


def _rewrite_pack(phase, drop=(), add=()):
    """Write replays/<phase>.zip again: the old members minus the replays in `drop` and minus those being added, plus the files of
    the replay folders in `add`. The new archive is checked before it replaces the old one."""
    path, tmp = REPLAY_DIR / f'{phase}.zip', REPLAY_DIR / f'{phase}.zip.tmp'
    add_ids = {str(f.relative_to(REPLAY_DIR)) for f in add}
    skip = set(drop) | add_ids
    old = _pack(phase)
    with zipfile.ZipFile(tmp, 'w', compression=zipfile.ZIP_DEFLATED, compresslevel=9) as zo:
        if old:
            for n in sorted(old[1]):
                if n.rsplit('/', 1)[0] not in skip:
                    zo.writestr(old[0].getinfo(n), old[0].read(n))
        for f in add:
            for q in sorted(f.iterdir()):
                if q.is_file():
                    zo.write(q, str(q.relative_to(REPLAY_DIR)))
    with zipfile.ZipFile(tmp) as zt:
        bad, names = zt.testzip(), set(zt.namelist())
    missing = [rid for rid in add_ids if f'{rid}/DONE' not in names]
    if bad or missing:
        tmp.unlink()
        raise RuntimeError(f'packing {phase} failed: corrupt member {bad}, missing {missing[:3]}')
    if phase in _PACKS:
        _PACKS.pop(phase)[1].close()
    os.replace(tmp, path)
    return names


def pack_phase(phase):
    """Move the finished replay folders of a phase into replays/<phase>.zip and delete them. Returns the number packed."""
    src = REPLAY_DIR / phase
    folders = sorted((d.parent for d in src.rglob('DONE')), key=lambda f: f.parts) if src.exists() else []
    if not folders:
        return 0
    _rewrite_pack(phase, add=folders)
    for f in folders:
        shutil.rmtree(f)
    for d in sorted((d for d in src.rglob('*') if d.is_dir()), key=lambda d: -len(d.parts)):
        if not any(d.iterdir()):
            d.rmdir()
    if not any(src.iterdir()):
        src.rmdir()
    print(f'{phase}: packed {len(folders)} replays into replays/{phase}.zip')
    return len(folders)


def pack_completed_phases():
    """Pack every phase whose <phase>_complete.json exists and that still has replay folders."""
    for d in sorted(p for p in REPLAY_DIR.iterdir() if p.is_dir()) if REPLAY_DIR.exists() else []:
        if (RUN_DIR / f'{d.name}_complete.json').exists():
            pack_phase(d.name)


QUARANTINE_DIR = RUN_DIR / 'replays_quarantine'


def quarantine_replay(rid, group, reason):
    """Move a finished replay to replays_quarantine/<group>/<rid>/ so the next resume of its phase reruns it, and record why.
    For machine faults only (for example WSL stalls that slow adapter loads), never because a policy did badly. Part 9.1 lists
    every quarantined replay, checks that each was rerun, and findings.md reports them."""
    src = replay_folder(rid)
    if not is_done(rid):
        raise FileNotFoundError(f'{rid} is not a finished replay')
    dest = QUARANTINE_DIR / group / rid
    dest.parent.mkdir(parents=True, exist_ok=True)
    if (src / 'DONE').exists():
        shutil.move(str(src), str(dest))
    else:                                  # packed: extract its files, then drop it from the archive
        phase = rid.split('/')[0]
        z, names = _pack(phase)
        dest.mkdir()
        for n in sorted(names):
            if n.rsplit('/', 1)[0] == rid:
                (dest / n.rsplit('/', 1)[1]).write_bytes(z.read(n))
        _rewrite_pack(phase, drop=[rid])
    with open(QUARANTINE_DIR / group / 'README.txt', 'a', encoding='utf-8') as f:
        f.write(f'{utc_stamp()} {rid}: {reason}\n')
    done = RUN_DIR / f"{rid.split('/')[0]}_complete.json"
    if done.exists():
        os.replace(done, QUARANTINE_DIR / group / done.name.replace('.json', '.prev.json'))
    print(f'quarantined {rid} → {dest.relative_to(RUN_DIR)}; resume its phase to rerun it')


def load_runs():
    """One row per completed replay: its summary.json, from its folder or from the phase archive."""
    rows = [replay_summary(rid) for rid in done_replay_ids()]
    df = pd.DataFrame(rows)
    if len(df):
        df['cell'] = df['phase'] + '|' + df['config'] + '|' + df['scenario'] + '|' + df['seed'].astype(str)
    return df


def load_replay_table(name, runs=None):
    """Concatenate one per-replay CSV (requests / activations / decisions) over completed replays."""
    runs = load_runs() if runs is None else runs
    frames = []
    for r in runs.itertuples():
        try:
            f = replay_csv(r.replay_id, name)
        except FileNotFoundError:
            continue
        if f is not None:
            frames.append(f.assign(replay_id=r.replay_id, phase=r.phase, config=r.config, scenario=r.scenario,
                                   seed=r.seed, policy=r.policy, repeat=r.repeat))
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def build_aggregates():
    runs = load_runs()
    if len(runs):
        atomic_to_csv(runs, AGG_DIR / 'runs.csv')
        for name in ('requests', 'activations', 'decisions'):
            t = load_replay_table(name, runs)
            if len(t):
                atomic_to_csv(t, AGG_DIR / f'{name}.csv')
    return runs


def noise_floor(runs, metrics=('load_delay_ms_per_req', 'ttft_mean_ms', 'ttft_p95_ms', 'demand_per100', 'e2e_mean_ms')):
    """Per configuration: the 95th percentile of |Δ| between repeated LRU replays of the same cell (the A/A runs)."""
    lru = runs[runs.policy == 'LRU']
    a, b = lru[lru.repeat == 0].set_index('cell'), lru[lru.repeat == 1].set_index('cell')
    common = a.index.intersection(b.index)
    if not len(common):
        return pd.DataFrame()
    d = (b.loc[common, list(metrics)] - a.loc[common, list(metrics)]).abs()
    d['config'] = a.loc[common, 'config']
    q = CONFIG['noise_quantile']
    out = d.groupby('config')[list(metrics)].quantile(q)
    out['aa_pairs'] = d.groupby('config').size()
    return out


def paired_deltas(runs, metrics=('load_delay_ms_per_req', 'ttft_mean_ms', 'ttft_p95_ms', 'ttft_p99_ms', 'e2e_mean_ms',
                                 'demand_per100', 'hit_at_arrival', 'wasted_MB')):
    """Each non-baseline replay minus LRU (repeat 0) on the identical trace (same phase, configuration, scenario, rate, seed)."""
    base = runs[(runs.policy == 'LRU') & (runs.repeat == 0)][['cell'] + list(metrics)]
    other = runs[~((runs.policy == 'LRU') & (runs.repeat == 0))]
    out = other.merge(base, on='cell', how='left', suffixes=('', '_lru'))
    for m in metrics:
        out['d_' + m] = out[m] - out[m + '_lru']
    return out[out[metrics[0] + '_lru'].notna()]


def regime_table(runs):
    """Per configuration (Phase 2 data, or smoke): median oracle and EWMA+admission gains in load delay vs the A/A floor."""
    pr = paired_deltas(runs)
    nf = noise_floor(runs)
    rows = []
    for cid, g in pr.groupby('config'):
        row = {'config': cid, **{k: parse_config(cid)[k] for k in ('cls', 'lib', 'slots', 'mode')}}
        for pol, tag in [('Oracle+admission', 'oracle'), ('EWMA+admission', 'ewma_adm')]:
            x = g[(g.policy == pol)]
            row[f'{tag}_gain_ms'] = -x.d_load_delay_ms_per_req.median() if len(x) else np.nan
            row[f'{tag}_gain_ttft_ms'] = -x.d_ttft_mean_ms.median() if len(x) else np.nan
        row['aa_p95_load_delay_ms'] = nf.loc[cid, 'load_delay_ms_per_req'] if cid in nf.index else np.nan
        row['aa_p95_ttft_mean_ms'] = nf.loc[cid, 'ttft_mean_ms'] if cid in nf.index else np.nan
        c = CAL.get(cid, {})
        row['load_ms'], row['load_over_step'] = c.get('load_ms', np.nan), c.get('load_over_step', np.nan)
        row['lru_load_delay_ms'] = g.load_delay_ms_per_req_lru.median()
        row['captured_share'] = row['ewma_adm_gain_ms'] / row['oracle_gain_ms'] if row['oracle_gain_ms'] > 0 else np.nan
        row['oracle_above_noise'] = bool(row['oracle_gain_ms'] > row['aa_p95_load_delay_ms'])
        rows.append(row)
    return pd.DataFrame(rows)


def choose_target_regime(runs):
    t = regime_table(runs[runs.phase == 'phase2'])
    ok = t[t.oracle_above_noise]
    if not len(ok):
        return None, t
    best = ok.sort_values(['oracle_gain_ms', 'lib'], ascending=[False, True]).iloc[0]
    return best.config, t


def validity_checks(runs, cal=None):
    """m3 §7.1, read before any latency. A failed check means the measurement is wrong, not that a policy is bad."""
    cal = CAL if cal is None else cal
    checks = []

    def check(name, passed, detail=''):
        checks.append({'check': name, 'passed': bool(passed), 'detail': detail})

    if len(runs):
        check('every request completed', (runs.completed == runs.requests).all(),
              f'{int((runs.requests - runs.completed).sum())} incomplete')
        check('every request produced exactly output_tokens tokens', runs.tokens_ok.astype(bool).all())
        check('no CPU/disk adapter reloads during replays', runs.cpu_reloads.sum() == 0, f'{int(runs.cpu_reloads.sum())} reloads')
        check('GPU never held more adapters than slots', (runs.max_resident <= runs.slots).all())
        check('LRU and Freq-retain made zero prefetches',
              (runs[runs.policy.isin(['LRU', 'Freq-retain'])].prefetch_loads == 0).all())
        check('every prefetch classified useful or wasted',
              (runs.useful_prefetches + runs.wasted_prefetches == runs.prefetch_loads).all())
        check('identical traces across policies in each cell', runs.groupby('cell').trace_hash.nunique().eq(1).all())
        check('every cell has an LRU baseline',
              runs.groupby('cell').apply(lambda g: bool(((g.policy == 'LRU') & (g.repeat == 0)).any()), include_groups=False).all())
    for cid in sorted({*runs.get('config', pd.Series(dtype=str))} | set(cal)):
        c = cal.get(cid, {})
        for x in c.get('diag_checks', []):
            check(f'[{cid}] {x["check"]}', x['passed'])
        if 'knee_rate' in c:
            check(f'[{cid}] calibration knee inside the probed range', c.get('knee_inside_probed_range', False),
                  f"knee {c['knee_rate']} req/s")
    prog = read_json(PROGRESS_PATH, {})
    check('no failed replays outstanding', not prog.get('failed'), ', '.join(prog.get('failed', [])[:5]))
    return pd.DataFrame(checks)

# %% [markdown]
# ### 8.3 Plan, progress, watchdog and runner (the safeguards of 1.2)

# %%
def replay_id(phase, cid, scenario, seed, policy, repeat=0):
    return f'{phase}/{cid}/{scenario}/s{seed}/{policy}/r{repeat}'


def rows_for(phase, cid, scenarios, seeds, policies, level='moderate', aa=False, extra=None):
    out = []
    for s in scenarios:
        for sd in seeds:
            for pol in policies:
                out.append({'id': replay_id(phase, cid, s, sd, pol), 'phase': phase, 'config': cid, 'scenario': s,
                            'seed': sd, 'policy': pol, 'repeat': 0, 'level': level, **(extra or {})})
            if aa:
                for r in range(1, CONFIG['aa_repeats'] + 1):
                    out.append({'id': replay_id(phase, cid, s, sd, 'LRU', r), 'phase': phase, 'config': cid, 'scenario': s,
                                'seed': sd, 'policy': 'LRU', 'repeat': r, 'level': level, **(extra or {})})
    return out


def slo_rows(phase, cid, policies, fracs, seed=0):
    out = []
    for f in fracs:
        scen = f"{CONFIG['slo_scenario']}@x{f:g}"
        out += rows_for(phase, cid, [scen], [seed], policies, level=float(f), extra={'kind': 'slo', 'rate_frac': float(f)})
    return out


def target_regime():
    if TARGET_OVERRIDE:
        return TARGET_OVERRIDE
    t = RUN_META.get('target_regime')
    if not t:
        raise RuntimeError('No target regime yet: Phase 2 must finish first (or set TARGET_OVERRIDE).')
    return t


PHASE7_GPU_POLICIES = ['LRU', 'MarkovW+idle', 'Look50+idle', 'Look100+admission']
PHASE8_GPU_POLICIES = ['LRU', 'Look50+admission', 'Look100+admission', 'MarkovW+idle']
PHASE8_SCENARIOS = ['skewed_steady', 'skewed_bursty']
PHASE8_RATE_FRACS = [1.0, 1.5, 2.0, 3.0]
PHASE9_GPU_POLICIES = ['LRU', 'LogReg', 'LogReg+R1', 'LogReg+admission']
PHASE10_SEEDS = [1, 2]
PHASE11_GPU_POLICIES = ['LRU', 'Look50+admission', 'MarkovW+idle', 'Oracle+admission']
PHASE11_RATE_FRACS = [0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0]
PHASE12_SCENARIOS = ['skewed_steady', 'skewed_bursty']
PHASE13_CONFIGS = ['L64x16-eager', 'L32x8-eager', 'M64x16-eager']
PHASE13_GPU_POLICIES = ['LRU', 'Oracle+admission', 'Look50+admission', 'MarkovW+idle', 'Pop+idle', 'Gap+idle', 'Succ+idle',
                        'LogRegG+idle']
PHASE14_GPU_POLICIES = ['LRU', 'Oracle+admission', 'Look100+admission', 'Look50+idle', 'MarkovW+idle']


def build_phase(phase):
    seeds = CONFIG['seeds']
    if phase == 'smoke':
        pols = list(dict.fromkeys(['LRU', 'Freq-retain', 'EWMA+R1', 'EWMA+admission', 'Markov+admission', 'LogReg+admission',
                                   GPU_POL['best_learned'], 'Oracle+admission']))
        rows = rows_for('smoke', SMOKE_CONFIG, ['drift_abrupt'], [0], pols, aa=True)
        rows += slo_rows('smoke', SMOKE_CONFIG, ['LRU', 'Oracle+admission'], [0.5, 1.5])
        groups = [rows]
    elif phase == 'phase2':
        groups = []
        for cid in GRID_CONFIGS:
            pols = GPU_POL['phase2_policies'] + (['EWMA'] if cid == GPU_POL['phase2_naive_config'] else [])
            groups.append(rows_for('phase2', cid, ['skewed_steady', 'skewed_bursty'], seeds, pols, aa=True))
    elif phase == 'phase3':
        t = target_regime()
        groups = [rows_for('phase3', t, scenarios_for(parse_config(t)['lib']), seeds, GPU_POL['gpu_policies'])]
    elif phase == 'phase4':
        groups = [slo_rows('phase4', cid, GPU_POL['phase4_policies'], CONFIG['slo_rate_fracs'])
                  for cid in dict.fromkeys([target_regime(), MIDTERM_LIKE])]
    elif phase == 'phase5':
        t = parse_config(target_regime())
        tid = t['id']
        small = config_id(t['cls'], t['lib'], slots_for(t['lib'], CONFIG['slot_fraction_small']), t['mode'])
        graphs = config_id(t['cls'], t['lib'], t['slots'], 'cuda_graphs')
        two = ['skewed_steady', 'skewed_bursty']
        groups = [rows_for('phase5', tid, SWEEP_SCENARIOS, CONFIG['sweep_seeds'], GPU_POL['phase5_policies'])
                  + rows_for('phase5', tid, two, seeds, GPU_POL['phase5_idle_policies'], extra={'block': 'idle'})]
        if small != tid:
            groups.append(rows_for('phase5', small, two, seeds, GPU_POL['phase2_policies'], aa=True, extra={'block': 'slots_small'}))
        groups.append(rows_for('phase5', graphs, two, seeds, GPU_POL['phase2_policies'], aa=True, extra={'block': 'cuda_graphs'}))
    elif phase == 'phase6':
        # Exploratory, added after Phases 2-5 (not part of the pre-registered plan; report it as exploratory).
        # (a) The learned policies selected for the GPU barely acted in Phase 3 (admission / idle rules block nearly every
        #     prefetch), so run the same predictor with less conservative rules on the target regime.
        # (b) The Azure 2021 trace has no window with 64 active functions, so it never ran in Phase 3. Run it on the largest
        #     class-L library where it is usable.
        t = target_regime()
        explore = ['LRU', 'Markov', 'Markov+R1', 'EWMA']
        groups = [rows_for('phase6', t, scenarios_for(parse_config(t)['lib']), seeds, explore)]
        az_cfgs = [c for c in GRID_CONFIGS if parse_config(c)['cls'] == parse_config(t)['cls'] and azure_ok(parse_config(c)['lib'])]
        if az_cfgs:
            az = max(az_cfgs, key=lambda c: parse_config(c)['lib'])
            pols = list(dict.fromkeys(GPU_POL['gpu_policies'] + ['Markov', 'Markov+R1']))
            groups.append(rows_for('phase6', az, ['azure_2021'], seeds, pols, aa=True, extra={'block': 'azure'}))
    elif phase == 'phase7':
        # Exploratory, added after Phase 6 (report as exploratory). Realistic versions of signals LRU lacks, chosen in the
        # simulator (Part 4.2): warm-started transition predictor (MarkovW) and upstream lookahead (Look50, Look100).
        # Seven scenarios: the target regime's six synthetic ones plus the cycle positive control.
        t = target_regime()
        scen = [s for s in scenarios_for(parse_config(t)['lib']) if s != 'azure_2021'] + ['sweep_cycle_0.9']
        groups = [rows_for('phase7', t, scen, seeds, PHASE7_GPU_POLICIES)]
    elif phase == 'phase8':
        # Exploratory, added after Phase 7 (report as exploratory). Does the Phase 7 gain hold under heavier load? Rate probe on
        # the target regime at 1, 1.5, 2 and 3 times the knee, two scenarios, seed 0. The simulator predicts that the gain of
        # lookahead with the admission rule shrinks as load rises, because every synchronous load stalls all requests in flight.
        t = target_regime()
        groups = [[row for scen in PHASE8_SCENARIOS for f in PHASE8_RATE_FRACS
                   for row in rows_for('phase8', t, [f'{scen}@x{f:g}'], [0], PHASE8_GPU_POLICIES, level=float(f),
                                       extra={'kind': 'slo', 'rate_frac': float(f), 'block': 'rate_probe'})]]
    elif phase == 'phase9':
        # Added after Phase 8 (report as a follow-up, not pre-registered). The proposal's third predictor, online logistic
        # regression, was tuned in the simulator but lost the GPU selection to Markov+idle, so it never ran on the GPU. Run it
        # on the Phase 3 cells (same configuration, scenarios, seeds and traces) with the same rules Phase 6 gave Markov and EWMA.
        t = target_regime()
        groups = [rows_for('phase9', t, scenarios_for(parse_config(t)['lib']), seeds, PHASE9_GPU_POLICIES)]
    elif phase == 'phase10':
        # Exploratory (night 3). Phase 8 ran one seed; this adds seeds 1 and 2 of the same cells, so the rate probe gets a CI.
        t = target_regime()
        groups = [[row for scen in PHASE8_SCENARIOS for f in PHASE8_RATE_FRACS
                   for row in rows_for('phase10', t, [f'{scen}@x{f:g}'], PHASE10_SEEDS, PHASE8_GPU_POLICIES, level=float(f),
                                       extra={'kind': 'slo', 'rate_frac': float(f), 'block': 'rate_probe'})]]
    elif phase == 'phase11':
        # Exploratory (night 3). Capacity at the SLO, redone: Phase 4 had one seed, rates only up to 2 x the knee (status item
        # 5) and none of the Phase 7 policies. Rates 0.5 to 4 x the knee (1 to 8 req/s on L64x16), 3 seeds.
        t = target_regime()
        groups = [[row for f in PHASE11_RATE_FRACS
                   for row in rows_for('phase11', t, [f"{CONFIG['slo_scenario']}@x{f:g}"], seeds, PHASE11_GPU_POLICIES,
                                       level=float(f), extra={'kind': 'slo', 'rate_frac': float(f)})]]
    elif phase == 'phase12':
        # Exploratory (night 3). Do the Phase 7 gains follow miss cost like the oracle headroom does? The Phase 7 policies on
        # every other regime-map configuration, Phase 2's two scenarios and three seeds. Settings stay as tuned on the target.
        t = target_regime()
        groups = [rows_for('phase12', cid, PHASE12_SCENARIOS, seeds, PHASE7_GPU_POLICIES) for cid in GRID_CONFIGS if cid != t]
    elif phase == 'phase13':
        # Exploratory (added 9 Dec; plan and predictions in struct_prereg.json). Structured workloads (section 2.2b) with the
        # history predictors of section 4.3, every policy starting from the same warm GPU cache (prime_for).
        groups = [rows_for('phase13', cid, STRUCT_SCENARIOS, seeds, PHASE13_GPU_POLICIES, extra={'warm': True})
                  for cid in PHASE13_CONFIGS]
    elif phase == 'phase14':
        # Exploratory (added 9 Dec). Phase 7 again with a warm GPU cache for every policy: Phases 1-12 started each replay
        # with an empty cache, which the simulator shows inflates the gains of warm-started predictors (MarkovW).
        t = target_regime()
        scen = [s for s in scenarios_for(parse_config(t)['lib']) if s != 'azure_2021'] + ['sweep_cycle_0.9']
        groups = [rows_for('phase14', t, scen, seeds, PHASE14_GPU_POLICIES, extra={'warm': True})]
    else:
        raise ValueError(phase)
    rng = random.Random(f"{CONFIG['seed']}-{phase}")
    out = []
    for g in groups:
        g = list({r['id']: r for r in g}.values())       # an id can appear once (e.g. idle block reuses LRU cells)
        rng.shuffle(g)
        out += g
    return out


def ensure_plan(phase):
    """plan.json is written once per phase and reloaded afterwards: the order and traces never change on resume."""
    plan = read_json(PLAN_PATH, {})
    if phase not in plan:
        plan[phase] = {'created_utc': utc_stamp(), 'replays': build_phase(phase)}
        atomic_write_json(PLAN_PATH, plan)
    return plan[phase]['replays']


class Progress:
    def __init__(self):
        self.d = read_json(PROGRESS_PATH, {'attempts': {}, 'hard_failures': {}, 'failed': [], 'durations': []})
        self.d.setdefault('hard_failures', {})

    def save(self, phase=None, plan=None, current=None, extra_s=0.0):
        d = self.d
        if plan is not None:
            done = sum(is_done(r['id']) for r in plan)
            remaining = len(plan) - done
            mean_s = float(np.mean(d['durations'][-30:])) if d['durations'] else CONFIG['duration_s'] + 5
            d.update(phase=phase, total=len(plan), done=done, remaining=remaining,
                     eta_min=round((remaining * mean_s + extra_s) / 60, 1), mean_replay_s=round(mean_s, 1))
        d.update(current=current, updated_utc=utc_stamp())
        atomic_write_json(PROGRESS_PATH, d)
        lines = [f"run {RUN_DIR.name} | phase {d.get('phase')} | updated {d['updated_utc']}",
                 f"done {d.get('done')}/{d.get('total')}  remaining {d.get('remaining')}  ETA {d.get('eta_min')} min  "
                 f"(mean replay {d.get('mean_replay_s')} s)",
                 f"current: {current}", f"failed ({len(d['failed'])}): " + ', '.join(d['failed']),
                 f"last error: {d.get('last_error', '')}"]
        atomic_write_text(RUN_DIR / 'progress.txt', '\n'.join(lines) + '\n')


PROGRESS = Progress()


class Watchdog:
    """Ends the process (os._exit) if the armed task runs past its deadline, so the supervisor loop restarts the notebook."""

    def __init__(self):
        self.deadline, self.what, self.folder = None, None, None
        threading.Thread(target=self._loop, daemon=True, name='watchdog').start()

    def arm(self, what, seconds, folder=None):
        self.what, self.folder, self.deadline = what, folder, time.time() + seconds

    def disarm(self):
        self.deadline = None

    def _loop(self):
        while True:
            time.sleep(2)
            if self.deadline and time.time() > self.deadline:
                msg = f'watchdog: {self.what} exceeded its time limit at {utc_stamp()}; ending the process'
                try:
                    if self.folder:
                        atomic_write_text(Path(self.folder) / 'error.txt', msg + '\n')
                    PROGRESS.d['last_error'] = msg
                    PROGRESS.save(current=self.what)
                except Exception:
                    pass
                print(msg, flush=True)
                os._exit(86)


WATCHDOG = Watchdog() if PLAN_PRESET in GPU_PRESETS else None
LAB_ENGINE = None
ENGINE_START_FAILURES = Counter()      # configuration -> failed engine starts in this process
_FAULT = None
if FAULT:
    kind, _, k = str(FAULT).partition(':')
    _FAULT = {'kind': kind, 'k': int(k or 1)}
REPLAYS_THIS_PROCESS = []


def warmup_replay(lab):
    """One throw-away replay after every engine start, so the first measured replay is not slower than the rest."""
    rate = level_rate(lab.cid, 'moderate')
    tr = make_synthetic_trace('warmup', 99, rate, lab.n, duration_s=CONFIG['warmup_replay_s'], zipf_s=0.6)
    WATCHDOG.arm(f'warm-up {lab.cid}', 10 * CONFIG['warmup_replay_s'] + 120)
    replay(lab, tr, make_policy('LRU', lab.n_slots, lab.n), 'warmup_replay')
    lab.probe.drop_other_runs()
    WATCHDOG.disarm()


def ensure_engine(cid, force=False):
    global LAB_ENGINE
    if LAB_ENGINE is not None and LAB_ENGINE.cid == cid and not force:
        return LAB_ENGINE
    if LAB_ENGINE is not None:
        LAB_ENGINE.shutdown()
        LAB_ENGINE = None
    if ENGINE_START_FAILURES[cid] >= 2:
        raise RuntimeError(f'engine for {cid} failed to start twice in this process; skipping its replays')
    WATCHDOG.arm(f'engine start {cid}', 1800)
    try:
        LAB_ENGINE = ServingLab(cid)
    except Exception:
        WATCHDOG.disarm()
        ENGINE_START_FAILURES[cid] += 1
        gc.collect()
        torch.cuda.empty_cache()
        raise
    WATCHDOG.arm(f'calibration {cid}', 3600)
    calibrate(LAB_ENGINE)
    WATCHDOG.disarm()
    warmup_replay(LAB_ENGINE)
    return LAB_ENGINE


def execute_replay(lab, r, folder):
    cid = r['config']
    p, c = parse_config(cid), calib(cid)
    base = r['scenario'].split('@')[0]
    rate = level_rate(cid, r['level'])
    trace = trace_for(base, r['seed'], rate, p['lib'])
    tfile = RUN_DIR / 'traces' / f"{r['phase']}__{cid}__{r['scenario']}__s{r['seed']}.csv"
    if not tfile.exists():
        atomic_to_csv(trace, tfile)
    policy = phase7_policy(r['policy'], p['slots'], p['lib'], base, r['seed'], rate, c['load_ms'], c.get('overhead_ms', 0.0))
    prime = prime_for(base, r['seed'], rate, p['lib'], p['slots']) if r.get('warm') else None
    req, decisions, step_ms, off, preds = replay(lab, trace, policy, r['id'], prime=prime)
    acts, steps, loads = lab.probe.take(r['id'])
    meta = {'replay_id': r['id'], 'phase': r['phase'], 'config': cid, 'cls': p['cls'], 'lib': p['lib'], 'mode': p['mode'],
            'scenario': r['scenario'], 'base_scenario': base, 'seed': r['seed'], 'policy': r['policy'],
            'predictor': policy_predictor(r['policy']), 'repeat': r['repeat'], 'level': r['level'], 'rate': rate,
            'kind': r.get('kind', 'replay'), 'block': r.get('block', ''), 'rate_frac': r.get('rate_frac', np.nan),
            'trace_hash': trace_hash(trace), 'gpu': GPU_NAME, 'load_ms_cal': c['load_ms'],
            'admit_margin': TUNING['admit_margin'], 'max_prefetch_per_s': TUNING['max_prefetch_per_s'],
            'warm_start': bool(r.get('warm')), 'prime': list(prime or []),
            'struct_tuning': dict(STRUCT_TUNING) if base in STRUCT_SPECS else {}}
    payload = {a: m['payload_bytes'] for a, m in lab.manifest.items()}
    summary, req, acts = summarize_run(req, decisions, step_ms, acts, steps, loads, meta, off, payload,
                                       preds['tick_ms'], p['slots'])
    jcols = lambda rows: [{k: (json.dumps(v, default=_json_default) if isinstance(v, (list, tuple, set, dict)) else v)
                           for k, v in x.items()} for x in rows]
    atomic_to_csv(req, folder / 'requests.csv')
    atomic_to_csv(pd.DataFrame(jcols(decisions)), folder / 'decisions.csv')
    atomic_to_csv(pd.DataFrame(jcols(acts)), folder / 'activations.csv')
    np.savez_compressed(folder / 'predictions.npz', ticks=preds['ticks'], P=preds['P'], tick_ms=preds['tick_ms'])
    atomic_write_json(folder / 'summary.json', summary)
    return summary


def run_one(r, plan, phase):
    """Run one replay with retry-once; returns 'done', 'skipped' or 'failed'."""
    global FAULT_ACTIVE, LAB_ENGINE
    rid, folder = r['id'], replay_folder(r['id'])
    if is_done(rid):
        return 'skipped'
    if ENGINE_START_FAILURES[r['config']] >= 2:
        if rid not in PROGRESS.d['failed']:
            PROGRESS.d['failed'].append(rid)
        PROGRESS.d['last_error'] = f"engine for {r['config']} does not start; its replays are marked failed"
        PROGRESS.save(phase, plan)
        return 'failed'
    if rid not in REPLAYS_THIS_PROCESS:
        REPLAYS_THIS_PROCESS.append(rid)
    fault = _FAULT['kind'] if _FAULT and REPLAYS_THIS_PROCESS.index(rid) + 1 == _FAULT['k'] else None
    for attempt in range(CONFIG['max_attempts']):
        shutil.rmtree(folder, ignore_errors=True)
        folder.mkdir(parents=True)
        atomic_write_text(folder / 'STARTED', utc_stamp() + '\n')
        PROGRESS.d['attempts'][rid] = PROGRESS.d['attempts'].get(rid, 0) + 1
        PROGRESS.save(phase, plan, current=rid)
        t0 = time.perf_counter()
        try:
            lab = ensure_engine(r['config'])
            WATCHDOG.arm(rid, CONFIG['watchdog_factor'] * CONFIG['duration_s'], folder)
            FAULT_ACTIVE = fault                       # only the measured replay, never the warm-up or calibration
            try:
                s = execute_replay(lab, r, folder)
            finally:
                FAULT_ACTIVE = None
            WATCHDOG.disarm()
            atomic_write_text(folder / 'DONE', utc_stamp() + '\n')
            (folder / 'STARTED').unlink(missing_ok=True)
            PROGRESS.d['durations'].append(time.perf_counter() - t0)
            if rid in PROGRESS.d['failed']:
                PROGRESS.d['failed'].remove(rid)
            PROGRESS.save(phase, plan, current=None)
            print(f"[{PROGRESS.d['done']}/{PROGRESS.d['total']}] {rid:70s} TTFT mean {s['ttft_mean_ms']:6.0f} "
                  f"p95 {s['ttft_p95_ms']:6.0f} ms | demand/100 {s['demand_per100']:5.1f} | prefetch {s['prefetch_loads']:3d} "
                  f"(useful {s['useful_prefetches']:3d}) | load delay {s['load_delay_ms_per_req']:6.1f} ms/req", flush=True)
            return 'done'
        except Exception as exc:
            WATCHDOG.disarm()
            tb = traceback.format_exc()
            atomic_write_text(folder / 'error.txt', tb)
            PROGRESS.d['last_error'] = f'{rid} attempt {attempt + 1}: {exc!r}'[:500]
            PROGRESS.save(phase, plan, current=rid)
            print(f'ERROR in {rid} (attempt {attempt + 1}/{CONFIG["max_attempts"]}): {exc!r}; restarting the engine', flush=True)
            try:
                if ENGINE_START_FAILURES[r['config']] >= 2:
                    break
                ensure_engine(r['config'], force=True)
            except Exception as exc2:
                print('engine restart failed:', repr(exc2))
                LAB_ENGINE = None
    if rid not in PROGRESS.d['failed']:
        PROGRESS.d['failed'].append(rid)
    PROGRESS.save(phase, plan)
    return 'failed'


def recover_interrupted(plan):
    """Folders without DONE are from a crash, kill or watchdog exit: count it, delete them, rerun from the start."""
    for r in plan:
        f = replay_folder(r['id'])
        if f.exists() and not (f / 'DONE').exists():
            why = (f / 'error.txt').read_text()[:200] if (f / 'error.txt').exists() else 'process ended mid-replay'
            if (f / 'STARTED').exists() or 'watchdog' in why:
                PROGRESS.d['hard_failures'][r['id']] = PROGRESS.d['hard_failures'].get(r['id'], 0) + 1
            print(f'Interrupted replay discarded and queued again: {r["id"]} ({why.strip().splitlines()[-1][:120]})')
            shutil.rmtree(f, ignore_errors=True)


GIT_AUTOCOMMIT = False   # the team commits by hand; set True to commit the notebook at the end of every phase


def git_commit_notebook(msg):
    if not GIT_AUTOCOMMIT or not (REPO / '.git').exists():
        return
    st = subprocess.run(['git', '-C', str(REPO), 'status', '--porcelain', '--', NOTEBOOK.name], text=True, capture_output=True)
    if not st.stdout.strip():
        return
    res = subprocess.run(['git', '-C', str(REPO), 'commit', '-m', msg, '--', NOTEBOOK.name], text=True, capture_output=True)
    print('git commit of the notebook:', 'done' if res.returncode == 0 else f'skipped ({res.stderr.strip()[:200]})')


def run_phase(phase):
    plan = ensure_plan(phase)
    recover_interrupted(plan)
    hard = PROGRESS.d['hard_failures']
    # replays that already killed the process twice go last, so they cannot block the rest of the night
    todo = sorted([r for r in plan if not is_done(r['id'])], key=lambda r: hard.get(r['id'], 0) >= 2)
    n_cfg = len({r['config'] for r in todo})
    PROGRESS.save(phase, plan, extra_s=330 * sum(1 for c in {r['config'] for r in todo} if 'knee_rate' not in CAL.get(c, {})))
    print(f'{phase}: {len(plan)} replays planned, {len(plan) - len(todo)} already done, {len(todo)} to run '
          f'over {n_cfg} configuration(s). Progress: {RUN_DIR / "progress.txt"}')
    t0, n_new = time.perf_counter(), 0
    for r in todo:
        if run_one(r, plan, phase) == 'done':
            n_new += 1
            if n_new % CONFIG['backup_every'] == 0:
                backup_run_dir(f'({n_new} replays)')
    runs = build_aggregates()
    v = validity_checks(runs[runs.phase == phase] if len(runs) else runs)
    left = [r['id'] for r in plan if not is_done(r['id'])]
    state = {'phase': phase, 'replays_planned': len(plan), 'replays_done': len(plan) - len(left), 'not_done': left,
             'validity_all_passed': bool(v.passed.all()) if len(v) else None,
             'validity_failed': v[~v.passed].to_dict('records') if len(v) else [], 'finished_utc': utc_stamp(),
             'new_replays_this_process': n_new, 'minutes_this_process': round((time.perf_counter() - t0) / 60, 1)}
    if not left:
        atomic_write_json(RUN_DIR / f'{phase}_complete.json', state)
        pack_phase(phase)
        git_commit_notebook(f'{phase} complete (run {RUN_DIR.name})')
    backup_run_dir(f'(end of {phase})')
    print(f"{phase}: {state['replays_done']}/{len(plan)} done ({n_new} new, {state['minutes_this_process']} min); "
          f"validity {'all passed' if state['validity_all_passed'] else 'FAILED: ' + str([x['check'] for x in state['validity_failed']])}")
    return state

# %% [markdown]
# ### 8.4 Phase 1: miss cost and the gate
# Diagnostic + calibration of the three 8-adapter configurations (S8x2, M8x2, L8x2; these are also Phase 2 configurations, so their
# calibrations are reused). The **oracle headroom estimate** = simulated LRU demand loads per request × the measured load cost, for
# every (class, library size), compared with the midterm noise estimate (5–10 ms mean TTFT; Phase 2's A/A runs replace it with a
# measured floor). **The gate is a human decision**: if even class `L` gives headroom below the noise, add rank 128 (≈ 296 MB,
# library ≤ 32) or the 12.5% slot fraction before Phase 2.

# %%
def meminfo():
    out = {}
    for line in Path('/proc/meminfo').read_text().splitlines():
        k, v = line.split(':', 1)
        out[k] = int(v.split()[0]) * 1024
    return out


def host_memory_check():
    """Step 0.2: the largest configuration (64 class-L adapters in vLLM's CPU cache) starts without swapping."""
    global LAB_ENGINE
    if LAB_ENGINE is not None:
        LAB_ENGINE.shutdown()
        LAB_ENGINE = None
    big = config_id('L', 64)
    before = meminfo()
    WATCHDOG.arm(f'host memory check {big}', 1800)
    lab = ServingLab(big)
    WATCHDOG.disarm()
    during = meminfo()
    lab.shutdown()
    swapped = (before['SwapFree'] - during['SwapFree']) / 2**30
    res = {'config': big, 'mem_available_before_GiB': round(before['MemAvailable'] / 2**30, 1),
           'mem_available_with_engine_GiB': round(during['MemAvailable'] / 2**30, 1), 'swap_used_GiB': round(swapped, 2),
           'register_s': round(lab.register_s, 1), 'passed': swapped < 0.25}
    print(f"Step 0.2 host-memory check ({big}): MemAvailable {res['mem_available_before_GiB']} → "
          f"{res['mem_available_with_engine_GiB']} GiB with the engine up, swap used {res['swap_used_GiB']} GiB → "
          f"{'passed' if res['passed'] else 'FAILED: raise memory= in .wslconfig (26 GB) or cap class L at library 32'}")
    return res


def phase1():
    for cls in CLASSES:
        cid = config_id(cls, 8)
        if 'knee_rate' in CAL.get(cid, {}):
            print(f'{cid}: already calibrated; reused.')
            continue
        ensure_engine(cid)
    rows = []
    for cls in CLASSES:
        ref = CAL[config_id(cls, 8)]
        for n in CONFIG['library_sizes']:
            cid = config_id(cls, n)
            for scen in ['skewed_steady', 'skewed_bursty']:
                for sd in CONFIG['sim_seeds']:
                    for row in sim_cell(cid, scen, sd, level_rate(cid, 'moderate'), ['LRU', 'Oracle+admission']):
                        rows.append({**row, 'cls': cls, 'lib': n})
    sim = add_deltas(pd.DataFrame(rows), ['config', 'scenario', 'seed'], ['load_delay_ms_per_req'])
    est = []
    for (cls, n), g in sim.groupby(['cls', 'lib']):
        lru, orc = g[g.policy == 'LRU'], g[g.policy == 'Oracle+admission']
        ref = CAL[config_id(cls, 8)]
        est.append({'class': cls, 'library': n, 'load_ms': ref['load_ms'], 'decode_step_ms': ref['decode_step_ms'],
                    'load_over_step': ref['load_over_step'], 'lru_misses_per_req': lru.demand_loads_per100.mean() / 100,
                    'headroom_estimate_ms': lru.demand_loads_per100.mean() / 100 * ref['load_ms'],
                    'sim_oracle_gain_load_delay_ms': -orc.d_load_delay_ms_per_req.mean()})
    est = pd.DataFrame(est)
    loads = [CAL[config_id(c, 8)]['load_ms'] for c in CLASSES]
    rises = all(x < y for x, y in zip(loads, loads[1:]))
    print(f"Check: load cost rises with adapter class ({' < '.join(f'{c} {x:.1f} ms' for c, x in zip(CLASSES, loads))}): "
          f"{'passed' if rises else 'FAILED'}")
    mem = host_memory_check()
    noise_hi = 10.0
    best_l = est[est['class'] == 'L'].headroom_estimate_ms.max()
    rec = ('proceed to Phase 2: class L headroom estimate ({:.1f} ms) exceeds the midterm noise (5–10 ms)'.format(best_l)
           if best_l > noise_hi else
           'HUMAN DECISION NEEDED: class L headroom ({:.1f} ms) is not above the 5–10 ms noise; consider rank 128 '
           '(library ≤ 32) or slot fraction 12.5% before Phase 2'.format(best_l))
    atomic_to_csv(est, RUN_DIR / 'phase1_headroom.csv')
    state = {'phase': 'phase1', 'calibrations': {config_id(c, 8): {k: CAL[config_id(c, 8)].get(k) for k in
                                                                   ('load_ms', 'load_ms_ci95', 'decode_step_ms', 'load_over_step',
                                                                    'knee_rate', 'unloaded_ttft_ms', 'overhead_ms')}
                                                 for c in CLASSES},
             'headroom': est.to_dict('records'), 'gate_recommendation': rec, 'finished_utc': utc_stamp(),
             'check_load_cost_rises_with_class': rises, 'host_memory_check': mem}
    atomic_write_json(RUN_DIR / 'phase1_complete.json', state)
    display(est.round(3))
    print('GATE:', rec)
    backup_run_dir('(end of phase1)')
    return state

# %% [markdown]
# ### 8.5 Pre-registration of the structured workloads (preset `prereg`, no GPU)
# Phase 13 was planned after Phases 1 to 12 had run, so its tuning and predictions were fixed in `struct_prereg.json` before
# any Phase 13 or 14 GPU replay. The `prereg` preset produces that file in the simulator:
# 1. **Tuning grid.** Each structured-workload predictor (Gap, Succ, LogRegG) runs under the idle and admission rules over the
#    grid below, on the 3 structured scenarios × held-out seeds 500 to 503, on L64x16-eager at the moderate load level. The grid
#    runs twice: cold (empty GPU cache at t = 0) and warm (`prime_for`). Only the warm grid is used.
# 2. **Tuning rule.** For each predictor, the setting and rule with the lowest mean simulated change in load delay vs LRU in the
#    warm grid. A tie goes to the idle rule.
# 3. **Predictions.** With the tuned settings, the simulator's change vs LRU for every Phase 13 and Phase 14 GPU cell (seeds 0 to 2,
#    warm start). Part 9 compares these with the GPU.
#
# It needs the calibrations of L64x16, L32x8 and M64x16 (Phases 1 and 2), so run it after Phase 12 and before `night4`.
# Phases 13 and 14 refuse to start without the file. If the file exists, `prereg` does not overwrite it: it recomputes
# everything and writes `struct_prereg_check.json`, which lists every value that differs from the saved file by more than 0.01 ms.

# %%
PREREG_PATH = RUN_DIR / 'struct_prereg.json'
PREREG_TUNE_CONFIG = 'L64x16-eager'
PREREG_TUNE_SEEDS = [500, 501, 502, 503]
PREREG_GRID = ([('Gap', {'gap_k': k}) for k in [1.0, 5.0, 20.0]] +
               [('Succ', {'succ_w_s': w, 'succ_beta': b}) for w in [1.0, 2.0, 3.0] for b in [1.0, 5.0]] + [('LogRegG', {})])
PREREG_RULES = ['idle', 'admission']
STRUCT_TUNING_DEFAULT = {'gap_k': 5.0, 'succ_w_s': 2.0, 'succ_beta': 1.0}


def prereg_tuning_grid(warm):
    """Mean simulated change in load delay vs LRU (ms/req) for every grid setting × rule, on the held-out tuning seeds."""
    cid = PREREG_TUNE_CONFIG
    rate = level_rate(cid, 'moderate')
    ctx = sim_context(cid, rate)
    traces = {(s, sd): trace_for(s, sd, rate, ctx['n']) for s in STRUCT_SCENARIOS for sd in PREREG_TUNE_SEEDS}
    primes = {(s, sd): prime_for(s, sd, rate, ctx['n'], ctx['slots']) if warm else None
              for s in STRUCT_SCENARIOS for sd in PREREG_TUNE_SEEDS}

    def run(pol, s, sd):
        p = phase7_policy(pol, ctx['slots'], ctx['n'], s, sd, rate, ctx['load_ms'], ctx['overhead_ms'])
        return simulate(traces[(s, sd)], p, ctx['service'], p.cfg, ctx['load_ms'], prime=primes[(s, sd)])['load_delay_ms_per_req']

    base = {k: run('LRU', *k) for k in traces}
    saved = dict(STRUCT_TUNING)
    rows = []
    try:
        for pred, setting in PREREG_GRID:
            STRUCT_TUNING.update(STRUCT_TUNING_DEFAULT)
            STRUCT_TUNING.update(setting)
            for rule in PREREG_RULES:
                per = {s: float(np.mean([run(f'{pred}+{rule}', s, sd) - base[(s, sd)] for sd in PREREG_TUNE_SEEDS]))
                       for s in STRUCT_SCENARIOS}
                rows.append({'predictor': pred, 'rule': rule, **setting, 'mean_d_ms': round(float(np.mean(list(per.values()))), 2),
                             **{s: round(v, 2) for s, v in per.items()}})
                print(rows[-1], flush=True)
    finally:
        STRUCT_TUNING.clear()
        STRUCT_TUNING.update(saved)
    return rows


def prereg_select(rows):
    """The tuning rule: per predictor, the lowest mean change vs LRU; a tie goes to the idle rule."""
    tuning, rules = dict(STRUCT_TUNING_DEFAULT), {}
    for pred in dict.fromkeys(r['predictor'] for r in rows):
        cand = [r for r in rows if r['predictor'] == pred]
        best = min(cand, key=lambda r: (r['mean_d_ms'], PREREG_RULES.index(r['rule'])))
        rules[pred] = best['rule']
        tuning.update({k: best[k] for k in STRUCT_TUNING_DEFAULT if k in best})
    return tuning, rules


def prereg_predictions(tuning):
    """Simulated change vs LRU (ms/req), mean of GPU seeds 0-2, warm start, for every Phase 13 and Phase 14 GPU cell."""
    saved = dict(STRUCT_TUNING)
    STRUCT_TUNING.update(tuning)
    t = target_regime() or PREREG_TUNE_CONFIG
    p14_scen = [s for s in scenarios_for(parse_config(t)['lib']) if s != 'azure_2021'] + ['sweep_cycle_0.9']
    plans = ([(cid, STRUCT_SCENARIOS, PHASE13_GPU_POLICIES, 'phase13') for cid in PHASE13_CONFIGS] +
             [(t, p14_scen, PHASE14_GPU_POLICIES, 'phase14')])
    pred = {}
    try:
        for cid, scens, pols, ph in plans:
            rate = level_rate(cid, 'moderate')
            ctx = sim_context(cid, rate)
            for scen in scens:
                v = {pol: [] for pol in pols}
                for sd in range(3):
                    tr = trace_for(scen, sd, rate, ctx['n'])
                    pr = prime_for(scen, sd, rate, ctx['n'], ctx['slots'])
                    for pol in pols:
                        p = phase7_policy(pol, ctx['slots'], ctx['n'], scen, sd, rate, ctx['load_ms'], ctx['overhead_ms'])
                        v[pol].append(simulate(tr, p, ctx['service'], p.cfg, ctx['load_ms'], prime=pr)['load_delay_ms_per_req'])
                row = {pol: round(float(np.mean(np.array(v[pol]) - np.array(v['LRU']))), 2) for pol in pols if pol != 'LRU'}
                row['LRU_ms'] = round(float(np.mean(v['LRU'])), 2)
                pred[f'{ph}|{cid}|{scen}'] = row
    finally:
        STRUCT_TUNING.clear()
        STRUCT_TUNING.update(saved)
    return pred


def prereg_differences(saved, new, tol=0.011):
    """Every numeric value of the grids and predictions that differs by more than tol, plus any tuning or rule change."""
    diffs = []
    for k in ('tuning', 'tuned_rules'):
        a, b = saved.get(k, {}), new[k]
        for key in sorted(set(a) | set(b)):
            va, vb = a.get(key), b.get(key)
            if k == 'tuned_rules':
                va = str(va).split(' ')[0] if va is not None else None
            if va != vb:
                diffs.append({'field': f'{k}.{key}', 'saved': va, 'recomputed': vb})

    def keyed(rows):
        # A setting the predictor does not use is absent in new rows and NaN in rows read back from JSON: leave it out of the key.
        return {(r['predictor'], r['rule'], *[r[p] for p in STRUCT_TUNING_DEFAULT if r.get(p) is not None and r[p] == r[p]]): r
                for r in rows}

    for k in ('tuning_grid_cold', 'tuning_grid_warm'):
        a, b = keyed(saved.get(k, [])), keyed(new[k])
        for key in sorted(set(a) | set(b), key=str):
            for col in ['mean_d_ms', *STRUCT_SCENARIOS]:
                va, vb = a.get(key, {}).get(col), b.get(key, {}).get(col)
                if va is None or vb is None or abs(va - vb) > tol:
                    diffs.append({'field': f'{k}{list(key)}.{col}', 'saved': va, 'recomputed': vb})
    a = saved.get('sim_predictions_gpu_cells', {}).get('cells', {})
    b = new['sim_predictions_gpu_cells']['cells']
    for cell in sorted(set(a) | set(b)):
        for pol in sorted(set(a.get(cell, {})) | set(b.get(cell, {}))):
            va, vb = a.get(cell, {}).get(pol), b.get(cell, {}).get(pol)
            if va is None or vb is None or abs(va - vb) > tol:
                diffs.append({'field': f'cells.{cell}.{pol}', 'saved': va, 'recomputed': vb})
    return diffs


def run_prereg():
    t0 = time.perf_counter()
    cold, warm = prereg_tuning_grid(warm=False), prereg_tuning_grid(warm=True)
    tuning, rules = prereg_select(warm)
    print('Tuned on the warm grid:', tuning, rules)
    new = {
        'created_utc': utc_stamp(),
        'status': 'pre-registered before any Phase 13 or 14 GPU replay; exploratory (added after Phases 2-12)',
        'generators': 'STRUCT_SPECS in notebook_src/p02_workloads.py section 2.2b, fixed before simulation',
        'predictors': {'Gap': 'per-adapter gap hazard shrunk to pooled gaps', 'Succ': 'successors within W s',
                       'LogRegG': 'LogReg + gap ratio + warm popularity'},
        'tuning_grid': {'gap_k': [1.0, 5.0, 20.0], 'succ_w_s': [1.0, 2.0, 3.0], 'succ_beta': [1.0, 5.0], 'rules': PREREG_RULES},
        'tuning_rule': (f'per predictor, the setting and rule with the lowest mean simulated change in load delay vs LRU over the '
                        f'3 structured scenarios x held-out seeds 500-503 on {PREREG_TUNE_CONFIG} at the moderate load level, '
                        f'warm start; a tie goes to the idle rule'),
        'gpu_plan': {'phase': 'phase13', 'configs': PHASE13_CONFIGS, 'scenarios': STRUCT_SCENARIOS, 'seeds': [0, 1, 2],
                     'policies': PHASE13_GPU_POLICIES, 'warm_start': True,
                     'decision_rule': 'as Part 9.2: paired delta vs LRU beyond the configuration A/A floor and 95% CI excluding 0'},
        'tuning': tuning, 'tuned_rules': rules,
        'tuning_grid_cold': cold, 'tuning_grid_warm': warm,
        'sim_predictions_gpu_cells': {'note': 'simulated change in load delay vs LRU (ms/req), mean of GPU seeds 0-2, warm start, '
                                              'computed before any Phase 13/14 GPU replay',
                                      'cells': prereg_predictions(tuning)},
        'seconds': round(time.perf_counter() - t0, 1),
    }
    if not PREREG_PATH.exists():
        atomic_write_json(PREREG_PATH, new)
        STRUCT_TUNING.update(tuning)
        print(f'Wrote {PREREG_PATH.name} in {new["seconds"]} s. Phases 13 and 14 use these settings.')
        return new
    diffs = prereg_differences(read_json(PREREG_PATH), new)
    check = {'checked_utc': utc_stamp(), 'saved_file': PREREG_PATH.name, 'tolerance_ms': 0.01, 'matches': not diffs,
             'differences': diffs, 'recomputed': new}
    atomic_write_json(RUN_DIR / 'struct_prereg_check.json', check)
    print(f'{PREREG_PATH.name} exists and was not changed. Recomputed in {new["seconds"]} s:',
          'every tuning value, rule and prediction matches.' if not diffs else f'{len(diffs)} values differ:')
    for d in diffs[:40]:
        print('  ', d)
    return check


PREREG_RESULT = run_prereg() if PLAN_PRESET == 'prereg' else None

# %% [markdown]
# ### 8.6 Run the selected preset

# %%
PHASES_FOR_PRESET = {'smoke': ['smoke'], 'phase1': ['phase1'], 'phase2': ['phase2'], 'phase3': ['phase3'],
                     'phase4': ['phase4'], 'phase5': ['phase5'], 'night2': ['phase3', 'phase4', 'phase5'],
                     'phase6': ['phase6'], 'phase7': ['phase7'], 'phase8': ['phase8'], 'phase9': ['phase9'],
                     'phase10': ['phase10'], 'phase11': ['phase11'], 'phase12': ['phase12'],
                     'night3': ['phase10', 'phase11', 'phase12'],
                     'phase13': ['phase13'], 'phase14': ['phase14'], 'night4': ['phase14', 'phase13']}
PHASE_STATES = {}
if PLAN_PRESET == 'analysis':
    pack_completed_phases()          # a run made before packing existed, or a phase completed by a resumed GPU preset
for ph in PHASES_FOR_PRESET.get(PLAN_PRESET, []):
    if ph == 'phase1':
        PHASE_STATES[ph] = phase1()
        continue
    if ph == 'phase2' and not (RUN_DIR / 'phase1_complete.json').exists():
        print('WARNING: phase1_complete.json is missing; Phase 2 calibrates every configuration itself.')
    if ph in ('phase13', 'phase14') and not PREREG_PATH.exists():
        raise RuntimeError(f'{ph} needs struct_prereg.json: run the prereg preset on this run folder first (section 8.5).')
    PHASE_STATES[ph] = run_phase(ph)
    if ph == 'phase2' and not PHASE_STATES[ph]['not_done']:
        choice, table = choose_target_regime(load_runs())
        atomic_to_csv(table, RUN_DIR / 'regime_table.csv')
        RUN_META['target_regime'] = choice
        RUN_META['target_regime_numbers'] = table.to_dict('records')
        RUN_META['target_regime_rule'] = ('largest median oracle gain in load delay whose gain exceeds that configuration\'s '
                                          'A/A 95th percentile; ties → smaller library')
        save_config()
        print('Target regime chosen:', choice, '(review before night 2; TARGET_OVERRIDE replaces it)' if choice else
              'NONE: no configuration has oracle headroom above its A/A floor. That is a result ("never pays off under '
              'synchronous loads" in these regimes). To run Phases 3–5 anyway, set TARGET_OVERRIDE to the best configuration.')
        display(table.round(2))
if LAB_ENGINE is not None:
    LAB_ENGINE.shutdown()
    LAB_ENGINE = None
if TARGET_OVERRIDE:
    RUN_META['target_override_used'] = TARGET_OVERRIDE
    save_config()
