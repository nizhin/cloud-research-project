# %% [markdown]
# ---
# # Part 5: Queue-aware simulator (screening)
# ### 5.1 Model (m3 Part 4), parameterised by configuration
# A discrete-event model of vLLM's scheduler and GPU slot cache: a request joins a FIFO queue and starts when fewer than
# `max_num_seqs` are running **and** its adapter is in the running batch or the batch has fewer than S distinct adapters
# (vLLM's `max_loras` rule). It runs for `service_s` = 17 steps × the configuration's step time at that rate. Every step,
# each running adapter is activated (touch if resident, else a demand load evicting the LRU-oldest). Prefetches and touches
# happen at ticks. Each activation is charged *requests in flight × m* (m = the configuration's load cost) to estimate
# **load delay per request**, the same quantity the GPU measures. No TTFT model: its job is fast screening, checked against
# the GPU in 9.7.

# %%
def simulate(trace, policy, service, cfg=None, activation_ms=1.0, payload_mb=0.0, prime=None):
    """Discrete-event replay of one trace under one policy. Returns a summary dict.
    prime: adapter ids resident at t = 0, least recently used first (None = empty GPU cache, as in Phases 1-12)."""
    cfg = cfg or CONFIG
    S, H, tick, max_seqs = policy.n_slots, cfg['horizon_s'], cfg['tick_s'], cfg['max_num_seqs']
    m = activation_ms
    policy.reset(trace)
    lru = OrderedDict((int(a), None) for a in (prime or [])[-S:])
    running, run_count, waiting = [], Counter(), deque()
    prefetched_unused, evicted_by_prefetch = set(), {}
    st, hits, waits, order = Counter(), [], [], itertools.count()

    def inflight():
        return len(running) + len(waiting)

    def activate(a, source, t):
        if a in lru:
            lru.move_to_end(a)
            return
        if len(lru) >= S:
            v, _ = lru.popitem(last=False)
            st['evictions'] += 1
            if v in prefetched_unused:
                prefetched_unused.discard(v)
                st['wasted_prefetches'] += 1
            if source == 'prefetch':
                evicted_by_prefetch[v] = t
            else:
                evicted_by_prefetch.pop(v, None)
        lru[a] = None
        st['stall_units'] += inflight()
        if source == 'demand':
            st['demand_loads'] += 1
            if t - evicted_by_prefetch.pop(a, -math.inf) <= H:
                st['prefetch_induced_loads'] += 1
        else:
            st['prefetch_loads'] += 1
            prefetched_unused.add(a)

    def engine_step(t):
        for a in sorted(run_count):
            activate(a, 'demand', t)

    def try_start(t):
        active, keep, started = set(run_count), deque(), False
        while waiting:
            ta, a = waiting.popleft()
            if len(running) >= max_seqs or (a not in active and len(active) >= S):
                keep.append((ta, a))
                continue
            active.add(a)
            if a in prefetched_unused and a in lru:
                prefetched_unused.discard(a)
                st['useful_prefetches'] += 1
            run_count[a] += 1
            heapq.heappush(running, (t + service, next(order), a))
            waits.append(t - ta)
            started = True
        waiting.extend(keep)
        if started:
            engine_step(t)

    times, ads = trace['arrival_s'].to_numpy(float), trace['adapter_id'].to_numpy(int)
    i, n, next_tick = 0, len(times), tick
    while i < n or running or waiting:
        t_arr = times[i] if i < n else math.inf
        t_fin = running[0][0] if running else math.inf
        t_next = min(t_arr, t_fin, next_tick)
        if t_fin == t_next:
            _, _, a = heapq.heappop(running)
            run_count[a] -= 1
            if not run_count[a]:
                del run_count[a]
            try_start(t_fin)
        elif next_tick == t_next:
            policy.close_tick(next_tick, set(lru))
            engine_step(next_tick)
            v = {'resident_lru': list(lru), 'busy': set(run_count) | {a for _, a in waiting}, 'inflight': inflight()}
            for d in policy.decide(next_tick, v):
                if d['action'] == 'skip':
                    st['skip_' + d['reason']] += 1
                    continue
                for x in d['touches']:
                    if x in lru:
                        lru.move_to_end(x)
                if d['action'] == 'prefetch':
                    activate(d['candidate'], 'prefetch', next_tick)
            engine_step(next_tick)
            next_tick += tick
        else:
            a = int(ads[i])
            policy.observe(a, t_arr)
            hits.append(a in lru)
            waiting.append((t_arr, a))
            i += 1
            try_start(t_arr)
    st['wasted_prefetches'] += len(prefetched_unused)
    reqs = max(len(hits), 1)
    out = {'requests': len(hits), 'hit_at_arrival': float(np.mean(hits)) if hits else np.nan,
           'mean_wait_ms': 1e3 * float(np.mean(waits)) if waits else np.nan,
           'p95_wait_ms': 1e3 * float(np.quantile(waits, 0.95)) if waits else np.nan,
           'load_delay_ms_per_req': m * st['stall_units'] / reqs, 'wasted_MB': payload_mb * st['wasted_prefetches']}
    for k in ('demand_loads', 'prefetch_loads', 'useful_prefetches', 'wasted_prefetches', 'prefetch_induced_loads', 'evictions'):
        out[k] = st.get(k, 0)
        out[k + '_per100'] = 100 * st.get(k, 0) / reqs
    out.update({k: v for k, v in st.items() if k.startswith('skip_')})
    return out


def sim_context(cid, rate):
    """Service time, load cost, overhead and payload for simulating configuration `cid` at `rate`."""
    p, c = parse_config(cid), calib(cid)
    return {'slots': p['slots'], 'n': p['lib'], 'service': service_s(cid, rate), 'load_ms': c['load_ms'],
            'overhead_ms': c.get('overhead_ms', 0.0) or 0.0, 'payload_mb': expected_payload_bytes(p['cls']) / 1e6,
            'source': c['source']}


def sim_cell(cid, scenario, seed, rate, policies, cfg_over=None, tag=None):
    """Simulate every policy on the identical trace of one cell; returns rows."""
    ctx = sim_context(cid, rate)
    cfg = pcfg(**(cfg_over or {}))
    tr = trace_for(scenario, seed, rate, ctx['n'])
    rows = []
    for pol in policies:
        res = simulate(tr, make_policy(pol, ctx['slots'], ctx['n'], cfg, ctx['load_ms'], ctx['overhead_ms']),
                       ctx['service'], cfg, ctx['load_ms'], ctx['payload_mb'])
        rows.append({'config': cid, 'scenario': scenario, 'seed': seed, 'rate': rate, 'policy': pol,
                     'load_ms': ctx['load_ms'], 'calibration': ctx['source'], **(tag or {}), **res})
    return rows


def _job(args):
    fn, kw = args
    return fn(**kw)


def run_parallel(jobs, workers=None):
    """Run (function, kwargs) jobs on all cores (fork: workers inherit this notebook's state). Returns a flat list."""
    import multiprocessing as mp
    from concurrent.futures import ProcessPoolExecutor
    workers = workers or max(1, (os.cpu_count() or 2) - 1)
    out = []
    if workers == 1 or len(jobs) < 4:
        for j in jobs:
            out.extend(_job(j))
        return out
    with ProcessPoolExecutor(workers, mp_context=mp.get_context('fork')) as ex:
        for r in ex.map(_job, jobs, chunksize=max(1, len(jobs) // (8 * workers))):
            out.extend(r)
    return out


def add_deltas(df, keys, metrics, base='LRU'):
    """Paired difference vs LRU on the identical trace (negative = better)."""
    b = df[df.policy == base][list(keys) + list(metrics)]
    out = df.merge(b, on=list(keys), how='left', suffixes=('', '_lru'))
    for m in metrics:
        out['d_' + m] = out[m] - out[m + '_lru']
    return out

# %% [markdown]
# ### 5.2 Tuning on held-out seeds (fixed before any GPU replay)
# Tuning uses `tuning_seeds` (500–503), disjoint from the screening seeds (10–19) and the GPU seeds (0–2), and is saved in
# `tuning.json`, so a resume can never re-tune differently.
# 1. **Markov** β × decay: lowest mean log-loss of P(requested within H) on skewed, local, drift and cycle traces at every library size.
# 2. **LogReg** α: same criterion, with the tuned Markov feature.
# 3. **Admission** margin × budget: lowest mean Δ load delay of `EWMA+admission` vs LRU in the simulator, in units of each
#    configuration's load cost (so every configuration counts equally); ties go to the larger margin (more conservative).
#
# Then the check from 3.4: LogReg's held-out log-loss must be below EWMA's.

# %%
SIM_SCOPE = 'smoke' if PLAN_PRESET == 'smoke' else 'full'
SIM_CONFIGS = [SMOKE_CONFIG] if SIM_SCOPE == 'smoke' else GRID_CONFIGS
TUNE_SEEDS = CONFIG['tuning_seeds'][:2] if SIM_SCOPE == 'smoke' else CONFIG['tuning_seeds']
TUNE_LIBS = sorted({parse_config(c)['lib'] for c in SIM_CONFIGS})
TUNE_SCEN = ['skewed_steady', 'skewed_local', 'drift_abrupt', 'sweep_cycle_0.5']


def predictor_logloss(pred_name, over, n, scenario, seed):
    cid = config_id('S', n)
    rate = level_rate(cid, 'moderate')
    tr = trace_for(scenario, seed, rate, n)
    T, P, Y = drive(PREDICTORS[pred_name](pcfg(**over), n), tr, resident_slots=slots_for(n))
    return [{'predictor': pred_name, **over, 'library': n, 'scenario': scenario, 'seed': seed,
             **prediction_scores(P, Y, k=slots_for(n))}]


def admission_cell(cid, scenario, seed, names, over):
    """LRU and every EWMA+admission (margin, budget) combination on one tuning trace."""
    rate = level_rate(cid, 'moderate')
    ctx = sim_context(cid, rate)
    tr = trace_for(scenario, seed, rate, ctx['n'])
    rows = []
    for nm in names:
        if nm == 'LRU':
            cfg = pcfg(**over)
            pol = make_policy('LRU', ctx['slots'], ctx['n'], cfg)
        else:
            _, mg, bd = nm.split('|')
            cfg = pcfg(**over, admit_margin=float(mg), max_prefetch_per_s=float(bd))
            pol = make_policy('EWMA+admission', ctx['slots'], ctx['n'], cfg, ctx['load_ms'], ctx['overhead_ms'])
        res = simulate(tr, pol, ctx['service'], cfg, ctx['load_ms'])
        rows.append({'config': cid, 'scenario': scenario, 'seed': seed, 'policy': nm, 'load_ms': ctx['load_ms'],
                     'load_delay_ms_per_req': res['load_delay_ms_per_req']})
    return rows


def tune_all():
    t0 = time.perf_counter()
    grid = [{'markov_beta': b, 'markov_decay': d} for b in CONFIG['markov_beta_grid'] for d in CONFIG['markov_decay_grid']]
    jobs = [(predictor_logloss, dict(pred_name='Markov', over=o, n=n, scenario=s, seed=sd))
            for o in grid for n in TUNE_LIBS for s in TUNE_SCEN for sd in TUNE_SEEDS]
    mk = pd.DataFrame(run_parallel(jobs))
    mk_mean = mk.groupby(['markov_beta', 'markov_decay']).log_loss.mean().sort_values()
    best_mk = dict(zip(['markov_beta', 'markov_decay'], mk_mean.index[0]))
    jobs = [(predictor_logloss, dict(pred_name='LogReg', over={**best_mk, 'logreg_alpha': a}, n=n, scenario=s, seed=sd))
            for a in CONFIG['logreg_alpha_grid'] for n in TUNE_LIBS for s in TUNE_SCEN for sd in TUNE_SEEDS]
    jobs += [(predictor_logloss, dict(pred_name='EWMA', over={}, n=n, scenario=s, seed=sd))
             for n in TUNE_LIBS for s in TUNE_SCEN for sd in TUNE_SEEDS]
    lr = pd.DataFrame(run_parallel(jobs))
    lr_mean = lr[lr.predictor == 'LogReg'].groupby('logreg_alpha').log_loss.mean().sort_values()
    best_lr = {'logreg_alpha': float(lr_mean.index[0])}
    ewma_ll, lr_ll = lr[lr.predictor == 'EWMA'].log_loss.mean(), lr_mean.iloc[0]
    combos = [(mg, bd) for mg in CONFIG['admit_margin_grid'] for bd in CONFIG['prefetch_budget_grid']]
    names = ['LRU'] + [f'EWMA+admission|{mg}|{bd}' for mg, bd in combos]

    jobs = [(admission_cell, dict(cid=c, scenario=s, seed=sd, names=names, over={**best_mk, **best_lr})) for c in SIM_CONFIGS
            for s in ['skewed_steady', 'skewed_bursty', 'drift_abrupt'] for sd in TUNE_SEEDS]
    adm = add_deltas(pd.DataFrame(run_parallel(jobs)), ['config', 'scenario', 'seed'], ['load_delay_ms_per_req'])
    adm = adm[adm.policy != 'LRU']
    adm['d_units'] = adm.d_load_delay_ms_per_req / adm.load_ms
    adm_mean = adm.groupby('policy').d_units.mean().reset_index()
    adm_mean[['margin', 'budget']] = adm_mean.policy.str.split('|', expand=True)[[1, 2]].astype(float)
    adm_mean = adm_mean.sort_values(['d_units', 'margin'], ascending=[True, False])
    best = adm_mean.iloc[0]
    values = {k: float(v) for k, v in {**best_mk, **best_lr, 'admit_margin': best.margin,
                                         'max_prefetch_per_s': best.budget}.items()}
    result = {'values': values, 'scope': SIM_SCOPE, 'tuned_utc': utc_stamp(), 'seeds': TUNE_SEEDS,
              'calibration_sources': {c: calib(c)['source'] for c in SIM_CONFIGS},
              'markov_grid': mk_mean.reset_index().to_dict('records'),
              'logreg_grid': lr_mean.reset_index().to_dict('records'),
              'admission_grid': adm_mean[['margin', 'budget', 'd_units']].to_dict('records'),
              'heldout_logloss': {'EWMA': float(ewma_ll), 'LogReg': float(lr_ll),
                                  'Markov': float(mk_mean.iloc[0])},
              'why': {'markov': 'lowest mean held-out log-loss of P(requested within H)',
                      'logreg': 'lowest mean held-out log-loss, with the tuned Markov feature',
                      'admission': 'lowest mean simulated Δ load delay vs LRU in units of the configuration load cost '
                                   '(ties → larger margin)'},
              'seconds': round(time.perf_counter() - t0, 1)}
    atomic_write_json(TUNING_PATH, result)
    return result


RUN_SIM = PLAN_PRESET in ('smoke', 'sim', 'phase2', 'phase3', 'phase4', 'phase5', 'night2')
if TUNING_PATH.exists():
    TUNED = read_json(TUNING_PATH)
    print('Tuning reused from tuning.json:', TUNED['values'])
elif RUN_SIM:
    TUNED = tune_all()
    print(f"Tuned in {TUNED['seconds']} s:", TUNED['values'])
else:
    TUNED = None
    print('Not tuned yet (tuning runs at the start of phase2, after Phase 1 measured the load costs). Defaults:', TUNING)
if TUNED:
    TUNING.update(TUNED['values'])
    ll = TUNED['heldout_logloss']
    print(f"Held-out log-loss: EWMA {ll['EWMA']:.4f}, Markov {ll['Markov']:.4f}, LogReg {ll['LogReg']:.4f}")
    if not ll['LogReg'] < ll['EWMA']:
        print('CHECK FAILED: LogReg held-out log-loss is not below EWMA. Report it; LogReg then cannot be the best learned predictor.')

# %% [markdown]
# ### 5.3 Screening: every predictor × rule in every configuration
# All 18 policies × 9 configurations × all scenarios × 10 seeds at moderate load, before any Phase 2 replay. Each cell is the
# change in estimated load delay per request vs LRU on the same traces. Rows by rule show how much harm each rule removes; the Oracle
# rows are the headroom; the gap between a learned predictor and the oracle says how much a better predictor could add.
#
# **GPU policy selection** (fixed here, before any GPU result, and saved in `policies.json` with reasons):
# LRU, Freq-retain, EWMA+R1, EWMA+admission, the best learned predictor (Markov or LogReg) with its best rule, and Oracle+admission.
# "Best" = lowest mean simulated Δ load delay vs LRU in units of each configuration's load cost. Naive EWMA runs on the GPU only in
# Phase 2's smallest configuration, to reproduce the midterm harm.

# %%
POLICIES_PATH = RUN_DIR / 'policies.json'
SIM_PATH = RUN_DIR / 'sim_screen.csv'


def screen_all():
    t0 = time.perf_counter()
    seeds = CONFIG['sim_seeds'][:3] if SIM_SCOPE == 'smoke' else CONFIG['sim_seeds']
    scen_all = ['skewed_steady', 'skewed_bursty', 'drift_abrupt'] if SIM_SCOPE == 'smoke' else ALL_SCENARIOS
    jobs = [(sim_cell, dict(cid=c, scenario=s, seed=sd, rate=level_rate(c, 'moderate'), policies=ALL_POLICIES))
            for c in SIM_CONFIGS for s in scenarios_for(parse_config(c)['lib'], scen_all) for sd in seeds]
    sim = add_deltas(pd.DataFrame(run_parallel(jobs)), ['config', 'scenario', 'seed'],
                     ['load_delay_ms_per_req', 'demand_loads_per100', 'mean_wait_ms'])
    sim['d_units'] = sim.d_load_delay_ms_per_req / sim.load_ms
    atomic_to_csv(sim, SIM_PATH)
    return sim, time.perf_counter() - t0


def select_gpu_policies(sim):
    score = sim[sim.policy != 'LRU'].groupby('policy').d_units.mean()
    learned = score[[p for p in score.index if p.split('+')[0] in ('Markov', 'LogReg')]]
    if TUNED and not TUNED['heldout_logloss']['LogReg'] < TUNED['heldout_logloss']['EWMA']:
        learned = learned[[p for p in learned.index if not p.startswith('LogReg')]]
    best = learned.idxmin()
    pols = ['LRU', 'Freq-retain', 'EWMA+R1', 'EWMA+admission', best, 'Oracle+admission']
    pols = list(dict.fromkeys(pols))
    best_pred = best.split('+')[0]
    return {'gpu_policies': pols, 'best_learned': best, 'best_learned_predictor': best_pred,
            'best_learned_admission': f'{best_pred}+admission',
            'phase2_policies': ['LRU', 'EWMA+admission', 'Oracle+admission'], 'phase2_naive_config': config_id('S', 8),
            'phase4_policies': list(dict.fromkeys(['LRU', f'{best_pred}+admission', 'EWMA+R1', 'Oracle+admission'])),
            'phase5_policies': list(dict.fromkeys(['LRU', 'EWMA+admission', best, 'Oracle+admission'])),
            'phase5_idle_policies': list(dict.fromkeys(['LRU', 'EWMA+idle', f'{best_pred}+idle'])),
            'scores_d_units': score.round(4).to_dict(),
            'why': {'fixed': 'LRU baseline, Freq-retain (popularity without prediction), EWMA+R1 (midterm ablation), '
                             'EWMA+admission (cost rule), Oracle+admission (headroom)',
                    'best_learned': f'{best}: lowest mean simulated Δ load delay vs LRU (in load units) among Markov/LogReg '
                                    f'× rules, over {sim.config.nunique()} configurations and {sim.scenario.nunique()} scenarios'},
            'selected_utc': utc_stamp(), 'scope': SIM_SCOPE}


if POLICIES_PATH.exists():
    SEL = read_json(POLICIES_PATH)
    SIM = pd.read_csv(SIM_PATH) if SIM_PATH.exists() else pd.DataFrame()
    print('GPU policy selection reused from policies.json:', SEL['gpu_policies'])
elif RUN_SIM:
    SIM, secs = screen_all()
    SEL = select_gpu_policies(SIM)
    atomic_write_json(POLICIES_PATH, SEL)
    RUN_META['gpu_policy_selection'] = {k: SEL[k] for k in ('gpu_policies', 'best_learned', 'why')}
    save_config()
    print(f'Screened {len(SIM):,} simulations in {secs:.0f} s → GPU policies {SEL["gpu_policies"]}')
    print('Why:', SEL['why']['best_learned'])
else:
    SEL, SIM = None, pd.DataFrame()
    print('Screening runs at the start of phase2 (or with the sim preset).')

if len(SIM):
    mat = SIM[SIM.policy != 'LRU'].groupby(['policy', 'config']).d_load_delay_ms_per_req.mean().unstack()
    mat = mat.reindex(index=[p for p in ALL_POLICIES if p in mat.index], columns=[c for c in GRID_CONFIGS + [SMOKE_CONFIG] if c in mat.columns])
    mat = mat.loc[:, ~mat.columns.duplicated()]
    fig, ax = plt.subplots(figsize=(1.1 * mat.shape[1] + 3, 0.36 * mat.shape[0] + 1.5))
    lim = max(1.0, float(np.nanmax(np.abs(mat.values))))
    im = ax.imshow(mat.values, cmap='RdBu_r', aspect='auto', norm=matplotlib.colors.SymLogNorm(linthresh=1.0, vmin=-lim, vmax=lim))
    ax.set_xticks(range(mat.shape[1]), mat.columns, rotation=30, ha='right')
    ax.set_yticks(range(mat.shape[0]), mat.index)
    ax.grid(False)
    for (r, c), v in np.ndenumerate(mat.values):
        ax.text(c, r, f'{v:+.1f}', ha='center', va='center', fontsize=6.5)
    fig.colorbar(im, ax=ax, shrink=0.7, label='Δ load delay per request vs LRU (ms, symlog)')
    ax.set_title('Simulator screening (mean over scenarios and seeds, moderate load): blue = better than LRU', fontsize=10)
    fig.tight_layout()
    savefig(fig, 'figS1_sim_screen')
    display(SIM.groupby(['config', 'policy']).d_load_delay_ms_per_req.mean().unstack('config').round(2)
            .reindex([p for p in ALL_POLICIES if p in set(SIM.policy)]))

# %% [markdown]
# ### 5.4 GPU policies used by each phase

# %%
GPU_POL = SEL or {'gpu_policies': ['LRU', 'Freq-retain', 'EWMA+R1', 'EWMA+admission', 'Markov+admission', 'Oracle+admission'],
                  'best_learned': 'Markov+admission', 'best_learned_predictor': 'Markov',
                  'best_learned_admission': 'Markov+admission',
                  'phase2_policies': ['LRU', 'EWMA+admission', 'Oracle+admission'], 'phase2_naive_config': config_id('S', 8),
                  'phase4_policies': ['LRU', 'Markov+admission', 'EWMA+R1', 'Oracle+admission'],
                  'phase5_policies': ['LRU', 'EWMA+admission', 'Markov+admission', 'Oracle+admission'],
                  'phase5_idle_policies': ['LRU', 'EWMA+idle', 'Markov+idle']}
print('Phase 2:', GPU_POL['phase2_policies'], '(+ LRU A/A repeat; + naive EWMA in', GPU_POL['phase2_naive_config'] + ')')
print('Phase 3:', GPU_POL['gpu_policies'])
print('Phase 4:', GPU_POL['phase4_policies'])
print('Phase 5:', GPU_POL['phase5_policies'], '| +idle block:', GPU_POL['phase5_idle_policies'])
