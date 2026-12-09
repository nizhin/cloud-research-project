# %% [markdown]
# ---
# # Part 2: Adapters and workloads
# ### 2.1 Adapter library builder
# m3 built 8 `q_proj`/`v_proj` adapters inside every run folder. This builder takes **rank**, **target modules** and **count**, and
# builds into a shared cache `LAB/adapters/<class>/` once. A library of N uses adapters 1 … N, so adapter weights are identical across
# library sizes. Weights are synthetic (non-zero, seeded per adapter id): the cache's cost depends on shape, not on what was learned.
#
# Shapes for Qwen2.5-1.5B: 28 layers, hidden 1536, intermediate 8960, 12 query heads, 2 KV heads, head dim 128.
# Size = rank × Σ(in + out) over target modules × 28 layers × 2 bytes (fp16).
#
# | Class | Rank | Target modules | Size per adapter |
# |---|---|---|---|
# | `S` (midterm) | 8 | `q_proj`, `v_proj` | ≈ 2.2 MB |
# | `M` | 16 | all 7 linear | ≈ 37 MB |
# | `L` | 64 | all 7 linear | ≈ 148 MB |
#
# Engine settings per configuration: `max_lora_rank` = the class's rank, `max_cpu_loras` = library size, `max_loras` = slots.

# %%
from transformers import AutoConfig


def resolve_revision(model_id):
    """Pin the model to an exact commit: the saved one on resume, else the Hub's, else the local cache's."""
    if RUN_META.get('model_revision'):
        return RUN_META['model_revision']
    try:
        from huggingface_hub import HfApi
        return HfApi().model_info(model_id, revision='main').sha
    except Exception as exc:
        ref = Path.home() / '.cache/huggingface/hub' / f"models--{model_id.replace('/', '--')}" / 'refs' / 'main'
        if ref.exists():
            print('Hub unreachable; using the cached revision.', repr(exc)[:120])
            return ref.read_text().strip()
        raise


MODEL_REVISION = resolve_revision(CONFIG['model_id'])
RUN_META['model_revision'] = MODEL_REVISION
save_config()
MODEL_CONFIG = AutoConfig.from_pretrained(CONFIG['model_id'], revision=MODEL_REVISION)
ADAPTER_ROOT = LAB / 'adapters'


def module_shapes(mc, modules):
    """(parent, out_dim, in_dim) for each target module of a Qwen2 decoder layer."""
    if mc.model_type != 'qwen2':
        raise ValueError('The adapter builder supports Qwen2 models only.')
    hidden, heads, inter = mc.hidden_size, mc.num_attention_heads, mc.intermediate_size
    kv = getattr(mc, 'num_key_value_heads', heads)
    hd = getattr(mc, 'head_dim', None) or hidden // heads
    all_shapes = {'q_proj': ('self_attn', heads * hd, hidden), 'k_proj': ('self_attn', kv * hd, hidden),
                  'v_proj': ('self_attn', kv * hd, hidden), 'o_proj': ('self_attn', hidden, heads * hd),
                  'gate_proj': ('mlp', inter, hidden), 'up_proj': ('mlp', inter, hidden), 'down_proj': ('mlp', hidden, inter)}
    return {m: all_shapes[m] for m in modules}


def expected_payload_bytes(cls):
    spec = CONFIG['adapter_classes'][cls]
    per_layer = sum(o + i for _, o, i in module_shapes(MODEL_CONFIG, spec['modules']).values())
    return spec['rank'] * per_layer * MODEL_CONFIG.num_hidden_layers * 2


def sha256_file(path, chunk=1 << 24):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(chunk), b''):
            h.update(block)
    return h.hexdigest()


def build_adapter_class(cls, count=None):
    """Build adapters 1..count of `cls` into LAB/adapters/<cls>/, skipping any whose size and hash match the manifest."""
    from safetensors.numpy import save_file
    count = count or CONFIG['adapters_per_class']
    spec = CONFIG['adapter_classes'][cls]
    rank, shapes = spec['rank'], module_shapes(MODEL_CONFIG, spec['modules'])
    root = ADAPTER_ROOT / cls
    root.mkdir(parents=True, exist_ok=True)
    man_path = root / 'manifest.json'
    manifest = read_json(man_path, {'class': cls, 'rank': rank, 'modules': spec['modules'], 'adapters': {}})
    built = skipped = 0
    t0 = time.perf_counter()
    for aid in range(1, count + 1):
        dest = root / f'adapter_{aid:03d}'
        f = dest / 'adapter_model.safetensors'
        entry = manifest['adapters'].get(str(aid))
        if entry and f.exists():
            st = f.stat()
            if st.st_size == entry['file_bytes'] and (st.st_mtime_ns == entry['mtime_ns'] or sha256_file(f) == entry['sha256']):
                skipped += 1
                continue
        committed_sha = entry['sha256'] if entry else None     # from the manifest in git: a rebuild must reproduce it
        rng = np.random.default_rng([CONFIG['seed'], ord(cls), aid])
        weights = {}
        for layer in range(MODEL_CONFIG.num_hidden_layers):
            for name, (parent, out_dim, in_dim) in shapes.items():
                pre = f'base_model.model.model.layers.{layer}.{parent}.{name}'
                weights[f'{pre}.lora_A.weight'] = (rng.standard_normal((rank, in_dim), dtype=np.float32) * 0.01).astype(np.float16)
                weights[f'{pre}.lora_B.weight'] = (rng.standard_normal((out_dim, rank), dtype=np.float32) * 0.001).astype(np.float16)
        tmp = root / f'.tmp_adapter_{aid:03d}'
        shutil.rmtree(tmp, ignore_errors=True)
        tmp.mkdir()
        (tmp / 'adapter_config.json').write_text(json.dumps({
            'base_model_name_or_path': CONFIG['model_id'], 'revision': MODEL_REVISION, 'peft_type': 'LORA',
            'task_type': 'CAUSAL_LM', 'r': rank, 'lora_alpha': 2 * rank, 'lora_dropout': 0.0, 'bias': 'none',
            'inference_mode': True, 'target_modules': spec['modules'], 'fan_in_fan_out': False}, indent=2))
        save_file(weights, str(tmp / 'adapter_model.safetensors'))
        shutil.rmtree(dest, ignore_errors=True)
        os.replace(tmp, dest)
        st = f.stat()
        new_sha = sha256_file(f)
        if committed_sha and new_sha != committed_sha:
            raise RuntimeError(f'class {cls} adapter {aid}: rebuilt SHA-256 {new_sha[:12]} differs from the manifest '
                               f'{committed_sha[:12]}. The adapters would not be the ones the reported run used.')
        manifest['adapters'][str(aid)] = {'path': str(dest.relative_to(ADAPTER_ROOT)), 'payload_bytes': int(sum(w.nbytes for w in weights.values())),
                                          'file_bytes': st.st_size, 'mtime_ns': st.st_mtime_ns, 'sha256': new_sha}
        atomic_write_json(man_path, manifest)        # checkpoint after every adapter
        built += 1
        del weights
    expected = expected_payload_bytes(cls)
    entries = [manifest['adapters'][str(a)] for a in range(1, count + 1)]
    bad = [a for a, e in zip(range(1, count + 1), entries)
           if e['payload_bytes'] != expected or not (expected <= e['file_bytes'] <= expected * 1.01)]
    print(f'class {cls}: rank {rank}, {len(spec["modules"])} modules, {count} adapters ({built} built, {skipped} reused) '
          f'in {time.perf_counter() - t0:.0f} s; formula {expected / 1e6:.2f} MB, file {entries[0]["file_bytes"] / 1e6:.2f} MB '
          f"→ size check {'passed' if not bad else f'FAILED for {bad}'}")
    if bad:
        raise RuntimeError(f'class {cls}: adapter sizes do not match the formula: {bad}')
    return manifest


def adapter_manifest(cls):
    """The class's manifest, with each adapter's `path` resolved against ADAPTER_ROOT (manifests store it relative, e.g. 'L/adapter_001')."""
    m = read_json(ADAPTER_ROOT / cls / 'manifest.json')
    if not m:
        raise RuntimeError(f'Adapter class {cls} is not built yet (run the phase1 or smoke preset).')
    for e in m['adapters'].values():
        e['path'] = str(ADAPTER_ROOT / e['path'])
    return m


print('Expected payload per adapter:', {c: f'{expected_payload_bytes(c) / 1e6:.2f} MB' for c in CLASSES})
NEEDED_CLASSES = {'smoke': ['S'], 'sim': [], 'analysis': [], 'prereg': []}.get(PLAN_PRESET, CLASSES)
for cls in NEEDED_CLASSES:
    build_adapter_class(cls)
disk = sum(f.stat().st_size for f in ADAPTER_ROOT.rglob('*.safetensors')) / 1e9 if ADAPTER_ROOT.exists() else 0
print(f'Adapter cache on disk: {disk:.1f} GB in {ADAPTER_ROOT}')

# %% [markdown]
# ### 2.2 Synthetic generator for N adapters
# m3's generator, with `n_adapters` from the configuration. Factors (proposal §4.2), each varied independently:
#
# | Factor | Argument | Model |
# |---|---|---|
# | Arrival pattern | `burst` | `None` = Poisson. Otherwise on/off (MMPP-2): "on" periods `on_mult`× faster, same long-run mean rate |
# | Popularity skew | `zipf_s` | P(rank k) ∝ 1/k^s over the N adapters; adapter 1 is the most popular |
# | Temporal locality | `locality` | With probability `p_repeat`, reuse one of the last `window` adapters |
# | Drift | `drift` | Popularity ranking reverses, `abrupt` or `gradual`; new: `severity` ∈ [0, 1] mixes old and reversed popularity |
# | Cycle (new) | `cycle` | Next adapter = previous + 1 (mod N) with probability p: a positive control for the Markov predictor |
#
# The Phase 5 sweeps are named `sweep_<factor>_<level>`, e.g. `sweep_burst_8` or `sweep_cycle_0.9`.

# %%
SCENARIO_SPECS = {
    'uniform_steady': dict(zipf_s=0.0),
    'skewed_steady':  dict(zipf_s=1.2),
    'skewed_bursty':  dict(zipf_s=1.2, burst=dict(on_mult=4.0, mean_on_s=3.0, mean_off_s=6.0)),
    'skewed_local':   dict(zipf_s=0.6, locality=dict(p_repeat=0.5, window=3)),
    'drift_abrupt':   dict(zipf_s=1.2, drift=dict(kind='abrupt', at_frac=0.5, severity=1.0)),
    'drift_gradual':  dict(zipf_s=1.2, drift=dict(kind='gradual', at_frac=0.3, end_frac=0.7, severity=1.0)),
}
ALL_SCENARIOS = list(SCENARIO_SPECS) + ['azure_2021']
SWEEPS = {'burst': [1, 2, 4, 8], 'skew': [0.0, 0.6, 1.2, 1.8], 'locality': [0.0, 0.3, 0.6],
          'drift': [0.0, 0.5, 1.0], 'cycle': [0.0, 0.5, 0.9]}
SWEEP_SCENARIOS = [f'sweep_{f}_{v:g}' for f, levels in SWEEPS.items() for v in levels]


def spec_for(scenario):
    """Generator arguments for a named scenario or sweep point."""
    if scenario in SCENARIO_SPECS:
        return SCENARIO_SPECS[scenario]
    if scenario in STRUCT_SPECS:
        return STRUCT_SPECS[scenario]
    _, factor, level = scenario.split('_', 2)
    v = float(level)
    if factor == 'burst':
        return dict(zipf_s=1.2, burst=None if v == 1 else dict(on_mult=v, mean_on_s=3.0, mean_off_s=6.0))
    if factor == 'skew':
        return dict(zipf_s=v)
    if factor == 'locality':
        return dict(zipf_s=0.6, locality=dict(p_repeat=v, window=3) if v else None)
    if factor == 'drift':
        return dict(zipf_s=1.2, drift=dict(kind='abrupt', at_frac=0.5, severity=v))
    if factor == 'cycle':
        return dict(zipf_s=1.2, cycle=v)
    raise ValueError(scenario)


def drift_start_s(scenario, duration=None):
    d = spec_for(scenario).get('drift') if scenario != 'azure_2021' else None
    return None if not d or not d.get('severity', 1.0) else d['at_frac'] * (duration or CONFIG['duration_s'])


def zipf_probs(n, s):
    w = 1.0 / np.arange(1, n + 1) ** s
    return w / w.sum()


def arrival_times(rng, duration_s, rate, burst=None):
    """Poisson arrivals, or a two-state on/off process with the same long-run mean rate."""
    if burst is None:
        n = rng.poisson(rate * duration_s)
        return np.sort(rng.uniform(0, duration_s, n)), np.zeros(n, dtype=bool)
    on_frac = burst['mean_on_s'] / (burst['mean_on_s'] + burst['mean_off_s'])
    off_rate = rate / (on_frac * burst['on_mult'] + (1 - on_frac))
    on_rate = burst['on_mult'] * off_rate
    times, flags, t, on = [], [], 0.0, False
    while t < duration_s:
        end = min(t + rng.exponential(burst['mean_on_s'] if on else burst['mean_off_s']), duration_s)
        k = rng.poisson((on_rate if on else off_rate) * (end - t))
        times.extend(rng.uniform(t, end, k))
        flags.extend([on] * k)
        t, on = end, not on
    order = np.argsort(times)
    return np.asarray(times, dtype=float)[order], np.asarray(flags, dtype=bool)[order]


def make_synthetic_trace(name, seed, rate, n_adapters, duration_s=None, zipf_s=1.0, burst=None, locality=None,
                         drift=None, cycle=0.0):
    """One row per request: arrival_s and adapter_id (1..n)."""
    duration_s = duration_s or CONFIG['duration_s']
    n = int(n_adapters)
    rng = np.random.default_rng(seed)
    times, in_burst = arrival_times(rng, duration_s, rate, burst)
    p_old = zipf_probs(n, zipf_s)
    p_new = p_old[::-1]
    sev = drift.get('severity', 1.0) if drift else 0.0

    def drift_weight(t):
        if not drift:
            return 0.0
        start = drift['at_frac'] * duration_s
        if drift['kind'] == 'abrupt':
            return sev * float(t >= start)
        return sev * float(np.clip((t - start) / (drift['end_frac'] * duration_s - start), 0.0, 1.0))

    adapters, weights, kinds = [], [], []
    for t in times:
        w = drift_weight(t)
        if cycle and adapters and rng.random() < cycle:
            adapters.append(adapters[-1] % n + 1)
            kinds.append('cycle')
        elif locality and adapters and rng.random() < locality['p_repeat']:
            adapters.append(int(rng.choice(adapters[-locality['window']:])))
            kinds.append('repeat')
        else:
            adapters.append(int(rng.choice(n, p=(1 - w) * p_old + w * p_new)) + 1)
            kinds.append('draw')
        weights.append(w)
    return pd.DataFrame({'arrival_s': times, 'adapter_id': np.asarray(adapters, dtype=int), 'drift_weight': weights,
                         'in_burst': in_burst, 'kind': kinds, 'scenario': name})

# %% [markdown]
# ### 2.2b Structured workloads (exploratory, added 9 Dec after Phases 2-12; report as exploratory)
# Phases 3-12 showed that history-only predictors tie LRU. In every workload above each request is drawn independently, so
# history carries nothing beyond popularity, which LRU already uses. These three workloads add structure that real serving
# traffic has. Every parameter below was fixed **before** any simulation and is recorded in `struct_prereg.json`.
#
# | Scenario | Structured part (share of requests) | Background part |
# |---|---|---|
# | `chat_sessions` | 70%: sessions start as a Poisson process on adapters drawn from Zipf 0.8; 2 + Geometric(1/3) - 1 turns (mean 4); think time between turns lognormal, median 10 s, sigma 0.8 | 30%: Zipf 1.2 |
# | `periodic_tenants` | 50%: round(0.5 x rate x 20 s) tenants (at most N/2) on random adapters, each firing every U(10, 30) s with a random phase and N(0, 0.5 s) jitter | 50%: Zipf 1.2, plus whatever rate the N/2 cap removes from the periodic part |
# | `agent_pipelines` | 60%: workflows of min(8, N/4) types, type drawn from Zipf 0.8; each runs entry adapter, then one of 3 specialists (0.6 / 0.3 / 0.1), then a final adapter with probability 0.5; U(0.3, 1.5) s between steps | 40%: Zipf 1.2 |
#
# Each trace is one continuous process over (-D, D): the part before t = 0 is the warm-start history (`history_for`), the part
# after is the measured trace, so sessions and schedules run across t = 0 as on a server that was already running. The trace is
# open-loop: a pipeline's next step arrives at a fixed delay, not when the previous step finishes.

# %%
STRUCT_SPECS = {
    'chat_sessions': dict(kind='sessions', share=0.7, zipf_tenant=0.8, zipf_bg=1.2, turns_p=1 / 3, think_median_s=10.0,
                          think_sigma=0.8),
    'periodic_tenants': dict(kind='periodic', share=0.5, zipf_bg=1.2, period_lo_s=10.0, period_hi_s=30.0, jitter_sd_s=0.5),
    'agent_pipelines': dict(kind='pipelines', share=0.6, zipf_bg=1.2, zipf_type=0.8, max_types=8,
                            spec_probs=(0.6, 0.3, 0.1), p_final=0.5, delay_lo_s=0.3, delay_hi_s=1.5),
}
STRUCT_SCENARIOS = list(STRUCT_SPECS)


def _struct_process(scenario, seed, rate, n, D):
    """Requests over (-D, D) for a structured scenario: arrays (times, adapters, kinds)."""
    sp, rng = STRUCT_SPECS[scenario], np.random.default_rng(seed)
    T0, T1 = -D, D
    times, ads, kinds = [], [], []
    # background: Poisson with Zipf popularity
    k = rng.poisson((1 - sp['share']) * rate * (T1 - T0))
    times += list(rng.uniform(T0, T1, k))
    ads += list(rng.choice(n, k, p=zipf_probs(n, sp['zipf_bg'])) + 1)
    kinds += ['draw'] * k
    if sp['kind'] == 'sessions':
        mean_turns = 1 + 1 / sp['turns_p']
        warm = 120.0                                    # sessions may start before T0 and still be open at T0
        k = rng.poisson(sp['share'] * rate / mean_turns * (T1 - T0 + warm))
        for t0 in rng.uniform(T0 - warm, T1, k):
            a = int(rng.choice(n, p=zipf_probs(n, sp['zipf_tenant']))) + 1
            turns = 1 + int(rng.geometric(sp['turns_p']))
            t = t0
            for i in range(turns):
                if i:
                    t += float(rng.lognormal(np.log(sp['think_median_s']), sp['think_sigma']))
                if T0 <= t < T1:
                    times.append(t); ads.append(a); kinds.append('session')
    elif sp['kind'] == 'periodic':
        m = int(min(n // 2, max(1, round(sp['share'] * rate * 0.5 * (sp['period_lo_s'] + sp['period_hi_s'])))))
        for a in rng.choice(n, m, replace=False) + 1:
            per = float(rng.uniform(sp['period_lo_s'], sp['period_hi_s']))
            t = T0 + float(rng.uniform(0, per))
            while t < T1:
                tj = t + float(rng.normal(0, sp['jitter_sd_s']))
                if T0 <= tj < T1:
                    times.append(tj); ads.append(int(a)); kinds.append('periodic')
                t += per
        short = sp['share'] * rate - m / (0.5 * (sp['period_lo_s'] + sp['period_hi_s']))
        if short > 0:                                   # capped at N/2 tenants: background fills the rest of the rate
            k = rng.poisson(short * (T1 - T0))
            times += list(rng.uniform(T0, T1, k))
            ads += list(rng.choice(n, k, p=zipf_probs(n, sp['zipf_bg'])) + 1)
            kinds += ['draw'] * k
    elif sp['kind'] == 'pipelines':
        K = int(max(1, min(sp['max_types'], n // 4)))
        roles = rng.permutation(n)[:K * 5] + 1 if n >= K * 5 else rng.choice(n, K * 5) + 1
        roles = roles.reshape(K, 5)                     # entry, 3 specialists, final
        mean_steps = 2 + sp['p_final']
        warm = 5.0
        k = rng.poisson(sp['share'] * rate / mean_steps * (T1 - T0 + warm))
        for t0 in rng.uniform(T0 - warm, T1, k):
            r = roles[int(rng.choice(K, p=zipf_probs(K, sp['zipf_type'])))]
            steps = [r[0], r[1 + int(rng.choice(3, p=sp['spec_probs']))]] + ([r[4]] if rng.random() < sp['p_final'] else [])
            t = t0
            for i, a in enumerate(steps):
                if i:
                    t += float(rng.uniform(sp['delay_lo_s'], sp['delay_hi_s']))
                if T0 <= t < T1:
                    times.append(t); ads.append(int(a)); kinds.append('pipeline')
    o = np.argsort(times)
    return np.asarray(times, float)[o], np.asarray(ads, int)[o], np.asarray(kinds)[o]


def make_struct_trace(scenario, seed, rate, n_adapters, duration_s=None, part='trace'):
    """The measured trace (t in [0, D)) or its warm-start history (t in [-D, 0), shifted to [0, D))."""
    D = duration_s or CONFIG['duration_s']
    t, a, k = _struct_process(scenario, seed, rate, int(n_adapters), D)
    m = t >= 0 if part == 'trace' else t < 0
    return pd.DataFrame({'arrival_s': t[m] + (0 if part == 'trace' else D), 'adapter_id': a[m], 'drift_weight': 0.0,
                         'in_burst': False, 'kind': k[m], 'scenario': scenario})


# %% [markdown]
# ### 2.3 Azure Functions 2021 trace
# As in m3: no public trace has LoRA adapter IDs, so (following dLoRA and Predictive-LoRA) **each serverless function stands in for
# an adapter**. A 3-minute window's N busiest functions map to adapters 1 … N, compressed to the trace duration and thinned to the
# target rate. For N = 64 fewer windows have 64 functions with ≥ 3 requests each; if fewer than `azure_min_windows` qualify, the
# per-function minimum is relaxed to 1; if still too few, `azure_2021` runs only for the smaller libraries. The choice is printed and
# saved in `traces/azure_windows.json`.
#
# Extracting the `.rar` needs `unrar` (`sudo apt install unrar`); `bsdtar` or `7z` also work. After the first extraction only the
# compact `azure_functions_2021_compact.csv.gz` is read.

# %%
AZURE_DIR = LAB / 'azure'
AZURE_DIR.mkdir(exist_ok=True)
AZURE_COMPACT = AZURE_DIR / 'azure_functions_2021_compact.csv.gz'


def extract_rar(rar, dest):
    for tool, args in (('unrar', ['x', '-o+', str(rar), str(dest) + os.sep]), ('bsdtar', ['-xf', str(rar), '-C', str(dest)]),
                       ('7z', ['x', '-y', f'-o{dest}', str(rar)]), ('7zz', ['x', '-y', f'-o{dest}', str(rar)])):
        exe = shutil.which(tool)
        if exe and subprocess.run([exe] + args, capture_output=True).returncode == 0:
            return tool
    raise RuntimeError('No RAR extractor found. In WSL run: sudo apt install -y unrar')


def load_azure_functions_2021():
    if AZURE_COMPACT.exists():
        return pd.read_csv(AZURE_COMPACT)
    rar = AZURE_DIR / 'AzureFunctionsInvocationTraceForTwoWeeksJan2021.rar'
    txt = AZURE_DIR / 'AzureFunctionsInvocationTraceForTwoWeeksJan2021.txt'
    if not txt.exists():
        if not rar.exists() or rar.stat().st_size < 1_000_000:
            import urllib.request
            print('Downloading the Azure Functions 2021 trace (~18 MB)...')
            urllib.request.urlretrieve(CONFIG['azure_url'], rar)
        print('Extracted with', extract_rar(rar, AZURE_DIR))
    raw = pd.read_csv(txt, dtype={'app': 'category', 'func': 'category'})
    compact = pd.DataFrame({'start_s': (raw['end_timestamp'] - raw['duration']).round(4),
                            'function': raw.groupby(['app', 'func'], observed=True).ngroup().astype('int32')})
    compact.to_csv(AZURE_COMPACT, index=False)
    del raw
    gc.collect()
    return compact


def azure_windows(compact, k, window_s, min_requests, min_per_function):
    """Score every minute-aligned window; keep those with enough top-k traffic."""
    minute = np.clip((compact['start_s'].to_numpy() // 60).astype(int), 0, None)
    func = compact['function'].to_numpy()
    counts = np.zeros((minute.max() + 1, func.max() + 1), dtype=np.int32)
    np.add.at(counts, (minute, func), 1)
    w = int(window_s // 60)
    csum = np.cumsum(counts, axis=0, dtype=np.int64)
    win = csum[w - 1:] - np.vstack([np.zeros((1, counts.shape[1]), dtype=np.int64), csum[:-w]])
    topk = -np.sort(-win, axis=1)[:, :k]
    total = topk.sum(axis=1)
    frame = pd.DataFrame({'start_s': np.arange(len(win)) * 60.0, 'topk_requests': total,
                          'kth_count': topk[:, -1], 'top1_share': topk[:, 0] / np.maximum(total, 1)})
    return frame[(frame.topk_requests >= min_requests) & (frame.kth_count >= min_per_function)].reset_index(drop=True)


def azure_to_trace(compact, start_s, rate, seed, k, name='azure_2021'):
    window_s, duration = CONFIG['azure_window_s'], CONFIG['duration_s']
    window = compact[(compact.start_s >= start_s) & (compact.start_s < start_s + window_s)]
    top = window['function'].value_counts().head(k)
    mapping = {f: i + 1 for i, f in enumerate(top.index)}
    sub = window[window['function'].isin(mapping)].sort_values('start_s')
    keep_p = min(1.0, rate * duration / max(len(sub), 1))
    sub = sub[np.random.default_rng(seed).random(len(sub)) < keep_p]
    trace = pd.DataFrame({'arrival_s': ((sub.start_s - start_s) * duration / window_s).to_numpy(),
                          'adapter_id': sub['function'].map(mapping).to_numpy().astype(int),
                          'drift_weight': 0.0, 'in_burst': False, 'kind': 'azure', 'scenario': name})
    info = {'window_start_s': float(start_s), 'time_compression': round(window_s / duration, 2),
            'share_of_window_from_top_k': round(float(top.sum()) / max(len(window), 1), 3),
            'thinning_keep_fraction': round(keep_p, 3), 'target_rate': rate, 'actual_rate': round(len(trace) / duration, 3)}
    return trace, info


AZURE, AZURE_CAND, AZURE_INFO = None, {}, {}
try:
    AZURE = load_azure_functions_2021()
    for n in CONFIG['library_sizes']:
        rule = CONFIG['azure_min_per_function']
        cand = azure_windows(AZURE, n, CONFIG['azure_window_s'], 300, rule)
        if len(cand) < CONFIG['azure_min_windows']:
            rule = 1
            cand = azure_windows(AZURE, n, CONFIG['azure_window_s'], 300, rule)
        usable = len(cand) >= CONFIG['azure_min_windows']
        if usable:
            AZURE_CAND[n] = cand.sort_values('top1_share').reset_index(drop=True)
        AZURE_INFO[n] = {'candidate_windows': int(len(cand)), 'min_per_function': rule, 'usable': usable}
    print(f'Azure 2021: {len(AZURE):,} invocations, {AZURE.function.nunique()} functions; per library size:', AZURE_INFO)
except Exception as exc:
    print('Azure trace unavailable, so azure_2021 is skipped everywhere:', repr(exc))
atomic_write_json(RUN_DIR / 'traces' / 'azure_windows.json', {str(k): v for k, v in AZURE_INFO.items()} or {'available': False})


def azure_ok(n_adapters):
    return int(n_adapters) in AZURE_CAND

# %% [markdown]
# ### 2.4 One function for every trace
# `trace_for(scenario, seed_index, rate, n_adapters)` is the only way traces are made, for the simulator, the GPU and validation,
# so they all see identical requests. Seed index *i* uses RNG seed `CONFIG['seed'] + i`; the simulator and tuning use their own
# seed ranges (`sim_seeds`, `tuning_seeds`), disjoint from the GPU seeds 0–2.

# %%
_TRACE_CACHE = {}


def trace_for(scenario, seed_index, rate, n_adapters, duration_s=None):
    duration_s = duration_s or CONFIG['duration_s']
    key = (scenario, int(seed_index), round(float(rate), 4), int(n_adapters), duration_s)
    if key not in _TRACE_CACHE:
        seed = CONFIG['seed'] + int(seed_index)
        if scenario == 'azure_2021':
            if not azure_ok(n_adapters):
                raise RuntimeError(f'azure_2021 is not available for {n_adapters} adapters')
            cand = AZURE_CAND[int(n_adapters)]
            start = float(cand.loc[len(cand) // 2, 'start_s'] if seed_index == 0 else
                          cand.sample(1, random_state=seed)['start_s'].iloc[0])
            trace = azure_to_trace(AZURE, start, rate, seed, int(n_adapters))[0]
        elif scenario in STRUCT_SPECS:
            trace = make_struct_trace(scenario, seed, rate, n_adapters, duration_s=duration_s)
        else:
            trace = make_synthetic_trace(scenario, seed, rate, n_adapters, duration_s=duration_s, **spec_for(scenario))
        if len(_TRACE_CACHE) > 4000:
            _TRACE_CACHE.clear()
        _TRACE_CACHE[key] = trace.sort_values('arrival_s').reset_index(drop=True)
    return _TRACE_CACHE[key]


def trace_hash(trace):
    h = hashlib.sha256(np.round(trace['arrival_s'].to_numpy(float), 6).tobytes())
    h.update(trace['adapter_id'].to_numpy(np.int64).tobytes())
    return h.hexdigest()[:16]


def scenarios_for(n_adapters, names=None):
    return [s for s in (names or ALL_SCENARIOS) if s != 'azure_2021' or azure_ok(n_adapters)]

# %% [markdown]
# ### 2.5 What the traces look like (one figure per library size)
# Dots are requests (y = adapter id), the grey line is requests per second. Look for the hot adapters near the bottom in skewed
# traces, dense columns in `skewed_bursty`, the hot set moving from bottom to top in drift traces, and many rare adapters at N = 64.

# %%
import matplotlib
import matplotlib.pyplot as plt
from IPython.display import Markdown, display

plt.rcParams.update({'figure.dpi': 100, 'axes.spines.top': False, 'axes.spines.right': False,
                     'axes.grid': True, 'grid.alpha': 0.25, 'font.size': 9})
POLICY_COLORS = {'LRU': '#6b7280', 'Freq-retain': '#92400e', 'EWMA': '#d97706', 'EWMA+R1': '#a855f7',
                 'EWMA+admission': '#2563eb', 'EWMA+idle': '#60a5fa', 'Markov+R1': '#f472b6', 'Markov+admission': '#db2777',
                 'Markov+idle': '#f9a8d4', 'LogReg+R1': '#2dd4bf', 'LogReg+admission': '#0d9488', 'LogReg+idle': '#99f6e4',
                 'Oracle': '#86efac', 'Oracle+R1': '#22c55e', 'Oracle+admission': '#059669', 'Oracle+idle': '#bbf7d0'}


def policy_color(name):
    return POLICY_COLORS.get(name, plt.cm.tab20(sum(map(ord, name)) % 20))


def savefig(fig, name, show=True):
    path = FIG_DIR / f'{name}.png'
    fig.savefig(path, dpi=150, bbox_inches='tight')
    print('saved figure:', path.relative_to(RUN_DIR))
    if show:
        plt.show()
    plt.close(fig)


def placeholder_figure(name, title, message):
    fig, ax = plt.subplots(figsize=(7, 2.2))
    ax.axis('off')
    ax.text(0.5, 0.5, message, ha='center', va='center', fontsize=10, wrap=True)
    ax.set_title(title, fontsize=10)
    savefig(fig, name)


def plot_traces(traces, title, name, n):
    fig, axes = plt.subplots(len(traces), 1, figsize=(11, 1.5 * len(traces)), sharex=True, squeeze=False)
    for ax, (scen, df) in zip(axes[:, 0], traces.items()):
        ax.scatter(df.arrival_s, df.adapter_id, s=4, c=df.adapter_id, cmap='viridis', vmin=1, vmax=n, linewidths=0)
        ax.set_ylim(0.3, n + 0.7)
        ax.set_ylabel('adapter')
        ax.set_title(scen, loc='left', fontsize=9)
        per_s = np.histogram(df.arrival_s, bins=np.arange(0, math.ceil(CONFIG['duration_s']) + 1))[0]
        ax2 = ax.twinx()
        ax2.step(np.arange(len(per_s)), per_s, where='post', color='black', alpha=0.3, lw=1)
        ax2.set_ylabel('req/s', color='gray')
        ax2.grid(False)
    axes[-1, 0].set_xlabel('time since trace start (s)')
    fig.suptitle(title, y=1.0)
    fig.tight_layout()
    savefig(fig, name, show=PLAN_PRESET in ('smoke', 'phase1', 'sim'))


trace_rows = []
for n in CONFIG['library_sizes']:
    cid = config_id('S', n)
    rate = level_rate(cid, 'moderate')
    prev = {s: trace_for(s, 0, rate, n) for s in scenarios_for(n)}
    plot_traces(prev, f'{n} adapters at {rate} req/s ({calib(cid)["source"]}), seed index 0', f'figW_traces_{n}', n)
    for s, df in prev.items():
        trace_rows.append({'library': n, 'scenario': s, 'requests': len(df),
                           'top_adapter_share': round(df.adapter_id.value_counts(normalize=True).iloc[0], 3),
                           'distinct_adapters': df.adapter_id.nunique(),
                           'peak_req_per_s': int(np.histogram(df.arrival_s, bins=np.arange(0, CONFIG['duration_s'] + 1))[0].max())})
TRACE_TABLE = pd.DataFrame(trace_rows)
atomic_to_csv(TRACE_TABLE, RUN_DIR / 'traces' / 'trace_table.csv')
display(TRACE_TABLE.pivot(index='scenario', columns='library', values=['requests', 'top_adapter_share', 'distinct_adapters']))
