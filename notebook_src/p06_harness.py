# %% [markdown]
# ---
# # Part 6: GPU harness
# ### 6.1 How it works (m3 Part 5)
# ```
#  trace ──► replay loop (this process, one thread)
#              1. add requests whose arrival time has come            engine.add_request(...)
#              2. every 0.25 s: close_tick(); decide() → add_lora(c)   prefetch / touch, between steps
#              3. one scheduler + GPU iteration                        engine.step()
#                     ▼
#            vLLM 0.32 LLMEngine, in-process (VLLM_ENABLE_V1_MULTIPROCESSING=0), async_scheduling=False
#                     ▼
#            ResidencyProbe: wraps activate_adapter / set_active_adapters / _load_adapter; never changes a decision
# ```
# * TTFT and end-to-end latency are measured from each request's **scheduled** arrival.
# * Loads are synchronous in vLLM 0.32: an activation runs on the engine thread and stalls every request in flight.
# * Improvements over m3: `ServingLab(config)` takes the configuration and loads that class's first N adapters from the shared
#   cache; the pinned-memory decision is applied before vLLM is imported; predictors receive residency; every tick's decide
#   time and predicted P for every adapter are saved; GPU memory release is checked after every engine shutdown.
# * **vLLM 0.32 leak, worked around here:** the LoRA Triton kernels cache pointer tensors in module-level dicts that are never
#   cleared, which keeps every shut-down engine's LoRA slot buffers alive (≈ 1.4 GB for L64x16). `shutdown()` clears them.
# * **FlashInfer sampler off:** with CUDA graphs on, vLLM JIT-compiles FlashInfer's sampling kernel, and that build fails in this
#   environment (the venv's nvcc and the CUDA headers do not match). Sampling uses vLLM's PyTorch sampler instead. It does not
#   touch LoRA loading, and eager-mode runs never compiled it.

# %%
os.environ['VLLM_ENABLE_V1_MULTIPROCESSING'] = '0'
os.environ['VLLM_NO_USAGE_STATS'] = '1'
os.environ['VLLM_USE_FLASHINFER_SAMPLER'] = '0'   # its JIT build fails here (nvcc vs CUDA headers); eager mode never used it
os.environ.setdefault('VLLM_LOGGING_LEVEL', 'WARNING')
torch = None
if PLAN_PRESET in GPU_PRESETS:
    import torch
    from transformers import AutoTokenizer
    TOKENIZER = AutoTokenizer.from_pretrained(CONFIG['model_id'], revision=MODEL_REVISION)
    _base = TOKENIZER.encode('Explain how a computer cache stores frequently used information. ', add_special_tokens=False)
    PROMPT_TOKENS = (_base * (CONFIG['prompt_tokens'] // len(_base) + 1))[:CONFIG['prompt_tokens']]
    DTYPE = 'bfloat16' if torch.cuda.get_device_capability(0)[0] >= 8 else 'half'
    print('dtype', DTYPE, '| capability', torch.cuda.get_device_capability(0), '| prompt tokens', len(PROMPT_TOKENS))


class ResidencyProbe:
    """Observe vLLM's GPU LoRA slot cache without changing its decisions (vLLM 0.32, in-process engine)."""

    def __init__(self, engine, payload_bytes):
        self.worker_mgr = self._find_worker_manager(engine)
        self.mgr = self.worker_mgr._adapter_manager
        for attr in ('activate_adapter', 'deactivate_adapter', 'lora_index_to_id', '_active_adapters', 'list_adapters'):
            if not hasattr(self.mgr, attr):
                raise RuntimeError(f'Unexpected vLLM LoRA manager layout (missing {attr}). Use vLLM {VLLM_VERSION}.')
        if not hasattr(self.mgr._active_adapters, 'order'):
            raise RuntimeError('LRU order is not readable; this probe needs vLLM 0.32-style LRUCache.order.')
        self.payload_bytes = payload_bytes
        self.context = {'run': 'setup', 'source': 'setup', 'step': -1, 'inflight': 0}
        self.activations, self.steps, self.loads = [], [], []
        self._seq = 0
        self.t0 = time.perf_counter()
        self._install()

    @staticmethod
    def _find_worker_manager(engine):
        worker = getattr(getattr(getattr(engine, 'model_executor', None), 'driver_worker', None), 'worker', None)
        manager = getattr(getattr(worker, 'model_runner', None), 'lora_manager', None)
        if manager is None:
            manager = engine.collective_rpc(lambda w: w.model_runner.lora_manager)[0]
        return manager

    def next_seq(self):
        self._seq += 1
        return self._seq

    def lru_order(self):
        """Resident adapter ids, least recently used first (element 0 is the next LRU victim)."""
        return [int(a) for a in self.mgr._active_adapters.order]

    def gpu_slots(self):
        return [None if a is None else int(a) for a in self.mgr.lora_index_to_id]

    def cpu_registered(self):
        return sorted(int(a) for a in self.mgr.list_adapters())

    def _install(self):
        probe, mgr, wm = self, self.mgr, self.worker_mgr
        original_activate, original_set_active, original_load = mgr.activate_adapter, wm.set_active_adapters, wm._load_adapter

        def activate_adapter(lora_id):
            before = probe.lru_order()
            if lora_id in before:                     # already resident: vLLM only refreshes the LRU order (a touch)
                return original_activate(lora_id)
            events = (torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True))
            events[0].record()
            start = time.perf_counter()
            result = original_activate(lora_id)       # vLLM's own LRU eviction + copy into the slot
            end = time.perf_counter()
            events[1].record()
            after = probe.lru_order()
            probe.activations.append({**probe.context, 'seq': probe.next_seq(), 't_s': start - probe.t0,
                                      'adapter_id': int(lora_id), 'host_ms': 1e3 * (end - start),
                                      'gpu_before': before, 'gpu_after': after,
                                      'evicted': [a for a in before if a not in after],
                                      'payload_bytes': probe.payload_bytes.get(int(lora_id)), '_cuda': events})
            return result

        def set_active_adapters(requests, mapping):
            probe.steps.append({'run': probe.context['run'], 'step': probe.context['step'], 'seq': probe.next_seq(),
                                't_s': time.perf_counter() - probe.t0,
                                'adapters': sorted({int(r.lora_int_id) for r in requests if r})})
            return original_set_active(requests, mapping)

        def load_adapter(lora_request):
            start = time.perf_counter()
            result = original_load(lora_request)
            probe.loads.append({**probe.context, 'seq': probe.next_seq(), 'adapter_id': int(lora_request.lora_int_id),
                                'ms': 1e3 * (time.perf_counter() - start)})
            return result

        mgr.activate_adapter = activate_adapter
        wm.set_active_adapters = set_active_adapters
        wm._load_adapter = load_adapter

    def reset_gpu(self):
        """Empty every GPU slot; CPU copies stay. Only call when no request is in flight."""
        torch.cuda.synchronize()
        for a in self.lru_order():
            self.mgr.deactivate_adapter(a)
        self.mgr._last_mapping = None
        if hasattr(self.mgr, '_last_slot_layout'):
            self.mgr._last_slot_layout = None
        if self.lru_order() or any(s is not None for s in self.gpu_slots()):
            raise RuntimeError(f'GPU slot reset failed: {self.gpu_slots()}')

    def take(self, run):
        """Remove and return (activations, steps, loads) for `run`; resolves CUDA timings."""
        torch.cuda.synchronize()
        out = []
        for name in ('activations', 'steps', 'loads'):
            log = getattr(self, name)
            mine = [e for e in log if e.get('run') == run]
            setattr(self, name, [e for e in log if e.get('run') != run])
            for e in mine:
                ev = e.pop('_cuda', None)
                if ev is not None:
                    e['cuda_ms'] = ev[0].elapsed_time(ev[1])
            out.append(mine)
        return tuple(out)

    def drop_other_runs(self):
        for name in ('activations', 'steps', 'loads'):
            setattr(self, name, [])

# %% [markdown]
# ### 6.2 Engine wrapper
# `ServingLab(config_id)` starts one engine for one configuration: `max_lora_rank` = the class's rank, `max_cpu_loras` = library
# size, `max_loras` = slots. It registers the class's adapters 1 … N in the CPU cache (checked), empties the GPU slots and warms
# up with two rounds of every adapter. `shutdown()` releases it and checks that GPU memory came back.

# %%
GPU_FREE_BASELINE = None


def clear_vllm_lora_caches():
    """vLLM 0.32 caches LoRA kernel pointer tensors in module-level dicts (vllm.lora.ops.triton_ops.utils._LORA_A_PTR_DICT,
    _LORA_B_PTR_DICT, ...), keyed by data_ptr and never cleared. They keep a shut-down engine's GPU LoRA slot buffers alive
    (1.4 GB for L64x16). Clearing them after shutdown releases that memory."""
    n = 0
    for name, mod in list(sys.modules.items()):
        if name.startswith('vllm.lora.ops'):
            for k, v in list(vars(mod).items()):
                if k.endswith('_DICT') and isinstance(v, dict):
                    n += len(v)
                    v.clear()
    return n


class ServingLab:
    def __init__(self, cid):
        global GPU_FREE_BASELINE
        from vllm import EngineArgs, LLMEngine, SamplingParams
        from vllm.lora.request import LoRARequest
        from vllm.sampling_params import RequestOutputKind
        self.cid, self.p = cid, parse_config(cid)
        self.n_slots, self.n = self.p['slots'], self.p['lib']
        self.ids = list(range(1, self.n + 1))
        man = adapter_manifest(self.p['cls'])
        missing = [a for a in self.ids if str(a) not in man['adapters']]
        if missing:
            raise RuntimeError(f'{cid}: adapters {missing[:5]}... of class {self.p["cls"]} are not built')
        self.manifest = {a: man['adapters'][str(a)] for a in self.ids}
        if GPU_FREE_BASELINE is None:
            GPU_FREE_BASELINE = torch.cuda.mem_get_info()[0]
        args = EngineArgs(
            model=CONFIG['model_id'], revision=MODEL_REVISION, tokenizer_revision=MODEL_REVISION,
            dtype=DTYPE, seed=CONFIG['seed'], max_model_len=CONFIG['max_model_len'],
            max_num_seqs=CONFIG['max_num_seqs'], max_num_batched_tokens=CONFIG['max_num_batched_tokens'],
            gpu_memory_utilization=CONFIG['gpu_memory_utilization'], enforce_eager=(self.p['mode'] == 'eager'),
            enable_prefix_caching=False, enable_lora=True, max_loras=self.n_slots, max_cpu_loras=self.n,
            max_lora_rank=self.p['rank'], lora_dtype='auto', distributed_executor_backend='uni',
            async_scheduling=False, disable_log_stats=True)
        self.engine_args = {k: (v if isinstance(v, (int, float, str, bool, type(None))) else str(v)) for k, v in vars(args).items()}
        start = time.perf_counter()
        self.engine = LLMEngine.from_engine_args(args)
        self.startup_s = time.perf_counter() - start
        self.lora = {a: LoRARequest(f'{self.p["cls"]}_{a:03d}', a, self.manifest[a]['path']) for a in self.ids}
        self.params = SamplingParams(temperature=0.0, max_tokens=CONFIG['output_tokens'], ignore_eos=True,
                                     output_kind=RequestOutputKind.DELTA)
        self.probe = ResidencyProbe(self.engine, {a: self.manifest[a]['payload_bytes'] for a in self.ids})
        self.probe.context.update(run='setup', source='cpu_preload')
        t = time.perf_counter()
        for request in self.lora.values():
            self.engine.add_lora(request)
        self.register_s = time.perf_counter() - t
        if self.probe.cpu_registered() != self.ids:
            raise RuntimeError(f'CPU cache holds {self.probe.cpu_registered()[:10]}..., expected 1..{self.n}')
        self.probe.reset_gpu()
        self.warm_up()
        free, total = torch.cuda.mem_get_info()
        print(f'Engine {cid} ({DTYPE}, rank {self.p["rank"]}, {self.n} adapters in CPU, {self.n_slots} GPU slots) ready: '
              f'start {self.startup_s:.0f} s, adapter registration {self.register_s:.0f} s; GPU free {free / 2**30:.1f}/{total / 2**30:.1f} GiB')

    def add(self, request_id, adapter_id):
        self.engine.add_request(request_id, {'prompt_token_ids': list(PROMPT_TOKENS)}, self.params,
                                lora_request=self.lora[adapter_id])

    def prefetch(self, adapter_id):
        """vLLM's public API: for a CPU-cached adapter this activates it on the GPU (LRU picks the victim), or touches it."""
        return self.engine.add_lora(self.lora[adapter_id])

    def drain(self):
        while self.engine.has_unfinished_requests():
            self.engine.step()

    def warm_up(self):
        self.probe.context.update(run='warmup', source='demand')
        for round_ in range(2):
            for a in self.ids:
                self.add(f'warmup-{round_}-{a}', a)
            self.drain()
        self.probe.drop_other_runs()
        self.probe.reset_gpu()

    def shutdown(self):
        try:
            self.engine.engine_core.shutdown()
        except Exception as exc:
            print('engine shutdown warning:', exc)
        self.engine = self.probe = None
        clear_vllm_lora_caches()
        gc.collect()
        try:
            from vllm.distributed.parallel_state import cleanup_dist_env_and_memory
            cleanup_dist_env_and_memory()
        except Exception as exc:
            print('distributed cleanup warning:', exc)
        torch.cuda.empty_cache()
        free, total = torch.cuda.mem_get_info()
        released = GPU_FREE_BASELINE is None or free >= GPU_FREE_BASELINE - 0.75 * 2**30
        print(f'Engine {self.cid} released; GPU free {free / 2**30:.1f}/{total / 2**30:.1f} GiB '
              f"({'OK' if released else 'NOT fully released'})")
        if not released:
            raise RuntimeError(f'GPU memory not released after shutting down {self.cid}')

# %% [markdown]
# ### 6.3 Replay loop and per-replay summary
# `replay()` is m3's loop with: residency passed to `close_tick`; `touch` actions (Freq-retain); per-tick timing of
# `close_tick` + `decide`; each decision tick's predicted P for every adapter; a fault-injection hook for the recovery checks.
# `summarize_run()` joins request rows with the probe logs:
# * **Demand load** = an activation inside `engine.step()`; **useful/wasted prefetch** = did a step use it before its next eviction;
#   **wasted MB** = bytes of wasted prefetches; **prefetch-induced load** = a demand load within H of a prefetch evicting that adapter.
# * **Load delay per request** = Σ (activation host ms × requests in flight) ÷ requests.

# %%
FAULT_ACTIVE = None          # set by the runner for the replay that should fail (recovery checks)


def fault_hook(clock_s):
    if FAULT_ACTIVE and clock_s > 10.0:
        if FAULT_ACTIVE == 'exception':
            raise RuntimeError('injected fault (FAULT=exception)')
        if FAULT_ACTIVE == 'hang':
            print('injected hang: sleeping until the watchdog ends the process', flush=True)
            while True:
                time.sleep(1)
        if FAULT_ACTIVE == 'kill':
            print('injected kill: ending the process mid-replay', flush=True)
            os._exit(9)


def replay(lab, trace, policy, run, guard_s=None, prime=None):
    """Replay one trace under one policy. Returns (requests, decisions, step_ms, run start offset, prediction log).
    prime: adapters loaded before t = 0, least recently used first (warm start, Phase 13 on); those loads are not measured."""
    eng, probe = lab.engine, lab.probe
    if eng.has_unfinished_requests():
        raise RuntimeError('Engine still has unfinished requests from a previous run.')
    probe.reset_gpu()
    if prime:
        probe.context.update(run=f'{run}~prime', source='prime', step=0, inflight=0)
        for a in prime:
            lab.prefetch(int(a))
        torch.cuda.synchronize()
        probe.take(f'{run}~prime')                  # discard the priming loads
        if probe.lru_order() != [int(a) for a in prime]:
            raise RuntimeError(f'warm start failed: LRU order {probe.lru_order()} != prime {list(prime)}')
    policy.reset(trace)
    probe.context.update(run=run, source='demand', step=0, inflight=0)
    arrivals = list(zip(trace['arrival_s'].to_numpy(float), trace['adapter_id'].to_numpy(int)))
    n, i, step = len(arrivals), 0, 0
    rows, inflight, decisions, step_ms = {}, {}, [], []
    pred_t, pred_p, tick_ms = [], [], []
    tick = policy.cfg.get('tick_s', CONFIG['tick_s'])     # Look policies tick every 25 ms (Phase 7); all others 0.25 s
    next_tick = tick
    last_arrival = float(trace['arrival_s'].max()) if n else 0.0
    guard_s = guard_s or max(last_arrival + 120.0, 2.5 * CONFIG['duration_s'])
    t0 = time.perf_counter()

    def clock():
        return time.perf_counter() - t0

    def admit(until):
        nonlocal i
        while i < n and arrivals[i][0] <= until:
            t_sched, a = arrivals[i]
            rid = f'{run}#{i}'
            rows[rid] = {'req': i, 'adapter_id': int(a), 'arrival_s': t_sched, 'added_s': clock(),
                         'resident_at_arrival': int(a) in probe.lru_order(), 'add_seq': probe.next_seq(),
                         'first_token_s': np.nan, 'first_seq': np.nan, 'finish_s': np.nan, 'tokens': 0}
            lab.add(rid, int(a))
            inflight[rid] = int(a)
            policy.observe(int(a), t_sched)
            i += 1

    while True:
        now = clock()
        if next_tick <= now:                       # predictor ticks, in time order; a tick sees only earlier arrivals
            s = time.perf_counter()
            resident = probe.lru_order()
            while next_tick <= now:
                admit(next_tick - 1e-9)
                policy.close_tick(next_tick, set(resident))
                decided_at, next_tick = next_tick, next_tick + tick
            view = {'resident_lru': probe.lru_order(), 'busy': set(inflight.values()), 'inflight': len(inflight)}
            out = policy.decide(decided_at, view)
            tick_ms.append(1e3 * (time.perf_counter() - s))
            if policy.rule != 'retain':
                pred_t.append(decided_at)
                pred_p.append(policy.pred.probs()[1:].astype(np.float32))
            for d in out:
                d.update(wall_s=clock(), step=step, control_ms=0.0)
                if d['action'] in ('prefetch', 'touch'):
                    s = time.perf_counter()
                    probe.context.update(source='touch', inflight=len(inflight))
                    for a in d['touches']:
                        lab.prefetch(a)
                    if d['action'] == 'prefetch':
                        probe.context['source'] = 'prefetch'
                        lab.prefetch(d['candidate'])
                    probe.context['source'] = 'demand'
                    d['control_ms'] = 1e3 * (time.perf_counter() - s)
                    d['gpu_after'] = probe.lru_order()
                decisions.append(d)
        admit(clock())
        fault_hook(clock())
        if eng.has_unfinished_requests():
            probe.context.update(step=step, inflight=len(inflight))
            s = time.perf_counter()
            outputs = eng.step()
            e = time.perf_counter()
            step_ms.append(1e3 * (e - s))
            step += 1
            for out in outputs:
                row = rows.get(out.request_id)
                if row is None:
                    continue
                new_tokens = sum(len(c.token_ids) for c in out.outputs)
                if new_tokens and np.isnan(row['first_token_s']):
                    row['first_token_s'], row['first_seq'] = e - t0, probe.next_seq()
                row['tokens'] += new_tokens
                if out.finished:
                    row['finish_s'] = e - t0
                    inflight.pop(out.request_id, None)
        elif i >= n:
            break
        else:
            time.sleep(max(0.0, min(arrivals[i][0], next_tick) - clock()))
        if clock() > guard_s:
            raise RuntimeError(f'{run}: replay exceeded {guard_s:.0f} s; the engine is overloaded or stuck.')

    req = pd.DataFrame(list(rows.values()))
    if len(req):
        req['ttft_ms'] = 1e3 * (req.first_token_s - req.arrival_s)
        req['queue_lag_ms'] = 1e3 * (req.added_s - req.arrival_s)
        req['e2e_ms'] = 1e3 * (req.finish_s - req.arrival_s)
    preds = {'ticks': np.asarray(pred_t, float),
             'P': np.asarray(pred_p, np.float16).reshape(len(pred_t), lab.n), 'tick_ms': np.asarray(tick_ms, float)}
    return req, decisions, step_ms, t0 - probe.t0, preds


def summarize_run(req, decisions, step_ms, acts, steps, loads, meta, t_offset, payload, tick_ms, slots):
    """Join request rows with probe logs; return (summary dict, enriched requests, activation rows)."""
    H = CONFIG['horizon_s']
    for e in acts:
        e['run_t_s'] = e['t_s'] - t_offset
    evictions = defaultdict(list)
    for e in acts:
        for v in e['evicted']:
            evictions[v].append((e['seq'], e['source'], e['t_s']))
    uses = defaultdict(list)
    for s in steps:
        for a in s['adapters']:
            uses[a].append(s['seq'])
    useful = wasted = induced = 0
    for e in acts:
        a = e['adapter_id']
        if e['source'] == 'prefetch':
            end = min([seq for seq, _, _ in evictions[a] if seq > e['seq']], default=math.inf)
            e['prefetch_outcome'] = 'useful' if any(e['seq'] < u < end for u in uses[a]) else 'wasted'
            useful += e['prefetch_outcome'] == 'useful'
            wasted += e['prefetch_outcome'] == 'wasted'
        if e['source'] == 'demand':
            prior = [ev for ev in evictions[a] if ev[0] < e['seq']]
            last = max(prior) if prior else None
            e['induced_by_prefetch'] = bool(last and last[1] == 'prefetch' and e['t_s'] - last[2] <= H)
            induced += e['induced_by_prefetch']
    demand = [e for e in acts if e['source'] == 'demand']
    pref = [e for e in acts if e['source'] == 'prefetch']
    demand_by_adapter = defaultdict(list)
    for e in demand:
        demand_by_adapter[e['adapter_id']].append(e['seq'])
    req = req.copy()
    req['waited_for_load'] = [any(r.add_seq < s < r.first_seq for s in demand_by_adapter[r.adapter_id]) for r in req.itertuples()]
    reasons = Counter(d['reason'] for d in decisions if d['action'] == 'skip')
    ttft, e2e = req['ttft_ms'].dropna(), req['e2e_ms'].dropna()
    nreq = max(len(req), 1)
    run_s = float(req['finish_s'].max()) if len(req) else float('nan')
    stall_ms = sum(e['host_ms'] for e in acts)
    summary = {
        **meta,
        'requests': len(req), 'completed': int(req['finish_s'].notna().sum()),
        'tokens_ok': bool((req['tokens'] == CONFIG['output_tokens']).all()),
        'ttft_mean_ms': ttft.mean(), 'ttft_p50_ms': ttft.quantile(0.50), 'ttft_p95_ms': ttft.quantile(0.95),
        'ttft_p99_ms': ttft.quantile(0.99), 'e2e_mean_ms': e2e.mean(), 'e2e_p95_ms': e2e.quantile(0.95),
        'queue_lag_p95_ms': req['queue_lag_ms'].quantile(0.95),
        'hit_at_arrival': req['resident_at_arrival'].mean(), 'waited_for_load_frac': req['waited_for_load'].mean(),
        'demand_loads': len(demand), 'prefetch_loads': len(pref), 'useful_prefetches': useful, 'wasted_prefetches': wasted,
        'wasted_MB': sum(payload[e['adapter_id']] for e in pref if e.get('prefetch_outcome') == 'wasted') / 1e6,
        'prefetch_MB': sum(payload[e['adapter_id']] for e in pref) / 1e6,
        'prefetch_induced_loads': induced,
        'demand_per100': 100 * len(demand) / nreq, 'prefetch_per100': 100 * len(pref) / nreq,
        'induced_per100': 100 * induced / nreq, 'wasted_per100': 100 * wasted / nreq, 'useful_per100': 100 * useful / nreq,
        'useful_prefetch_rate': useful / len(pref) if pref else np.nan,
        'load_delay_ms_per_req': sum(e['host_ms'] * e.get('inflight', 0) for e in acts) / nreq,
        'stall_share': (stall_ms / 1e3) / run_s if run_s > 0 else np.nan,
        'activation_ms_median': float(np.median([e['host_ms'] for e in acts])) if acts else np.nan,
        'demand_activation_ms_median': float(np.median([e['host_ms'] for e in demand])) if demand else np.nan,
        'evictions': sum(len(e['evicted']) for e in acts),
        'max_resident': max([len(e['gpu_after']) for e in acts], default=0), 'slots': slots,
        'cpu_reloads': len(loads),
        'steps': len(step_ms), 'step_ms_mean': float(np.mean(step_ms)) if step_ms else np.nan,
        'step_ms_p50': float(np.median(step_ms)) if step_ms else np.nan,
        'prefetch_control_ms_total': float(sum(d.get('control_ms', 0.0) for d in decisions)),
        'touch_actions': sum(d['action'] == 'touch' for d in decisions),
        'tick_ms_median': float(np.median(tick_ms)) if len(tick_ms) else np.nan,
        'tick_ms_p99': float(np.quantile(tick_ms, 0.99)) if len(tick_ms) else np.nan,
        'decisions': len(decisions), **{f'skip_{k}': v for k, v in reasons.items()},
        'run_wall_s': run_s,
    }
    return summary, req, acts

# %% [markdown]
# ### 6.4 Single-miss diagnostic (m3 §5.6, milestone-1 replication), for any slot count
# Prime the GPU so the LRU order is `[S, 1, …, S−1]` (priming now uses `add_lora`, which gives the same LRU state as m3's priming
# requests in a fraction of the time, so it scales to 16 slots). Then:
# * **Forced sequence:** a request for S + 1 must evict S (the LRU), a repeat request must be a GPU hit, and no CPU/disk reload happens.
# * **Paired trials** (arm order randomised): after the same idle gap, the **demand** arm requests S + 1 cold; the **prefetch** arm calls
#   `add_lora(S + 1)` 50 ms into the gap. The median TTFT difference is the **load cost** of one miss in this configuration.
#   The **overhead** is the prefetch call's time beyond the activation itself.

# %%
def single_request(lab, adapter_id, run, scheduled=None):
    probe = lab.probe
    if scheduled is not None:
        time.sleep(max(0.0, scheduled - time.perf_counter()))
    resident = adapter_id in probe.lru_order()
    probe.context.update(run=run, source='demand', inflight=1)
    rid = f'{run}#{probe.next_seq()}'
    start = time.perf_counter()
    lab.add(rid, adapter_id)
    first, tokens, steps = None, 0, []
    while lab.engine.has_unfinished_requests():
        s = time.perf_counter()
        outputs = lab.engine.step()
        steps.append(1e3 * (time.perf_counter() - s))
        for out in outputs:
            n_new = sum(len(c.token_ids) for c in out.outputs)
            if out.request_id == rid and n_new and first is None:
                first = time.perf_counter()
            tokens += n_new if out.request_id == rid else 0
    if first is None or tokens != CONFIG['output_tokens']:
        raise RuntimeError(f'{run}: expected {CONFIG["output_tokens"]} tokens, got {tokens}')
    return {'adapter_id': adapter_id, 'resident_before': resident, 'ttft_ms': 1e3 * (first - start),
            'decode_step_ms': float(np.median(steps[1:])) if len(steps) > 1 else np.nan, 'gpu_after': probe.lru_order()}


def prime(lab, order, run):
    lab.probe.reset_gpu()
    lab.probe.context.update(run=run, source='prime', inflight=0)
    for a in order:
        lab.prefetch(a)


def single_miss_diagnostic(lab):
    probe, S, cid = lab.probe, lab.n_slots, lab.cid
    order, victim, target = list(range(1, S + 1)) + list(range(1, S)), S, S + 1
    checks = []
    prime(lab, order, 'diag_forced')
    checks.append({'check': 'priming gives LRU order [S, 1..S-1]', 'passed': probe.lru_order() == [victim] + list(range(1, S))})
    rows = [single_request(lab, target, 'diag_forced'), single_request(lab, target, 'diag_forced')]
    acts, _, loads = probe.take('diag_forced')
    checks.append({'check': f'forced miss evicts adapter {victim} (the LRU)',
                   'passed': any(e['adapter_id'] == target and e['evicted'] == [victim] for e in acts)})
    checks.append({'check': 'repeat request is a GPU hit', 'passed': bool(rows[-1]['resident_before'])})
    checks.append({'check': 'GPU never above max_loras', 'passed': all(len(e['gpu_after']) <= S for e in acts)})
    rng = random.Random(CONFIG['seed'])
    out = []
    for trial in range(CONFIG['diag_repeats']):
        arms = ['demand', 'prefetch']
        rng.shuffle(arms)
        for arm in arms:
            run = f'diag_{trial}_{arm}'
            prime(lab, order, run)
            if probe.lru_order() != [victim] + list(range(1, S)):
                raise RuntimeError(f'Priming produced LRU order {probe.lru_order()}')
            gap_start = time.perf_counter()
            prefetch_ms = np.nan
            if arm == 'prefetch':
                time.sleep(max(0.0, gap_start + CONFIG['diag_prefetch_offset_s'] - time.perf_counter()))
                probe.context.update(run=run, source='prefetch', inflight=0)
                s = time.perf_counter()
                lab.prefetch(target)
                prefetch_ms = 1e3 * (time.perf_counter() - s)
                if probe.lru_order() != list(range(1, S)) + [target]:
                    raise RuntimeError(f'Prefetch produced {probe.lru_order()}')
            row = single_request(lab, target, run, scheduled=gap_start + CONFIG['diag_gap_s'])
            acts, _, loads2 = probe.take(run)
            if row['resident_before'] != (arm == 'prefetch'):
                raise RuntimeError(f'{run}: target residency differs from the intended arm')
            act = [e for e in acts if e['adapter_id'] == target]
            out.append({'config': cid, 'trial': trial, 'arm': arm, 'ttft_ms': row['ttft_ms'],
                        'decode_step_ms': row['decode_step_ms'], 'prefetch_control_ms': prefetch_ms,
                        'activation_host_ms': act[0]['host_ms'] if act else np.nan,
                        'activation_cuda_ms': act[0].get('cuda_ms', np.nan) if act else np.nan, 'cpu_reloads': len(loads2)})
    diag = pd.DataFrame(out)
    checks.append({'check': 'diagnostic: no CPU/disk reloads', 'passed': int(diag.cpu_reloads.sum()) + len(loads) == 0})
    p = diag.pivot(index='trial', columns='arm', values='ttft_ms')
    saving = p['demand'] - p['prefetch']
    pf = diag[diag.arm == 'prefetch']
    boots = [np.median(np.random.default_rng(i).choice(saving, len(saving))) for i in range(2000)]
    res = {'load_ms': float(saving.median()), 'load_ms_ci95': [float(x) for x in np.quantile(boots, [0.025, 0.975])],
           'activation_host_ms': float(diag[diag.arm == 'demand'].activation_host_ms.median()),
           'activation_cuda_ms': float(diag[diag.arm == 'demand'].activation_cuda_ms.median()),
           'overhead_ms': float(max(0.0, (pf.prefetch_control_ms - pf.activation_host_ms).median())),
           'decode_step_ms': float(diag.decode_step_ms.median()),
           'ttft_demand_ms': float(p['demand'].median()), 'ttft_prefetch_ms': float(p['prefetch'].median()),
           'diag_checks': checks, 'diag_pairs': diag.to_dict('records')}
    res['load_over_step'] = res['load_ms'] / res['decode_step_ms']
    if not res['load_ms'] > 0:            # a noisy non-positive estimate would disable the cost rule; fall back to the copy time
        res['load_ms_note'] = f"paired estimate {res['load_ms']:.2f} ms ≤ 0; using activation host time"
        res['load_ms'] = res['activation_host_ms']
    return res

# %% [markdown]
# ---
# # Part 7: Calibration (per configuration)
# As in m3 §6.1, per configuration, saved in `calibration/<config>.json` and **never** recalibrated after a crash:
# 1. The single-miss diagnostic (6.4): **load cost**, overhead, decode step, **load ÷ step**, and the forced-eviction checks.
# 2. **Unloaded TTFT**: 5 single requests on a resident adapter.
# 3. **One throw-away probe** (fix from the midterm, where the first probe absorbed warm-up), then the **rate probe**: uniform
#    popularity under LRU at increasing rates (20 s each) until median TTFT exceeds 4 × unloaded.
# 4. **Knee** = highest probed rate with median TTFT ≤ 2 × unloaded. Load levels are fractions of it; the probe's step time at each
#    rate is the simulator's service time.

# %%
def save_calibration(cid, c):
    atomic_write_json(CAL_DIR / f'{cid}.json', c)
    CAL[cid] = c


def calibrate(lab, need_probe=True):
    cid = lab.cid
    c = dict(CAL.get(cid, {'config': cid, 'gpu': GPU_NAME, **parse_config(cid)}))
    if 'load_ms' not in c or 'diag_checks' not in c:
        t0 = time.perf_counter()
        c.update(single_miss_diagnostic(lab))
        save_calibration(cid, c)
        ok = all(x['passed'] for x in c['diag_checks'])
        print(f"  diagnostic {cid}: TTFT demand {c['ttft_demand_ms']:.1f} vs prefetch {c['ttft_prefetch_ms']:.1f} ms → "
              f"load {c['load_ms']:.2f} ms (CI {c['load_ms_ci95'][0]:.2f}–{c['load_ms_ci95'][1]:.2f}), activation "
              f"{c['activation_host_ms']:.2f} ms host / {c['activation_cuda_ms']:.2f} ms CUDA, overhead {c['overhead_ms']:.2f} ms, "
              f"decode step {c['decode_step_ms']:.1f} ms (load = {c['load_over_step']:.0%} of a step); "
              f"checks {'passed' if ok else 'FAILED'} [{time.perf_counter() - t0:.0f} s]")
    if need_probe and 'knee_rate' not in c:
        t0 = time.perf_counter()
        lab.probe.reset_gpu()
        single_request(lab, 1, 'cal_warm')
        singles = [single_request(lab, 1, 'cal_unloaded') for _ in range(5)]
        lab.probe.take('cal_warm')
        lab.probe.take('cal_unloaded')
        unloaded = float(np.median([r['ttft_ms'] for r in singles]))
        rows = []
        for k, rate in enumerate([CONFIG['probe_rates'][2]] + CONFIG['probe_rates']):
            throwaway = k == 0
            run = f'probe_{rate}' + ('_throwaway' if throwaway else '')
            tr = make_synthetic_trace('probe', 4242, rate, lab.n, duration_s=CONFIG['probe_duration_s'], zipf_s=0.0)
            req, decisions, step_ms, off, preds = replay(lab, tr, make_policy('LRU', lab.n_slots, lab.n), run)
            acts, steps, loads = lab.probe.take(run)
            s, _, _ = summarize_run(req, decisions, step_ms, acts, steps, loads, {}, off,
                                    {a: m['payload_bytes'] for a, m in lab.manifest.items()}, preds['tick_ms'], lab.n_slots)
            if throwaway:
                print(f'  throw-away probe @ {rate} req/s: TTFT p50 {s["ttft_p50_ms"]:.0f} ms, p95 {s["ttft_p95_ms"]:.0f} ms')
                continue
            rows.append({'config': cid, 'rate': rate, 'requests': s['requests'], 'ttft_p50_ms': s['ttft_p50_ms'],
                         'ttft_p95_ms': s['ttft_p95_ms'], 'step_ms_mean': s['step_ms_mean'],
                         'activation_ms_median': s['activation_ms_median'], 'demand_per100': s['demand_per100'],
                         'load_delay_ms_per_req': s['load_delay_ms_per_req'], 'unloaded_ttft_ms': unloaded})
            print(f"  probe {cid} @ {rate:>4} req/s: TTFT p50 {s['ttft_p50_ms']:7.0f} ms, p95 {s['ttft_p95_ms']:7.0f} ms, "
                  f"step {s['step_ms_mean']:5.1f} ms, demand/100 {s['demand_per100']:5.1f}")
            if s['ttft_p50_ms'] > 4 * unloaded:
                break
        ok = [r['rate'] for r in rows if r['ttft_p50_ms'] <= CONFIG['knee_ttft_factor'] * unloaded]
        knee = max(ok) if ok else CONFIG['probe_rates'][0]
        c.update({'source': 'measured', 'knee_rate': knee, 'unloaded_ttft_ms': unloaded,
                  'knee_inside_probed_range': bool(ok) and knee < max(r['rate'] for r in rows),
                  'step_ms': float(np.interp(knee, [r['rate'] for r in rows], [r['step_ms_mean'] for r in rows])),
                  'probe': rows, 'calibrated_utc': utc_stamp(), 'calibration_s': round(time.perf_counter() - t0)})
        save_calibration(cid, c)
        print(f"  calibration {cid}: knee {knee} req/s ({'inside' if c['knee_inside_probed_range'] else 'AT THE EDGE OF'} the "
              f"probed range), unloaded TTFT {unloaded:.0f} ms, step at knee {c['step_ms']:.1f} ms [{c['calibration_s']} s]")
    return c
