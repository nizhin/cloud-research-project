# %% [markdown]
# ---
# # Part 3: Predictors
# Every predictor shares m3's interface: `reset(trace)`, `observe(a, t)` at each arrival, `close_tick(t, resident)` every
# 0.25 s, then `rates()` (req/s) and `probs()` = P(requested within H = 2 s), both arrays indexed by adapter id (index 0 unused).
# **No predictor except the oracle may use information after `t`** (checked by the leakage test in 3.6).
# Improvement over m3: all per-adapter state is in NumPy arrays of length N + 1, so every predictor stays fast at 64 adapters.
#
# | Predictor | Idea | Source |
# |---|---|---|
# | **EWMA** | Per tick: λ ← α · (requests in last tick / tick_s) + (1 − α) · λ, α = 0.1; P = 1 − exp(−λH) | NIST/SEMATECH exponential smoothing |
# | **Oracle** | Reads the real next H seconds: P = 1 if requested in (t, t + H] | Upper bound under the same execution rule |
# | **Markov** (new) | Decayed transition counts C[i, j]; q = P(· \| last adapter) with smoothing β; π = EWMA popularity share; N = max(1, λ_total·H); P(j) ≈ 1 − (1 − q_j)(1 − π_j)^(N−1) | Proposal §4.3 |
# | **LogReg** (new) | Online logistic regression (`SGDClassifier`, log loss, `partial_fit`) over (adapter, tick) rows: EWMA rate, change in rate, time since last request, Markov q_j, residency; rows train only after they mature (t + H) | Proposal §4.3 |
# | **Freq** (baseline) | Slow-decay request counts; drives `Freq-retain` (Part 4), which never prefetches | Proposal §4.3 |
#
# Tuned settings (Markov β and decay, LogReg α, admission margin and budget) are fixed in the simulator on **held-out seeds**
# (Part 5.2) and saved in `tuning.json`. Until then the defaults below are used.

# %%
from sklearn.linear_model import SGDClassifier

TUNING_PATH = RUN_DIR / 'tuning.json'
DEFAULT_TUNING = {'markov_beta': 0.1, 'markov_decay': 0.01, 'logreg_alpha': 1e-3,
                  'admit_margin': 0.1, 'max_prefetch_per_s': 2.0}
TUNING = {**DEFAULT_TUNING, **read_json(TUNING_PATH, {}).get('values', {})}


def pcfg(**over):
    """Configuration seen by predictors and policies: CONFIG + tuned values (+ overrides for tests and tuning)."""
    return {**CONFIG, **TUNING, **over}


class EWMAPredictor:
    """Per-adapter request rate (req/s): rate ← α · (requests last tick / tick_s) + (1 − α) · rate."""
    name = 'EWMA'

    def __init__(self, cfg, n_adapters):
        self.cfg, self.n = cfg, int(n_adapters)
        self.H = cfg['horizon_s']
        self.reset()

    def reset(self, trace=None):
        self.rate = np.zeros(self.n + 1)
        self.pending = np.zeros(self.n + 1)
        self.last = None
        self.now = 0.0

    def observe(self, a, t):
        self.pending[a] += 1
        self.last = a

    def close_tick(self, t, resident=None):
        alpha = self.cfg['ewma_alpha']
        self.rate = alpha * self.pending / self.cfg['tick_s'] + (1 - alpha) * self.rate
        self.pending[:] = 0
        self.now = t

    def rates(self):
        return self.rate

    def ewma_probs(self):
        return 1 - np.exp(-self.rate * self.H)

    def probs(self):
        return 1 - np.exp(-self.rates() * self.H)


class OraclePredictor(EWMAPredictor):
    """Knows the future: each adapter's actual requests in (now, now + H]."""
    name = 'Oracle'

    def reset(self, trace=None):
        super().reset(trace)
        self.times = np.zeros(0) if trace is None else trace['arrival_s'].to_numpy(float)
        self.adapters = np.zeros(0, dtype=int) if trace is None else trace['adapter_id'].to_numpy(int)

    def _future_counts(self):
        lo, hi = np.searchsorted(self.times, [self.now, self.now + self.H], side='right')
        return np.bincount(self.adapters[lo:hi], minlength=self.n + 1)[: self.n + 1].astype(float)

    def rates(self):
        return self._future_counts() / self.H

    def probs(self):
        return (self._future_counts() > 0).astype(float)


class MarkovPredictor(EWMAPredictor):
    """Transition predictor: decayed counts C[i, j] of 'j requested right after i', additive smoothing β."""
    name = 'Markov'

    def reset(self, trace=None):
        super().reset(trace)
        self.C = np.zeros((self.n + 1, self.n + 1))

    def observe(self, a, t):
        if self.last is not None:
            self.C[self.last, a] += 1
        super().observe(a, t)

    def close_tick(self, t, resident=None):
        super().close_tick(t, resident)
        self.C *= 1 - self.cfg['markov_decay']

    def transition_probs(self):
        """q_j = P(next = j | last adapter), length n + 1 (index 0 = 0); uniform before any request."""
        q = np.zeros(self.n + 1)
        if self.last is None:
            q[1:] = 1 / self.n
            return q
        row, beta = self.C[self.last, 1:], self.cfg['markov_beta']
        q[1:] = (row + beta) / (row.sum() + beta * self.n)
        return q

    def probs(self):
        lam = self.rate[1:]
        if self.last is None:
            return self.ewma_probs()
        tot = lam.sum()
        q = self.transition_probs()[1:]
        pi = lam / tot if tot > 0 else np.full(self.n, 1 / self.n)
        n_req = max(1.0, tot * self.H)
        out = np.zeros(self.n + 1)
        out[1:] = 1 - (1 - q) * (1 - pi) ** (n_req - 1)
        return out

    def rates(self):
        return -np.log(np.clip(1 - self.probs(), 1e-9, 1)) / self.H


class LogRegPredictor(MarkovPredictor):
    """Online logistic regression on (adapter, tick) rows; EWMA fallback until enough matured rows."""
    name = 'LogReg'
    FEATURES = ['log_rate', 'rate_change', 'since_last', 'markov_q', 'resident']

    def reset(self, trace=None):
        super().reset(trace)
        self.prev_rate = np.zeros(self.n + 1)
        self.last_seen = np.full(self.n + 1, -np.inf)
        self.arr_t, self.arr_a = [], []
        self.queue = deque()                # (tick time, feature matrix) waiting to mature
        self.X = None
        self.model = SGDClassifier(loss='log_loss', alpha=self.cfg['logreg_alpha'], learning_rate='optimal',
                                   random_state=0, shuffle=False)
        self.rows = self.pos = 0
        self.fitted = False
        self.fit_ms = []

    def observe(self, a, t):
        super().observe(a, t)
        self.last_seen[a] = t
        self.arr_t.append(t)
        self.arr_a.append(a)

    def features(self, t, resident):
        cap = self.cfg['logreg_since_cap_s']
        r = self.rate[1:]
        dr = r - self.prev_rate[1:]
        since = np.minimum(t - self.last_seen[1:], cap) / cap
        res = np.zeros(self.n)
        if resident:
            res[np.asarray([a - 1 for a in resident if 1 <= a <= self.n], dtype=int)] = 1
        return np.column_stack([np.log1p(r), np.sign(dr) * np.log1p(np.abs(dr)), since,
                                self.transition_probs()[1:], res])

    def close_tick(self, t, resident=None):
        self.prev_rate = self.rate.copy()
        super().close_tick(t, resident)
        s = time.perf_counter()
        self.X = self.features(t, resident)
        self.queue.append((t, self.X))
        arr_t, arr_a = np.asarray(self.arr_t), np.asarray(self.arr_a, dtype=int)
        Xs, ys = [], []
        while self.queue and self.queue[0][0] + self.H < t:            # matured: (t0, t0 + H] is fully observed
            t0, X0 = self.queue.popleft()
            lo, hi = np.searchsorted(arr_t, [t0, t0 + self.H], side='right')
            y = np.zeros(self.n, dtype=int)
            y[np.unique(arr_a[lo:hi]) - 1] = 1
            Xs.append(X0)
            ys.append(y)
        if Xs:
            X, y = np.vstack(Xs), np.concatenate(ys)
            self.model.partial_fit(X, y, classes=np.array([0, 1]))
            self.fitted = True
            self.rows += len(y)
            self.pos += int(y.sum())
        self.fit_ms.append(1e3 * (time.perf_counter() - s))

    def ready(self):
        return self.fitted and self.rows >= self.cfg['logreg_min_rows'] and self.pos >= self.cfg['logreg_min_pos']

    def probs(self):
        if not self.ready() or self.X is None:
            return self.ewma_probs()
        out = np.zeros(self.n + 1)
        out[1:] = self.model.predict_proba(self.X)[:, 1]
        return out


class FreqPredictor(EWMAPredictor):
    """Slow-decay request counts (half-life ≈ 87 s at the default decay); rate = count × decay / tick."""
    name = 'Freq'

    def reset(self, trace=None):
        super().reset(trace)
        self.count = np.zeros(self.n + 1)

    def observe(self, a, t):
        super().observe(a, t)
        self.count[a] += 1

    def close_tick(self, t, resident=None):
        super().close_tick(t, resident)
        self.count *= 1 - self.cfg['freq_decay']

    def rates(self):
        return self.count * self.cfg['freq_decay'] / self.cfg['tick_s']


PREDICTORS = {cls.name: cls for cls in (EWMAPredictor, MarkovPredictor, LogRegPredictor, OraclePredictor)}
BASELINE_PREDICTORS = {'Freq': FreqPredictor}


def drive(pred, trace, until=None, resident_slots=None):
    """Feed a trace to a predictor tick by tick (as the replay does). Returns (tick times, P matrix [ticks × n], labels).
    `resident_slots` simulates plain LRU residency over the arrivals, for the residency feature."""
    tick, H = pred.cfg['tick_s'], pred.H
    times, ads = trace['arrival_s'].to_numpy(float), trace['adapter_id'].to_numpy(int)
    until = until if until is not None else (times.max() if len(times) else 0.0)
    pred.reset(trace)
    lru, i, out_t, out_p = OrderedDict(), 0, [], []
    for t in np.arange(tick, until + 1e-9, tick):
        while i < len(times) and times[i] < t:
            pred.observe(int(ads[i]), times[i])
            if resident_slots:
                lru[int(ads[i])] = None
                lru.move_to_end(int(ads[i]))
                if len(lru) > resident_slots:
                    lru.popitem(last=False)
            i += 1
        pred.close_tick(float(t), set(lru))
        out_t.append(float(t))
        out_p.append(pred.probs()[1:].copy())
    T, P = np.asarray(out_t), np.asarray(out_p).reshape(len(out_t), pred.n)
    return T, P, labels_for(T, times, ads, pred.n, H)


def labels_for(ticks, times, ads, n, H):
    """Y[k, j] = 1 if adapter j + 1 is requested in (ticks[k], ticks[k] + H]."""
    Y = np.zeros((len(ticks), n), dtype=np.int8)
    for k, t in enumerate(ticks):
        lo, hi = np.searchsorted(times, [t, t + H], side='right')
        Y[k, np.unique(ads[lo:hi]) - 1] = 1
    return Y


def prediction_scores(P, Y, k=None, eps=1e-4):
    """Brier score, log-loss and top-k precision of P(requested within H)."""
    P = np.clip(np.asarray(P, float), eps, 1 - eps)
    out = {'brier': float(np.mean((P - Y) ** 2)),
           'log_loss': float(-np.mean(Y * np.log(P) + (1 - Y) * np.log(1 - P))), 'base_rate': float(Y.mean())}
    if k:
        top = np.argsort(-P, axis=1)[:, :k]
        out['topk_precision'] = float(np.mean(np.take_along_axis(Y, top, axis=1)))
    return out

# %% [markdown]
# ### 3.6 Unit checks
# Hand-computed cases a reviewer can verify by reading; if one fails, no later result should be trusted.

# %%
_u = pcfg(ewma_alpha=0.5, markov_beta=0.5, markov_decay=0.0)

# EWMA (m3's checks): 4 requests in 0.25 s = 16 req/s, half-weighted; decays by (1 − α) with no requests.
e = EWMAPredictor(_u, 4)
for _ in range(4):
    e.observe(3, 0.0)
e.close_tick(0.25)
assert e.rates()[3] == 8.0 and e.rates()[1] == 0
e.close_tick(0.5)
assert e.rates()[3] == 4.0

# Oracle: window (0.25, 2.25].
o = OraclePredictor(_u, 4)
o.reset(pd.DataFrame({'arrival_s': [0.5, 1.0, 3.0], 'adapter_id': [2, 2, 4]}))
o.close_tick(0.25)
assert list(o.probs()) == [0, 0, 1, 0, 0] and o.rates()[2] == 1.0

# Markov, hand-computed with 3 adapters: sequence 1,2,1,2,1 → C[1,2] = 2, C[2,1] = 2, last = 1.
# q(·|1) = ([0, 2, 0] + 0.5) / (2 + 1.5) = [1/7, 5/7, 1/7]. EWMA (α = 0.5): rates = 0.5·[3, 2, 0]/0.25 = [6, 4, 0], total 10,
# π = [0.6, 0.4, 0], N = 10·2 = 20 → P = 1 − (1 − q)(1 − π)^19.
mk = MarkovPredictor(_u, 3)
for a in [1, 2, 1, 2, 1]:
    mk.observe(a, 0.1)
mk.close_tick(0.25)
P = mk.probs()
assert np.allclose(mk.transition_probs()[1:], [1 / 7, 5 / 7, 1 / 7])
assert abs(P[3] - 1 / 7) < 1e-12 and abs(P[2] - (1 - (2 / 7) * 0.6 ** 19)) < 1e-12 and abs(P[1] - (1 - (6 / 7) * 0.4 ** 19)) < 1e-12

# Markov positive control: on a cycle = 0.9 trace it predicts prev + 1 with P > 0.8 (mean over ticks after a 30 s warm-up).
cyc = make_synthetic_trace('cycle', 1, 4.0, 16, duration_s=90, zipf_s=1.2, cycle=0.9)
mk = MarkovPredictor(pcfg(markov_beta=0.1, markov_decay=0.002), 16)
mk.reset()
p_next, i_, ct, ca = [], 0, cyc.arrival_s.to_numpy(), cyc.adapter_id.to_numpy()
for t in np.arange(0.25, 90, 0.25):
    while i_ < len(ct) and ct[i_] < t:
        mk.observe(int(ca[i_]), ct[i_])
        i_ += 1
    mk.close_tick(t)
    if t > 30:
        p_next.append(mk.probs()[mk.last % 16 + 1])
p_cycle = float(np.mean(p_next))
assert p_cycle > 0.8, f'Markov mean P(prev + 1) = {p_cycle:.2f}'

# Markov ≈ EWMA on uniform traffic: with no transition structure, q ≈ uniform, so both predict the same P on average
# (mean P over adapters and ticks within 0.05) and Markov's log-loss is no more than 10% worse, after a 20 s warm-up.
uni = make_synthetic_trace('uni', 2, 4.0, 16, duration_s=120, zipf_s=0.0)
_, Pm, Yu = drive(MarkovPredictor(pcfg(markov_beta=1.0, markov_decay=0.002), 16), uni)
_, Pe, _ = drive(EWMAPredictor(pcfg(), 16), uni)
gap = float(abs(Pm[80:].mean() - Pe[80:].mean()))
llm, lle = prediction_scores(Pm[80:], Yu[80:])['log_loss'], prediction_scores(Pe[80:], Yu[80:])['log_loss']
assert gap < 0.05 and llm < 1.10 * lle, f'Markov vs EWMA on uniform traffic: mean P gap {gap:.3f}, log-loss {llm:.3f} vs {lle:.3f}'

# LogReg leakage test: predictions at t are identical whether the trace is truncated at t or not.
sk = make_synthetic_trace('sk', 3, 4.0, 16, duration_s=60, **SCENARIO_SPECS['skewed_local'])
cut = 40.0
_, Pfull, _ = drive(LogRegPredictor(pcfg(), 16), sk, until=cut, resident_slots=4)
_, Pcut, _ = drive(LogRegPredictor(pcfg(), 16), sk[sk.arrival_s < cut].reset_index(drop=True), until=cut, resident_slots=4)
assert np.array_equal(Pfull[-1], Pcut[-1]), 'LogReg leaks future information'
_, Ofull, _ = drive(OraclePredictor(pcfg(), 16), sk, until=cut)
_, Ocut, _ = drive(OraclePredictor(pcfg(), 16), sk[sk.arrival_s < cut].reset_index(drop=True), until=cut)
assert not np.array_equal(Ofull[-1], Ocut[-1]), 'the leakage test must be able to detect the oracle'
lr = LogRegPredictor(pcfg(), 16)
drive(lr, sk, resident_slots=4)
assert lr.ready(), 'LogReg never left its EWMA fallback on a 60 s trace'
print(f'LogReg per-tick update: median {np.median(lr.fit_ms):.2f} ms, max {np.max(lr.fit_ms):.2f} ms '
      f'(tick = {CONFIG["tick_s"] * 1e3:.0f} ms)')
print(f'All predictor unit checks passed (Markov mean P(prev+1) on cycle 0.9 = {p_cycle:.2f}; '
      f'uniform traffic: mean P gap {gap:.3f}, log-loss Markov {llm:.3f} vs EWMA {lle:.3f}). The held-out log-loss check runs after tuning (5.2).')

# %% [markdown]
# ---
# # Part 4: Execution rules and cost-aware admission
# A **policy = predictor + rule**. Every rule considers the top-*k* (k = slots) non-resident adapters by P(requested within H)
# with P ≥ 1 − exp(−`min_rate`·H), and turns them into `engine.add_lora()` calls between steps. vLLM's LRU still performs every
# eviction; rules **steer** the victim by touching resident adapters first.
#
# | Rule | Prefetch candidate *c* when… |
# |---|---|
# | `naive` (`EWMA`) | always; LRU may evict an adapter in use (milestone 2's policy) |
# | `+R1` | some resident adapter *v* has no queued or running request and is not itself a target; older protected adapters are touched first, so LRU evicts exactly *v* |
# | `+admission` | R1, plus the cost rule below, plus ≤ `max_prefetch_per_s` speculative loads per second (token bucket) |
# | `+idle` | R1, and only when nothing is in flight |
# | `Freq-retain` | never prefetches; each tick it touches resident adapters from least to most frequently requested, so LRU evicts the least *frequently* used |
#
# **The cost rule (m3 §3.2), with this configuration's load cost.** A load of *m* ms stalls all *n* requests in flight.
# Not prefetching costs ≈ *m*(n + 1)·P_c later; prefetching costs *m*·n now plus ≈ *m*(n + 1)·P_v if the victim is needed again.
# Expected saving: *m*·[(n + 1)(P_c − P_v) − n] − *o*, where *o* is the configuration's measured fixed per-prefetch overhead
# (control path outside the copy). Prefetch only if the saving is ≥ `admit_margin` × *m*.
# With *o* = 0 the rule is the same in every configuration (units of one load); *o* > 0 makes it reject more when loads are cheap
# (class `S`) and less when loads are expensive (class `L`). *m* and *o* come from each configuration's paired diagnostic (Part 7),
# so the rule differs between configurations by one to two orders of magnitude of *m*, as it should.
#
# **Note for the report:** R1, admission and Freq-retain choose the victim through touches. vLLM still performs the eviction,
# but the policy picks the victim. The proposal said vLLM "retains its LRU eviction policy"; state this nuance explicitly.

# %%
RULES = {'': 'naive', 'R1': 'R1', 'admission': 'admission', 'idle': 'idle'}


class Policy:
    """A predictor plus an execution rule: 'none' (LRU), 'retain' (Freq-retain), 'naive', 'R1', 'admission' or 'idle'."""

    def __init__(self, name, predictor_cls, rule, n_slots, n_adapters, cfg=None, load_ms=1.0, overhead_ms=0.0):
        self.name, self.rule, self.n_slots, self.n = name, rule, int(n_slots), int(n_adapters)
        self.cfg = cfg or pcfg()
        self.load_ms, self.overhead_ms = float(load_ms), float(overhead_ms)
        self.pred = predictor_cls(self.cfg, self.n)
        self.p_min = 1 - math.exp(-self.cfg['min_rate'] * self.cfg['horizon_s'])
        self.reset()

    def reset(self, trace=None):
        self.pred.reset(trace)
        self.tokens, self.last_t = 1.0, 0.0

    def observe(self, adapter_id, t):
        self.pred.observe(int(adapter_id), t)

    def close_tick(self, t, resident=None):
        self.pred.close_tick(t, resident)

    def decide(self, t, view):
        """view = {'resident_lru': ids oldest first, 'busy': ids with queued/running requests, 'inflight': count}.
        Returns one decision dict per action or skipped candidate."""
        if self.rule == 'none':
            return []
        cfg = self.cfg
        if self.rule == 'retain':
            rates = self.pred.rates()
            resident = list(view['resident_lru'])
            want = sorted(resident, key=lambda a: (rates[a], a))       # least frequent first → becomes the LRU victim
            if want == resident:
                return []
            return [{'t': t, 'policy': self.name, 'candidate': None, 'victim': want[0], 'action': 'touch',
                     'reason': 'retain', 'touches': want, 'inflight': view['inflight']}]
        probs, rates = self.pred.probs(), self.pred.rates()
        ids = np.arange(1, self.n + 1)
        order = ids[np.lexsort((ids, -rates[1:], -probs[1:]))]
        targets = [int(a) for a in order[:self.n_slots] if probs[a] >= self.p_min]
        self.tokens = min(float(self.n_slots), self.tokens + (t - self.last_t) * cfg['max_prefetch_per_s'])
        self.last_t = t
        resident, n = list(view['resident_lru']), view['inflight']
        out = []
        for c in targets:
            if c in resident:
                continue
            d = {'t': t, 'policy': self.name, 'candidate': c, 'victim': None, 'action': 'skip', 'reason': '',
                 'touches': [], 'p_candidate': float(probs[c]), 'p_victim': 0.0, 'net_gain_ms': np.nan, 'inflight': n}
            out.append(d)
            if self.rule == 'idle' and n > 0:
                d['reason'] = 'idle_busy'
                continue
            full = len(resident) >= self.n_slots
            victim, touches = None, []
            if self.rule == 'naive':
                victim = resident[0] if full else None
            elif full:
                eligible = [v for v in resident if v not in view['busy'] and v not in targets]
                if not eligible:
                    d['reason'] = 'R1_victim_in_use'
                    continue
                victim = eligible[0]
                touches = resident[:resident.index(victim)]
            if victim is not None:
                d.update(victim=victim, p_victim=float(probs[victim]))
            if self.rule == 'admission':
                if self.tokens < 1.0:
                    d['reason'] = 'R4_budget'
                    continue
                units = (n + 1) * (d['p_candidate'] - d['p_victim']) - n
                d['net_gain_ms'] = self.load_ms * units - self.overhead_ms
                if d['net_gain_ms'] < cfg['admit_margin'] * self.load_ms:
                    d['reason'] = 'R2_cost'
                    continue
                self.tokens -= 1.0
            d.update(action='prefetch', reason='top_k' if self.rule == 'naive' else 'admitted', touches=touches)
            for a in touches:
                resident.remove(a)
                resident.append(a)
            if victim is not None:
                resident.remove(victim)
            resident.append(c)
        return out


def make_policy(name, n_slots, n_adapters, cfg=None, load_ms=1.0, overhead_ms=0.0):
    """'LRU', 'Freq-retain', '<Predictor>' (naive), '<Predictor>+R1', '<Predictor>+admission', '<Predictor>+idle'."""
    if name == 'LRU':
        return Policy(name, EWMAPredictor, 'none', n_slots, n_adapters, cfg, load_ms, overhead_ms)
    if name == 'Freq-retain':
        return Policy(name, FreqPredictor, 'retain', n_slots, n_adapters, cfg, load_ms, overhead_ms)
    pred, _, rule = name.partition('+')
    return Policy(name, PREDICTORS[pred], RULES[rule], n_slots, n_adapters, cfg, load_ms, overhead_ms)


def policy_predictor(name):
    return {'LRU': 'EWMA', 'Freq-retain': 'Freq'}.get(name, name.partition('+')[0])


ALL_POLICIES = ['LRU', 'Freq-retain'] + [p + r for p in ('EWMA', 'Markov', 'LogReg', 'Oracle')
                                         for r in ('', '+R1', '+admission', '+idle')]

# %% [markdown]
# ### 4.1 Unit checks (m3's hand-computed cases, plus per-configuration load cost, `+idle` and Freq-retain)

# %%
_c = pcfg(ewma_alpha=0.5, admit_margin=0.1, max_prefetch_per_s=2.0)
view = lambda res, busy=(), n=0: {'resident_lru': list(res), 'busy': set(busy), 'inflight': n}


def primed(name, slots=2, k=3, load_ms=1.0, overhead_ms=0.0):
    p = make_policy(name, slots, 4, _c, load_ms, overhead_ms)
    for _ in range(k):
        p.observe(3, 0.0)
    p.close_tick(0.25)
    return p


d = primed('EWMA').decide(0.25, view([1, 2], busy=[1, 2], n=2))
assert (d[0]['candidate'], d[0]['victim'], d[0]['action']) == (3, 1, 'prefetch')            # naive evicts an in-use adapter
assert primed('EWMA+R1').decide(0.25, view([1, 2], busy=[1, 2], n=2))[0]['reason'] == 'R1_victim_in_use'
d = primed('EWMA+R1').decide(0.25, view([1, 2], busy=[1], n=1))
assert d[0]['action'] == 'prefetch' and d[0]['victim'] == 2 and d[0]['touches'] == [1]     # touch 1 so LRU evicts 2
# Cost rule: rate[3] = 6 req/s → P_c = 1 − e^(−12) ≈ 1; victim unseen → P_v = 0.
assert primed('EWMA+admission').decide(0.25, view([1, 2], n=0))[0]['action'] == 'prefetch'  # idle: gain 1.0
assert primed('EWMA+admission').decide(0.25, view([1, 2], n=6))[0]['action'] == 'prefetch'  # busy but certain: 7·1 − 6 = 1


def guess(load_ms=1.0, overhead_ms=0.0):
    p = primed('EWMA+admission', k=1, load_ms=load_ms, overhead_ms=overhead_ms)   # rate 2 → P_c = 1 − e^(−4) = 0.982
    p.pred.rate[2], p.pred.rate[4] = 0.4, 0.5                                      # victim 2: P_v = 1 − e^(−0.8) = 0.551
    return p


assert guess().decide(0.25, view([1, 2], busy=[1], n=6))[0]['reason'] == 'R2_cost'        # 7·0.431 − 6 < 0.1
assert guess().decide(0.25, view([1, 2], busy=[1], n=0))[0]['action'] == 'prefetch'        # 0.431 ≥ 0.1 when idle
# Per-configuration load cost: same probabilities, idle engine, fixed overhead o = 1 ms.
# Class-S-like m = 2 ms: 2·0.431 − 1 = −0.14 < 0.2 → skip.  Class-L-like m = 40 ms: 40·0.431 − 1 = 16.2 ≥ 4 → prefetch.
assert guess(load_ms=2.0, overhead_ms=1.0).decide(0.25, view([1, 2], busy=[1], n=0))[0]['reason'] == 'R2_cost'
assert guess(load_ms=40.0, overhead_ms=1.0).decide(0.25, view([1, 2], busy=[1], n=0))[0]['action'] == 'prefetch'
# R4 budget: a second admitted prefetch in the same tick has no token left.
p = primed('EWMA+admission', slots=3)
p.pred.rate[4] = 6.0
d = p.decide(0.25, view([1, 2, 5], n=0))
assert [x['action'] for x in d] == ['prefetch', 'skip'] and d[1]['reason'] == 'R4_budget'
# +idle: R1 when nothing is in flight, otherwise no prefetch at all.
assert primed('EWMA+idle').decide(0.25, view([1, 2], busy=[1], n=1))[0]['reason'] == 'idle_busy'
d = primed('EWMA+idle').decide(0.25, view([1, 2], n=0))
assert d[0]['action'] == 'prefetch' and d[0]['victim'] == 1
# Freq-retain: touches resident adapters from least to most frequent, never prefetches.
f = make_policy('Freq-retain', 3, 4, _c)
for a, k in [(1, 5), (2, 1), (3, 3)]:
    for _ in range(k):
        f.observe(a, 0.0)
f.close_tick(0.25)
d = f.decide(0.25, view([1, 3, 2], n=0))
assert d[0]['action'] == 'touch' and d[0]['touches'] == [2, 3, 1] and d[0]['victim'] == 2
assert f.decide(0.25, view([2, 3, 1], n=0)) == []                                          # already in the right order
# Oracle ranking prefers adapters with more future requests.
op = make_policy('Oracle+R1', 1, 4, _c)
op.reset(pd.DataFrame({'arrival_s': [0.5, 0.6, 0.7, 1.0], 'adapter_id': [4, 4, 4, 2]}))
op.close_tick(0.25)
assert op.decide(0.25, view([1], n=0))[0]['candidate'] == 4
print('All execution-rule unit checks passed.')

# %% [markdown]
# ### 4.2 Exploratory signals for Phase 7 (added after Phases 2–6; report as exploratory)
# Phases 3 and 6 showed that EWMA and Markov reproduce LRU: they restart empty on every 60 s trace (≈ 84 requests over
# 64 adapters), so they know only recent requests, which LRU already uses. A simulator study (tuned on held-out seeds 500–503,
# tested on seeds 0–5) found three signals that carry information LRU lacks:
#
# | Predictor | Signal | Fixed setting (held-out seeds) |
# |---|---|---|
# | **Pop** | Long-memory popularity: per-adapter counts halved every `HL` s, **warm-started** from earlier traffic of the same service | HL = 120 s |
# | **MarkovW** | Pop + warm-started transition counts C[i, j] (same decay), smoothed toward popularity with weight β | HL = 30 s, β = 0.03 |
# | **Look50 / Look100 / Look250** | Upstream lookahead: sees each request 50 / 100 / 250 ms before it reaches the engine (gateway, retrieval step, agent pipeline). The upstream stage is common to every policy, so TTFT is measured from engine arrival for all | – |
#
# **Warm start.** A real server has been running long before any 60 s window. `history_for()` builds the previous 60 s of
# the same workload (same generator, another seed; drift scenarios use the pre-drift regime). Look predictors tick every
# 25 ms (`LOOK_TICK_S`) so they can act within their lookahead; every other policy keeps the 0.25 s tick.

# %%
PHASE7_TUNING = {'pop_half_life_s': 120.0, 'markovw_half_life_s': 30.0, 'markovw_beta': 0.03}
LOOK_TICK_S = 0.025
HISTORY_SEED_OFFSET = 10_000


class PopPredictor(EWMAPredictor):
    """Long-memory popularity with warm start: rate_j = decayed count_j / decayed observation time."""
    name = 'Pop'
    half_life_key = 'pop_half_life_s'

    def __init__(self, cfg, n_adapters):
        self.history = None
        self.HL = PHASE7_TUNING[self.half_life_key]
        super().__init__(cfg, n_adapters)

    def reset(self, trace=None):
        EWMAPredictor.reset(self, trace)
        self.cnt, self.mass = np.zeros(self.n + 1), 0.0
        self.warm()
        self.last = None                     # the history's last request is not the trace's previous request

    def warm(self):
        """Replay the history trace (shifted to end at t = 0) through observe/close_tick."""
        h = self.history
        if h is None or not len(h):
            return
        tick, D = self.cfg['tick_s'], CONFIG['duration_s']
        times, ads, i = h['arrival_s'].to_numpy(float) - D, h['adapter_id'].to_numpy(int), 0
        for t in np.arange(-D + tick, 1e-9, tick):
            while i < len(times) and times[i] < t:
                self.observe(int(ads[i]), float(times[i]))
                i += 1
            self.close_tick(float(t))

    def observe(self, a, t):
        EWMAPredictor.observe(self, a, t)
        self.cnt[a] += 1

    def close_tick(self, t, resident=None):
        EWMAPredictor.close_tick(self, t, resident)
        d = 0.5 ** (self.cfg['tick_s'] / self.HL)
        self.cnt *= d
        self.mass = self.mass * d + self.cfg['tick_s']

    def pop_rates(self):
        return self.cnt / max(self.mass, self.cfg['tick_s'])

    def rates(self):
        return self.pop_rates()

    def probs(self):
        return 1 - np.exp(-self.pop_rates() * self.H)


class MarkovWPredictor(PopPredictor):
    """Warm-started transition predictor: decayed counts C[i, j], smoothed toward Pop's popularity share."""
    name = 'MarkovW'
    half_life_key = 'markovw_half_life_s'

    def reset(self, trace=None):
        self.C, self._prev = np.zeros((self.n + 1, self.n + 1)), None
        PopPredictor.reset(self, trace)

    def observe(self, a, t):
        if self._prev is not None:
            self.C[self._prev, a] += 1
        self._prev = a
        PopPredictor.observe(self, a, t)

    def close_tick(self, t, resident=None):
        PopPredictor.close_tick(self, t, resident)
        self.C *= 0.5 ** (self.cfg['tick_s'] / self.HL)

    def probs(self):
        lam = self.pop_rates()[1:]
        tot = lam.sum()
        if self.last is None or tot <= 0:
            return PopPredictor.probs(self)
        beta, pi = PHASE7_TUNING['markovw_beta'], lam / tot
        row = self.C[self.last, 1:]
        q = (row + beta * self.n * pi) / (row.sum() + beta * self.n)
        out = np.zeros(self.n + 1)
        out[1:] = 1 - (1 - q) * (1 - pi) ** (max(1.0, tot * self.H) - 1)
        return out

    def rates(self):
        return -np.log(np.clip(1 - self.probs(), 1e-9, 1)) / self.H


def look_predictor(ms):
    class LookPredictor(OraclePredictor):
        """Upstream lookahead: knows the requests arriving in the next `ms` milliseconds, nothing further."""
        name = f'Look{ms}'

        def __init__(self, cfg, n_adapters):
            super().__init__(cfg, n_adapters)
            self.H = ms / 1000
    LookPredictor.__name__ = f'Look{ms}Predictor'
    return LookPredictor


for _cls in (PopPredictor, MarkovWPredictor, look_predictor(50), look_predictor(100), look_predictor(250)):
    PREDICTORS[_cls.name] = _cls
PHASE7_POLICIES = ['Pop+idle', 'MarkovW+idle', 'MarkovW+admission', 'Look50+idle', 'Look100+idle', 'Look250+idle',
                   'Look100+admission']


def history_for(scenario, seed, rate, n_adapters):
    """The previous 60 s of the same workload (another seed; pre-drift regime). None for the Azure trace."""
    base = scenario.split('@')[0]
    if base == 'azure_2021':
        return None
    if base in STRUCT_SPECS:                 # structured workloads: the same process's previous 60 s (section 2.2b)
        return make_struct_trace(base, CONFIG['seed'] + int(seed), rate, n_adapters, part='history')
    sp = dict(spec_for(base))
    sp.pop('drift', None)
    return make_synthetic_trace(base, CONFIG['seed'] + HISTORY_SEED_OFFSET + int(seed), rate, n_adapters, **sp)


def prime_for(scenario, seed, rate, n_adapters, n_slots):
    """Warm GPU cache at t = 0: LRU's state after the scenario's history (history_for), least recently used first.
    Used from Phase 13 on, for every policy including LRU. Phases 1-12 started every replay with an empty cache."""
    h = history_for(scenario, seed, rate, n_adapters)
    if h is None or not len(h):
        return []
    order = OrderedDict()
    for a in h.sort_values('arrival_s')['adapter_id'].to_numpy(int):
        order.pop(int(a), None)
        order[int(a)] = None
    return list(order)[-int(n_slots):]


def policy_cfg(name):
    return pcfg(tick_s=LOOK_TICK_S) if name.startswith('Look') else pcfg()


def phase7_policy(name, n_slots, n_adapters, scenario, seed, rate, load_ms=1.0, overhead_ms=0.0):
    """make_policy with the policy's own tick and, for warm-started predictors, the history trace attached."""
    p = make_policy(name, n_slots, n_adapters, policy_cfg(name), load_ms, overhead_ms)
    if hasattr(p.pred, 'history'):
        p.pred.history = history_for(scenario, seed, rate, n_adapters)
    return p


# Checks: warm start fills Pop before t = 0; MarkovW learns a cycle from history alone; Look sees only its window.
_h = pd.DataFrame({'arrival_s': np.linspace(0.5, 59.5, 120), 'adapter_id': np.tile([1, 2, 3], 40)})
_p = PopPredictor(pcfg(), 4); _p.history = _h; _p.reset()
assert _p.probs()[1] > 0.5 and _p.probs()[4] == 0 and _p.last is None
_m = MarkovWPredictor(pcfg(), 4); _m.history = _h; _m.reset(); _m.observe(1, 0.1)
assert _m.probs()[2] > _m.probs()[3] and _m.probs()[2] > 0.8
_l = look_predictor(100)(pcfg(tick_s=LOOK_TICK_S), 4)
_l.reset(pd.DataFrame({'arrival_s': [0.05, 0.2], 'adapter_id': [2, 3]})); _l.close_tick(0.025)
assert _l.probs()[2] == 1 and _l.probs()[3] == 0
print('Phase 7 predictor checks passed.')

# %% [markdown]
# ### 4.3 History predictors for the structured workloads (exploratory, added 9 Dec; report as exploratory)
# Each is warm-started from the workload's previous 60 s, like Pop and MarkovW, and uses only requests before the decision.
#
# | Predictor | Signal | Settings (tuned on held-out seeds 500-503, `struct_prereg.json`) |
# |---|---|---|
# | **Gap** | Per-adapter histogram of gaps between its own requests, mixed with the pooled histogram of all adapters (`k` pseudo-counts); P = hazard of the next request in (s, s + H] given s seconds since the adapter's last request. Never-seen adapters fall back to Pop | `gap_k` |
# | **Succ** | Successor counts S[i, j]: j requested within `W` s after i. P(j) = 1 - prod over requests i in the last W s of (1 - S[i, j] / (N_i + beta)), combined with Pop | `succ_w_s`, `succ_beta` |
# | **LogRegG** | LogReg's features plus gap ratio (time since last request / that adapter's mean gap) and warm-started Pop rate | as LogReg |

# %%
STRUCT_TUNING = {'gap_k': 5.0, 'succ_w_s': 2.0, 'succ_beta': 1.0}    # replaced by the held-out tuning in struct_prereg.json
_STRUCT_PREREG = read_json(RUN_DIR / 'struct_prereg.json', {})
STRUCT_TUNING.update(_STRUCT_PREREG.get('tuning', {}))
GAP_BIN_S, GAP_MAX_S = 0.25, 90.0


class GapPredictor(PopPredictor):
    """Hazard of each adapter's next request from its own inter-request gaps, shrunk toward the pooled gaps."""
    name = 'Gap'
    half_life_key = 'pop_half_life_s'

    def reset(self, trace=None):
        nb = int(GAP_MAX_S / GAP_BIN_S) + 1                 # last bin = gaps of GAP_MAX_S or more
        self.G = np.zeros((self.n + 1, nb))
        self.seen = np.full(self.n + 1, -np.inf)
        PopPredictor.reset(self, trace)

    def observe(self, a, t):
        if np.isfinite(self.seen[a]):
            self.G[a, min(int((t - self.seen[a]) / GAP_BIN_S), self.G.shape[1] - 1)] += 1
        self.seen[a] = t
        PopPredictor.observe(self, a, t)

    def close_tick(self, t, resident=None):
        PopPredictor.close_tick(self, t, resident)
        self.G *= 0.5 ** (self.cfg['tick_s'] / self.HL)

    def probs(self):
        out = PopPredictor.probs(self).copy()
        pooled = self.G[1:].sum(0)
        if pooled.sum() <= 0:
            return out
        pooled = pooled / pooled.sum()
        k, nb = STRUCT_TUNING['gap_k'], self.G.shape[1]
        s = self.now - self.seen[1:]
        ok = np.isfinite(s)
        s = np.where(ok, s, 0.0)
        lo = np.clip((s / GAP_BIN_S).astype(int), 0, nb - 1)
        hi = np.clip(((s + self.H) / GAP_BIN_S).astype(int), 0, nb - 1)
        mix = self.G[1:] + k * pooled                         # (n, bins)
        cum = np.cumsum(mix, axis=1)
        tot = cum[:, -1]
        rows = np.arange(self.n)
        surv = tot - np.where(lo > 0, cum[rows, lo - 1], 0)  # mass of gaps >= s
        within = cum[rows, hi] - np.where(lo > 0, cum[rows, lo - 1], 0)
        h = np.where(surv > 1e-12, within / np.maximum(surv, 1e-12), 0.0)
        h = np.where(lo >= nb - 1, out[1:], h)                # beyond the histogram: popularity only
        out[1:] = np.where(ok, np.clip(h, 0, 1), out[1:])
        return out

    def rates(self):
        return -np.log(np.clip(1 - self.probs(), 1e-9, 1)) / self.H


class SuccPredictor(PopPredictor):
    """Which adapters follow which within W seconds, combined with long-memory popularity."""
    name = 'Succ'
    half_life_key = 'pop_half_life_s'

    def reset(self, trace=None):
        self.S = np.zeros((self.n + 1, self.n + 1))
        self.N = np.zeros(self.n + 1)
        self.recent = deque()
        PopPredictor.reset(self, trace)

    def observe(self, a, t):
        W = STRUCT_TUNING['succ_w_s']
        while self.recent and t - self.recent[0][1] > W:
            self.recent.popleft()
        for i, _ in self.recent:
            self.S[i, a] += 1
        self.recent.append((a, t))
        self.N[a] += 1
        PopPredictor.observe(self, a, t)

    def close_tick(self, t, resident=None):
        PopPredictor.close_tick(self, t, resident)
        d = 0.5 ** (self.cfg['tick_s'] / self.HL)
        self.S *= d
        self.N *= d

    def probs(self):
        out = PopPredictor.probs(self).copy()
        W, beta = STRUCT_TUNING['succ_w_s'], STRUCT_TUNING['succ_beta']
        miss = np.ones(self.n)
        for i, ti in self.recent:
            if self.now - ti <= W:
                miss *= 1 - np.clip(self.S[i, 1:] / (self.N[i] + beta), 0, 1)
        out[1:] = 1 - (1 - out[1:]) * miss
        return out

    def rates(self):
        return -np.log(np.clip(1 - self.probs(), 1e-9, 1)) / self.H


class LogRegGPredictor(LogRegPredictor):
    """LogReg plus gap ratio and warm-started popularity; trained on the history first."""
    name = 'LogRegG'
    FEATURES = LogRegPredictor.FEATURES + ['gap_ratio', 'log_pop']

    def __init__(self, cfg, n_adapters):
        self.history = None
        super().__init__(cfg, n_adapters)

    def reset(self, trace=None):
        LogRegPredictor.reset(self, trace)
        self.mean_gap = np.full(self.n + 1, np.nan)
        self.cnt, self.mass = np.zeros(self.n + 1), 0.0
        self.HL = PHASE7_TUNING['pop_half_life_s']
        if self.history is not None and len(self.history):
            D, tick = CONFIG['duration_s'], self.cfg['tick_s']
            h = self.history
            times, ads, i = h['arrival_s'].to_numpy(float) - D, h['adapter_id'].to_numpy(int), 0
            for t in np.arange(-D + tick, 1e-9, tick):
                while i < len(times) and times[i] < t:
                    self.observe(int(ads[i]), float(times[i]))
                    i += 1
                self.close_tick(float(t))
            self.last = None

    def observe(self, a, t):
        if np.isfinite(self.last_seen[a]):
            g = t - self.last_seen[a]
            self.mean_gap[a] = g if np.isnan(self.mean_gap[a]) else 0.8 * self.mean_gap[a] + 0.2 * g
        self.cnt[a] += 1
        LogRegPredictor.observe(self, a, t)

    def close_tick(self, t, resident=None):
        d = 0.5 ** (self.cfg['tick_s'] / self.HL)
        self.cnt *= d
        self.mass = self.mass * d + self.cfg['tick_s']
        LogRegPredictor.close_tick(self, t, resident)

    def features(self, t, resident):
        base = LogRegPredictor.features(self, t, resident)
        since = t - self.last_seen[1:]
        mg = self.mean_gap[1:]
        ratio = np.where(np.isfinite(since) & np.isfinite(mg) & (mg > 0), np.minimum(since / np.where(mg > 0, mg, 1), 5.0), 5.0)
        pop = self.cnt[1:] / max(self.mass, self.cfg['tick_s'])
        return np.column_stack([base, ratio / 5.0, np.log1p(pop)])


for _cls in (GapPredictor, SuccPredictor, LogRegGPredictor):
    PREDICTORS[_cls.name] = _cls
STRUCT_POLICIES = [p + r for p in ('Gap', 'Succ', 'LogRegG') for r in ('+idle', '+admission')]

# Checks: Gap learns a fixed period; Succ learns a follower; LogRegG warm-starts and scores every adapter.
_g = GapPredictor(pcfg(), 3)
_g.history = pd.DataFrame({'arrival_s': np.arange(1.0, 60.0, 5.0), 'adapter_id': 1})
_g.reset()
for _t in np.arange(0.25, 4.01, 0.25):                 # last history request at -4 s: next one due near t = 1 s
    _g.close_tick(float(_t))
    if abs(_t - 0.5) < 1e-9:
        assert _g.probs()[1] > 0.8, _g.probs()
_s = SuccPredictor(pcfg(), 4)
_s.history = pd.DataFrame({'arrival_s': np.concatenate([np.arange(1, 59, 3.0), np.arange(1.5, 59, 3.0)]),
                           'adapter_id': [2] * 20 + [3] * 20}).sort_values('arrival_s')
_s.reset(); _s.observe(2, 0.1); _s.close_tick(0.25)
assert _s.probs()[3] > 0.8 and _s.probs()[4] < 0.2, _s.probs()
_lg = LogRegGPredictor(pcfg(), 4); _lg.history = _s.history; _lg.reset(); _lg.close_tick(0.25)
assert _lg.probs().shape == (5,) and _lg.ready()
print('Structured-workload predictor checks passed.')

