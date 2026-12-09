# Findings (run `smoke_20261208T025129Z`, generated 20261209T230237Z)

Setup: Qwen/Qwen2.5-1.5B-Instruct @ `989aa7980e`, vLLM 0.32.0, NVIDIA GeForce RTX 5060 Ti, WSL2; 60 s traces, 64/16 tokens, pinned memory off (pinned ×1.76 faster but only 8584 MB pinned (< 9.5 GB); keep unpinned and report as a limitation).

**Validity:** 15/15 checks passed.

**Miss cost (paired diagnostic):**
- S8x2-eager: one load costs **4.1 ms** (CI 3.8–4.4), 14% of a 31 ms decode step; knee 2.0 req/s.

**Regime map (smoke):**
- S8x2-eager: oracle headroom (gain in load delay vs LRU) 0.7 ms/req, A/A floor 0.0 ms/req (above noise); EWMA+admission gains -0.0 ms/req.
- Target regime: **None**.

**Paired verdicts vs LRU (load delay; decision rule of 9.2):**
- smoke S8x2-eager: too few seeds: 8

**Capacity at the SLO (smoke; p95 TTFT ≤ 2 × unloaded):** S8x2-eager LRU 1.02 req/s (+0% vs LRU); S8x2-eager Oracle+admission 1.02 req/s (+1% vs LRU).

**Drift recovery** (s after the drift; 5 = within the first full window; NaN = did not recover): smoke S8x2-eager drift_abrupt EWMA+R1 5.0±0.0 (1/1); smoke S8x2-eager drift_abrupt EWMA+admission 5.0±0.0 (1/1); smoke S8x2-eager drift_abrupt Freq-retain 5.0±0.0 (1/1); smoke S8x2-eager drift_abrupt LRU 5.0±0.0 (1/1); smoke S8x2-eager drift_abrupt LRU (A/A) 5.0±0.0 (1/1); smoke S8x2-eager drift_abrupt LogReg+admission 5.0±0.0 (1/1); smoke S8x2-eager drift_abrupt LogReg+idle 5.0±0.0 (1/1); smoke S8x2-eager drift_abrupt Markov+admission 5.0±0.0 (1/1); smoke S8x2-eager drift_abrupt Oracle+admission 19.0±0.0 (1/1).

**Prediction quality:** EWMA: Brier 0.190, log-loss 0.919, top-k precision 0.49; LogReg: Brier 0.191, log-loss 0.737, top-k precision 0.49; Markov: Brier 0.179, log-loss 0.554, top-k precision 0.49; Oracle: Brier 0.000, log-loss 0.000, top-k precision 0.83.

**Simulator vs GPU:** r = 0.99 (demand loads), r = 0.99 (load delay) over 13 replays.

**Tuned on held-out seeds:** {'markov_beta': 10.0, 'markov_decay': 0.3, 'logreg_alpha': 0.01, 'admit_margin': 0.25, 'max_prefetch_per_s': 1.0}; held-out log-loss {'EWMA': 0.883278119465635, 'LogReg': 0.7840648860559448, 'Markov': 0.6813696649009833}.

**GPU policies (fixed before GPU results):** ['LRU', 'Freq-retain', 'EWMA+R1', 'EWMA+admission', 'LogReg+idle', 'Oracle+admission']. LogReg+idle: lowest mean simulated Δ load delay vs LRU (in load units) among Markov/LogReg × rules, over 1 configurations and 3 scenarios.

**Limitations:** synthetic untrained adapters (shape-matched); fixed 64/16 token lengths; Azure functions as adapter stand-ins, time-compressed and thinned; async scheduling off; one consumer GPU under WSL2 with pinned memory off (pinned ×1.76 faster but only 8584 MB pinned (< 9.5 GB); keep unpinned and report as a limitation), so load costs are an upper bound on a native Linux server's; vLLM 0.32 loads adapters synchronously on the engine thread (future work: overlapped prefetch on a separate CUDA stream); R1, admission and Freq-retain steer the LRU victim with touches; sign tests treat cells as independent.