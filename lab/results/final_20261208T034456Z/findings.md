# Findings (run `final_20261208T034456Z`, generated 20261209T230524Z)

Setup: Qwen/Qwen2.5-1.5B-Instruct @ `989aa7980e`, vLLM 0.32.0, NVIDIA GeForce RTX 5060 Ti, WSL2; 60 s traces, 64/16 tokens, pinned memory off (pinned ×1.76 faster but only 8584 MB pinned (< 9.5 GB); keep unpinned and report as a limitation).

**Validity:** 76/76 checks passed.

**Quarantined replays (phase8_lru_slowloads):** 3 replay(s) moved to `replays_quarantine/phase8_lru_slowloads/` and rerun (phase8/L64x16-eager/skewed_bursty@x1/s0/LRU/r0, phase8/L64x16-eager/skewed_steady@x1/s0/LRU/r0, phase8/L64x16-eager/skewed_steady@x2/s0/LRU/r0). Logged reason: These 3 LRU replays from Phase 8 had bursts of slow adapter loads (170 to 480 ms) that hit only LRU. They were moved here on 2026-12-08 and rerun. Kept for the report's raw-data comparison.

**Slow loads:** 69 of 1528 kept replays have at least one adapter load over 100 ms (longest 423 ms); they stay in the data. By policy: LRU 11, Look100+admission 9, Oracle+admission 8, MarkovW+idle 7, Look50+admission 6, Look50+idle 6, Markov+idle 5, EWMA+admission 4, Markov+R1 4, LogReg+R1 3, EWMA 3, EWMA+R1 1, LogReg+admission 1, Markov 1. Details in `slow_loads.csv`.

**Miss cost (paired diagnostic):**
- L32x8-eager: one load costs **22.6 ms** (CI 22.0–23.5), 76% of a 30 ms decode step; knee 2.0 req/s.
- L64x16-cuda_graphs: one load costs **22.8 ms** (CI 22.3–23.1), 174% of a 13 ms decode step; knee 4.0 req/s.
- L64x16-eager: one load costs **22.4 ms** (CI 21.7–23.1), 73% of a 31 ms decode step; knee 2.0 req/s.
- L64x8-eager: one load costs **22.7 ms** (CI 22.1–23.2), 73% of a 31 ms decode step; knee 2.0 req/s.
- L8x2-eager: one load costs **22.6 ms** (CI 21.9–23.6), 74% of a 30 ms decode step; knee 2.0 req/s.
- M32x8-eager: one load costs **11.0 ms** (CI 10.5–11.8), 37% of a 30 ms decode step; knee 8.0 req/s.
- M64x16-eager: one load costs **11.4 ms** (CI 10.8–12.1), 37% of a 31 ms decode step; knee 12.0 req/s.
- M8x2-eager: one load costs **11.0 ms** (CI 10.9–11.9), 37% of a 30 ms decode step; knee 2.0 req/s.
- S32x8-eager: one load costs **4.0 ms** (CI 3.7–5.0), 14% of a 29 ms decode step; knee 12.0 req/s.
- S64x16-eager: one load costs **4.5 ms** (CI 3.9–5.0), 15% of a 30 ms decode step; knee 16.0 req/s.
- S8x2-eager: one load costs **4.1 ms** (CI 3.7–4.6), 14% of a 29 ms decode step; knee 2.0 req/s.

**Regime map (phase2):**
- L8x2-eager: oracle headroom (gain in load delay vs LRU) 6.0 ms/req, A/A floor 0.3 ms/req (above noise); EWMA+admission gains 0.6 ms/req.
- L32x8-eager: oracle headroom (gain in load delay vs LRU) 9.8 ms/req, A/A floor 0.7 ms/req (above noise); EWMA+admission gains -0.3 ms/req.
- L64x16-eager: oracle headroom (gain in load delay vs LRU) 10.0 ms/req, A/A floor 0.3 ms/req (above noise); EWMA+admission gains -0.0 ms/req.
- M8x2-eager: oracle headroom (gain in load delay vs LRU) 2.8 ms/req, A/A floor 0.2 ms/req (above noise); EWMA+admission gains 0.2 ms/req.
- M32x8-eager: oracle headroom (gain in load delay vs LRU) 0.5 ms/req, A/A floor 0.3 ms/req (above noise); EWMA+admission gains 0.1 ms/req.
- M64x16-eager: oracle headroom (gain in load delay vs LRU) 2.2 ms/req, A/A floor 0.5 ms/req (above noise); EWMA+admission gains 0.0 ms/req.
- S8x2-eager: oracle headroom (gain in load delay vs LRU) 1.1 ms/req, A/A floor 0.5 ms/req (above noise); EWMA+admission gains 0.1 ms/req.
- S32x8-eager: oracle headroom (gain in load delay vs LRU) -0.1 ms/req, A/A floor 0.3 ms/req (not above noise); EWMA+admission gains 0.0 ms/req.
- S64x16-eager: oracle headroom (gain in load delay vs LRU) 0.4 ms/req, A/A floor 0.1 ms/req (above noise); EWMA+admission gains -0.1 ms/req.
- Target regime: **L64x16-eager**.

**Paired verdicts vs LRU (load delay; decision rule of 9.2):**
- phase12 L32x8-eager: better: 4, no detectable difference: 2; better: Look100+admission in skewed_bursty (-11 ms/req); Look50+idle in skewed_bursty (-6.2 ms/req); Look100+admission in skewed_steady (-9.8 ms/req); Look50+idle in skewed_steady (-5.6 ms/req)
- phase12 L8x2-eager: better: 4, no detectable difference: 2; better: Look100+admission in skewed_bursty (-8.1 ms/req); Look50+idle in skewed_bursty (-6.5 ms/req); Look100+admission in skewed_steady (-10 ms/req); Look50+idle in skewed_steady (-7.9 ms/req)
- phase12 M32x8-eager: no detectable difference: 4, better: 2; better: Look100+admission in skewed_bursty (-2.7 ms/req); Look100+admission in skewed_steady (-2.4 ms/req)
- phase12 M64x16-eager: no detectable difference: 4, better: 2; better: Look100+admission in skewed_bursty (-1.2 ms/req); Look100+admission in skewed_steady (-1.9 ms/req)
- phase12 M8x2-eager: better: 5, no detectable difference: 1; better: Look100+admission in skewed_bursty (-4.4 ms/req); Look50+idle in skewed_bursty (-3.0 ms/req); Look100+admission in skewed_steady (-4.8 ms/req); Look50+idle in skewed_steady (-4.4 ms/req); MarkovW+idle in skewed_steady (-1.8 ms/req)
- phase12 S32x8-eager: no detectable difference: 6
- phase12 S64x16-eager: no detectable difference: 6
- phase12 S8x2-eager: better: 4, no detectable difference: 2; better: Look100+admission in skewed_bursty (-1.3 ms/req); Look50+idle in skewed_bursty (-1.0 ms/req); Look100+admission in skewed_steady (-1.8 ms/req); Look50+idle in skewed_steady (-1.5 ms/req)
- phase13 L32x8-eager: no detectable difference: 14, better: 7; better: Look50+admission in agent_pipelines (-12 ms/req); Oracle+admission in agent_pipelines (-13 ms/req); Look50+admission in chat_sessions (-10 ms/req); Oracle+admission in chat_sessions (-9.8 ms/req); Look50+admission in periodic_tenants (-14 ms/req); MarkovW+idle in periodic_tenants (-7.1 ms/req); Succ+idle in periodic_tenants (-8.3 ms/req)
- phase13 L64x16-eager: better: 12, no detectable difference: 8, worse: 1; better: Look50+admission in agent_pipelines (-11 ms/req); MarkovW+idle in agent_pipelines (-2.2 ms/req); Oracle+admission in agent_pipelines (-9.6 ms/req); Succ+idle in agent_pipelines (-4.9 ms/req); Look50+admission in chat_sessions (-6.3 ms/req); Oracle+admission in chat_sessions (-5.9 ms/req); Gap+idle in periodic_tenants (-8.9 ms/req); Look50+admission in periodic_tenants (-11 ms/req); MarkovW+idle in periodic_tenants (-6.1 ms/req); Oracle+admission in periodic_tenants (-11 ms/req); Pop+idle in periodic_tenants (-5.2 ms/req); Succ+idle in periodic_tenants (-7.9 ms/req)
- phase13 M64x16-eager: no detectable difference: 20, better: 1; better: Oracle+admission in chat_sessions (-3.8 ms/req)
- phase14 L64x16-eager: better: 16, no detectable difference: 12; better: Look100+admission in drift_abrupt (-8.5 ms/req); Look50+idle in drift_abrupt (-4.5 ms/req); Oracle+admission in drift_abrupt (-8.7 ms/req); Look50+idle in drift_gradual (-6.8 ms/req); Look100+admission in skewed_bursty (-5.3 ms/req); Look50+idle in skewed_bursty (-3.6 ms/req); Oracle+admission in skewed_local (-12 ms/req); Look100+admission in skewed_steady (-7.6 ms/req); Look50+idle in skewed_steady (-4.2 ms/req); Oracle+admission in skewed_steady (-7.2 ms/req); Look100+admission in sweep_cycle_0.9 (-9.0 ms/req); Look50+idle in sweep_cycle_0.9 (-5.1 ms/req); MarkovW+idle in sweep_cycle_0.9 (-6.1 ms/req); Look100+admission in uniform_steady (-15 ms/req); Look50+idle in uniform_steady (-9.5 ms/req); Oracle+admission in uniform_steady (-14 ms/req)
- phase2 L32x8-eager: no detectable difference: 4, better: 2; better: Oracle+admission in skewed_bursty (-11 ms/req); Oracle+admission in skewed_steady (-9.2 ms/req)
- phase2 L64x16-eager: no detectable difference: 4, better: 2; better: Oracle+admission in skewed_bursty (-9.1 ms/req); Oracle+admission in skewed_steady (-8.7 ms/req)
- phase2 L8x2-eager: no detectable difference: 5, better: 1; better: Oracle+admission in skewed_steady (-6.2 ms/req)
- phase2 M32x8-eager: no detectable difference: 6
- phase2 M64x16-eager: no detectable difference: 4, better: 2; better: Oracle+admission in skewed_bursty (-3.4 ms/req); Oracle+admission in skewed_steady (-1.2 ms/req)
- phase2 M8x2-eager: no detectable difference: 5, better: 1; better: Oracle+admission in skewed_steady (-2.9 ms/req)
- phase2 S32x8-eager: no detectable difference: 6
- phase2 S64x16-eager: no detectable difference: 5, better: 1; better: Oracle+admission in skewed_steady (-0.4 ms/req)
- phase2 S8x2-eager: no detectable difference: 5, worse: 2, better: 1; better: Oracle+admission in skewed_steady (-1.1 ms/req)
- phase3 L64x16-eager: no detectable difference: 25, better: 5; better: Oracle+admission in drift_abrupt (-11 ms/req); Oracle+admission in drift_gradual (-11 ms/req); Oracle+admission in skewed_local (-8.5 ms/req); Oracle+admission in skewed_steady (-8.4 ms/req); Oracle+admission in uniform_steady (-13 ms/req)
- phase5 L64x16-cuda_graphs: no detectable difference: 4, better: 2; better: Oracle+admission in skewed_bursty (-8.8 ms/req); Oracle+admission in skewed_steady (-7.0 ms/req)
- phase5 L64x16-eager: no detectable difference: 47, better: 8; better: EWMA+admission in sweep_burst_2 (-0.9 ms/req); Oracle+admission in sweep_burst_8 (-11 ms/req); Oracle+admission in sweep_cycle_0.5 (-9.4 ms/req); Oracle+admission in sweep_drift_0.5 (-11 ms/req); Oracle+admission in sweep_drift_1 (-10 ms/req); Oracle+admission in sweep_locality_0 (-15 ms/req); Oracle+admission in sweep_skew_0 (-13 ms/req); Oracle+admission in sweep_skew_0.6 (-14 ms/req)
- phase5 L64x8-eager: no detectable difference: 4, better: 2; better: Oracle+admission in skewed_bursty (-14 ms/req); Oracle+admission in skewed_steady (-12 ms/req)
- phase6 L32x8-eager: no detectable difference: 8
- phase6 L64x16-eager: no detectable difference: 18
- phase7 L64x16-eager: better: 15, no detectable difference: 6; better: Look100+admission in drift_abrupt (-11 ms/req); Look100+admission in drift_gradual (-11 ms/req); Look50+idle in drift_gradual (-6.1 ms/req); Look100+admission in skewed_bursty (-7.8 ms/req); Look50+idle in skewed_bursty (-5.0 ms/req); Look100+admission in skewed_local (-7.8 ms/req); Look50+idle in skewed_local (-3.7 ms/req); Look100+admission in skewed_steady (-8.9 ms/req); MarkovW+idle in skewed_steady (-3.0 ms/req); Look100+admission in sweep_cycle_0.9 (-9.1 ms/req); Look50+idle in sweep_cycle_0.9 (-6.4 ms/req); MarkovW+idle in sweep_cycle_0.9 (-8.0 ms/req); Look100+admission in uniform_steady (-15 ms/req); Look50+idle in uniform_steady (-9.1 ms/req); MarkovW+idle in uniform_steady (-2.2 ms/req)
- phase9 L64x16-eager: no detectable difference: 18

**Capacity at the SLO (phase4; p95 TTFT ≤ 2 × unloaded):** L64x16-eager LRU below 1 req/s (misses the SLO at every probed rate); L64x16-eager EWMA+R1 below 1 req/s (misses the SLO at every probed rate); L64x16-eager Markov+admission below 1 req/s (misses the SLO at every probed rate); L64x16-eager Oracle+admission 3.16 req/s; S8x2-eager LRU 1.01 req/s (+0% vs LRU); S8x2-eager EWMA+R1 below 1 req/s (misses the SLO at every probed rate); S8x2-eager Markov+admission 1.00 req/s (-1% vs LRU); S8x2-eager Oracle+admission 1.01 req/s (-0% vs LRU).

**Drift recovery** (s after the drift; 5 = within the first full window; NaN = did not recover): phase14 L64x16-eager drift_abrupt LRU 8.6±6.6 (3/3); phase14 L64x16-eager drift_abrupt Look100+admission 5.0±0.0 (3/3); phase14 L64x16-eager drift_abrupt Look50+idle 8.2±41.3 (2/3); phase14 L64x16-eager drift_abrupt MarkovW+idle 7.0±25.4 (2/3); phase14 L64x16-eager drift_abrupt Oracle+admission 5.0±0.0 (3/3); phase14 L64x16-eager drift_gradual LRU 14.1±21.8 (3/3); phase14 L64x16-eager drift_gradual Look100+admission 5.0±0.0 (3/3); phase14 L64x16-eager drift_gradual Look50+idle 16.8±9.5 (2/3); phase14 L64x16-eager drift_gradual MarkovW+idle 14.1±21.8 (3/3); phase14 L64x16-eager drift_gradual Oracle+admission 5.0±0.0 (3/3); phase3 L64x16-eager drift_abrupt EWMA+R1 8.0±38.1 (2/3); phase3 L64x16-eager drift_abrupt EWMA+admission 8.3±7.6 (3/3); phase3 L64x16-eager drift_abrupt Freq-retain 8.3±7.6 (3/3); phase3 L64x16-eager drift_abrupt LRU 8.3±7.6 (3/3); phase3 L64x16-eager drift_abrupt Markov+idle 8.3±7.6 (3/3); phase3 L64x16-eager drift_abrupt Oracle+admission 5.0±0.0 (3/3); phase3 L64x16-eager drift_gradual EWMA+R1 6.5±5.4 (3/3); phase3 L64x16-eager drift_gradual EWMA+admission 8.2±12.9 (3/3); phase3 L64x16-eager drift_gradual Freq-retain 8.2±12.9 (3/3); phase3 L64x16-eager drift_gradual LRU 8.2±12.9 (3/3); phase3 L64x16-eager drift_gradual Markov+idle 8.2±12.9 (3/3); phase3 L64x16-eager drift_gradual Oracle+admission 5.0±0.0 (3/3); phase6 L64x16-eager drift_abrupt EWMA 8.0±38.1 (2/3); phase6 L64x16-eager drift_abrupt LRU 8.3±7.6 (3/3); phase6 L64x16-eager drift_abrupt Markov 8.0±38.1 (2/3); phase6 L64x16-eager drift_abrupt Markov+R1 8.0±38.1 (2/3); phase6 L64x16-eager drift_gradual EWMA 6.5±5.4 (3/3); phase6 L64x16-eager drift_gradual LRU 8.2±12.9 (3/3); phase6 L64x16-eager drift_gradual Markov 6.5±5.4 (3/3); phase6 L64x16-eager drift_gradual Markov+R1 6.5±5.4 (3/3); phase7 L64x16-eager drift_abrupt LRU 8.3±7.6 (3/3); phase7 L64x16-eager drift_abrupt Look100+admission 5.0±0.0 (3/3); phase7 L64x16-eager drift_abrupt Look50+idle 7.5±8.7 (3/3); phase7 L64x16-eager drift_abrupt MarkovW+idle 8.8±9.3 (3/3); phase7 L64x16-eager drift_gradual LRU 8.2±12.9 (3/3); phase7 L64x16-eager drift_gradual Look100+admission 5.0±0.0 (3/3); phase7 L64x16-eager drift_gradual Look50+idle 15.0±3.2 (2/3); phase7 L64x16-eager drift_gradual MarkovW+idle 13.8±111.2 (2/3); phase9 L64x16-eager drift_abrupt LRU 8.3±7.6 (3/3); phase9 L64x16-eager drift_abrupt LogReg 8.3±7.6 (3/3); phase9 L64x16-eager drift_abrupt LogReg+R1 8.3±7.6 (3/3); phase9 L64x16-eager drift_abrupt LogReg+admission 8.3±7.6 (3/3); phase9 L64x16-eager drift_gradual LRU 8.2±12.9 (3/3); phase9 L64x16-eager drift_gradual LogReg 8.2±12.9 (3/3); phase9 L64x16-eager drift_gradual LogReg+R1 8.2±12.9 (3/3); phase9 L64x16-eager drift_gradual LogReg+admission 8.2±12.9 (3/3).

**Prediction quality:** EWMA: Brier 0.039, log-loss 0.252, top-k precision 0.08; LogReg: Brier 0.036, log-loss 0.161, top-k precision 0.08; Markov: Brier 0.037, log-loss 0.159, top-k precision 0.08; Oracle: Brier 0.000, log-loss 0.000, top-k precision 0.15.

**Simulator vs GPU:** r = 1.00 (demand loads), r = 0.98 (load delay) over 1528 replays.

**Exploratory signals (phase7, change in load delay vs LRU, mean and 95% CI over paired cells):** Look100+admission -10.0 ± 1.5 ms/req (better in 21/21); Look50+idle -6.0 ± 1.2 ms/req (better in 21/21); MarkovW+idle -2.5 ± 1.5 ms/req (better in 17/21).

**Rate probe (phase8 + phase10, 3 seed(s), two skewed scenarios; change in load delay vs LRU per rate):** LRU 17.8, 21.6, 22.4, 30.3 ms/req at 2, 3, 4, 6 req/s; Look100+admission -7.9, -6.0, -5.5, -2.4; Look50+admission -8.3, -5.7, -5.2, -2.8; MarkovW+idle -2.3, -1.4, -3.2, -2.9.

**Capacity at the SLO with signals (phase11, 3 seeds, p95 TTFT ≤ 2 × unloaded; req/s per seed, '<' = below the lowest probed rate, '>' = above the highest):** LRU <1, <1, <1; Look50+admission <1, <1, <1; MarkovW+idle <1, <1, <1; Oracle+admission 2.47, 2.62, <1.

**Signals across the regime map (phase12; change in load delay vs LRU, mean ± 95% CI, cells better; oracle headroom from phase2):**
- L32x8-eager (oracle headroom 9.8 ms/req): Look100+admission -10.2 ± 1.1 (6/6); Look50+idle -5.9 ± 0.7 (6/6); MarkovW+idle -2.9 ± 1.7 (6/6)
- L8x2-eager (oracle headroom 6.0 ms/req): Look100+admission -9.2 ± 1.7 (6/6); Look50+idle -7.2 ± 1.9 (6/6); MarkovW+idle -2.6 ± 1.6 (6/6)
- M32x8-eager (oracle headroom 0.5 ms/req): Look100+admission -2.6 ± 0.3 (6/6); MarkovW+idle -0.6 ± 1.5 (4/6); Look50+idle +0.8 ± 1.9 (1/6)
- M64x16-eager (oracle headroom 2.2 ms/req): Look100+admission -1.6 ± 0.6 (6/6); MarkovW+idle -0.6 ± 1.0 (4/6); Look50+idle +0.8 ± 1.0 (1/6)
- M8x2-eager (oracle headroom 2.8 ms/req): Look100+admission -4.6 ± 1.2 (6/6); Look50+idle -3.7 ± 1.4 (6/6); MarkovW+idle -1.3 ± 0.7 (6/6)
- S32x8-eager (oracle headroom -0.1 ms/req): MarkovW+idle -0.4 ± 0.6 (5/6); Look50+idle -0.1 ± 0.7 (3/6); Look100+admission +0.1 ± 1.0 (4/6)
- S64x16-eager (oracle headroom 0.4 ms/req): Look50+idle -0.3 ± 0.8 (3/6); MarkovW+idle -0.3 ± 0.9 (4/6); Look100+admission -0.3 ± 1.1 (4/6)
- S8x2-eager (oracle headroom 1.1 ms/req): Look100+admission -1.5 ± 0.4 (6/6); Look50+idle -1.3 ± 0.4 (6/6); MarkovW+idle -0.3 ± 0.7 (4/6)

**Warm vs cold GPU cache (phase14 vs phase7, change in load delay vs LRU, mean ± 95% CI, cells better):** Look100+admission: cold -10.0, warm -9.7 ± 1.7 (21/21); Look50+idle: cold -6.0, warm -6.0 ± 1.4 (21/21); MarkovW+idle: cold -2.5, warm -1.5 ± 1.5 (16/21). LRU load delay: cold 18.7, warm 17.0 ms/req.

**Structured workloads (phase13, warm cache; change in load delay vs LRU, mean ± 95% CI over 3 seeds, seeds better; [simulator prediction]):**
- L32x8-eager agent_pipelines (LRU 27.0 ms/req): Oracle+admission -12.9 ± 4.5 (3/3) [-12.0]; Look50+admission -12.3 ± 4.9 (3/3) [-12.0]; MarkovW+idle -2.0 ± 7.2 (2/3) [-3.5]; Succ+idle -1.9 ± 7.1 (2/3) [-2.9]; Pop+idle -1.2 ± 7.6 (1/3) [-1.6]; LogRegG+idle +1.3 ± 8.5 (1/3) [-0.1]; Gap+idle +3.1 ± 3.7 (0/3) [+0.5]
- L32x8-eager chat_sessions (LRU 17.5 ms/req): Look50+admission -10.0 ± 2.4 (3/3) [-9.7]; Oracle+admission -9.8 ± 3.7 (3/3) [-10.2]; Pop+idle -0.3 ± 2.4 (1/3) [+0.6]; Succ+idle +0.5 ± 6.0 (1/3) [+1.3]; MarkovW+idle +1.6 ± 6.5 (1/3) [+1.2]; LogRegG+idle +2.7 ± 7.4 (1/3) [+2.3]; Gap+idle +3.2 ± 9.9 (0/3) [+3.5]
- L32x8-eager periodic_tenants (LRU 25.7 ms/req): Look50+admission -14.3 ± 6.3 (3/3) [-14.4]; Oracle+admission -13.2 ± 14.5 (3/3) [-13.2]; Succ+idle -8.3 ± 7.4 (3/3) [-8.4]; Pop+idle -8.0 ± 9.1 (3/3) [-8.6]; Gap+idle -7.3 ± 13.4 (3/3) [-8.9]; MarkovW+idle -7.1 ± 4.7 (3/3) [-8.0]; LogRegG+idle +1.3 ± 3.3 (0/3) [+1.4]
- L64x16-eager agent_pipelines (LRU 20.3 ms/req): Look50+admission -10.6 ± 6.9 (3/3) [-10.8]; Oracle+admission -9.6 ± 4.9 (3/3) [-10.0]; Succ+idle -4.9 ± 4.5 (3/3) [-3.9]; Pop+idle -2.8 ± 4.1 (3/3) [-2.5]; MarkovW+idle -2.2 ± 1.9 (3/3) [-2.8]; LogRegG+idle -0.3 ± 1.2 (2/3) [+0.0]; Gap+idle +3.7 ± 4.3 (0/3) [+3.8]
- L64x16-eager chat_sessions (LRU 11.6 ms/req): Look50+admission -6.3 ± 3.3 (3/3) [-6.4]; Oracle+admission -5.9 ± 4.2 (3/3) [-6.2]; LogRegG+idle -0.3 ± 1.2 (2/3) [+0.0]; MarkovW+idle +0.2 ± 2.9 (1/3) [+0.5]; Pop+idle +0.5 ± 3.5 (1/3) [+0.9]; Succ+idle +0.7 ± 4.3 (1/3) [+1.2]; Gap+idle +2.3 ± 1.3 (0/3) [+2.7]
- L64x16-eager periodic_tenants (LRU 19.2 ms/req): Oracle+admission -11.3 ± 3.0 (3/3) [-10.2]; Look50+admission -10.7 ± 1.3 (3/3) [-10.3]; Gap+idle -8.9 ± 3.6 (3/3) [-8.7]; Succ+idle -7.9 ± 6.6 (3/3) [-7.0]; MarkovW+idle -6.1 ± 4.0 (3/3) [-5.8]; Pop+idle -5.2 ± 3.1 (3/3) [-4.7]; LogRegG+idle -0.5 ± 3.8 (2/3) [+0.0]
- M64x16-eager agent_pipelines (LRU 27.7 ms/req): Oracle+admission -2.3 ± 5.0 (3/3) [-2.4]; Look50+admission -0.4 ± 2.3 (2/3) [-1.4]; Pop+idle -0.4 ± 3.3 (2/3) [-0.4]; LogRegG+idle -0.1 ± 2.2 (1/3) [-0.1]; MarkovW+idle -0.0 ± 3.2 (1/3) [-0.6]; Gap+idle +0.2 ± 1.5 (1/3) [-0.1]; Succ+idle +1.6 ± 4.2 (1/3) [-0.4]
- M64x16-eager chat_sessions (LRU 28.8 ms/req): Oracle+admission -3.8 ± 3.5 (3/3) [-3.3]; Look50+admission -0.8 ± 3.9 (2/3) [-1.6]; MarkovW+idle -0.4 ± 0.9 (2/3) [-0.2]; Succ+idle -0.3 ± 5.1 (2/3) [-0.4]; Pop+idle -0.3 ± 4.8 (1/3) [-0.2]; Gap+idle +0.2 ± 4.2 (2/3) [-0.1]; LogRegG+idle +1.1 ± 4.5 (1/3) [+0.1]
- M64x16-eager periodic_tenants (LRU 28.0 ms/req): Oracle+admission -2.4 ± 6.3 (3/3) [-2.1]; Look50+admission -1.3 ± 6.3 (2/3) [-1.6]; Pop+idle -1.1 ± 5.0 (2/3) [-0.1]; Succ+idle -0.6 ± 6.7 (2/3) [-0.1]; LogRegG+idle -0.2 ± 5.4 (1/3) [-0.0]; MarkovW+idle -0.1 ± 6.2 (2/3) [-0.1]; Gap+idle +0.5 ± 6.9 (1/3) [-0.1]

**Tuned on held-out seeds:** {'markov_beta': 10.0, 'markov_decay': 0.002, 'logreg_alpha': 0.01, 'admit_margin': 0.1, 'max_prefetch_per_s': 1.0}; held-out log-loss {'EWMA': 0.5291086152116798, 'LogReg': 0.3929309759956448, 'Markov': 0.3442253072197101}.

**GPU policies (fixed before GPU results):** ['LRU', 'Freq-retain', 'EWMA+R1', 'EWMA+admission', 'Markov+idle', 'Oracle+admission']. Markov+idle: lowest mean simulated Δ load delay vs LRU (in load units) among Markov/LogReg × rules, over 9 configurations and 7 scenarios.

**Limitations:** synthetic untrained adapters (shape-matched); fixed 64/16 token lengths; Azure functions as adapter stand-ins, time-compressed and thinned; async scheduling off; one consumer GPU under WSL2 with pinned memory off (pinned ×1.76 faster but only 8584 MB pinned (< 9.5 GB); keep unpinned and report as a limitation), so load costs are an upper bound on a native Linux server's; vLLM 0.32 loads adapters synchronously on the engine thread (future work: overlapped prefetch on a separate CUDA stream); R1, admission and Freq-retain steer the LRU victim with touches; sign tests treat cells as independent.