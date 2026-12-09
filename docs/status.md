# LoRA cache final project: status (9 Dec 2026)

Run folder: `lab/results/final_20261208T034456Z` in this repo (moved from `~/lora_cache_lab` on 9 Dec; committed to git except `aggregate/`).
Report due **Mon 14 Dec 2026**.

## Done

### Experiment runs
| Phase | Replays | Result |
|---|---|---|
| Smoke | 13 | Passed in 17.5 min; all four recovery checks passed (kill/resume, exception retry, hang watchdog, changed-key refusal) |
| 1: calibration and gate | 3 configs | Load per miss S 4.1 / M 11.0 / L 22.6 ms; GATE = proceed (L headroom 13.4 ms > midterm noise) |
| 2: regime map | 222 | 9 configs; Oracle headroom up to 10 ms/req (L), EWMA+admission ≈ 0; target regime = **L64x16-eager** |
| 3: target regime | 108 | Only Oracle beats LRU (−10.4 ms/req median); every learned policy = LRU |
| 4: capacity at SLO | 48 | At 2× unloaded TTFT, only Oracle meets the SLO on L64x16 (3.2 req/s); LRU and learned policies fail at 1 req/s |
| 5: sweeps and ablations | 202 | Oracle wins across sweeps; slots-small and CUDA-graphs ablations done |
| 6: exploratory (added) | 99 | Rule-free Markov/EWMA still prefetch ~1 per 100 req; Azure 2021 on L32x8: learned policies slightly worse than LRU |
| 7: better signals (added) | 84 | At 1.4 req/s on L64x16, Look100+admission cuts load delay by 10.0 ± 1.5 ms per request, better in 21 of 21 cells, and p95 TTFT by 19.5 ms. Look50+idle cuts load delay by 6.0 ms. MarkovW+idle cuts it by 2.5 ms. |
| 8: rate probe (added) | 32 | One seed per cell at 2, 3, 4 and 6 req/s. Look50+admission cuts load delay by 7.7, 5.8, 4.7 and 0.1 ms per request. The gain is gone at 6 req/s. |
| 9: LogReg on the GPU (added) | 72 | The proposal's third predictor on the Phase 3 cells, as LogReg, LogReg+R1 and LogReg+admission. 0 prefetches in 71 of 72 replays; no detectable difference from LRU in 18 of 18 cells. Log-loss 0.161, the same as Markov; top-k precision 0.08, the same as EWMA and Markov. |
| 10: rate probe seeds (added) | 64 | Phase 8 cells with seeds 1 and 2. Look50+admission cuts load delay by 8.3 ± 1.4, 5.7 ± 1.8, 5.2 ± 0.8 and 2.8 ± 3.8 ms per request at 2, 3, 4 and 6 req/s, so the gain holds at 2 to 4 req/s and is within noise at 6. p95 TTFT drops 9 to 19 ms at 2 to 4 req/s. |
| 11: SLO capacity with signals (added) | 84 | L64x16, 3 seeds, 1 to 8 req/s. At 2 x unloaded TTFT only Oracle has a capacity (2.5, 2.6, below 1 req/s). At 2.5 x: LRU 1.7, below 1, below 1; Look50+admission 1.7, 5.0, 4.1; Oracle 4.3, 6.5, 4.8 req/s. At 3 x most policies pass every probed rate. Large spread across seeds. |
| 12: signals across the regime map (added) | 192 | Phase 7 policies on the 8 other configurations. Look100+admission saves 9.2 to 10.2 ms per request on class L, 1.6 to 4.6 on class M and 1.5 or less on class S, better in 6/6 cells on every L and M configuration. It exceeds Phase 2's oracle headroom on M32x8 and M64x16, so that headroom is not an upper bound (see F14). |
| 13: structured workloads (added) | 216 | Chat sessions, periodic tenants and agent pipelines on L64x16, L32x8 and M64x16, 3 seeds, every policy from the same warm GPU cache. Generators, tuning and simulator predictions were fixed in `struct_prereg.json` before the run. On L64x16 periodic tenants Gap+idle cuts load delay by 8.9 ms per request (Pop+idle 5.2); on L64x16 pipelines Succ+idle cuts it by 4.9 (Pop+idle 2.8). On chat sessions no history policy beats LRU. On M64x16 only the oracle does. LogRegG almost never prefetches. Look50+admission cuts 6 to 14 ms on class L in every workload. |
| 14: Phase 7 with a warm cache (added) | 105 | Phases 1 to 12 started each replay from an empty GPU cache. With LRU's state after the history window loaded first: Look100+admission -9.7 ms (cold -10.0), Look50+idle -6.0 (cold -6.0), MarkovW+idle -1.5 (cold -2.5), better in 21, 21 and 16 of 21 cells. LRU load delay is 17.0 warm vs 18.7 cold. |

Phases 10 to 12 ran on night 3. Windows Update restarted the PC at 01:46 on 9 Dec, and Phase 12 resumed at 05:58. Simulator vs GPU at the end of night 3: r = 0.99 for load delay over 787 replays. Over all 1,528 replays it is r = 0.98, and validity is 76/76 (the 76th check, added on 9 Dec, confirms the quarantined replays were rerun).
Phases 14 and 13 ran on 9 Dec, 09:44 to 15:28 CST, with no failed replays and no load over 100 ms. The pre-registered simulator predictions match the GPU change against LRU with r = 0.98 over 91 policy cells (mean absolute error 0.7 ms); every cell with a predicted effect of 2 ms or more has the predicted sign on the GPU (54 of 54).
Figures F1 to F16 are in the run folder's `figures/`, and `findings.md` is at the run folder's root. The bundle zip is no longer needed: git holds the run folder.

### Code changes made during the runs (all in `lora_cache.ipynb`; source parts in `notebook_src/`)
- **vLLM GPU memory leak fixed:** vLLM 0.32 never clears its LoRA kernel pointer caches, so each shut-down engine kept ≈ 1.4 GB. `ServingLab.shutdown()` now clears them.
- **FlashInfer sampler disabled** (`VLLM_USE_FLASHINFER_SAMPLER=0`): its JIT build fails in this venv (nvcc vs CUDA headers mismatch), which stopped every CUDA-graphs engine. Eager runs never used it. The 24 failed CUDA-graphs replays were rerun and pass.
- **SLO capacity reporting fixed:** a policy that misses the SLO at the lowest probed rate is now reported as "below 1 req/s", not "0 req/s / +inf%". Added a sensitivity table at 2×, 2.5× and 3× the unloaded TTFT (`slo_capacity_sensitivity.csv`).
- **Drift-recovery findings** now name the scenario on each line.
- **Auto-commit off:** `GIT_AUTOCOMMIT = False` in Part 8, since the team commits by hand.
- **New `phase6` preset** (exploratory; see below).
- **Phase 7 predictors.** `p03_predictors.py` section 4.2 adds Pop, MarkovW and the Look50, Look100 and Look250 lookahead predictors, warm-started from a history trace with a different seed. `replay()` in `p06_harness.py` takes a per-policy tick of 25 ms.
- **New `phase7` and `phase8` presets** in `p01_setup.py` and `p08_runner.py`.
- **New `phase9` preset** runs LogReg on the Phase 3 traces. Its LogReg rows join `prediction_quality.csv` (section 9.6 of `p09_analysis.py`).
- **New `phase10`, `phase11`, `phase12` and `night3` presets.** Their analysis is in `p09_analysis.py`, which writes F13 (`aggregate/phase11_slo_capacity.csv`) and F14 (`aggregate/phase12_regime_signals.csv`). F12 and `phase8_rate_probe.csv` now pool Phases 8 and 10 and carry 95% CIs.
- **Figures F11 and F12.** Section 9.9 of `p09_analysis.py` draws them and writes `aggregate/phase7_summary.csv` and `aggregate/phase8_rate_probe.csv`. `findings.md` has a line for each phase.
- **Structured workloads and warm start (Phases 13 and 14).** `p02_workloads.py` section 2.2b adds the three generators. `p03_predictors.py` adds `prime_for` and section 4.3 (Gap, Succ, LogRegG). `replay()` and `simulate()` take `prime`. F15 and F16 come from `aggregate/phase13_structured.csv` and `aggregate/phase14_warm_vs_cold.csv`.
- **Simulator comparison cache fixed.** `sim_vs_gpu.csv` kept the old GPU numbers of a replay that was rerun under the same id. Cached rows now take their GPU columns from the current summaries.
- **Three Phase 8 LRU replays rerun.** skewed_steady at 2 and 4 req/s and skewed_bursty at 2 req/s had bursts of 170 to 480 ms loads, against 22 ms normally, and only in LRU. The originals are in `replays_quarantine/phase8_lru_slowloads/`. The reruns have no slow loads.

### Deliverables
- `deck/lora_cache_results.pptx`: 17-slide results deck (goal, setup, method, results with native charts, conclusions, next steps), with speaker notes.
- This file.

## Decisions I made that we should discuss
1. **Target regime L64x16 kept.** It was chosen automatically and L32x8 was nearly tied (oracle headroom 10.0 vs 9.8 ms/req). I kept the automatic choice instead of overriding it.
2. **Added Phase 6 after seeing results.** Two reasons:
   - The selected learned policies barely acted.
   - Azure could not run on 64 adapters.

   It must be reported as **exploratory**, not pre-registered. Alternatively, leave it out of the report.
3. **Azure trace ran on L32x8, not the target.** No 180 s window has 64 active functions, so the 64-adapter target cannot use it. L32x8 is the largest class-L library where it works.
4. **The simulator selection favors doing nothing.** Markov+idle won because it rarely acts, so it never hurts. Should the report say the selection criterion was flawed? Or should we argue it was the honest pre-registered choice?
5. **The capacity probe for class L is weak.** Class L's "knee" (2 req/s) is triggered by miss latency, not GPU saturation; p95 TTFT stays flat up to 4 req/s. The probe rates were derived from that knee, so L capacity numbers are indicative only. Options:
   - Report them as they are, with the sensitivity table.
   - Rerun Phase 4 for L64x16 with rates up to about 8 req/s (about 25 min of GPU time).
6. **The SLO definition was kept at 2× unloaded TTFT.** I added the sensitivity table but did not change the headline definition.
7. **Oracle tail latency on Azure.** Oracle lowers mean load delay by 4 ms but raises p95 TTFT from 76 to 112 ms, because prefetches are synchronous. I framed this as motivation for overlapped loading. Check you agree with that reading.
8. **The FlashInfer sampler is off for every run going forward,** eager included. Eager never used it, so earlier eager results are unaffected.

9. **Phases 7 and 8 were added after seeing the results.** The report must call them exploratory. Lookahead assumes an upstream stage, such as a router or queue, that knows each request's adapter at least 50 ms before it reaches vLLM. We have not measured or cited such a stage. Phase 8 has one seed and no A/A repeats at its rates.

## To do
- [ ] Decide on items 1 to 9 above (especially 2 and 5).
- [ ] Write the final report (due Mon 14 Dec). Start from `findings.md` and the figures F1 to F16. Label Phases 6 to 14 exploratory, and say that Phases 1 to 12 used a cold GPU cache.
- [x] Figure provenance table in `README.md` §7 (9 Dec).
- [ ] Optional: rerun Phase 4 for L64x16 at higher rates (item 5).
- [ ] Find a citation or a measurement for 50 ms of upstream lookahead (item 9).
- [x] Deck updated on 9 Dec: 17 slides, with a section on Phases 7 to 14 and fixes to the SLO, trust and conclusion slides. Rebuild with `cd deck && npm ci && node build_deck.js` (README §4).
- [ ] Pause Windows Update before any further GPU run.
- [ ] Optional: more seeds for Azure on L32x8, since 3 seeds can't resolve sub-ms differences.
- [ ] Commit the rest of the repo by hand: code, docs, `lab/` (run folders, manifests, compact Azure trace) and `deck/`. Only the deck and the notebook were pushed.
- [x] `theo_run.ipynb` restored with `git checkout` (9 Dec), now in `archive/`.
- [ ] Mention in the report's limitations:
  - pinned memory off (WSL could pin only 8.6 GB of the 9.5 GB needed);
  - synthetic adapters;
  - fixed token lengths;
  - sign tests treat cells as independent.

## How to reproduce or extend
See `README.md`. In short, from the repo root:
```bash
scripts/run_preset.sh analysis lab/results/final_20261208T034456Z   # no GPU: rebuild aggregate/, figures, findings.md
scripts/run_preset.sh prereg lab/results/final_20261208T034456Z     # no GPU: recompute the Phase 13 pre-registration and compare
python notebook_src/build_nb.py lora_cache.ipynb                     # regenerate the notebook from its parts
```

## Reproducibility changes (9 Dec)
- `~/lora_cache_lab` moved to `lab/` in the repo, and `~/pptx_tools` was replaced by `deck/` (package.json with pptxgenjs only, plus the vendored `apply_theme.js`).
- Adapter manifests store paths relative to `lab/adapters/`. Rebuilt S and L adapters have the same SHA-256 as the originals.
- `backup_dir` is no longer an experiment key. The backup is opt-in through `LORA_CACHE_BACKUP_DIR`.
- New `prereg` preset (notebook section 8.5) replaces the ad hoc scripts that wrote `struct_prereg.json`. On this run it reproduces every tuning value, rule and prediction (`struct_prereg_check.json`, `matches: true`). Phases 13 and 14 refuse to start without the file.
- New `quarantine_replay()` helper and `slow_loads.csv`. **Finding to discuss:** 69 of 1,528 kept replays have at least one load over 100 ms, across every policy (LRU 11, Look100+admission 9, Oracle+admission 8, ...), and the two longest kept loads, 423 ms and 268 ms, are in non-LRU replays. The 3 quarantined Phase 8 LRU replays were chosen by judgment, not by a written rule, and the logged reason ("hit only LRU") does not hold across the run. The quarantine makes the lookahead gain smaller, not larger, because it removed slow LRU loads. The report should say this.
- `scripts/run_preset.sh` replaces the inline supervisor loop. Executed notebooks are in `<run>/executed/`.
- `config.json` `run.presets_run` has `analysis` entries at 15:38 to 15:43 UTC on 9 Dec that came from helper scripts loading the notebook, not from real analysis runs.
