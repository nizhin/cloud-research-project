# LoRA adapter caching: implementation plan
**CSCI 5144 Cloud Computing, Fall 2026.** Quenton Ni, Theo Nguyen, Sudeep Srisailapu, Tien Cao

The final, runnable notebook for the project is `lora_cache.ipynb`, built from `notebook_src/`. This file is its plan, written
before the runs; `README.md` is the reproduction guide and `docs/status.md` records what changed during the runs.
Each section below describes what that notebook's code cells must do, what to take from **`archive/lora_cache_milestone3.ipynb`**
(m3, the notebook that produced the midterm numbers) and what to improve, and the **checks that tell us a section is done**.
Each Part maps to a part of the notebook with the same name.

**m3 is a reference, not code to copy.** Reuse its logic where it was right (the residency probe, the replay loop, the
cost rule, the validity checks) and rewrite whatever was written for Colab, for 8 fixed adapters or for a single slot count.
Each Part lists the improvements it should make.

**Everything runs locally** on this PC (RTX 5060 Ti 16 GB, Ryzen 7 7700X, 31 GB RAM) in WSL2 Ubuntu 26.04.1. Colab is only
a fallback if Step 0 shows that vLLM 0.32 cannot use this GPU.

## The question, sharpened after the midterm
**Research question (proposal §2).** Under what workload conditions does predictive LoRA adapter caching beat vLLM's
reactive LRU caching, and when do prediction errors and prefetch overhead outweigh the benefit?

**Midterm feedback:** we were not measuring anything substantive. The midterm data shows why. With 8 tiny adapters (2.2 MB) and
a slow eager engine, a miss costs ≈ 7 ms against ≈ 130 ms mean TTFT. Even a perfect prefetcher could save about
0.3 misses/request × 7 ms ≈ **2 ms**, while run-to-run noise is 5–10 ms. No policy comparison can show anything in that regime.

**So the main independent variables become the ones that make a miss expensive:**
* **adapter size** (rank × target modules): 2 MB → ~37 MB → ~148 MB
* **library size** (number of adapters): 8 → 32 → 64, with GPU slots at a fixed fraction of the library

The project's headline result is a **regime map**: for each (adapter size, library size), how much headroom a perfect predictor has
over LRU, how much of it real predictors capture, and how that changes with workload. The midterm findings become the
"small adapters, small library" corner of that map instead of the whole project.

| # | Question | Answered by |
|---|---|---|
| RQ0 | At what miss cost and library size does predictive prefetching start to pay off? | Phase 1 miss-cost sweep, Phase 2 regime map (Part 8) |
| RQ1 (proposal) | How do arrival patterns, popularity skew and temporal locality affect predictive caching? | Phase 3 scenarios in the chosen regime; Phase 5 multi-level factor sweeps |
| RQ2 (proposal) | How quickly do predictors adapt when the hot set changes? | Phase 3 drift scenarios, drift-recovery time (Part 9.5) |
| RQ3 (proposal) | Can cost-aware admission cut wasted transfers and regressions on unpredictable workloads? | `+admission` vs `+R1`, wasted MB, induced loads (Part 9.4) |

This stays inside the proposal: it said "**initially** eight LoRA adapters with equal ranks" and lists cache capacity as a factor.
Within any one configuration, all adapters still have equal rank.

---
## 0. Where we start from

### What carries over unchanged
| Item | Value | Source |
|---|---|---|
| Base model | Qwen/Qwen2.5-1.5B-Instruct, revision pinned to a commit hash | m3 §5.5 |
| Engine | vLLM **0.32.0**, in-process `LLMEngine`, eager mode, bf16, `async_scheduling=False`, `max_num_seqs=16` | m3 §5.1, §5.3 |
| Adapters | Synthetic, untrained, non-zero PEFT adapters; all held in CPU memory (`max_cpu_loras` = library size), so no disk loads | m3 §5.5 |
| Eviction | vLLM's own LRU picks every victim; prefetch through the public `engine.add_lora()` between steps | m3 §3.1, §5.2 |
| Requests | 64 prompt tokens, 16 output tokens, EOS ignored, prefix caching off | m3 §5.5 |
| Load levels | Fractions (0.35 / 0.7 / 1.0) of the **measured capacity knee** for each configuration | m3 §6.1 |

### What changes
| Item | Midterm | Final |
|---|---|---|
| Adapter size | r8 on `q_proj`/`v_proj` only (2.2 MB) | Three size classes (Part 2.1) |
| Library size | 8 adapters | 8, 32, 64 |
| GPU slots | 2 or 4 | 25% of the library (2, 8, 16); 12.5% in Phase 5 |
| Trace length | 45 s | **60 s** |
| Headline metric | mean / p95 TTFT | Oracle headroom vs noise floor, **capacity at a TTFT SLO**, load delay; TTFT with error bars |
| Noise floor | none (1 seed) | A/A repeat in **every** configuration, 3 seeds everywhere |
| Hardware | Colab L4 | **Local RTX 5060 Ti in WSL2**; every run on this one machine |

### What the midterm run taught us
1. **Loads are synchronous.** In vLLM 0.32 an activation runs on the engine thread and stalls every request in flight, so a correct
   prefetch under load mostly *moves* the cost earlier. Prefetching is only free when the engine is idle.
2. **Naive EWMA prefetching is harmful** (2–6× more demand loads, 4–8× more load delay than LRU). Rule R1 (never evict an adapter
   in use) removes almost all of that harm.
3. **The cost-aware admission rule rejects almost every prefetch at moderate load** with 2 MB adapters, so `EWMA+admission` ≈ LRU there.
   With expensive misses the rule's arithmetic changes (Part 4), so this must be re-tested, not assumed.
4. **Run-to-run noise is ±5–10 ms in mean TTFT and ±25 ms in p95** with one seed. Claims need seeds and a measured noise floor.

### Gaps against the proposal that `lora_cache.ipynb` must still close
| Proposal item | Midterm status | Plan |
|---|---|---|
| §4.3 Transition (Markov) predictor | Not implemented | Part 3.3 |
| §4.3 Online logistic regression | Not implemented | Part 3.4 |
| §4.3 Frequency-based baseline | Not implemented | Part 3.5 |
| §4.5 Time to recover after drift | Only a before/after count | Part 9.5 |
| §4.5 Multiple seeds, uncertainty (week 7) | 1 seed | 3 seeds in every headline cell + A/A noise floor per configuration |
| Reproducibility | The run behind the slides is not in the repo | Results saved after every replay; bundle committed (Part 10.3) |

---
## Step 0: Local environment setup and check (do this first, ≈ 2 h)
vLLM does not run on native Windows, so everything runs inside WSL2.

### 0.1 Install
1. Admin PowerShell: `wsl --list --online`, then `wsl --install -d Ubuntu-26.04` (or the name the list shows), reboot, and
   create the Linux user. If virtualization is reported missing, enable **SVM Mode** in the BIOS.
2. Create `%UserProfile%\.wslconfig`, then `wsl --shutdown`:
   ```ini
   [wsl2]
   memory=24GB
   swap=8GB
   ```
   WSL2 defaults to half the RAM (≈ 15.6 GB); 64 class-`L` adapters (9.5 GB) in vLLM's CPU cache plus the engine need more.
3. In Ubuntu: `nvidia-smi` must show the RTX 5060 Ti. **Never install a Linux NVIDIA driver**; the Windows driver provides CUDA.
4. `sudo apt install -y git tmux build-essential` (Triton compiles the LoRA kernels with the C compiler on first use).
5. **Keep the repo and the adapter cache on the Linux filesystem** (`~/work/...`), not under `/mnt/c`: file access across the
   Windows boundary is many times slower. Open the folder in VS Code with the WSL extension.
6. Python environment, kept outside the notebook (m3 installed vLLM from inside the notebook; locally we install once):
   ```bash
   curl -LsSf https://astral.sh/uv/install.sh | sh
   uv venv --python 3.12 .venv && source .venv/bin/activate
   uv pip install vllm==0.32.0 scikit-learn ipykernel pandas matplotlib papermill
   ```
   Pin the final environment in `requirements.lock` (`uv pip freeze`).

### 0.2 Go / no-go checks
| Check | Pass when | If it fails |
|---|---|---|
| Blackwell support | `torch.cuda.get_device_capability()` is `(12, 0)` with no "sm_120 not supported" warning; a LoRA-enabled engine starts and generates | Try the vLLM 0.32 wheel built for a newer CUDA; else fall back to Colab Pro (high-RAM) for everything |
| Host memory | An engine with `max_cpu_loras=64` and 64 class-`L` adapters registered starts without swapping (`free -g`) | Raise `memory=` in `.wslconfig` to 26 GB |
| Single-miss diagnostic (m3 §5.6) | Runs for each adapter class; load cost rises with class | Debug before going further |

### 0.3 Pinned memory decision
vLLM detects WSL and turns off pinned host memory (look for the `pin_memory=False` log line). Unpinned host→GPU copies can be
slower, and adapter load cost is the variable this project studies, so measure it rather than guess:
1. Time host→GPU copies of 2, 37 and 148 MB tensors, pageable vs pinned (10 repeats each).
2. Check that pinning 9.5 GB works under WSL (NVIDIA documents a limit on pinned memory in WSL).
3. Decide:
   * Pinned and pageable within ≈ 10% → keep vLLM's default (unpinned) and note it in the limitations.
   * Pinned clearly faster **and** 9.5 GB pins → override vLLM's pin-memory check at the top of the notebook so the CPU LoRA
     cache is pinned, as it would be on a Linux server. Confirm with the single-miss diagnostic that load cost drops.
   * Pinned clearly faster but 9.5 GB does not pin → keep unpinned; report the measured copy-speed gap as a limitation
     (our load costs are an upper bound on a native Linux server's).

Whichever is chosen applies to **every** run. Record it with the copy timings in `config.json`.

### 0.4 Running long jobs on this PC
* Windows: never sleep when plugged in; pause Windows Update during runs; close other GPU apps (the GPU also drives the display).
* Run headless inside WSL so closing VS Code does not kill the kernel:
  `tmux new -s lora`, then `scripts/run_preset.sh phase2 lab/results/final_<UTC>`.

---
## Notebook layout
| Part | Contents | m3 reference, and what to improve |
|---|---|---|
| 1 | Setup: workspace, persistence, environment check, config, presets | m3 Part 1; drop Colab paths and in-notebook install; papermill parameters |
| 2 | Adapter library builder (size × count) and workloads (generator for N adapters, Azure trace) | Generator from m3 Part 2; builder generalised to any rank and module set |
| 3 | Predictors: EWMA, Markov, logistic regression, oracle; frequency retention baseline | EWMA and oracle from m3 Part 3; vectorise over N adapters |
| 4 | Execution rules: naive, R1, admission (per-configuration load cost), idle-only | m3 Part 3; cost from the configuration's calibration |
| 5 | Simulator: screen policies per regime; choose GPU policies | m3 Part 4; parameterised by configuration |
| 6 | GPU harness: probe, engine wrapper, replay loop, single-miss diagnostic | m3 Part 5; configuration-aware engine, prediction logging |
| 7 | Calibration per configuration: knee, step time, load cost | m3 §6.1; warm-up probe |
| 8 | Experiment phases and runner | m3 §6.2 runner; new phases |
| 9 | Analysis: validity, noise floor, regime map, SLO capacity, paired stats, drift recovery | m3 Part 7 checks and paired stats; new analyses |
| 10 | Findings, report and slides, export | m3 §7.11 and Part 8 |

**Rule for every part:** done only when its checks pass in a clean *Run all*.

---
# Part 1: Setup
### 1.1 Workspace and resume
* As in m3 §1.1, but local paths: `LAB = <repo>/lab` (until 9 Dec 2026 it was `~/lora_cache_lab`), `RUN_DIR = LAB/results/final_<UTC timestamp>/`,
  `RESUME_RUN_DIR` at the top of the first cell. Remove the `/content` and `google.colab` branches.
* Mark the first cell as the papermill `parameters` cell (`PLAN_PRESET`, `RESUME_RUN_DIR`, `TARGET_OVERRIDE`).
* Record the notebook's git commit (or a hash of the file) in `config.json`.

### 1.2 Checkpoints and recovery
Anything that costs time to produce is saved as soon as it exists, so a crash, an out-of-memory kill, a hung engine or a reboot
costs at most the replay in progress. `RUN_DIR` lives on the WSL filesystem and is git-ignored except the final bundle (Part 10.3).

**What is checkpointed, and when**
| Stage | Saved to | When | On resume |
|---|---|---|---|
| Configuration and environment | `config.json`, `environment.json` | Run start | Compared with the current ones (see below) |
| Adapter library | `LAB/adapters/<class>/` + `manifest.json` (size, SHA-256) | After each adapter is written | Adapters with a matching size and hash are skipped |
| Experiment plan | `plan.json`: every replay with a deterministic id `phase/config/scenario/seed/policy/repeat` and a seeded shuffle order | Before the first replay of a phase | Reloaded, never regenerated, so the order and traces stay the same |
| Diagnostic and calibration | `calibration/<config>.json` | After each configuration is calibrated | Reused; never recalibrated after a crash |
| Tuned settings | `tuning.json` (Markov β and decay, LogReg settings, admission margin and budget), `policies.json` (GPU policy selection and reasons) | When fixed in the simulator | Reused, so a resume cannot re-tune differently |
| Each replay | `replays/<replay id>/` (requests, decisions, activations, predictions, summary), then a `DONE` marker | After the replay finishes | Folders with `DONE` are skipped; folders without one are deleted and the replay is rerun from the start |
| Target-regime choice | `config.json` (`target_regime`, and the numbers behind it) | End of Phase 2 | Reused unless `TARGET_OVERRIDE` is set |
| Progress | `progress.json` + `progress.txt` (done / failed / remaining, ETA, last error) | After every replay | Read by a person in the morning |

**Rules that make resuming safe**
* **Atomic writes:** write `<file>.tmp`, then `os.replace`, so a crash never leaves a half-written file. Aggregate CSVs are
  rebuilt from `replays/` and never edited in place.
* **A replay is never resumed half-way** (the engine state cannot be restored); a partial replay is discarded and rerun.
* **Warm-up after every engine start:** one throw-away replay before measuring (Part 7), also after a crash restart, so the
  first measured replay after recovery is not slower than the rest.
* **Same setup or refuse:** on resume, stop with a clear message if the vLLM version, GPU, pinned-memory decision, model revision or
  any experiment key differs from `config.json`. Keys that are safe to change (e.g. `TARGET_OVERRIDE`) are listed explicitly.
* **One failed replay does not stop the night:** catch the exception, save the traceback in `replays/<id>/error.txt`, restart the
  engine, retry once, then mark it `failed` and continue. Failed replays are listed in `progress.txt` and rerun on the next resume.
* **Hung engine watchdog:** a background thread ends the process (`os._exit`) if a replay runs longer than 3 × its trace
  duration, so the supervisor below restarts it instead of the night stalling.
* **Supervisor:** the overnight command restarts the notebook after any crash, resuming the same `RUN_DIR`, up to 5 times:
  `scripts/run_preset.sh PHASE RUN_DIR` (each attempt's executed notebook goes to `RUN_DIR/executed/`).
* **Off-WSL backup:** after every 10 replays and at the end of each phase, `rsync` `RUN_DIR` (no adapter weights) to
  `$LORA_CACHE_BACKUP_DIR` (a folder under `/mnt/c` in the reported run), so a broken WSL install loses nothing. Finished runs
  are committed to git, except `aggregate/`.
* **Phase checkpoints:** at the end of each phase, write `phase<N>_complete.json` (replay counts, validity table result) and commit
  the notebook if it changed. Analysis (Part 9) only reads saved files, so it can run at any time, even mid-phase.

**Checks:** each of these must pass on the `smoke` preset before the first overnight run:
1. Kill the kernel mid-replay; rerun with `RESUME_RUN_DIR`. Completed replays are skipped, the partial one is rerun, and the aggregate CSVs match an uninterrupted run's replay ids.
2. Force an exception in one replay: it is retried, then marked failed, and the run continues.
3. Make one replay hang: the watchdog ends the process and the supervisor resumes.
4. Change one experiment key and resume: the notebook refuses with a message naming the key.

### 1.3 Environment check (replaces m3's install cell)
* Do not install anything from the notebook. Check that the installed `vllm` is exactly 0.32.0 (the residency probe is only verified
  against this version) and that `scikit-learn` imports; stop with a clear message otherwise.
* Write `environment.json`: m3's fields plus WSL kernel version, `.wslconfig` memory, pinned-memory decision and copy timings (Step 0.3).

### 1.4 Configuration and presets
* Start from m3's `CONFIG` (§1.4), then:
  * `duration_s = 60`
  * `adapter_classes` (Part 2.1), `library_sizes = [8, 32, 64]`, `slot_fraction = 0.25`
  * new keys for `markov_*`, `logreg_*`, `freq_*`, `aa_repeats`, `recovery_*`, `slo_*`, `pin_memory`
* A **configuration** = (adapter class, library size, slots, engine mode). Each needs its own engine and its own calibration.
* Presets: `smoke` (one small configuration, one scenario, 1 seed, ≈ 15 min), `phase1` … `phase5` (Part 8).

**Checks:** `config.json` written; on resume, a warning lists any key that differs from the saved run.

### 1.5 Calibration bookkeeping
* m3 §1.5 (`calib()`, `level_rate()`, `service_s()`), keyed by **configuration** instead of slot count.

---
# Part 2: Adapters and workloads
### 2.1 Adapter library builder
m3's `make_synthetic_adapters` only knows `q_proj`/`v_proj` and rebuilds 8 adapters inside every run folder. Rewrite it to take
**rank**, **target modules** and **count**, and to build into a shared cache. Shapes for Qwen2.5-1.5B (28 layers, hidden 1536,
intermediate 8960, 12 query heads, 2 KV heads, head dim 128):

| Class | Rank | Target modules | Size per adapter (fp16) |
|---|---|---|---|
| `S` (midterm) | 8 | `q_proj`, `v_proj` | ≈ 2.2 MB |
| `M` | 16 | all 7 linear (`q,k,v,o,gate,up,down`) | ≈ 37 MB |
| `L` | 64 | all 7 linear | ≈ 148 MB |

* Size = rank × Σ(in + out) over target modules × 28 layers × 2 bytes; the builder prints the measured file size and checks it
  against this formula.
* Weights stay synthetic (non-zero, seeded per adapter id): the cache's cost depends on shape, not on what the adapter learned.
  **Optional credibility check:** load 1–2 real public Qwen2.5-1.5B adapters from Hugging Face and show their load cost matches the
  synthetic adapter of the same shape.
* **Build 64 adapters per class once** into `LAB/adapters/<class>/` (outside `RUN_DIR`, ≈ 12 GB in total), skip any that already
  exist with the right size, and let a library of N use adapters 0 … N−1. Adapter weights are then identical across library sizes.
* Engine settings per configuration: `max_lora_rank` = the class's rank, `max_cpu_loras` = library size, `max_loras` = slots.
  vLLM sizes every GPU slot for the largest rank and all LoRA-capable layers, so slot memory follows the configuration, not the adapter.

**Checks:** file sizes match the formula; all adapters register in the CPU cache; a forced miss evicts the expected adapter.

### 2.2 Synthetic generator for N adapters
* m3 §2.1 (`arrival_times`, `make_synthetic_trace`) with `n_adapters` taken from the configuration and `duration_s = 60`.
* Scenarios (same as the midterm): `uniform_steady`, `skewed_steady` (Zipf 1.2), `skewed_bursty` (on/off, 4× in bursts),
  `skewed_local` (Zipf 0.6, repeat prob 0.5), `drift_abrupt`, `drift_gradual`, `azure_2021`.
* Add drift `severity` (0–1) and a `cycle` option (next adapter = previous + 1 with probability p; positive control for Markov).
* With 64 adapters a 60 s trace holds ≈ 170 requests at moderate load, so most adapters are rare. That is realistic (long-tailed
  tenant popularity) and is exactly the regime where LRU struggles.

### 2.3 Azure Functions 2021 trace
* m3 §2.3, mapping the window's top-N functions to N adapters. For N = 64, fewer 3-minute windows have 64 functions with
  ≥ 3 requests each: check the candidate count; if too few, relax the per-function minimum or run `azure_2021` only for N ≤ 32, and say which.

### 2.4 One function for every trace
* m3's `trace_for(scenario, seed_index, rate)`, keyed also by library size, so the simulator, GPU and validation see identical requests.

**Checks:** one trace figure per scenario per library size; a table of request count and top-adapter share per scenario.

---
# Part 3: Predictors
All share m3's interface (§3.4): `reset(trace)`, `observe(a, t)`, `close_tick(t)` every 0.25 s, `rates()` and `probs()`
(P(requested within H = 2 s)). **No predictor except the oracle may use information after `t`.**
Improvement over m3: keep per-adapter state in NumPy arrays of length N, not dicts, so every predictor stays fast at 64 adapters.

### 3.1 EWMA
Per-adapter rate `λ ← α · (requests in last tick / tick_s) + (1 − α) · λ`, α = 0.1 per tick; `P = 1 − exp(−λ·H)`.
Use this per-tick formula in the report (the midterm slide showed a per-request update).

### 3.2 Oracle
Reads the real next H seconds. The upper bound for any predictor under the same execution rule, and the basis of the regime map.

### 3.3 Transition (Markov) predictor (new, proposal §4.3)
* Decayed counts `C[i, j]` of "request for `j` right after `i`", additive smoothing β, same decay as EWMA so it forgets after drift.
* `q = P(· | last adapter)`, `π` = EWMA popularity share, `N = max(1, λ_total · H)`;
  `P(j within H) ≈ 1 − (1 − q_j)(1 − π_j)^(N − 1)`.
* With 64 adapters the matrix is 64 × 64 and mostly empty: smoothing matters. Tune β and decay on **held-out seeds** in the simulator.

**Checks:** predicts `prev + 1` with P > 0.8 on a `cycle = 0.9` trace; matches EWMA on uniform traffic; hand-computed 3-adapter test.

### 3.4 Online logistic regression (new, proposal §4.3)
* Rows = (adapter, tick); label = requested in (t, t + H]. Features (proposal's list): EWMA rate, change in rate, time since last
  request (capped), Markov transition probability; plus current residency. No adapter one-hot (with 64 mostly rare adapters it would not generalise).
* `SGDClassifier(loss='log_loss')` with `partial_fit`; rows train only once matured (after t + H); EWMA fallback until `min_rows`.
* Per tick it scores every adapter: 64 rows per 0.25 s. Vectorise with NumPy; must stay well under the tick.

**Checks:** leakage test (predictions at t identical whether the trace is truncated at t or not); log-loss below EWMA on held-out
seeds; per-tick time logged.

### 3.5 Frequency-based retention baseline (new, proposal §4.3)
`Freq-retain`: no prefetches; each tick it touches the most frequently requested resident adapters (slow-decay counts), so
vLLM's LRU evicts the least *frequently* used one. Separates "prediction" from "keeping popular adapters".

### 3.6 Registry and unit checks
`PREDICTORS = {'EWMA', 'Markov', 'LogReg', 'Oracle'}`; `Freq-retain` standalone. Keep m3 §3.3's checks; add one block per new predictor.

**Note for the report:** R1, admission and Freq-retain steer the victim with touches. vLLM still performs the eviction, but the
policy chooses the victim. The proposal says vLLM "retains its LRU eviction policy"; state this nuance explicitly.

---
# Part 4: Execution rules and cost-aware admission
As in m3 §3.1–3.2: a **policy = predictor + rule**.

| Rule | Prefetch candidate *c* (top-k non-resident) when… |
|---|---|
| `naive` | always (LRU may evict an adapter in use) |
| `+R1` | some resident adapter has no queued or running request; older protected adapters are touched first |
| `+admission` | R1, plus `(n+1)(P_c − P_v) − n ≥ margin` in units of one load, plus ≤ 2 speculative loads/s |
| `+idle` | R1, and only when nothing is in flight (Phase 5) |

* The cost rule must use the **measured load cost of the current configuration** (Part 7), since load cost now differs 1–2 orders
  of magnitude between classes. m3 used one global activation cost.
* With expensive loads, re-check the rule's assumptions: a load may span more of a step, and the requester's saved wait grows.
  If GPU results contradict the rule in large-adapter regimes, report that as a finding.
* Admission margin and budget: tune in the simulator on held-out seeds, fix before GPU runs, record why.

**Checks:** m3's hand-computed cost-rule cases pass; new cases for per-configuration load cost and `+idle`.

---
# Part 5: Queue-aware simulator (screening)
* m3 Part 4 (`simulate`, `sim_grid`, `add_deltas`), with load cost and service time from each configuration's calibration.
* Before the GPU: run **all** predictors × rules across all 9 (class × library) configurations and ≥ 10 seeds to predict where
  headroom exists; this shapes the Phase 2 priorities.
* **GPU policy selection** (fixed before seeing GPU numbers): LRU, Freq-retain, EWMA+R1, EWMA+admission, the best learned
  predictor + its best rule, Oracle+admission. Naive EWMA only in Phase 2's smallest configuration (to reproduce the midterm harm).
* After the GPU: re-simulate every GPU cell; scatter sim vs GPU (m3 §7.9).

**Checks:** < 5 min on CPU; selected GPU policies written to `config.json` with reasons.

---
# Part 6: GPU harness
Keep the behaviour of m3 Part 5: `ResidencyProbe`, `ServingLab`, `replay()`, `summarize_run()`, single-miss diagnostic.

Improvements:
* `ServingLab(config)` takes the configuration (class, library size, slots, engine mode) and loads the matching adapters from the
  shared cache (Part 2.1).
* Apply the pinned-memory decision (Step 0.3) before the first engine starts.
* Pass **residency** and **last adapter** to predictors that use them.
* Log per-tick `decide()` time; save each tick's predicted P for every adapter (for Part 9.6).
* Engine restart between configurations; check GPU memory is released (m3 §5.3 `shutdown()`).

**Checks:** forced-eviction diagnostic passes for every configuration; zero CPU/disk reloads; GPU never above `max_loras`.

---
# Part 7: Calibration (per configuration)
As in m3 §6.1: unloaded TTFT, uniform-popularity rate probe under LRU, knee = highest rate with median TTFT ≤ 2 × unloaded.
* Fix from the midterm: **one throw-away probe** before the measured ones (the first probe absorbed warm-up: p95 3.4 s).
* Record per configuration: knee, step time, **load cost** (paired diagnostic) and **load ÷ step** ratio.
* Calibrations are saved and reused: a later phase in the same configuration restarts the engine but does not recalibrate.

**Checks:** knee inside the probed range; activation cost rises with adapter class as expected.

---
# Part 8: Experiment phases
Each replay = 60 s trace + ≈ 5 s overhead ≈ **65 s**. Each new configuration adds ≈ 5–6 min (engine start, diagnostic, calibration).
Every policy in a cell replays the **identical** trace, in shuffled order. 9 configurations = 3 classes × 3 library sizes.
Running locally removes Colab's session limits, so nothing below is cut: the full plan runs over two nights.

### Phase 1: Miss cost (gate, ≈ 45 min, attended)
* Single-miss diagnostic (20 paired trials) for each adapter class × eager mode (CUDA graphs in Phase 5).
* Output: load cost, step time, load ÷ step, and the **oracle headroom estimate** = (LRU misses per request) × (load cost),
  compared with the midterm noise estimate (±5–10 ms mean TTFT; Phase 2's A/A runs replace it with a measured floor).
* **Gate (a human decision):** if even class `L` gives headroom below the noise, add rank 128 (≈ 296 MB per adapter, so
  library ≤ 32 to fit host memory) or slot fraction 12.5% before Phase 2.

### Phase 2: Regime map (night 1, ≈ 4.75 h)
| Configurations | Scenarios | Seeds | Policies | Replays |
|---|---|---|---|---|
| 9 (3 classes × 3 library sizes) | skewed_steady, skewed_bursty | 3 | LRU, LRU repeat (A/A), EWMA+admission, Oracle+admission | 216 |
| | | | **Total** | **216 replays ≈ 3.9 h + 9 calibrations ≈ 50 min** |

The A/A repeat now runs in **every** configuration, so each cell is judged against its own noise floor (noise can grow with
library size and adapter class, since both add misses).

Output: heatmaps of oracle headroom and EWMA+admission gain over (class × library), with the noise floor marked.
**Choose the "target regime" automatically**, with a rule fixed before Phase 2 starts: the configuration with the largest
median oracle gain in load delay whose gain exceeds **that configuration's** A/A 95th percentile; ties go to the smaller library
(faster replays). The runner writes the choice to `config.json`. Review it in the morning before night 2; set `TARGET_OVERRIDE`
if it looks wrong.

### Phase 3: Policy and workload comparison in the target regime (night 2, ≈ 2.3 h)
| Configuration | Scenarios | Seeds | Policies | Replays |
|---|---|---|---|---|
| target regime | all 7 (covers skew, bursts, locality, abrupt + gradual drift, real trace) | 3 | 6 GPU policies (Part 5) | 126 |
| | | | **Total** | **≈ 2.3 h** (calibration reused from Phase 2) |

This is where the proposal's predictors (EWMA, Markov, logistic regression), the frequency baseline and the cost-aware admission are
compared, and where RQ1–RQ3 are answered.

### Phase 4: Capacity at an SLO (night 2, ≈ 1 h)
* In the target regime and in the midterm-like regime (class `S`, library 8) for contrast: rate probe per policy
  (6 rates × 4 policies: LRU, best learned+admission, EWMA+R1, Oracle+admission × 2 regimes = 48 replays, 1 seed).
* SLO: p95 TTFT ≤ 2 × unloaded TTFT of that configuration. Output: highest sustainable rate per policy and % gain over LRU.

### Phase 5: Factor sweeps and ablations in the target regime (night 2, ≈ 3.5 h)
* Multi-level one-factor sweeps (burst 1/2/4/8, skew 0/0.6/1.2/1.8, locality 0/0.3/0.6, drift severity 0/0.5/1,
  `cycle` 0/0.5/0.9): ≈ 15 settings × 2 seeds × 4 policies ≈ 2.2 h. Answers RQ1 as curves instead of single points.
* Slot fraction 12.5% vs 25% (one extra configuration), `+idle` rule, CUDA-graphs engine mode if it starts: ≈ 1.3 h.
* Runs after Phases 3–4 in the same headless job; if it is still running in the morning, it resumes the next night.

### Schedule (report due Mon 14 Dec)
| Date | Day | Night (GPU, unattended) |
|---|---|---|
| Mon 7 Dec | Step 0: WSL setup, go/no-go, pinned-memory decision; start Parts 1–2 | – |
| Tue 8 Dec | Parts 3.1–3.2, 4–7; `smoke` passes; evening: Phase 1 and its gate (attended, ≈ 1.5 h) | **Phase 2** (≈ 4.75 h) |
| Wed 9 Dec | Review target regime and validity; Markov, LogReg, Freq-retain; simulator screening and GPU policy selection; analysis code on Phase 2 data | – |
| Thu 10 Dec | Finish anything left from Wednesday; `smoke` again with all predictors | **Phases 3 → 4 → 5** (≈ 6.8 h) |
| Fri 11 Dec | Validity table, analysis, all figures | Buffer: reruns or unfinished Phase 5 |
| Sat 12 – Sun 13 Dec | Report and slides; export bundle | – |
| Mon 14 Dec | Submit | – |

**Critical path:** `smoke` must pass by Tuesday evening. Every day it slips pushes Phase 2 and eats Friday's buffer night.
If it slips past Thursday, Phase 5 is the part to give up, not seeds or A/A runs.

The runner checkpoints everything (Part 1.2), so a crash or a run that outlasts the night costs at most one replay. The
supervisor loop restarts the notebook automatically; anything still unfinished in the morning resumes with the same command.
m3 §6.2 rewrote one result file after every replay; the final runner saves one folder per replay instead, plus the safeguards in Part 1.2.

**Checks:** after each phase, the validity table (Part 9.1) passes on everything run so far.

---
# Part 9: Analysis
### 9.1 Validity checks (m3 §7.1, read before any latency)
Every request completed with exactly 16 tokens; zero CPU/disk reloads; GPU never above `max_loras`; LRU made zero prefetches;
every prefetch classified useful or wasted; identical traces across policies in each cell; every cell has an LRU baseline.

### 9.2 Noise floor
From the A/A runs: distribution of |Δ| between repeated LRU replays, per metric and **per configuration**.
**Decision rule:** a policy beats or loses to LRU in a cell only if the mean paired Δ across seeds exceeds that configuration's
A/A 95th percentile **and** its 95% CI excludes 0. Otherwise: "no detectable difference".

### 9.3 Regime map (RQ0)
Heatmaps over (adapter class × library size): oracle headroom in load delay and mean TTFT; share captured by EWMA+admission;
load ÷ step ratio annotated in each cell; cells below the noise floor greyed out.

### 9.4 Metrics (proposal §4.5 plus the new headline)
| Metric | Definition | Role |
|---|---|---|
| Capacity at SLO | highest rate with p95 TTFT ≤ 2 × unloaded | headline |
| Load delay per request | Σ(activation ms × requests in flight) ÷ requests | headline |
| Demand loads / 100 requests | activations inside a step (miss rate) | headline |
| Mean, p95 TTFT | from scheduled arrival, with seeds' CI and the noise band; p99 shown as indicative (≈ 170 requests/trace) | primary |
| Useful prefetch rate | prefetches used before eviction ÷ prefetches | proposal |
| Wasted transfer MB | bytes of prefetches never used | proposal |
| Prefetch-induced loads | demand load within H of a prefetch evicting that adapter | proposal |
| Evictions, hit at arrival, end-to-end latency | totals / rates | secondary |

### 9.5 Drift recovery time (RQ2)
Trailing 5 s window of demand loads per request after the drift. Recovery = first time it falls back within 20% of the policy's
pre-drift level (10 s before the drift) and stays for 5 s; "did not recover" otherwise. Per policy with seeds' CI, plus the
cumulative-demand-loads figure (m3 §7.8).

### 9.6 Prediction quality
Brier score, log-loss and top-k precision of each predictor's `P(requested within H)`. Explains *why* a predictor helps or not.

### 9.7 Paired comparisons and simulator check
m3 §7.3 (paired Δ vs LRU, t-intervals across seeds, pooled sign tests) and §7.9 (simulator vs GPU).

### 9.8 Figures (each with a one-line takeaway in its title or caption)
| Fig | Shows | Answers |
|---|---|---|
| F1 | Load cost and load ÷ step per adapter class (Phase 1) | Why the midterm saw little |
| F2 | Regime map: oracle headroom and captured gain over class × library | RQ0 (headline) |
| F3 | Capacity at SLO per policy: target regime vs midterm-like regime | RQ0, cloud cost |
| F4 | Target regime: demand loads (hatched = induced) and load delay per policy × scenario | RQ1, RQ3 |
| F5 | Target regime: mean / p95 TTFT with seed error bars and the noise band | RQ1 |
| F6 | Prefetch accounting: useful vs wasted MB; admission rejection reasons | RQ3 |
| F7 | Drift: cumulative demand loads + recovery-time table | RQ2 |
| F8 | Prediction quality per predictor | Why predictors differ |
| F9 | Simulator vs GPU | How far to trust the screening |
| F10 | Factor sweeps: gain over LRU vs burstiness, skew, locality, drift severity, `cycle` (Phase 5) | RQ1 |

---
# Part 10: Findings, report and presentation
### 10.1 Auto-written findings
m3 §7.11, using the noise-floor decision rule so no sentence claims a difference smaller than the noise.

### 10.2 Report and final slides
* Open with the regime map: "below X ms per load prefetching is pointless; above it, prediction raises SLO capacity by Y%".
* Then the target-regime comparison (predictors, frequency baseline, admission), then drift, then the factor sweeps.
* Midterm-review fixes: describe only predictors actually run; per-tick EWMA formula; define R1, admission, oracle on a slide;
  one-line takeaway under every chart; the bursty TTFT tail is queueing during bursts; correct timeline and typos.
* Limitations: synthetic untrained adapters (shape-matched); fixed 64/16 lengths; Azure functions as adapter stand-ins;
  async scheduling off; one consumer GPU under WSL2 (and the pinned-memory decision from Step 0.3); vLLM 0.32's synchronous loads
  (future work: overlapped prefetch on a separate CUDA stream).

### 10.3 Export and reproducibility
Zip the run folder (config, environment, `requirements.lock`, calibration, traces, CSVs, figures, findings; no adapter weights,
which regenerate from seeds) and commit it with the notebook saved *with outputs from that same run*. README: WSL setup (Step 0),
how to run `smoke`, how to resume, which run folder produced each report figure.

---
# Work order
| Step | Work | Depends on | Done when |
|---|---|---|---|
| 0 | WSL2 setup, go/no-go checks, pinned-memory decision | – | Decision, copy timings and environment in `config.json` |
| 1 | Parts 1, 2.2–2.4, 3.1–3.2, 4, 5, 6, 7, using m3 as reference, with the improvements listed above | 0 | `smoke` runs end to end; the four recovery checks (Part 1.2) pass |
| 2 | Adapter library builder, three classes, shared cache (2.1) | 1 | Size and eviction checks pass |
| 3 | Phase 1 miss-cost sweep and headroom estimate | 2 | F1 drawn; gate decision made |
| 4 | Analysis code: noise floor, regime map, SLO capacity, drift recovery, figures (9) | 1 (test on `smoke`) | All figures render from `smoke` |
| 5 | Phase 2 (night 1) and target-regime choice | 3, 4 | F2 drawn; target regime recorded |
| 6 | Markov predictor (3.3) | 1 | Checks pass |
| 7 | Logistic regression (3.4) | 6 | Leakage and log-loss checks pass |
| 8 | Freq-retain (3.5); per-configuration load cost in admission (4) | 1 | Checks pass |
| 9 | Simulator screening across configurations; GPU policy selection (5) | 3, 7, 8 | Policies and reasons in `config.json` |
| 10 | Phases 3, 4, 5 (night 2) | 5, 9 | Validity table all passed |
| 11 | Findings, report, slides, export (10) | 10 | Every report figure from the final run |

Steps 6–9 are CPU work: do them during day 2 while the GPU is idle, or while Phase 2 runs.

### Risks
| Risk | Mitigation |
|---|---|
| vLLM 0.32 does not support the RTX 5060 Ti (Blackwell) | Step 0.2; fall back to Colab Pro (high-RAM) for every run, never mixing machines |
| WSL disables pinned memory, inflating load cost | Step 0.3: measure, override if pinning works, otherwise report as a limitation |
| 64 large adapters exceed WSL memory | Raise `.wslconfig` memory; cap class `L` at library 32 if it still does not fit |
| Even class `L` shows no headroom above noise | Phase 1 gate: try rank 128 or a 12.5% slot fraction before Phase 2; a confirmed "never pays off under synchronous loads" is still a result |
| A night's runs do not finish | Checkpointed runner (Part 1.2); continue the next night |
| Crash, out-of-memory kill or hung engine overnight | Per-replay checkpoints, retry-once, watchdog and supervisor loop (Part 1.2) |
| Windows sleep or update kills a run | Step 0.4 settings; tmux + papermill inside WSL; resume from checkpoints |
| WSL install breaks | Results backed up to `$LORA_CACHE_BACKUP_DIR` every 10 replays and committed to git; adapters regenerate from seeds |
| Logistic regression too slow at 64 adapters | Vectorise; train once per tick on matured rows |

### Definition of done
- [ ] One notebook; *Run all* reproduces `smoke` without edits
- [ ] Interrupting and resuming any phase gives the same set of completed replays as an uninterrupted run
- [ ] Phases 1–5 complete on this machine, validity table all passed
- [ ] Regime map shows where prediction does and does not pay off, against a per-configuration noise floor
- [ ] EWMA, Markov, logistic regression, oracle and Freq-retain compared in the target regime with 3 seeds
- [ ] Every proposal metric reported, including wasted bytes and drift recovery time
- [ ] Final bundle and notebook-with-outputs committed; each report figure traced to its run folder
