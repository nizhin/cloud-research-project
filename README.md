# LoRA adapter caching: when does predictive prefetching beat LRU?

CSCI 5144 Cloud Computing, Fall 2026: Quenton Ni, Theo Nguyen, Sudeep Srisailapu, Tien Cao.

The whole experiment is one notebook, `lora_cache.ipynb`, run once per preset with papermill. The notebook is built from the
part files in `notebook_src/`. Its plan, written before the runs, is in `docs/plan.md`. The run log, the reasons for Phases 6 to
14 and the open decisions are in `docs/status.md`. `archive/lora_cache_milestone3.ipynb` produced the midterm numbers and was the
reference.

## What is in this repo
| Path | Contents |
|---|---|
| `lora_cache.ipynb` | The experiment: setup, adapters, workloads, predictors, simulator, GPU harness, phases, analysis |
| `notebook_src/` | The notebook's source parts `p01` to `p09`, and `build_nb.py`, which builds the notebook from them |
| `scripts/run_preset.sh` | Runs one preset with papermill and restarts it after a crash |
| `scripts/check_gpu.py`, `engine_test.py`, `pin_test.py` | Optional GPU, engine and pinned-memory checks |
| `lab/results/final_20261208T034456Z/` | The reported run: every replay, calibrations, plans, figures, `findings.md` and the executed notebooks |
| `lab/results/smoke_20261208T025129Z/` | The smoke test and the recovery checks |
| `lab/adapters/<S,M,L>/manifest.json` | Size and SHA-256 of each synthetic adapter. The 12 GB of weights are not in git: they rebuild from seeds, byte-identical |
| `lab/azure/azure_functions_2021_compact.csv.gz` | The Azure Functions 2021 trace, reduced to the columns the notebook reads |
| `lab/pin_memory.json` | The reported machine's pinned-memory measurement. Every run reuses it, so **delete it on a new machine** before `smoke` or `phase1`, and the notebook measures again |
| `deck/` | The results deck `lora_cache_results.pptx` and `build_deck.js`, which builds it |
| `docs/` | `plan.md` (the plan written before the runs) and `status.md` (run log and open decisions) |
| `archive/` | Earlier notebooks: the midterm (`lora_cache_milestone3.ipynb`), milestone 2 and `theo_run.ipynb` |

Each phase's replays are packed in one archive, `replays/<phase>.zip`, with one folder per replay inside. Git leaves out
`lab/results/*/aggregate/`, which the analysis rebuilds from `replays/`, as well as the adapter weights, the raw
Azure download and `deck/node_modules/`.

## 1. Set up the machine (once)
You need an NVIDIA GPU with 16 GB, Linux or WSL2, and about 25 GB of free disk. The reported run used an RTX 5060 Ti 16 GB in
WSL2 Ubuntu 26.04 on Windows, with 31 GB of RAM. vLLM 0.32 does not run on native Windows.

On Windows, set up WSL2 first:
1. In an admin PowerShell: `wsl --install -d Ubuntu-26.04`, reboot, then create the Linux user.
2. Create `%UserProfile%\.wslconfig` with the lines below, then run `wsl --shutdown`.
   ```ini
   [wsl2]
   memory=24GB
   swap=8GB
   ```
3. In Ubuntu, `nvidia-smi` must show the GPU. Do not install a Linux NVIDIA driver: the Windows driver provides CUDA.
4. Keep the repo on the Linux filesystem, for example `~/work/cloud-research-project`, not under `/mnt/c`.
5. Pause Windows Update during overnight runs. An update restart interrupted night 3 of the reported run.

Then, on Linux or WSL2:
```bash
sudo apt install -y git tmux build-essential unrar      # unrar only if lab/azure has no compact trace
git clone <this repo> cloud-research-project && cd cloud-research-project
curl -LsSf https://astral.sh/uv/install.sh | sh
uv venv --python 3.12 .venv && source .venv/bin/activate
uv pip install -r requirements.lock                     # pinned: vllm 0.32.0, torch 2.13, scikit-learn, pandas, papermill
python scripts/check_gpu.py && python scripts/engine_test.py && python scripts/pin_test.py   # optional checks
```
The notebook downloads Qwen/Qwen2.5-1.5B-Instruct from Hugging Face at the revision pinned in the run's `config.json`
(`run.model_revision`, `989aa7980e...`).

## 2. Reproduce the analysis from the committed results (no GPU, about 1 minute)
These presets need no GPU, but they still need the full environment from step 1, because the notebook checks for vLLM
0.32.0. They also need network access to Hugging Face for the model config, unless the model is already cached.
```bash
scripts/run_preset.sh analysis lab/results/final_20261208T034456Z
```
This command rebuilds `aggregate/`, the figures F1 to F16 in `figures/`, every table and `findings.md`, all from the committed
replays. The validity checks must report 76/76. To check the Phase 13 pre-registration, run the following (about 1 minute):
```bash
scripts/run_preset.sh prereg lab/results/final_20261208T034456Z
```
It recomputes the tuning grid and the simulator predictions, leaves `struct_prereg.json` unchanged, and writes
`struct_prereg_check.json`. That file must say `"matches": true`.

## 3. Reproduce the experiment from scratch (GPU, about 30 hours)
Run each preset inside `tmux`, in this order. `phase1` creates a new folder `lab/results/final_<UTC>`. Every later preset resumes
that folder: pass it as the second argument. A crashed preset restarts by itself, up to 5 times, and completed replays are never
rerun. To check progress, run `cat <run folder>/progress.txt`.

```bash
tmux new -s lora
scripts/run_preset.sh smoke                      # optional first: one small configuration end to end, new smoke folder
scripts/run_preset.sh phase1                     # read the GATE line at the end before going on
RUN=$(ls -d lab/results/final_* | tail -1)       # the folder phase1 just created
scripts/run_preset.sh phase2 "$RUN"              # picks the target regime; review run.target_regime in config.json
scripts/run_preset.sh night2 "$RUN"              # phases 3, 4, 5
scripts/run_preset.sh phase6 "$RUN"              # phases 6 to 12 are exploratory, added after seeing results
scripts/run_preset.sh phase7 "$RUN"
scripts/run_preset.sh phase8 "$RUN"
scripts/run_preset.sh phase9 "$RUN"
scripts/run_preset.sh night3 "$RUN"              # phases 10, 11, 12
scripts/run_preset.sh prereg "$RUN"              # no GPU: writes struct_prereg.json before any Phase 13 or 14 replay
scripts/run_preset.sh night4 "$RUN"              # phases 14, 13
scripts/run_preset.sh analysis "$RUN"
```

| Preset | What it runs | Time in the reported run |
|---|---|---|
| `smoke` | S8x2, one drift scenario, every predictor, a 2-rate SLO probe; new smoke folder | 17 min |
| `phase1` | Builds 3 × 64 adapters (12 GB), then the miss-cost diagnostic and calibration of S8x2, M8x2 and L8x2, and the gate | 18 min |
| `phase2` | Regime map: 9 configurations × 2 scenarios × 3 seeds × (LRU, LRU A/A, EWMA+admission, Oracle+admission) | 4.3 h |
| `night2` | `phase3` (target regime, 7 scenarios), `phase4` (capacity at an SLO), `phase5` (factor sweeps and ablations) | 6.3 h |
| `phase6` | Rule-free Markov and EWMA, and the Azure 2021 trace on L32x8 | 1.7 h |
| `phase7` | Better signals: warm-started Markov, and upstream lookahead of 50 and 100 ms | 1.5 h |
| `phase8` | Rate probe at 2, 3, 4 and 6 req/s, one seed | about 1 h |
| `phase9` | Online logistic regression on the Phase 3 cells | 1.3 h |
| `night3` | `phase10` (rate probe seeds 1 and 2), `phase11` (SLO capacity with signals), `phase12` (signals on the 8 other configurations) | about 7 h |
| `prereg` | Simulator only: tunes the structured-workload predictors and records the predictions for Phases 13 and 14 | 1 min |
| `night4` | `phase14` (Phase 7 with a warm GPU cache), `phase13` (structured workloads on 3 configurations) | 5.7 h |
| `sim` / `analysis` | Simulator tuning and screening only / analysis only | minutes |

At its start, Phase 2 tunes the predictors in the simulator on held-out seeds and selects the GPU policies, before any GPU
result. It saves both in `tuning.json` and `policies.json`. At its end, it picks the target regime with a fixed rule. A rerun on a different GPU repeats the
method. Absolute load costs and capacities depend on the GPU and the host-to-GPU copy speed, so expect different milliseconds,
and compare the direction of each result.

Environment variables:
* `LORA_CACHE_LAB`: puts the lab folder somewhere other than `<repo>/lab`.
* `LORA_CACHE_BACKUP_DIR`: copies the run folder there every 10 replays, for example to a folder under `/mnt/c`, so a broken
  WSL install loses nothing. Unset by default.

### When a replay is hit by a machine fault
`quarantine_replay(rid, group, reason)` (notebook section 8.2) moves a finished replay to `replays_quarantine/<group>/`. It
logs the reason, and the next resume of that phase reruns the replay. Use it only for faults of the machine, never because a
policy did badly. The analysis lists every quarantined replay in `findings.md`, and it checks that each one was rerun.
`slow_loads.csv` lists every kept replay with an adapter load over 100 ms.

## 4. Rebuild the results deck
You need Node 20 or later.
```bash
cd deck && npm ci && node build_deck.js          # writes deck/lora_cache_results.pptx
```
The deck's numbers are typed into `build_deck.js`. They are copied from `findings.md` and the tables in
`lab/results/final_20261208T034456Z/` (the header of `build_deck.js` lists the files). A new run does not update the deck by
itself. `deck/apply_theme.js` is vendored from Anthropic's pptx skill under the Apache 2.0 license (`deck/LICENSE-apply_theme.txt`).

## 5. Run folder layout
| Path | Contents |
|---|---|
| `config.json` | Experiment keys (a resume with any key changed is refused), run metadata, target regime, every preset run |
| `environment.json` | Versions, GPU, WSL kernel, `.wslconfig` memory, pinned-memory decision, one entry per session |
| `plan.json`, `progress.json`, `progress.txt` | Replay plan per phase in a fixed order, and progress |
| `calibration/<config>.json` | Single-miss diagnostic (load cost, checks) and the capacity probe (knee) |
| `tuning.json`, `policies.json`, `sim_screen.csv` | Settings tuned on held-out seeds, the GPU policy selection with its reasons, simulator screening |
| `struct_prereg.json`, `struct_prereg_check.json` | Phase 13 pre-registration, and its recomputation by the `prereg` preset |
| `replays/<phase>.zip` | One archive per completed phase, holding a folder `<phase>/<config>/<scenario>/s<seed>/<policy>/r<repeat>/` per replay with `summary.json`, `requests.csv`, `activations.csv`, `decisions.csv`, `predictions.npz` and `DONE`. While a phase runs, its replays are plain folders under `replays/`, and the phase is packed when it completes. Open an archive with any zip tool |
| `replays_quarantine/` | Replays moved out because of machine faults, with the logged reason |
| `aggregate/` | CSVs rebuilt from `replays/` (not in git) |
| `figures/F1…F16*.png`, `findings.md`, top-level CSVs | Report figures, auto-written findings and the tables behind them |
| `executed/` | The executed notebook of each preset (`<preset>.ipynb`), notebooks and logs of failed attempts, and `supervisor.log` with every attempt's outcome |

## 6. Recovery checks (on a smoke run folder, before the first overnight run)
| Check | Command |
|---|---|
| Kill mid-replay, then resume | `scripts/run_preset.sh smoke "" -- -p FAULT kill:2`, then rerun with the smoke folder as the second argument |
| Exception: retried, then marked failed | `scripts/run_preset.sh smoke <smoke folder> -- -p FAULT exception:3` |
| Hang: the watchdog ends the process, the script resumes it | `scripts/run_preset.sh smoke <smoke folder> -- -p FAULT hang:2` |
| Changed experiment key | Edit one value under `experiment` in `config.json`, then resume: the run is refused and the message names the key |

The reported recovery checks are `lab/results/smoke_20261208T025129Z/executed/rc*.ipynb`.

## 7. Which run produced each report figure
Every figure and number in the report and the deck comes from `lab/results/final_20261208T034456Z`.

| Figure | File | Phases |
|---|---|---|
| F1 | `figures/F1_miss_cost.png` | 1, 2 (calibration) |
| F2 | `figures/F2_regime_map.png` | 2 |
| F3 | `figures/F3_slo_capacity.png` | 4 |
| F4 to F6 | `figures/F4_target_loads.png`, `F5_target_ttft.png`, `F6_prefetch_accounting.png` | 3 |
| F7 | `figures/F7_drift.png` | 3 |
| F8 | `figures/F8_prediction_quality.png` | 3, 9 |
| F9 | `figures/F9_sim_vs_gpu.png` | all |
| F10 | `figures/F10_factor_sweeps.png` | 5 |
| F11 | `figures/F11_phase7_signals.png` | 7 |
| F12 | `figures/F12_phase8_rate_probe.png` | 8, 10 |
| F13 | `figures/F13_phase11_slo_capacity.png` | 11 |
| F14 | `figures/F14_phase12_regime_signals.png` | 12 |
| F15 | `figures/F15_phase13_structured.png` | 13 |
| F16 | `figures/F16_phase14_warm_vs_cold.png` | 14 |

## 8. Changing the code
Edit the parts in `notebook_src/`, then run `python notebook_src/build_nb.py lora_cache.ipynb`. Never edit the notebook directly.
Never run a GPU preset into `lab/results/final_20261208T034456Z`, because it is the reported run. Start a new run folder instead.

## 9. Known gaps in reproducibility
An audit on 9 Dec 2026 ran these steps from a clean copy of the repo. Its findings that are still open:
* **Phase 7 to 14 settings are typed into the code.** The simulator study that chose them is not in the repo. That covers
  `PHASE7_TUNING` (`p03_predictors.py`), the 50 and 100 ms lookahead windows, and the policy, rate and configuration lists of
  Phases 7 to 14 (`p08_runner.py`). Their values are recorded, so a rerun uses the same settings, but the choice of those values
  cannot be regenerated. `PHASE13_CONFIGS` and `PREREG_TUNE_CONFIG` name this run's target regime (L64x16-eager), not the regime
  a new run picks.
* **`struct_prereg.json` in the reported run was written by helper scripts, before the `prereg` preset existed.** Its
  `amendments` and `status` fields are hand-written. The `prereg` preset recomputes every tuning value, rule and prediction and
  matches them, as `struct_prereg_check.json` shows. It does not regenerate the amendments, which record that Pop+idle, the warm
  start, Phase 14 and one generator change came after the cold-grid results.
* **`tuning.json` and `policies.json` have no recompute check.** Phase 2 wrote them with an older notebook version, using prior
  calibrations for the 32 and 64 adapter configurations, which `tuning.json` records.
* **The code changed during the run.** `config.json` `run.notebook_history` lists each notebook hash and the git commit for every
  preset run. The executed notebooks of the reported run were run with an inline papermill loop before `scripts/run_preset.sh`
  existed, and were renamed afterwards. `night2_rerun` reran 24 CUDA-graphs replays. `night3_part1` and `night3_part2` sit on
  either side of a Windows Update restart. `phase8_rerun` reran the 3 quarantined replays: the notebook of the first Phase 8 run
  was overwritten at the time.
* **The deck has hand-typed numbers.** The trust slide says 75/75 validity checks; the 76th check was added after the deck was
  made. It also says no replay failed, while 24 CUDA-graphs replays failed and were rerun and 3 were quarantined
  (`docs/status.md`).
* **F9 and F13 are not byte-identical on a rebuild.** Their legend and draw order change. The data points are the same.

