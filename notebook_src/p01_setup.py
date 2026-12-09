# %% [markdown]
# # LoRA adapter caching: when does predictive prefetching beat LRU?
# **CSCI 5144 Cloud Computing, Fall 2026.** Quenton Ni, Theo Nguyen, Sudeep Srisailapu, Tien Cao
#
# **Research question (proposal §2).** Under what workload conditions does predictive LoRA adapter caching beat vLLM's
# reactive LRU caching, and when do prediction errors and prefetch overhead outweigh the benefit?
#
# The midterm (`archive/lora_cache_milestone3.ipynb`, "m3") measured 8 tiny adapters (2.2 MB) on a slow engine: a miss cost ≈ 7 ms against
# ≈ 130 ms TTFT, so even a perfect predictor could save ≈ 2 ms, inside the 5–10 ms run-to-run noise. This notebook makes a miss
# expensive and measures where prediction starts to matter. Its headline result is a **regime map** over
# **adapter size** (2 → 37 → 148 MB) × **library size** (8 → 32 → 64 adapters, GPU slots = 25% of the library).
#
# | # | Question | Answered by |
# |---|---|---|
# | RQ0 | At what miss cost and library size does predictive prefetching start to pay off? | Phase 1 miss-cost sweep, Phase 2 regime map |
# | RQ1 | How do arrival patterns, popularity skew and temporal locality affect predictive caching? | Phase 3 scenarios; Phase 5 factor sweeps |
# | RQ2 | How quickly do predictors adapt when the hot set changes? | Phase 3 drift scenarios, drift-recovery time (9.5) |
# | RQ3 | Can cost-aware admission cut wasted transfers and regressions on unpredictable workloads? | `+admission` vs `+R1`, wasted MB, induced loads (9.4) |
#
# | Part | Contents | Runs on |
# |---|---|---|
# | 1 | Setup: workspace, checkpoints and recovery, environment check, configuration, presets | CPU |
# | 2 | Adapter library builder (size × count); workloads (synthetic generator for N adapters, Azure 2021 trace) | CPU, disk |
# | 3 | Predictors: EWMA, Oracle, Markov, logistic regression; Freq-retain baseline | CPU |
# | 4 | Execution rules: naive, R1, admission (per-configuration load cost), idle-only | CPU |
# | 5 | Queue-aware simulator: tuning, screening across all 9 configurations, GPU policy selection | CPU (all cores) |
# | 6 | GPU harness: residency probe, engine wrapper, replay loop, single-miss diagnostic | GPU |
# | 7 | Calibration per configuration: load cost, step time, knee | GPU |
# | 8 | Experiment phases and the checkpointed runner | GPU |
# | 9 | Analysis: validity, noise floor, regime map, SLO capacity, paired stats, drift recovery, prediction quality, figures | CPU |
# | 10 | Findings and export | CPU |
#
# **How to run.** Everything runs inside WSL2 (see `README.md`). Interactively: set `PLAN_PRESET` below and *Run all*.
# Headless, from the repo folder inside `tmux`, with `scripts/run_preset.sh` (it reruns papermill after a crash, up to 5 times,
# and saves each executed notebook in `<run folder>/executed/`):
# ```bash
# scripts/run_preset.sh smoke                                    # new run folder lab/results/smoke_<timestamp>
# scripts/run_preset.sh phase1                                   # new run folder lab/results/final_<timestamp>
# scripts/run_preset.sh phase2 lab/results/final_<timestamp>     # every later phase resumes the same final run
# ```
#
# | Preset | What it runs | Time in the reported run |
# |---|---|---|
# | `smoke` | One small configuration (S, 8 adapters, 2 slots), one drift scenario, every predictor, a 2-rate SLO probe; new run folder | 17 min |
# | `phase1` | Builds all adapters; diagnostic + calibration of the three 8-adapter configurations; headroom estimate and gate | 18 min |
# | `phase2` | Tuning and policy selection in the simulator, then the regime map: 9 configurations × 2 scenarios × 3 seeds | 4.3 h |
# | `night2` | `phase3` (target regime) → `phase4` (capacity at an SLO) → `phase5` (factor sweeps and ablations) | 6.3 h |
# | `phase6` to `phase9` | Exploratory: rule-free predictors and Azure; better signals; rate probe; logistic regression | 1 to 1.7 h each |
# | `night3` | Exploratory: `phase10` → `phase11` → `phase12` | about 7 h |
# | `prereg` | No GPU: tuning and predictions for Phases 13 and 14, written to `struct_prereg.json` (section 8.5) | 1 min |
# | `night4` | Exploratory: `phase14` → `phase13` | 5.7 h |
# | `sim` / `analysis` | Simulator only / analysis only (no GPU, but the full environment of `requirements.lock`) | minutes |
#
# The order of presets for a full reproduction is in `README.md` section 3.

# %% tags=["parameters"]
# ---- Papermill parameters (the only cell that changes between runs) ----
PLAN_PRESET = 'smoke'     # 'smoke' | 'phase1' ... 'phase5' | 'night2' | 'phase6' ... 'phase14' | 'night3' | 'night4' (exploratory) | 'sim' | 'prereg' | 'analysis'
RESUME_RUN_DIR = None     # continue a run folder, e.g. 'lab/results/final_20261208T034456Z' (relative to the repo, or absolute)
TARGET_OVERRIDE = None    # force the target regime instead of Phase 2's automatic choice, e.g. 'L32x8-eager'
FAULT = None              # recovery-check hook: 'exception:<k>', 'hang:<k>' or 'kill:<k>' fails the k-th replay of this process

# %% [markdown]
# ---
# # Part 1: Setup
# ### 1.1 Workspace and resume
# * `LAB = <repo>/lab` holds the shared adapter cache, the Azure trace and every run folder. The environment variable
#   `LORA_CACHE_LAB` moves it elsewhere. Keep it on the WSL filesystem: file access across the Windows boundary (`/mnt/c`) is
#   many times slower. Git tracks the run folders (except `aggregate/`, which the analysis rebuilds), the adapter manifests and
#   the compact Azure trace. The adapter weights are not tracked: they rebuild from seeds, and the manifests' SHA-256 hashes check them.
# * A new run gets `LAB/results/<smoke|final>_<UTC timestamp>/`. `RESUME_RUN_DIR` continues an existing one.
#   All phases of the final experiment share **one** run folder, so Phase 3 can reuse Phase 2's calibrations and target regime.
# * The notebook's git commit and file hash are recorded in `config.json`.

# %%
import gc
import hashlib
import heapq
import io
import itertools
import json
import math
import os
import platform
import random
import shutil
import signal
import subprocess
import sys
import threading
import time
import traceback
import warnings
import zipfile
from collections import Counter, OrderedDict, defaultdict, deque
from datetime import datetime, timezone
from importlib.metadata import PackageNotFoundError, version as pkg_version
from pathlib import Path

os.environ.setdefault('HF_HUB_DISABLE_PROGRESS_BARS', '1')
os.environ.setdefault('TOKENIZERS_PARALLELISM', 'false')

GPU_PRESETS = {'smoke', 'phase1', 'phase2', 'phase3', 'phase4', 'phase5', 'night2', 'phase6', 'phase7', 'phase8', 'phase9', 'phase10', 'phase11', 'phase12', 'night3', 'phase13', 'phase14', 'night4'}
ALL_PRESETS = GPU_PRESETS | {'sim', 'analysis', 'prereg'}
if PLAN_PRESET not in ALL_PRESETS:
    raise ValueError(f'Unknown PLAN_PRESET {PLAN_PRESET!r}; choose one of {sorted(ALL_PRESETS)}')

# The repo is the first folder at or above the working directory that holds notebook_src/ (papermill runs from the repo root).
REPO = next((p for p in (Path.cwd(), *Path.cwd().parents) if (p / 'notebook_src').is_dir()), Path.cwd())
LAB = Path(os.path.expanduser(os.environ.get('LORA_CACHE_LAB', str(REPO / 'lab'))))
NOTEBOOK = REPO / 'lora_cache.ipynb'
BACKUP_DIR = Path(os.path.expanduser(os.environ['LORA_CACHE_BACKUP_DIR'])) if os.environ.get('LORA_CACHE_BACKUP_DIR') else None
(LAB / 'results').mkdir(parents=True, exist_ok=True)


def utc_stamp():
    return datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')


if RESUME_RUN_DIR:
    RUN_DIR = Path(os.path.expanduser(str(RESUME_RUN_DIR)))
    if not RUN_DIR.is_absolute():
        RUN_DIR = REPO / RUN_DIR
    if not (RUN_DIR / 'config.json').exists():
        raise FileNotFoundError(f'RESUME_RUN_DIR has no config.json: {RUN_DIR}')
elif PLAN_PRESET in ('smoke', 'phase1', 'sim'):
    RUN_DIR = LAB / 'results' / (('smoke_' if PLAN_PRESET == 'smoke' else 'final_') + utc_stamp())
else:
    finals = sorted((LAB / 'results').glob('final_*'))
    raise ValueError(f'PLAN_PRESET {PLAN_PRESET!r} continues the final run: set RESUME_RUN_DIR '
                     f'(latest final run: {finals[-1] if finals else "none yet; run phase1 first"})')
RESUMING = (RUN_DIR / 'config.json').exists()
FIG_DIR = RUN_DIR / 'figures'
for sub in ('figures', 'replays', 'calibration', 'traces', 'aggregate'):
    (RUN_DIR / sub).mkdir(parents=True, exist_ok=True)


def notebook_identity():
    """Git commit of the repo (if any) and SHA-256 of the notebook file."""
    commit = subprocess.run(['git', '-C', str(REPO), 'rev-parse', 'HEAD'], text=True, capture_output=True).stdout.strip()
    dirty = subprocess.run(['git', '-C', str(REPO), 'status', '--porcelain', '--', NOTEBOOK.name],
                           text=True, capture_output=True).stdout.strip()
    sha = hashlib.sha256(NOTEBOOK.read_bytes()).hexdigest() if NOTEBOOK.exists() else None
    return {'git_commit': commit or None, 'notebook_uncommitted_changes': bool(dirty), 'notebook_sha256': sha}


print('Workspace :', LAB)
print('This run  :', RUN_DIR, '(resuming)' if RESUMING else '(new)')
print('Preset    :', PLAN_PRESET, '| python', sys.version.split()[0])

# %% [markdown]
# ### 1.2 Checkpoints and recovery
# Anything that costs time is saved as soon as it exists, so a crash, an out-of-memory kill, a hung engine or a reboot costs at most
# the replay in progress.
#
# | Stage | Saved to | On resume |
# |---|---|---|
# | Configuration and environment | `config.json`, `environment.json` | Compared with the current ones; any experiment-key difference stops the run |
# | Adapter library | `LAB/adapters/<class>/` + `manifest.json` (size, SHA-256) | Adapters with a matching size and hash are skipped |
# | Experiment plan | `plan.json`: every replay id `phase/config/scenario/seed/policy/repeat`, in a seeded shuffled order | Reloaded, never regenerated |
# | Diagnostic and calibration | `calibration/<config>.json` | Reused; never recalibrated after a crash |
# | Tuned settings | `tuning.json`, `policies.json` | Reused, so a resume cannot re-tune differently |
# | Each replay | `replays/<replay id>/` (requests, decisions, activations, predictions, summary), then `DONE` | Folders with `DONE` are skipped; others are deleted and rerun |
# | Target regime | `config.json` → `run.target_regime` | Reused unless `TARGET_OVERRIDE` is set |
# | Progress | `progress.json`, `progress.txt` | Read by a person in the morning |
#
# Rules: atomic writes (`.tmp` then `os.replace`); a replay is never resumed half-way; a warm-up replay after every engine start;
# one failed replay is retried once after an engine restart, then marked failed (rerun on the next resume); a watchdog thread ends
# the process if a replay runs longer than 3 × its trace duration, so the supervisor loop restarts it; the run folder (no adapter
# weights) is copied to `$LORA_CACHE_BACKUP_DIR/<run>/` every 10 replays and at the end of each phase, if that variable is set
# (for example to a folder under `/mnt/c`, so a broken WSL install loses nothing). Git is the main record of finished runs.

# %%
def _json_default(o):
    import numpy as _np
    if isinstance(o, (_np.integer,)):
        return int(o)
    if isinstance(o, (_np.floating,)):
        return None if o != o else float(o)
    if isinstance(o, _np.ndarray):
        return o.tolist()
    if isinstance(o, (set, frozenset)):
        return sorted(o)
    if isinstance(o, Path):
        return str(o)
    return str(o)


def atomic_write_text(path, text):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + '.tmp')
    with open(tmp, 'w', encoding='utf-8') as f:
        f.write(text)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def atomic_write_json(path, obj):
    atomic_write_text(path, json.dumps(obj, indent=2, default=_json_default, allow_nan=True))


def read_json(path, default=None):
    path = Path(path)
    return json.loads(path.read_text()) if path.exists() else default


def atomic_to_csv(df, path):
    path = Path(path)
    tmp = path.with_name(path.name + '.tmp')
    df.to_csv(tmp, index=False)
    os.replace(tmp, path)


def backup_run_dir(reason=''):
    """Copy the run folder (no adapter weights) to $LORA_CACHE_BACKUP_DIR, if set."""
    if not BACKUP_DIR:
        return
    dest_root = BACKUP_DIR
    dest = dest_root / RUN_DIR.name
    try:
        dest.mkdir(parents=True, exist_ok=True)
        if shutil.which('rsync'):
            subprocess.run(['rsync', '-a', '--exclude', '*.safetensors', '--exclude', '*.tmp', f'{RUN_DIR}/', f'{dest}/'],
                           check=True, capture_output=True, timeout=600)
        else:
            shutil.copytree(RUN_DIR, dest, dirs_exist_ok=True, ignore=shutil.ignore_patterns('*.safetensors', '*.tmp'))
        print(f'backup → {dest} {reason}')
    except Exception as exc:
        print('backup warning:', repr(exc))

# %% [markdown]
# ### 1.3 Environment check
# Nothing is installed from the notebook (see `README.md` and `requirements.lock`). This cell checks that the installed vLLM is
# exactly 0.32.0, because the residency probe reads vLLM internals verified only against that version, and that scikit-learn imports.
#
# **Pinned memory (Step 0.3).** vLLM detects WSL and disables pinned host memory unless `VLLM_WSL2_ENABLE_PIN_MEMORY=1`.
# The decision is measured once per machine (copy timings of 2/37/148 MB tensors, pageable vs pinned, and whether 9.5 GB can be
# pinned), cached in `LAB/pin_memory.json`, applied to **every** run, and recorded in `config.json`:
# * pinned and pageable within ≈ 10% → keep vLLM's default (unpinned);
# * pinned clearly faster **and** 9.5 GB pins → enable pinning;
# * pinned clearly faster but 9.5 GB does not pin → keep unpinned and report the copy-speed gap as a limitation.
#
# The measurement runs in a child process so this kernel does not initialise CUDA before the simulator forks its worker processes.

# %%
VLLM_VERSION = '0.32.0'


def installed(package):
    try:
        return pkg_version(package)
    except PackageNotFoundError:
        return None


problems = []
if installed('vllm') != VLLM_VERSION:
    problems.append(f'vllm {installed("vllm")} is installed, but this notebook needs exactly {VLLM_VERSION}')
try:
    import sklearn  # noqa: F401
except ImportError as exc:
    problems.append(f'scikit-learn does not import: {exc}')
if problems:
    raise RuntimeError('Environment check failed:\n  - ' + '\n  - '.join(problems) +
                       '\nInstall the environment as described in README.md (uv pip install -r requirements.lock).')

PIN_SCRIPT = r'''
import json, time, torch
def t(src, reps=10):
    src.to("cuda"); torch.cuda.synchronize()
    s = time.perf_counter()
    for _ in range(reps):
        src.to("cuda")
    torch.cuda.synchronize()
    return (time.perf_counter() - s) / reps * 1e3
rows = []
for mb in (2, 37, 148):
    x = torch.randn(mb * 2**20 // 2, dtype=torch.float16)
    p = x.pin_memory()
    a, b = t(x), t(p)
    rows.append({"MB": mb, "pageable_ms": a, "pinned_ms": b, "ratio": a / b})
pinned, ok = [], True
try:
    for _ in range(64):
        pinned.append(torch.empty(148 * 2**20 // 2, dtype=torch.float16, pin_memory=True))
except Exception as e:
    ok = False
print(json.dumps({"copies": rows, "pinned_MB_achieved": 148 * len(pinned), "pin_9p5GB_ok": ok}))
'''


def pin_memory_decision():
    path = LAB / 'pin_memory.json'
    if path.exists():
        return json.loads(path.read_text())
    if not shutil.which('nvidia-smi'):
        return {'pin_memory': False, 'reason': 'no GPU', 'copies': []}
    out = subprocess.run([sys.executable, '-c', PIN_SCRIPT], text=True, capture_output=True, timeout=900)
    if out.returncode != 0:
        raise RuntimeError('pinned-memory measurement failed:\n' + out.stderr[-2000:])
    m = json.loads(out.stdout.strip().splitlines()[-1])
    ratio = max(r['ratio'] for r in m['copies'] if r['MB'] >= 37)
    if ratio <= 1.10:
        m.update(pin_memory=False, reason=f'pinned within 10% of pageable (×{ratio:.2f}); keep vLLM default')
    elif m['pin_9p5GB_ok']:
        m.update(pin_memory=True, reason=f'pinned ×{ratio:.2f} faster and 9.5 GB pins; enable pinning')
    else:
        m.update(pin_memory=False, reason=f'pinned ×{ratio:.2f} faster but only {m["pinned_MB_achieved"]} MB pinned '
                                          f'(< 9.5 GB); keep unpinned and report as a limitation')
    m['measured_utc'] = utc_stamp()
    atomic_write_json(path, m)
    return m


PIN = pin_memory_decision()
os.environ['VLLM_WSL2_ENABLE_PIN_MEMORY'] = '1' if PIN['pin_memory'] else '0'   # read by vLLM when it is imported
print('Pinned-memory decision:', PIN['reason'])
for r in PIN['copies']:
    print(f"  {r['MB']:>4} MB: pageable {r['pageable_ms']:6.2f} ms, pinned {r['pinned_ms']:6.2f} ms (×{r['ratio']:.2f})")


def nvidia_smi_summary():
    exe = shutil.which('nvidia-smi')
    if not exe:
        return None
    out = subprocess.run([exe, '--query-gpu=name,memory.total,driver_version', '--format=csv,noheader'],
                         text=True, capture_output=True)
    return out.stdout.strip().splitlines()[0] if out.returncode == 0 and out.stdout.strip() else None


def wslconfig_memory():
    for p in sorted(Path('/mnt/c/Users').glob('*/.wslconfig')) if Path('/mnt/c/Users').is_dir() else []:
        try:
            for line in p.read_text(errors='ignore').splitlines():
                if line.strip().lower().startswith('memory'):
                    return line.split('=', 1)[1].strip()
        except OSError:
            pass
    return None


GPU_SUMMARY = nvidia_smi_summary()
HAS_GPU = GPU_SUMMARY is not None
GPU_NAME = GPU_SUMMARY.split(',')[0].strip() if GPU_SUMMARY else 'no GPU'
MEM_TOTAL_GB = round(os.sysconf('SC_PAGE_SIZE') * os.sysconf('SC_PHYS_PAGES') / 2**30, 1)
ENVIRONMENT = {
    'started_utc': utc_stamp(), 'python': sys.version, 'platform': platform.platform(),
    'wsl_kernel': platform.release(), 'wslconfig_memory': wslconfig_memory(), 'mem_total_GiB': MEM_TOTAL_GB,
    'cpu_count': os.cpu_count(), 'gpu': GPU_SUMMARY, 'vllm': installed('vllm'), 'torch': installed('torch'),
    'transformers': installed('transformers'), 'scikit-learn': installed('scikit-learn'),
    'pin_memory_decision': PIN, **notebook_identity(),
}
if PLAN_PRESET in GPU_PRESETS and not HAS_GPU:
    raise RuntimeError(f'Preset {PLAN_PRESET!r} needs the GPU, but nvidia-smi found none.')
print(f"GPU {GPU_SUMMARY} | WSL kernel {ENVIRONMENT['wsl_kernel']} | .wslconfig memory {ENVIRONMENT['wslconfig_memory']} "
      f"| RAM {MEM_TOTAL_GB} GiB | vLLM {ENVIRONMENT['vllm']}, torch {ENVIRONMENT['torch']}")

# %% [markdown]
# ### 1.4 Configuration and presets
# Everything that can change a result is in `CONFIG` (the **experiment keys**), saved in `config.json`. Resuming a run with any
# experiment key changed is refused, with the key named. Keys that are safe to change are the papermill parameters only
# (`PLAN_PRESET`, `RESUME_RUN_DIR`, `TARGET_OVERRIDE`, `FAULT`).
#
# A **configuration** = (adapter class, library size, GPU slots, engine mode), written e.g. `L32x8-eager`. Each needs its own
# engine and its own calibration. Within a configuration all adapters have the same rank.

# %%
ALL7 = ['q_proj', 'k_proj', 'v_proj', 'o_proj', 'gate_proj', 'up_proj', 'down_proj']
CONFIG = {
    # ---- Model and serving (unchanged from m3) ----
    'model_id': 'Qwen/Qwen2.5-1.5B-Instruct',
    'vllm_version': VLLM_VERSION,
    'max_num_seqs': 16, 'max_num_batched_tokens': 2048, 'max_model_len': 512,
    'gpu_memory_utilization': 0.60,
    'prompt_tokens': 64, 'output_tokens': 16,
    'seed': 7,
    'pin_memory': bool(PIN['pin_memory']),
    # ---- Adapters and configurations (Part 2.1) ----
    'adapter_classes': {'S': {'rank': 8, 'modules': ['q_proj', 'v_proj']},
                        'M': {'rank': 16, 'modules': ALL7},
                        'L': {'rank': 64, 'modules': ALL7}},
    'adapters_per_class': 64,
    'library_sizes': [8, 32, 64],
    'slot_fraction': 0.25,
    'slot_fraction_small': 0.125,
    # ---- Traces (Part 2) ----
    'duration_s': 60.0,
    'seeds': [0, 1, 2],
    # ---- Single-miss diagnostic (6.5) and calibration (Part 7) ----
    'diag_repeats': 20, 'diag_gap_s': 0.40, 'diag_prefetch_offset_s': 0.05,
    'probe_rates': [0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 8.0, 12.0, 16.0, 24.0, 32.0],
    'probe_duration_s': 20.0,
    'knee_ttft_factor': 2.0,
    'load_levels': {'light': 0.35, 'moderate': 0.70, 'heavy': 1.00},
    'warmup_replay_s': 20.0,
    # Priors, used only before a configuration is measured (labelled 'prior'); replaced by Phase 1/2 measurements.
    'prior_calibration': {'S': {'knee_rate': 8.0, 'step_ms': 25.0, 'unloaded_ttft_ms': 40.0, 'load_ms': 2.0},
                          'M': {'knee_rate': 6.0, 'step_ms': 28.0, 'unloaded_ttft_ms': 45.0, 'load_ms': 10.0},
                          'L': {'knee_rate': 4.0, 'step_ms': 35.0, 'unloaded_ttft_ms': 55.0, 'load_ms': 30.0}},
    # ---- Predictors (Part 3) ----
    'tick_s': 0.25, 'horizon_s': 2.0,
    'ewma_alpha': 0.10, 'min_rate': 0.05,
    'markov_beta_grid': [0.05, 0.2, 1.0, 3.0, 10.0], 'markov_decay_grid': [0.002, 0.01, 0.03, 0.1, 0.3],
    'logreg_alpha_grid': [1e-4, 1e-3, 1e-2], 'logreg_min_rows': 400, 'logreg_min_pos': 20, 'logreg_since_cap_s': 30.0,
    'freq_decay': 0.002,
    # ---- Execution rules (Part 4) ----
    'admit_margin_grid': [0.0, 0.1, 0.25, 0.5, 1.0], 'prefetch_budget_grid': [1.0, 2.0, 4.0],
    # ---- Simulator (Part 5) ----
    'sim_seeds': list(range(10, 20)), 'tuning_seeds': list(range(500, 504)),
    # ---- Experiment design (Part 8) ----
    'aa_repeats': 1,
    'slo_ttft_factor': 2.0, 'slo_rate_fracs': [0.5, 0.75, 1.0, 1.25, 1.5, 2.0], 'slo_scenario': 'skewed_steady',
    'sweep_seeds': [0, 1],
    # ---- Analysis (Part 9) ----
    'recovery_window_s': 5.0, 'recovery_pre_s': 10.0, 'recovery_tolerance': 0.20, 'recovery_hold_s': 5.0,
    'noise_quantile': 0.95,
    # ---- Runner safeguards (1.2) ----
    'watchdog_factor': 3.0, 'max_attempts': 2, 'backup_every': 10,
    # ---- Azure Functions 2021 trace (2.3) ----
    'azure_url': 'https://raw.githubusercontent.com/Azure/AzurePublicDataset/master/data/'
                 'AzureFunctionsInvocationTraceForTwoWeeksJan2021.rar',
    'azure_window_s': 180.0, 'azure_min_per_function': 3, 'azure_min_windows': 20,
}
SAFE_PARAMS = ('PLAN_PRESET', 'RESUME_RUN_DIR', 'TARGET_OVERRIDE', 'FAULT')
CLASSES = list(CONFIG['adapter_classes'])


def slots_for(lib, fraction=None):
    return max(1, int(round(lib * (fraction or CONFIG['slot_fraction']))))


def config_id(cls, lib, slots=None, mode='eager'):
    return f'{cls}{lib}x{slots or slots_for(lib)}-{mode}'


def parse_config(cid):
    """'L32x8-eager' -> {'cls': 'L', 'lib': 32, 'slots': 8, 'mode': 'eager', 'id': ...}."""
    body, mode = cid.split('-', 1)
    lib, slots = body[1:].split('x')
    return {'id': cid, 'cls': body[0], 'lib': int(lib), 'slots': int(slots), 'mode': mode,
            'rank': CONFIG['adapter_classes'][body[0]]['rank']}


GRID_CONFIGS = [config_id(c, n) for c in CLASSES for n in CONFIG['library_sizes']]
SMOKE_CONFIG = config_id('S', 8)
MIDTERM_LIKE = config_id('S', 8)

# ---- Run metadata and the "same setup or refuse" check ----
CONFIG_PATH = RUN_DIR / 'config.json'
if RESUMING:
    SAVED = read_json(CONFIG_PATH)
    # backup_dir was an experiment key until 9 Dec 2026; it is now the LORA_CACHE_BACKUP_DIR variable and does not affect results.
    RETIRED_KEYS = {'backup_dir'}
    changed = sorted(k for k in (set(CONFIG) | set(SAVED['experiment'])) - RETIRED_KEYS
                     if SAVED['experiment'].get(k) != json.loads(json.dumps(CONFIG.get(k), default=_json_default)))
    if changed:
        raise RuntimeError(f'Refusing to resume {RUN_DIR.name}: experiment key(s) differ from config.json: {changed}. '
                           f'Only {SAFE_PARAMS} may change between resumes.')
    env0 = SAVED['run']['environment_keys']
    now = {'vllm': ENVIRONMENT['vllm'], 'gpu_name': GPU_NAME if HAS_GPU else env0['gpu_name'],
           'pin_memory': CONFIG['pin_memory']}
    diff = [k for k in now if now[k] != env0.get(k)]
    if diff:
        raise RuntimeError(f'Refusing to resume {RUN_DIR.name}: environment differs in {diff}: saved {env0}, now {now}')
    RUN_META = SAVED['run']
    if RUN_META.get('notebook_sha256') != ENVIRONMENT['notebook_sha256']:
        print('Note: the notebook file changed since this run started (allowed; recorded in run.notebook_history).')
        RUN_META.setdefault('notebook_history', []).append(
            {k: ENVIRONMENT[k] for k in ('git_commit', 'notebook_sha256')} | {'resumed_utc': utc_stamp()})
else:
    RUN_META = {'created_utc': utc_stamp(), 'kind': 'smoke' if PLAN_PRESET == 'smoke' else 'final',
                'environment_keys': {'vllm': ENVIRONMENT['vllm'], 'gpu_name': GPU_NAME, 'pin_memory': CONFIG['pin_memory']},
                'pin_memory_measurement': PIN, 'model_revision': None, 'target_regime': None,
                **{k: ENVIRONMENT[k] for k in ('git_commit', 'notebook_sha256')}}
RUN_META.setdefault('presets_run', []).append({'preset': PLAN_PRESET, 'utc': utc_stamp(), 'fault': FAULT})


def save_config():
    atomic_write_json(CONFIG_PATH, {'experiment': CONFIG, 'run': RUN_META})


save_config()
env_path = RUN_DIR / 'environment.json'
envs = read_json(env_path, {'sessions': []})
envs['sessions'].append(ENVIRONMENT)
atomic_write_json(env_path, envs)
print(f'config.json written ({len(CONFIG)} experiment keys); {len(GRID_CONFIGS)} grid configurations: {GRID_CONFIGS}')

# %% [markdown]
# ### 1.5 Calibration bookkeeping
# m3's `calib()`, `level_rate()` and `service_s()`, now keyed by **configuration**. Before a configuration is measured, its values
# come from the same adapter class's measured 8-adapter configuration if Phase 1 has run, otherwise from the class prior.

# %%
import numpy as np
import pandas as pd

CAL_DIR = RUN_DIR / 'calibration'


def load_calibrations():
    return {p.stem: json.loads(p.read_text()) for p in sorted(CAL_DIR.glob('*.json'))}


CAL = load_calibrations()


def calib(cid):
    """Measured calibration for configuration `cid` (needs 'knee_rate'), else a prior marked source='prior'."""
    c = CAL.get(cid, {})
    if c.get('knee_rate'):
        return c
    p = parse_config(cid)
    ref = CAL.get(config_id(p['cls'], 8, mode=p['mode']), {})
    prior = dict(CONFIG['prior_calibration'][p['cls']])
    if ref.get('knee_rate'):
        prior.update({k: ref[k] for k in ('knee_rate', 'step_ms', 'unloaded_ttft_ms', 'load_ms')})
        src = f'prior from {ref["config"]}'
    else:
        src = 'prior'
    if c.get('load_ms'):                     # this configuration's own diagnostic, if it already ran
        prior['load_ms'] = c['load_ms']
    return {**prior, 'source': src, 'probe': [], 'overhead_ms': c.get('overhead_ms', 0.0)}


def level_rate(cid, level):
    frac = CONFIG['load_levels'][level] if isinstance(level, str) else float(level)
    return round(frac * calib(cid)['knee_rate'], 3)


def step_ms_at(cid, rate):
    c = calib(cid)
    probe = [p for p in c.get('probe', []) if p.get('step_ms_mean') == p.get('step_ms_mean')]
    return float(np.interp(rate, [p['rate'] for p in probe], [p['step_ms_mean'] for p in probe])) if probe else c['step_ms']


def service_s(cid, rate):
    """Seconds a request holds the engine: (output tokens + 1 prefill) × step time near this rate."""
    return (CONFIG['output_tokens'] + 1) * step_ms_at(cid, rate) / 1000


for cid in GRID_CONFIGS:
    c = calib(cid)
    print(f"{cid:14s} ({c['source']}): knee {c['knee_rate']} req/s, moderate {level_rate(cid, 'moderate')} req/s, "
          f"load {c['load_ms']:.1f} ms, step {c['step_ms']:.1f} ms")
