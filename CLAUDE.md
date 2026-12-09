# Notes for Claude Code

This repo is a course experiment: predictive vs LRU LoRA adapter caching in vLLM 0.32. `README.md` is the reproduction guide.
Read it first.

- The experiment is `lora_cache.ipynb`, built from `notebook_src/p01_*.py` to `p09_*.py`. Edit the parts, then run
  `python notebook_src/build_nb.py lora_cache.ipynb`. Never edit the notebook JSON directly.
- Run presets with `scripts/run_preset.sh PRESET [RUN_DIR]` from the repo root, never with a hand-written papermill loop.
  README section 3 gives the preset order.
- `lab/results/final_20261208T034456Z` is the reported run. Never run a GPU preset into it, and never edit its files by hand.
  Only `analysis` and `prereg` may resume it: they rewrite derived files (aggregate/, figures, tables, `findings.md`,
  `struct_prereg_check.json`) and append to `config.json`'s preset history. A reproduction starts a new `final_<UTC>` folder
  with `phase1`.
- Running any cell of the notebook against a run folder appends to that folder's `config.json` (`run.presets_run`), the same
  as a real preset. To inspect results without touching the run, read the CSV and JSON files directly.
- No GPU is needed for `analysis`, `prereg` and `sim`. Every other preset needs the GPU and takes hours: start it inside tmux.
- `lab/adapters/*/adapter_*` (12 GB) is not in git. `phase1` or `smoke` rebuilds it from seeds, and the manifests' SHA-256
  hashes must match.
- To set a replay aside because of a machine fault, use `quarantine_replay()` (notebook section 8.2), never a manual move.
- A completed phase's replays are in `replays/<phase>.zip`. Read them through `replay_csv`, `replay_summary` and
  `replay_predictions` (section 8.2), which also find unpacked folders. Never unzip an archive inside the run folder.
- The deck (`deck/build_deck.js`) has hand-copied numbers. After any change to the results, check its slides against
  `findings.md`.
