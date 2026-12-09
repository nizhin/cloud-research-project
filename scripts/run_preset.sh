#!/usr/bin/env bash
# Run one preset of lora_cache.ipynb with papermill, restarting after a crash (up to 5 attempts).
#
#   scripts/run_preset.sh PRESET [RUN_DIR] [-- extra papermill args]
#
#   scripts/run_preset.sh smoke                                       # new run folder lab/results/smoke_<UTC>
#   scripts/run_preset.sh phase1                                      # new run folder lab/results/final_<UTC>
#   scripts/run_preset.sh phase2 lab/results/final_<UTC>              # every later preset resumes that folder
#   scripts/run_preset.sh analysis lab/results/final_20261208T034456Z # no GPU: rebuild aggregate/, figures, findings.md
#   scripts/run_preset.sh smoke "" -- -p FAULT kill:2                 # recovery check (README section 6)
#
# The executed notebook of a successful run is saved as <run folder>/executed/<preset>.ipynb. For analysis, prereg and sim
# it replaces the previous one; for a GPU preset run again on the same folder, the previous one is kept as
# <preset>_<its UTC time>.ipynb. A failed attempt keeps its notebook and log as <preset>_<UTC>_a<attempt>.{ipynb,log}.
# Every attempt's outcome is appended to <run folder>/executed/supervisor.log.
# Completed replays are never rerun, so restarting is safe. Run GPU presets inside tmux.
set -uo pipefail

REPO="$(cd "$(dirname "$0")/.." && pwd)"
cd "$REPO"
PRESET="${1:?usage: scripts/run_preset.sh PRESET [RUN_DIR] [-- papermill args]}"
RUN_DIR="${2:-}"
shift $(( $# >= 2 ? 2 : 1 ))
[[ "${1:-}" == "--" ]] && shift
EXTRA=("$@")

if [[ -z "${VIRTUAL_ENV:-}" && -f .venv/bin/activate ]]; then
  source .venv/bin/activate
fi
command -v papermill >/dev/null || { echo "papermill not found: set up .venv first (README step 1)"; exit 1; }

LAB="${LORA_CACHE_LAB:-$REPO/lab}"
STAMP="$(date -u +%Y%m%dT%H%M%SZ)"
TMP_OUT="$LAB/executed_pending"
mkdir -p "$LAB/results" "$TMP_OUT"
MARKER="$TMP_OUT/.start_$STAMP"
touch "$MARKER"

for attempt in 1 2 3 4 5; do
  # A new run folder exists only after the first attempt has started; later attempts resume it.
  if [[ -z "$RUN_DIR" && "$attempt" -gt 1 ]]; then
    RUN_DIR="$(find "$LAB/results" -maxdepth 1 -mindepth 1 -type d -newer "$MARKER" | sort | tail -1)"
  fi
  if [[ -n "$RUN_DIR" ]]; then OUT_DIR="$RUN_DIR/executed"; else OUT_DIR="$TMP_OUT"; fi
  mkdir -p "$OUT_DIR"
  OUT="$OUT_DIR/${PRESET}_${STAMP}_a${attempt}"
  echo "[$(date)] $PRESET attempt $attempt -> $OUT.ipynb"
  ARGS=(-p PLAN_PRESET "$PRESET")
  [[ -n "$RUN_DIR" ]] && ARGS+=(-p RESUME_RUN_DIR "$RUN_DIR")
  if papermill lora_cache.ipynb "$OUT.ipynb" "${ARGS[@]}" "${EXTRA[@]}" --log-output >"$OUT.log" 2>&1; then
    STATUS="FINISHED"
  else
    STATUS="FAILED (attempt $attempt, see $OUT.log)"
  fi
  # Outputs of a first attempt that created a new run folder move into that folder.
  if [[ -z "$RUN_DIR" ]]; then
    NEW="$(find "$LAB/results" -maxdepth 1 -mindepth 1 -type d -newer "$MARKER" | sort | tail -1)"
    if [[ -n "$NEW" ]]; then
      mkdir -p "$NEW/executed"
      mv "$OUT.ipynb" "$OUT.log" "$NEW/executed/" 2>/dev/null
      RUN_DIR="$NEW"
      OUT="$NEW/executed/$(basename "$OUT")"
    fi
  fi
  echo "[$(date)] $PRESET $STATUS"
  [[ -n "$RUN_DIR" ]] && echo "$(date -u +%Y-%m-%dT%H:%M:%SZ) $PRESET attempt $attempt: $STATUS" >>"$RUN_DIR/executed/supervisor.log"
  if [[ "$STATUS" == "FINISHED" ]]; then
    FINAL="$(dirname "$OUT")/$PRESET.ipynb"
    if [[ -f "$FINAL" && ! "$PRESET" =~ ^(analysis|prereg|sim)$ ]]; then
      mv "$FINAL" "$(dirname "$OUT")/${PRESET}_$(date -u -r "$FINAL" +%Y%m%dT%H%M%SZ).ipynb"
    fi
    mv "$OUT.ipynb" "$FINAL"
    rm -f "$OUT.log"                 # the notebook holds the same output
    break
  fi
  sleep 60
done

rm -f "$MARKER"
rmdir "$TMP_OUT" 2>/dev/null
echo "Run folder: ${RUN_DIR:-none}"
[[ "$STATUS" == "FINISHED" ]]
