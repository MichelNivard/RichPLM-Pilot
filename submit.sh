#!/usr/bin/env bash
# Usage: bash submit.sh calibrate|train|valid|test ACCOUNT PACK GEOMETRY RUNS
set -euo pipefail
if [[ $# != 5 ]]; then echo "Usage: bash submit.sh calibrate|train|valid|test ACCOUNT PACK GEOMETRY RUNS" >&2; exit 2; fi
MODE="$1"
account="$2"
PACK="$(realpath "$3")"
GEO="$(realpath "$4")"
mkdir -p "$5"
RUNS="$(realpath "$5")"
KIT="$(cd -- "$(dirname -- "$0")" && pwd)"
PYTHON="$(command -v python)"
export MODE PACK GEO RUNS KIT PYTHON
for f in "$PACK/manifest.json" "$GEO/manifest.json"; do test -r "$f"; done
case "$MODE" in
    calibrate) opts=(--time=10:00:00); export TOKENS=1000000000000 CHUNK_MINUTES=580 ;;
    train) opts=(--time=12:00:00 --array=1-33%1)
           target=(--passes "${TRAIN_PASSES:-1}")
           if [[ "${TRAIN_PASSES:-1}" == auto ]]; then target=(--calibration "$RUNS/calibrate"); fi
           TOKENS="$("$PYTHON" "$KIT/budget.py" "$PACK" "${target[@]}" --token-value)"
           export TOKENS CHUNK_MINUTES=700 ;;
    valid|test) opts=(--time=08:00:00) ;;
    *) echo "Unknown mode: $MODE" >&2; exit 2 ;;
esac
for ARM in mlm joint; do
    export ARM
    if [[ "$MODE" == calibrate && -e "$RUNS/calibrate/$ARM/steps.jsonl" ]]; then
        echo "Use a fresh RUNS directory for a new calibration" >&2; exit 2
    fi
    if [[ "$MODE" == valid || "$MODE" == test ]]; then test -f "$RUNS/train/$ARM/final.pt"; fi
done
for ARM in mlm joint; do
    export ARM
    sbatch -A "$account" "${opts[@]}" --job-name="rplm-$MODE-$ARM" \
      --output="$RUNS/%x-%A_%a.log" "$KIT/anvil.sbatch"
done
