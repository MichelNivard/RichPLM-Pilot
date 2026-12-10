#!/usr/bin/env bash
#SBATCH --partition=ai
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=6
#SBATCH --mem=48G
set -euo pipefail
export OMP_NUM_THREADS=2
if [[ "$MODE" == valid || "$MODE" == test ]]; then
    exec "$PYTHON" "$KIT/evaluate.py" "$PACK" "$GEO" "$RUNS/train/$ARM/final.pt" \
        "$RUNS/$MODE/$ARM" --split "$MODE"
fi
dest="$RUNS/$MODE/$ARM"
mkdir -p "$dest"
exec 9>"$dest/.job.lock"
flock -n 9 || { echo "Another job owns $dest" >&2; exit 1; }
if [[ -f "$dest/final.pt" ]]; then exit 0; fi
extra=(--geometry "$GEO")
if [[ -n "${DISTANCE_MODE:-}" ]]; then extra+=(--distance-mode "$DISTANCE_MODE"); fi
if [[ "$MODE" == "calibrate" ]]; then extra+=(--log-every 10 --calibration); fi
"$PYTHON" "$KIT/train.py" "$PACK" "$dest" --arm "$ARM" --tokens "$TOKENS" \
    --padded-tokens "${PADDED_TOKENS:-8192}" --minutes "$CHUNK_MINUTES" "${extra[@]}"
