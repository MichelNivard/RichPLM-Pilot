#!/usr/bin/env bash
#SBATCH --partition=ai
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=6
#SBATCH --mem=48G
set -euo pipefail
export OMP_NUM_THREADS=2
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export TORCHINDUCTOR_COMPILE_THREADS="${TORCHINDUCTOR_COMPILE_THREADS:-2}"
if [[ "$MODE" == sweep ]]; then
    exec "$PYTHON" "$KIT/sweep.py" "$ARM" "$RUNS/calibrate" "$PACK" "$GEO" --gpus "$GPUS"
fi
if [[ "$MODE" == valid || "$MODE" == test ]]; then
    exec "$PYTHON" "$KIT/evaluate.py" "$PACK" "$GEO" "$RUNS/train/$ARM/final.pt" \
        "$RUNS/$MODE/$ARM" --split "$MODE"
fi
dest="$RUNS/$MODE/$ARM"
if [[ "$MODE" == calibrate ]]; then dest="$RUNS/calibrate/gpu-${CAL_LAYOUT:-$GPUS}/$ARM"; fi
mkdir -p "$dest"
exec 9>"$dest/.job.lock"
flock -n 9 || { echo "Another job owns $dest" >&2; exit 1; }
if [[ -f "$dest/final.pt" ]]; then exit 0; fi
extra=(--geometry "$GEO")
if [[ -n "${PADDED_TOKENS:-}" ]]; then extra+=(--padded-tokens "$PADDED_TOKENS"); fi
if [[ -n "${DISTANCE_MODE:-}" ]]; then extra+=(--distance-mode "$DISTANCE_MODE"); fi
if [[ "$MODE" == "calibrate" ]]; then
    extra+=(--log-every 10 --calibration)
    if [[ "${CAL_LAYOUT:-}" == *-compiled ]]; then extra+=(--compile); else extra+=(--no-compile); fi
fi
launcher=("$PYTHON")
if (( GPUS > 1 )); then launcher+=(-m torch.distributed.run --standalone --nproc-per-node="$GPUS"); fi
"${launcher[@]}" "$KIT/train.py" "$PACK" "$dest" --arm "$ARM" --tokens "$TOKENS" \
    --minutes "$CHUNK_MINUTES" "${extra[@]}"
if [[ "$MODE" == train && "${LAST_SEGMENT:-0}" == 1 && ! -f "$dest/final.pt" ]]; then
    echo "Reservation budget exhausted before the frozen cohort finished. Inspect latest.pt and sacct." >&2
    exit 1
fi
