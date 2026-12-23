#!/usr/bin/env bash
set -euo pipefail
out="$1"
shift
mkdir -p "$out"
# Keep the lock outside a fresh pack so its empty-directory guard still works.
exec 9>"$out.job.lock"
flock -n 9 || { echo "Job already running for $out" >&2; exit 1; }
export OMP_NUM_THREADS=2
export OPENBLAS_NUM_THREADS=1
export TORCHINDUCTOR_COMPILE_THREADS=4
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export TORCHINDUCTOR_CACHE_DIR="${TMPDIR:-/tmp}/richplm-${USER}-${SLURM_JOB_ID}"
if [[ -f "$out/final.pt" || -f "$out/calibration.json" || -f "$out/summary.json" ]]; then
    echo "Output already complete in $out"
    exit 0
fi
exec "$@"
