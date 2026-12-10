#!/usr/bin/env bash
#SBATCH --partition=ai
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=6
#SBATCH --mem=48G
#SBATCH --time=08:00:00
#SBATCH --array=0-7%2
set -euo pipefail
: "${CATALOG:?}" "${PACK:?}" "${RUNS:?}"
tasks=(dms ec loc tape)
arms=(mlm joint)
task=${tasks[$((SLURM_ARRAY_TASK_ID / 2))]}
arm=${arms[$((SLURM_ARRAY_TASK_ID % 2))]}
extra=()
if [[ $task == ec ]]; then extra+=(--baseline "$RUNS/ec-sequence.json"); fi
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
python external.py score "$task" "$CATALOG" "$PACK" "$RUNS/train/$arm/final.pt" "$RUNS/external/$task/$arm" "${extra[@]}"
