#!/usr/bin/env bash
# Default to a non-submitting plan for the three UniRef90 runs.
set -euo pipefail
if [[ "${1:-}" != legacy ]]; then
    exec python "$(dirname -- "$0")/anvil90.py" "$@"
fi
shift
# Usage: bash submit.sh legacy calibrate|train|follow|extend|valid|test|external ACCOUNT PACK GEOMETRY RUNS
set -euo pipefail
if [[ $# != 5 ]]; then echo "Usage: bash submit.sh legacy calibrate|train|follow|extend|valid|test|external ACCOUNT PACK GEOMETRY RUNS" >&2; exit 2; fi
MODE="$1"
account="$2"
partition="${ANVIL_PARTITION:-ai}"
PACK="$(realpath "$3")"
GEO="$(realpath "$4")"
mkdir -p "$5"
RUNS="$(realpath "$5")"
KIT="$(cd -- "$(dirname -- "$0")" && pwd)"
PYTHON="$(command -v python)"
export MODE PACK GEO RUNS KIT PYTHON
for f in "$PACK/manifest.json" "$GEO/manifest.json"; do test -r "$f"; done

submit() {
    local minutes="$1"
    shift
    sbatch --parsable -A "$account" --partition="$partition" --time="$minutes" --gpus-per-node="$GPUS" \
      --mem="$((48 * GPUS))G" --cpus-per-task="$((6 * GPUS))" \
      --job-name="rplm-$MODE-${GPUS}g${variant:-}-$ARM" --output="$RUNS/%x-%j.log" "$@" "$KIT/anvil.sbatch"
}
export ARM GPUS TOKENS CHUNK_MINUTES
# Optional foreground watcher on the submission host. No GPU waits for accounting.
if [[ $MODE == follow ]]; then
    while true; do
        action=$("$PYTHON" "$KIT/followup.py" "$PACK" "$GEO" "$RUNS")
        case "$action" in
            done) echo "Conditional training finished"; exit 0 ;;
            waiting) ;;
            distance|tokens) bash "$KIT/submit.sh" legacy extend "$account" "$PACK" "$GEO" "$RUNS" ;;
            *) exit 2 ;;
        esac
        sleep 300
    done
fi

case "$MODE" in
    calibrate)
        if [[ -z ${LAYOUTS:-} ]]; then
            # The 1-GPU scan releases three independent confirmation jobs.
            # 210 + 90 + (2 + 4) * 130 = 1,080 GPU-minutes, including startup.
            "$PYTHON" "$KIT/sweep.py" init "$RUNS/calibrate" "$PACK" "$GEO"
            MODE=sweep
            ARM=scan
            GPUS=1
            scan=$(submit 210)
            scan=${scan%%;*}
            [[ "$scan" =~ ^[0-9]+$ ]] || exit 2
            printf '%s\t1\t210\n' "$scan" > "$RUNS/calibrate/submissions.tsv"
            echo "Single-GPU batch scan: $scan"
            ARM=confirm
            for GPUS in 1 2 4; do
                minutes=130
                if [[ $GPUS == 1 ]]; then minutes=90; fi
                jid=$(submit "$minutes" --dependency="afterok:$scan" --kill-on-invalid-dep=yes)
                jid=${jid%%;*}
                [[ "$jid" =~ ^[0-9]+$ ]] || exit 2
                printf '%s\t%s\t%s\n' "$jid" "$GPUS" "$minutes" >> "$RUNS/calibrate/submissions.tsv"
                echo "Scaling and confirmation on $GPUS GPU(s): $jid"
            done
            exit 0
        fi
        [[ ! -f "$RUNS/calibrate/sweep.json" ]] || { echo "Use a fresh calibration directory" >&2; exit 2; }
        read -r -a layouts <<< "${LAYOUTS:-1 2 4}"
        declare -A seen=()
        export CAL_LAYOUT
        for CAL_LAYOUT in "${layouts[@]}"; do
            [[ "$CAL_LAYOUT" =~ ^(1|2|4)(-compiled)?$ && -z "${seen[$CAL_LAYOUT]:-}" ]] || { echo "Use distinct layouts from 1, 2, 4, optionally suffixed with -compiled" >&2; exit 2; }
            seen[$CAL_LAYOUT]=1
        done
        # The catalog of requested layouts also prevents choosing from a half-complete race.
        mkdir -p "$RUNS/calibrate"
        (set -C; echo "${layouts[*]}" > "$RUNS/calibrate/layouts.txt") || { echo "Use a fresh calibration directory" >&2; exit 2; }
        export TOKENS=1000000000000
        for CAL_LAYOUT in "${layouts[@]}"; do
            GPUS="${CAL_LAYOUT%-compiled}"
            variant="${CAL_LAYOUT#$GPUS}"
            minutes=$((600 / ${#layouts[@]} / GPUS))
            CHUNK_MINUTES=$((minutes - 5))
            for ARM in mlm joint; do
                jid=$(submit "$minutes")
                echo "calibrate $ARM $CAL_LAYOUT: $jid"
            done
        done ;;
    train|extend)
        # Reject old production objectives before any billable reservations.
        read -r GPUS total_minutes chunk kind batch < <("$PYTHON" - "$KIT" "$PACK" "$GEO" "$RUNS" "$MODE" <<'PYTHON'
import json, math, sys
from pathlib import Path
sys.path.insert(0, sys.argv[1])
from protocol import check_model_settings, compile_mode, pack_loss_version
manifest = json.loads((Path(sys.argv[2]) / "manifest.json").read_text())
check_model_settings(manifest)
selection = manifest.get("selection", {})
if selection.get("kind") == "production":
    options = selection["settings"]
    blocks = compile_mode(options["gpu"], options.get("compile", False)) == "blocks"
    if (options["loss_version"] != pack_loss_version(manifest)
            or options.get("compile_mode") != ("blocks" if blocks else None)):
        raise SystemExit("Training protocol changed. Recalibrate and freeze a new production pack.")
    if not (0 < selection["hours_per_arm"] <= 400 and options.get("gpus", 1) in (1, 2, 4)):
        raise SystemExit("Invalid Anvil reservation budget")
    if sys.argv[5] == "train":
        from followup import verify_finals
        from protocol import PRIMARY
        pack, geo, runs = map(Path, sys.argv[2:5])
        completed = [arm for arm in PRIMARY if (runs / "train" / arm / "final.pt").exists()]
        if completed:
            verify_finals(pack, geo, runs, completed)
g = selection.get('settings', {}).get('gpus', 1)
print(g, math.floor(60 * selection.get('hours_per_arm', 400) / g), selection.get('chunk_hours', 48), selection.get('kind', 'legacy'), selection.get('settings', {}).get('batch', 8192))
PYTHON
)
        arms=(mlm joint)
        if [[ $MODE == extend ]]; then
            next=$("$PYTHON" "$KIT/followup.py" "$PACK" "$GEO" "$RUNS")
            case "$next" in
                done|waiting) echo "$next"; exit 0 ;;
                distance|tokens) arms=("$next") ;;
                *) exit 2 ;;
            esac
            MODE=train
        fi
        [[ "$chunk" =~ ^([1-9]|[1-3][0-9]|4[0-8])$ && "$total_minutes" -ge 1 ]] || { echo "Invalid reservation plan in manifest" >&2; exit 2; }
        if [[ "$kind" == production && "${TRAIN_PASSES:-1}" != 1 ]]; then echo "Production requires one matched pass" >&2; exit 2; fi
        if [[ "$kind" == production ]]; then
            export PADDED_TOKENS="$batch" DISTANCE_MODE=full
        fi
        target=(--passes "${TRAIN_PASSES:-1}")
        if [[ "${TRAIN_PASSES:-1}" == auto ]]; then target=(--calibration "$RUNS/calibrate"); fi
        TOKENS="$("$PYTHON" "$KIT/budget.py" "$PACK" "${target[@]}" --token-value)"
        for ARM in "${arms[@]}"; do
            # The third arm may use up to 400h. If it finishes within 200h,
            # a fourth reservation of at most 200h still fits the 800h ceiling.
            if [[ $ARM == tokens && $total_minutes -gt $((12000 / GPUS)) ]]; then
                total_minutes=$((12000 / GPUS))
            fi
            dest="$RUNS/train/$ARM"
            mkdir -p "$dest"
            [[ ! -e "$dest/final.pt" ]] || continue
            exec 8>"$dest/.submit.lock"
            flock -n 8 || { echo "Another submitter owns $dest" >&2; exit 2; }
            ledger="$dest/submissions.tsv"
            touch "$ledger"
            left=$total_minutes
            after=()
            while read -r jid booked_gpus minutes; do
                [[ "$booked_gpus" == "$GPUS" && "$jid" =~ ^[0-9]+$ && "$minutes" =~ ^[0-9]+$ ]] || { echo "Invalid submission ledger" >&2; exit 2; }
                left=$((left - minutes))
                after=(--dependency="afterok:$jid" --kill-on-invalid-dep=yes)
            done < "$ledger"
            while (( left > 0 )); do
                minutes=$((chunk * 60))
                if (( minutes > left )); then minutes=$left; fi
                CHUNK_MINUTES=$((minutes > 5 ? minutes - 5 : 1))
                export LAST_SEGMENT=0
                if (( minutes == left )); then LAST_SEGMENT=1; fi
                jid=$(submit "$minutes" "${after[@]}")
                jid=${jid%%;*}
                printf '%s\t%s\t%s\n' "$jid" "$GPUS" "$minutes" >> "$dest/submissions.tsv"
                echo "train $ARM ${GPUS} GPU(s), $minutes minutes: $jid"
                after=(--dependency="afterok:$jid" --kill-on-invalid-dep=yes)
                left=$((left - minutes))
            done
            exec 8>&-
        done ;;
    valid|test)
        GPUS=1
        for ARM in mlm joint; do test -f "$RUNS/train/$ARM/final.pt"; done
        for ARM in mlm joint; do submit 480; done
        for ARM in distance tokens; do
            if [[ -f "$RUNS/train/$ARM/final.pt" ]]; then submit 120; fi
        done ;;
    external)
        : "${CATALOG:?export CATALOG before submitting external tasks}"
        for ARM in mlm joint; do test -f "$RUNS/train/$ARM/final.pt"; done
        export EXTRA_ARM=""
        sbatch -A "$account" --partition="$partition" --output="$RUNS/external-%A_%a.log" "$KIT/external.sbatch"
        for EXTRA_ARM in distance tokens; do
            if [[ -f "$RUNS/train/$EXTRA_ARM/final.pt" ]]; then
                sbatch -A "$account" --partition="$partition" --array=0-3%2 --time=02:00:00 \
                    --output="$RUNS/external-%A_%a.log" "$KIT/external.sbatch"
            fi
        done ;;
    *) echo "Unknown mode: $MODE" >&2; exit 2 ;;
esac
