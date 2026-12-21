"""Choose the next matched arm from final checkpoints and actual Slurm accounting."""

import csv
import json
import subprocess
import sys
from pathlib import Path

from fetch import sha256
from protocol import (
    DEFAULT_MODEL_SIZE, LENGTH_GROUP, OPTIONAL, PRIMARY, check_model_settings,
    compile_mode, pack_loss_version,
)

LIMIT = 200  # GPU-hours per prerequisite, inclusive


def owners_for(runs, arms):
    owners = {}
    for arm in arms:
        ledger = runs / "train" / arm / "submissions.tsv"
        lines = ledger.read_text().splitlines()
        if not lines:
            raise ValueError(f"empty submission ledger for {arm}")
        for line in lines:
            job, count, minutes = line.split()
            if not job.isdigit() or job in owners or min(int(count), int(minutes)) <= 0:
                raise ValueError(f"invalid or duplicate submitted job {job}")
            owners[job] = arm
    return owners


def accounted_hours(owners, lines, *, poll=False):
    # Sum integers before dividing, including failed attempts and no-op jobs.
    seconds = dict.fromkeys(owners.values(), 0)
    seen = set()
    pending = False
    for row in csv.DictReader(lines, delimiter="|"):
        job = row["JobIDRaw"].strip()
        if job not in owners:
            continue
        if job in seen:
            raise ValueError(f"ambiguous accounting rows for job {job}")
        seen.add(job)
        state = row["State"].split()[0].rstrip("+")
        if state not in {
            "COMPLETED",
            "CANCELLED",
            "FAILED",
            "TIMEOUT",
            "NODE_FAIL",
            "OUT_OF_MEMORY",
            "PREEMPTED",
            "BOOT_FAIL",
            "DEADLINE",
        }:
            if poll and state in {"RUNNING", "PENDING", "CONFIGURING", "COMPLETING", "SUSPENDED"}:
                pending = True
                continue
            raise ValueError(f"job {job} has unfinished accounting ({state})")
        elapsed = int(row["ElapsedRaw"])
        tres = dict(v.split("=", 1) for v in row["AllocTRES"].split(",") if "=" in v)
        gpus = int(tres.get("gres/gpu", 0)) or sum(
            int(v) for k, v in tres.items() if k.startswith("gres/gpu:")
        )
        if elapsed < 0 or (elapsed and gpus <= 0):
            raise ValueError(f"invalid elapsed time or GPU allocation for job {job}")
        seconds[owners[job]] += elapsed * gpus
    if pending or (poll and seen != owners.keys()):
        # A new allocation can take a few minutes to appear in sacct.
        return None
    if seen != owners.keys() or not all(seconds.values()):
        raise ValueError("incomplete accounting for registered jobs")
    return {arm: n / 3600 for arm, n in seconds.items()}


def verify_finals(pack, geo, runs, arms):
    import torch
    from model import Preset

    manifest = json.loads((pack / "manifest.json").read_text())
    selection = manifest["selection"]
    options = selection["settings"]
    split = manifest["splits"]["train"]
    version = pack_loss_version(manifest)
    if (
        selection["kind"] != "production"
        or options["loss_version"] != version
        or not 0 < selection["hours_per_arm"] <= 400
    ):
        raise ValueError("follow-up requires a current production cohort")
    settings = check_model_settings(manifest)
    expected = dict(
        pack=sha256(pack / "manifest.json"),
        geo=sha256(geo / "manifest.json"),
        batch=options["batch"],
        seed=7,
        tokens=split["tokens"],
        loss_version=version,
        length_group=LENGTH_GROUP,
        preset=Preset.for_size(settings["model_size"], settings["max_length"]).to_dict(),
    )
    if settings["model_size"] != DEFAULT_MODEL_SIZE:
        expected["peak_lr"] = settings["peak_lr"]
    if options.get("compile"):
        expected["compile"] = True
    blocks = compile_mode(options["gpu"], options.get("compile", False)) == "blocks"
    if options.get("compile_mode") != ("blocks" if blocks else None):
        raise ValueError("production compiler path differs from calibration")
    if blocks:
        expected["compile_mode"] = "blocks"
    if options.get("gpus", 1) > 1:
        expected["world_size"] = options["gpus"]
    position = None
    for arm in arms:
        ck = torch.load(
            runs / "train" / arm / "final.pt", map_location="meta", weights_only=True, mmap=True
        )
        signature = dict(ck["signature"])
        if arm in ("joint", "distance") and signature.pop("distance_mode", None) != "full":
            raise ValueError("expected full distances")
        signature.pop("pairs", None)  # inactive sampling option
        p = ck["position"]
        if (
            signature != dict(expected, arm=arm)
            or not ck["model_state_dict"]
            or p[1] != split["tokens"]
            or p[4] != split["rows"]
            or (position is not None and p != position)
        ):
            raise ValueError(f"unmatched or incomplete {arm} training")
        position = p


def next_arm(pack, geo, runs):
    # A registered chain owns its arm even before the first job starts.
    arms = PRIMARY
    for arm in OPTIONAL:
        dest = runs / "train" / arm
        if (dest / "submissions.tsv").exists():
            if arm == "tokens" and "distance" not in arms:
                raise ValueError("missing distance ledger")
            arms += (arm,)
        elif (dest / "final.pt").exists() or (dest / "latest.pt").exists():
            raise ValueError(f"unaccounted {arm} checkpoint")
    owners = owners_for(runs, arms)
    raw = subprocess.check_output(
        [
            "sacct",
            "-XP",
            "--duplicates",
            "-j",
            ",".join(owners),
            "--format=JobIDRaw,ElapsedRaw,AllocTRES%180,State",
        ],
        text=True,
    )
    totals = accounted_hours(owners, raw.splitlines(), poll=True)
    if totals is None:
        return "waiting"
    verify_finals(pack, geo, runs, arms)
    (runs / f"accounting-{arms[-1]}.psv").write_text(raw)
    print("Completed GPU-hours", json.dumps(totals), file=sys.stderr)
    if len(arms) == 4 or max(totals.values()) > LIMIT:
        return "done"
    return OPTIONAL[len(arms) - 2]


if __name__ == "__main__":
    print(next_arm(*map(Path, sys.argv[1:])))
