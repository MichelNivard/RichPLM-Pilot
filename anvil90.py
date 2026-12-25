"""Plan, calibrate, run one time slice or review one matched UniRef90 size."""
import argparse
import json
import math
import os
import re
from pathlib import Path
import shlex
import subprocess
import sys

from fetch import sha256
from protocol import LOSS_COUNTS, RUN_CONTEXT, model_batch, model_peak_lr, speedrun_settings
from uniref90 import DATASET, REVISION, ROWS

HERE = Path(__file__).resolve().parent
VALID = 5000
WINDOW = 46  # hours inside a 48-hour reservation
# See README for the length sample, measurements and extrapolations.
TOKENS = {512: 39.56e9, 768: 42.52e9, 1024: 43.42e9}
# Eight-loss H200 Muon trials, in non-padding residues/s. At 100m the
# packed proxy is muon-nodrop, the mixed run is engram-groups-mixed.
# The other trials used the original (smaller) batches. Recover the 400m
# and 1b packed rates from the reported mixed/packed throughput ratios.
PACKED_H200 = {"100m": 282_385_238 / 686.001, "400m": 142_782 / 1.126,
               "600m": 79_413, "1b": 51_984 / 1.166}
MIXED_H200 = {"100m": 282_385_238 / 627.306, "400m": 142_782,
              "600m": 93_028, "1b": 51_984}
# Measured with selective FP8. Transferring the gains to BF16 is an estimate.
BATCH_GAIN = {"400m": 1.096, "600m": 1.107, "1b": 1.169}


def rates(size, backend="packed", batch=None):
    """Use one eight-loss proxy for all arms until per-arm H100 calibration."""
    mixed = backend == "mixed"
    speed = (MIXED_H200 if mixed else PACKED_H200)[size]
    if size in BATCH_GAIN and (batch is None or batch >= model_batch(size)):
        # Direct 1b retest with the selected AdamW peak supersedes the ratio.
        speed = 61_373 if mixed and size == "1b" else speed * BATCH_GAIN[size]
    return dict.fromkeys(LOSS_COUNTS, speed)


def estimate(tokens, speeds, factor=1.0):
    raw = [tokens / (speeds[k] * factor * 3600) for k in LOSS_COUNTS]
    # Ten percent for operational overhead and time lost within reservations.
    planned = [h * 1.10 for h in raw]
    return raw, [math.ceil(h / WINDOW) for h in planned], sum(planned) + 3 * (0.5 + 2)


def read(path):
    return json.loads(path.read_text())


def verify_pack(pack, context):
    m = read(pack / "manifest.json")
    splits = m["splits"]
    if (m["dataset"] != DATASET or m["revision"] != REVISION or m["max_length"] != context
            or splits["valid"]["proteins"] != VALID or splits["train"]["proteins"] != ROWS - VALID
            or read(pack / "geometry/manifest.json")["pack_sha256"] != sha256(pack / "manifest.json")):
        raise ValueError("expected the complete pinned UniRef90 pack at this context")
    return splits["train"]["tokens"]


def measure(path, size, batch, k, pack, backend="packed"):
    """Use elapsed intervals after two stress batches and the first 100 steps."""
    trial = read(path / "calibration.json")
    expected = dict(model_size=size, max_length=RUN_CONTEXT[size], batch=batch, losses=k,
                    pack=sha256(pack / "manifest.json"), geo=sha256(pack / "geometry/manifest.json"),
                    device="cuda", gpus=1, tiny=False, compile=backend != "mixed",
                    compile_mode="blocks" if backend != "mixed" else None,
                    distance_mode="full", peak_lr=model_peak_lr(size), **speedrun_settings(size, backend))
    if ("H100" not in trial["gpu"] or any(trial.get(f) != v for f, v in expected.items())
            or not 0 < trial["peak_fraction"] <= 0.90):
        raise ValueError(f"{path} needs fresh matching H100 calibration for {backend} and 10% memory headroom")
    intervals = [json.loads(line) for line in (path / "steps.jsonl").read_text().splitlines()]
    tokens = seconds = previous = 0
    for row in intervals:
        delta = row["tokens"] - previous
        previous = row["tokens"]
        if row["step"] > 100:
            tokens += delta
            seconds += delta / row["tokens_s"]
    if (not intervals or intervals[-1]["step"] < 200 or tokens <= 0
            or not math.isfinite(seconds) or seconds <= 0):
        raise ValueError(f"{path} has too little usable calibration data")
    return tokens / seconds


def plan(args):
    print("Size  ctx  real B    GPU-h 1 / 5 / 8    jobs 1/5/8    stage h   cumulative h   rates")
    cumulative = 0
    used_proxy = False
    for size, ctx in RUN_CONTEXT.items():
        pack = args.root / f"pack-{ctx}"
        batch = args.batch if size == args.size and args.batch else model_batch(size)
        has_pack = (pack / "manifest.json").is_file()
        tokens = verify_pack(pack, ctx) if has_pack else TOKENS[ctx]
        cal = args.root / size / f"cal-{batch}"
        if has_pack and all((cal / str(k) / "calibration.json").exists() for k in LOSS_COUNTS):
            speeds = {k: measure(cal / str(k), size, batch, k, pack, args.backend) for k in LOSS_COUNTS}
            source = "H100 observed"
        else:
            used_proxy = True
            speeds = rates(size, args.backend, batch)
            proxy = "mixed" if args.backend == "mixed" else "packed"
            source = f"H200 Muon {proxy} estimate (~{speeds[8]:,.0f} residues/s)"
            if batch != model_batch(size):
                source += ", custom batch proxy"
            if has_pack:
                source += ", exact pack"
        raw, jobs, stage = estimate(tokens, speeds, args.speed_factor)
        cumulative += stage
        hours = " / ".join(f"{h:5.1f}" for h in raw)
        chunks = "/".join(map(str, jobs))
        print(f"{size:5} {ctx:4} {tokens / 1e9:7.2f}  {hours}   {chunks:>7}   "
              f"{stage:8.1f}     {cumulative:8.1f}     {source}")
    if used_proxy:
        print("H200 estimates use eight-loss rates for all arms until H100 calibration.")
        if args.backend != "mixed":
            print("Packed BF16 assumes the larger batches give the same gains as mixed precision.")
        if args.backend == "native":
            print("Native BF16 is unmeasured. The packed proxy may overstate native throughput.")
    if args.speed_factor != 1.0:
        print(f"Hours and jobs use {args.speed_factor:g} times the reference rates, including H100 observations.")
    print("Stage includes 10% training margin plus 7.5 GPU-h for calibration and probes.")
    print("Cumulative assumes every size in order. Queue, CPU prep and manual pauses are separate.")


def review(run, pack, tokens):
    reference = None
    print("losses  proteins    tokens   panel MLM   probe contact P@L/5   probe 3Di   probe CS219")
    for k in LOSS_COUNTS:
        path = run / str(k)
        curve = read(path / "validation_curve.json")
        point = curve["points"][-1]
        sig = curve["signature"]
        if not (path / "final.pt").exists() or (point["tokens"], point["proteins"]) != (tokens, ROWS - VALID):
            raise ValueError(f"incomplete training for {k} losses")
        score = read(run / "eval" / str(k) / "summary.json")
        if (score["losses"] != k or sig["losses"] != k or score["pack"] != sha256(pack / "manifest.json")
                or score["pack"] != sig["pack"] or score["train_position"][1] != tokens
                or score["train_position"][4] != ROWS - VALID or score["split"] != "valid_score_half"):
            raise ValueError("wrong evaluation or training data")
        common = (curve["mask_hash"], score["mask_hash"], score["training_stream"],
                  score["probe_steps"], score["train_position"])
        if reference is not None and common != reference:
            raise ValueError("unmatched masks, probes or training stream")
        reference = common
        print(k, point["proteins"], point["tokens"], point["masked_nll"],
              score["macro_contact_precision"], score["macro_3di"], score["macro_cs219"])
    print("Pause here. Review curves, probe results and mybalance before selecting another size.")


def commands(args):
    """Prepare a single wave of jobs. A later wave requires a new invocation."""
    size, root = args.size, args.root
    batch = args.batch or model_batch(size)
    context = RUN_CONTEXT[size]
    pack, run = root / f"pack-{context}", root / size
    cal = run / f"cal-{batch}"
    if batch < context:
        raise ValueError("batch must hold at least one full context")
    if args.action == "pack":
        if (pack / "geometry/manifest.json").is_file():
            verify_pack(pack, context)
            return
        yield "cpu", pack, "48:00:00", ["uniref90.py", pack, "--context", context, "--valid", VALID]
        return
    tokens = verify_pack(pack, context)
    if args.action == "review":
        review(run, pack, tokens)
        return
    if args.action in ("calibrate", "train"):
        muon_peak = speedrun_settings(size, args.backend)["muon_peak"]
        print(f"{size} context={context} batch={batch} AdamW={model_peak_lr(size):g} Muon={muon_peak:g}")
    if args.action == "train":
        for k in LOSS_COUNTS:
            curve = run / str(k) / "validation_curve.json"
            if curve.exists():
                sig = read(curve)["signature"]
                if (sig["losses"] != k or sig["batch"] != batch
                        or (size != "100m" and sig.get("peak_lr") != model_peak_lr(size))
                        or sig["pack"] != sha256(pack / "manifest.json")
                        or any(sig.get(key) != value for key, value in
                               speedrun_settings(size, args.backend).items())):
                    raise ValueError(f"{curve} already uses another configuration")
        measured = {k: measure(cal / str(k), size, batch, k, pack, args.backend) for k in LOSS_COUNTS}
        raw, jobs, total = estimate(tokens, measured)
        print("H100 real residues/s", {k: round(v) for k, v in measured.items()})
        print("One pass hours", [round(h, 1) for h in raw], "jobs", jobs, "stage GPU-h", round(total, 1))
    if args.action == "evaluate" and not all((run / str(k) / "final.pt").exists() for k in LOSS_COUNTS):
        raise ValueError("finish all three arms of this size before evaluation")
    for k in LOSS_COUNTS:
        folder = run / str(k)
        if args.action == "evaluate":
            out = run / "eval" / str(k)
            if not (out / "summary.json").exists():
                yield k, out, "02:00:00", ["evaluate.py", pack, pack / "geometry", folder / "final.pt", out]
            continue
        sweep = args.action == "calibrate"
        out = cal / str(k) if sweep else folder
        marker = "calibration.json" if sweep else "final.pt"
        if (out / marker).exists():
            if sweep:
                measure(out, size, batch, k, pack, args.backend)
            continue
        if sweep and (out / "steps.jsonl").exists():
            raise ValueError(f"move aside interrupted calibration {out} before retrying")
        if not sweep and (out / "steps.jsonl").exists() and not (out / "latest.pt").exists():
            raise ValueError(f"missing resumable state in {out}. Inspect before restarting")
        options = (["--sweep", "--calibration", "--minutes", 20, "--log-every", 20] if sweep
                   else ["--minutes", WINDOW * 60, "--save-every", 4000, "--log-every", 100])
        yield k, out, "00:30:00" if sweep else "48:00:00", [
            "train.py", pack, out, "--losses", k, "--model-size", size, "--padded-tokens", batch,
            "--backend", args.backend, *([] if args.backend == "mixed" else ["--compile"]), *options,
        ]


def submit(cmd, log, execute):
    cmd = list(map(str, cmd))
    print(shlex.join(cmd), flush=True)
    if not execute:
        return None
    log.mkdir(parents=True, exist_ok=True)
    # Use a login on shared home. Keep token strings out of Slurm's environment.
    env = {k: v for k, v in os.environ.items() if k not in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN")}
    job = subprocess.run(cmd, check=True, stdout=subprocess.PIPE, text=True, env=env)
    print(job.stdout.strip(), flush=True)
    return job.stdout.strip().split(";")[0]


def upload_job(args, repo, visibility, account, log, dependencies):
    """One CPU writer per wave, even if an individual sibling job failed."""
    cmd = ["sbatch", "--parsable", "--account", account, "--partition", "shared",
           "--nodes=1", "--ntasks=1", "--cpus-per-task=4", "--mem=8G",
           "--time=02:00:00", "--job-name", f"r90-upload-{args.size}",
           "--output", log / "%x-%j.log"]
    if dependencies:
        if not all(n.isdigit() for n in dependencies):
            raise RuntimeError("Missing Slurm job ID. Use the independent upload command after training.")
        cmd.append("--dependency=afterany:" + ":".join(dependencies))
    elif not args.execute and args.action != "upload":
        cmd.append("--dependency=afterany:WAVE_JOB_IDS")
    cmd.extend([HERE / "uniref90.sbatch", args.root / args.size / "hub", sys.executable, "-u",
                HERE / "hf_upload.py", "--root", args.root, "--size", args.size,
                "--repo", repo, "--visibility", visibility, "--execute"])
    submit(cmd, log, args.execute)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("plan", "pack", "calibrate", "train", "evaluate", "review", "upload"),
                        default="plan", nargs="?")
    parser.add_argument("--root", type=Path, default=Path("work/uniref90"))
    parser.add_argument("--size", choices=RUN_CONTEXT, default="100m")
    parser.add_argument("--backend", choices=("packed", "native", "mixed"), default="packed",
                        help="use the same encoder execution for calibration, plan and training")
    parser.add_argument("--batch", type=int, help="override this size's padded batch in calibration and training")
    parser.add_argument("--speed-factor", type=float, default=1.0, help="plan only, throughput multiplier")
    parser.add_argument("--account", help="CPU account for pack, AI account for compute")
    parser.add_argument("--hf-repo", default=os.environ.get("RICHPLM_HF_REPO"),
                        help="existing Hugging Face model repo (owner/name) for automatic uploads")
    parser.add_argument("--hf-visibility", choices=("public", "private"),
                        default=os.environ.get("RICHPLM_HF_VISIBILITY", "public"))
    parser.add_argument("--cpu-account", default=os.environ.get("CPU_ACCOUNT"),
                        help="shared partition account for the dependent upload job")
    parser.add_argument("--execute", action="store_true", help="actually submit this phase")
    args = parser.parse_args()
    args.root = args.root.resolve()
    if args.batch is not None and args.batch <= 0:
        parser.error("--batch must be positive")
    if not math.isfinite(args.speed_factor) or args.speed_factor <= 0:
        parser.error("--speed-factor must be positive")
    if args.action == "plan":
        return plan(args)
    if not args.account and args.action != "review":
        parser.error("supply --account")
    log = args.root / "logs"
    auto = args.action in ("train", "evaluate") and bool(args.hf_repo)
    if auto or args.action == "upload":
        if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.-]*/[a-zA-Z0-9][a-zA-Z0-9_.-]*", args.hf_repo or ""):
            parser.error("set RICHPLM_HF_REPO to the existing owner/model-name")
        if args.hf_visibility not in ("public", "private"):
            parser.error("RICHPLM_HF_VISIBILITY must be public or private")
        if auto and not args.cpu_account:
            parser.error("export CPU_ACCOUNT or pass --cpu-account for Hub uploads")
    if args.action == "upload":
        if not (args.root / args.size).is_dir():
            parser.error("missing run directory, check --root and --size")
        upload_job(args, args.hf_repo, args.hf_visibility, args.account, log, [])
        if not args.execute:
            print("Dry run. Add --execute to submit the CPU upload.")
        return
    try:
        jobs = list(commands(args))
    except FileNotFoundError as exc:
        parser.error(f"missing {exc.filename}. Check the previous phase and --root")
    except ValueError as exc:
        parser.error(str(exc))
    if not jobs and args.action != "review":
        print("All requested outputs already exist. No submission.")
    if jobs and args.action in ("train", "evaluate") and not auto:
        print("Local output only. Set RICHPLM_HF_REPO to enable Hub uploads.")
    dependencies = []
    for k, out, wall, command in jobs:
        gpu = k != "cpu"
        cmd = ["sbatch", "--parsable", "--account", args.account, "--partition", "ai" if gpu else "shared",
               "--nodes=1", "--ntasks=1", "--cpus-per-task=8", "--mem=80G" if gpu else "--mem=16G",
               "--time", wall, "--job-name", f"r90-{args.action}-{args.size}-{k}",
               "--output", log / "%x-%j.log", *(["--gpus-per-node=1"] if gpu else []),
               HERE / "uniref90.sbatch", out, sys.executable, "-u", HERE / command[0], *command[1:]]
        job_id = submit(cmd, log, args.execute)
        if auto and args.execute:
            dependencies.append(job_id)
    if jobs and auto:
        upload_job(args, args.hf_repo, args.hf_visibility, args.cpu_account, log, dependencies)
    if jobs and not args.execute:
        print("Dry run. Add --execute to submit this wave only.")


if __name__ == "__main__":
    main()
