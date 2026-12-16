"""Offline CPU checks for the batch sweep, fake Slurm, and the frozen production plan."""

import csv
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from unittest.mock import patch

import numpy as np

import sweep
from batches import Corpus
from cohort import preferred_layout
from fetch import sha256
from smoke import uniref_fixture

HERE = Path(__file__).resolve().parent


def fake_trial(folder, pack, geo, row, minutes):
    # Synthetic measurements only. An unsafe candidate is deliberately fastest.
    g, n = row["gpus"], row["per_gpu"]
    assert row["batch"] == g * n
    if n >= 65536:
        return "oom"
    if row["stage"] == "confirm-4" and row["trial"] == "final":
        return "timeout"
    if row["compile"] and n == 4096:
        return "failed"
    fraction = 0.91 if n == 32768 else 0.90
    rate = {4096: 75, 8192: 94, 16384: 100, 32768: 300}[n] * g
    if row["compile"]:
        rate *= 1.25
    if row["arm"] == "mlm":
        rate *= 1.5
    if g == 2:
        rate *= 1.03
    start = 2 * row["batch"]
    interval = round(60 * rate)
    data = dict(
        **sweep.identify(pack, geo),
        arm=row["arm"],
        batch=row["batch"],
        compile=row["compile"],
        gpus=g,
        gpu="fixture",
        tiny=False,
        device="cuda",
        distance_mode="full",
        tokens=start + 6 * interval,
        stress_tokens=start,
        steps=30,
        peak_fraction=fraction,
        peak_allocated_gib=64,
        peak_reserved_gib=80 * fraction,
        elapsed_seconds=3 + 6 * interval / rate,
    )
    sweep.write(folder / "calibration.json", data)
    (folder / "steps.jsonl").write_text(
        "".join(
            json.dumps(dict(tokens=start + i * interval, tokens_s=rate if i > 3 else 1)) + "\n"
            for i in range(1, 7)
        )
    )
    return "completed"


def main():
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        pool = uniref_fixture(root)
        screen, cal, runs, prod = (root / x for x in ("screen", "cal", "runs", "prod"))
        screen.mkdir()
        np.save(screen / "blocked.npy", np.array([], dtype=int))
        sweep.write(
            screen / "manifest.json",
            dict(
                pool=sha256(pool / "manifest.json"),
                catalog="fixture",
                blocked_sha256=sha256(screen / "blocked.npy"),
            ),
        )
        geo = cal / "geometry"
        logs = runs / "calibrate"

        with patch.object(sweep, "HERE", root):
            stub_train = root / "train.py"
            row = dict(gpus=1, arm="joint", batch=4096, compile=False)
            stub_train.write_text('raise RuntimeError("CUDA out of memory")')
            assert sweep.launch(root, cal, geo, row, 3) == "oom"
            stub_train.write_text('raise RuntimeError("compilation failed")')
            assert sweep.launch(root, cal, geo, row, 3) == "failed"

        # Use only the local stand-in, even on a machine with a live Slurm client.
        stub = root / "sbatch"
        stub.write_text("""#!/bin/bash
echo "$MODE $ARM $GPUS $PADDED_TOKENS $*" >> "$RUNS/jobs"
wc -l < "$RUNS/jobs"
""")
        stub.chmod(0o700)
        env = dict(
            os.environ,
            PATH=str(root) + ":" + os.environ["PATH"],
            PADDED_TOKENS="111",
            TRAIN_PASSES="1",
            LAYOUTS="",
        )

        def run(*cmd, fail=False):
            p = subprocess.run(
                list(map(str, cmd)), env=env, capture_output=True, text=True, cwd=HERE
            )
            assert bool(p.returncode) == fail, p.stderr + p.stdout
            return p

        run(sys.executable, "cohort.py", pool, screen, cal, "--calibration-size", 100000)
        run(
            sys.executable,
            "train.py",
            cal,
            root / "cpu",
            "--device",
            "cpu",
            "--tiny",
            "--arm",
            "joint",
            "--tokens",
            10**12,
            "--padded-tokens",
            1024,
            "--chunk-steps",
            20,
            "--log-every",
            5,
            "--save-every",
            1,
            "--calibration",
            "--sweep",
        )
        cpu = sweep.read(root / "cpu/calibration.json")
        assert cpu["stress_tokens"] == 2048 and cpu["steps"] == 20
        assert not list((root / "cpu").glob("*.pt"))
        cmd = "bash", "submit.sh", "calibrate", "test", cal, geo, runs
        run(*cmd)
        run(*cmd, fail=True)
        jobs = (runs / "jobs").read_text().splitlines()
        assert len(jobs) == 4 and all("--dependency=afterok:1" in j for j in jobs[1:])
        reservations = (logs / "submissions.tsv").read_text().splitlines()
        assert (
            sum(int(g) * int(m) for _, g, m in (line.split() for line in reservations)) == 18 * 60
        )
        assert all(
            f"--time={m} " in job and f"--gpus-per-node={g} " in job
            for (_, g, m), job in zip((line.split() for line in reservations), jobs)
        )

        freeze = sys.executable, "cohort.py", pool, screen, prod, "--calibration", logs
        with patch("sweep.launch", side_effect=fake_trial):
            sweep.stage(logs, cal, geo, 1, True)
            scan = sweep.read(logs / "scan/done.json")
            assert sum(r["status"] == "oom" for r in scan) == 2
            assert not any(r["per_gpu"] == 131072 for r in scan)
            assert sum(r["status"] == "low_headroom" for r in scan) == 2
            assert sweep.choose(scan)["per_gpu"] == 16384 and sweep.choose(scan)["compile"]
            for g in (1, 2):
                sweep.stage(logs, cal, geo, g)
            assert "incomplete sweep" in run(*freeze, fail=True).stderr
            sweep.stage(logs, cal, geo, 4)
        run(sys.executable, "sweep.py", "report", logs)
        run(*freeze)
        plan = sweep.read(prod / "manifest.json")["selection"]
        assert len(plan["layouts"]) == 2
        assert plan["settings"]["batch"] == 16384 and plan["settings"]["compile"]
        assert plan["settings"]["gpus"] == 1
        assert abs(plan["slower_arm_per_gpu_s"] - 125) < 1e-8
        assert plan["optimizer_updates"] == len(
            list(Corpus(prod, "train", prod / "geometry").batches(7, 0, 16384))
        )
        with (prod / "calibration.csv").open() as f:
            records = list(csv.DictReader(f))
        selected = [r for r in records if r["selected"] == "True"]
        assert len(selected) == 2 and {r["arm"] for r in selected} == {"joint", "mlm"}
        assert all(float(r["full_pool_gpu_h"]) > 0 for r in selected)
        assert any(r["status"] == "timeout" for r in records)
        run("bash", "submit.sh", "train", "test", prod, prod / "geometry", runs)
        training = (runs / "jobs").read_text().splitlines()[4:]
        assert training and all(" 1 16384 " in j for j in training)
        # Moving just outside the tolerance should change the winner.
        a, b = plan["layouts"]
        a["slower_arm_per_gpu_s"], b["slower_arm_per_gpu_s"] = 95, 100
        assert preferred_layout([a, b], None) == a
        a["slower_arm_per_gpu_s"] = 94
        assert preferred_layout([a, b], None) == b
        a["proteins"] += 1
        assert preferred_layout([a, b], 14) == a
        log = logs / "confirm-1/final/mlm/steps.jsonl"
        log.write_text(log.read_text() + "\n")
        assert (
            "changed or unsafe" in run(sys.executable, "sweep.py", "report", logs, fail=True).stderr
        )
        print(
            "PASS: 512 stress, 18 GPU-hour plan, OOM stops, headroom, screening, paired confirmation, production handoff"
        )


if __name__ == "__main__":
    main()
