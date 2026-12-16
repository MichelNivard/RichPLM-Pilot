"""Offline regression for holdout screening, cohort sizing and all four external evaluations."""

import csv
import json
import math
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
from benchmarks import AA, LOC
from fetch import sha256
from protocol import LOSS_VERSION
from smoke import uniref_fixture
from variant_eval import context_start

HERE = Path(__file__).resolve().parent


def run(*args, stdout=None):
    subprocess.run(
        [sys.executable, HERE / (args[0] + ".py"), *map(str, args[1:])],
        check=True,
        stdout=stdout,
        env={
            **os.environ,
            "OPENBLAS_NUM_THREADS": "1",
            "OMP_NUM_THREADS": "1",
            "MKL_NUM_THREADS": "1",
        },
    )


def fixture_catalog(root, exact, near):
    rng = np.random.default_rng(42)

    def seq(n):
        return "".join(rng.choice(list(AA), n))

    held = {exact, near}
    rows = []
    variants = []
    assays = []

    def add(task, split, ident, s, label, group=""):
        rows.append((task, split, ident, s, label, group))
        if split.startswith("test"):
            held.add(s)

    for i, (length, ctx, pos) in enumerate(
        [
            (47, "full", [1, 7, 9]),
            (535, "one_window", [360, 425, 500]),
            (800, "multi_window", [1, 320, 799]),
        ]
    ):
        s = seq(length)
        name = str(i)
        add("dms", "test", name, s, "Activity", name)
        assays.append((name, name, "Activity", length, ctx, min(pos), max(pos), 6, 1))
        for p in pos:
            for j in (1, 2):
                variants.append((name, p, AA[(AA.index(s[p - 1]) + j) % 20], 0.14 * p + j))
    ec1 = seq(80)
    ec2 = seq(85)
    for name, s, label in (("r1", ec1, "1.2.3.4"), ("r2", ec2, "2.2.2.2")):
        add("ec", "train", name, s, label)
    add("ec", "test", "q1", ec1[:-2] + "AA", "1.2.3.4")
    add("ec", "test", "q2", seq(525), "2.2.2.2")
    for j in range(12):
        add(
            "loc",
            "train",
            str(j),
            seq(50 + j),
            ";".join(k for i, k in enumerate(LOC) if (j + i) % 2),
            "0",
        )
    for j in range(6):
        add(
            "loc",
            "test",
            str(j),
            seq(52 + j),
            ";".join(k for i, k in enumerate(LOC) if (j + i) % 2),
        )
    for j in range(6):
        add("tape", "train", str(j), seq(36 + j), str(j))
    for j, s in enumerate((exact, near)):
        add("tape", "test_fold_holdout", str(j), s, str(j))
    root.mkdir()
    for name, header, data in (
        ("proteins.tsv", "task split id sequence label group", rows),
        ("assays.tsv", "assay protein category length context first last singles in_panel", assays),
        ("variants.tsv", "assay position alternate score", variants),
    ):
        with (root / name).open("w") as f:
            w = csv.writer(f, delimiter="\t")
            w.writerow(header.split())
            w.writerows(data)
    with (root / "holdout.fasta").open("w") as f:
        for i, s in enumerate(sorted(held)):
            f.write(f">{i}\n{s}\n")
    (root / "manifest.json").write_text(
        json.dumps({"files": {f.name: sha256(f) for f in root.iterdir()}})
    )


def main():
    with tempfile.TemporaryDirectory() as t:
        root = Path(t)
        pool = uniref_fixture(root)
        screen = root / "screen"
        catalog = root / "catalog"
        seqs = (pool / "train.fasta").read_text().splitlines()[1::2]
        near = seqs[1][:-1] + ("C" if seqs[1][-1] == "A" else "A")
        fixture_catalog(catalog, seqs[0], near)
        run("screen", pool, catalog, screen, "--threads", 1)
        blocked = np.load(screen / "blocked.npy")
        assert 0 in blocked and 1 in blocked
        cal = root / "cal"
        run("cohort", pool, screen, cal, "--calibration-size", 23)
        source = json.loads((cal / "manifest.json").read_text())["selection"]["source"]
        geo = cal / "geometry"
        cal_logs = root / "logs"
        # Synthetic rates exercise planning only. No H100 performance is inferred from this test.
        for arm, rate in (("mlm", 1.5), ("joint", 1.0)):
            d = cal_logs / arm
            d.mkdir(parents=True)
            (d / "calibration.json").write_text(
                json.dumps(
                    dict(
                        arm=arm,
                        tiny=False,
                        device="cuda",
                        cohort_source=source,
                        pack=sha256(cal / "manifest.json"),
                        geo=sha256(geo / "manifest.json"),
                        batch=512,
                        loss_version=LOSS_VERSION,
                        gpu="fixture",
                        distance_mode="full",
                    )
                )
            )
            (d / "steps.jsonl").write_text(
                "".join(json.dumps(dict(tokens=i * 100, tokens_s=rate)) + "\n" for i in range(1, 8))
            )
        prod = root / "prod"
        run(
            "cohort",
            pool,
            screen,
            prod,
            "--calibration",
            cal_logs,
            "--hours-per-arm",
            0.25,
            "--efficiency",
            1,
        )
        manifest = json.loads((prod / "manifest.json").read_text())
        tr = manifest["splits"]["train"]
        selected = np.fromfile(prod / "source_rows.bin", dtype="<i4")
        offs = np.fromfile(pool / "train/offsets.bin", dtype="<i8")
        order = np.setdiff1d(np.arange(len(offs) - 1, dtype=np.int32), blocked)
        np.random.default_rng(7).shuffle(order)
        np.testing.assert_array_equal(selected, np.sort(order[: len(selected)]))
        assert tr["tokens"] <= 900 < tr["tokens"] + np.diff(offs)[order[len(selected)]]
        assert tr["tokens"] == int(np.diff(offs)[selected].sum()) and tr["rows"] == len(selected)
        assert not set(selected) & set(blocked) and source == manifest["selection"]["source"]
        # At a fixed GPU-hour budget a sublinear layout loses corpus size. With
        # a tight calendar deadline the faster multi-GPU layout can win instead.
        import shutil

        layouts = root / "layouts"
        for gpus, factor in ((1, 1.0), (2, 1.8), (4, 3.2)):
            base = layouts / f"gpu-{gpus}"
            shutil.copytree(cal_logs, base)
            for arm in ("mlm", "joint"):
                record = base / arm / "calibration.json"
                record.write_text(json.dumps({**json.loads(record.read_text()), "gpus": gpus}))
                log = base / arm / "steps.jsonl"
                lines = [json.loads(line) for line in log.read_text().splitlines()]
                log.write_text(
                    "".join(
                        json.dumps({**row, "tokens_s": row["tokens_s"] * factor}) + "\n"
                        for row in lines
                    )
                )
        (layouts / "layouts.txt").write_text("1 2 4")
        for label, expected_gpus, args in (
            ("allocation", 1, []),
            ("deadline", 4, ["--wall-days", "0.005", "--queue-hours-per-job", "0.02"]),
        ):
            target = root / label
            run(
                "cohort",
                pool,
                screen,
                target,
                "--calibration",
                layouts,
                "--hours-per-arm",
                0.25,
                "--efficiency",
                1,
                *args,
            )
            choice = json.loads((target / "manifest.json").read_text())["selection"]
            assert choice["settings"]["gpus"] == expected_gpus and len(choice["layouts"]) == 3
            assert max(choice["projected_hours_by_arm"].values()) <= 0.25
            if args:
                assert max(choice["projected_calendar_hours_by_arm"].values()) <= 0.005 * 24
        # A speedup must pay for a fresh compilation on each Slurm segment.
        compiled = layouts / "gpu-1-compiled"
        shutil.copytree(layouts / "gpu-1", compiled)
        (layouts / "layouts.txt").write_text("1 1-compiled")
        for arm in ("mlm", "joint"):
            log = compiled / arm / "steps.jsonl"
            rows = [json.loads(line) for line in log.read_text().splitlines()]
            log.write_text(
                "".join(json.dumps({**row, "tokens_s": 2 * row["tokens_s"]}) + "\n" for row in rows)
            )
        for warmup, wins in ((10, True), (600, False)):
            for arm in ("mlm", "joint"):
                record = compiled / arm / "calibration.json"
                rate = json.loads((record.parent / "steps.jsonl").read_text().splitlines()[0])[
                    "tokens_s"
                ]
                data = json.loads(record.read_text())
                data.update(compile=True, tokens=700, elapsed_seconds=warmup + 700 / rate)
                record.write_text(json.dumps(data))
            target = root / f"choice-{warmup}"
            run(
                "cohort",
                pool,
                screen,
                target,
                "--calibration",
                layouts,
                "--hours-per-arm",
                0.25,
                "--efficiency",
                1,
            )
            choice = json.loads((target / "manifest.json").read_text())["selection"]
            assert choice["settings"]["compile"] is wins
            assert max(choice["projected_hours_by_arm"].values()) <= 0.25
        from batches import Corpus

        prod_geo = prod / "geometry"
        valid = Corpus(prod, "valid", prod_geo)
        aa, mask, ss, xyz, cs = valid.get(np.array([0]), True, True, "cpu", want_cs219=True)
        assert ss[0, 0] == cs[0, 0] == -100 and cs[0, 1] == 0
        assert xyz[0, 0].isnan().all() and xyz[0, 1].isfinite().all()
        for _arm in ("mlm", "joint"):
            production = Corpus(prod, "train", prod_geo)
            visited = np.concatenate(list(production.batches(7, 0, 512)))
            np.testing.assert_array_equal(np.sort(visited), np.arange(tr["rows"]))
            assert production.length[visited].sum() == tr["tokens"]
            original = Corpus(pool, "train")
            for i, j in enumerate(selected):
                np.testing.assert_array_equal(
                    production.aa[production.off[i] : production.off[i + 1]],
                    original.aa[original.off[j] : original.off[j + 1]],
                )
        run("external", "sequence-baseline", catalog, root / "ec.json", "--threads", 1)
        count = json.loads((cal / "manifest.json").read_text())["splits"]["train"]["tokens"]
        for arm in ("mlm", "joint", "distance", "tokens"):
            run(
                "train",
                cal,
                root / arm,
                "--arm",
                arm,
                "--geometry",
                geo,
                "--tokens",
                count,
                "--padded-tokens",
                512,
                "--device",
                "cpu",
                "--tiny",
            )
            for task in ("ec", "dms", "loc", "tape"):
                run(
                    "external",
                    "score",
                    task,
                    catalog,
                    cal,
                    root / arm / "final.pt",
                    root / task / arm,
                    "--device",
                    "cpu",
                    *(["--baseline", root / "ec.json"] if task == "ec" else []),
                )
        for task in ("ec", "dms", "loc", "tape"):
            out = root / (task + ".report")
            with out.open("w") as f:
                run(
                    "external",
                    "compare",
                    task,
                    root / task / "mlm",
                    root / task / "joint",
                    stdout=f,
                )
            assert json.loads(out.read_text())
        # Exercise the end-user report on the final models and all four external tasks.
        runs = root / "runs"
        (runs / "train").mkdir(parents=True)
        for i, arm in enumerate(("mlm", "joint", "distance", "tokens")):
            (runs / "train" / arm).symlink_to(root / arm, target_is_directory=True)
            (root / arm / "submissions.tsv").write_text(f"{i + 1}\t2\t60\n")
        (runs / "external").symlink_to(root, target_is_directory=True)
        acct = root / "accounting.psv"
        acct.write_text(
            "JobIDRaw|ElapsedRaw|AllocTRES|State\n1|1800|gres/gpu=2|COMPLETED\n2|2700|gres/gpu:h100=2|COMPLETED\n3|1800|gres/gpu=2|COMPLETED\n4|1800|gres/gpu=2|COMPLETED\n"
        )
        run("allocation_report", runs, "--curves-only")
        run("allocation_report", runs, "--sacct-file", acct)
        for arm in ("distance", "tokens"):
            run("allocation_report", runs, "--arm", arm, "--sacct-file", acct)
            extra = runs / ("allocation-report-" + arm)
            for name in ("validation_loss.csv", "external_results.csv"):
                with (extra / name).open() as f:
                    assert arm + "_minus_mlm" in csv.DictReader(f).fieldnames
            assert arm in json.loads((extra / "dms_paired.json").read_text())["full"]
        bundle = runs / "allocation-report"
        assert (bundle / "validation_loss.pdf").stat().st_size > 1000
        assert (bundle / "validation_loss.png").read_bytes()[:4] == b"\x89PNG"
        with (bundle / "external_results.csv").open() as f:
            assert {r["task"] for r in csv.DictReader(f)} == {"ec", "dms", "loc", "tape"}
        report = (bundle / "report.md").read_text()
        assert (
            "| Sequence only | 1.00 |" in report
            and "| Sequence + structure + CS219 | 1.50 |" in report
        )
        d = json.loads((root / "dms.report").read_text())
        assert set(d) == {"full", "one_window", "multi_window", "full_activity"}
        assert all(math.isfinite(r["difference"]) for r in d.values())
        assert context_start(800, 798, 0, 798) == 288
        print(
            "PASS: real CPU homology search, exact residue budget, frozen cohorts, four paired evaluations and long-sequence windows"
        )


if __name__ == "__main__":
    main()
