"""Offline CPU integration test. Generates disposable peptide geometry to test the wiring."""

import hashlib
import itertools
import json
import math
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import foldcomp
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch
from geometry import AA3
from evaluate import Probe
from objectives import LONG_RANGE, full_errors, protein_mean
from pack import PROST
from protocol import DEFAULT_CONTEXT

HERE = Path(__file__).resolve().parent


def uniref_fixture(root, *, long_length=700, context=DEFAULT_CONTEXT):
    """Make one offline shard with both holdouts, cropped chains and missing labels."""
    from fetch import sha256
    from pack import AA
    from uniref import build_pool

    rng = np.random.default_rng(42)
    sequences = ["".join(rng.choice(list(AA), size=32 + n % 24)) for n in range(48)]
    sequences.append("".join(rng.choice(list(AA), size=long_length)))
    needed = {0, 1}
    alphabet = bytes(ord(AA[i % 20]) for i in range(256))
    while needed:
        seq = rng.bytes(40).translate(alphabet).decode()
        bucket = int(hashlib.sha256(seq.encode()).hexdigest()[:16], 16) % 10000
        if bucket in needed:
            sequences.append(seq)
            needed.remove(bucket)
    lengths = [len(seq) for seq in sequences]
    shard = root / "part-000001.parquet"
    pq.write_table(
        pa.table(
            {
                "uniref30_id": [str(1000 + i) for i in range(len(lengths))],
                "representative_accession": [f"EXAMPLE{i}" for i in range(len(lengths))],
                "sequence": sequences,
                "sequence_sha256": [hashlib.sha256(seq.encode()).hexdigest() for seq in sequences],
                "length": lengths,
                "three_di": pa.array(
                    [[20] + [i % 20 for i in range(1, n)] for n in lengths], pa.list_(pa.uint8())
                ),
                "cs219": pa.array(
                    [[219] + [(i - 1) % 219 for i in range(1, n)] for n in lengths],
                    pa.list_(pa.uint8()),
                ),
                "ca_xyz": pa.array(
                    [rng.normal(size=(n, 3)).tolist() for n in lengths],
                    pa.list_(pa.list_(pa.float32(), 3)),
                ),
                "plddt": pa.array(
                    [[69.9, 70] + [90] * (n - 2) for n in lengths], pa.list_(pa.float32())
                ),
            }
        ),
        shard,
    )
    pool = root / "pool"
    pool.mkdir()
    build_pool(
        root,
        pool,
        "fixture",
        [dict(name=shard.name, rows=len(lengths), sha256=sha256(shard))],
        context=context,
    )
    return pool


def fixture(root):
    rng = np.random.default_rng(42)
    raw = root / "parquet"
    raw.mkdir()
    aa3 = {v: k for k, v in AA3.items()}
    for split, count in (("train", 48), ("valid", 8), ("test", 8)):
        xs, ys = [], []
        with (
            (root / split).open("wb") as db,
            (root / (split + ".index")).open("w") as ix,
        ):
            for n in range(count):
                length = 32 + n % 24
                seq = "".join(rng.choice(list(PROST), size=length))
                ys.append([PROST.index(c) + 3 for c in seq] + [1])
                xs.append(rng.integers(128, 148, length).tolist() + [1])
                lines = []
                for i, c in enumerate(seq):
                    for j, atom in enumerate(("N", "CA", "C", "O")):
                        x, y, z = (
                            i * 1.6 + j * 0.4,
                            2 * np.sin(i + j * 0.3),
                            2 * np.cos(i + j * 0.3),
                        )
                        score = 50 if i % 7 == 0 else 90
                        lines.append(
                            f"ATOM  {4 * i + j + 1:5d} {atom:4s} {aa3[c]} A{i + 1:4d}    {x:8.3f}{y:8.3f}{z:8.3f}{1.0:6.2f}{score:6.2f}          {atom[0]:>2s}"
                        )
                record = foldcomp.compress(f"{split}{n}", "\n".join(lines) + "\nEND\n") + b"\x00"
                ix.write(f"{n}\t{db.tell()}\t{len(record)}\n")
                db.write(record)
        pq.write_table(
            pa.table({"input_id_x": xs, "input_id_y": ys}),
            raw / (split + "-fixture.parquet"),
        )


def check_distances():
    torch.manual_seed(19)
    probe = Probe(8)
    h = torch.randn(5, 32, 8, requires_grad=True)
    with torch.no_grad():
        probe.distance_relpos_bias.weight.normal_()
    xyz = torch.randn(5, 32, 3) * 40
    valid = torch.zeros(5, 32, dtype=torch.bool)
    valid[0, [0, 1, 2, 23, 24, 25]] = True
    xyz[0, 2, 0] = torch.nan
    valid[1, [0, 1, 2, 4, 5, 7]] = True
    valid[2, [0, 1, 24]] = True
    valid[3] = True
    xyz[3] = torch.nan
    valid[4, 0] = True
    errors, keep, separation = full_errors(probe, h, xyz, valid)
    global_mean, global_count = protein_mean(errors, keep)
    long_mean, long_count = protein_mean(errors, keep & (separation >= LONG_RANGE))
    expected_global, expected_long = [], []
    for row in (0, 1, 2):
        all_pairs, long_pairs = [], []
        confident = torch.where(valid[row] & xyz[row].isfinite().all(-1))[0].tolist()
        for i, j in itertools.combinations(confident, 2):
            left, right = probe.distance_left_head, probe.distance_right_head
            pred = (left(h[row, i]) @ right(h[row, j]) + left(h[row, j]) @ right(h[row, i])) / (
                2 * math.sqrt(probe.pair_rank)
            ) + probe.distance_relpos_bias.weight[j - i, 0]
            pred = torch.log1p(10 * torch.nn.functional.softplus(pred))
            target = torch.log1p(torch.dist(xyz[row, i], xyz[row, j]))
            error = (pred - target).square()
            all_pairs.append(error)
            if j - i >= 24:
                long_pairs.append(error)
        expected_global.append(torch.stack(all_pairs).mean())
        if long_pairs:
            expected_long.append(torch.stack(long_pairs).mean())
    assert (global_count.item(), long_count.item()) == (28, 4)
    for actual, expected in ((global_mean, expected_global), (long_mean, expected_long)):
        reference = torch.stack(expected).mean()
        torch.testing.assert_close(actual, reference)
        torch.testing.assert_close(
            torch.autograd.grad(actual, h, retain_graph=True)[0],
            torch.autograd.grad(reference, h, retain_graph=True)[0],
        )
    errors, use, separation = full_errors(probe, h[3:], xyz[3:], valid[3:])
    for mask in (use, use & (separation >= LONG_RANGE)):
        loss, count = protein_mean(errors, mask)
        assert count.item() == loss.item() == 0


def main():
    check_distances()
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        fixture(root)

        def run(script, *args):
            subprocess.run(
                [sys.executable, str(HERE / (script + ".py")), *map(str, args)],
                cwd=root,
                env={**os.environ, "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"},
                check=True,
            )

        run("pack", "parquet", "pack", "--cap", 1000, "--partial-source")
        run(
            "geometry",
            "pack",
            "geo",
            "--train-db",
            "train",
            "--valid-db",
            "valid",
            "--test-db",
            "test",
        )
        coverage = json.loads((root / "geo/manifest.json").read_text())["coverage"]
        assert all(split["fraction"] == 1 for split in coverage.values())
        train = json.loads((root / "pack/manifest.json").read_text())["splits"]["train"]
        tokens = int(
            subprocess.check_output(
                [
                    sys.executable,
                    HERE / "budget.py",
                    root / "pack",
                    "--passes",
                    "2",
                    "--rates",
                    "1",
                    "2",
                    "--hours-per-arm",
                    "0.01",
                    "--token-value",
                ]
            )
        )
        assert tokens == 2 * train["tokens"]
        for arm in ("mlm", "joint"):
            flags = ("--geometry", "geo")
            args = (
                "--arm",
                arm,
                "--tokens",
                tokens,
                "--padded-tokens",
                512,
                "--device",
                "cpu",
                "--tiny",
                "--log-every",
                1,
                *flags,
            )
            run("train", "pack", arm, *args, "--chunk-steps", 2)
            run("train", "pack", arm, *args)
            run(
                "evaluate",
                "pack",
                "geo",
                root / arm / "final.pt",
                root / ("eval-" + arm),
                "--probe-steps",
                2,
                "--device",
                "cpu",
            )
        run("train", "pack", "uninterrupted", *args)
        resumed = torch.load(root / "joint/final.pt", weights_only=False)
        whole = torch.load(root / "uninterrupted/final.pt", weights_only=False)
        base = torch.load(root / "mlm/final.pt", weights_only=False)
        assert base["position"] == resumed["position"] == whole["position"]
        assert resumed["position"][1] == tokens and resumed["position"][4] == 2 * train["rows"]
        assert resumed["signature"]["distance_mode"] == "full"
        assert resumed["signature"]["loss_version"] == 3  # Original ProstT5 fixture
        for line in (root / "joint/steps.jsonl").read_text().splitlines():
            entry = json.loads(line)
            expected = sum(entry[k] for k in ("mlm", "3di", "distance_global", "distance_long")) / 4
            assert math.isclose(entry["total_loss"], expected, rel_tol=1e-6)
            assert 0 < entry["eligible_long_pairs"] < entry["eligible_pairs"]
        traces = [
            json.loads((root / d / "validation_curve.json").read_text())
            for d in ("mlm", "joint", "uninterrupted")
        ]
        assert traces[1] == traces[2]
        assert traces[0]["mask_hash"] == traces[1]["mask_hash"]
        for arm, trace in zip(("mlm", "joint"), traces):
            end = json.loads((root / ("eval-" + arm) / "summary.json").read_text())
            points = trace["points"]
            assert points[0]["tokens"] == 0 and points[-1]["tokens"] == tokens
            assert len({p["step"] for p in points}) == len(points) > 2
            assert end["mask_hash"] == trace["mask_hash"]
            assert math.isclose(points[-1]["masked_nll"], end["masked_nll"], abs_tol=1e-10)
        assert traces[0]["points"][0]["nll_by_protein"] == traces[1]["points"][0]["nll_by_protein"]
        for key, v in resumed["model_state_dict"].items():
            torch.testing.assert_close(v, whole["model_state_dict"][key], rtol=0, atol=0)
        run("compare", "eval-mlm", "eval-joint")
        print(
            "PASS: full pair loss and gradients, two exact passes per arm, frozen probes and bitwise CPU resume"
        )


if __name__ == "__main__":
    main()
