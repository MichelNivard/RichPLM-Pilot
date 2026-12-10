"""Offline CPU integration test. Generates disposable peptide geometry to test the wiring."""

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
from pack import PROST

HERE = Path(__file__).resolve().parent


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


def main():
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
            "--keep-train",
            1,
        )
        for arm in ("mlm", "joint"):
            flags = ("--geometry", "geo")
            args = (
                "--arm",
                arm,
                "--tokens",
                3200,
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
        for key, v in resumed["model_state_dict"].items():
            torch.testing.assert_close(v, whole["model_state_dict"][key], rtol=0, atol=0)
        run("compare", "eval-mlm", "eval-joint")
        print("PASS: both arms, geometry, frozen probes, matched exposure and bitwise CPU resume")


if __name__ == "__main__":
    main()
