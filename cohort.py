"""Freeze a seed-ordered sample for calibration or a single pass within the measured GPU budget."""

import argparse
import json
import math
import shutil
import sqlite3
import tempfile
from pathlib import Path

import numpy as np
from budget import steady_rate
from fetch import sha256


def measured_budget(calibration, source, hours, efficiency):
    rates = {}
    signatures = []
    for arm in ("mlm", "joint"):
        folder = calibration / arm
        record = json.loads((folder / "calibration.json").read_text())
        if record["arm"] != arm or record["tiny"] or record["device"] != "cuda":
            raise ValueError("expected completed GPU calibration for each production-size arm")
        if record["cohort_source"] != source:
            raise ValueError(
                "calibration used a different candidate pool, holdout screen or sampling seed"
            )
        if arm == "joint" and record["distance_mode"] != "full":
            raise ValueError("expected full-distance calibration")
        rates[arm] = steady_rate(folder / "steps.jsonl")
        if not math.isfinite(rates[arm]) or rates[arm] <= 0:
            raise ValueError("invalid calibration rate")
        signatures.append({k: record[k] for k in ("pack", "geo", "batch", "loss_version", "gpu")})
    if signatures[0] != signatures[1]:
        raise ValueError("mismatched calibration settings")
    return math.floor(3600 * hours * efficiency * min(rates.values())), dict(
        rates=rates, hours_per_arm=hours, efficiency=efficiency, settings=signatures[0]
    )


def materialize(pool, out, indices, info):
    parent = json.loads((pool / "manifest.json").read_text())
    off = np.memmap(pool / "train/offsets.bin", mode="r", dtype="<i8")
    a = np.memmap(pool / "train/aa.bin", mode="r", dtype=np.uint8)
    s = np.memmap(pool / "train/ss.bin", mode="r", dtype=np.uint8)
    selected = np.sort(indices)
    mapping = np.full(len(off) - 1, -1, np.int32)
    mapping[selected] = np.arange(len(selected), dtype=np.int32)
    train = out / "train"
    train.mkdir()
    with (
        (train / "aa.bin").open("wb") as aa,
        (train / "ss.bin").open("wb") as ss,
        (train / "offsets.bin").open("wb") as ofs,
    ):
        ofs.write((0).to_bytes(8, "little"))
        total = 0
        for start in range(0, len(selected), 2048):
            rows = selected[start : start + 2048]
            lengths = off[rows + 1] - off[rows]
            pos = np.arange(lengths.max())
            points = (off[rows, None] + pos)[pos < lengths[:, None]]
            aa.write(a[points].tobytes())
            ss.write(s[points].tobytes())
            (total + np.cumsum(lengths)).astype("<i8").tofile(ofs)
            total += int(lengths.sum())
    for split in ("valid", "test"):
        shutil.copytree(pool / split, out / split)
    src = sqlite3.connect((pool / "identity.sqlite").resolve().as_uri() + "?mode=ro", uri=True)
    db = sqlite3.connect(out / "identity.sqlite")
    db.execute(src.execute("SELECT sql FROM sqlite_master WHERE name='ids'").fetchone()[0])

    def identities():
        for digest, split, row, start, n in src.execute(
            "SELECT digest,split,rowid_in_split,start,n FROM ids"
        ):
            if split == "train":
                row = int(mapping[row])
                if row < 0:
                    continue
            yield digest, split, row, start, n

    with db:
        db.executemany("INSERT INTO ids VALUES(?,?,?,?,?)", identities())
    src.close()
    db.close()
    selected.astype("<i4").tofile(out / "source_rows.bin")
    splits = {s: parent["splits"][s] for s in ("valid", "test")}
    splits["train"] = dict(rows=len(selected), tokens=total)
    if "rates" in info:
        info["projected_hours_by_arm"] = {
            arm: total / (3600 * rate * info["efficiency"]) for arm, rate in info["rates"].items()
        }
    report = dict(
        revision=parent["revision"],
        splits=splits,
        selection=info,
        rows_sha256=sha256(out / "source_rows.bin"),
    )
    (out / "manifest.json").write_text(json.dumps(report, indent=2, sort_keys=True))
    return splits["train"]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for f in ("pool", "screen", "out"):
        p.add_argument(f, type=Path)
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--calibration-size", type=int)
    mode.add_argument("--calibration", type=Path)
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--hours-per-arm", type=float, default=400)
    p.add_argument("--efficiency", type=float, default=0.9)
    a = p.parse_args()
    if a.out.exists() or not (0 < a.efficiency <= 1 and 0 < a.hours_per_arm <= 400):
        p.error("choose new output and positive budget within 400 hours")
    pool_hash = sha256(a.pool / "manifest.json")
    screen = json.loads((a.screen / "manifest.json").read_text())
    if screen["pool"] != pool_hash or sha256(a.screen / "blocked.npy") != screen["blocked_sha256"]:
        raise ValueError("screen or candidate pack changed")
    source = dict(
        pool=pool_hash,
        screen=sha256(a.screen / "manifest.json"),
        catalog=screen["catalog"],
        seed=a.seed,
    )
    off = np.memmap(a.pool / "train/offsets.bin", dtype="<i8", mode="r")
    allowed = np.ones(len(off) - 1, dtype=bool)
    allowed[np.load(a.screen / "blocked.npy")] = False
    order = np.flatnonzero(allowed).astype(np.int32)
    np.random.default_rng(a.seed).shuffle(order)
    cap = 15_000_000 - sum(
        json.loads((a.pool / "manifest.json").read_text())["splits"][s]["rows"]
        for s in ("valid", "test")
    )
    order = order[:cap]
    info = dict(
        source=source, eligible_before_cap=int(allowed.sum()), excluded=int((~allowed).sum())
    )
    if a.calibration_size is not None:
        if a.calibration_size < 1:
            p.error("calibration size must be positive")
        rows = order[: a.calibration_size]
        info["kind"] = "calibration"
    else:
        budget, measured = measured_budget(a.calibration, source, a.hours_per_arm, a.efficiency)
        cumulative = np.cumsum(off[order.astype(np.int64) + 1] - off[order])
        rows = order[: np.searchsorted(cumulative, budget, side="right")]
        info.update(kind="production", residue_budget=budget, **measured)
    if not len(rows):
        raise ValueError("no complete protein fits the requested selection")
    a.out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=a.out.parent) as t:
        root = Path(t) / "pack"
        root.mkdir()
        train = materialize(a.pool, root, rows, info)
        root.rename(a.out)
    print(json.dumps({**info, **train}))


if __name__ == "__main__":
    main()
