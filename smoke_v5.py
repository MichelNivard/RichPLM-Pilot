"""CPU loss checks and offline Slurm simulation. No cluster access required."""

import json
import os
import subprocess
import tempfile
from pathlib import Path

import torch

from evaluate import DistanceCalibration
from fetch import sha256
from followup import accounted_hours
from model import Preset, ProteinTransformer
from objectives import pair_errors, step_loss
from protocol import GEOMETRY, LENGTH_GROUP, LOSS_VERSION, PRIMARY, OPTIONAL, TOKEN_HEADS


def check_terms():
    torch.manual_seed(4)
    # A score giving exactly 10 Å. The two targets used to collapse to 64 Å.
    raw = torch.tensor([1.0, 1.0]).expm1().log().requires_grad_()
    targets = torch.tensor([80.0, 120.0])
    capped, log = pair_errors(raw, targets, LOSS_VERSION)
    assert capped[0] == capped[1] and log[0] < log[1]
    torch.testing.assert_close(log, (targets.log1p() - torch.tensor(11.0).log()).square())
    legacy, _ = pair_errors(raw, targets, 4)
    assert legacy[0] == legacy[1]
    log.sum().backward()
    assert torch.isfinite(raw.grad).all() and (raw.grad < 0).all()

    # True distances and predictions independently cross the 64 Å boundary.
    pred = torch.tensor([20.0, 32.0, 64.0, 80.0, 90.0, 120.0])
    target = torch.tensor([15.0, 90.0, 90.0, 20.0, 120.0, 64.0])
    scores = (pred / 10).expm1().log().requires_grad_()
    global_log, long_log = pair_errors(scores, target, LOSS_VERSION)
    v6, _ = pair_errors(scores, target, 6)
    torch.testing.assert_close(
        v6, (pred.clamp_max(64).log1p() - target.clamp_max(64).log1p()).square()
    )
    expected = (pred.log1p() - target.clamp_max(64).log1p()).square()
    torch.testing.assert_close(global_log, expected)
    torch.testing.assert_close(long_log, (pred.log1p() - target.log1p()).square())
    assert v6[4] == 0 and global_log[4] > 0 and long_log[4] > 0
    g = torch.autograd.grad(global_log.sum(), scores, retain_graph=True)[0]
    assert g[1] < 0 and (g[3:] > 0).all()
    # A short-range pair has only the global loss to correct overestimation.
    high = (torch.tensor([64.0, 100.0, 200.0]) / 10).expm1().log().requires_grad_()
    penalty, _ = pair_errors(high, torch.full_like(high, 8.0), LOSS_VERSION)
    assert penalty[0] < penalty[1] < penalty[2]
    assert (torch.autograd.grad(penalty.sum(), high)[0] > 0).all()
    g = torch.autograd.grad(long_log.sum(), scores)[0]
    assert g[3] > 0 and g[4] < 0 and g[5] > 0
    probe, _ = pair_errors(scores, target, LOSS_VERSION, probe=True)
    torch.testing.assert_close(probe, long_log)

    diagnostic = DistanceCalibration("cpu", True)
    diagnostic.add("trained", torch.tensor([6.0, 8.0, 20.0, 40.0, 64.0]), raw.detach()[0].expand(5))
    bins = [row for row in diagnostic.rows() if row["head"] == "trained"]
    assert [row["pairs"] for row in bins] == [1] * 5
    assert abs(bins[0]["bias_A"] - 4) < 1e-5 and abs(bins[-1]["bias_A"] + 54) < 1e-5
    model = ProteinTransformer(Preset(16, 1, 2, 32, 4)).eval()
    with torch.no_grad():
        model.distance_relpos_bias.weight.fill_(raw[0].item())
        for layer in (model.distance_left_head, model.distance_right_head):
            layer.weight.zero_()
            layer.bias.zero_()
    aa = torch.randint(20, (1, 26))
    valid = torch.ones_like(aa, dtype=torch.bool)
    xyz = torch.full((1, 26, 3), torch.nan)
    xyz[0, [0, 23, 24]] = torch.tensor([[0.0, 0.0, 0.0], [80.0, 0.0, 0.0], [120.0, 0.0, 0.0]])
    batch = aa, valid, aa, xyz, aa
    for mode in ("full", "sampled"):
        for arm in PRIMARY + OPTIONAL:
            model.zero_grad(set_to_none=True)
            loss, parts = step_loss(model, batch, arm, 7, 0, 8192, mode)
            terms = ["mlm"]
            if arm in TOKEN_HEADS:
                terms += ["3di", "cs219"]
            if arm in GEOMETRY:
                terms += ["distance_global", "distance_long"]
                if mode == "full":
                    assert parts["eligible_pairs"] == 3 and parts["eligible_long_pairs"] == 1
                    capped = torch.tensor([64.0, 64.0, 40.0]).log1p()
                    expected = (capped - torch.tensor(11.0).log()).square().mean()
                    torch.testing.assert_close(parts["distance_global"], expected)
                torch.testing.assert_close(parts["distance_long"], log[1])
            assert {k for k in parts if k.startswith("distance_")} == {
                k for k in terms if k.startswith("distance_")
            }
            torch.testing.assert_close(loss, torch.stack([parts[k] for k in terms]).mean())
            loss.backward()
            assert model.aa.weight.grad is not None
            assert (model.distance_relpos_bias.weight.grad is not None) == (arm in GEOMETRY)
            for layer in (model.three_di, model.cs219):
                assert (layer.weight.grad is not None) == (arm in TOKEN_HEADS)
    xyz[0, 24] = torch.nan
    _, parts = step_loss(model, batch, "distance", 7, 0, 256)
    assert parts["eligible_pairs"] == 1 and parts["eligible_long_pairs"] == 0
    assert parts["distance_long"] == 0


def check_launcher(root):
    pack, geo, runs = root / "pack", root / "geo", root / "runs"
    for d in (pack, geo, runs):
        d.mkdir()
    settings = dict(
        loss_version=LOSS_VERSION,
        gpus=4,
        batch=4096,
        compile=True,
        compile_mode="blocks",
        gpu="NVIDIA H200",
    )
    selection = dict(kind="production", settings=settings, hours_per_arm=400, chunk_hours=48)
    manifest = dict(
        cs219_states=219, selection=selection, splits=dict(train=dict(rows=10, tokens=1000))
    )
    (pack / "manifest.json").write_text(json.dumps(manifest))
    (geo / "manifest.json").write_text("{}")
    for name, code in {
        "sacct": 'cat "$RUNS/mock.psv"',
        "sbatch": '''echo "$MODE $ARM $EXTRA_ARM $TOKENS $PADDED_TOKENS $*" >> "$RUNS/jobs"
wc -l < "$RUNS/jobs"''',
    }.items():
        script = root / name
        script.write_text("#!/bin/bash\nset -e\n" + code + "\n")
        script.chmod(0o700)
    env = dict(
        os.environ,
        PATH=str(root) + ":" + os.environ["PATH"],
        CATALOG=str(root),
        TRAIN_PASSES="1",
        ANVIL_PARTITION="fixture",
    )

    def launch(action="extend", fail=False):
        p = subprocess.run(
            ["bash", Path(__file__).with_name("submit.sh"), "legacy", action, "fake", pack, geo, runs],
            env=env,
            capture_output=True,
            text=True,
        )
        assert (p.returncode != 0) == fail, p.stdout + p.stderr
        return p.stdout.strip()

    def final(arm, rows=10):
        sig = dict(
            arm=arm,
            pack=sha256(pack / "manifest.json"),
            geo=sha256(geo / "manifest.json"),
            preset=Preset().to_dict(),
            seed=7,
            pairs=256,
            batch=4096,
            world_size=4,
            tokens=1000,
            compile=True,
            compile_mode="blocks",
            length_group=LENGTH_GROUP,
            loss_version=LOSS_VERSION,
        )
        if arm in GEOMETRY:
            sig["distance_mode"] = "full"
        torch.save(
            dict(
                signature=sig,
                position=(5, 1000, 0, 5, rows),
                model_state_dict={"test": torch.zeros(1)},
            ),
            runs / "train" / arm / "final.pt",
        )

    def records(cases):
        (runs / "mock.psv").write_text(
            "JobIDRaw|ElapsedRaw|AllocTRES|State\n"
            + "".join(
                f"{i}|{elapsed}|gres/gpu=4,gres/gpu:h200=4|{state}\n"
                for i, (elapsed, state) in enumerate(cases, 1)
            )
        )

    def budget(arm):
        jobs = (runs / "train" / arm / "submissions.tsv").read_text().splitlines()
        return sum(int(g) * int(t) for _, g, t in (j.split() for j in jobs)) / 60

    # Stale production settings must fail before even the first reservation.
    for field, stale in (("loss_version", 7), ("compile_mode", "encoder")):
        old = settings[field]
        settings[field] = stale
        (pack / "manifest.json").write_text(json.dumps(manifest))
        launch("train", fail=True)
        assert not (runs / "jobs").exists()
        settings[field] = old
    (pack / "manifest.json").write_text(json.dumps(manifest))
    # A previous completed arm cannot silently stand in for training this pack.
    stale_path = runs / "train/mlm/final.pt"
    stale_path.parent.mkdir(parents=True)
    torch.save({"signature": {"loss_version": 7}, "position": (5, 1000, 0, 5, 10),
                "model_state_dict": {"fake": torch.zeros(1)}}, stale_path)
    launch("train", fail=True)
    assert not (runs / "jobs").exists()
    stale_path.unlink()
    launch("train")
    assert budget("mlm") == budget("joint") == 400
    assert all("1000 4096" in line for line in (runs / "jobs").read_text().splitlines())
    for arm in PRIMARY:
        final(arm)
    # Exactly 200 GPU-hours, including a failed allocation, on each chain.
    ok = [(172800, "COMPLETED"), (7200, "COMPLETED"), (0, "CANCELLED")]
    records(ok)
    assert launch() == "waiting"
    records(ok + ok[:2] + [(20, "RUNNING")])
    assert launch() == "waiting"
    records(ok + ok[:2] + [(1, "FAILED")])
    assert launch() == "done"
    assert not (runs / "train/distance").exists()
    records(ok + ok)
    final("joint", 9)
    launch(fail=True)
    final("joint")
    assert "train distance" in launch() and budget("distance") == 400
    assert launch() == "waiting"
    final("distance")
    records(ok * 2 + ok[:2] + [(1, "FAILED")])
    assert launch() == "done"
    assert not (runs / "train/tokens").exists()
    records(ok * 3)
    assert "train tokens" in launch() and budget("tokens") == 200
    final("tokens")
    records(ok * 3 + ok[:2])
    assert launch() == "done"
    launch("follow")
    assert len((runs / "jobs").read_text().splitlines()) == 11
    for mode in ("valid", "test", "external"):
        launch(mode)
    log = (runs / "jobs").read_text().splitlines()
    assert len(log) == 22
    assert all("--partition=fixture " in line for line in log)
    assert sum("--time=120 " in x for x in log[11:]) == 4
    assert sum("--array=0-3%2 --time=02:00:00" in x for x in log) == 2
    header = "JobIDRaw|ElapsedRaw|AllocTRES|State"
    row = "1|3600|gres/gpu=4|COMPLETED"
    for invalid in ([], [row, row], ["1|3600||FAILED"]):
        try:
            accounted_hours({"1": "mlm"}, [header] + invalid)
        except ValueError:
            continue
        raise AssertionError("invalid accounting accepted")


if __name__ == "__main__":
    torch.set_num_threads(1)
    check_terms()
    with tempfile.TemporaryDirectory() as tmp:
        check_launcher(Path(tmp))
    print(
        "PASS: global target-only cap, uncapped long-range log loss, four arms, matched checkpoints, Slurm gates and reservations"
    )
