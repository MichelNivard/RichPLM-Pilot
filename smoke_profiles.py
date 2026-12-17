"""Offline test of dense AA and 3Di profiles, missingness, crop alignment, DDP and resume."""

import copy
from pathlib import Path
import subprocess
import sys
import tempfile
from unittest.mock import patch

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch

from batches import Corpus
from check_scale import measure
from fetch import sha256
from model import Preset, ProteinTransformer, load_checkpoint_model
from objectives import corrupt, profile_kl, profile_weight, step_loss
import profiles
from protocol import LOSS_VERSION, PROFILE_VERSION
from smoke import uniref_fixture
from smoke_sweep import fake_trial
import sweep

HERE = Path(__file__).resolve().parent


def fixture(root):
    base = pq.read_table(root / "part-000001.parquet", columns=profiles.FIELDS[:4]).to_pylist()
    out = root / "profiles"
    (out / "data").mkdir(parents=True)
    (out / "build").mkdir()
    records = []
    for i, row in enumerate(base):
        if i in (0, 50):
            continue
        row.update(n_members=12, n_matched=8)
        pos = np.arange(row["length"])
        for k, name in enumerate(profiles.PROFILE_NAMES):
            depth = ((pos + i + k) % (7 + k)).astype("<u4")
            if i == 1 and k == 1:
                depth.fill(1)
            p = np.zeros((len(pos), 20), dtype=np.uint8)
            p[pos, (pos + 2 * i + k) % 20] = 255
            p[pos, (pos + 2 * i + k + 1) % 20] = np.where(depth >= 3, 85, 0)
            p[pos, (pos + 2 * i + k) % 20] -= np.where(depth >= 3, 85, 0).astype("u1")
            p[depth == 0] = 0
            row[name + "_pssm"] = p.tobytes()
            row[name + "_support"] = depth.tobytes()
        records.append(row)
    # Order differs from the base and there are no profiles for one holdout.
    table = pa.Table.from_pylist(records[::-1])
    name = "data/part-000000.parquet"
    path = out / name
    pq.write_table(table, path)
    s = dict(
        name=name,
        rows=len(table),
        status="verified",
        sha256=sha256(path),
        bytes=path.stat().st_size,
    )
    empty = dict(s, name="data/part-000001.parquet", aa_depth_ge2=0, three_di_depth_ge2=0)
    sweep.write(
        out / "build/manifest.json",
        dict(version="profiles-v1", status="building", shards=[s, empty]),
    )
    return out, records


def gradients(data):
    torch.manual_seed(33)
    model = ProteinTransformer(Preset(16, 1, 2, 32, 4), profiles=True).eval()
    batch = data.get(np.array([0, 1, 2]), True, True, "cpu", want_cs219=True, want_profiles=True)
    aa, valid, _, _, _, (_, n, _, m) = batch
    assert not n[0].any() and not m[:2].any() and n[1].max() > 1 and not n[~valid].any()
    torch.testing.assert_close(
        profile_weight(torch.tensor([0, 1, 2, 5, 9]), torch.tensor(True)),
        torch.tensor([0.0, 0.0, 0.2, 0.5, 2 / 3]),
    )
    logits = torch.tensor([[[1.0, 0.0], [0.0, 2.0], [0.0, -8.0]]], requires_grad=True)
    q = torch.tensor([[[255, 0], [85, 170], [0, 255]]], dtype=torch.uint8)
    kl, weight, count = profile_kl(logits, q, torch.tensor([[2, 5, 1]]), torch.tensor(True))
    ref = torch.distributions.kl_divergence(
        torch.distributions.Categorical(probs=q.float()),
        torch.distributions.Categorical(logits=logits),
    )
    torch.testing.assert_close(kl, (ref[0, 0] * 0.2 + ref[0, 1] * 0.5) / 0.7)
    assert count == 2 and weight.item() > 0
    zero, _, _ = profile_kl(logits, q, torch.zeros(1, 3), torch.tensor(True))
    assert zero == 0 and torch.autograd.grad(zero, logits)[0].abs().sum() == 0

    def step(net, x=batch, arm="joint", shard=None):
        return step_loss(net, x, arm, 7, 0, 16, loss_version=PROFILE_VERSION, shard=shard)

    loss, metrics = step(model)
    shared = (
        "mlm",
        "3di",
        "cs219",
        "distance_global",
        "distance_long",
    )
    profile_terms = ("aa_profile", "three_di_profile")
    terms = shared + profile_terms
    assert {k for k in metrics if k.startswith("distance_")} == set(shared[-2:])
    torch.testing.assert_close(loss, sum(metrics[k] for k in terms) / 7)
    plain_loss, plain = step_loss(model, batch[:5], "joint", 7, 0, 16)
    assert not set(profile_terms).intersection(plain)
    torch.testing.assert_close(plain_loss, sum(metrics[k] for k in shared) / 5)
    for targets, expected in ((batch, terms), (batch[:5], shared)):
        audit = measure(model, targets, 7)
        assert set(audit["norms"]) == set(expected)
        assert audit["coefficient"] == 1 / len(expected)
        assert audit["joint_norm"] > 0
    assert (
        metrics["aa_profile_labels"] == (n >= 2).sum()
        and metrics["three_di_profile_labels"] == (m >= 2).sum()
    )
    _, chosen = corrupt(aa, valid, torch.Generator().manual_seed(7))
    for k, depth in enumerate((n, m)):
        # Perturb one VISIBLE target. Only the corresponding head's term may change.
        i, j = (valid & ~chosen & (depth >= 2)).nonzero()[0]
        targets = [x.clone() for x in batch[5]]
        targets[2 * k][i, j] = targets[2 * k][i, j].roll(1)
        _, other = step(model, (*batch[:5], tuple(targets)))
        for name in terms:
            assert (other[name] != metrics[name]).item() == (name == profile_terms[k])
    for arm in ("mlm", "tokens", "distance"):
        _, control = step(model, batch[:5], arm)
        torch.testing.assert_close(control["mlm"], metrics["mlm"])
        assert not set(profile_terms).intersection(control)
    _, missing = step(model, (*batch[:5], tuple(torch.zeros_like(x) for x in batch[5])))
    assert missing["aa_profile"] == missing["three_di_profile"] == 0
    # Three real rows split over four ranks, one empty and one entirely unsupported.
    replicas = [copy.deepcopy(model) for _ in range(4)]
    loss.backward()
    assert model.aa_profile.weight.grad.norm() > 0 and model.three_di_profile.weight.grad.norm() > 0
    stats = []
    with (
        torch.no_grad(),
        patch("objectives.dist.all_reduce", side_effect=lambda x: stats.append(x.clone())),
    ):
        for rank, net in enumerate(replicas):
            step(net, shard=(rank, 4))
    combined = torch.stack(stats).sum(0)
    with patch("objectives.dist.all_reduce", side_effect=lambda x: x.copy_(combined)):
        for rank, net in enumerate(replicas):
            local, parts = step(net, shard=(rank, 4))
            (local / 4).backward()
            for k in metrics:
                torch.testing.assert_close(parts[k].float(), metrics[k].float())
    for ref, *copies in zip(model.parameters(), *(net.parameters() for net in replicas)):
        if ref.grad is not None:
            torch.testing.assert_close(
                ref.grad, sum(p.grad for p in copies if p.grad is not None), rtol=2e-5, atol=2e-6
            )


def main():
    with tempfile.TemporaryDirectory() as temp:
        root = Path(temp)
        pool = uniref_fixture(root)
        companion, records = fixture(root)
        screen, cal, prod, logs = (root / n for n in ("screen", "cal", "prod", "logs"))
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

        def run(script, *args, fail=False):
            r = subprocess.run(
                [sys.executable, str(HERE / script), *map(str, args)],
                capture_output=True,
                text=True,
            )
            assert bool(r.returncode) == fail, r.stderr + r.stdout
            return r.stderr

        run("cohort.py", pool, screen, cal, "--calibration-size", 100000, "--profiles", companion)
        plain = root / "no-profiles"
        run("cohort.py", pool, screen, plain, "--calibration-size", 100000)
        default = sweep.read(plain / "manifest.json")
        assert default["joint_loss_version"] == LOSS_VERSION
        assert "profiles" not in default and "profiles" not in default["selection"]["source"]
        assert not list((plain / "train").glob("*_profile.*"))
        assert sweep.identify(plain, plain / "geometry")["loss_version"] == LOSS_VERSION
        assert sha256(plain / "source_rows.bin") == sha256(cal / "source_rows.bin")
        geo = cal / "geometry"
        data = Corpus(cal, "train", geo)
        assert data.loss_version == PROFILE_VERSION and len(data.length) == 49
        start = int(np.fromfile(pool / "train/profile_keys.bin", dtype=profiles.KEY)[48]["start"])
        assert start > 0
        got = data.profile_targets(np.array([48]), 512, "cpu")
        record = next(r for r in records if r["length"] == 700)
        for k, name in enumerate(profiles.PROFILE_NAMES):
            values = np.frombuffer(record[name + "_pssm"], "u1").reshape(-1, 20)
            np.testing.assert_array_equal(got[2 * k], values[None, start : start + 512])
            np.testing.assert_array_equal(
                got[2 * k + 1],
                np.frombuffer(record[name + "_support"], "<u4")[None, start : start + 512],
            )
        gradients(data)
        sweep.initialize(logs, cal, geo)
        with patch("sweep.launch", side_effect=fake_trial):
            sweep.stage(logs, cal, geo, 1, True)
            for g in (1, 2, 4):
                sweep.stage(logs, cal, geo, g)
        freeze = ("cohort.py", pool, screen, prod, "--calibration", logs)
        assert "different candidate pool" in run(*freeze, fail=True)
        run(*freeze, "--profiles", companion)
        manifest = sweep.read(prod / "manifest.json")
        assert manifest["selection"]["settings"]["loss_version"] == PROFILE_VERSION
        for name in ("aa.bin", "offsets.bin", "aa_profile.u8", "three_di_profile.i32"):
            assert sha256(prod / "train" / name) == sha256(cal / "train" / name)
        common = [
            "--device",
            "cpu",
            "--tiny",
            "--tokens",
            manifest["splits"]["train"]["tokens"],
            "--padded-tokens",
            512,
            "--log-every",
            1,
        ]
        for arm in ("joint", "mlm"):
            run("train.py", cal, root / arm, "--arm", arm, *common)
            run(
                "evaluate.py",
                cal,
                geo,
                root / arm / "final.pt",
                root / (arm + "-eval"),
                "--probe-steps",
                2,
                "--device",
                "cpu",
            )
        run("compare.py", root / "mlm-eval", root / "joint-eval")
        s = sweep.read(root / "joint-eval/summary.json")
        assert "native_profiles" in s and "native_profiles" not in sweep.read(
            root / "mlm-eval/summary.json"
        )
        assert s["native_profiles"]["aa_visible"]["labels"] > 0
        run("train.py", cal, root / "resume", "--arm", "joint", *common, "--chunk-steps", 2)
        run("train.py", cal, root / "resume", "--arm", "joint", *common)
        model, ck = load_checkpoint_model(root / "joint/final.pt", "cpu")
        baseline, base = load_checkpoint_model(root / "mlm/final.pt", "cpu")
        again, resumed = load_checkpoint_model(root / "resume/final.pt", "cpu")
        assert ck["position"] == base["position"] == resumed["position"]
        assert all(torch.equal(v, again.state_dict()[k]) for k, v in model.state_dict().items())
        assert baseline.aa_profile.weight.grad is None
        # The older profile model has the same tensor shapes but a different objective.
        # Its weights remain readable. Optimizer state must not cross this boundary.
        previous = root / "previous"
        previous.mkdir()
        state = torch.load(root / "joint/latest.pt", map_location="cpu", weights_only=True)
        state["signature"]["loss_version"] = 8
        torch.save(state, previous / "latest.pt")
        load_checkpoint_model(previous / "latest.pt", "cpu")
        err = run("train.py", cal, previous, "--arm", "joint", *common, fail=True)
        assert "loss protocol differs" in err
        path = companion / "data/part-000000.parquet"
        records[0]["sequence_sha256"] = "0" * 64
        pq.write_table(pa.Table.from_pylist(records), path)
        bad = (
            "cohort.py",
            pool,
            screen,
            root / "bad",
            "--calibration-size",
            100000,
            "--profiles",
            companion,
        )
        assert "checksum mismatch" in run(*bad, fail=True)
        info = companion / "build/manifest.json"
        doc = sweep.read(info)
        doc["shards"][0].update(sha256=sha256(path), bytes=path.stat().st_size)
        sweep.write(info, doc)
        assert "identity mismatch" in run(*bad, fail=True)
        assert not (root / "bad").exists()
        print(
            "PASS: verified joins and crops, dense profiles, fractional DDP normalization, matched calibration, evaluation and exact CPU resume"
        )


if __name__ == "__main__":
    main()
