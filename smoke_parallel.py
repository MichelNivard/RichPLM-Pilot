"""Check two-rank CPU training, tail batches, global loss normalization and chunk restarts."""

import argparse
import copy
import json
import os
import socket
import subprocess
import sys
import tempfile
from pathlib import Path
from unittest.mock import patch

import torch
from smoke import uniref_fixture

HERE = Path(__file__).resolve().parent


def check_gradients():
    from model import Preset, ProteinTransformer
    from objectives import step_loss

    torch.set_num_threads(1)
    torch.manual_seed(17)
    for nrows in (1, 3, 7):
        model = ProteinTransformer(Preset(16, 1, 2, 32, 4)).eval()
        copies = [copy.deepcopy(model) for _ in range(4)]
        aa = torch.randint(0, 20, (nrows, 32))
        valid = torch.arange(32) < (32 - torch.arange(nrows))[:, None]
        aa[~valid] = 21
        xyz = torch.randn(nrows, 32, 3)
        xyz[1::2] = torch.nan
        xyz[2::3, 10:] = torch.nan
        cs = torch.randint(0, 219, aa.shape).masked_fill(~valid, -100)
        cs[1::2] = -100
        cs[0, :3] = torch.tensor([0, 218, -100])
        batch = aa, valid, aa.masked_fill(~valid, -100), xyz, cs
        # A CS219-only update must reach the trunk without passing through either other head.
        prediction = model(aa, valid, objectives={"cs219"})["cs219_logits"]
        assert prediction.shape == (*aa.shape, 219)
        torch.nn.functional.cross_entropy(prediction.flatten(0, 1), cs.flatten()).backward()
        assert model.cs219.weight.grad.norm() > 0 and model.token_emb.weight.grad.norm() > 0
        assert model.aa.weight.grad is None and model.three_di.weight.grad is None
        model.zero_grad(set_to_none=True)
        loss, reference = step_loss(model, batch, "joint", 7, 0, 64)
        assert reference["3di_labels"].item() == valid.sum().item()
        assert reference["cs219_labels"] == (cs != -100).sum()
        terms = ("mlm", "3di", "cs219", "distance_global", "distance_long")
        assert {k for k in reference if k.startswith("distance_")} == set(terms[-2:])
        torch.testing.assert_close(loss, sum(reference[k] for k in terms) / 5)
        _, legacy = step_loss(model, batch, "joint", 7, 0, 64, loss_version=2)
        assert 0 < legacy["3di_labels"] < reference["3di_labels"]
        # Changing a visible residue's structural label cannot change any encoder input or AA loss.
        from objectives import corrupt

        _, masked = corrupt(aa, valid, torch.Generator().manual_seed(7))
        i, j = (valid & ~masked).nonzero()[0].tolist()
        alt_ss = batch[2].clone()
        alt_ss[i, j] = (alt_ss[i, j] + 1) % 20
        alt = aa, valid, alt_ss, xyz, cs
        _, updated = step_loss(model, alt, "joint", 7, 0, 64)
        _, old_updated = step_loss(model, alt, "joint", 7, 0, 64, loss_version=2)
        assert reference["mlm"].item() == updated["mlm"].item()
        assert reference["3di"].item() != updated["3di"].item()
        assert legacy["3di"].item() == old_updated["3di"].item()
        alt_cs = cs.clone()
        i, j = (valid & ~masked & (cs != -100)).nonzero()[0].tolist()
        alt_cs[i, j] = (alt_cs[i, j] + 1) % 219
        _, updated = step_loss(model, (*batch[:4], alt_cs), "joint", 7, 0, 64)
        assert reference["cs219"] != updated["cs219"]
        for key in ("mlm", "3di", "distance_global", "distance_long"):
            torch.testing.assert_close(reference[key], updated[key])
        _, control = step_loss(model, batch, "mlm", 7, 0, 64)
        assert set(control) == {"mlm", "total_loss"}
        torch.testing.assert_close(control["mlm"], reference["mlm"])
        loss.backward()
        stats = []
        with (
            torch.no_grad(),
            patch("objectives.dist.all_reduce", side_effect=lambda x: stats.append(x.clone())),
        ):
            for rank, replica in enumerate(copies):
                step_loss(replica, batch, "joint", 7, 0, 64, shard=(rank, 4))
        combined = torch.stack(stats).sum(0)
        with patch("objectives.dist.all_reduce", side_effect=lambda x: x.copy_(combined)):
            for rank, replica in enumerate(copies):
                local, metrics = step_loss(replica, batch, "joint", 7, 0, 64, shard=(rank, 4))
                (local / 4).backward()
                for name, value in metrics.items():
                    torch.testing.assert_close(value.float(), reference[name].float())
        for parameters in zip(model.parameters(), *(r.parameters() for r in copies)):
            expected = parameters[0].grad
            if expected is not None:
                actual = sum(p.grad for p in parameters[1:] if p.grad is not None)
                torch.testing.assert_close(actual, expected, rtol=2e-5, atol=1e-6)
    print(
        "PASS: sharded losses and gradients match the original full batch, including sparse and empty shards"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--math-only",
        action="store_true",
        help="test sharded objective without local process-group sockets",
    )
    args = parser.parse_args()
    check_gradients()
    if args.math_only:
        return
    with tempfile.TemporaryDirectory() as temp:
        root = Path(temp)
        pool = uniref_fixture(root)
        env = dict(
            os.environ,
            OMP_NUM_THREADS="1",
            MKL_NUM_THREADS="1",
            OPENBLAS_NUM_THREADS="1",
        )

        def run(*args):
            subprocess.run([sys.executable, *map(str, args)], cwd=root, env=env, check=True)

        import numpy as np
        from cohort import materialize

        pack = root / "pack"
        pack.mkdir()
        materialize(pool, pack, np.arange(48), {"kind": "calibration"})
        split = json.loads((root / "pack/manifest.json").read_text())["splits"]["train"]
        args = [
            "--geometry",
            "pack/geometry",
            "--tokens",
            split["tokens"],
            "--padded-tokens",
            448,
            "--tiny",
            "--device",
            "cpu",
            "--log-every",
            1,
        ]

        def launch(folder, arm, *more):
            with socket.socket() as sock:
                sock.bind(("127.0.0.1", 0))
                port = sock.getsockname()[1]
            env["GLOO_SOCKET_IFNAME"] = "lo"
            run(
                "-m",
                "torch.distributed.run",
                "--master-addr=127.0.0.1",
                f"--master-port={port}",
                "--nproc-per-node=2",
                HERE / "train.py",
                "pack",
                folder,
                "--arm",
                arm,
                *args,
                *more,
            )

        launch("resumed", "joint", "--chunk-steps", 2)
        launch("resumed", "joint")
        launch("whole", "joint")
        launch("control", "mlm")
        states = [
            torch.load(root / name / "final.pt", weights_only=False)
            for name in ("resumed", "whole", "control")
        ]
        assert states[0]["position"] == states[1]["position"] == states[2]["position"]
        assert (
            states[0]["position"][1] == split["tokens"]
            and states[0]["position"][4] == split["rows"]
        )
        for k, v in states[0]["model_state_dict"].items():
            torch.testing.assert_close(v, states[1]["model_state_dict"][k], rtol=0, atol=0)
        assert len(torch.load(root / "resumed/latest.pt", weights_only=False)["rank_rng"]) == 2
        print("PASS: two-rank exact corpus, matched arms, bitwise CPU checkpoint/resume")


if __name__ == "__main__":
    main()
