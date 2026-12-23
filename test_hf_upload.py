"""Offline publication checks with real PyTorch files and a simulated Hub."""
import hashlib
import io
import json
from contextlib import redirect_stdout
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

from hf_upload import publish
from model import Preset
from protocol import loss_recipe


class FakeHub:
    def __init__(self):
        self.private = False
        self.commits = []
        self.content = {}

    def auth_check(self, repo_id, *, repo_type, write):
        if not write or repo_type != "model" or repo_id != "me/anvil":
            raise ValueError("unexpected authorization request")

    def model_info(self, repo, revision=None, files_metadata=False):
        sha = f"commit-{len(self.commits)}"
        if revision is not None and revision != sha or not files_metadata:
            raise ValueError("inspect the expected revision with metadata")
        siblings = []
        for name, data in self.content.items():
            lfs = None
            if name.endswith(".pt"):
                lfs = SimpleNamespace(sha256=hashlib.sha256(data).hexdigest())
            blob = hashlib.sha1(f"blob {len(data)}\0".encode() + data, usedforsecurity=False)
            siblings.append(SimpleNamespace(rfilename=name, lfs=lfs, blob_id=blob.hexdigest()))
        return SimpleNamespace(id=repo, private=self.private, siblings=siblings, sha=sha)

    def create_commit(self, *, operations, parent_commit, **kwargs):
        if parent_commit != f"commit-{len(self.commits)}":
            raise ValueError("stale parent")
        self.commits.append([op.path_in_repo for op in operations])
        for op in operations:
            with op.as_file() as f:
                self.content[op.path_in_repo] = f.read()
        return SimpleNamespace(oid=f"commit-{len(self.commits)}")


class UploadTest(unittest.TestCase):
    def setUp(self):
        self.enterContext(redirect_stdout(io.StringIO()))
        self.run_dir = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.hub = FakeHub()
        self.make_model(1)

    def make_model(self, k):
        folder = self.run_dir / str(k)
        folder.mkdir(exist_ok=True)
        preset = Preset.for_size().to_dict()
        arm, heads, weight = loss_recipe(k)
        signature = dict(losses=k, arm=arm, preset=preset, foldcomp_heads=list(heads),
                         mlm_weight=weight, seed=7, pack="pack", geo="geometry", batch=98304, tokens=70)
        checkpoint = dict(signature=signature, model_state_dict={"x": torch.zeros(3)},
                          architecture=preset, position=(2, 70, 0, 2, 4))
        torch.save(checkpoint, folder / "final.pt")
        (folder / "validation_curve.json").write_text(json.dumps(dict(
            signature=signature, mask_hash="m", points=[dict(step=2, tokens=70, proteins=4, masked_nll=2.3)])))
        for file in ("latest.pt", "steps.jsonl", ".env", "credentials", "final.part"):
            (folder / file).write_text("do not upload")

    def push(self, visibility="public", execute=True):
        return publish(self.hub, "me/anvil", visibility, self.run_dir, "100m", execute)

    def test_partial_wave_then_resume_and_evaluation(self):
        self.push(execute=False)
        self.assertEqual(self.hub.commits, [])
        self.push()
        self.assertEqual(set(self.hub.content), {
            "README.md", "100m/1-loss/final.pt", "100m/1-loss/model.json",
            "100m/1-loss/validation_curve.json"})
        self.assertFalse(any(b"do not upload" in data for data in self.hub.content.values()))
        self.make_model(5)
        self.make_model(8)
        self.push()
        self.assertEqual(len(self.hub.commits[-1]), 6)
        self.push()
        self.assertEqual(len(self.hub.commits), 2)
        digest = hashlib.sha256(self.hub.content["100m/8-loss/final.pt"]).hexdigest()
        out = self.run_dir / "eval/8"
        out.mkdir(parents=True)
        (out / "summary.json").write_text(json.dumps(dict(
            losses=8, checkpoint_sha256=digest, pack="pack", train_position=[2, 70, 0, 2, 4])))
        receipt = self.push()
        self.assertEqual(self.hub.commits[-1], ["100m/8-loss/evaluation.json"])
        self.assertEqual(receipt["revision"], "commit-3")
        self.assertEqual(receipt["files"]["100m/8-loss/final.pt"], digest)
        self.assertEqual(json.loads((self.run_dir / "hub/receipt.json").read_text()), receipt)

    def test_visibility_collision_and_preserved_card(self):
        self.hub.private = True
        self.hub.content["README.md"] = b"keep this card"
        with self.assertRaisesRegex(ValueError, "public"):
            self.push()
        self.assertEqual(self.hub.commits, [])
        self.push("private")
        self.assertEqual(self.hub.content["README.md"], b"keep this card")
        self.hub.content["100m/1-loss/final.pt"] = b"another run"
        with self.assertRaisesRegex(ValueError, "Different content"):
            self.push("private")
        self.assertEqual(len(self.hub.commits), 1)

    def test_no_final_or_suspect_checkpoint(self):
        folder = self.run_dir / "1"
        path = folder / "final.pt"
        path.rename(folder / "partial.pt")
        self.assertIsNone(self.push())
        path.symlink_to(folder / "partial.pt")
        with self.assertRaisesRegex(ValueError, "link"):
            self.push()
        path.unlink()
        ck = torch.load(folder / "partial.pt", weights_only=True)
        torch.save({**ck, "optimizer": {}}, path)
        with self.assertRaisesRegex(ValueError, "unfinished"):
            self.push()
        self.assertEqual(self.hub.commits, [])

    def test_missing_remote_file_prevents_receipt(self):
        original = self.hub.create_commit
        def incomplete(**kwargs):
            result = original(**kwargs)
            self.hub.content.pop("100m/1-loss/final.pt")
            return result
        with patch.object(self.hub, "create_commit", incomplete), self.assertRaises(RuntimeError):
            self.push()
        self.assertFalse((self.run_dir / "hub/receipt.json").exists())
