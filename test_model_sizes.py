"""Offline checks for all model shapes, long batches and CPU checkpoint replay."""

import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

from batches import Corpus
from cohort import materialize, updates
from model import Preset, ProteinTransformer, load_checkpoint_model
from protocol import CONTEXTS, MODEL_SPECS, check_model_settings, model_settings
from train import main, stress_rows


class ModelOptions(unittest.TestCase):
    def test_architectures_without_allocating_large_weights(self):
        counts = {
            "100m": 114_214_915, "200m": 202_617_859, "400m": 404_157_443,
            "600m": 631_025_667, "1b": 1_021_551_619,
        }
        self.assertEqual(MODEL_SPECS.keys(), counts.keys())
        self.assertEqual(CONTEXTS, (512, 768, 1024))
        self.assertEqual(Preset.for_size(), Preset())
        self.assertNotIn("context", Preset().to_dict())
        with torch.device("meta"):
            for name in MODEL_SPECS:
                for cap in CONTEXTS:
                    preset = Preset.for_size(name, cap)
                    net = ProteinTransformer(preset)
                    self.assertEqual(net.pos_emb.num_embeddings, cap)
                    self.assertEqual(net.distance_relpos_bias.num_embeddings, cap)
                    self.assertEqual(preset.width // preset.heads, 64)
                    self.assertEqual(Preset(**preset.to_dict()), preset)
                    count = sum(p.numel() for p in net.parameters())
                    self.assertEqual(count, counts[name] + (cap - 512) * (preset.width + 1))

    def test_plan_and_runtime_visit_every_row(self):
        data = Corpus.__new__(Corpus)
        data.ptr = None
        for context in CONTEXTS:
            data.context = context
            data.length = np.arange(30, context + 1, dtype=np.int32)
            for spec in MODEL_SPECS.values():
                budget = spec.padded_tokens
                rows = list(data.batches(7, 0, budget))
                self.assertEqual(len(rows), updates(data.length, budget, context))
                np.testing.assert_array_equal(
                    np.sort(np.concatenate(rows)), np.arange(len(data.length))
                )
                for idx in rows:
                    self.assertLessEqual(len(idx) * int(max(data.length[idx])), budget)
        with self.assertRaises(ValueError):
            updates(data.length, 8192, 512)

    def test_frozen_recipe(self):
        self.assertEqual(model_settings({}), dict(model_size="100m", max_length=512, peak_lr=3e-4))
        settings = dict(model_size="1b", max_length=1024, peak_lr=1e-4)
        plan = dict(**settings, selection=dict(kind="production", settings=settings))
        self.assertEqual(check_model_settings(plan), settings)
        for override in (dict(model_size="400m"), dict(max_length=768), dict(peak_lr=3e-4)):
            with self.assertRaises(ValueError):
                check_model_settings({**plan, **override})

    def test_long_context_resume(self):
        from smoke import uniref_fixture
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            pool = uniref_fixture(root, long_length=1300, context=1024)
            pack = root / "cal"
            pack.mkdir()
            settings = model_settings(dict(model_size="1b", max_length=1024))
            info = dict(kind="calibration", settings=settings)
            split = materialize(pool, pack, np.arange(49), info)
            data = Corpus(pack, "train", pack / "geometry")
            self.assertTrue((data.length[stress_rows(data, 3072)] == 1024).all())

            def run(dest, *args):
                argv = ["train.py", str(pack), str(root / dest), "--arm", "joint",
                        "--tokens", str(split["tokens"]), "--device", "cpu", "--tiny",
                        "--padded-tokens", "1024", "--log-every", "1", *args]
                with patch("sys.argv", argv), contextlib.redirect_stdout(io.StringIO()):
                    main()

            run("whole")
            run("resume", "--chunk-steps", "1")
            run("resume")
            reference, ck = load_checkpoint_model(root / "whole/final.pt", "cpu")
            model, replay = load_checkpoint_model(root / "resume/final.pt", "cpu")
            self.assertEqual(ck["position"], replay["position"])
            self.assertEqual(ck["position"][4], 49)
            self.assertEqual(model.preset.context, 1024)
            self.assertEqual(ck["signature"]["peak_lr"], 1e-4)
            for a, b in zip(reference.parameters(), model.parameters(), strict=True):
                torch.testing.assert_close(a, b, atol=0, rtol=0)
            rows = (root / "resume/steps.jsonl").read_text().splitlines()
            self.assertAlmostEqual(json.loads(rows[-1])["lr"], 1e-5)
            with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                run("resume", "--model-size", "200m")
            ck["architecture"]["context"] = 512
            torch.save(ck, root / "wrong.pt")
            with self.assertRaisesRegex(ValueError, "architecture"):
                load_checkpoint_model(root / "wrong.pt", "cpu")


if __name__ == "__main__":
    unittest.main()
