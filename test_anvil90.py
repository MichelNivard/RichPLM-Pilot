"""Offline scheduler tests. Never call a live Slurm controller."""
import io
import json
import os
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace
import sys
import tempfile
import unittest
from unittest.mock import patch

import anvil90 as a


class AnvilTest(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.dict(os.environ, {"RICHPLM_HF_REPO": "", "CPU_ACCOUNT": ""}))
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.submit = self.enterContext(patch.object(a.subprocess, "run"))
        self.enterContext(redirect_stdout(io.StringIO()))
        self.enterContext(patch.object(sys, "stderr", io.StringIO()))

    def invoke(self, *args):
        with patch.object(sys, "argv", ["anvil90.py", *args, "--root", str(self.root), "--account", "test"]):
            a.main()

    def pack(self, context):
        folder = self.root / f"pack-{context}"
        (folder / "geometry").mkdir(parents=True)
        m = dict(dataset=a.DATASET, revision=a.REVISION, max_length=context,
                 splits=dict(train=dict(proteins=a.ROWS - a.VALID, tokens=43_000_000_000),
                             valid=dict(proteins=a.VALID)))
        (folder / "manifest.json").write_text(json.dumps(m))
        geo = dict(pack_sha256=a.sha256(folder / "manifest.json"))
        (folder / "geometry" / "manifest.json").write_text(json.dumps(geo))
        return folder

    def calibrations(self, size, pack, fraction=0.8):
        batch = a.model_batch(size)
        for k in a.LOSS_COUNTS:
            path = self.root / size / f"cal-{batch}" / str(k)
            path.mkdir(parents=True, exist_ok=True)
            data = dict(gpu="NVIDIA H100 80GB HBM3", model_size=size, batch=batch, losses=k,
                        peak_fraction=fraction, max_length=a.RUN_CONTEXT[size], compile=True,
                        compile_mode="blocks", device="cuda", gpus=1, tiny=False, distance_mode="full",
                        peak_lr=a.model_peak_lr(size), pack=a.sha256(pack / "manifest.json"),
                        geo=a.sha256(pack / "geometry/manifest.json"), **a.speedrun_settings(size, "packed"))
            (path / "calibration.json").write_text(json.dumps(data))
            (path / "steps.jsonl").write_text("".join(
                json.dumps(dict(step=i, tokens=i * batch, tokens_s=100000)) + "\n"
                for i in range(20, 201, 20)))

    def test_default_and_cpu(self):
        self.invoke()
        self.invoke("pack", "--size", "400m")
        self.submit.assert_not_called()
        self.invoke("pack", "--size", "400m", "--execute")
        cmd = self.submit.call_args.args[0]
        self.assertIn("shared", cmd)
        self.assertIn("768", cmd)
        self.assertNotIn("--gpus-per-node=1", cmd)

    def test_exactly_one_size_and_one_window(self):
        pack = self.pack(1024)
        self.invoke("calibrate", "--size", "1b", "--execute")
        self.assertEqual(self.submit.call_count, 3)
        self.assertTrue(all("--sweep" in x.args[0] for x in self.submit.call_args_list))
        self.submit.reset_mock()
        self.calibrations("1b", pack, fraction=0.93)
        with self.assertRaises(SystemExit):
            self.invoke("train", "--size", "1b", "--execute")
        self.submit.assert_not_called()
        self.calibrations("1b", pack)
        self.invoke("train", "--size", "1b", "--execute")
        self.assertEqual(self.submit.call_count, 3)
        for call, count in zip(self.submit.call_args_list, a.LOSS_COUNTS):
            cmd = call.args[0]
            self.assertEqual(cmd[cmd.index("--losses")+1], str(count))
            self.assertEqual(cmd[cmd.index("--minutes")+1], "2760")
            self.assertIn("48:00:00", cmd)
            self.assertIn("--gpus-per-node=1", cmd)
            self.assertIn("ai", cmd)
            self.assertNotIn("600m", cmd)
        self.submit.reset_mock()
        folder = self.root / "1b" / "1"
        folder.mkdir(parents=True)
        (folder / "final.pt").touch()
        self.invoke("train", "--size", "1b", "--execute")
        self.assertEqual(self.submit.call_count, 2)
        with self.assertRaises(SystemExit):
            self.invoke("evaluate", "--size", "1b", "--execute")

    def test_mixed_uses_transformer_engine_without_compilation(self):
        self.pack(1024)
        self.invoke("calibrate", "--size", "600m", "--backend", "mixed", "--execute")
        self.assertEqual(self.submit.call_count, 3)
        for call in self.submit.call_args_list:
            cmd = call.args[0]
            self.assertEqual(cmd[cmd.index("--backend") + 1], "mixed")
            self.assertNotIn("--compile", cmd)

    def test_calibration_and_training_use_the_same_large_batches(self):
        packs = {ctx: self.pack(ctx) for ctx in (768, 1024)}
        for size, batch in (("400m", 46080), ("600m", 36864), ("1b", 23040)):
            for action in ("calibrate", "train"):
                with self.subTest(size=size, action=action):
                    if action == "train":
                        self.calibrations(size, packs[a.RUN_CONTEXT[size]])
                    self.submit.reset_mock()
                    self.invoke(action, "--size", size, "--execute")
                    self.assertEqual(self.submit.call_count, 3)
                    for call in self.submit.call_args_list:
                        cmd = call.args[0]
                        self.assertEqual(cmd[cmd.index("--padded-tokens") + 1], str(batch))

    def test_old_adam_rate_cannot_resume_or_calibrate(self):
        size = "600m"
        pack = self.pack(1024)
        self.calibrations(size, pack)
        cal = self.root / size / "cal-36864/8/calibration.json"
        previous = json.loads(cal.read_text()) | {"peak_lr": 3e-4}
        cal.write_text(json.dumps(previous))
        with self.assertRaises(SystemExit):
            self.invoke("train", "--size", size, "--execute")
        self.calibrations(size, pack)
        folder = self.root / size / "8"
        folder.mkdir(parents=True)
        (folder / "validation_curve.json").write_text(json.dumps({"signature": previous}))
        with self.assertRaises(SystemExit):
            self.invoke("train", "--size", size, "--execute")
        self.submit.assert_not_called()

    def test_stale_or_mismatched_calibration_is_rejected(self):
        pack = self.pack(1024)
        self.calibrations("600m", pack)
        for backend in ("native", "mixed"):
            with self.assertRaises(SystemExit):
                self.invoke("train", "--size", "600m", "--backend", backend, "--execute")
        trial = self.root / "600m" / f"cal-{a.model_batch('600m')}" / "8/calibration.json"
        data = json.loads(trial.read_text())
        data["engram_width"] = 64
        trial.write_text(json.dumps(data))
        with self.assertRaises(SystemExit):
            self.invoke("train", "--size", "600m", "--execute")
        self.submit.assert_not_called()

    def test_upload_follows_wave_on_cpu(self):
        pack = self.pack(512)
        self.calibrations("100m", pack)
        self.submit.side_effect = [SimpleNamespace(stdout=f"{n};anvil\n") for n in range(100, 110)]
        with patch.dict(os.environ, {"RICHPLM_HF_REPO": "me/anvil", "HF_TOKEN": "fixture"}):
            with self.assertRaises(SystemExit):
                self.invoke("train", "--execute")
            self.submit.assert_not_called()
            self.invoke("train", "--cpu-account", "cpus")
            self.submit.assert_not_called()
            self.invoke("train", "--cpu-account", "cpus", "--execute")
            self.assertEqual(self.submit.call_count, 4)
            last = self.submit.call_args.args[0]
            self.assertIn("--dependency=afterany:100:101:102", last)
            self.assertIn("shared", last)
            self.assertIn("cpus", last)
            self.assertIn("me/anvil", last)
            self.assertIn("public", last)
            self.assertNotIn("--gpus-per-node=1", last)
            self.assertTrue(all("HF_TOKEN" not in item.kwargs["env"] for item in self.submit.call_args_list))
            for k in a.LOSS_COUNTS:
                path = self.root / "100m" / str(k)
                path.mkdir(parents=True)
                (path / "final.pt").touch()
            self.invoke("evaluate", "--cpu-account", "cpus", "--execute")
            self.assertIn("--dependency=afterany:104:105:106", self.submit.call_args.args[0])
            self.invoke("upload", "--hf-visibility", "private", "--execute")
            retry = self.submit.call_args.args[0]
            self.assertIn("private", retry)
            self.assertNotIn("--gpus-per-node=1", retry)
            self.assertFalse(any(flag.startswith("--dependency") for flag in retry))

    def test_budget_and_context(self):
        self.assertEqual(list(a.RUN_CONTEXT.values()), [512, 768, 1024, 1024])
        total = 0
        for size, waves in zip(a.RUN_CONTEXT, (1, 3, 4, 6)):
            _, jobs, hours = a.estimate(a.TOKENS[a.RUN_CONTEXT[size]], a.rates(size))
            self.assertEqual(jobs, [waves] * 3)
            total += hours
        self.assertAlmostEqual(total, 1652.9, delta=0.1)
