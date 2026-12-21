"""Offline context checks for probes, windowed scoring and matched arm reports."""

import tempfile
import unittest
from importlib.util import find_spec
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from benchmarks import AA, assay_context, dms_audit
from evaluate import Probe
from model import Preset
from protocol import CONTEXTS
from validation import training_stream


class TokenModel:
    """Expose each token so the tests can check windows and residue ownership."""

    def __init__(self, context):
        self.preset = SimpleNamespace(width=len(AA), context=context)
        self.lengths = []

    def __call__(self, ids, valid, *, return_hidden=True):
        self.lengths.extend(valid.sum(1).tolist())
        if not return_hidden:
            assert torch.all((ids == 22).sum(1) == 1)
            return {"aa_logits": torch.zeros(*ids.shape, len(AA))}
        return {"hidden": torch.nn.functional.one_hot(ids, 22)[:, :, :len(AA)]}


class TestEvalContext(unittest.TestCase):
    def test_probe_and_paired_signatures(self):
        default = {"preset": Preset().to_dict(), "seed": 7}
        self.assertEqual(training_stream(default), {"seed": 7})
        for context in CONTEXTS:
            probe = Probe(8, context=context)
            self.assertEqual(probe.distance_relpos_bias.num_embeddings, context)
            preset = Preset.for_size("1b", context).to_dict()
            sig = dict(preset=preset, seed=7, peak_lr=1e-4)
            self.assertEqual(training_stream(sig), sig)

    @unittest.skipUnless(find_spec("scipy"), "requires external benchmark dependencies")
    def test_shared_assay_catalog_and_masked_sites(self):
        from variant_eval import evaluate, context_start

        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            (root / "assays.tsv").write_text(
                "assay\tprotein\tcategory\tlength\tcontext\tfirst\tlast\tsingles\tin_panel\n"
                "A\tP\tActivity\t900\tmulti_window\t50\t700\t2\t1\n"
            )
            (root / "variants.tsv").write_text(
                "assay\tposition\talternate\tscore\nA\t50\tC\t1\nA\t700\tD\t2\n"
            )
            records = [dict(id="A", sequence="A" * 900)]
            for context, kind in [(512, "multi_window"), (768, "one_window"), (1024, "full")]:
                model = TokenModel(context)
                row, = evaluate(model, root, records, "cpu", 2)
                self.assertEqual(row["context"], kind)
                self.assertEqual(model.lengths, [min(context, 900)] * 2)
                self.assertEqual(dms_audit(root, context), {"panel_" + kind: 1})
                n = context * 2 + 17
                self.assertEqual(assay_context(n, 1, context, context), "one_window")
                self.assertEqual(assay_context(n, 1, context + 1, context), "multi_window")
                for i in range(n):
                    offset = context_start(n, i, 0, n - 1, context)
                    self.assertTrue(offset <= i < offset + context <= n)

    @unittest.skipUnless(find_spec("sklearn"), "requires external benchmark dependencies")
    def test_embedding_windows_pool_each_position_once(self):
        from embedding_eval import embeddings

        rng = np.random.default_rng(42)
        for context in CONTEXTS:
            model = TokenModel(context)
            lengths = [51, context, context + 1, 2 * context + 17]
            seqs = ["".join(rng.choice(list(AA), n)) for n in lengths]
            expected = [[s.count(c) / len(s) for c in AA] for s in seqs]
            with tempfile.TemporaryDirectory() as d:
                actual = embeddings(model, seqs, "cpu", 3, Path(d))
                np.testing.assert_allclose(actual, expected, rtol=1e-6)
                self.assertEqual(max(model.lengths), context)


if __name__ == "__main__":
    unittest.main()
