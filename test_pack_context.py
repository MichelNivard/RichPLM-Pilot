"""Verify that every UniRef track and optional profile uses the same deterministic crop."""

import hashlib
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import pyarrow.parquet as pq

from batches import Corpus
from cohort import materialize
from fetch import sha256
from geometry import centered_coordinates
import profiles
from protocol import pack_context
from smoke import uniref_fixture
from smoke_profiles import fixture as profile_fixture
from uniref import AA_IDS, aligned_rows, build_pool


class TestPackContext(unittest.TestCase):
    def test_long_chain(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            default_pool = uniref_fixture(root, long_length=1300)
            companion, records = profile_fixture(root)
            source = {"profiles": profiles.inventory(companion)[1]}
            shard = root / "part-000001.parquet"
            row_count = pq.ParquetFile(shard).metadata.num_rows
            shards = [dict(name=shard.name, rows=row_count, sha256=sha256(shard))]
            seq, _, ss, cs, coords, scores, uid, _ = max(
                aligned_rows(shard, row_count), key=lambda row: len(row[0])
            )
            record = next(r for r in records if r["uniref30_id"] == uid)
            amino = seq.translate(AA_IDS)
            seed = int.from_bytes(hashlib.sha256(amino).digest()[:8], "little")
            for context in (512, 768, 1024):
                with self.subTest(context=context):
                    pool, out = root / f"pool-{context}", root / f"pack-{context}"
                    pool.mkdir()
                    out.mkdir()
                    manifest = build_pool(root, pool, "fixture", shards, context=context)
                    self.assertEqual(pack_context(manifest), context)
                    if context == 512:
                        self.assertNotIn("max_length", manifest)
                        self.assertEqual(
                            sha256(pool / "manifest.json"), sha256(default_pool / "manifest.json")
                        )
                    self.assertEqual(
                        sha256(pool / "train.fasta"), sha256(default_pool / "train.fasta")
                    )
                    info = {"kind": "calibration", "source": source}
                    offsets = np.fromfile(pool / "train/offsets.bin", "<i8")
                    selected = np.array([np.argmax(np.diff(offsets))])
                    materialize(pool, out, selected, info, companion)
                    pack = json.loads((out / "manifest.json").read_text())
                    self.assertEqual(pack_context(pack), context)
                    data = Corpus(out, "train", out / "geometry")
                    aa, valid, three_di, xyz, cs219, targets = data.get(
                        np.array([0]), True, True, "cpu", want_cs219=True, want_profiles=True
                    )
                    start = seed % (len(seq) - context + 1)
                    self.assertGreater(start, 0)
                    crop = slice(start, start + context)
                    self.assertEqual(valid.sum().item(), context)
                    np.testing.assert_array_equal(aa[0], np.frombuffer(amino[crop], "u1"))
                    np.testing.assert_array_equal(three_di[0], ss[crop])
                    np.testing.assert_array_equal(cs219[0], cs[crop])
                    np.testing.assert_array_equal(
                        xyz[0], centered_coordinates(coords[crop], scores[crop])
                    )
                    for k, name in enumerate(profiles.PROFILE_NAMES):
                        prob = np.frombuffer(record[name + "_pssm"], "u1").reshape(-1, 20)
                        depth = np.frombuffer(record[name + "_support"], "<u4")
                        np.testing.assert_array_equal(targets[2 * k][0], prob[crop])
                        np.testing.assert_array_equal(targets[2 * k + 1][0], depth[crop])


if __name__ == "__main__":
    unittest.main()
