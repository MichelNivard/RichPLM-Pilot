"""Variable-length, single-protein examples over contiguous memory-mapped tracks."""

import json
from pathlib import Path

import numpy as np
import torch
from fetch import sha256


class Corpus:
    def __init__(self, path, split, geometry=None):
        path = Path(path)
        root = path / split
        self.off = np.memmap(root / "offsets.bin", mode="r", dtype="<i8")
        self.length = np.diff(self.off).astype(np.int32)
        self.aa = np.memmap(root / "aa.bin", mode="r", dtype=np.uint8)
        self.ss = np.memmap(root / "ss.bin", mode="r", dtype=np.uint8)
        if len(self.aa) != self.off[-1] or len(self.ss) != len(self.aa):
            raise ValueError("incomplete residue tracks")
        self.ptr = None
        if geometry:
            g = Path(geometry)
            if json.loads((g / "manifest.json").read_text())["pack_sha256"] != sha256(
                path / "manifest.json"
            ):
                raise ValueError("geometry was prepared for another cohort")
            self.ptr = np.memmap(g / (split + ".ptr"), mode="r", dtype="<i8")
            self.xyz = np.memmap(g / (split + ".xyz"), mode="r", dtype="<f2").reshape(-1, 3)
            if len(self.ptr) != len(self.length):
                raise ValueError("incomplete geometry index")

    def batches(self, seed, epoch, padded_tokens, geom_only=False):
        rng = np.random.default_rng([seed, epoch])
        cuts = (64, 128, 192, 256, 384, 512)
        starts, pools, sizes = [], [], []
        low = 0
        for hi in cuts:
            eligible = (self.length > low) & (self.length <= hi)
            if geom_only:
                eligible &= self.ptr >= 0
            pool = np.flatnonzero(eligible).astype(np.int32)
            rng.shuffle(pool)
            pools.append(pool)
            size = max(1, padded_tokens // hi)
            sizes.append(size)
            starts.append(np.arange(0, len(pool), size, dtype=np.int32))
            low = hi
        bins = np.repeat(np.arange(len(cuts)), [len(x) for x in starts])
        offsets = np.concatenate(starts)
        order = rng.permutation(len(bins))

        def rows_at(k):
            b, j = bins[k], offsets[k]
            return pools[b][j : j + sizes[b]]

        if epoch == 0 and self.ptr is not None and not geom_only:
            for i, k in enumerate(order):
                if (self.ptr[rows_at(k)] >= 0).any():
                    order[0], order[i] = order[i], order[0]
                    break
        for k in order:
            yield rows_at(k)

    def get(self, rows, want_ss, want_xyz, device):
        length = self.length[rows]
        pos = np.arange((length.max() + 7) // 8 * 8, dtype=np.int64)
        valid = pos < length[:, None]
        idx = self.off[rows, None] + np.minimum(pos, length[:, None] - 1)

        def tensor(arr):
            return torch.from_numpy(arr).to(device)

        aa = tensor(np.where(valid, self.aa[idx], 21).astype(np.int64))
        ss = tensor(np.where(valid, self.ss[idx].astype(np.int64), -100)) if want_ss else None
        xyz = None
        if want_xyz:
            ptr = self.ptr[rows, None]
            idx = np.where(valid & (ptr >= 0), ptr + pos, 0)
            xyz = tensor(np.where((valid & (ptr >= 0))[:, :, None], self.xyz[idx], np.nan))
        return aa, tensor(valid), ss, xyz
