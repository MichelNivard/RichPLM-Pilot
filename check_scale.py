"""Optional CPU audit of individual gradient norms at the final encoder output."""

import argparse
from collections import defaultdict
from pathlib import Path
import json

import numpy as np
import torch
from torch.nn import functional as F

from protocol import LOSS_VERSION, PROFILE_VERSION, context_buckets
from batches import Corpus
from model import Preset, ProteinTransformer
from objectives import LONG_RANGE, corrupt, full_predictions, pair_errors, protein_mean, profile_kl


def measure(model, batch, seed):
    aa, valid, ss, xyz, cs = batch[:5]
    inp, masked = corrupt(aa, valid, torch.Generator().manual_seed(seed))
    with torch.no_grad():
        hidden = model.encode(inp, valid)
    h = hidden.detach().requires_grad_()

    def ce(head, target):
        return F.cross_entropy(head(h).flatten(0, 1), target.flatten(), reduction="sum") / (
            target != -100
        ).sum().clamp_min(1)

    scores, target, use, sep = full_predictions(model, h, xyz, valid)
    version = PROFILE_VERSION if len(batch) == 6 else LOSS_VERSION
    global_log, long_log = pair_errors(scores, target, version)
    long = use & (sep >= LONG_RANGE)
    if not long.any():
        raise ValueError("need eligible long-range pairs")
    terms = {
        "mlm": ce(model.aa, aa.masked_fill(~masked, -100)),
        "3di": ce(model.three_di, ss),
        "cs219": ce(model.cs219, cs),
        "distance_global": protein_mean(global_log, use)[0],
        "distance_long": protein_mean(long_log, long)[0],
    }
    coverage = {}
    if version == PROFILE_VERSION:
        aa_prob, aa_depth, di_prob, di_depth = batch[5]
        for name, prob, depth, include in (
            ("aa_profile", aa_prob, aa_depth, valid),
            ("three_di_profile", di_prob, di_depth, valid),
        ):
            terms[name], mass, count = profile_kl(getattr(model, name)(h), prob, depth, include)
            coverage[name] = dict(labels=int(count), weight=float(mass))
    # Accumulate the vector sum before taking the norm. Individual gradients
    # can point in different directions even when their norms are similar.
    total = torch.zeros_like(h)
    norms = {}
    for name, value in terms.items():
        grad = torch.autograd.grad(value, h, retain_graph=True)[0]
        total.add_(grad)
        norms[name] = grad.norm().item()
    return dict(
        n=len(aa),
        residues=int(valid.sum()),
        loss_version=version,
        coefficient=1 / len(terms),
        norms=norms,
        joint_norm=total.norm().item() / len(terms),
        profile_coverage=coverage,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pack", type=Path)
    parser.add_argument("--per-bin", type=int, default=1)
    parser.add_argument("--padded-tokens", type=int, default=1024)
    parser.add_argument("--max-batches", type=int, help="optional cap on the total CPU audit work")
    args = parser.parse_args()
    if min(args.per_bin, args.padded_tokens) < 1 or (
        args.max_batches is not None and args.max_batches < 1
    ):
        parser.error("use positive batch limits")
    data = Corpus(args.pack, "train", args.pack / "geometry")
    torch.manual_seed(7)
    profiles = data.loss_version == PROFILE_VERSION
    preset = Preset.for_size(data.model_size, data.context)
    buckets = context_buckets(data.context)
    model = ProteinTransformer(preset, profiles=profiles).train().requires_grad_(False)
    seen = defaultdict(int)
    results = []
    for step, rows in enumerate(data.batches(7, 0, args.padded_tokens)):
        upper = next(n for n in buckets if n >= data.length[rows].max())
        if seen[upper] >= args.per_bin or len(rows) < args.padded_tokens // upper:
            continue
        batch = data.get(rows, True, True, "cpu", want_cs219=True, want_profiles=profiles)
        result = measure(model, batch, 7 + step)
        seen[upper] += 1
        results.append(result)
        print(json.dumps(dict(bucket=upper, **result)), flush=True)
        if len(results) == len(buckets) * args.per_bin or len(results) == args.max_batches:
            break
    if not results:
        raise ValueError("no full batches for this audit")
    print(
        json.dumps(
            {
                "batches": len(results),
                "median_norms": {
                    name: float(np.median([r["norms"][name] for r in results]))
                    for name in results[0]["norms"]
                },
                "median_joint_norm": float(np.median([r["joint_norm"] for r in results])),
            }
        )
    )


if __name__ == "__main__":
    main()
