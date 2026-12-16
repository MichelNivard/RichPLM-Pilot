"""Optional CPU audit of individual gradient norms at the final encoder output."""

import argparse
from collections import defaultdict
from pathlib import Path
import json

import numpy as np
import torch
from torch.nn import functional as F

from protocol import LINEAR_MSE_SCALE, LOSS_VERSION, PROFILE_VERSION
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
    global_log, long_log, raw = pair_errors(scores, target, LOSS_VERSION)
    long = use & (sep >= LONG_RANGE)
    if not long.any():
        raise ValueError("need eligible long-range pairs")
    terms = dict(
        mlm=ce(model.aa, aa.masked_fill(~masked, -100)),
        three_di=ce(model.three_di, ss),
        cs219=ce(model.cs219, cs),
        global_log=protein_mean(global_log, use)[0],
        long_log=protein_mean(long_log, long)[0],
        raw_A2=protein_mean(raw, long)[0],
    )
    coverage = {}
    if len(batch) == 6:
        aa_prob, aa_depth, di_prob, di_depth = batch[5]
        for name, prob, depth, include in (
            ("aa_profile", aa_prob, aa_depth, valid),
            ("three_di_profile", di_prob, di_depth, valid),
        ):
            terms[name], mass, count = profile_kl(getattr(model, name)(h), prob, depth, include)
            coverage[name] = dict(labels=int(count), weight=float(mass))
    gradients = {
        name: torch.autograd.grad(value, h, retain_graph=True)[0] for name, value in terms.items()
    }
    norms = {key: grad.norm().item() for key, grad in gradients.items()}
    median = np.median([v for k, v in norms.items() if k != "raw_A2" and v > 0])
    return dict(
        n=len(aa),
        residues=int(valid.sum()),
        norms=norms,
        profile_coverage=coverage,
        raw_vs_typical=norms["raw_A2"] / median,
        raw_vs_rest=norms["raw_A2"]
        / sum(v for k, v in gradients.items() if k != "raw_A2").norm().item(),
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
    model = ProteinTransformer(Preset(), profiles=profiles).train().requires_grad_(False)
    seen = defaultdict(int)
    results = []
    for step, rows in enumerate(data.batches(7, 0, args.padded_tokens)):
        upper = next(n for n in (64, 128, 192, 256, 384, 512) if n >= data.length[rows].max())
        if seen[upper] >= args.per_bin or len(rows) < args.padded_tokens // upper:
            continue
        batch = data.get(rows, True, True, "cpu", want_cs219=True, want_profiles=profiles)
        result = measure(model, batch, 7 + step)
        seen[upper] += 1
        results.append(result)
        print(json.dumps(dict(bucket=upper, **result)), flush=True)
        if len(results) == 6 * args.per_bin or len(results) == args.max_batches:
            break
    if not results:
        raise ValueError("no full batches for this audit")
    ratios = np.array([r["raw_vs_typical"] for r in results])
    print("Median raw-to-typical gradient ratio", np.median(ratios))
    print("Median scaled-to-typical gradient ratio", np.median(ratios * LINEAR_MSE_SCALE))
    print(
        "Largest scaled-to-combined ratio",
        max(r["raw_vs_rest"] for r in results) * LINEAR_MSE_SCALE,
    )


if __name__ == "__main__":
    main()
