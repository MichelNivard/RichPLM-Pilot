"""Aggregate ProteinGym correlations on the pinned experimental panel."""

import csv
import itertools
from collections import defaultdict

import numpy as np
import torch
from scipy.stats import spearmanr
from benchmarks import assay_context
from protocol import DEFAULT_CONTEXT

ALPHABET = "ACDEFGHIKLMNPQRSTVWY"


def starts(length, context=DEFAULT_CONTEXT):
    if length <= context:
        return [0]
    end = length - context
    return sorted(set(range(0, end + 1, context // 2)) | {end})


def context_start(length, i, first, last, context=DEFAULT_CONTEXT):
    if length <= context:
        return 0
    if last - first < context:
        return min(max((first + last + 1 - context) // 2, 0), length - context)
    return min(starts(length, context), key=lambda j: abs(j + (context - 1) / 2 - i))


@torch.inference_mode()
def evaluate(model, catalog, records, device, batch_size):
    context = getattr(getattr(model, "preset", None), "context", DEFAULT_CONTEXT)
    sequences = {r["id"]: r["sequence"] for r in records}
    with (catalog / "assays.tsv").open() as f:
        meta = {r["assay"]: r for r in csv.DictReader(f, delimiter="\t") if r["in_panel"] == "1"}
    cache = {}
    rows = []
    with (catalog / "variants.tsv").open() as f:
        for assay, variants in itertools.groupby(
            csv.DictReader(f, delimiter="\t"), key=lambda r: r["assay"]
        ):
            m = meta[assay]
            seq = sequences[assay]
            first = int(m["first"]) - 1
            last = int(m["last"]) - 1
            cases = [
                (int(r["position"]) - 1, ALPHABET.index(r["alternate"]), float(r["score"]))
                for r in variants
            ]
            sites = {
                i: (seq, context_start(len(seq), i, first, last, context), i) for i, _, _ in cases
            }
            uncached = [key for key in sites.values() if key not in cache]
            for a in range(0, len(uncached), batch_size):
                keys = uncached[a : a + batch_size]
                ids = torch.tensor(
                    [[ALPHABET.index(c) for c in seq[j : j + context]] for _, j, i in keys],
                    device=device,
                )
                pos = torch.tensor([i - j for _, j, i in keys], device=device)
                index = torch.arange(len(keys), device=device)
                ids[index, pos] = 22
                logits = (
                    model(ids, torch.ones_like(ids, dtype=torch.bool), return_hidden=False)[
                        "aa_logits"
                    ][index, pos]
                    .float()
                    .cpu()
                    .numpy()
                )
                cache.update(zip(keys, logits))
            # The log-softmax normalizer cancels in the mutant-minus-WT difference.
            pred = np.array(
                [
                    cache[sites[i]][alt] - cache[sites[i]][ALPHABET.index(seq[i])]
                    for i, alt, _ in cases
                ]
            )
            observed = np.array([s for _, _, s in cases])
            rho = (
                float(spearmanr(pred, observed).statistic)
                if np.ptp(pred) and np.ptp(observed)
                else None
            )
            rows.append(
                dict(
                    id=assay,
                    group=m["protein"],
                    category=m["category"],
                    context=assay_context(len(seq), first, last, context),
                    n=len(cases),
                    rho=rho,
                )
            )
    return rows


def compare(left, right, draws=2000):
    output = {}
    for context in ("full", "one_window", "multi_window", "full_activity"):
        groups = defaultdict(list)
        for a, b in zip(left, right, strict=True):
            if (a["group"], a["context"], a["category"], a["n"]) != (
                b["group"],
                b["context"],
                b["category"],
                b["n"],
            ):
                raise ValueError("unmatched DMS observations")
            if context == "full_activity":
                if a["context"] != "full" or a["category"] != "Activity":
                    continue
            elif a["context"] != context:
                continue
            if a["rho"] is not None and b["rho"] is not None:
                groups[a["group"], a["category"]].append([a["rho"], b["rho"]])
        if not groups:
            continue
        proteins = sorted({k[0] for k in groups})
        cats = sorted({k[1] for k in groups})
        values = np.full((len(proteins), len(cats), 2), np.nan)
        for (p, c), vals in groups.items():
            values[proteins.index(p), cats.index(c)] = np.mean(vals, axis=0)

        def aggregate(arr):
            counts = np.isfinite(arr[:, :, 0]).sum(0)
            keep = counts > 0
            return (np.nansum(arr[:, keep, :], axis=0) / counts[keep, None]).mean(0)

        means = aggregate(values)
        rng = np.random.default_rng(7)
        delta = []
        for _ in range(draws):
            pair = aggregate(values[rng.integers(len(proteins), size=len(proteins))])
            delta.append(pair[1] - pair[0])
        output[context] = dict(
            assays=sum(map(len, groups.values())),
            proteins=len(proteins),
            mlm=means[0],
            joint=means[1],
            difference=means[1] - means[0],
            ci95=np.quantile(delta, [0.025, 0.975]).tolist(),
        )
    return output
