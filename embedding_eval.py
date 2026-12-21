"""Frozen protein-level representations, enzyme retrieval, localization and fold classification."""

import json

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from benchmarks import AA, LOC, records_for
from protocol import DEFAULT_CONTEXT
from variant_eval import starts


@torch.inference_mode()
def embeddings(model, seqs, device, batch, out):
    # Sort by length, then batch tiles within length buckets. Persist complete blocks for restart.
    shape = (len(seqs), model.preset.width)
    context = getattr(model.preset, "context", DEFAULT_CONTEXT)
    path = out / "vectors.npy"
    marker = out / "embedded.json"
    cursor = json.loads(marker.read_text()) if marker.exists() else 0
    if cursor and not path.is_file():
        raise ValueError("embedding progress exists without the cached vectors")
    mem = np.lib.format.open_memmap(
        path, mode="r+" if path.exists() else "w+", dtype="float32", shape=shape
    )
    if mem.shape != shape or not 0 <= cursor <= len(seqs):
        raise ValueError("incompatible embedding cache")
    block_size = 512  # Number of proteins per cache write, independent of residue context.
    for start in range(cursor, len(seqs), block_size):
        subset = seqs[start : start + block_size]
        summed = np.zeros((len(subset), shape[1]), np.float32)
        tiles = []
        for row, seq in enumerate(subset):
            offsets = starts(len(seq), context)
            # Adjacent tiles share context. Each residue contributes exactly once to the pooled vector.
            bounds = [0] + [(a + context + b) // 2 for a, b in zip(offsets, offsets[1:])] + [len(seq)]
            for j, lo, hi in zip(offsets, bounds, bounds[1:]):
                tiles.append((row, seq[j : j + context], lo - j, hi - j))
        for i in range(0, len(tiles), batch):
            group = tiles[i : i + batch]
            width = max(len(x[1]) for x in group)
            ids = np.full((len(group), width), 21, np.int64)
            owners = []
            pool = np.zeros_like(ids, dtype=bool)
            for k, (row, seq, lo, hi) in enumerate(group):
                ids[k, : len(seq)] = [AA.index(c) for c in seq]
                pool[k, lo:hi] = True
                owners.append(row)
            t = torch.as_tensor(ids, device=device)
            h = model(t, t != 21)["hidden"]
            vectors = (
                (h.float() * torch.as_tensor(pool, device=device)[:, :, None]).sum(1).cpu().numpy()
            )
            np.add.at(summed, owners, vectors)
        mem[start : start + len(subset)] = summed / np.array([len(s) for s in subset])[:, None]
        mem.flush()
        tmp = marker.with_suffix(".part")
        tmp.write_text(str(start + len(subset)))
        tmp.replace(marker)
    return mem


def normalized(x):
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)


def evaluate(task, model, rows, device, batch, out, baseline=None):
    context = getattr(model.preset, "context", DEFAULT_CONTEXT)
    rows = records_for(task, rows)
    seqs = sorted({r["sequence"] for r in rows}, key=lambda s: (len(s), s))
    index = {s: i for i, s in enumerate(seqs)}
    vectors = embeddings(model, seqs, device, batch, out)
    train = [r for r in rows if r["split"] == "train"]
    test = [r for r in rows if r["split"] != "train"]

    def matrix(records):
        return np.array(vectors[[index[r["sequence"]] for r in records]], dtype=np.float32)

    x = matrix(train)
    q = matrix(test)
    results = [
        dict(
            id=r["split"] + "/" + r["id"],
            split=r["split"],
            context="full" if len(r["sequence"]) <= context else "windowed",
        )
        for r in test
    ]
    if task == "ec":
        gallery = normalized(x)
        queries = normalized(q)
        labels = {r["id"]: set(r["label"].split(";")) for r in train}
        neighbours = []
        for j in range(0, len(q), 16):
            neighbours.extend((queries[j : j + 16] @ gallery.T).argmax(1))
        for res, r, k in zip(results, test, neighbours):
            truth = set(r["label"].split(";"))
            hit = baseline.get(r["id"])
            res["identity_bin"] = (
                "no_hit"
                if hit is None
                else ("below30" if hit[1] < 30 else "30to50" if hit[1] < 50 else "50plus")
            )
            for name, pred in (
                ("embedding", labels[train[k]["id"]]),
                ("sequence", labels[hit[0]] if hit else set()),
            ):
                res[name + "_exact"] = int(bool(pred & truth))
                res[name + "_level3"] = int(
                    bool(
                        {".".join(x.split(".")[:3]) for x in pred}
                        & {".".join(x.split(".")[:3]) for x in truth}
                    )
                )
    elif task == "tape":
        labels = np.array([int(r["label"]) for r in train])
        folds = np.unique(labels)
        sums = np.zeros((len(folds), x.shape[1]), np.float64)
        np.add.at(sums, np.searchsorted(folds, labels), normalized(x))
        order = np.argsort(-(normalized(q) @ normalized(sums).T), axis=1, kind="stable")[:, :5]
        for res, r, idx in zip(results, test, order):
            truth = int(r["label"])
            res.update(top1=int(folds[idx[0]] == truth), top5=int(truth in folds[idx]))
    else:

        def targets(records):
            return np.array([[k in r["label"].split(";") for k in LOC] for r in records], dtype=int)

        y = targets(train)
        yt = targets(test)
        pred = np.zeros_like(yt, dtype=float)
        for i in range(len(LOC)):
            if np.unique(y[:, i]).size != 2:
                raise ValueError("missing localization training class " + LOC[i])
            clf = LogisticRegression(C=1.0, max_iter=1000, random_state=7)
            clf.fit(x, y[:, i])
            pred[:, i] = clf.decision_function(q)
        for res, target, scores in zip(results, yt, pred):
            res.update(target=target.tolist(), scores=scores.tolist())
    return results


def compare(task, left, right):
    rng = np.random.default_rng(7)
    output = {}
    groups = {"all": list(range(len(left)))}
    for i, r in enumerate(left):
        groups.setdefault(r["context"], []).append(i)
        if task == "ec":
            groups.setdefault(r["identity_bin"], []).append(i)
        if task == "tape":
            groups.setdefault(r["split"], []).append(i)
    for name, ids in groups.items():
        if task == "loc":
            target = np.array([left[i]["target"] for i in ids])
            scores = [np.array([rows[i]["scores"] for i in ids]) for rows in (left, right)]
            keep = (target.sum(0) > 0) & (target.sum(0) < len(target))
            valid = target[:, keep]
            if not keep.any():
                continue
            ap = [average_precision_score(valid, s[:, keep], average=None) for s in scores]
            boot = []
            for _ in range(500):
                ix = rng.integers(len(ids), size=len(ids))
                yb = valid[ix]
                observable = (yb.sum(0) > 0) & (yb.sum(0) < len(ix))
                if observable.all():
                    pair = [
                        average_precision_score(yb, s[ix][:, keep], average="macro") for s in scores
                    ]
                    boot.append(pair[1] - pair[0])
            output[name] = dict(
                n=len(ids),
                mlm_macro_ap=float(np.mean(ap[0])),
                joint_macro_ap=float(np.mean(ap[1])),
                difference=float(np.mean(ap[1] - ap[0])),
                ci95=np.quantile(boot, [0.025, 0.975]).tolist() if boot else None,
                bootstrap_draws=len(boot),
                by_class={k: [a, b] for k, a, b in zip(np.array(LOC)[keep], *ap)},
            )
        else:
            metrics = (
                ("embedding_exact", "embedding_level3", "sequence_exact", "sequence_level3")
                if task == "ec"
                else ("top1", "top5")
            )
            vals = {}
            for metric in metrics:
                a = np.array([left[i][metric] for i in ids])
                b = np.array([right[i][metric] for i in ids])
                d = b - a
                boot = [d[rng.integers(len(ids), size=len(ids))].mean() for _ in range(1000)]
                vals[metric] = dict(
                    mlm=a.mean(),
                    joint=b.mean(),
                    difference=d.mean(),
                    ci95=np.quantile(boot, [0.025, 0.975]).tolist(),
                )
            output[name] = dict(n=len(ids), metrics=vals)
    return output
