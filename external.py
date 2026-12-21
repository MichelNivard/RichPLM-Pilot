"""Run frozen external evaluations, their sequence baseline and paired comparisons."""

import argparse
import csv
import json
from pathlib import Path

from fetch import sha256
from protocol import OPTIONAL


def read_records(catalog, tasks):
    with (catalog / "proteins.tsv").open() as f:
        return [r for r in csv.DictReader(f, delimiter="\t") if r["task"] in tasks]


def named_metrics(value, arm):
    """Use the actual comparator name in saved tables and JSON."""
    if isinstance(value, list):
        return [named_metrics(item, arm) for item in value]
    if isinstance(value, dict):
        return {
            (arm + k[5:] if k == "joint" or k.startswith("joint_") else k): named_metrics(v, arm)
            for k, v in value.items()
        }
    return value


def paired_results(task, left_dir, right_dir):
    pair = [json.loads((d / "results.json").read_text()) for d in (left_dir, right_dir)]
    A, B = pair
    if (
        A["arm"] != "mlm"
        or B["arm"] not in ("joint",) + OPTIONAL
        or any(x["task"] != task for x in pair)
    ):
        raise ValueError("expected matched MLM and auxiliary tasks")
    for key in (
        "catalog",
        "training_stream",
        "position",
        "baseline",
        "protocol",
        "inference_dtype",
    ):
        if A[key] != B[key]:
            raise ValueError("unmatched " + key)
    left, right = A["rows"], B["rows"]
    if [x["id"] for x in left] != [x["id"] for x in right]:
        raise ValueError("unmatched external cases")
    if task == "dms":
        from variant_eval import compare

        result = compare(left, right)
    else:
        from embedding_eval import compare

        result = compare(task, left, right)
    return pair, result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)
    s = sub.add_parser("sequence-baseline")
    s.add_argument("catalog", type=Path)
    s.add_argument("out", type=Path)
    s.add_argument("--threads", type=int, default=8)
    r = sub.add_parser("score")
    r.add_argument("task", choices=["dms", "ec", "loc", "tape"])
    r.add_argument("catalog", type=Path)
    r.add_argument("pack", type=Path)
    r.add_argument("checkpoint", type=Path)
    r.add_argument("out", type=Path)
    r.add_argument("--baseline", type=Path)
    r.add_argument("--device", default="cuda")
    r.add_argument("--batch", type=int, default=16)
    c = sub.add_parser("compare")
    c.add_argument("task", choices=["dms", "ec", "loc", "tape"])
    c.add_argument("left", type=Path)
    c.add_argument("right", type=Path)
    a = p.parse_args()
    if a.command == "compare":
        pair, result = paired_results(a.task, a.left, a.right)
        result = named_metrics(result, pair[1]["arm"])
        print(json.dumps(result, indent=2, allow_nan=False))
        return
    catalog_hash = sha256(a.catalog / "manifest.json")
    meta = json.loads((a.catalog / "manifest.json").read_text())
    for name in (
        ("proteins.tsv", "assays.tsv", "variants.tsv")
        if getattr(a, "task", None) == "dms"
        else ("proteins.tsv",)
    ):
        if sha256(a.catalog / name) != meta["files"][name]:
            raise ValueError("external catalog integrity error: " + name)
    if a.command == "sequence-baseline":
        from benchmarks import records_for, similarity

        similarity(a.catalog, records_for("ec", read_records(a.catalog, {"ec"})), a.out, a.threads)
        return
    import torch
    from model import load_checkpoint_model
    from protocol import pack_context
    from validation import training_stream

    if a.batch < 1:
        p.error("batch size must be positive")
    pack = json.loads((a.pack / "manifest.json").read_text())
    if pack.get("selection", {}).get("source", {}).get("catalog") != catalog_hash:
        raise ValueError("training pack was not screened against these external test sets")
    baseline = None
    if a.task == "ec":
        if not a.baseline:
            p.error("EC retrieval requires --baseline from sequence-baseline")
        base = json.loads(a.baseline.read_text())
        if base["catalog"] != catalog_hash:
            raise ValueError("sequence baseline uses a different catalog")
        baseline = base["hits"]
    model, ck = load_checkpoint_model(a.checkpoint, a.device)
    if model.preset.context != pack_context(pack):
        raise ValueError("checkpoint context differs from the evaluation pack")
    if torch.device(a.device).type == "cuda" and torch.cuda.is_bf16_supported():
        model.to(dtype=torch.bfloat16)
    sig = ck["signature"]
    if sig["pack"] != sha256(a.pack / "manifest.json") or ck["position"][1] < sig["tokens"]:
        raise ValueError("checkpoint is incomplete or used a different pack")
    signature = dict(
        protocol=1,
        inference_dtype=str(next(model.parameters()).dtype),
        task=a.task,
        arm=sig["arm"],
        position=ck["position"],
        training_stream=training_stream(sig),
        catalog=catalog_hash,
        checkpoint=sha256(a.checkpoint),
        baseline=sha256(a.baseline) if a.task == "ec" else None,
    )
    if sig.get("loss_version", 1) >= 5:
        signature["training_stream"]["loss_version"] = sig["loss_version"]
    a.out.mkdir(parents=True, exist_ok=True)
    import fcntl

    lock = (a.out / "score.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    marker = a.out / "signature.json"
    signed = json.dumps(signature, sort_keys=True)
    if marker.exists() and marker.read_text() != signed:
        raise ValueError("output belongs to a different experiment")
    if not marker.exists():
        temp = marker.with_suffix(".part")
        temp.write_text(signed)
        temp.replace(marker)
    final = a.out / "results.json"
    if final.exists():
        print(final)
        return
    rows = read_records(a.catalog, {a.task})
    coverage = dict(
        catalog_counts={
            k: v for k, v in meta.get("counts", {}).items() if k.startswith(a.task + "/")
        }
    )
    if a.task == "dms":
        from benchmarks import dms_audit
        from variant_eval import evaluate

        result = evaluate(model, a.catalog, rows, a.device, a.batch)
        coverage["audit"] = dms_audit(a.catalog, model.preset.context)
        coverage["undefined_correlations"] = sum(r["rho"] is None for r in result)
    else:
        from benchmarks import records_for
        from embedding_eval import evaluate

        result = evaluate(a.task, model, rows, a.device, a.batch, a.out, baseline)
        coverage["gallery_test_duplicates_removed"] = len(rows) - len(records_for(a.task, rows))
    coverage["scored_rows"] = len(result)
    tmp = final.with_suffix(".part")
    tmp.write_text(json.dumps({**signature, "coverage": coverage, "rows": result}, allow_nan=False))
    tmp.replace(final)
    print(final)


if __name__ == "__main__":
    main()
