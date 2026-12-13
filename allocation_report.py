"""Write the allocation figures and tables from matched validation and external results."""

import argparse
import csv
import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from compare import read
from external import paired_results
from fetch import sha256

ARMS = ("mlm", "joint")
TASKS = ("dms", "ec", "loc", "tape")


def table(path, rows):
    with path.open("w", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def endpoint(runs, arm):
    """Use a historical final validation evaluation if no trajectory was recorded."""
    meta, rows = read(runs / "valid" / arm)
    if meta["split"] != "valid" or meta["arm"] != arm:
        raise ValueError("expected final validation results for " + arm)
    checkpoint = runs / "train" / arm / "final.pt"
    if checkpoint.exists() and sha256(checkpoint) != meta["checkpoint_sha256"]:
        raise ValueError(f"{arm} final validation belongs to a different checkpoint")
    if [int(r["row"]) for r in rows] != list(range(len(rows))):
        raise ValueError("unexpected historical validation row order")
    step, tokens, _, _, proteins = meta["train_position"]
    return dict(
        protocol=0,
        split="valid",
        seed=meta["seed"],
        mask_hash=meta.get("mask_hash"),
        signature={
            **meta["training_stream"],
            "arm": arm,
            "loss_version": meta.get("training_loss_version", 1),
        },
        masked_by_protein=[int(r["masked"]) for r in rows],
        points=[
            dict(
                step=step,
                tokens=tokens,
                proteins=proteins,
                nll_by_protein=[float(r["nll_sum"]) for r in rows],
            )
        ],
    )


def read_curves(runs):
    paths = [runs / "train" / arm / "validation_curve.json" for arm in ARMS]
    if all(p.exists() for p in paths):
        curves = [json.loads(p.read_text()) for p in paths]
    else:
        curves = [endpoint(runs, arm) for arm in ARMS]
    a, b = curves
    for key in ("masked_by_protein", "mask_hash", "protocol", "seed", "split"):
        if a[key] != b[key]:
            raise ValueError(f"unmatched validation {key}")
    stats = [
        {k: v for k, v in c["signature"].items() if k not in ("arm", "distance_mode")}
        for c in curves
    ]
    if (
        stats[0] != stats[1]
        or [c["signature"]["arm"] for c in curves] != list(ARMS)
        or a["split"] != "valid"
    ):
        raise ValueError("unmatched validation exposure or training configurations")
    counts = np.asarray(a["masked_by_protein"], dtype=np.int64)
    if not len(counts) or np.any(counts < 1):
        raise ValueError("invalid masked-token denominators")
    rng = np.random.default_rng(451)
    ix = rng.integers(len(counts), size=(2000, len(counts)))
    weights = counts[ix].sum(1)
    trajectories = [{p["tokens"]: p for p in c["points"]} for c in curves]
    shared = sorted(trajectories[0].keys() & trajectories[1].keys())
    if not shared:
        raise ValueError("no shared validation measurements yet")
    rows = []
    for tokens in shared:
        left, right = [t[tokens] for t in trajectories]
        if (left["step"], left["proteins"]) != (right["step"], right["proteins"]):
            raise ValueError("unmatched training positions")
        loss = np.array([p["nll_by_protein"] for p in (left, right)], dtype=float)
        if loss.shape != (2, len(counts)) or not np.isfinite(loss).all():
            raise ValueError("invalid per-protein losses")
        base, joint = loss.sum(1) / counts.sum()
        delta = loss[1] - loss[0]
        lo, hi = np.quantile(delta[ix].sum(1) / weights, [0.025, 0.975])
        rows.append(
            dict(
                training_residues=tokens,
                training_proteins=left["proteins"],
                step=left["step"],
                validation_proteins=len(counts),
                masked_tokens=int(counts.sum()),
                mlm_nll=base,
                joint_nll=joint,
                joint_minus_mlm=joint - base,
                ci_low=lo,
                ci_high=hi,
            )
        )
    return stats[0], rows


def plot(rows, out, joint_label):
    tokens = np.array([r["training_residues"] for r in rows])
    divisor = 1e6 if max(tokens) >= 1e6 else 1
    x = tokens / divisor
    fig, (a, b) = plt.subplots(
        2, 1, figsize=(7.1, 5.4), sharex=True, height_ratios=(2, 1.15), layout="constrained"
    )
    for key, label, color in (
        ("mlm_nll", "Sequence only", "#3864a2"),
        ("joint_nll", joint_label, "#b04c19"),
    ):
        a.plot(x, [r[key] for r in rows], marker="o", markersize=3.5, color=color, label=label)
    a.set_title("Masked amino-acid prediction on held-out proteins", loc="left")
    a.set_ylabel("Validation loss\n(nats / selected residue)")
    a.legend(frameon=False)
    b.axhline(0, color="0.35", lw=1)
    delta = [r["joint_minus_mlm"] for r in rows]
    low, high = [[r[k] for r in rows] for k in ("ci_low", "ci_high")]
    if len(x) > 1:
        b.fill_between(x, low, high, color="#bc7c62", alpha=0.24, label="Paired 95% interval")
    else:
        b.vlines(x, low, high, color="#bc7c62", linewidth=3, label="Paired 95% interval")
    b.plot(x, delta, "o-", color="#843c22", ms=3.5)
    b.set_ylabel("Joint minus\nsequence only")
    b.legend(frameon=False, fontsize=8)
    b.set_xlabel("Training residues seen per arm" + (" (millions)" if divisor > 1 else ""))
    for ax in (a, b):
        ax.spines[["right", "top"]].set_visible(False)
        ax.grid(axis="y", alpha=0.17)
    for ext in ("png", "pdf"):
        fig.savefig(out / ("validation_loss." + ext), dpi=220)
    plt.close(fig)


def benchmark_table(runs, signature, final, out):
    rows = []
    hashes = [sha256(runs / "train" / arm / "final.pt") for arm in ARMS]
    catalog = None
    for task in TASKS:
        pair, results = paired_results(task, *(runs / "external" / task / arm for arm in ARMS))
        for data, digest in zip(pair, hashes):
            p = data["position"]
            if (
                data["checkpoint"] != digest
                or (p[0], p[1], p[4])
                != (final["step"], final["training_residues"], final["training_proteins"])
                or any(signature[k] != v for k, v in data["training_stream"].items())
            ):
                raise ValueError(f"{task} does not match the final validation run")
            if catalog is not None and data["catalog"] != catalog:
                raise ValueError("external evaluations use different catalogs")
            catalog = data["catalog"]
        (out / f"{task}_paired.json").write_text(json.dumps(results, indent=2, allow_nan=False))
        for group, g in results.items():
            if task == "dms":
                metrics = {"Spearman correlation": g}
            elif task == "loc":
                metrics = {
                    "macro average precision": {
                        **g,
                        "mlm": g["mlm_macro_ap"],
                        "joint": g["joint_macro_ap"],
                    }
                }
            else:
                metrics = g["metrics"]
            for metric, m in metrics.items():
                lo, hi = m["ci95"] or (None, None)
                rows.append(
                    dict(
                        task=task,
                        group=group,
                        metric=metric,
                        proteins=g.get("proteins", g.get("n")),
                        assays=g.get("assays", ""),
                        mlm=m["mlm"],
                        joint=m["joint"],
                        joint_minus_mlm=m["difference"],
                        ci_low=lo,
                        ci_high=hi,
                    )
                )
    return rows


def gpu_hours(runs, export):
    """Sum elapsed seconds times allocated GPUs for each arm's registered training jobs."""
    owners = {}
    totals = dict.fromkeys(ARMS, 0.0)
    for arm in ARMS:
        ledger = runs / "train" / arm / "submissions.tsv"
        for line in ledger.read_text().splitlines():
            job, _, _ = line.split()
            if job in owners:
                raise ValueError(f"duplicate job {job} in submission ledgers")
            owners[job] = arm
    with export.open() as f:
        seen = set()
        for r in csv.DictReader(f, delimiter="|"):
            job = r["JobIDRaw"].strip()
            if job not in owners:
                continue
            if job in seen:
                raise ValueError(f"ambiguous accounting rows for job {job}")
            seen.add(job)
            state = r["State"].split()[0].rstrip("+")
            if state not in {
                "COMPLETED",
                "CANCELLED",
                "FAILED",
                "TIMEOUT",
                "NODE_FAIL",
                "OUT_OF_MEMORY",
                "PREEMPTED",
                "BOOT_FAIL",
                "DEADLINE",
            }:
                raise ValueError(f"job {job} has unfinished accounting ({state})")
            seconds = int(r["ElapsedRaw"])
            resources = dict(v.split("=", 1) for v in r["AllocTRES"].split(",") if "=" in v)
            gpus = int(resources.get("gres/gpu", 0)) or sum(
                int(v) for k, v in resources.items() if k.startswith("gres/gpu:")
            )
            if seconds and not gpus:
                raise ValueError(f"missing allocated GPU count for job {job}")
            totals[owners[job]] += seconds * gpus / 3600
    if seen != owners.keys() or not all(totals.values()):
        raise ValueError("accounting export must cover training jobs from both arms")
    return totals


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=Path)
    parser.add_argument(
        "--curves-only",
        action="store_true",
        help="compare currently available matched validation points",
    )
    parser.add_argument(
        "--sacct-file", type=Path, help="pipe-delimited Slurm training-job accounting export"
    )
    args = parser.parse_args()
    signature, curve = read_curves(args.runs)
    last = curve[-1]
    if not args.curves_only and last["training_residues"] < signature["tokens"]:
        parser.error(
            "both training arms must finish for the external report; use --curves-only for an interim figure"
        )
    out = args.runs / ("allocation-curves" if args.curves_only else "allocation-report")
    out.mkdir(parents=True, exist_ok=True)
    table(out / "validation_loss.csv", curve)
    joint_label = "Sequence + structure"
    if signature.get("loss_version", 1) >= 4:
        joint_label += " + CS219"
    plot(curve, out, joint_label)
    text = [
        "# RichPLM pilot allocation evidence",
        "",
        f"Both curves measure held-out masked amino-acid loss for **Sequence only** and **{joint_label}**.",
        "",
        f"The two encoders saw {last['training_proteins']:,} protein presentations and {last['training_residues']:,} residues per arm at the last shared measurement. The validation set contributed {last['masked_tokens']:,} selected amino acids across {last['validation_proteins']:,} proteins.",
        "",
        f"At that exposure, the sequence-only loss was **{last['mlm_nll']:.4f}** and the joint loss was **{last['joint_nll']:.4f}** nats per selected amino acid. The joint-minus-sequence-only difference was **{last['joint_minus_mlm']:+.4f}** (paired 95% interval {last['ci_low']:+.4f} to {last['ci_high']:+.4f}). A negative difference favours the joint model.",
        "",
        "![Held-out validation loss](validation_loss.png)",
        "",
        "Both encoders received identical corrupted validation sequences. The denominator is all selected residues pooled across proteins. Pointwise intervals resample paired proteins and are conditional on this training seed.",
        "",
    ]
    if args.sacct_file:
        if args.curves_only:
            parser.error("attach final training accounting to the complete report")
        totals = gpu_hours(args.runs, args.sacct_file)
        text += [
            "## Recorded training compute",
            "",
            "| Arm | GPU-hours | Million training residues per GPU-hour |",
            "|---|---:|---:|",
        ]
        for arm, name in zip(ARMS, ("Sequence only", joint_label)):
            text.append(
                f"| {name} | {totals[arm]:.2f} | {last['training_residues'] / 1e6 / totals[arm]:.3f} |"
            )
        text += [
            "",
            "Slurm elapsed time × allocated GPUs, summed over the training job ledgers. Includes inline validation and recorded training retries. Calibration and separate evaluation jobs are outside these totals.",
            "",
        ]
    if len(curve) == 1:
        text += ["Only one matched point is available. The figure shows that observation.", ""]
    if not args.curves_only:
        rows = benchmark_table(args.runs, signature, last, out)
        if rows:
            table(out / "external_results.csv", rows)
        text += [
            "## External validation at the final matched exposure",
            "",
            "| Benchmark | Panel | Metric | Proteins | Sequence only | Joint | Difference (95% interval) |",
            "|---|---|---|---:|---:|---:|---|",
        ]
        names = {"dms": "ProteinGym", "ec": "CLEAN", "loc": "DeepLoc", "tape": "TAPE"}
        for r in rows:
            task, group, m = r["task"], r["group"], r["metric"]
            if not (
                task == "dms"
                or (task in ("ec", "loc") and group == "all")
                or (task == "tape" and group.startswith("test_"))
            ):
                continue
            if m.startswith("sequence_"):
                continue
            ci = (
                "interval unavailable"
                if r["ci_low"] is None
                else f"{r['ci_low']:+.3f} to {r['ci_high']:+.3f}"
            )
            text.append(
                f"| {names[task]} | {group.replace('_', ' ')} | {m.replace('_', ' ')} | {r['proteins']} | {r['mlm']:.3f} | {r['joint']:.3f} | {r['joint_minus_mlm']:+.3f} ({ci}) |"
            )
        for task, name in names.items():
            if not any(r["task"] == task for r in rows):
                text.append(f"| {name} | No jointly scorable endpoint | — | 0 | — | — | — |")
        text += [
            "",
            "Higher scores are better on the external tasks. Each difference uses paired observations. ProteinGym uses jointly scorable assays. Its full-activity panel overlaps the full-context panel. The CSV and task JSON files give the full breakdown, including the CLEAN sequence-search baseline and scorable counts.",
            "",
        ]
    text += [
        (
            f"Training pack SHA-256 `{signature['pack']}`. Training seed `{signature['seed']}`. "
            f"Encoder training used {'TorchInductor' if signature.get('compile') else 'eager PyTorch'}."
        ),
        "",
    ]
    (out / "report.md").write_text("\n".join(text))
    print(out / "report.md")


if __name__ == "__main__":
    main()
