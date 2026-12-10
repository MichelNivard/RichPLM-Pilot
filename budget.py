"""Set a common token target using measured end-to-end single-H100 calibration rates."""

import argparse
import json
import math
from pathlib import Path


def steady_rate(path):
    with path.open() as f:
        rows = [json.loads(line) for line in f if line.strip()]
    if len(rows) < 5 or any(b["tokens"] <= a["tokens"] for a, b in zip(rows, rows[1:])):
        raise ValueError(f"{path}: need 5 or more increasing log entries from a clean calibration")
    # Discard initialization and two logging intervals. Rebuild elapsed seconds
    # from interval token counts and rates; different length buckets cost differently.
    deltas = [(b["tokens"] - a["tokens"], b["tokens_s"]) for a, b in zip(rows[2:], rows[3:])]
    return sum(n for n, _ in deltas) / sum(n / r for n, r in deltas)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("pack", type=Path)
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--rates", nargs=2, type=float, metavar=("MLM", "JOINT"))
    g.add_argument(
        "--calibration", type=Path, help="parent of mlm/steps.jsonl and joint/steps.jsonl"
    )
    p.add_argument("--hours-per-arm", type=float, default=400)
    p.add_argument("--efficiency", type=float, default=0.9)
    p.add_argument("--max-passes", type=int, default=3)
    p.add_argument("--token-value", action="store_true")
    a = p.parse_args()
    rates = a.rates or [
        steady_rate(a.calibration / arm / "steps.jsonl") for arm in ("mlm", "joint")
    ]
    if min(*rates, a.hours_per_arm, a.max_passes) <= 0 or not 0 < a.efficiency <= 1:
        p.error("invalid rates or budget")
    train = json.loads((a.pack / "manifest.json").read_text())["splits"]["train"]
    target = math.floor(
        min(train["tokens"] * a.max_passes, 3600 * a.hours_per_arm * a.efficiency * min(rates))
    )
    print(
        target
        if a.token_value
        else json.dumps(
            dict(
                common_tokens=target,
                passes=target / train["tokens"],
                train_unique=train["rows"],
                measured_residues_s=rates,
                projected_hours=[target / (3600 * r * a.efficiency) for r in rates],
            )
        )
    )


if __name__ == "__main__":
    main()
