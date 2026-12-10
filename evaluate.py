"""Fixed-mask AA evaluation and identical fresh frozen-backbone probes for both arms."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from batches import Corpus
from model import load_checkpoint_model
from objectives import LONG_RANGE, corrupt, distance_scores, full_distance
from torch import nn
from protocol import residue_histogram


class Probe(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.pair_rank = 32
        self.distance_left_head = nn.Linear(width, 32)
        self.distance_right_head = nn.Linear(width, 32)
        self.distance_relpos_bias = nn.Embedding(512, 1)
        nn.init.zeros_(self.distance_relpos_bias.weight)
        self.ss = nn.Linear(width, 20)


def probe_fit(model, probe, data, steps, seed, device):
    opt = torch.optim.AdamW(probe.parameters(), lr=0.001)
    step = epoch = 0
    while step < steps:
        for rows in data.batches(seed, epoch, 2048, geom_only=True):
            aa, good, ss, xyz = data.get(rows, True, True, device)
            with torch.no_grad():
                hidden = model(aa, good)["hidden"]
            dist, _ = full_distance(probe, hidden, xyz, good)
            loss = dist + F.cross_entropy(probe.ss(hidden).transpose(1, 2), ss, ignore_index=-100)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            step += 1
            if step >= steps:
                break
        epoch += 1


def residue_baseline(pack, train, device):
    counts = json.loads((pack / "manifest.json").read_text()).get("train_aa_3di_counts")
    if counts is None:  # Older packs lack the cached training-only table.
        counts = np.zeros((20, 20), dtype=np.int64)
        for start in range(0, len(train.aa), 1_000_000):
            block = slice(start, start + 1_000_000)
            counts += residue_histogram(train.aa[block], train.ss[block])
    counts = np.asarray(counts)
    states = np.where(counts.sum(1) > 0, counts.argmax(1), counts.sum(0).argmax())
    return torch.as_tensor(states, device=device), int(counts.sum(0).argmax())


@torch.inference_mode()
def score(model, probe, data, seed, device, aa_baseline, majority_state):
    for row in range(len(data.length)):
        aa, good, ss, xyz = data.get(np.array([row]), True, True, device)
        gen = torch.Generator(device=device).manual_seed(seed + row)
        masked, selected = corrupt(aa, good, gen)
        logits = model(masked, good, return_hidden=False)["aa_logits"]
        nll = F.cross_entropy(logits[selected], aa[selected], reduction="sum").item()
        hidden = model(aa, good)["hidden"]
        result = dict(
            row=row,
            n=int(good.sum()),
            masked=int(selected.sum()),
            nll_sum=nll,
            ss_majority_accuracy=(ss[good] == majority_state).float().mean().item(),
            ss_aa_only_accuracy=(aa_baseline[aa[good]] == ss[good]).float().mean().item(),
            ss_accuracy=(probe.ss(hidden).argmax(-1)[good] == ss[good]).float().mean().item(),
            contact_precision=None,
            tested_pairs=0,
        )
        if data.ptr[row] >= 0:
            length = result["n"]
            pos = torch.arange(length, device=device)
            sep = (pos[:, None] - pos).abs()
            pred = distance_scores(probe, hidden[:, :length], sep)[0]
            coord = xyz[0, :length].float()
            ok = torch.isfinite(coord).all(1)
            i, j = torch.where(
                torch.triu((sep >= LONG_RANGE) & ok[:, None] & ok[None, :], diagonal=1)
            )
            k = min(length // 5, len(i))
            if k:
                selected_pairs = pred[i, j].topk(k, largest=False).indices
                contacts = (coord[i[selected_pairs]] - coord[j[selected_pairs]]).norm(dim=1) < 8
                result.update(
                    contact_precision=contacts.float().mean().item(),
                    tested_pairs=len(i),
                )
        yield result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("pack", type=Path)
    p.add_argument("geometry", type=Path)
    p.add_argument("checkpoint", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--split", choices=("valid", "test"), default="valid")
    p.add_argument("--probe-steps", type=int, default=2000)
    p.add_argument("--seed", type=int, default=91)
    p.add_argument("--device", default="cuda")
    a = p.parse_args()
    if a.probe_steps < 1:
        p.error("positive probe budget required")
    model, ck = load_checkpoint_model(str(a.checkpoint), a.device)
    from fetch import sha256

    if ck["signature"]["pack"] != sha256(a.pack / "manifest.json"):
        raise ValueError("checkpoint belongs to a different cohort")
    model.requires_grad_(False)
    torch.manual_seed(a.seed)
    probe = Probe(model.preset.width).to(a.device)
    train = Corpus(a.pack, "train", a.geometry)
    probe_fit(model, probe, train, a.probe_steps, a.seed, a.device)
    data = Corpus(a.pack, a.split, a.geometry)
    baseline = residue_baseline(a.pack, train, a.device)
    results = list(score(model, probe, data, a.seed, a.device, *baseline))
    a.out.mkdir(parents=True, exist_ok=True)
    with (a.out / "proteins.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=results[0])
        writer.writeheader()
        writer.writerows(results)
    contacts = [r["contact_precision"] for r in results if r["contact_precision"] is not None]
    summary = dict(
        split=a.split,
        proteins=len(results),
        scored_contacts=len(contacts),
        masked_nll=sum(r["nll_sum"] for r in results) / sum(r["masked"] for r in results),
        macro_3di=np.mean([r["ss_accuracy"] for r in results]),
        macro_3di_majority=np.mean([r["ss_majority_accuracy"] for r in results]),
        macro_3di_aa_only=np.mean([r["ss_aa_only_accuracy"] for r in results]),
        macro_3di_gain_over_aa_only=np.mean(
            [r["ss_accuracy"] - r["ss_aa_only_accuracy"] for r in results]
        ),
        macro_contact_precision=np.mean(contacts) if contacts else None,
        probe_steps=a.probe_steps,
        probe_distance_mode="full",
        seed=a.seed,
        pack=ck["signature"]["pack"],
        geom=sha256(a.geometry / "manifest.json"),
        train_position=ck["position"],
        training_stream={
            key: ck["signature"][key] for key in ("seed", "batch", "tokens", "pack", "geo")
        },
        arm=ck["signature"]["arm"],
        training_loss_version=ck["signature"].get("loss_version", 1),
        checkpoint_sha256=sha256(a.checkpoint),
    )
    (a.out / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
