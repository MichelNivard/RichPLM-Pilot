"""One AA-only forward, with masked residue labels and sampled symmetric geometry."""

import math

import torch
import torch.nn.functional as F


def corrupt(aa, valid, generator):
    selected = (torch.rand(aa.shape, generator=generator, device=aa.device) < 0.15) & valid
    # Guarantee a label even on a very short chain; leave batch shape static.
    selected[:, 0] |= ~selected.any(1)
    draw = torch.rand(aa.shape, generator=generator, device=aa.device)
    random_aa = torch.randint(20, aa.shape, generator=generator, device=aa.device)
    inputs = torch.where(selected & (draw < 0.8), 22, aa)
    inputs = torch.where(selected & (draw >= 0.8) & (draw < 0.9), random_aa, inputs)
    return inputs, selected


def pair_indices(length, count, generator):
    shape = (len(length), count)

    def rand():
        return torch.rand(shape, device=length.device, generator=generator)

    # Half short/medium (separation 6..23), half long (>=24), including far negatives.
    # Uniform draws of two endpoints in a shortened interval define the long proposals.
    n = length[:, None]
    sep = 6 + (rand() * 18).long()
    short_i = (rand() * (n - sep)).long()
    a, b = (rand() * (n - 24)).long(), (rand() * (n - 24)).long()
    short = torch.arange(count, device=n.device) < count // 2
    return torch.where(short, short_i, torch.minimum(a, b)), torch.where(
        short, short_i + sep, torch.maximum(a, b) + 24
    )


def sampled_distance(model, hidden, xyz, valid, count, generator):
    i, j = pair_indices(valid.sum(1), count, generator)
    row = torch.arange(len(i), device=i.device)[:, None]
    left, right = model.distance_left_head(hidden), model.distance_right_head(hidden)
    scores = (left[row, i] * right[row, j]).sum(-1) + (left[row, j] * right[row, i]).sum(-1)
    scores = (
        scores.float() / (2 * math.sqrt(model.pair_rank))
        + model.distance_relpos_bias(j - i).squeeze(-1).float()
    )
    ci, cj = xyz[row, i].float(), xyz[row, j].float()
    use = torch.isfinite(ci).all(-1) & torch.isfinite(cj).all(-1)
    target = torch.log1p(
        torch.linalg.vector_norm(torch.nan_to_num(ci) - torch.nan_to_num(cj), dim=-1).clamp(max=64)
    )
    return ((scores - target).square() * use).sum() / use.sum().clamp_min(1), use.sum()


def step_loss(model, batch, arm, seed, step, pairs):
    aa, valid, ss, xyz = batch
    gen = torch.Generator(device=aa.device).manual_seed(seed + step)
    inputs, selected = corrupt(aa, valid, gen)
    structural = arm != "mlm"
    output = model(
        inputs,
        valid,
        objectives={"3di"} if structural else set(),
        return_hidden=arm == "joint",
    )

    def masked_ce(logits, labels):
        return F.cross_entropy(logits.float().transpose(1, 2), labels.masked_fill(~selected, -100))

    loss = masked_ce(output["aa_logits"], aa)
    parts = {"mlm": loss.detach()}
    if structural:
        tokens = masked_ce(output["three_di_logits"][..., :20], ss)
        parts["3di"] = tokens.detach()
        loss = loss + 0.5 * tokens
    if arm == "joint":
        distance, labels = sampled_distance(model, output["hidden"], xyz, valid, pairs, gen)
        parts.update(distance=distance.detach(), eligible_pairs=labels.detach())
        loss = loss + 0.25 * distance
    return loss, parts
