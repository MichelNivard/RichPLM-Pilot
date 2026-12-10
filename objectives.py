"""One AA-only forward, with masked residue labels and symmetric distance supervision."""

import math

import torch
import torch.nn.functional as F

LONG_RANGE = 24
LOSS_VERSION = 2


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


def sampled_errors(model, hidden, xyz, valid, count, generator, *, legacy=False):
    length = valid.sum(1)
    if legacy:
        i, j = pair_indices(length, count, generator)
    else:
        # Draw two distinct positions uniformly, then sort to count unordered pairs.
        n = length[:, None]
        shape = (len(n), count)
        a = (torch.rand(shape, device=n.device, generator=generator) * n).long()
        b = (torch.rand(shape, device=n.device, generator=generator) * (n - 1)).long()
        b = torch.minimum(b + (b >= a), n - 1)
        i, j = torch.minimum(a, b), torch.maximum(a, b)
    row = torch.arange(len(i), device=i.device)[:, None]
    left, right = model.distance_left_head(hidden), model.distance_right_head(hidden)
    scores = (left[row, i] * right[row, j]).sum(-1) + (left[row, j] * right[row, i]).sum(-1)
    scores = (
        scores.float() / (2 * math.sqrt(model.pair_rank))
        + model.distance_relpos_bias(j - i).squeeze(-1).float()
    )
    ci, cj = xyz[row, i].float(), xyz[row, j].float()
    use = (j > i) & torch.isfinite(ci).all(-1) & torch.isfinite(cj).all(-1)
    target = torch.log1p(
        torch.linalg.vector_norm(torch.nan_to_num(ci) - torch.nan_to_num(cj), dim=-1).clamp(max=64)
    )
    return (scores - target).square(), use, j - i


def sampled_distance(model, hidden, xyz, valid, count, generator):
    errors, use, _ = sampled_errors(model, hidden, xyz, valid, count, generator, legacy=True)
    return (errors * use).sum() / use.sum().clamp_min(1), use.sum()


def distance_scores(model, hidden, separation):
    left = model.distance_left_head(hidden)
    right = model.distance_right_head(hidden)
    directed = torch.bmm(left, right.transpose(1, 2)).float()
    symmetric = (directed + directed.transpose(1, 2)) / (2 * math.sqrt(model.pair_rank))
    return symmetric + model.distance_relpos_bias(separation).squeeze(-1).float()


def full_errors(model, hidden, xyz, valid):
    confident = valid & torch.isfinite(xyz).all(-1)
    rows = torch.where(confident.sum(1) >= 2)[0]
    if rows.numel() == 0:
        return hidden.new_empty((0, 0), dtype=torch.float32), valid[:0, :0], rows
    confident = confident[rows]
    coords = torch.where(confident[..., None], xyz[rows].float(), 0.0)
    pos = torch.arange(coords.shape[1], device=coords.device)
    separation = (pos[:, None] - pos).abs()
    scores = distance_scores(model, hidden[rows], separation)
    with torch.autocast(coords.device.type, enabled=False):
        target = torch.cdist(coords, coords).clamp_max_(64).log1p_()
    use = (pos[:, None] < pos) & confident[:, :, None] & confident[:, None, :]
    return (scores - target).square(), use, separation


def protein_mean(errors, eligible):
    # Each crop with one or more eligible pairs contributes one mean to the term.
    dims = tuple(range(1, errors.ndim))
    counts = eligible.sum(dims)
    means = errors.masked_fill(~eligible, 0).sum(dims) / counts.clamp_min(1)
    return means.sum() / (counts > 0).sum().clamp_min(1), counts.sum()


def full_distance(model, hidden, xyz, valid):
    errors, use, _ = full_errors(model, hidden, xyz, valid)
    return protein_mean(errors, use)


def step_loss(
    model, batch, arm, seed, step, pairs, distance_mode="full", loss_version=LOSS_VERSION
):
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

    losses = {"mlm": masked_ce(output["aa_logits"], aa)}
    counts = {}
    if structural:
        losses["3di"] = masked_ce(output["three_di_logits"][..., :20], ss)
    if arm == "joint":
        h = output["hidden"]
        if loss_version == 1:
            if distance_mode == "full":
                losses["distance"], counts["eligible_pairs"] = full_distance(model, h, xyz, valid)
            else:
                losses["distance"], counts["eligible_pairs"] = sampled_distance(
                    model, h, xyz, valid, pairs, gen
                )
        else:
            if distance_mode == "full":
                errors, use, separation = full_errors(model, h, xyz, valid)
            else:
                errors, use, separation = sampled_errors(model, h, xyz, valid, pairs, gen)
            losses["distance_global"], counts["eligible_pairs"] = protein_mean(errors, use)
            losses["distance_long"], counts["eligible_long_pairs"] = protein_mean(
                errors, use & (separation >= LONG_RANGE)
            )
    if loss_version == 1:
        loss = losses["mlm"] + 0.5 * losses.get("3di", 0) + 0.25 * losses.get("distance", 0)
    else:
        loss = sum(losses.values()) / len(losses)
    parts = {name: value.detach() for name, value in losses.items()}
    return loss, {**parts, **counts, "total_loss": loss.detach()}
