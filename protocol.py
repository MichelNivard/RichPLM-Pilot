"""Loss protocol shared by the CPU cohort planner and the trainer."""

# v1: legacy distance loss. v2: equal-weight distances, masked 3Di.
# v3: equal-weight distances, 3Di at every labeled residue.
# v4: add independent dense CS219 supervision to the joint arm.
# v5: uncapped geometry and a third, linear long-range loss.
# v6: cap both sides of the global log term only.
# v7: restore the 64 Å target-only cap in the global log term.
LOSS_VERSION = 7
GLOBAL_CAP_A = 64.0
# Fixed before training from the encoder-output gradient audit in EXPERIMENT.md.
# Coordinates, predictions and raw metrics stay in Å. Only the loss is scaled.
LINEAR_MSE_SCALE = 1.0 / (16.0**2)
CS219_STATES = 219
BUCKETS = (64, 128, 192, 256, 384, 512)
PRIMARY = ("mlm", "joint")
OPTIONAL = ("distance", "tokens")
GEOMETRY = ("joint", "distance")
TOKEN_HEADS = ("joint", "tokens", "3di")


def pack_loss_version(manifest):
    """Earlier ProstT5 packs have no evolutionary track."""
    if "cs219_states" not in manifest:
        return 3
    if manifest["cs219_states"] != CS219_STATES:
        raise ValueError("unexpected CS219 alphabet")
    return LOSS_VERSION


def residue_histogram(aa, labels, states=20):
    """Count AA/target co-occurrences, omitting undefined labels."""
    import numpy as np

    labeled = labels < states
    pairs = aa[labeled].astype(np.int32) * states + labels[labeled]
    return np.bincount(pairs, minlength=20 * states).reshape(20, states)
