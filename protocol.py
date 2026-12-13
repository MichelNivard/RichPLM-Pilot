"""Loss protocol shared by the CPU cohort planner and the trainer."""

# v1: legacy distance loss. v2: equal-weight distances, masked 3Di.
# v3: equal-weight distances, 3Di at every labeled residue.
# v4: add independent dense CS219 supervision to the joint arm.
LOSS_VERSION = 4
CS219_STATES = 219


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
