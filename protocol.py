"""Loss protocol shared by the CPU cohort planner and the trainer."""

# v1: legacy distance loss. v2: equal-weight distances, masked 3Di.
# v3: equal-weight distances, 3Di at every labeled residue.
LOSS_VERSION = 3


def residue_histogram(aa, ss):
    """Count the 20 by 20 amino-acid/3Di table from an unpadded packed block."""
    import numpy as np

    pairs = aa.astype(np.int32) * 20 + ss
    return np.bincount(pairs, minlength=400).reshape(20, 20)
