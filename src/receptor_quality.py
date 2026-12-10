"""Score the receptor, not the pose.

The single largest effect on clash geometry is not the compound, the library or
the docking settings. It is which receptor conformation you docked into.

Benchmarking on an internal dataset of around 1,900 poses, spanning more than a
dozen MD-derived conformations of a single kinase model, found frame-to-frame
variation within that one model larger than the gap between a crystal structure
and a homology model. Some conformations produced contact geometry
indistinguishable from a crystal receptor; others shifted the whole
distribution by an order of magnitude. Ligand size was flat across frames and
docking scores were comparable, so neither explains it. That dataset is
unpublished and is not distributed with this package.

For reference, experimentally determined crystal poses sit at 0.06 to 0.37 A
(see benchmark/crystal_reference.csv), and docking into an actual crystal
receptor gives a median near CRYSTAL_RECEPTOR_MEDIAN below.

Two consequences:

- An absolute clash threshold is meaningful on a crystal structure or a close
  homology model. On an arbitrary MD snapshot it is not, because the whole
  distribution has moved.
- The median overlap across a complete run is therefore a property of the
  receptor. It is reported here as a diagnostic so absolute verdicts can be
  read in context.

What is NOT established: which direction corresponds to a pocket that is too
tight as against one that is too open. The number separates conformations
cleanly and has not yet been anchored to a physical interpretation, so it is
reported as a separator and deliberately not labelled "good" or "bad".

A per-run baseline was also tested as a replacement for the absolute threshold,
by rejecting poses a fixed distance above their own run's median. On an
expert-labelled set it did not outperform a plain absolute cutoff, so the
baseline is kept as a diagnostic and not used for rejection.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

# Median worst-overlap of poses docked into an experimentally determined
# receptor, measured over 379 unconstrained poses on a 2.00 A crystal structure.
CRYSTAL_RECEPTOR_MEDIAN = 0.23

# Above this, the run's whole distribution has shifted far enough from the
# crystal reference that absolute verdicts should be read with caution. Set
# from the observed gap between the one crystal-like frame (0.09-0.14) and the
# rest (0.79 and above); the midpoint is wide, so this is a soft boundary.
WELL_FORMED_MEDIAN_MAX = 0.45


@dataclass
class ReceptorQuality:
    n_poses: int
    median_overlap: float
    p75_overlap: float
    p95_overlap: float
    max_overlap: float
    fraction_over_crystal_max: float

    @property
    def crystal_like(self) -> bool:
        """Whether absolute thresholds can be applied as calibrated."""
        return self.median_overlap <= WELL_FORMED_MEDIAN_MAX

    def note(self) -> str:
        if self.crystal_like:
            return (
                f"median overlap {self.median_overlap:.2f} A over {self.n_poses} "
                f"poses, within the range seen for crystal receptors "
                f"({CRYSTAL_RECEPTOR_MEDIAN:.2f} A). Absolute clash thresholds "
                f"apply as calibrated."
            )
        return (
            f"median overlap {self.median_overlap:.2f} A over {self.n_poses} "
            f"poses, well above the {CRYSTAL_RECEPTOR_MEDIAN:.2f} A typical of a "
            f"crystal receptor. The whole distribution has shifted, so absolute "
            f"clash verdicts on this run describe the receptor as much as the "
            f"poses. Compare poses within the run rather than against the "
            f"crystal-calibrated cutoff."
        )


def assess(overlaps) -> ReceptorQuality:
    """Summarise a run from the worst-overlap value of every pose in it.

    Pass one value per pose, not per atom pair, and pass the whole run rather
    than a top-N slice: the diagnostic describes the conformation, and
    truncating to the best-scoring poses biases it.
    """
    a = np.asarray([x for x in overlaps if x is not None], dtype=float)
    if a.size == 0:
        raise ValueError("no overlap values supplied")
    return ReceptorQuality(
        n_poses=int(a.size),
        median_overlap=round(float(np.median(a)), 3),
        p75_overlap=round(float(np.percentile(a, 75)), 3),
        p95_overlap=round(float(np.percentile(a, 95)), 3),
        max_overlap=round(float(a.max()), 3),
        fraction_over_crystal_max=round(float((a > 0.37).mean()), 4),
    )
