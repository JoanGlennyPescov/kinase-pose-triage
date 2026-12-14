"""How much a compound's poses agree with each other.

Glide writes several poses per compound and the count is whatever the run was
set to, so every measure here is a fraction or a count of distinct modes, never
a count of poses. A run saving five poses and a run saving thirty are directly
comparable.

Two kinds of agreement, because they answer different questions:

  geometric   symmetry-corrected heavy-atom RMSD between poses. Are the atoms
              in the same place?
  interaction Jaccard distance between the sets of contacted residues. Does the
              compound hold on to the same part of the pocket?

Poses can agree on one and not the other. A ligand flipped end to end can touch
the same residues, and two poses a little apart can keep the same hinge bond.
Reporting both keeps that visible instead of averaging it away.

The fraction of poses in the top cluster is not a probability that the pose is
right. It says how consistent the sampling was, nothing more.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from rdkit import Chem
from rdkit.Chem import rdMolAlign

RMSD_CLUSTER = 2.0      # angstrom, poses closer than this are the same mode
JACCARD_SAME = 0.25     # contact sets closer than this share a binding mode


@dataclass
class PoseAgreement:
    n_poses: int
    top_cluster_fraction: float | None = None
    n_binding_modes: int | None = None
    score_gap: float | None = None
    rmsd_to_second_mode: float | None = None
    contact_agreement: float | None = None
    mean_pairwise_rmsd: float | None = None


def symmetric_rmsd(a: Chem.Mol, b: Chem.Mol) -> float | None:
    """Heavy-atom RMSD with equivalent atoms allowed to swap, no alignment.

    GetBestRMS would superimpose the two poses, which is exactly what we do not
    want: the poses sit in one receptor frame and their positions in it are the
    point. CalcRMS keeps them where they are and only tries the symmetry-
    equivalent atom mappings.

    Symmetry here means chemically equivalent atoms, so the two ortho carbons of
    a para-substituted ring. A ring whose substituents end up somewhere else is
    not equivalent and is correctly treated as a different pose.
    """
    try:
        return float(rdMolAlign.CalcRMS(Chem.RemoveHs(a), Chem.RemoveHs(b)))
    except Exception:
        return None


def jaccard_distance(x: frozenset, y: frozenset) -> float | None:
    union = x | y
    if not union:
        return None
    return 1.0 - len(x & y) / len(union)


def _cluster(n: int, close) -> list[list[int]]:
    """Single-linkage clustering over a 'these two are close' predicate."""
    parent = list(range(n))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i in range(n):
        for j in range(i + 1, n):
            if close(i, j):
                a, b = find(i), find(j)
                if a != b:
                    parent[a] = b
    groups: dict[int, list[int]] = {}
    for i in range(n):
        groups.setdefault(find(i), []).append(i)
    return list(groups.values())


def agreement(mols, scores, residue_sets,
              rmsd_cluster: float = RMSD_CLUSTER,
              jaccard_same: float = JACCARD_SAME) -> PoseAgreement:
    """Poses of one compound, best-scoring first.

    mols, scores and residue_sets are parallel and already sorted by score.
    """
    n = len(mols)
    out = PoseAgreement(n_poses=n)
    if n == 0:
        return out
    if n == 1:
        out.top_cluster_fraction = 1.0
        out.n_binding_modes = 1
        out.contact_agreement = 1.0
        return out

    rmsd = np.full((n, n), np.nan)
    for i in range(n):
        for j in range(i + 1, n):
            r = symmetric_rmsd(mols[i], mols[j])
            if r is not None:
                rmsd[i, j] = rmsd[j, i] = r
    rmsd[np.diag_indices(n)] = 0.0

    def close(i, j):
        r = rmsd[i, j]
        return bool(np.isfinite(r) and r <= rmsd_cluster)

    clusters = _cluster(n, close)
    # Best pose is index 0, so its cluster is the top one.
    top = next(c for c in clusters if 0 in c)
    out.n_binding_modes = len(clusters)
    out.top_cluster_fraction = round(len(top) / n, 3)

    off = rmsd[np.triu_indices(n, 1)]
    off = off[np.isfinite(off)]
    if off.size:
        out.mean_pairwise_rmsd = round(float(off.mean()), 3)

    # Score gap to the best pose of the next distinct mode, and how far that
    # mode sits from this one.
    others = [c for c in clusters if 0 not in c]
    if others:
        best_other = min((min(c) for c in others), key=lambda i: scores[i])
        out.score_gap = round(float(scores[best_other] - scores[0]), 3)
        r = rmsd[0, best_other]
        if np.isfinite(r):
            out.rmsd_to_second_mode = round(float(r), 3)

    sets = [s for s in residue_sets if s]
    if len(sets) >= 2:
        d = [jaccard_distance(sets[i], sets[j])
             for i in range(len(sets)) for j in range(i + 1, len(sets))]
        d = [x for x in d if x is not None]
        if d:
            out.contact_agreement = round(1.0 - float(np.mean(d)), 3)
    elif sets:
        out.contact_agreement = 1.0
    return out
