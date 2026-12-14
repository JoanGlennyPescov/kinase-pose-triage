"""How much of the ligand the pocket actually covers.

Buried fraction is the solvent-accessible surface the ligand loses on binding,
as a fraction of the surface it has on its own:

    (SASA free - SASA bound) / SASA free

Both terms need the receptor, which is why this is computed from the complex.
In a pose-viewer file the receptor is the first record, so it is there.

SASA is Shrake-Rupley: roll a probe over each atom's expanded sphere and count
the points no other atom covers. Implemented here rather than taken from a
library so the same radii and the same probe are used as everywhere else in the
package, and so a ligand and a complex are measured identically.
"""
from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree

PROBE = 1.4
N_POINTS = 256

VDW_RADII = {
    1: 1.20, 6: 1.70, 7: 1.55, 8: 1.52, 9: 1.47,
    15: 1.80, 16: 1.80, 17: 1.75, 35: 1.85, 53: 1.98,
}


def _radius(z: int) -> float:
    return VDW_RADII.get(int(z), 1.70)


def _sphere(n: int = N_POINTS) -> np.ndarray:
    """Evenly spread points on a unit sphere, golden-angle spiral."""
    k = np.arange(n) + 0.5
    phi = np.arccos(1 - 2 * k / n)
    theta = np.pi * (1 + 5 ** 0.5) * k
    return np.column_stack([np.cos(theta) * np.sin(phi),
                            np.sin(theta) * np.sin(phi),
                            np.cos(phi)])


_UNIT = _sphere()


def atom_sasa(z, p, subset=None, probe: float = PROBE) -> np.ndarray:
    """Per-atom solvent-accessible surface, square angstrom.

    subset restricts which atoms are reported; every atom still occludes.
    """
    z = np.asarray(z)
    p = np.asarray(p, dtype=float)
    radii = np.array([_radius(v) + probe for v in z])
    tree = cKDTree(p)
    want = range(len(z)) if subset is None else subset
    out = np.zeros(len(z))
    max_r = float(radii.max())
    for i in want:
        r = radii[i]
        points = p[i] + _UNIT * r
        neighbours = [j for j in tree.query_ball_point(p[i], r + max_r) if j != i]
        if neighbours:
            near = p[neighbours]
            rr = radii[neighbours]
            d = np.linalg.norm(points[:, None, :] - near[None, :, :], axis=2)
            exposed = np.all(d >= rr[None, :], axis=1)
        else:
            exposed = np.ones(len(points), dtype=bool)
        out[i] = 4.0 * np.pi * r * r * exposed.mean()
    return out


def buried_fraction(lig_z, lig_p, rec_z, rec_p) -> dict:
    """Ligand surface lost on binding, and what is left exposed."""
    lig_z = np.asarray(lig_z)
    lig_p = np.asarray(lig_p, dtype=float)
    free = atom_sasa(lig_z, lig_p)
    free_total = float(free.sum())
    if free_total <= 0:
        return {"buried_fraction": None, "sasa_free": None, "sasa_bound": None,
                "exposed_heavy_atoms": None}

    all_z = np.concatenate([lig_z, np.asarray(rec_z)])
    all_p = np.vstack([lig_p, np.asarray(rec_p, dtype=float)])
    bound = atom_sasa(all_z, all_p, subset=range(len(lig_z)))[: len(lig_z)]
    bound_total = float(bound.sum())

    # An atom counts as still exposed if it keeps most of its free surface.
    with np.errstate(divide="ignore", invalid="ignore"):
        kept = np.where(free > 0, bound / free, 0.0)
    return {
        "buried_fraction": round(1.0 - bound_total / free_total, 3),
        "sasa_free": round(free_total, 1),
        "sasa_bound": round(bound_total, 1),
        "exposed_heavy_atoms": int((kept > 0.5).sum()),
    }
