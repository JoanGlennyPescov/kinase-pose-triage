"""Decide whether a side-chain clash can be relieved by rotating that side chain.

Three tiers, hardest to softest:
  backbone  - the clash is against N, CA, C or O. No rotation relieves it.
  blocked   - side chain, but no chi rotation clears the ligand without hitting
              something else. The trajectory cannot fix it either.
  escapable - some rotamer clears the ligand. The clash is an artefact of the
              rigid receptor snapshot.

Rotations are exact: chi rotation about a bond axis preserves all bond lengths
and angles, so no rotamer library is needed. Only bonds that are bridges in the
side-chain graph are rotatable, which excludes ring-internal bonds.
"""
from __future__ import annotations

import itertools
from collections import defaultdict, deque

import numpy as np
from scipy.spatial import cKDTree

VDW = {1: 1.20, 6: 1.70, 7: 1.55, 8: 1.52, 9: 1.47,
       15: 1.80, 16: 1.80, 17: 1.75, 35: 1.85, 53: 1.98}
BACKBONE = {"N", "CA", "C", "O", "OXT"}
BOND_MAX = 1.95
RELIEVED = 0.40      # an escaped rotamer must leave the ligand this clean
NEW_CLASH = 0.40     # and must not create a worse contact than this elsewhere


def _bonds(coords):
    n = len(coords)
    g = defaultdict(set)
    tree = cKDTree(coords)
    for i, j in tree.query_pairs(BOND_MAX):
        g[i].add(j)
        g[j].add(i)
    return g


def _component(g, start, blocked_edge):
    """Atoms reachable from start without crossing blocked_edge."""
    u, v = blocked_edge
    seen = {start}
    q = deque([start])
    while q:
        a = q.popleft()
        for b in g[a]:
            if (a, b) == (u, v) or (a, b) == (v, u):
                continue
            if b not in seen:
                seen.add(b)
                q.append(b)
    return seen


def _path(g, start, goal):
    prev = {start: None}
    q = deque([start])
    while q:
        a = q.popleft()
        if a == goal:
            out = []
            while a is not None:
                out.append(a)
                a = prev[a]
            return out[::-1]
        for b in g[a]:
            if b not in prev:
                prev[b] = a
                q.append(b)
    return []


def _rotate(points, origin, axis, angle):
    axis = axis / np.linalg.norm(axis)
    c, s = np.cos(angle), np.sin(angle)
    k = axis
    v = points - origin
    return origin + v * c + np.cross(k, v) * s + np.outer(v @ k, k) * (1 - c)


def _polar_partners(res_z, res_names, moving, other_z, other_p, pts,
                    lig_z=None, lig_p=None, cutoff=3.5):
    """Polar contacts the moving atoms currently make, as (index, partner) pairs.

    A rotamer that clears the ligand but drops a hydrogen bond the side chain
    was making is not a free move, so these are counted before and after.
    """
    found = set()
    others = cKDTree(other_p)
    for i in moving:
        if int(res_z[i]) not in (7, 8):
            continue
        for q in others.query_ball_point(pts[i], cutoff):
            if int(other_z[q]) in (7, 8):
                found.add((i, ("rec", q)))
        if lig_p is not None:
            for q, (z, x) in enumerate(zip(lig_z, lig_p)):
                if int(z) in (7, 8) and np.linalg.norm(pts[i] - x) <= cutoff:
                    found.add((i, ("lig", q)))
    return found


def classify(res_atoms, res_names, res_z, hit_local, lig_z, lig_p,
             other_z, other_p, step_deg=20, max_chi=3):
    """res_* describe one residue's heavy atoms; hit_local indexes the clashing one.

    other_* are every receptor heavy atom outside this residue.
    Returns (tier, detail).
    """
    name = res_names[hit_local]
    if name in BACKBONE:
        return "backbone", f"{name} is backbone"
    if "CA" not in res_names:
        return "unknown", "no CA in residue"

    g = _bonds(res_atoms)
    ca = res_names.index("CA")
    path = _path(g, ca, hit_local)
    if len(path) < 2:
        return "unknown", "no path from CA"

    # Rotatable bonds along that path: bridges only, so ring bonds are excluded.
    chis = []
    for u, v in zip(path, path[1:]):
        if res_names[u] in ("N", "C"):
            continue
        moving = _component(g, v, (u, v))
        if u in moving:          # the bond sits in a ring, not rotatable
            continue
        if hit_local not in moving:
            continue
        chis.append((u, v, sorted(moving)))
        if len(chis) >= max_chi:
            break
    if not chis:
        return "blocked", f"{name} has no rotatable bond reaching it"

    # Only the rest of the protein counts as something to bump into. The
    # residue's own fixed atoms are bonded to the moving ones, so including
    # them would score every bond as a clash.
    fixed_p, fixed_z = other_p, other_z
    fixed_tree = cKDTree(fixed_p)
    lig_tree = cKDTree(lig_p)

    moved_all = sorted(set().union(*[set(m) for _, _, m in chis]))
    kept_before = _polar_partners(res_z, res_names, moved_all, other_z, other_p,
                                  res_atoms)

    angles = np.deg2rad(np.arange(0, 360, step_deg))
    for combo in itertools.product(angles, repeat=len(chis)):
        pts = res_atoms.copy()
        for (u, v, moving), ang in zip(chis, combo):
            axis = pts[v] - pts[u]
            pts[moving] = _rotate(pts[moving], pts[u], axis, ang)
        moved = moved_all
        worst_lig = 0.0
        for i in moved:
            for q in lig_tree.query_ball_point(pts[i], 4.5):
                if int(res_z[i]) in (7, 8) and int(lig_z[q]) in (7, 8):
                    continue
                o = VDW[int(res_z[i])] + VDW[int(lig_z[q])] - float(
                    np.linalg.norm(pts[i] - lig_p[q]))
                worst_lig = max(worst_lig, o)
        if worst_lig > RELIEVED:
            continue
        worst_new = 0.0
        for i in moved:
            for q in fixed_tree.query_ball_point(pts[i], 4.5):
                o = VDW[int(res_z[i])] + VDW[int(fixed_z[q])] - float(
                    np.linalg.norm(pts[i] - fixed_p[q]))
                worst_new = max(worst_new, o)
                if worst_new > NEW_CLASH:
                    break
            if worst_new > NEW_CLASH:
                break
        if worst_new > NEW_CLASH:
            continue
        # A move that drops a polar contact the side chain was making is not
        # free, so it does not count as an escape.
        kept_after = _polar_partners(res_z, res_names, moved_all,
                                     other_z, other_p, pts)
        if kept_before - kept_after:
            continue
        deg = [int(round(np.rad2deg(a))) for a in combo]
        return "escapable", f"{len(chis)} chi, rotamer at {deg} clears it"
    return "blocked", f"{len(chis)} chi scanned, none clears it without cost"
