"""Hinge hydrogen bonds, measured from heavy atoms only.

Hydrogen positions in a prepared docking file were placed by the preparation
software, not observed. Judging a hydrogen bond by the donor-hydrogen-acceptor
angle therefore measures a guess. Everything here uses heavy atoms, which are
the atoms the docking actually placed.

Three criteria, all heavy-atom:

  distance        donor to acceptor, at most 3.5 A. The hinge bonds measured in
                  real poses sit at 2.7 to 3.0 A, so a tighter cutoff throws
                  away genuine bonds.
  donor angle     antecedent-donor-acceptor. Where could the hydrogen point.
  acceptor angle  donor-acceptor-antecedent. Is the approach along a lone pair.

These are approximations of directionality, not the D-H...A angle, and the
columns say so.

On the hinge the assignment needs no guessing: backbone N donates, backbone O
accepts, and each has a known heavy neighbour. On the ligand side the roles
depend on the protonation state the preparation chose, so they come from RDKit
and the Epik state penalty in the same row shows when that state was unusual.
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from rdkit import Chem, RDConfig
from rdkit.Chem import ChemicalFeatures

DONOR_ACCEPTOR_MAX = 3.5
DONOR_ANGLE_MIN = 90.0
ACCEPTOR_ANGLE_MIN = 90.0

BACKBONE_N = "N"
BACKBONE_O = "O"
BACKBONE_CA = "CA"
BACKBONE_C = "C"


@dataclass
class HBond:
    ligand_atom: str
    residue: int
    residue_atom: str
    distance: float
    donor_angle: float | None
    acceptor_angle: float | None
    ligand_is_donor: bool
    backbone: bool

    def __str__(self) -> str:
        side = "lig->" if self.ligand_is_donor else "lig<-"
        return (f"{self.ligand_atom}{side}{self.residue}{self.residue_atom}"
                f"@{self.distance:.2f}")


def _angle(a, b, c) -> float | None:
    """Angle at b, in degrees."""
    u, v = a - b, c - b
    nu, nv = np.linalg.norm(u), np.linalg.norm(v)
    if nu == 0 or nv == 0:
        return None
    cosine = float(np.clip(np.dot(u, v) / (nu * nv), -1.0, 1.0))
    return float(np.degrees(np.arccos(cosine)))


@lru_cache(maxsize=1)
def _feature_factory():
    return ChemicalFeatures.BuildFeatureFactory(
        os.path.join(RDConfig.RDDataDir, "BaseFeatures.fdef"))


def attached_hydrogens(atom) -> int:
    """Hydrogens on an atom, whether implicit or drawn in.

    A prepared pose file carries explicit hydrogens, and GetTotalNumHs alone
    reports zero for those.
    """
    return atom.GetTotalNumHs() + sum(
        1 for n in atom.GetNeighbors() if n.GetAtomicNum() == 1)


def ligand_donors_acceptors(mol: Chem.Mol) -> tuple[set[int], set[int]]:
    """Heavy-atom donor and acceptor indices.

    Acceptors come from RDKit's own feature definitions, because having no
    hydrogen does not make a nitrogen an acceptor. An amide nitrogen has its
    lone pair delocalised into the carbonyl and accepts nothing, so counting
    hydrogens alone would invent hinge bonds for every tertiary amide.

    Donors are the ones carrying a hydrogen. That test is used rather than the
    feature definitions, which mark some nitrogens as donors when they have no
    hydrogen to donate.
    """
    donors = {atom.GetIdx() for atom in mol.GetAtoms()
              if atom.GetAtomicNum() in (7, 8) and attached_hydrogens(atom)}
    acceptors: set[int] = set()
    try:
        for feature in _feature_factory().GetFeaturesForMol(mol):
            if feature.GetFamily() == "Acceptor":
                acceptors.update(
                    i for i in feature.GetAtomIds()
                    if mol.GetAtomWithIdx(i).GetAtomicNum() in (7, 8))
    except Exception:
        # Without the definitions, fall back to oxygens only, which is the
        # conservative half of the rule rather than the permissive one.
        acceptors = {atom.GetIdx() for atom in mol.GetAtoms()
                     if atom.GetAtomicNum() == 8}
    return donors, acceptors


def _antecedents(res_atoms: dict[str, np.ndarray], name: str):
    """Heavy neighbours of a backbone donor or acceptor."""
    if name == BACKBONE_N:
        return [res_atoms[k] for k in (BACKBONE_CA,) if k in res_atoms]
    if name == BACKBONE_O:
        return [res_atoms[k] for k in (BACKBONE_C,) if k in res_atoms]
    return []


def hinge_hbonds(mol, lig_z, lig_p, rec_z, rec_p, rec_meta, hinge,
                 distance_max: float = DONOR_ACCEPTOR_MAX) -> list[HBond]:
    """Hydrogen bonds between a ligand pose and the hinge.

    rec_meta is one [residue number, atom name, residue name] per receptor heavy
    atom, aligned with rec_z and rec_p. hinge is the set of hinge residue
    numbers.
    """
    hinge = set(hinge)
    if not hinge:
        return []
    donors, acceptors = ligand_donors_acceptors(mol)
    heavy = [i for i in range(mol.GetNumAtoms())
             if mol.GetAtomWithIdx(i).GetAtomicNum() != 1]
    # Ligand heavy atoms are in the same order as lig_p.
    index_of = {h: k for k, h in enumerate(heavy)}

    by_residue: dict[int, dict[str, np.ndarray]] = {}
    for j, (num, name, _res) in enumerate(rec_meta):
        if num in hinge:
            by_residue.setdefault(num, {})[name] = rec_p[j]

    out: list[HBond] = []
    for i in heavy:
        k = index_of[i]
        if i not in donors and i not in acceptors:
            continue
        x = lig_p[k]
        symbol = mol.GetAtomWithIdx(i).GetSymbol()
        for num, atoms in by_residue.items():
            for name, pos in atoms.items():
                partner_donor = name == BACKBONE_N
                partner_acceptor = name == BACKBONE_O or (
                    name.startswith(("O", "N")) and name not in (BACKBONE_N,))
                d = float(np.linalg.norm(x - pos))
                if d > distance_max:
                    continue
                if i in donors and partner_acceptor:
                    lig_is_donor = True
                elif i in acceptors and partner_donor:
                    lig_is_donor = False
                else:
                    continue
                if lig_is_donor:
                    donor_pos, acceptor_pos = x, pos
                    donor_ante = [lig_p[index_of[n.GetIdx()]]
                                  for n in mol.GetAtomWithIdx(i).GetNeighbors()
                                  if n.GetIdx() in index_of]
                    acceptor_ante = _antecedents(atoms, name)
                else:
                    donor_pos, acceptor_pos = pos, x
                    donor_ante = _antecedents(atoms, name)
                    acceptor_ante = [lig_p[index_of[n.GetIdx()]]
                                     for n in mol.GetAtomWithIdx(i).GetNeighbors()
                                     if n.GetIdx() in index_of]
                da = max((_angle(a, donor_pos, acceptor_pos) or 0.0)
                         for a in donor_ante) if donor_ante else None
                aa = max((_angle(donor_pos, acceptor_pos, a) or 0.0)
                         for a in acceptor_ante) if acceptor_ante else None
                if da is not None and da < DONOR_ANGLE_MIN:
                    continue
                if aa is not None and aa < ACCEPTOR_ANGLE_MIN:
                    continue
                out.append(HBond(
                    ligand_atom=f"{symbol}{i + 1}",
                    residue=num,
                    residue_atom=name,
                    distance=round(d, 2),
                    donor_angle=round(da, 1) if da is not None else None,
                    acceptor_angle=round(aa, 1) if aa is not None else None,
                    ligand_is_donor=lig_is_donor,
                    backbone=name in (BACKBONE_N, BACKBONE_O),
                ))
    out.sort(key=lambda b: b.distance)
    return out
