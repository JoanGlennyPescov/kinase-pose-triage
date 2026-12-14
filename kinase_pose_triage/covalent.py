"""Covalent warhead detection, as a mode you turn on.

A covalent inhibitor sits about 1.8 A from the cysteine sulfur it bonds to.
The clash rule reads that as a catastrophic overlap and throws the compound
out, which is the opposite of what should happen.

The fix is not to exempt short sulfur contacts. A short sulfur contact in a
compound with no reactive group is a bad pose, and silently forgiving it would
hide real failures. So this is a mode: when the run is a covalent screen, say
so, and only then is a short contact read as a bond, and only when the ligand
atom carrying it is a plausible electrophilic carbon.

What is checked:

  distance   1.6 to 2.2 A from the ligand atom to a cysteine SG.
  atom       the ligand atom is carbon.
  warhead    that carbon is part of a recognised electrophile.

A match is reported as a candidate covalent bond, never as a confirmed one.
Warhead chemistry, reactivity and the geometry of attack decide the real
answer, and none of those are settled by a distance.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from rdkit import Chem
from scipy.spatial import cKDTree

BOND_MIN = 1.6
BOND_MAX = 2.2
CYS_SG = "SG"

# Electrophiles common in covalent kinase inhibitors, each with the positions
# in its own pattern that a thiol actually attacks. Flagging every carbon in
# the match would hand the clash exemption to the carbonyl carbon and the alpha
# carbon as well, neither of which reacts, so a bad contact anywhere on the
# warhead would be forgiven.
#
# For a Michael acceptor that position is the beta carbon. For an alpha-halo
# carbonyl it is the carbon bearing the leaving group. A three-membered ring
# opens at either carbon, so both count.
WARHEADS = {
    "acrylamide": ("[CX3](=[OX1])[CH]=[CH2]", (3,)),
    "vinyl_sulfone": ("[SX4](=[OX1])(=[OX1])[CH]=[CH2]", (4,)),
    "propiolamide": ("[CX3](=[OX1])C#C", (3,)),
    "chloroacetamide": ("[CX3](=[OX1])[CH2][Cl]", (2,)),
    "fluoroacetamide": ("[CX3](=[OX1])[CH2][F]", (2,)),
    "alpha_halo_ketone": ("[CX3](=[OX1])[CH2][Cl,Br,I]", (2,)),
    "epoxide": ("[CX4]1[OX2][CX4]1", (0, 2)),
    "aziridine": ("[CX4]1[NX3][CX4]1", (0, 2)),
    "cyanoacrylamide": ("[CX3](=[OX1])C(=[CH2])C#N", (3,)),
    "nitrile": ("[CX2]#[NX1]", (0,)),
}


@dataclass
class CovalentContact:
    ligand_atom: str
    residue: int
    distance: float
    warhead: str | None

    def __str__(self) -> str:
        w = self.warhead or "no recognised warhead"
        return f"{self.ligand_atom}-CYS{self.residue}SG@{self.distance:.2f} ({w})"


def warhead_atoms(mol: Chem.Mol) -> dict[int, str]:
    """Reaction centres only: the atom a thiol attacks, to the warhead's name.

    Not every atom of the matched group. A carbonyl carbon belongs to an
    acrylamide but does not react with cysteine, and giving it the clash
    exemption would forgive a bad contact that has nothing to do with the
    chemistry.
    """
    found: dict[int, str] = {}
    for name, (smarts, reactive) in WARHEADS.items():
        pattern = Chem.MolFromSmarts(smarts)
        if pattern is None:
            continue
        for match in mol.GetSubstructMatches(pattern):
            for position in reactive:
                if position >= len(match):
                    continue
                idx = match[position]
                if mol.GetAtomWithIdx(idx).GetAtomicNum() == 6:
                    found.setdefault(idx, name)
    return found


def candidate_bonds(mol, lig_z, lig_p, rec_z, rec_p, rec_meta,
                    require_warhead: bool = True) -> list[CovalentContact]:
    """Short ligand-carbon to cysteine-SG contacts, in covalent mode only."""
    sg = [j for j, (_num, name, res) in enumerate(rec_meta)
          if name == CYS_SG and res.upper().startswith("CY")]
    if not sg:
        return []
    tree = cKDTree(np.asarray(rec_p)[sg])
    heavy = [i for i in range(mol.GetNumAtoms())
             if mol.GetAtomWithIdx(i).GetAtomicNum() != 1]
    warheads = warhead_atoms(mol)

    out: list[CovalentContact] = []
    for k, i in enumerate(heavy):
        atom = mol.GetAtomWithIdx(i)
        if atom.GetAtomicNum() != 6:
            continue
        for q in tree.query_ball_point(lig_p[k], BOND_MAX):
            d = float(np.linalg.norm(lig_p[k] - np.asarray(rec_p)[sg[q]]))
            if d < BOND_MIN:
                continue
            warhead = warheads.get(i)
            if require_warhead and warhead is None:
                continue
            out.append(CovalentContact(
                ligand_atom=f"C{i + 1}",
                residue=rec_meta[sg[q]][0],
                distance=round(d, 2),
                warhead=warhead,
            ))
    out.sort(key=lambda c: c.distance)
    return out


def excluded_pairs(contacts) -> set[tuple[str, int]]:
    """Ligand atom and residue pairs the clash rule should skip."""
    return {(c.ligand_atom, c.residue) for c in contacts}
