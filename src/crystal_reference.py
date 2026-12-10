"""Measure the clash rule against experimentally determined poses.

The threshold in this package is calibrated on crystal structures rather than
on anyone's opinion. This module reproduces that calibration: it takes a PDB or
mmCIF structure plus the residue name of its co-crystallised ligand, and
reports the largest heavy-atom van der Waals overlap between the two.

Any experimentally determined pose that the rule rejects is a false positive
against hard evidence, so this doubles as the package's regression test. The
measured values for the reference set live in benchmark/crystal_reference.csv.

    python src/crystal_reference.py 6Q4G.pdb HJK --chain A

Reads mmCIF as well as PDB, so five-character CCD ligand codes work.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

try:
    import gemmi
except ImportError:  # pragma: no cover
    gemmi = None

POLAR_ELEMENTS = {7, 8}

# Bondi radii, same table as triage.py.
VDW_RADII = {
    1: 1.20, 6: 1.70, 7: 1.55, 8: 1.52, 9: 1.47,
    15: 1.80, 16: 1.80, 17: 1.75, 35: 1.85, 53: 1.98,
}

AMINO_ACIDS = frozenset(
    "ALA ARG ASN ASP CYS GLN GLU GLY HIS ILE LEU LYS MET PHE PRO SER THR TRP "
    "TYR VAL MSE SEC PYL".split()
)

# Largest overlap seen in the reference set, rounded up. A pose above this is
# outside anything crystallography has produced across six kinase groups.
CRYSTAL_MAX_OVERLAP = 0.37


def _radius(atomic_number: int) -> float:
    return VDW_RADII.get(atomic_number, 1.70)


def load(path: str | Path, ligand_resname: str, chain: str | None = None):
    """Return (structure, protein_atoms, ligand_atoms).

    Each atom is (atomic_number, xyz, label). Hydrogens, waters, alternate
    conformations beyond the first and non-amino-acid heteroatoms are dropped,
    which matches how a prepared receptor is normally built.
    """
    if gemmi is None:
        raise RuntimeError("gemmi is required to read structures; pip install gemmi")
    st = gemmi.read_structure(str(path))
    st.setup_entities()
    st.remove_alternative_conformations()
    st.remove_hydrogens()

    protein: list[tuple[int, list[float], str]] = []
    ligand: list[tuple[int, list[float], str]] = []
    for ch in st[0]:
        if chain is not None and ch.name != chain:
            continue
        for res in ch:
            for at in res:
                entry = (
                    at.element.atomic_number,
                    [at.pos.x, at.pos.y, at.pos.z],
                    f"{res.name}{res.seqid.num}",
                )
                if res.name == ligand_resname:
                    ligand.append((entry[0], entry[1], at.name))
                elif res.name in AMINO_ACIDS:
                    protein.append(entry)
    return st, protein, ligand


def worst_overlap(protein, ligand, cutoff: float = 4.2):
    """Largest heavy-atom vdW overlap, excluding N/O to N/O pairs.

    Returns (overlap, ligand_atom_name, receptor_residue, all_contacts).
    `all_contacts` is every pair within `cutoff`, sorted worst first, each as
    (overlap, ligand_atom, receptor_residue, is_hydrogen_bond).
    """
    pz = np.array([z for z, _, _ in protein])
    pp = np.array([x for _, x, _ in protein])
    tree = cKDTree(pp)

    contacts = []
    for lz, lx, lname in ligand:
        for q in tree.query_ball_point(lx, cutoff):
            overlap = (
                _radius(lz) + _radius(int(pz[q]))
                - float(np.linalg.norm(np.asarray(lx) - pp[q]))
            )
            is_hbond = lz in POLAR_ELEMENTS and int(pz[q]) in POLAR_ELEMENTS
            contacts.append((overlap, lname, protein[q][2], is_hbond))
    contacts.sort(reverse=True)

    steric = [c for c in contacts if not c[3]]
    if not steric:
        return 0.0, None, None, contacts
    return steric[0][0], steric[0][1], steric[0][2], contacts


def measure(path, ligand_resname, chain=None):
    """One row of the reference table for a single structure."""
    st, protein, ligand = load(path, ligand_resname, chain)
    if not ligand:
        raise ValueError(f"ligand {ligand_resname} not found in {path}")
    worst, lig_atom, residue, contacts = worst_overlap(protein, ligand)
    steric = [c for c in contacts if not c[3]]
    return {
        "structure": Path(path).stem,
        "ligand": ligand_resname,
        "resolution_A": st.resolution,
        "ligand_heavy_atoms": len(ligand),
        "worst_overlap_A": round(worst, 3),
        "worst_pair": f"{lig_atom} to {residue}" if lig_atom else None,
        "atoms_over_0.40": sum(1 for c in steric if c[0] > 0.40),
        "atoms_over_0.60": sum(1 for c in steric if c[0] > 0.60),
        "residues_contacted": len({c[2] for c in contacts if c[0] > -1.2}),
        "hinge_hbonds": [
            f"{c[1]}-{c[2]}" for c in contacts if c[3] and c[0] > 0.0
        ],
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("structure", help="PDB or mmCIF file")
    ap.add_argument("ligand", help="residue name of the co-crystallised ligand")
    ap.add_argument("--chain", default=None)
    args = ap.parse_args(argv)

    row = measure(args.structure, args.ligand, args.chain)
    width = max(len(k) for k in row)
    for key, value in row.items():
        print(f"{key:{width}}  {value}")

    verdict = "KEPT" if row["worst_overlap_A"] <= CRYSTAL_MAX_OVERLAP else "FLAGGED"
    print(f"\nagainst the crystal reference band (<= {CRYSTAL_MAX_OVERLAP} A): {verdict}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
