"""One row per compound, so selection becomes sorting instead of inspection.

The tool does not tell you which compound to take forward. Nothing tested here
predicts molecular-dynamics stability, and a composite score would assert a
weighting no one has validated. What it does is answer, for every pose at once,
the questions you would otherwise answer by rotating each one in Maestro:
does it clash and where, what does it touch, does the hinge contact look
chemically sensible, and what is the compound.

You then sort by whichever of those you care about.

Columns fall into two groups. The pose columns say whether to trust this
docking result. The compound columns say whether you would want the molecule.

Physicochemical properties are computed here with RDKit for every compound and
the values in the file are ignored, for two reasons. Glide does not calculate
them: they are inherited from library preparation, so in one benchmark set
they were present in some runs and wholly absent in others purely because two
libraries were prepared differently. And QikProp clogP and RDKit Crippen clogP
disagree by up to a full log unit, so filling only the gaps would leave a
column holding two different scales. Epik fields cannot be recomputed without
Epik and are passed through when present, left empty when not.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import re
import sys
from dataclasses import dataclass, asdict
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from rdkit import Chem, RDLogger
from rdkit.Chem import Crippen, Descriptors, rdMolDescriptors

RDLogger.DisableLog("rdApp.*")

POLAR_ELEMENTS = {7, 8}
NONPOLAR_ELEMENTS = {6, 9, 15, 16, 17, 35, 53}
VDW_RADII = {
    1: 1.20, 6: 1.70, 7: 1.55, 8: 1.52, 9: 1.47,
    15: 1.80, 16: 1.80, 17: 1.75, 35: 1.85, 53: 1.98,
}

CONTACT_CUTOFF = 4.0
HINGE_CUTOFF = 4.5
HBOND_CUTOFF = 3.4

GLIDE_TERMS = {
    "docking_score": "r_i_docking_score",
    "evdw": "r_i_glide_evdw",
    "ecoul": "r_i_glide_ecoul",
    "ehbond": "r_i_glide_hbond",
    "elipo": "r_i_glide_lipo",
    "einternal": "r_i_glide_einternal",
    "erotb": "r_i_glide_erotb",
    "emodel": "r_i_glide_emodel",
}
EPIK_TERMS = {
    "epik_state_penalty": "r_epik_State_Penalty",
    "net_charge": "i_epik_Tot_Q",
    "tautomer_probability": "r_lp_tautomer_probability",
}


def _radius(z: int) -> float:
    return VDW_RADII.get(z, 1.70)


def _prop(record: str, key: str):
    m = re.search(r">\s*<%s>[^\n]*\n([^\n]*)" % re.escape(key), record)
    if not m:
        return None
    value = m.group(1).strip()
    try:
        return float(value)
    except ValueError:
        return value


def _open_text(path: Path) -> str:
    if path.suffix == ".gz" or path.name.endswith((".sdfgz", ".maegz")):
        with gzip.open(path, "rt", errors="replace") as fh:
            return fh.read()
    return path.read_text(errors="replace")


def read_v3000_coordinates(block: str):
    """Coordinates and elements from a V3000 molblock.

    Prepared receptors written into a pose-viewer SDF exceed the V2000 atom
    limit and are stored as V3000, which a counts-line parser silently
    mis-reads.
    """
    pt = Chem.GetPeriodicTable()
    z, xyz = [], []
    for line in block.splitlines():
        m = re.match(r"M  V30 (\d+) ([A-Za-z]{1,2}) (\S+) (\S+) (\S+)", line)
        if m:
            z.append(pt.GetAtomicNumber(m.group(2)))
            xyz.append([float(m.group(3)), float(m.group(4)), float(m.group(5))])
    return np.array(z), np.array(xyz)


@dataclass
class PocketResidues:
    """Residue numbers of the conserved positions, in the receptor's numbering.

    Supply them from a KLIFS pocket mapping (positions 17, 45, 46-48, 81-83) or
    let `detect` find them geometrically. Nothing is hardcoded per target.
    """

    hinge: tuple[int, ...] = ()
    gatekeeper: int | None = None
    beta3_lysine: int | None = None
    dfg: tuple[int, ...] = ()


@dataclass
class PoseRow:
    compound_id: str
    pose_rank: int
    n_poses: int
    docking_score: float | None = None
    worst_overlap: float | None = None
    clash_ligand_atom: str | None = None
    clash_residue: str | None = None
    n_atoms_over_0_6: int | None = None
    pose_spread: float | None = None
    hinge_contact: bool | None = None
    hinge_hbonds: str | None = None
    hinge_nonpolar_pct: float | None = None
    gatekeeper_contact: bool | None = None
    beta3_lys_contact: bool | None = None
    dfg_contact: bool | None = None
    contact_residues: str | None = None
    n_contact_residues: int | None = None
    evdw: float | None = None
    ecoul: float | None = None
    ehbond: float | None = None
    elipo: float | None = None
    einternal: float | None = None
    erotb: float | None = None
    emodel: float | None = None
    epik_state_penalty: float | None = None
    net_charge: float | None = None
    tautomer_probability: float | None = None
    ligand_efficiency: float | None = None
    heavy_atoms: int | None = None
    MW: float | None = None
    clogP: float | None = None
    TPSA: float | None = None
    HBD: int | None = None
    HBA: int | None = None
    rotatable_bonds: int | None = None


def compound_properties(mol: Chem.Mol) -> dict:
    """Computed here every time, never read from the file. See module docstring."""
    return {
        "heavy_atoms": mol.GetNumHeavyAtoms(),
        "MW": round(Descriptors.MolWt(mol), 2),
        "clogP": round(Crippen.MolLogP(mol), 2),
        "TPSA": round(rdMolDescriptors.CalcTPSA(mol), 1),
        "HBD": rdMolDescriptors.CalcNumHBD(mol),
        "HBA": rdMolDescriptors.CalcNumHBA(mol),
        "rotatable_bonds": rdMolDescriptors.CalcNumRotatableBonds(mol),
    }


def contact_profile(mol, rz, rp, rres, tree, pocket: PocketResidues) -> dict:
    """Clash, contacts and hinge chemistry for one pose."""
    conf = mol.GetConformer()
    heavy = [i for i in range(mol.GetNumAtoms())
             if mol.GetAtomWithIdx(i).GetAtomicNum() != 1]
    worst = (0.0, None, None)
    n_over_06 = 0
    residues: dict[str, float] = {}
    hinge_nonpolar = hinge_polar = 0
    hbonds: list[str] = []
    hinge = set(pocket.hinge)

    for i in heavy:
        atom = mol.GetAtomWithIdx(i)
        z = atom.GetAtomicNum()
        pos = conf.GetAtomPosition(i)
        x = np.array([pos.x, pos.y, pos.z])
        name = atom.GetSymbol() + str(i + 1)

        for q in tree.query_ball_point(x, HINGE_CUTOFF):
            d = float(np.linalg.norm(x - rp[q]))
            resnum = int(rres[q])
            tag = f"{resnum}"
            if d <= CONTACT_CUTOFF:
                overlap = _radius(z) + _radius(int(rz[q])) - d
                residues[tag] = max(residues.get(tag, -9.0), overlap)
            if resnum in hinge:
                if z in NONPOLAR_ELEMENTS:
                    hinge_nonpolar += 1
                elif z in POLAR_ELEMENTS:
                    hinge_polar += 1
                if (z in POLAR_ELEMENTS and int(rz[q]) in POLAR_ELEMENTS
                        and d <= HBOND_CUTOFF):
                    hbonds.append(f"{name}-{resnum}@{d:.2f}")
            if z in POLAR_ELEMENTS and int(rz[q]) in POLAR_ELEMENTS:
                continue
            overlap = _radius(z) + _radius(int(rz[q])) - d
            if overlap > worst[0]:
                worst = (overlap, name, tag)
            if overlap > 0.60:
                n_over_06 += 1

    hinge_total = hinge_nonpolar + hinge_polar
    ranked = sorted(residues.items(), key=lambda kv: -kv[1])
    return {
        "worst_overlap": round(worst[0], 3),
        "clash_ligand_atom": worst[1],
        "clash_residue": worst[2],
        "n_atoms_over_0_6": n_over_06,
        "hinge_contact": hinge_total > 0 if hinge else None,
        "hinge_hbonds": ";".join(hbonds) if hbonds else None,
        "hinge_nonpolar_pct": (round(hinge_nonpolar / hinge_total, 3)
                               if hinge_total else None),
        "gatekeeper_contact": (str(pocket.gatekeeper) in residues
                               if pocket.gatekeeper else None),
        "beta3_lys_contact": (str(pocket.beta3_lysine) in residues
                              if pocket.beta3_lysine else None),
        "dfg_contact": (any(str(d) in residues for d in pocket.dfg)
                        if pocket.dfg else None),
        "contact_residues": ";".join(t for t, _ in ranked[:12]),
        "n_contact_residues": len(residues),
        "_residue_set": frozenset(residues),
    }


def pose_spread(residue_sets) -> float | None:
    """Agreement between a compound's poses, as mean pairwise Jaccard distance.

    RMSD across poses is the obvious measure and the wrong one: it counts a
    symmetric ring flip as disagreement when the contacts are identical. This
    compares what each pose touches instead, so chemically equivalent
    orientations score as agreeing. 0 means every pose makes the same contacts;
    1 means they share none.
    """
    sets = [s for s in residue_sets if s]
    if len(sets) < 2:
        return None
    distances = []
    for i in range(len(sets)):
        for j in range(i + 1, len(sets)):
            union = sets[i] | sets[j]
            if not union:
                continue
            distances.append(1.0 - len(sets[i] & sets[j]) / len(union))
    return round(float(np.mean(distances)), 3) if distances else None


def build(path, pocket: PocketResidues, receptor_residues=None, top_n=None):
    """Rows for every compound in a pose-viewer file.

    The first record is the prepared receptor; the rest are poses. Poses are
    grouped by compound, ranked by docking score, and one row is emitted per
    compound for its best pose, carrying the spread across all of its poses.
    """
    path = Path(path)
    records = [r for r in _open_text(path).split("$$$$") if r.strip()]
    if not records:
        raise ValueError(f"no records in {path}")

    rz, rp = read_v3000_coordinates(records[0])
    if rz.size == 0:
        raise ValueError("receptor record has no V3000 atom block")
    keep = rz != 1
    rz, rp = rz[keep], rp[keep]
    if receptor_residues is None:
        raise ValueError(
            "receptor residue numbers are required; supply them from a KLIFS "
            "pocket mapping or a receptor structure file"
        )
    rres = np.asarray(receptor_residues)[: len(rz)]
    tree = cKDTree(rp)

    by_compound: dict[str, list] = {}
    for record in records[1:]:
        score = _prop(record, "r_i_docking_score")
        if score is None:
            continue
        title = record.lstrip("\n").split("\n", 1)[0].strip()
        cid = re.match(r"\S+", title)
        cid = cid.group(0) if cid else title
        mol = Chem.MolFromMolBlock(record.split("\n>")[0].lstrip("\n"),
                                   removeHs=False, sanitize=False)
        if mol is None:
            continue
        try:
            Chem.SanitizeMol(mol)
        except Exception:
            pass
        by_compound.setdefault(cid, []).append((score, mol, record))

    rows = []
    for cid, entries in by_compound.items():
        entries.sort(key=lambda e: e[0])
        profiles = [contact_profile(m, rz, rp, rres, tree, pocket)
                    for _, m, _ in entries]
        spread = pose_spread([p["_residue_set"] for p in profiles])
        score, mol, record = entries[0]
        profile = dict(profiles[0])
        profile.pop("_residue_set")
        props = compound_properties(mol)
        row = PoseRow(
            compound_id=cid,
            pose_rank=1,
            n_poses=len(entries),
            pose_spread=spread,
            ligand_efficiency=(round(score / props["heavy_atoms"], 4)
                               if props["heavy_atoms"] else None),
            **profile,
            **props,
            **{k: _prop(record, v) for k, v in GLIDE_TERMS.items()},
            **{k: _prop(record, v) for k, v in EPIK_TERMS.items()},
        )
        rows.append(row)

    rows.sort(key=lambda r: (r.docking_score if r.docking_score is not None else 0))
    return rows[:top_n] if top_n else rows


def write_csv(rows, out) -> None:
    fields = list(asdict(rows[0]).keys())
    writer = csv.DictWriter(out, fieldnames=fields)
    writer.writeheader()
    for row in rows:
        writer.writerow(asdict(row))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("posefile", help="pose-viewer file (.sdf, .sdfgz)")
    ap.add_argument("--hinge", help="hinge residue numbers, comma separated")
    ap.add_argument("--gatekeeper", type=int)
    ap.add_argument("--beta3-lysine", type=int)
    ap.add_argument("--dfg", help="DFG residue numbers, comma separated")
    ap.add_argument("--residues", required=True,
                    help="file of receptor residue numbers, one per heavy atom")
    ap.add_argument("--top", type=int)
    ap.add_argument("-o", "--out", default="-")
    args = ap.parse_args(argv)

    pocket = PocketResidues(
        hinge=tuple(int(x) for x in args.hinge.split(",")) if args.hinge else (),
        gatekeeper=args.gatekeeper,
        beta3_lysine=args.beta3_lysine,
        dfg=tuple(int(x) for x in args.dfg.split(",")) if args.dfg else (),
    )
    residues = [int(x) for x in Path(args.residues).read_text().split()]
    rows = build(args.posefile, pocket, residues, args.top)
    out = sys.stdout if args.out == "-" else open(args.out, "w", newline="")
    try:
        write_csv(rows, out)
    finally:
        if out is not sys.stdout:
            out.close()
    print(f"{len(rows)} compounds", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
