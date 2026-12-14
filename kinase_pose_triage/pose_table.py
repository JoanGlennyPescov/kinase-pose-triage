"""One row per compound, so selection becomes sorting instead of inspection."""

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

from . import burial, covalent, hbond, poses, rotamer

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
    pt = Chem.GetPeriodicTable()
    z, xyz = [], []
    for line in block.splitlines():
        m = re.match(r"M  V30 (\d+) ([A-Za-z]{1,2}) (\S+) (\S+) (\S+)", line)
        if m:
            z.append(pt.GetAtomicNumber(m.group(2)))
            xyz.append([float(m.group(3)), float(m.group(4)), float(m.group(5))])
    return np.array(z), np.array(xyz)


CLASH_FLOOR = 0.80
"""Van der Waals overlap, in angstrom, at or below which nothing is rejected.

Overlap means r1 + r2 - d: the two Bondi radii minus the interatomic distance.
Zero is two atoms touching at the sum of their radii, and a positive number is
how far they interpenetrate. It is not a distance between atoms.

Above it the overlap is not a score either. It is a question, answered by
kinase_pose_triage.rotamer: backbone, blocked, or escapable. Only the first two
reject a compound. Measured against 11 molecular dynamics runs, the overlap on
its own had no relationship with whether a pose survived, so it is used as a
floor and nothing more.
"""


@dataclass
class PocketResidues:
    hinge: tuple[int, ...] = ()
    gatekeeper: int | None = None
    beta3_lysine: int | None = None
    dfg: tuple[int, ...] = ()
    p_loop: tuple[int, ...] = ()


@dataclass
class PoseRow:
    compound_id: str
    pose_rank: int
    n_poses: int
    docking_score: float | None = None
    worst_overlap: float | None = None
    clash_ligand_atom: str | None = None
    clash_residue: str | None = None
    clash_residue_atom: str | None = None
    clash_tier: str | None = None
    clash_detail: str | None = None
    clash_on_hinge_fragment: bool | None = None
    clash_in_flexible_loop: bool | None = None
    rejected: bool | None = None
    reject_reason: str | None = None
    n_atoms_over_0_6: int | None = None
    pose_spread: float | None = None
    top_cluster_fraction: float | None = None
    n_binding_modes: int | None = None
    score_gap: float | None = None
    rmsd_to_second_mode: float | None = None
    mean_pairwise_rmsd: float | None = None
    contact_agreement: float | None = None
    buried_fraction: float | None = None
    sasa_free: float | None = None
    sasa_bound: float | None = None
    exposed_heavy_atoms: int | None = None
    hinge_hbond_count: int | None = None
    hinge_backbone_hbond_count: int | None = None
    shortest_hinge_hbond: float | None = None
    covalent_candidate: str | None = None
    hinge_contact: bool | None = None
    hinge_n_residues: int | None = None
    hinge_hbonds: str | None = None
    hinge_nonpolar_pct: float | None = None
    gatekeeper_contact: bool | None = None
    beta3_lys_contact: bool | None = None
    dfg_contact: bool | None = None
    dfg_n_residues: int | None = None
    p_loop_contact: bool | None = None
    p_loop_n_residues: int | None = None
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
    conf = mol.GetConformer()
    heavy = [i for i in range(mol.GetNumAtoms())
             if mol.GetAtomWithIdx(i).GetAtomicNum() != 1]
    worst = (0.0, None, None, None, None)
    n_over_06 = 0
    residues: dict[str, float] = {}
    hinge_nonpolar = hinge_polar = 0
    hbonds: list[str] = []
    hinge = set(pocket.hinge)
    p_loop = set(pocket.p_loop)
    dfg = set(pocket.dfg)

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
                worst = (overlap, name, tag, i, q)
            if overlap > 0.60:
                n_over_06 += 1

    hinge_total = hinge_nonpolar + hinge_polar
    ranked = sorted(residues.items(), key=lambda kv: -kv[1])

    hinge_contacted = [r for r in hinge if str(r) in residues]
    p_loop_contacted = [r for r in p_loop if str(r) in residues]
    dfg_contacted = [r for r in dfg if str(r) in residues]

    return {
        "worst_overlap": round(worst[0], 3),
        "clash_ligand_atom": worst[1],
        "clash_residue": worst[2],
        "n_atoms_over_0_6": n_over_06,
        "hinge_contact": len(hinge_contacted) > 0 if hinge else None,
        "hinge_n_residues": len(hinge_contacted) if hinge else None,
        "hinge_hbonds": ";".join(hbonds) if hbonds else None,
        "hinge_nonpolar_pct": (round(hinge_nonpolar / hinge_total, 3)
                               if hinge_total else None),
        "gatekeeper_contact": (str(pocket.gatekeeper) in residues
                               if pocket.gatekeeper else None),
        "beta3_lys_contact": (str(pocket.beta3_lysine) in residues
                              if pocket.beta3_lysine else None),
        "dfg_contact": len(dfg_contacted) > 0 if dfg else None,
        "dfg_n_residues": len(dfg_contacted) if dfg else None,
        "p_loop_contact": len(p_loop_contacted) > 0 if p_loop else None,
        "p_loop_n_residues": len(p_loop_contacted) if p_loop else None,
        "contact_residues": ";".join(t for t, _ in ranked[:12]),
        "n_contact_residues": len(residues),
        "_residue_set": frozenset(residues),
        "_clash_ligand_index": worst[3],
        "_clash_receptor_index": worst[4],
    }


def pose_spread(residue_sets) -> float | None:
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


def _clash_verdict(profile, pocket, rz, rp, receptor_atom_meta, lz, lp):
    """Turn an overlap into backbone / blocked / escapable, or nothing at all."""
    overlap = profile["worst_overlap"] or 0.0
    if overlap <= CLASH_FLOOR:
        return "none", f"worst overlap {overlap:.3f} is at or under the floor", None
    q = profile.get("_clash_receptor_index")
    if q is None or receptor_atom_meta is None:
        return "unknown", "receptor atom names needed to judge this clash", None
    resnum, aname, _resname = receptor_atom_meta[q]
    idx = [j for j, m in enumerate(receptor_atom_meta) if m[0] == resnum]
    own = set(idx)
    others = [j for j in range(len(receptor_atom_meta)) if j not in own]
    tier, detail = rotamer.classify(
        rp[idx].copy(), [receptor_atom_meta[j][1] for j in idx], rz[idx],
        idx.index(q), lz, lp, rz[others], rp[others])
    return tier, detail, aname


def receptor_atom_names(path):
    """Heavy-atom [residue number, atom name, residue name] from a Maestro file.

    An .sdfgz carries elements and coordinates only, so the clash tier and the
    hinge hydrogen bonds cannot be worked out from one. The .maegz of the same
    run, or any Maestro file of the same prepared receptor, supplies the names.
    The caller is expected to check the element order matches.
    """
    from .read_maestro import split_pose_viewer

    receptor, _rest = split_pose_viewer(Path(path))
    z, meta = [], []
    for atom in receptor.atoms:
        number = int(atom.get("i_m_atomic_number") or 0)
        if number == 1:
            continue
        z.append(number)
        meta.append([
            int(atom.get("i_m_residue_number") or 0),
            str(atom.get("s_m_pdb_atom_name") or "").strip(),
            str(atom.get("s_m_pdb_residue_name") or "").strip(),
        ])
    return np.array(z), meta


def receptor_coordinates(path):
    """Heavy-atom coordinates of the receptor in a Maestro file."""
    from .read_maestro import split_pose_viewer

    receptor, _rest = split_pose_viewer(Path(path))
    return np.array([
        [float(a["r_m_x_coord"]), float(a["r_m_y_coord"]), float(a["r_m_z_coord"])]
        for a in receptor.atoms if int(a.get("i_m_atomic_number") or 0) != 1])


def _heavy(mol):
    conf = mol.GetConformer()
    idx = [i for i in range(mol.GetNumAtoms())
           if mol.GetAtomWithIdx(i).GetAtomicNum() != 1]
    z = np.array([mol.GetAtomWithIdx(i).GetAtomicNum() for i in idx])
    p = np.array([[conf.GetAtomPosition(i).x, conf.GetAtomPosition(i).y,
                   conf.GetAtomPosition(i).z] for i in idx])
    return idx, z, p


def _extra_measures(mol, entries, profiles, profile, pocket, rz, rp,
                    receptor_atom_meta, clash_lig, clash_rec, covalent_mode):
    """Pose agreement, burial, hinge bonds, clash verdict, covalent check."""
    out: dict = {}
    heavy_idx, lz, lp = _heavy(mol)

    pa = poses.agreement([m for _, m, _ in entries],
                         [s for s, _, _ in entries],
                         [p["_residue_set"] for p in profiles])
    out.update(top_cluster_fraction=pa.top_cluster_fraction,
               n_binding_modes=pa.n_binding_modes,
               score_gap=pa.score_gap,
               rmsd_to_second_mode=pa.rmsd_to_second_mode,
               mean_pairwise_rmsd=pa.mean_pairwise_rmsd,
               contact_agreement=pa.contact_agreement)

    out.update(burial.buried_fraction(lz, lp, rz, rp))

    bonds = []
    if receptor_atom_meta is not None and pocket.hinge:
        bonds = hbond.hinge_hbonds(mol, lz, lp, rz, rp, receptor_atom_meta,
                                   pocket.hinge)
        backbone = [b for b in bonds if b.backbone]
        out.update(hinge_hbond_count=len(bonds),
                   hinge_backbone_hbond_count=len(backbone),
                   shortest_hinge_hbond=(min(b.distance for b in bonds)
                                         if bonds else None),
                   hinge_hbonds=";".join(str(b) for b in bonds) or None)

    covalent_contacts = []
    if covalent_mode and receptor_atom_meta is not None:
        covalent_contacts = covalent.candidate_bonds(
            mol, lz, lp, rz, rp, receptor_atom_meta)
        out["covalent_candidate"] = (";".join(str(c) for c in covalent_contacts)
                                     or None)

    forgiven = {(c.ligand_atom, c.residue) for c in covalent_contacts}
    clash_atom = profile.get("clash_ligand_atom")
    clash_res = profile.get("clash_residue")
    if clash_atom and clash_res and (clash_atom, int(clash_res)) in forgiven:
        out.update(clash_tier="covalent",
                   clash_detail="short contact explained by a covalent warhead",
                   rejected=False, reject_reason=None)
        return out

    tier, detail, aname = _clash_verdict(
        {**profile, "_clash_receptor_index": clash_rec},
        pocket, rz, rp, receptor_atom_meta, lz, lp)
    out.update(clash_tier=tier, clash_detail=detail, clash_residue_atom=aname)

    on_anchor = None
    if clash_lig is not None and bonds:
        anchors = {b.ligand_atom for b in bonds}
        symbol = mol.GetAtomWithIdx(clash_lig).GetSymbol()
        on_anchor = f"{symbol}{clash_lig + 1}" in anchors
    out["clash_on_hinge_fragment"] = on_anchor

    # The rotamer scan holds the backbone still. In the glycine-rich loop the
    # backbone is the part that moves, so a blocked verdict there says only
    # "no escape if the backbone never moves", which is the wrong assumption in
    # exactly that place. Flag it and do not reject on it.
    flexible = False
    if clash_rec is not None and receptor_atom_meta is not None:
        flexible = receptor_atom_meta[clash_rec][0] in set(pocket.p_loop)
    out["clash_in_flexible_loop"] = flexible

    if tier == "backbone":
        out.update(rejected=True, reject_reason="clash against backbone")
    elif tier == "blocked" and flexible:
        out.update(clash_tier="blocked_flexible", rejected=False,
                   reject_reason=None)
    elif tier == "blocked":
        out.update(rejected=True,
                   reject_reason="clash against a side chain with no escape")
    else:
        out.update(rejected=False, reject_reason=None)
    return out


def build(path, pocket: PocketResidues, receptor_residues=None, top_n=None,
          receptor_atom_meta=None, covalent_mode=False):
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
        raise ValueError("receptor residue numbers are required")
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

    # Rank on the docking score first and cut to top_n before measuring
    # anything. The contact profile, the surface calculation and the rotamer
    # scan all cost real time, and on a library-sized file almost every
    # compound would be measured only to be dropped by the sort at the end.
    ordered = sorted(by_compound.items(), key=lambda kv: min(e[0] for e in kv[1]))
    if top_n:
        ordered = ordered[:top_n]

    rows = []
    for cid, entries in ordered:
        entries.sort(key=lambda e: e[0])
        profiles = [contact_profile(m, rz, rp, rres, tree, pocket)
                    for _, m, _ in entries]
        spread = pose_spread([p["_residue_set"] for p in profiles])
        score, mol, record = entries[0]
        profile = dict(profiles[0])
        profile.pop("_residue_set")
        clash_lig = profile.pop("_clash_ligand_index", None)
        clash_rec = profile.pop("_clash_receptor_index", None)
        props = compound_properties(mol)

        # The geometric hinge-bond list replaces the distance-only one.
        extra = _extra_measures(
            mol, entries, profiles, profile, pocket, rz, rp,
            receptor_atom_meta, clash_lig, clash_rec, covalent_mode)
        for key in extra:
            profile.pop(key, None)

        row = PoseRow(
            compound_id=cid,
            pose_rank=1,
            n_poses=len(entries),
            pose_spread=spread,
            ligand_efficiency=(round(score / props["heavy_atoms"], 4)
                               if props["heavy_atoms"] else None),
            **profile,
            **extra,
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
    ap.add_argument("posefile")
    ap.add_argument("--hinge")
    ap.add_argument("--gatekeeper", type=int)
    ap.add_argument("--beta3-lysine", type=int)
    ap.add_argument("--dfg")
    ap.add_argument("--p-loop")
    ap.add_argument("--residues", help="one residue number per receptor heavy "
                                       "atom, whitespace separated")
    ap.add_argument("--receptor", help="Maestro file of the same prepared "
                                       "receptor, for residue and atom names. "
                                       "Without it the clash tier and the hinge "
                                       "hydrogen bonds cannot be determined.")
    ap.add_argument("--covalent", action="store_true",
                    help="treat a warhead carbon near a cysteine sulfur as a "
                         "candidate bond rather than a clash")
    ap.add_argument("--top", type=int)
    ap.add_argument("-o", "--out", default="-")
    args = ap.parse_args(argv)

    pocket = PocketResidues(
        hinge=tuple(int(x) for x in args.hinge.split(",")) if args.hinge else (),
        gatekeeper=args.gatekeeper,
        beta3_lysine=args.beta3_lysine,
        dfg=tuple(int(x) for x in args.dfg.split(",")) if args.dfg else (),
        p_loop=tuple(int(x) for x in args.p_loop.split(",")) if args.p_loop else (),
    )
    meta = None
    if args.receptor:
        rz, meta = receptor_atom_names(args.receptor)
        pose_z, _ = read_v3000_coordinates(
            _open_text(Path(args.posefile)).split("$$$$")[0])
        pose_z = pose_z[pose_z != 1]
        if pose_z.size and not np.array_equal(pose_z, rz):
            raise SystemExit(
                f"{args.receptor} does not match the receptor in "
                f"{args.posefile}: {rz.size} heavy atoms against "
                f"{pose_z.size}, or a different element order. Residue names "
                "would be attached to the wrong atoms.")
        # Matching elements in matching order means the names line up, not
        # that this is the same structure. Two frames of one prepared receptor
        # look identical here and borrowing names across them is fine, which
        # is why this is said rather than refused. A large deviation is still
        # worth knowing about, since a genuinely different protein that
        # happened to match would be silent otherwise.
        all_z, all_p = read_v3000_coordinates(
            _open_text(Path(args.posefile)).split("$$$$")[0])
        pose_p = all_p[all_z != 1]
        rec_p = receptor_coordinates(args.receptor)
        if rec_p.shape == pose_p.shape:
            # Report the conformational difference, not where each copy sits
            # in its box. A raw coordinate comparison is dominated by
            # placement: two identical structures written from different runs
            # can be tens of angstrom apart and still be the same shape.
            a = rec_p - rec_p.mean(0)
            b = pose_p - pose_p.mean(0)
            u, _s, vt = np.linalg.svd(a.T @ b)
            flip = np.sign(np.linalg.det(vt.T @ u.T))
            rotation = vt.T @ np.diag([1.0, 1.0, flip]) @ u.T
            rmsd = float(np.sqrt((((a @ rotation.T) - b) ** 2).sum(1).mean()))
            if rmsd > 0.1:
                print(f"note: {Path(args.receptor).name} is a different "
                      f"conformation of the same prepared receptor, {rmsd:.2f} "
                      "A RMSD after superposition. It is read for residue and "
                      "atom names only, which are taken by atom index; every "
                      "coordinate used comes from the pose file, so the two "
                      "are never mixed and no alignment is needed.",
                      file=sys.stderr)
        residues = [m[0] for m in meta]
    elif args.residues:
        residues = [int(x) for x in Path(args.residues).read_text().split()]
    else:
        raise SystemExit("give --receptor, or --residues for numbers alone")
    rows = build(args.posefile, pocket, residues, args.top,
                 receptor_atom_meta=meta, covalent_mode=args.covalent)
    out = sys.stdout if args.out == "-" else open(args.out, "w", newline="")
    try:
        write_csv(rows, out)
    finally:
        if out is not sys.stdout:
            out.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
