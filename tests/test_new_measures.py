"""Tests for the six measures added after the molecular dynamics comparison."""
import numpy as np
import pytest
from rdkit import Chem
from rdkit.Chem import AllChem

from kinase_pose_triage import burial, covalent, hbond, poses, rotamer


def _mol(smiles, seed=0xF00D):
    mol = Chem.AddHs(Chem.MolFromSmiles(smiles))
    AllChem.EmbedMolecule(mol, randomSeed=seed)
    AllChem.MMFFOptimizeMolecule(mol)
    return mol


def _shift(mol, vector):
    out = Chem.Mol(mol)
    conf = out.GetConformer()
    for i in range(out.GetNumAtoms()):
        p = conf.GetAtomPosition(i)
        conf.SetAtomPosition(i, (p.x + vector[0], p.y + vector[1], p.z + vector[2]))
    return out


# --- pose agreement -------------------------------------------------------

def test_identical_poses_are_one_mode():
    m = _mol("c1ccccc1C(=O)NC")
    out = poses.agreement([m, Chem.Mol(m), Chem.Mol(m)], [-9.0, -8.9, -8.8],
                          [frozenset({"1"})] * 3)
    assert out.n_binding_modes == 1
    assert out.top_cluster_fraction == 1.0
    assert out.score_gap is None


def test_separated_poses_are_separate_modes():
    m = _mol("c1ccccc1C(=O)NC")
    far = _shift(m, (12.0, 0.0, 0.0))
    out = poses.agreement([m, far], [-9.0, -7.0],
                          [frozenset({"1"}), frozenset({"2"})])
    assert out.n_binding_modes == 2
    assert out.top_cluster_fraction == 0.5
    assert out.score_gap == pytest.approx(2.0, abs=1e-6)
    assert out.rmsd_to_second_mode > 10


def test_agreement_is_a_fraction_not_a_count():
    """Five poses and thirty poses of the same quality must score the same."""
    m = _mol("c1ccccc1C(=O)NC")
    five = poses.agreement([Chem.Mol(m)] * 5, [-9.0] * 5, [frozenset({"1"})] * 5)
    thirty = poses.agreement([Chem.Mol(m)] * 30, [-9.0] * 30,
                             [frozenset({"1"})] * 30)
    assert five.top_cluster_fraction == thirty.top_cluster_fraction


def test_contact_agreement_separates_from_geometry():
    """Poses can sit apart yet keep the same contacts, and that shows."""
    m = _mol("c1ccccc1C(=O)NC")
    far = _shift(m, (12.0, 0.0, 0.0))
    same_contacts = [frozenset({"838", "839"}), frozenset({"838", "839"})]
    out = poses.agreement([m, far], [-9.0, -7.0], same_contacts)
    assert out.n_binding_modes == 2          # geometry says two
    assert out.contact_agreement == 1.0      # interactions say one


def test_single_pose_does_not_divide_by_zero():
    m = _mol("CCO")
    out = poses.agreement([m], [-7.0], [frozenset({"1"})])
    assert out.n_poses == 1
    assert out.top_cluster_fraction == 1.0


# --- burial ---------------------------------------------------------------

def test_isolated_atom_sasa_matches_the_sphere_area():
    z = np.array([6])
    p = np.array([[0.0, 0.0, 0.0]])
    r = burial.VDW_RADII[6] + burial.PROBE
    assert burial.atom_sasa(z, p)[0] == pytest.approx(4 * np.pi * r * r, rel=1e-9)


def test_burial_rises_as_the_receptor_closes_in():
    lig_z = np.array([6])
    lig_p = np.array([[0.0, 0.0, 0.0]])
    rec_z = np.array([6] * 6)
    near = np.array([[3.0, 0, 0], [-3.0, 0, 0], [0, 3.0, 0],
                     [0, -3.0, 0], [0, 0, 3.0], [0, 0, -3.0]])
    far = near * 5
    close = burial.buried_fraction(lig_z, lig_p, rec_z, near)["buried_fraction"]
    distant = burial.buried_fraction(lig_z, lig_p, rec_z, far)["buried_fraction"]
    assert close > distant
    assert distant == pytest.approx(0.0, abs=1e-9)
    assert 0.0 <= close <= 1.0


# --- hinge hydrogen bonds -------------------------------------------------

def _hinge_receptor():
    """A backbone N, its CA, a backbone O and its C, as residue 839."""
    z = np.array([7, 6, 8, 6])
    p = np.array([[0.0, 0.0, 0.0], [-1.47, 0.0, 0.0],
                  [5.0, 0.0, 0.0], [6.2, 0.0, 0.0]])
    meta = [[839, "N", "ILE"], [839, "CA", "ILE"],
            [839, "O", "ILE"], [839, "C", "ILE"]]
    return z, p, meta


def _align_and_place(mol, from_idx, to_idx, direction, target):
    """Point the from->to bond along direction, then put the to atom at target."""
    conf = mol.GetConformer()
    pos = np.array([[conf.GetAtomPosition(i).x, conf.GetAtomPosition(i).y,
                     conf.GetAtomPosition(i).z] for i in range(mol.GetNumAtoms())])
    v = pos[to_idx] - pos[from_idx]
    v = v / np.linalg.norm(v)
    d = np.array(direction, dtype=float)
    d = d / np.linalg.norm(d)
    axis = np.cross(v, d)
    s = np.linalg.norm(axis)
    if s < 1e-8:
        rot = np.eye(3) if float(np.dot(v, d)) > 0 else -np.eye(3)
    else:
        axis = axis / s
        angle = float(np.arccos(np.clip(np.dot(v, d), -1.0, 1.0)))
        k = np.array([[0, -axis[2], axis[1]],
                      [axis[2], 0, -axis[0]],
                      [-axis[1], axis[0], 0]])
        rot = np.eye(3) + np.sin(angle) * k + (1 - np.cos(angle)) * (k @ k)
    pos = pos @ rot.T
    pos = pos + (np.array(target, dtype=float) - pos[to_idx])
    for i in range(mol.GetNumAtoms()):
        conf.SetAtomPosition(i, tuple(float(x) for x in pos[i]))
    return mol


def test_hinge_bond_found_at_a_real_distance():
    """A carbonyl pointing at a backbone N from 2.9 A is a hinge bond."""
    mol = _mol("CC(=O)N")
    o = next(a.GetIdx() for a in mol.GetAtoms() if a.GetAtomicNum() == 8)
    c = next(n.GetIdx() for n in mol.GetAtomWithIdx(o).GetNeighbors())
    # C=O aimed back at the origin, where the backbone N sits.
    _align_and_place(mol, c, o, (-1.0, 0.0, 0.0), (2.9, 0.0, 0.0))
    heavy = [i for i in range(mol.GetNumAtoms())
             if mol.GetAtomWithIdx(i).GetAtomicNum() != 1]
    conf = mol.GetConformer()
    lz = np.array([mol.GetAtomWithIdx(i).GetAtomicNum() for i in heavy])
    lp = np.array([[conf.GetAtomPosition(i).x, conf.GetAtomPosition(i).y,
                    conf.GetAtomPosition(i).z] for i in heavy])
    rz, rp, meta = _hinge_receptor()
    bonds = hbond.hinge_hbonds(mol, lz, lp, rz, rp, meta, {839})
    carbonyl = [b for b in bonds if b.ligand_atom.startswith("O")]
    assert carbonyl, "the carbonyl oxygen should accept from the backbone N"
    best = carbonyl[0]
    assert best.distance == pytest.approx(2.9, abs=0.05)
    assert best.backbone is True
    assert best.ligand_is_donor is False
    assert best.acceptor_angle > 90.0


def test_bad_approach_angle_is_rejected():
    """Right distance, wrong geometry, no bond."""
    mol = _mol("CC(=O)N")
    o = next(a.GetIdx() for a in mol.GetAtoms() if a.GetAtomicNum() == 8)
    c = next(n.GetIdx() for n in mol.GetAtomWithIdx(o).GetNeighbors())
    # C=O pointing away from the backbone N, so the approach is along the
    # back of the oxygen rather than at a lone pair.
    _align_and_place(mol, c, o, (1.0, 0.0, 0.0), (2.9, 0.0, 0.0))
    heavy = [i for i in range(mol.GetNumAtoms())
             if mol.GetAtomWithIdx(i).GetAtomicNum() != 1]
    conf = mol.GetConformer()
    lz = np.array([mol.GetAtomWithIdx(i).GetAtomicNum() for i in heavy])
    lp = np.array([[conf.GetAtomPosition(i).x, conf.GetAtomPosition(i).y,
                    conf.GetAtomPosition(i).z] for i in heavy])
    rz, rp, meta = _hinge_receptor()
    bonds = [b for b in hbond.hinge_hbonds(mol, lz, lp, rz, rp, meta, {839})
             if b.ligand_atom.startswith("O")]
    assert bonds == []


def test_amide_nh_is_a_donor_not_an_acceptor():
    """Explicit hydrogens must still count, or every NH becomes an acceptor."""
    mol = _mol("CC(=O)N")
    donors, acceptors = hbond.ligand_donors_acceptors(mol)
    nitrogen = next(a.GetIdx() for a in mol.GetAtoms()
                    if a.GetAtomicNum() == 7)
    assert nitrogen in donors
    assert nitrogen not in acceptors


def test_distant_polar_atom_is_not_a_bond():
    mol = _mol("CC(=O)N")
    heavy = [i for i in range(mol.GetNumAtoms())
             if mol.GetAtomWithIdx(i).GetAtomicNum() != 1]
    conf = mol.GetConformer()
    lz = np.array([mol.GetAtomWithIdx(i).GetAtomicNum() for i in heavy])
    lp = np.array([[conf.GetAtomPosition(i).x + 40, conf.GetAtomPosition(i).y,
                    conf.GetAtomPosition(i).z] for i in heavy])
    rz, rp, meta = _hinge_receptor()
    assert hbond.hinge_hbonds(mol, lz, lp, rz, rp, meta, {839}) == []


def test_angles_are_heavy_atom_approximations():
    """The columns must not claim a donor-hydrogen-acceptor angle."""
    assert "approximation" in hbond.__doc__.lower()


# --- covalent -------------------------------------------------------------

def test_acrylamide_warhead_is_recognised():
    mol = _mol("C=CC(=O)Nc1ccccc1")
    found = covalent.warhead_atoms(mol)
    assert found, "an acrylamide should match a warhead pattern"
    assert set(found.values()) == {"acrylamide"}


def test_plain_amide_is_not_a_warhead():
    assert covalent.warhead_atoms(_mol("CCC(=O)Nc1ccccc1")) == {}


def test_covalent_contact_needs_the_mode_and_a_warhead():
    mol = _mol("C=CC(=O)Nc1ccccc1")
    heavy = [i for i in range(mol.GetNumAtoms())
             if mol.GetAtomWithIdx(i).GetAtomicNum() != 1]
    conf = mol.GetConformer()
    lz = np.array([mol.GetAtomWithIdx(i).GetAtomicNum() for i in heavy])
    lp = np.array([[conf.GetAtomPosition(i).x, conf.GetAtomPosition(i).y,
                    conf.GetAtomPosition(i).z] for i in heavy])
    warhead = sorted(covalent.warhead_atoms(mol))[0]
    k = heavy.index(warhead)
    rz = np.array([16])
    rp = np.array([lp[k] + np.array([1.8, 0.0, 0.0])])
    meta = [[797, "SG", "CYS"]]
    hits = covalent.candidate_bonds(mol, lz, lp, rz, rp, meta)
    assert hits and hits[0].distance == pytest.approx(1.8, abs=0.01)
    assert hits[0].warhead == "acrylamide"


def test_covalent_never_claims_certainty():
    assert "candidate" in covalent.__doc__.lower()
    assert "never as a confirmed one" in covalent.__doc__


# --- rotamer --------------------------------------------------------------

def _residue():
    """A minimal residue with a three-atom side chain: CB, CG, CD.

    Long enough that rotating chi1 sweeps CD well clear, which is what gives a
    side chain somewhere to go. A valine, whose methyls sit close to the
    CA-CB axis, genuinely cannot clear much, so it is the wrong shape to test
    escape with.
    """
    names = ["N", "CA", "C", "O", "CB", "CG", "CD"]
    z = np.array([7, 6, 6, 8, 6, 6, 6])
    p = np.array([
        [-1.20, 0.80, 0.00],   # N
        [0.00, 0.00, 0.00],    # CA
        [1.25, 0.85, 0.00],    # C
        [1.25, 2.07, 0.00],    # O
        [0.00, -1.53, 0.00],   # CB
        [1.42, -2.06, 0.20],   # CG
        [1.50, -3.58, 0.30],   # CD
    ])
    return z, p, names


def test_backbone_clash_is_never_escapable():
    z, p, names = _residue()
    lig_z = np.array([6])
    lig_p = np.array([p[0] + np.array([0.0, 0.3, 0.0])])
    tier, detail = rotamer.classify(p.copy(), names, z, 0, lig_z, lig_p,
                                    np.array([6]), np.array([[50.0, 0, 0]]))
    assert tier == "backbone"


def test_side_chain_with_room_escapes():
    z, p, names = _residue()
    lig_z = np.array([6])
    lig_p = np.array([p[6] + np.array([0.0, 0.0, 2.6])])   # overlapping CD
    tier, _ = rotamer.classify(p.copy(), names, z, 6, lig_z, lig_p,
                               np.array([6]), np.array([[50.0, 0.0, 0.0]]))
    assert tier == "escapable"


def test_side_chain_walled_in_is_blocked():
    """Surround the residue so no rotation of CG1 is free."""
    z, p, names = _residue()
    lig_z = np.array([6])
    lig_p = np.array([p[6] + np.array([0.0, 0.0, 2.6])])
    shell = []
    for dx in (-2.5, 0.0, 2.5):
        for dy in (-2.5, 0.0, 2.5):
            for dz in (-2.5, 0.0, 2.5):
                shell.append(p[4] + np.array([dx, dy, dz]))
    other_p = np.array(shell)
    other_z = np.full(len(shell), 6)
    tier, _ = rotamer.classify(p.copy(), names, z, 6, lig_z, lig_p,
                               other_z, other_p)
    assert tier == "blocked"


def test_no_rotation_needed_when_nothing_overlaps():
    z, p, names = _residue()
    lig_z = np.array([6])
    lig_p = np.array([[40.0, 0.0, 0.0]])
    tier, detail = rotamer.classify(p.copy(), names, z, 6, lig_z, lig_p,
                                    np.array([6]), np.array([[50.0, 0.0, 0.0]]))
    assert tier == "escapable"
    if "[" in detail:
        assert set(detail.split("[")[1].split("]")[0].split(", ")) == {"0"}
    else:
        assert "within reach" in detail


# --- regressions found by review of the 1.2 diff --------------------------

@pytest.mark.parametrize("smiles,label", [
    ("CN(C)C=O", "N,N-dimethylformamide"),
    ("CC(=O)N(C)C", "N,N-dimethylacetamide"),
])
def test_tertiary_amide_nitrogen_is_not_an_acceptor(smiles, label):
    """Having no hydrogen does not make a nitrogen an acceptor.

    An amide nitrogen's lone pair is delocalised into the carbonyl. Counting
    hydrogens alone called these acceptors and would invent hinge bonds for
    every tertiary amide in a library.
    """
    mol = _mol(smiles)
    donors, acceptors = hbond.ligand_donors_acceptors(mol)
    nitrogen = next(a.GetIdx() for a in mol.GetAtoms() if a.GetAtomicNum() == 7)
    assert nitrogen not in acceptors, label
    assert nitrogen not in donors, label


def test_pyridine_nitrogen_is_an_acceptor():
    mol = _mol("c1ccncc1")
    _donors, acceptors = hbond.ligand_donors_acceptors(mol)
    nitrogen = next(a.GetIdx() for a in mol.GetAtoms() if a.GetAtomicNum() == 7)
    assert nitrogen in acceptors


def test_pyrrole_nitrogen_donates_and_does_not_accept():
    mol = _mol("c1cc[nH]c1")
    donors, acceptors = hbond.ligand_donors_acceptors(mol)
    nitrogen = next(a.GetIdx() for a in mol.GetAtoms() if a.GetAtomicNum() == 7)
    assert nitrogen in donors
    assert nitrogen not in acceptors


def test_only_the_reaction_centre_is_a_warhead_atom():
    """The carbonyl carbon of an acrylamide does not react with cysteine."""
    mol = _mol("C=CC(=O)Nc1ccccc1")
    found = covalent.warhead_atoms(mol)
    assert len(found) == 1
    idx = next(iter(found))
    atom = mol.GetAtomWithIdx(idx)
    heavy_neighbours = [n for n in atom.GetNeighbors() if n.GetAtomicNum() != 1]
    # The beta carbon: terminal CH2, one heavy neighbour, no oxygen on it.
    assert len(heavy_neighbours) == 1
    assert all(n.GetAtomicNum() == 6 for n in heavy_neighbours)


def test_chloroacetamide_centre_is_the_carbon_bearing_the_leaving_group():
    mol = _mol("ClCC(=O)Nc1ccccc1")
    found = covalent.warhead_atoms(mol)
    assert len(found) == 1
    atom = mol.GetAtomWithIdx(next(iter(found)))
    assert any(n.GetSymbol() == "Cl" for n in atom.GetNeighbors())


def test_rotation_that_drops_a_ligand_hydrogen_bond_is_not_an_escape():
    """A side chain cannot escape for free if it was holding the ligand.

    CG clashes with a ligand carbon and OD1, on the same side chain, is
    hydrogen bonded to a ligand oxygen. Every rotation that clears the clash
    swings OD1 out of range of its partner, so clearing costs a bond. The same
    geometry with the partner removed escapes, which isolates the check: the
    only difference between the two calls is whether a bond is at stake.
    """
    names = ["N", "CA", "C", "O", "CB", "CG", "OD1"]
    z = np.array([7, 6, 6, 8, 6, 6, 8])
    p = np.array([
        [-1.20, 0.80, 0.00],
        [0.00, 0.00, 0.00],
        [1.25, 0.85, 0.00],
        [1.25, 2.07, 0.00],
        [0.00, -1.53, 0.00],
        [1.42, -2.06, 0.20],     # CG, the clashing atom
        [1.50, -3.58, 0.30],     # OD1, hydrogen bonded to the ligand
    ])
    clash_at = np.array([3.00, -2.06, 0.42])    # 1.6 A from CG
    partner = np.array([4.05, -3.58, 0.81])     # 2.6 A from OD1
    other_z = np.array([6])
    other_p = np.array([[60.0, 0.0, 0.0]])

    free, _ = rotamer.classify(p.copy(), names, z, 5,
                               np.array([6]), np.array([clash_at]),
                               other_z, other_p)
    held, _ = rotamer.classify(p.copy(), names, z, 5,
                               np.array([6, 8]), np.array([clash_at, partner]),
                               other_z, other_p)
    assert free == "escapable", "with nothing to lose the side chain can move"
    assert held == "blocked", (
        "dropping a ligand hydrogen bond must not count as a free escape")


def test_ligand_polar_contacts_reach_the_preservation_check():
    """The ligand must actually be passed in, not just supported."""
    names = ["N", "CA", "C", "O", "CB", "OG1", "CG2"]
    z = np.array([7, 6, 6, 8, 6, 8, 6])
    p = np.array([
        [-1.20, 0.80, 0.00], [0.00, 0.00, 0.00], [1.25, 0.85, 0.00],
        [1.25, 2.07, 0.00], [0.00, -1.53, 0.00], [1.40, -2.00, 0.00],
        [-0.70, -2.00, 1.20],
    ])
    found = rotamer._polar_partners(
        z, names, [4, 5, 6], np.array([6]), np.array([[60.0, 0.0, 0.0]]), p,
        np.array([8]), np.array([[4.20, -2.00, 0.00]]))
    assert (5, ("lig", 0)) in found


def test_borrowed_names_are_taken_by_index_not_by_position():
    """Names attach by atom index, so where a structure sits cannot matter.

    A receptor read only for names may be anywhere in its box. Moving the whole
    complex bodily must leave the result untouched.
    """
    mol = _mol("CC(=O)N")
    o = next(a.GetIdx() for a in mol.GetAtoms() if a.GetAtomicNum() == 8)
    c = next(n.GetIdx() for n in mol.GetAtomWithIdx(o).GetNeighbors())
    _align_and_place(mol, c, o, (-1.0, 0.0, 0.0), (2.9, 0.0, 0.0))
    heavy = [i for i in range(mol.GetNumAtoms())
             if mol.GetAtomWithIdx(i).GetAtomicNum() != 1]
    conf = mol.GetConformer()
    lig_z = np.array([mol.GetAtomWithIdx(i).GetAtomicNum() for i in heavy])
    lig_p = np.array([[conf.GetAtomPosition(i).x, conf.GetAtomPosition(i).y,
                       conf.GetAtomPosition(i).z] for i in heavy])
    rz, rp, meta = _hinge_receptor()

    here = hbond.hinge_hbonds(mol, lig_z, lig_p, rz, rp, meta, {839})
    shift = np.array([500.0, -300.0, 120.0])
    moved = hbond.hinge_hbonds(mol, lig_z, lig_p + shift, rz, rp + shift,
                               meta, {839})
    assert here, "the bond should be found in the first place"
    assert [str(b) for b in here] == [str(b) for b in moved]
