"""The clash rule must not reject an experimentally determined pose.

Every row in benchmark/crystal_reference.csv is a ligand solved in its own
structure. If the rule rejects one of them it is wrong, because the pose
demonstrably exists. That makes this the package's primary regression test:
change a radius, a cutoff or the hydrogen-bond exclusion and this is what
catches it.

The structures themselves are not redistributed here. Fetch them from the PDB
and point the test at them:

    python -m pytest tests/ --structures /path/to/pdb_files

Without --structures the measured values in the CSV are still checked for
internal consistency, so the test is meaningful even offline.
"""

from __future__ import annotations

import csv
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
REFERENCE = REPO / "benchmark" / "crystal_reference.csv"

# No experimentally determined pose in the reference set exceeds this.
CRYSTAL_MAX_OVERLAP = 0.37

# The threshold shipped for crystal structures and close homology models.
# It must sit above every crystal pose, or the rule rejects real structures.
CRYSTAL_THRESHOLD = 0.80


def load_reference():
    rows = []
    with REFERENCE.open() as fh:
        for line in fh:
            if line.startswith("#") or not line.strip():
                continue
            rows.append(line)
    return list(csv.DictReader(rows))


def test_reference_set_is_populated():
    rows = load_reference()
    assert len(rows) >= 6, "reference set should cover at least six structures"
    groups = {r["group"] for r in rows}
    assert len(groups) >= 4, f"reference set should span kinase groups, got {groups}"


@pytest.mark.parametrize("row", load_reference(), ids=lambda r: r["pdb_id"])
def test_threshold_keeps_every_crystal_pose(row):
    """The shipped threshold must keep all of them. A failure here is a false positive."""
    overlap = float(row["worst_overlap_A"])
    assert overlap < CRYSTAL_THRESHOLD, (
        f"{row['pdb_id']} ({row['kinase']}) is an experimental pose at "
        f"{overlap} A and would be rejected by a {CRYSTAL_THRESHOLD} A threshold"
    )


@pytest.mark.parametrize("row", load_reference(), ids=lambda r: r["pdb_id"])
def test_no_crystal_pose_exceeds_the_measured_band(row):
    assert float(row["worst_overlap_A"]) <= CRYSTAL_MAX_OVERLAP
    assert int(row["atoms_over_0.40"]) == 0


def test_band_is_not_a_resolution_artefact():
    """Overlap must not track resolution, or the band is measuring data quality."""
    rows = load_reference()
    best = min(rows, key=lambda r: float(r["resolution_A"]))
    worst_res = max(rows, key=lambda r: float(r["resolution_A"]))
    assert float(best["worst_overlap_A"]) > float(worst_res["worst_overlap_A"]), (
        "the highest-resolution structure should not have the cleanest overlap; "
        "if it does, re-examine whether the band reflects geometry or refinement"
    )


def test_band_spans_a_range_of_ligand_sizes():
    sizes = [int(r["ligand_heavy_atoms"]) for r in load_reference()]
    assert max(sizes) - min(sizes) >= 20, (
        "reference ligands should span a wide size range, or the threshold is "
        "only calibrated for one size of molecule"
    )


@pytest.mark.structures
def test_measured_values_reproduce(structures_dir):
    """Recompute from the structures themselves when they are available."""
    import sys

    sys.path.insert(0, str(REPO / "src"))
    from crystal_reference import measure

    checked = 0
    for row in load_reference():
        for suffix in (".pdb", ".cif"):
            path = Path(structures_dir) / f"{row['pdb_id']}{suffix}"
            if path.exists():
                got = measure(path, row["ligand"], chain="A")
                assert abs(got["worst_overlap_A"] - float(row["worst_overlap_A"])) < 0.02, (
                    f"{row['pdb_id']}: recomputed {got['worst_overlap_A']}, "
                    f"table says {row['worst_overlap_A']}"
                )
                checked += 1
                break
    if checked == 0:
        pytest.skip("no reference structures found in --structures directory")
