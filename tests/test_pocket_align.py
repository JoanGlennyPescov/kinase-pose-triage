"""The region alignment must reproduce KLIFS numbering.

``interactions_match_residues`` is the ground truth: 85 rows, one per pocket
position, with the author residue number or ``_`` when KLIFS has no residue
there. The sequences and those numbers were taken from KLIFS and from the
PDBe residue listing and saved in ``tests/fixtures`` so this test does not
need the network. Modified residues are stored as their parent amino acid
(phosphoserine as S, phosphothreonine as T, phosphotyrosine as Y, and the
modified cysteine CAF in Aurora A as C).

One position is deliberately not required to match. In p38a (3ZYA) the
activation loop has an insertion between pocket positions 84 and 85. KLIFS
puts position 85 on the far side of that insertion (residue 184). The
sequence continues DFGLA, so the alignment takes the nearer alanine
(residue 172). Nothing the app reports uses position 85.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from kinase_pose_triage.pocket_align import align_pocket

FIXTURE = Path(__file__).resolve().parent / "fixtures" / "klifs_pocket_alignment.json"
# (pdb, 1-based pocket position) where the sequence answer differs from KLIFS.
SEQUENCE_MISMATCH = {("3ZYA", 85): 172}

CASES = json.loads(FIXTURE.read_text())


def _placed(case: dict) -> list[int | None]:
    mapping = align_pocket(case["sequence"], case["pocket"])
    assert len(mapping) == 85
    out = []
    for index in mapping:
        if index is None:
            out.append(None)
        else:
            assert 0 <= index < len(case["author_numbers"])
            out.append(case["author_numbers"][index])
    return out


@pytest.mark.parametrize("case", CASES, ids=[c["kinase"] for c in CASES])
def test_alignment_matches_klifs(case):
    got = _placed(case)
    expected = [None if value is None else int(value) for value in case["expected"]]
    mismatches = []
    for position, (left, right) in enumerate(zip(got, expected), start=1):
        key = (case["pdb"], position)
        if key in SEQUENCE_MISMATCH:
            assert right == 184
            assert left == SEQUENCE_MISMATCH[key]
            continue
        if left != right:
            mismatches.append((position, case["pocket"][position - 1], left, right))
    assert mismatches == []


def test_gaps_map_to_none_and_consume_nothing():
    case = next(c for c in CASES if c["kinase"] == "CK1d")
    mapping = align_pocket(case["sequence"], case["pocket"])
    gap_positions = [i for i, aa in enumerate(case["pocket"]) if aa == "_"]
    assert gap_positions
    assert all(mapping[i] is None for i in gap_positions)
    placed = [i for i in mapping if i is not None]
    assert placed == sorted(placed)
    assert len(placed) == len(set(placed))


def test_bad_input_does_not_invent_residues():
    assert align_pocket("", "A" * 85) == [None] * 85
    assert align_pocket("ACDEFG", "A" * 10) == [None] * 85


def _numbers(kinase: str) -> list[int | None]:
    case = next(c for c in CASES if c["kinase"] == kinase)
    return _placed(case)


def test_reported_landmark_failures_stay_fixed():
    # CDK2 used to put the DFG at 112. It is 145-147.
    cdk2 = _numbers("CDK2")
    assert cdk2[16] == 33
    assert cdk2[44] == 80
    assert cdk2[45:48] == [81, 82, 83]
    assert cdk2[80:83] == [145, 146, 147]

    # EGFR used to put the β3-lysine at 757. It is 745.
    egfr = _numbers("EGFR")
    assert egfr[16] == 745
    assert egfr[44] == 790
    assert egfr[80:83] == [855, 856, 857]

    # BUB1 used to keep numbering straight through the loop after β7.
    # KLIFS jumps from 925 at position 78 to the DLG at 946.
    bub1 = _numbers("BUB1")
    assert bub1[77] == 925
    assert bub1[78] == 944
    assert bub1[80:83] == [946, 947, 948]

    for kinase in ("CHK1", "CK1d", "CK2a1"):
        case = next(c for c in CASES if c["kinase"] == kinase)
        got = _placed(case)
        expected = [None if value is None else int(value) for value in case["expected"]]
        assert got == expected
