"""Map an 85-character KLIFS pocket onto a structure sequence.

The 85 positions are not one contiguous stretch. The numbered residues are
drawn from separate pieces of the chain, and the jumps between those pieces
are often long (about 23 residues between αD and αE). A single alignment that
charges for every skipped residue therefore abandons the far side of a jump
and plants it somewhere nearer, which is how a DFG motif ends up tens of
residues away from where it belongs.

The pieces below are the KLIFS regions. Each piece is contiguous in the real
sequence, so it is aligned on its own, and the pieces have to land in
increasing order. A jump between pieces costs nothing. The β4-β5 loop is
split between positions 32 and 33, which is where kinases insert residues.
β8 sits against the DFG motif, so positions 79-85 are one piece.

``_`` and ``-`` mean KLIFS has no residue at that position. They map to None
and consume nothing.
"""

from __future__ import annotations

POCKET_LENGTH = 85

# 1-based, inclusive. 31-32 and 33-37 are one KLIFS region (b.l) split at the
# insertion site between positions 32 and 33.
_REGIONS = (
    (1, 3),     # β1
    (4, 9),     # glycine loop
    (10, 13),   # β2
    (14, 19),   # β3, lysine at 17
    (20, 30),   # αC
    (31, 32),   # β4-β5 loop, before the insertion
    (33, 37),   # β4-β5 loop, after the insertion
    (38, 41),   # β4
    (42, 44),   # β5
    (45, 45),   # gatekeeper
    (46, 48),   # hinge
    (49, 52),   # linker
    (53, 59),   # αD
    (60, 64),   # αE
    (65, 67),   # β6
    (68, 75),   # catalytic loop
    (76, 78),   # β7
    (79, 85),   # β8, xDFG and the first two activation-loop residues.
                # These seven are contiguous; the long jump is before β8, not inside it.
)

_GAP = set("_-")
_NEG = -10**9

# 0-based index of the last pocket position before a jump that is present in
# every kinase checked (31 benchmark structures). The next piece starts a
# different part of the chain:
#   13 β2 -> β3,  19 β3 -> αC,  32 -> the β4-β5 insertion,
#   41 β4 -> β5,  59 αD -> αE,  78 β7 -> β8.
_JUMP_AFTER = {12, 18, 31, 40, 58, 77}


def _pieces(pocket: str) -> list[tuple[int, str]]:
    """Contiguous non-gap runs, as (0-based pocket index, residue string)."""
    pieces: list[tuple[int, str]] = []
    for start, end in _REGIONS:
        chunk = pocket[start - 1:end]
        origin = start - 1
        buf_at: int | None = None
        buf: list[str] = []
        for offset, aa in enumerate(chunk):
            if aa in _GAP:
                if buf:
                    pieces.append((buf_at, "".join(buf)))
                    buf = []
                    buf_at = None
                continue
            if not buf:
                buf_at = origin + offset
            buf.append(aa)
        if buf:
            pieces.append((buf_at, "".join(buf)))
    return pieces


def align_pocket(sequence: str, pocket: str) -> list[int | None]:
    """Return the sequence index of each of the 85 KLIFS positions.

    None means that position is a KLIFS gap, or that the sequence was too
    short to place the piece that contains it.
    """
    if len(pocket) != POCKET_LENGTH or not sequence:
        return [None] * POCKET_LENGTH

    pieces = _pieces(pocket)
    n = len(sequence)
    count = len(pieces)
    place: list[list[int]] = []
    for _, motif in pieces:
        length = len(motif)
        scores = []
        for i in range(n - length + 1):
            scores.append(
                sum(2 if sequence[i + j] == motif[j] else -1 for j in range(length))
            )
        place.append(scores)

    # dp[piece][i] is the best score of pieces[piece:] placed at or after i.
    dp = [[0] * (n + 1) for _ in range(count + 1)]
    for index in range(count - 1, -1, -1):
        length = len(pieces[index][1])
        best = _NEG
        suffix = [_NEG] * (n + 1)
        for start in range(n - length, -1, -1):
            candidate = place[index][start] + dp[index + 1][start + length]
            if candidate > best:
                best = candidate
            suffix[start] = best
        for start in range(n + 1):
            dp[index][start] = suffix[start]

    mapping: list[int | None] = [None] * POCKET_LENGTH
    cursor = 0
    for index, (origin, motif) in enumerate(pieces):
        length = len(motif)
        target = dp[index][cursor]
        optimal = [
            start
            for start in range(cursor, n - length + 1)
            if place[index][start] + dp[index + 1][start + length] == target
        ]
        if not optimal:
            break
        chosen = optimal[0]
        # A single common residue (glycine, leucine) matches many times, and
        # those matches often share the same score. Prefer the one that sits
        # against the next piece, which is right for the gatekeeper, the hinge,
        # and a glycine-loop residue followed only by KLIFS gaps.
        # Do not do that across a real jump. Pulling the last residue of αD
        # toward αE, for example, lands it on the near side of the helix
        # instead of twenty residues earlier, where it actually is.
        next_origin = pieces[index + 1][0] if index + 1 < count else None
        crosses_jump = next_origin is not None and any(
            origin <= boundary < next_origin for boundary in _JUMP_AFTER
        )
        if length == 1 and next_origin is not None and not crosses_jump and len(optimal) > 1:
            next_length = len(pieces[index + 1][1])
            closest = None
            for start in optimal:
                next_target = dp[index + 1][start + length]
                next_start = None
                for candidate in range(start + length, n - next_length + 1):
                    score = place[index + 1][candidate] + dp[index + 2][candidate + next_length]
                    if score == next_target:
                        next_start = candidate
                        break
                if next_start is None:
                    continue
                gap = next_start - (start + length)
                if closest is None or gap < closest[0]:
                    closest = (gap, start)
            if closest is not None:
                chosen = closest[1]
        for offset in range(length):
            mapping[origin + offset] = chosen + offset
        cursor = chosen + length
    return mapping
