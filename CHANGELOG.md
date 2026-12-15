# Changelog

## 1.3 - 2026-12-15

The overlap measurement stops being a score and becomes a floor, and five other
measures are added alongside it. The change is forced by evidence: overlap at
the docked pose was compared against molecular dynamics outcomes for eleven
compound and receptor-frame pairs, and it had no useful relationship with
whether the pose survived. The two compounds the 1.1 rule rejected both held
for the full simulation. The one compound that left its site passed.

Those simulations are part of the same unpublished dataset described in 1.1 and
are not distributed here. The code added in this release is reproducible on any
docking output.

### Changed

**Overlap no longer ranks compounds.** An overlap at or below 0.80 A is ignored.
Above it, the question is whether the receptor could move out of the way, and
`kinase_pose_triage.rotamer` answers it by rotating the clashing side chain
about its chi bonds through a full scan and asking whether any position clears
the ligand without creating a new contact or dropping a polar one it already
made. The result is one of three: `backbone`, which no rotation can relieve;
`blocked`, a side chain with nowhere to go; `escapable`, an artefact of docking
into a rigid snapshot. Only the first two reject a compound.

Rotations are exact rather than drawn from a rotamer library, since rotating
about a bond axis preserves every bond length and angle. Only bonds that are
bridges in the side-chain graph are rotated, so ring-internal bonds are left
alone.

One limit worth stating: the test holds the backbone fixed. For a residue in the
glycine-rich loop, where the backbone is the thing that moves, a `blocked`
verdict is not trustworthy.

**Hinge hydrogen bonds are measured, not counted.** 1.1 counted hinge residues
near the ligand, which scored a greasy carbon the same as a real bond. They are
now donor-acceptor pairs at 3.5 A or under with both approach angles checked.
Everything is computed from heavy atoms, because the hydrogens in a prepared
docking file were placed by software rather than observed, and the angles are
named in the code as heavy-atom approximations of directionality rather than as
the donor-hydrogen-acceptor angle.

### Added

**Pose agreement.** Glide writes however many poses the run asked for, so every
number here is a fraction or a count of distinct modes: the fraction of poses
sharing the best pose's binding mode, how many modes there are, the score gap to
the next mode and the distance to it. Modes come from symmetry-corrected
heavy-atom RMSD without superposition, so poses are compared where they actually
sit. The contact-set agreement from 1.1 is kept alongside it, because two poses
can share interactions without sharing geometry and the difference matters.

The top-cluster fraction says how consistent the sampling was. It is not a
probability that the pose is right.

**Buried fraction.** Solvent-accessible surface the ligand loses on binding, over
the surface it has alone, by Shrake-Rupley on the complex.

**Covalent mode.** A warhead carbon 1.6 to 2.2 A from a cysteine sulfur is
reported as a candidate covalent bond and exempted from the clash rule, but only
when the mode is switched on and only when the carbon belongs to a recognised
electrophile. Off by default, because a short sulfur contact in a compound with
no warhead is a bad pose and forgiving it silently would hide real failures.
A match is always a candidate, never a confirmation.

**Internal strain reported honestly.** `einternal` and `erotb` were already
written to the table. The documentation no longer treats them as two measures of
the same thing: `einternal` is strain relative to a low-energy conformer, while
`erotb` is a flexibility penalty in the scoring function.

**A flexible-loop flag.** The rotamer scan holds the backbone fixed, which is
wrong for the glycine-rich loop, where the backbone is what moves. A clash
there is marked `clash_in_flexible_loop` and reported as `blocked_flexible`,
which does not reject. This is a statement about where the method's assumption
fails, not a result: it happens to clear the one compound the 1.1 rule wrongly
rejected, and that compound played no part in choosing the rule.

**`--receptor` on the command line.** Residue and atom names come from the
Maestro file of the same prepared receptor, and the element order is checked
against the pose file before any name is attached. Without it the clash tier
and the hinge hydrogen bonds cannot be determined, which an end-to-end run made
plain: unit tests passed while two of the six measures never ran. `--covalent`
switches on covalent mode.

Matching elements in matching order means the names line up, not that the file
is the same structure. Borrowing names across two frames of one prepared
receptor is legitimate and the tool allows it, but it now says so rather than
passing silently, since a genuinely different protein that happened to match
would otherwise go unmentioned.

The difference it reports is RMSD after superposition, not a raw coordinate
comparison. Two copies of one structure written by different runs can sit tens
of angstrom apart in their boxes while being the same shape, so a raw
comparison measures placement and says nothing about conformation. On a frame
40 receptor read against an 8H cluster 1 pose file, the raw figure is 63.6 A
and the conformational difference is 4.3 A.

No alignment is needed for correctness, because the two files' coordinates are
never mixed: contacts are measured between the pose file's ligand and the pose
file's own receptor record, and the Maestro file supplies names by atom index
only. Checked rather than assumed: names borrowed across those two frames give
backbone geometry of 1.466 A for N-CA, 1.541 for CA-C and 1.231 for C-O across
all 285 residues, with no atom whose element contradicts its name.

### Fixed

Three chemistry errors, each found by reading the code rather than by a failing
test, and each now covered by one.

A nitrogen with no hydrogen on it was treated as a hydrogen-bond acceptor. An
amide nitrogen has its lone pair delocalised into the carbonyl and accepts
nothing, so every tertiary amide in a library could have been credited with
hinge bonds it does not make. Acceptors now come from RDKit's own feature
definitions. Donors stay on the hydrogen count, because those definitions mark
some nitrogens as donors when they have no hydrogen to donate.

The rotamer scan's check that an escape does not cost an existing hydrogen bond
was never given the ligand, only the rest of the receptor. A side chain could
rotate away, drop the bond holding the ligand, and still be called escapable,
which is the one thing the check existed to prevent.

Covalent warhead matching flagged every carbon of the matched group as a
reaction centre, so an acrylamide's carbonyl and alpha carbons were eligible for
the clash exemption alongside the beta carbon that actually reacts. Only the
atom a thiol attacks is flagged now.

`--top` was applied after every measure had been computed for every compound in
the file, so a library-sized run measured thousands of compounds in order to
discard them. Ranking and cutting now come first. On a 25,000-record pose file
asking for the top five, 8m24s became 12s with byte-identical output.

The rotamer scan ran a spatial query per angle. Atoms beyond the reach of the
rotation cannot be touched by it, so they are cut once before the scan rather
than looked up inside it.

An amide nitrogen carrying explicit hydrogens was treated as a hydrogen-bond
acceptor, because `GetTotalNumHs` reports zero when the hydrogens are drawn in.
Prepared docking files always carry explicit hydrogens, so every ligand NH was
affected.

### Not yet established

None of the measures added here has been shown to predict simulation outcome.
Eleven runs with a single clear failure cannot support that claim, and anything
fitted to one failure would be fitted to noise. They are reported per compound
so the reasons behind a decision stay visible, which is the point of the table.

## 1.2 - 2026-12-11

Local Gradio interface with automatic KLIFS mapping of hinge, gatekeeper,
β3-lysine, P-loop and DFG positions. Accepts Glide pose-viewer .maegz files.
Everything runs on the local machine.

## 1.1 - 2026-12-10

This release is mostly a correction. Three claims in 1.0 did not survive
recomputation and are withdrawn below, with the reason each one failed. The
capability that replaces them is better evidenced than what it replaced.

Benchmarking referred to below was done against an unpublished structural and
docking dataset on a kinase with no experimental structure, held back pending
publication and not distributed here. It is named rather than omitted: it is
what forced all three withdrawals. The crystal-structure calibration is public
and fully reproducible from this repository. See "How this was validated" in
the README.

### Withdrawn

**Softened grids account for the physically impossible poses.** 1.0 led with a
table showing standard grids reaching 0.58-0.63 A of overlap and softened grids
reaching 1.73-1.78 A, and concluded that grid softening explained essentially
every impossible pose. Those figures came from a hydrogen-inclusive measure
that has since been corrected.

Re-measured on heavy atoms, with a softened and a standard run on the same
receptor conformation, the two give near-identical medians and more than 99.9%
of the softened run's poses fall below 0.80 A. Meanwhile standard-grid runs on
a different receptor conformation sit far worse. Softening shows up in the
tail of the distribution, not the centre, and it is not what distinguishes a
clean run from a bad one.

Grid detection is kept, with its justification corrected: softened and standard
scores remain non-comparable and must not be pooled into one ranking, which is
a scoring matter rather than a geometric one.

**MD-frame receptors inflate overlap by a uniform amount.** The variation is
frame-specific and much larger than any uniform offset. Within a single model,
some frames give contact geometry indistinguishable from a crystal receptor
while others shift the whole distribution by an order of magnitude. See the
receptor-quality section of the README.

**A contact-count threshold separates accepted from rejected compounds.** It
disappeared once compounds were matched to the exact receptor frame they had
been judged on. Earlier comparisons had mixed frames, which given the finding
above was enough to manufacture the effect.

### Added

- `src/crystal_reference.py` and `benchmark/crystal_reference.csv`. Six kinase
  crystal structures spanning five groups, each measured by taking its own
  co-crystallised ligand in its own experimental pose. The clash threshold is
  calibrated against these rather than against anyone's judgement. All six are
  public PDB entries, so the calibration can be rerun.
- `tests/` with that reference set as a regression test. Changing a radius, a
  cutoff or the hydrogen-bond exclusion fails it. With `--structures` it
  recomputes from the structure files rather than trusting the table.
- `src/receptor_quality.py`. Reports a run's overlap distribution and whether
  absolute verdicts can be read as calibrated. A per-run baseline was also
  tested as a replacement for the absolute threshold and did not beat it, so it
  is a diagnostic only.
- `src/pose_table.py`. One row per compound with pose quality, pocket contacts,
  score breakdown, ionization state and computed physicochemical properties.
  This is now the main output.
- Pose spread as mean pairwise Jaccard distance over contacted residues, rather
  than RMSD, so a symmetric ring flip is not counted as disagreement.
- mmCIF reading, so recent PDB entries with five-character ligand codes work.

### Changed

- The clash measure is heavy-atom only. Hydrogen-inclusive scoring flagged more
  than half of a test set, almost all of them hydrogen bonds counted as
  clashes. Receptor hydrogen positions are also largely a product of structure
  preparation rather than measurement.
- Physicochemical properties are computed with RDKit for every compound and the
  file's values are ignored. Glide does not calculate them, so their presence
  depends on how a library was prepared, and QikProp and Crippen clogP disagree
  by up to a log unit, so filling only the gaps would mix two scales in one
  column.
- Internal strain is reported but no longer rejects. It correlates with nothing
  tested and does not reproduce an MMFF strain calculation.
- Hinge features are disabled automatically on constrained runs, where
  `b_glide_conssat_*` is true on every pose and they carry no information.

### Still open

- No geometric definition for "projects outward" or "binds weird", the two most
  common expert rejection reasons. Three candidates tested, none usable yet.
- No threshold for poorly formed receptor conformations.
- The receptor-quality number separates conformations but has not been anchored
  to a physical interpretation, so it is not labelled good or bad.
- Covalent inhibitors are unhandled; a covalent bond is indistinguishable from a
  severe clash by this measure.

## 1.0

Initial release. Geometric triage with clash, strain and hinge-aromatic rules.
