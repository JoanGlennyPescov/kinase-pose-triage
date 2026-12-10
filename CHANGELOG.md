# Changelog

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
