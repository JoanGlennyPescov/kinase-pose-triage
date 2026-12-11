# kinase-pose-triage

A local web interface that triages Schrödinger Glide kinase docking results.

Drop a pose-viewer `.maegz` file. The tool flags steric clashes, maps the important ATP-pocket residues (hinge, gatekeeper, β3-lysine, P-loop, DFG) using KLIFS, and shows which compounds make those contacts. Everything runs on your computer. No docking data leaves the machine.

## Run it

```bash
git clone https://github.com/JoanGlennyPescov/kinase-pose-triage.git
cd kinase-pose-triage
pip install -r requirements.txt
python -m kinase_pose_triage.app
```

Open the local URL that appears (usually `http://127.0.0.1:7860`).

1. Drop a Glide pose-viewer `.maegz` file.
2. Optionally enter a kinase name (e.g. `BUB1B`) or a PDB ID (e.g. `6F7B`).
3. Click **Run triage**.

The summary shows how many compounds passed, warned, or were rejected, the mapped residue numbers, and which compounds contact the key pocket residues. The table can be sorted. The agent box answers simple questions about the run ("which compounds touch the gatekeeper?").

## What it does

- Accepts only `.maegz` pose-viewer files (these contain the receptor residue numbers; plain SDF exports usually do not).
- Detects heavy-atom steric clashes against a threshold calibrated on crystal structures.
- Uses KLIFS to locate the conserved ATP-pocket positions and maps them onto your structure:
  - β3-lysine (KLIFS position 17)
  - Gatekeeper (position 45)
  - Hinge (positions 46–48)
  - P-loop (positions 4–9)
  - DFG (positions 81–83)
- For a PDB ID it uses the KLIFS structure mapping. For a kinase name (homology models, Chimera, MD frames) it extracts the sequence from the `.maegz` and aligns each KLIFS region separately.
- Shows a score distribution, a sortable compound table, and a simple agent that answers questions about contacts and clashes.

## Privacy

The interface is a local Gradio app. The docking file is read on the machine that is running the app. Nothing is uploaded to a server.

## How this was validated

Two sources of evidence, one public and one not.

**Public.** Six kinase crystal structures, included here with their measured values and wired into the test suite. This is what calibrates the clash threshold, and anyone can rerun it from the PDB entries.

**Private.** The rules were developed and stress-tested against an unpublished structural and docking dataset on a kinase with no experimental structure: roughly 1,900 docked poses across more than a dozen MD-derived receptor conformations, expert visual triage of the resulting poses, and a set of 200 ns molecular-dynamics trajectories. That work is held back pending publication and is not distributed here, nor is any compound, receptor or per-frame result from it.

Most of what this package gets right came from that second dataset, including the receptor-conformation finding and three claims it forced the removal of. The table in [What is actually validated](#what-is-actually-validated) marks every row by which source it rests on, so nothing here claims more reproducibility than it has.

None of that limits the tool. It takes a docking file and needs nothing from the dataset it was built against.

## What it is not

It does not rank compounds for you, and it does not emit a composite score. Nothing tested so far predicts molecular-dynamics stability, and collapsing the columns into one number would assert a weighting nobody has validated. You sort by what you care about.

## The clash rule

A pose is flagged when a ligand and receptor heavy-atom pair sit more than 0.80 A inside the sum of their Bondi radii. Nitrogen and oxygen pairs are excluded, because those are hydrogen bonds rather than clashes.

The threshold comes from crystal structures, not from judgement. Six kinases across five groups, each tested by taking its own co-crystallised ligand in its own experimentally determined pose:

| PDB | kinase | group | resolution | ligand heavy atoms | worst overlap |
| --- | --- | --- | --- | --- | --- |
| 9SIX | CK1d | CK1 | 1.23 A | 27 | 0.06 A |
| 6F7B | BUB1 | Other | 2.00 A | 39 | 0.12 A |
| 3PA3 | CHK1 | CAMK | 1.40 A | 26 | 0.14 A |
| 8A27 | EGFR | TK | 1.07 A | 48 | 0.17 A |
| 6Q4G | CDK2 | CMGC | 0.98 A | 20 | 0.37 A |
| 4KWP | CK2a1 | Other | 1.25 A | 21 | 0.37 A |

Real poses sit between 0.06 and 0.37 A, median 0.16, with no single atom pair above 0.40 A in any of them. It is not a resolution effect: the 2.00 A structure is cleaner than the 0.98 A one. It is not a size effect: the band holds from 20 to 48 heavy atoms.

Everything needed to reproduce this is in the repository. The structures themselves are public PDB entries:

```bash
python src/crystal_reference.py 6Q4G.pdb HJK --chain A
python -m pytest tests/ --structures /path/to/pdb_files
```

`tests/test_crystal_reference.py` is the regression test. Change a radius or a cutoff and it fails.

## Check your receptor before you read the verdicts

The largest influence on clash geometry is not the compound or the docking settings. It is which receptor conformation you docked into.

Benchmarking on an internal dataset of around 1,900 poses spanning more than a dozen MD-derived conformations of one kinase model found that frame-to-frame variation within that single model exceeded the gap between a crystal structure and a homology model. Some frames produced contact geometry indistinguishable from a crystal receptor; others shifted the whole distribution far enough that the crystal-calibrated threshold flagged most of the library. Ligand size and docking scores were comparable across frames, so neither explains it.

That dataset is unpublished and is not distributed here. The consequence for the tool is the part that matters:

- An absolute threshold is meaningful on a crystal structure or a close homology model.
- On an arbitrary MD snapshot it is not, because the whole distribution has moved. A threshold applied there describes the receptor as much as the poses.

`receptor_quality.assess` reports a run's overlap distribution and says whether absolute verdicts can be read as calibrated. It is a diagnostic, not a rejection rule: a per-run baseline was tested as a replacement for the absolute threshold and did not beat it.

One thing it does not yet tell you: which direction corresponds to a pocket that is too tight as against one that is too open. The number separates conformations cleanly and has not been anchored to a physical interpretation, so it is reported as a separator rather than labelled good or bad.

## Columns

**Pose** - whether to trust this docking result

`docking_score`, `worst_overlap`, `clash_ligand_atom`, `clash_residue`, `n_atoms_over_0_6`, `pose_spread`

**Pocket contacts** - what it touches

`hinge_contact`, `hinge_hbonds`, `hinge_nonpolar_pct`, `gatekeeper_contact`, `beta3_lys_contact`, `dfg_contact`, `contact_residues`, `n_contact_residues`

**Score breakdown** - where the docking score came from

`evdw`, `ecoul`, `ehbond`, `elipo`, `einternal`, `erotb`, `emodel`

Two compounds can score identically and be entirely different, one earning it from hydrogen bonds and the other from burying a lipophilic group. The breakdown says which.

**Ionization** - passed through from Epik when present

`epik_state_penalty`, `net_charge`, `tautomer_probability`

**Compound** - whether you want the molecule

`ligand_efficiency`, `heavy_atoms`, `MW`, `clogP`, `TPSA`, `HBD`, `HBA`, `rotatable_bonds`

### Properties are computed, never read from the file

Glide does not calculate them. They are inherited from library preparation, so whether they are present depends entirely on how a library was prepared: in one benchmark set they were present in some runs and wholly absent in others, for that reason alone. Worse, QikProp clogP and RDKit Crippen clogP disagree by up to a full log unit, so filling only the gaps would leave one column holding two scales.

So all of them are computed here with RDKit for every compound and the file's values are ignored. Epik fields cannot be recomputed without Epik, so those are passed through when present and left empty when not.

### Pose spread

Mean pairwise Jaccard distance between the sets of residues each of a compound's poses contacts. 0 means every pose makes the same contacts; 1 means they share none.

RMSD across poses is the obvious measure and the wrong one, because it counts a symmetric ring flip as disagreement when the contacts are identical. Comparing contacts instead lets chemically equivalent orientations score as agreeing.

## Hinge chemistry

Across the reference set, the ligand atoms touching the hinge are mostly nonpolar, median 75%, with one to three polar atoms making the actual hydrogen bonds:

| kinase | hinge contact atoms | nonpolar |
| --- | --- | --- |
| CDK2 | 6 | 50% |
| CK1d | 3 | 67% |
| CHK1 | 8 | 75% |
| BUB1 | 5 | 80% |
| CK2a1 | 2 | 100% |
| EGFR | 0 | n/a |

Unconstrained docking can place a polar group at the hinge where the real compound places a ring, and score it well. A pose presenting only polar atoms there is outside everything in this set.

EGFR is the useful exception: zero hinge contact, because 8A27 is a back-pocket binder. So absence of a hinge contact is reported as a binding mode, never treated as a failure.

On a run docked with a hinge hydrogen-bond constraint, `b_glide_conssat_*` is true on essentially every pose and hinge features carry no information. The tool detects this and says so rather than reporting a meaningless number.

## What is actually validated

| claim | evidence | status |
| --- | --- | --- |
| Clash rule does not reject real poses | 6 crystal structures, 5 kinase groups, 0.98-2.00 A, included here | holds, reproducible |
| Receptor conformation dominates clash geometry | internal benchmark, ~1,900 poses over a dozen conformations, not distributed | holds |
| Agreement with expert visual triage | internal, small matched set | suggestive, n is small |
| `ehbond` separates expert keeps from rejects | internal, same small set | weak, see below |
| Ligand efficiency ranks compounds usefully | internal; expert rejections ranked among the best by LE | does not hold |
| Any measure predicts MD stability | internal, single-figure number of 200 ns trajectories, scored blind | unsupported |

The `ehbond` result is the best single-column separation found so far and it still should not be a hard-coded default sort. It is a component of `docking_score` rather than independent of it, and every run it was tested on used a hinge constraint, so it was measuring the bonds beyond the forced one.

"Unsupported" on the last row is deliberate and is not the same as disproven. A handful of trajectories cannot distinguish no signal from a signal too weak to see.

Only the crystal-structure row is reproducible from this repository. The rows marked internal record measurements made against the private dataset described in [How this was validated](#how-this-was-validated): they are what has been measured, not what you can rerun here. They are listed rather than omitted because a claim with its evidence named and withheld is more useful than a claim with no evidence mentioned at all, and because two of them are negative results that a user should know about before trusting a column.

## Known gaps

- The most common expert rejection reasons, "projects outward" and "binds weird", are not measured. Three candidate definitions were tested; one was circular, one saturates because almost every atom in a buried ATP site has a neighbour, and the third is a lead rather than a result.
- No absolute threshold for poorly formed receptor conformations.
- Nothing is tested outside the kinase fold.
- Covalent inhibitors are not handled. A covalent bond to a cysteine is about 1.8 A, which this measure cannot distinguish from a severe clash.

## Install

```bash
pip install -r requirements.txt
python -m pytest tests/
```

## Licence

MIT.
