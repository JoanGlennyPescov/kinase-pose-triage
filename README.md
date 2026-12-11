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

## Clash rule

A pose is rejected when a ligand and receptor heavy-atom pair sit more than 0.80 Å inside the sum of their Bondi radii. Nitrogen–oxygen pairs are excluded (those are hydrogen bonds, not clashes).

The threshold comes from six kinase crystal structures (0.98–2.00 Å resolution). Real co-crystallised poses sit between 0.06 and 0.37 Å. The structures and the test are in the repository.

## What it is not

It does not replace docking or molecular dynamics. It does not rank compounds with a single composite score. It surfaces the clashes and the key pocket contacts so you can decide which compounds are worth buying or taking into MD.

## Licence

MIT.
