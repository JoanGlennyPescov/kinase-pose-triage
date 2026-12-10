"""Minimal Gradio UI for kinase pose triage with automatic KLIFS residue lookup.

Run with:
    python -m kinase_pose_triage.app
"""

from __future__ import annotations

import gzip
import re
import tempfile
from pathlib import Path

import gradio as gr
import pandas as pd
from rdkit import Chem

from kinase_pose_triage.klifs_pocket import fetch_from_api, KlifsError
from kinase_pose_triage.pose_table import PocketResidues, build


def extract_receptor_residues(path: Path) -> list[int] | None:
    """Pull one residue number per heavy atom from a Maestro .maegz receptor."""
    opener = gzip.open if path.suffix == ".gz" or path.name.endswith(".maegz") else open
    try:
        with opener(path, "rt", errors="replace") as f:
            text = f.read()
    except Exception:
        return None

    m = re.search(r"m_atom\[\d+\] \{([^}]+)\}", text)
    if not m:
        return None
    block = m.group(1)
    lines = [ln.strip() for ln in block.splitlines() if ln.strip() and not ln.strip().startswith("#")]
    data_start = None
    for i, ln in enumerate(lines):
        if ln == ":::":
            data_start = i + 1
            break
    if data_start is None:
        return None

    residues = []
    for ln in lines[data_start:]:
        parts = ln.split()
        if len(parts) > 5:
            try:
                residues.append(int(parts[5]))
            except ValueError:
                continue
    return residues or None


def _to_sdf(path: Path) -> Path:
    """Convert a .maegz/.mae to a temporary SDF so the existing triage can read it."""
    if path.suffix.lower() in {".sdf", ".sdfgz"}:
        return path
    tmp = Path(tempfile.mkstemp(suffix=".sdf")[1])
    # Decompress if needed
    mae_path = path
    if path.name.endswith(".maegz") or path.suffix == ".gz":
        mae_path = Path(tempfile.mkstemp(suffix=".mae")[1])
        with gzip.open(path, "rb") as f_in, open(mae_path, "wb") as f_out:
            f_out.write(f_in.read())
    suppl = Chem.MaeMolSupplier(str(mae_path))
    writer = Chem.SDWriter(str(tmp))
    for mol in suppl:
        if mol is not None:
            writer.write(mol)
    writer.close()
    return tmp


def lookup_klifs(pdb_id: str, chain: str) -> str:
    """Fetch KLIFS mapping and return a readable summary."""
    pdb_id = (pdb_id or "").strip().lower()
    chain = (chain or "").strip().upper() or None
    if not pdb_id:
        return "Enter a PDB ID first."
    try:
        mapping = fetch_from_api(pdb_id, chain)
    except KlifsError as exc:
        return f"KLIFS error: {exc}"
    except Exception as exc:
        return f"Failed: {exc}"

    hinge = mapping.residue_numbers("hinge")
    lys = mapping.residue_numbers("beta3_lysine")
    gk = mapping.residue_numbers("gatekeeper")
    dfg = mapping.residue_numbers("dfg")

    lines = [
        mapping.describe(),
        "",
        f"Hinge residues: {', '.join(map(str, hinge)) or 'none'}",
        f"β3-Lysine: {lys[0] if lys else 'none'}",
        f"Gatekeeper: {gk[0] if gk else 'none'}",
        f"DFG: {', '.join(map(str, dfg)) or 'none'}",
    ]
    return "\n".join(lines)


def run_triage(pose_file, pdb_id: str, chain: str):
    """Run triage using KLIFS residues + receptor extracted from the pose file."""
    if pose_file is None:
        return "Drop a pose-viewer file first.", None
    pdb_id = (pdb_id or "").strip().lower()
    chain = (chain or "").strip().upper() or None
    if not pdb_id:
        return "PDB ID is required so KLIFS can identify the residues.", None

    path = Path(pose_file.name if hasattr(pose_file, "name") else pose_file)

    try:
        mapping = fetch_from_api(pdb_id, chain)
    except Exception as exc:
        return f"KLIFS lookup failed: {exc}", None

    pocket = PocketResidues(
        hinge=tuple(mapping.residue_numbers("hinge")),
        gatekeeper=(mapping.residue_numbers("gatekeeper") or [None])[0],
        beta3_lysine=(mapping.residue_numbers("beta3_lysine") or [None])[0],
        dfg=tuple(mapping.residue_numbers("dfg")),
    )

    residues = extract_receptor_residues(path)
    if residues is None:
        return (
            f"KLIFS mapping obtained (hinge={pocket.hinge}, "
            f"β3-Lys={pocket.beta3_lysine}, GK={pocket.gatekeeper}).\n"
            "Could not extract receptor residue numbers from this file format."
        ), None

    try:
        sdf_path = _to_sdf(path)
        rows = build(sdf_path, pocket, residues)
    except Exception as exc:
        return f"Triage failed: {exc}", None

    if not rows:
        return "No compounds found in the file.", None

    df = pd.DataFrame([r.__dict__ for r in rows])
    summary = (
        f"{len(rows)} compounds triaged for {pdb_id.upper()} chain {chain or 'auto'}.\n"
        f"Hinge: {pocket.hinge} | β3-Lysine: {pocket.beta3_lysine} | "
        f"Gatekeeper: {pocket.gatekeeper}"
    )
    return summary, df


def build_ui():
    with gr.Blocks(title="Kinase pose triage") as demo:
        gr.Markdown("# Kinase pose triage")
        gr.Markdown(
            "Drop a Glide pose-viewer file (.maegz preferred). "
            "Residue numbers for the hinge, β3-lysine and gatekeeper are looked up from KLIFS."
        )

        with gr.Row():
            with gr.Column(scale=1):
                pose_file = gr.File(
                    label="Pose-viewer file (.sdf / .sdfgz / .maegz)",
                    file_types=[".sdf", ".sdfgz", ".maegz", ".mae"],
                )
                pdb_id = gr.Textbox(label="Receptor PDB ID", placeholder="e.g. 6F7B")
                chain = gr.Textbox(label="Chain", placeholder="A", value="A")
                lookup_btn = gr.Button("Look up KLIFS residues")
                run_btn = gr.Button("Run triage", variant="primary")

            with gr.Column(scale=2):
                status = gr.Textbox(label="Status", lines=8)
                table = gr.Dataframe(label="Compound table")

        lookup_btn.click(
            lookup_klifs,
            inputs=[pdb_id, chain],
            outputs=status,
        )
        run_btn.click(
            run_triage,
            inputs=[pose_file, pdb_id, chain],
            outputs=[status, table],
        )

    return demo


if __name__ == "__main__":
    demo = build_ui()
    demo.launch()
