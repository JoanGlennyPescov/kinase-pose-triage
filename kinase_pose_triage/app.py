"""Minimal Gradio UI for kinase pose triage with automatic KLIFS residue lookup.

Run with:
    python -m kinase_pose_triage.app
"""

from __future__ import annotations

import gradio as gr

from kinase_pose_triage.klifs_pocket import fetch_from_api, KlifsError
from kinase_pose_triage.pose_table import PocketResidues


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
    """Run the existing triage using KLIFS-derived residues."""
    if pose_file is None:
        return "Drop a pose-viewer file first.", None
    pdb_id = (pdb_id or "").strip().lower()
    chain = (chain or "").strip().upper() or None
    if not pdb_id:
        return "PDB ID is required so KLIFS can identify the residues.", None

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

    summary = (
        f"KLIFS mapping obtained for {pdb_id.upper()} chain {chain or 'auto'}.\n"
        f"Hinge: {pocket.hinge}\n"
        f"β3-Lysine: {pocket.beta3_lysine}\n"
        f"Gatekeeper: {pocket.gatekeeper}\n"
        f"DFG: {pocket.dfg}\n\n"
        "Note: full triage still needs the receptor residue-number list "
        "(one number per heavy atom). That extraction from the pose-viewer "
        "file is the next piece to wire."
    )
    return summary, None


def build_ui():
    with gr.Blocks(title="Kinase pose triage") as demo:
        gr.Markdown("# Kinase pose triage")
        gr.Markdown(
            "Drop a Glide pose-viewer file. Residue numbers for the hinge, "
            "β3-lysine and gatekeeper are looked up from KLIFS."
        )

        with gr.Row():
            with gr.Column(scale=1):
                pose_file = gr.File(
                    label="Pose-viewer file (.sdf / .sdfgz / .maegz)",
                    file_types=[".sdf", ".sdfgz", ".maegz", ".mae"],
                )
                pdb_id = gr.Textbox(label="Receptor PDB ID", placeholder="e.g. 2A4L")
                chain = gr.Textbox(label="Chain", placeholder="A", value="A")
                lookup_btn = gr.Button("Look up KLIFS residues")
                run_btn = gr.Button("Run triage", variant="primary")

            with gr.Column(scale=2):
                status = gr.Textbox(label="Status / KLIFS mapping", lines=12)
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
