"""Gradio UI for kinase pose triage with summary and Agent panel.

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
import matplotlib.pyplot as plt
from rdkit import Chem

from kinase_pose_triage.klifs_pocket import fetch_from_api, KlifsError
from kinase_pose_triage.pose_table import PocketResidues, build


def extract_receptor_residues(path: Path) -> list[int] | None:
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
    if path.suffix.lower() in {".sdf", ".sdfgz"}:
        return path
    tmp = Path(tempfile.mkstemp(suffix=".sdf")[1])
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


def _status(row) -> str:
    if row.get("worst_overlap") is not None and row["worst_overlap"] > 0.8:
        return "reject"
    if row.get("hinge_contact") is False:
        return "warn"
    return "pass"


def run_triage(pose_file, pdb_id: str, chain: str, protein_file, manual_hinge: str, manual_lys: str):
    if pose_file is None:
        return "Drop a pose-viewer file first.", None, None, None

    path = Path(pose_file.name if hasattr(pose_file, "name") else pose_file)
    pdb_id = (pdb_id or "").strip().lower()
    chain = (chain or "").strip().upper() or None

    pocket = None
    source = "manual / no KLIFS"

    # Try KLIFS if PDB ID given
    if pdb_id:
        try:
            mapping = fetch_from_api(pdb_id, chain)
            pocket = PocketResidues(
                hinge=tuple(mapping.residue_numbers("hinge")),
                gatekeeper=(mapping.residue_numbers("gatekeeper") or [None])[0],
                beta3_lysine=(mapping.residue_numbers("beta3_lysine") or [None])[0],
                dfg=tuple(mapping.residue_numbers("dfg")),
            )
            source = f"KLIFS {pdb_id.upper()}"
        except Exception as exc:
            return f"KLIFS lookup failed: {exc}", None, None, None

    # Manual override or fallback
    if pocket is None:
        try:
            hinge = tuple(int(x) for x in (manual_hinge or "").replace(",", " ").split() if x.strip())
            lys = int(manual_lys) if (manual_lys or "").strip() else None
            pocket = PocketResidues(
                hinge=hinge,
                gatekeeper=None,
                beta3_lysine=lys,
                dfg=(),
            )
            source = "manual residue numbers"
        except ValueError:
            pocket = PocketResidues(hinge=(), gatekeeper=None, beta3_lysine=None, dfg=())
            source = "no residue labels (clash + contacts only)"

    residues = extract_receptor_residues(path)
    if residues is None and protein_file is not None:
        # Try the protein file if provided
        prot_path = Path(protein_file.name if hasattr(protein_file, "name") else protein_file)
        residues = extract_receptor_residues(prot_path)

    if residues is None:
        return (
            f"Mapping source: {source}\n"
            "Could not extract receptor residue numbers from the pose file.\n"
            "Upload the protein file used for docking or use a .maegz pose file."
        ), None, None, None

    try:
        sdf_path = _to_sdf(path)
        rows = build(sdf_path, pocket, residues)
    except Exception as exc:
        return f"Triage failed: {exc}", None, None, None

    if not rows:
        return "No compounds found in the file.", None, None, None

    df = pd.DataFrame([r.__dict__ for r in rows])
    df["status"] = df.apply(_status, axis=1)

    n = len(df)
    n_pass = (df["status"] == "pass").sum()
    n_warn = (df["status"] == "warn").sum()
    n_reject = (df["status"] == "reject").sum()
    scores = df["docking_score"].dropna()
    score_txt = f"{scores.min():.1f} to {scores.max():.1f}" if len(scores) else "n/a"

    summary = (
        f"{n} compounds\n"
        f"Mapping: {source}\n"
        f"Hinge: {pocket.hinge or 'not set'} | β3-Lysine: {pocket.beta3_lysine or 'not set'}\n\n"
        f"Pass: {n_pass}   Warn: {n_warn}   Reject: {n_reject}\n"
        f"Docking score range: {score_txt}"
    )

    fig = None
    if len(scores) > 1:
        fig, ax = plt.subplots(figsize=(6, 2.5))
        ax.hist(scores, bins=min(20, len(scores)), color="#4a7c59", edgecolor="white")
        ax.set_xlabel("Docking score")
        ax.set_ylabel("Count")
        ax.set_title("Score distribution")
        plt.tight_layout()

    return summary, df, fig, df


def agent_reply(question: str, df: pd.DataFrame):
    if df is None or df.empty:
        return "Run triage first."
    q = (question or "").lower().strip()
    if not q:
        return "Ask a question about the compounds."

    if "beta" in q or "lys" in q or "lysine" in q:
        if "beta3_lys_contact" not in df.columns:
            return "β3-lysine contact was not computed (no residue number given)."
        hits = df[df["beta3_lys_contact"] == True]
        return f"{len(hits)} compounds contact the β3-lysine.\n" + hits[["compound_id", "docking_score"]].head(10).to_string(index=False)

    if "hinge" in q:
        if "hinge_contact" not in df.columns:
            return "Hinge contact was not computed (no residue numbers given)."
        hits = df[df["hinge_contact"] == True]
        return f"{len(hits)} compounds contact the hinge.\n" + hits[["compound_id", "docking_score"]].head(10).to_string(index=False)

    if "clash" in q or "reject" in q or "overlap" in q:
        hits = df[df["status"] == "reject"]
        return f"{len(hits)} compounds rejected for clash.\n" + hits[["compound_id", "worst_overlap", "docking_score"]].head(10).to_string(index=False)

    if "best" in q or "top" in q:
        top = df.nsmallest(5, "docking_score")
        return "Top 5 by docking score:\n" + top[["compound_id", "docking_score", "status"]].to_string(index=False)

    return (
        f"{len(df)} compounds in this run.\n"
        "Try: 'which compounds touch the beta3 lysine?', "
        "'show clashes', or 'top compounds'."
    )


def build_ui():
    with gr.Blocks(title="Kinase pose triage") as demo:
        gr.Markdown("# Kinase pose triage")
        gr.Markdown(
            "Drop a Glide pose-viewer file. Everything runs on this computer — no data leaves the machine.\n\n"
            "**PDB ID is optional.** If you docked against a homology model or Chimera structure, "
            "leave the PDB ID blank and either upload the protein file or type the key residue numbers."
        )

        state = gr.State()

        with gr.Row():
            with gr.Column(scale=1):
                pose_file = gr.File(label="Pose-viewer file (.maegz preferred)", file_types=[".sdf", ".sdfgz", ".maegz", ".mae"])
                protein_file = gr.File(label="Protein file used for docking (optional)", file_types=[".pdb", ".mae", ".maegz"])
                pdb_id = gr.Textbox(label="Receptor PDB ID (optional)", placeholder="e.g. 6F7B — leave blank for homology models")
                chain = gr.Textbox(label="Chain", value="A")
                manual_hinge = gr.Textbox(label="Hinge residues (optional, space or comma separated)", placeholder="e.g. 867 868 869")
                manual_lys = gr.Textbox(label="β3-Lysine residue number (optional)", placeholder="e.g. 821")
                run_btn = gr.Button("Run triage", variant="primary")

            with gr.Column(scale=2):
                summary = gr.Textbox(label="Summary", lines=7)
                plot = gr.Plot(label="Score distribution")
                table = gr.Dataframe(label="Compounds")

                gr.Markdown("### Agent")
                question = gr.Textbox(label="Ask about this run", placeholder="which compounds touch the β3 lysine?")
                ask_btn = gr.Button("Ask")
                answer = gr.Textbox(label="Answer", lines=8)

        run_btn.click(
            run_triage,
            inputs=[pose_file, pdb_id, chain, protein_file, manual_hinge, manual_lys],
            outputs=[summary, table, plot, state],
        )
        ask_btn.click(
            agent_reply,
            inputs=[question, state],
            outputs=answer,
        )

    return demo


if __name__ == "__main__":
    demo = build_ui()
    demo.launch()
