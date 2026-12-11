"""Gradio UI for kinase pose triage with automatic KLIFS mapping.

Run with:
    python -m kinase_pose_triage.app
"""

from __future__ import annotations

import gzip
import json
import os
import re
import tempfile
from pathlib import Path
from urllib.request import Request, urlopen

import gradio as gr
import pandas as pd
import matplotlib.pyplot as plt
from rdkit import Chem

from kinase_pose_triage.klifs_pocket import fetch_from_api, KlifsError
from kinase_pose_triage.pose_table import PocketResidues, build

KLIFS_API = "https://klifs.net/api_v2"

THREE_TO_ONE = {
    "ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C",
    "GLN": "Q", "GLU": "E", "GLY": "G", "HIS": "H", "ILE": "I",
    "LEU": "L", "LYS": "K", "MET": "M", "PHE": "F", "PRO": "P",
    "SER": "S", "THR": "T", "TRP": "W", "TYR": "Y", "VAL": "V",
    "HIE": "H", "HID": "H", "HIP": "H", "ASH": "D", "GLH": "E",
    "LYN": "K", "CYX": "C", "CYM": "C", "ARN": "R", "MSE": "M",
}

# KLIFS standard positions (1-based in the 85-residue pocket)
# 4-9 P-loop, 17 β3-lysine, 45 gatekeeper, 46-48 hinge, 81-83 DFG
KLIFS_P_LOOP = (4, 5, 6, 7, 8, 9)
KLIFS_BETA3_LYS = 17
KLIFS_GATEKEEPER = 45
KLIFS_HINGE = (46, 47, 48)
KLIFS_DFG = (81, 82, 83)


def get_available_chains(identifier: str) -> str:
    identifier = (identifier or "").strip()
    if not identifier:
        return "Enter a PDB ID or kinase name first."
    if len(identifier) == 4 and identifier.isalnum():
        pdb_id = identifier.lower()
        try:
            req = Request(
                f"{KLIFS_API}/structures_pdb_list?pdb-codes={pdb_id}",
                headers={"Accept": "application/json"},
            )
            with urlopen(req, timeout=15) as r:
                structures = json.loads(r.read().decode())
        except Exception as exc:
            return f"Could not reach KLIFS: {exc}"

        if not structures:
            return f"KLIFS has no structures for {pdb_id.upper()}."

        chains = sorted({str(s.get("chain", "")).upper() for s in structures if s.get("chain")})
        if not chains:
            return f"{pdb_id.upper()}: no chain information available."
        return f"Available chains for {pdb_id.upper()}: {', '.join(chains)}"
    return "Chain lookup is only available for PDB IDs."


def extract_sequence(path: Path) -> tuple[str, list[int]] | None:
    """Return (sequence, residue_numbers) from the first CT in a .maegz.

    Maestro atom lines start with the atom index, then the declared columns.
    Residue number is parts[5], the one-letter residue code is parts[6].
    """
    try:
        with gzip.open(path, "rt", errors="replace") as f:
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
    names = []
    seen = set()
    for ln in lines[data_start:]:
        parts = ln.split()
        if len(parts) < 7:
            continue
        try:
            resnum = int(parts[5])
            one = parts[6].strip().upper()
        except (ValueError, IndexError):
            continue
        if resnum not in seen and one:
            seen.add(resnum)
            residues.append(resnum)
            names.append(THREE_TO_ONE.get(one, one) if len(one) == 3 else one)

    if not residues:
        return None
    return "".join(names), residues


def get_klifs_pocket(kinase_name: str) -> str | None:
    name = kinase_name.strip().upper()
    try:
        req = Request(f"{KLIFS_API}/kinase_names", headers={"Accept": "application/json"})
        with urlopen(req, timeout=20) as r:
            kinases = json.loads(r.read().decode())
    except Exception:
        return None

    matches = [
        k for k in kinases
        if name in str(k.get("name", "")).upper() or name in str(k.get("gene_name", "")).upper()
    ]
    if not matches:
        return None
    human = [k for k in matches if str(k.get("species", "")).lower() == "human"]
    chosen = human[0] if human else matches[0]

    try:
        req2 = Request(
            f"{KLIFS_API}/kinase_information?kinase_ID={chosen['kinase_ID']}",
            headers={"Accept": "application/json"},
        )
        with urlopen(req2, timeout=15) as r:
            info = json.loads(r.read().decode())
        pocket = info[0].get("pocket", "") if info else ""
        return pocket if len(pocket) == 85 else None
    except Exception:
        return None


def align_pocket(sequence: str, pocket: str) -> list[int | None]:
    """Fit-align the full 85-position KLIFS pocket to the structure sequence.

    The pocket must be consumed end-to-end (including poorly matching tails such
    as DLG or DFS). Only the ends of the structure sequence are free. Gaps in
    the pocket are the KLIFS character ``_``.

    Returns a list of length 85: sequence index for each KLIFS position, or
    None for gap positions.
    """
    n, m = len(sequence), len(pocket)
    if n == 0 or m != 85:
        return [None] * 85

    MATCH, MISMATCH, GAP = 2, -1, -2
    # No zero floor: the alignment cannot reset and abandon the tail.
    H = [[0] * (m + 1) for _ in range(n + 1)]
    for j in range(1, m + 1):
        H[0][j] = H[0][j - 1] + GAP

    for i in range(1, n + 1):
        for j in range(1, m + 1):
            if pocket[j - 1] == "_":
                H[i][j] = H[i][j - 1]  # free gap in the pocket
            else:
                diag = H[i - 1][j - 1] + (MATCH if sequence[i - 1] == pocket[j - 1] else MISMATCH)
                H[i][j] = max(diag, H[i - 1][j] + GAP, H[i][j - 1] + GAP)

    # Traceback from the end of the pocket (j = 85), choosing the best row.
    best_i = max(range(n + 1), key=lambda i: H[i][m])
    mapping: list[int | None] = [None] * 85
    i, j = best_i, m
    while j > 0:
        if pocket[j - 1] == "_":
            j -= 1
            continue
        if i > 0 and H[i][j] == H[i - 1][j - 1] + (MATCH if sequence[i - 1] == pocket[j - 1] else MISMATCH):
            mapping[j - 1] = i - 1
            i -= 1
            j -= 1
        elif i > 0 and H[i][j] == H[i - 1][j] + GAP:
            i -= 1
        else:
            j -= 1
    return mapping


def map_landmarks(sequence: str, resnums: list[int], pocket: str) -> PocketResidues:
    """Map KLIFS positions onto the structure by fit-aligning the full pocket."""
    mapping = align_pocket(sequence, pocket)

    def res_at(klifs_1based: int) -> int | None:
        idx = mapping[klifs_1based - 1]
        if idx is None or idx >= len(resnums):
            return None
        return resnums[idx]

    def res_list(positions: tuple[int, ...]) -> tuple[int, ...]:
        out = []
        for p in positions:
            r = res_at(p)
            if r is not None:
                out.append(r)
        return tuple(out)

    # Sanity check: mapped residue numbers must be non-decreasing.
    mapped = [resnums[idx] for idx in mapping if idx is not None]
    if mapped and any(mapped[i] > mapped[i + 1] for i in range(len(mapped) - 1)):
        # Alignment produced out-of-order residues; return empty rather than nonsense.
        return PocketResidues()

    return PocketResidues(
        hinge=res_list(KLIFS_HINGE),
        gatekeeper=res_at(KLIFS_GATEKEEPER),
        beta3_lysine=res_at(KLIFS_BETA3_LYS),
        dfg=res_list(KLIFS_DFG),
        p_loop=res_list(KLIFS_P_LOOP),
    )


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
    """Convert .maegz to SDF, aggressively skipping any molecule that causes errors."""
    tmp = Path(tempfile.mkstemp(suffix=".sdf")[1])
    mae_path = Path(tempfile.mkstemp(suffix=".mae")[1])
    try:
        with gzip.open(path, "rb") as f_in, open(mae_path, "wb") as f_out:
            f_out.write(f_in.read())
    except Exception as e:
        raise RuntimeError(f"Could not decompress .maegz: {e}")

    try:
        suppl = Chem.MaeMolSupplier(str(mae_path), sanitize=False, removeHs=False)
    except Exception as e:
        raise RuntimeError(f"Could not open Maestro file: {e}")

    writer = Chem.SDWriter(str(tmp))
    written = 0
    skipped = 0
    # RDKit raises "bad stereo bond" from the supplier itself, before the
    # molecule is returned. A normal for-loop lets that kill the whole file.
    # A few poses in a Glide export do this. Skip them and keep going.
    devnull = os.open(os.devnull, os.O_WRONLY)
    saved_err = os.dup(2)
    os.dup2(devnull, 2)
    try:
        it = iter(suppl)
        stalled = 0
        while True:
            try:
                mol = next(it)
                stalled = 0
            except StopIteration:
                break
            except Exception:
                skipped += 1
                stalled += 1
                if stalled > 25:
                    break
                continue
            if mol is None:
                continue
            try:
                for atom in mol.GetAtoms():
                    atom.SetChiralTag(Chem.ChiralType.CHI_UNSPECIFIED)
                for bond in mol.GetBonds():
                    bond.SetStereo(Chem.BondStereo.STEREONONE)
                writer.write(mol)
                written += 1
            except Exception:
                skipped += 1
                continue
    finally:
        os.dup2(saved_err, 2)
        os.close(saved_err)
        os.close(devnull)
        writer.close()
    if written == 0:
        raise RuntimeError("No molecules could be written from the Maestro file")
    return tmp


def _status(row) -> str:
    if row.get("worst_overlap") is not None and row["worst_overlap"] > 0.8:
        return "reject"
    if row.get("hinge_contact") is False:
        return "warn"
    return "pass"


def run_triage(pose_file, identifier: str, chain: str):
    if pose_file is None:
        return "Drop a .maegz pose-viewer file first.", None, None, None

    path = Path(pose_file.name if hasattr(pose_file, "name") else pose_file)
    if not path.name.endswith(".maegz"):
        return "Only .maegz files are accepted.", None, None, None

    identifier = (identifier or "").strip()
    chain = (chain or "").strip().upper() or None

    pocket = None
    source = "none"

    is_pdb = len(identifier) == 4 and identifier.isalnum()

    if is_pdb:
        pdb_id = identifier.lower()
        try:
            mapping = fetch_from_api(pdb_id, chain)
            hinge = mapping.residue_numbers("hinge")
            gk = (mapping.residue_numbers("gatekeeper") or [None])[0]
            p_loop = ()
            if gk:
                p_loop = tuple(range(gk - 15, gk - 9)) if gk > 20 else ()
            pocket = PocketResidues(
                hinge=tuple(hinge),
                gatekeeper=gk,
                beta3_lysine=(mapping.residue_numbers("beta3_lysine") or [None])[0],
                dfg=tuple(mapping.residue_numbers("dfg")),
                p_loop=p_loop,
            )
            source = f"KLIFS PDB {pdb_id.upper()} chain {chain or 'auto'}"
        except Exception as exc:
            return f"KLIFS PDB lookup failed: {exc}", None, None, None
    elif identifier:
        seq_data = extract_sequence(path)
        klifs_pocket = get_klifs_pocket(identifier)
        if seq_data and klifs_pocket:
            sequence, resnums = seq_data
            pocket = map_landmarks(sequence, resnums, klifs_pocket)
            source = f"KLIFS kinase {identifier.upper()} (fit-aligned)"
        else:
            source = "kinase name given but mapping failed"

    if pocket is None:
        pocket = PocketResidues()
        source = "no KLIFS mapping"

    residues = extract_receptor_residues(path)
    if residues is None:
        return "Could not extract receptor residue numbers from the .maegz file.", None, None, None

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

    lines = [
        f"{n} compounds were analyzed from this Glide docking file.",
        f"Mapping: {source}",
        f"Hinge: {pocket.hinge or 'not found'}",
        f"Gatekeeper: {pocket.gatekeeper or 'not found'}",
        f"β3-Lysine: {pocket.beta3_lysine or 'not found'}",
        f"P-loop: {pocket.p_loop or 'not found'}",
        f"DFG: {pocket.dfg or 'not found'}",
        "",
        "Results:",
        f"  Pass: {n_pass}  (no serious clashes and contact the hinge)",
        f"  Warn: {n_warn}  (no serious clashes but do not contact the hinge)",
        f"  Reject: {n_reject}  (serious steric clash with the protein)",
        "",
        f"Docking score range: {score_txt}",
    ]

    contact_cols = ["hinge_contact", "gatekeeper_contact", "beta3_lys_contact", "p_loop_contact"]
    if any(c in df.columns for c in contact_cols):
        lines.append("")
        lines.append("Compounds contacting important residues (number of residues contacted):")
        mask = False
        for col in contact_cols:
            if col in df.columns:
                mask = mask | (df[col] == True)
        key_contacts = df[mask] if isinstance(mask, pd.Series) else df.iloc[0:0]
        if not key_contacts.empty:
            for _, row in key_contacts.head(8).iterrows():
                parts = []
                if row.get("hinge_contact"):
                    n_hinge = row.get("hinge_n_residues") or 0
                    parts.append(f"hinge ({n_hinge})")
                if row.get("gatekeeper_contact"):
                    parts.append("gatekeeper (1)")
                if row.get("beta3_lys_contact"):
                    parts.append("β3-lysine (1)")
                if row.get("p_loop_contact"):
                    n_ploop = row.get("p_loop_n_residues") or 0
                    parts.append(f"P-loop ({n_ploop})")
                if parts:
                    lines.append(f"  {row['compound_id']}: {', '.join(parts)} (score {row['docking_score']:.1f})")
        else:
            lines.append("  None of the compounds contact the hinge, gatekeeper, β3-lysine, or P-loop.")

    summary = "\n".join(lines)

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
            return "β3-lysine contact was not computed."
        hits = df[df["beta3_lys_contact"] == True]
        return f"{len(hits)} compounds contact the β3-lysine.\n" + hits[["compound_id", "docking_score"]].head(10).to_string(index=False)

    if "hinge" in q:
        if "hinge_contact" not in df.columns:
            return "Hinge contact was not computed."
        hits = df[df["hinge_contact"] == True]
        cols = ["compound_id", "docking_score", "hinge_n_residues"]
        return f"{len(hits)} compounds contact the hinge.\n" + hits[cols].head(10).to_string(index=False)

    if "gate" in q or "gatekeeper" in q:
        if "gatekeeper_contact" not in df.columns:
            return "Gatekeeper contact was not computed."
        hits = df[df["gatekeeper_contact"] == True]
        return f"{len(hits)} compounds contact the gatekeeper.\n" + hits[["compound_id", "docking_score"]].head(10).to_string(index=False)

    if "p-loop" in q or "ploop" in q or "p loop" in q:
        if "p_loop_contact" not in df.columns:
            return "P-loop contact was not computed."
        hits = df[df["p_loop_contact"] == True]
        cols = ["compound_id", "docking_score", "p_loop_n_residues"]
        return f"{len(hits)} compounds contact the P-loop.\n" + hits[cols].head(10).to_string(index=False)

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
            "Drop a Glide pose-viewer .maegz file and enter a kinase name or PDB ID.\n"
            "The tool will map KLIFS positions (hinge, gatekeeper, β3-lysine, P-loop) onto your structure.\n"
            "Everything runs on this computer. No data leaves the machine."
        )

        state = gr.State()

        with gr.Row():
            with gr.Column(scale=1):
                pose_file = gr.File(label="Pose-viewer file (.maegz only)", file_types=[".maegz"])
                identifier = gr.Textbox(
                    label="Kinase name or PDB ID",
                    placeholder="e.g. 6F7B or BUB1B",
                )
                check_chains_btn = gr.Button("Show available chains")
                chain_info = gr.Textbox(label="Available chains", lines=2)
                chain = gr.Textbox(label="Chain", value="A", placeholder="Type the chain you want")
                run_btn = gr.Button("Run triage", variant="primary")

            with gr.Column(scale=2):
                summary = gr.Textbox(label="Summary", lines=16)
                plot = gr.Plot(label="Score distribution")
                table = gr.Dataframe(label="Compounds")

                gr.Markdown("### Agent")
                question = gr.Textbox(label="Ask about this run", placeholder="which compounds touch the gatekeeper?")
                ask_btn = gr.Button("Ask")
                answer = gr.Textbox(label="Answer", lines=8)

        check_chains_btn.click(get_available_chains, inputs=identifier, outputs=chain_info)
        run_btn.click(
            run_triage,
            inputs=[pose_file, identifier, chain],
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
