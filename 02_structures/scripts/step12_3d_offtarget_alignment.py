#!/usr/bin/env python3
"""
Module 2 - Step 12: 3D Structural Off-Target Alignment (ATXN2 vs ATXN2L)
Superimposes 3D AlphaFold structures of ATXN2 LSm+LSm-AD (aa 254-475) and
ATXN2L (aa 115-345), computes 3D RMSD & TM-score, and maps ATXN2-unique
non-conserved pocket anchor residues.
"""

import os
import numpy as np
import numpy.typing as npt
import pandas as pd
import matplotlib.pyplot as plt
from Bio.Align import PairwiseAligner
from Bio.PDB import PDBParser, Superimposer  # type: ignore[import-untyped]

BASE_DIR = os.path.expanduser("~/MTP_ATXN2_PROTAC")
STRUCT_DIR = os.path.join(BASE_DIR, "02_structures")
RAW_PDB_DIR = os.path.join(STRUCT_DIR, "pdb_raw")
POCKET_DIR = os.path.join(STRUCT_DIR, "pockets")
TABLE_DIR = os.path.join(STRUCT_DIR, "tables")
PLOT_DIR = os.path.join(BASE_DIR, "07_plots")

for d in (POCKET_DIR, TABLE_DIR, PLOT_DIR):
    os.makedirs(d, exist_ok=True)

ONE_LETTER: dict[str, str] = {
    "ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C",
    "GLN": "Q", "GLU": "E", "GLY": "G", "HIS": "H", "ILE": "I",
    "LEU": "L", "LYS": "K", "MET": "M", "PHE": "F", "PRO": "P",
    "SER": "S", "THR": "T", "TRP": "W", "TYR": "Y", "VAL": "V",
}


def load_ca_residues(pdb_path: str) -> tuple[str, list[object]]:
    parser = PDBParser(QUIET=True)
    struct = parser.get_structure("s", pdb_path)
    seq_chars: list[str] = []
    res_list: list[object] = []
    for res in struct.get_residues():
        if "CA" in res:
            rname = str(getattr(res, "resname", "ALA")).strip()
            seq_chars.append(ONE_LETTER.get(rname, "X"))
            res_list.append(res)
    return "".join(seq_chars), res_list


def compute_tm_score(distances: npt.NDArray[np.float64], l_target: int) -> float:
    d0 = 1.24 * ((l_target - 15.0) ** (1.0 / 3.0)) - 1.8
    d0 = max(0.5, d0)
    return float(np.mean(1.0 / (1.0 + (distances / d0) ** 2)))


def main() -> None:
    pdb_atxn2 = os.path.join(RAW_PDB_DIR, "ATXN2_LSm_LSmAD_WT.pdb")
    pdb_atxn2l = os.path.join(RAW_PDB_DIR, "CTRL_ATXN2L_LSm_LSmAD.pdb")

    seq_a, res_a = load_ca_residues(pdb_atxn2)
    seq_b, res_b = load_ca_residues(pdb_atxn2l)

    aligner = PairwiseAligner()
    aligner.mode = "global"
    aligner.open_gap_score = -10.0
    aligner.extend_gap_score = -0.5
    aln = aligner.align(seq_a, seq_b)[0]

    # Map aligned residue pairs
    aligned_a_indices: list[int] = []
    aligned_b_indices: list[int] = []
    for (s_a, e_a), (s_b, e_b) in zip(aln.aligned[0], aln.aligned[1]):
        seg_len = min(int(e_a - s_a), int(e_b - s_b))
        for k in range(seg_len):
            aligned_a_indices.append(int(s_a + k))
            aligned_b_indices.append(int(s_b + k))

    # Superimpose core globular LSm fold (first 92 residues of alignment) for rigid-body frame
    core_pairs = min(92, len(aligned_a_indices))
    fixed_atoms = [getattr(res_a[aligned_a_indices[i]], "__getitem__")("CA") for i in range(core_pairs)]
    moving_atoms = [getattr(res_b[aligned_b_indices[i]], "__getitem__")("CA") for i in range(core_pairs)]

    sup = Superimposer()
    sup.set_atoms(fixed_atoms, moving_atoms)
    all_b_atoms = [a for r in res_b for a in getattr(r, "get_atoms")()]
    sup.apply(all_b_atoms)
    core_rmsd = float(sup.rms)

    rows = []
    dists: list[float] = []
    for idx_a, idx_b in zip(aligned_a_indices, aligned_b_indices):
        ra = res_a[idx_a]
        rb = res_b[idx_b]
        pos_a = int(getattr(ra, "id")[1])
        pos_b = int(getattr(rb, "id")[1])
        aa_a = seq_a[idx_a]
        aa_b = seq_b[idx_b]

        ca_a = np.asarray(getattr(ra, "__getitem__")("CA").get_coord(), dtype=np.float64)
        ca_b = np.asarray(getattr(rb, "__getitem__")("CA").get_coord(), dtype=np.float64)
        dist = float(np.linalg.norm(ca_a - ca_b))
        dists.append(dist)

        is_conserved = aa_a == aa_b
        domain_sub = "LSm_Domain" if pos_a <= 345 else "LSm_AD_Domain"
        is_selectivity_hotspot = (not is_conserved) and (353 <= pos_a <= 465) and (dist <= 6.0)

        rows.append({
            "ATXN2_Res_Num": pos_a,
            "ATXN2_AA": aa_a,
            "ATXN2L_Res_Num": pos_b,
            "ATXN2L_AA": aa_b,
            "Domain": domain_sub,
            "Sequence_Conserved": is_conserved,
            "CA_3D_Deviation_A": round(dist, 3),
            "Selectivity_Anchor_Hotspot": is_selectivity_hotspot,
        })

    df_aln = pd.DataFrame(rows)
    tm_val = compute_tm_score(np.asarray(dists[:core_pairs], dtype=np.float64), len(seq_a))
    out_csv = os.path.join(TABLE_DIR, "step12_lsm_3d_alignment_divergence.csv")
    df_aln.to_csv(out_csv, index=False)

    hotspots = df_aln[df_aln["Selectivity_Anchor_Hotspot"] == True]
    print(f"[+] 3D LSm Core Superposition RMSD = {core_rmsd:.2f} A | TM-score = {tm_val:.3f}")
    print(f"[+] Identified {len(hotspots)} ATXN2-unique non-conserved residues in LSm-AD for selective warhead anchoring.")
    print(f"[+] Saved 3D Alignment Divergence Table to: {out_csv}")

    # Export PyMOL session generator script (.pml)
    pml_path = os.path.join(POCKET_DIR, "visualize_step12_alignment.pml")
    hotspot_res_str = "+".join(str(r) for r in hotspots["ATXN2_Res_Num"].tolist()[:20])
    with open(pml_path, "w", encoding="utf-8") as f:
        f.write(f"load {pdb_atxn2}, ATXN2_LSmAD\n")
        f.write(f"load {pdb_atxn2l}, ATXN2L_OffTarget\n")
        f.write("align ATXN2L_OffTarget, ATXN2_LSmAD\n")
        f.write("color marine, ATXN2_LSmAD\n")
        f.write("color gray70, ATXN2L_OffTarget\n")
        f.write(f"select atxn2_unique_hotspots, ATXN2_LSmAD and resi {hotspot_res_str}\n")
        f.write("show sticks, atxn2_unique_hotspots\n")
        f.write("color tv_red, atxn2_unique_hotspots\n")
        f.write("zoom ATXN2_LSmAD\n")
    print(f"[+] Generated PyMOL visualization script: {pml_path}")

    # Plot 3D C-alpha Deviation & Non-Conserved Selectivity Hotspots
    fig, ax = plt.subplots(figsize=(12, 4.5), dpi=300)
    cons = df_aln[df_aln["Sequence_Conserved"] == True]
    non_cons = df_aln[df_aln["Sequence_Conserved"] == False]

    ax.plot(df_aln["ATXN2_Res_Num"], df_aln["CA_3D_Deviation_A"], color="#4a6fe3", lw=1.2, alpha=0.7, label="3D Cα Distance Deviation (Å)")
    ax.scatter(cons["ATXN2_Res_Num"], cons["CA_3D_Deviation_A"], color="#1b9e77", s=22, label="Conserved Residue (Identical in ATXN2L)")
    ax.scatter(non_cons["ATXN2_Res_Num"], non_cons["CA_3D_Deviation_A"], color="#d95f02", s=36, marker="^", label="Non-Conserved ATXN2-Unique Residue (Selectivity Handle)")

    ax.axvspan(254, 345, color="#7570b3", alpha=0.15, label="LSm Globular Core (aa 254-345)")
    ax.axvspan(353, 475, color="#386cb0", alpha=0.15, label="LSm-AD Domain (aa 353-475)")
    ax.set_title(f"Step 12: 3D Structural Alignment of ATXN2 vs. ATXN2L (Core RMSD = {core_rmsd:.2f} Å, TM-Score = {tm_val:.2f})", fontweight="bold")
    ax.set_xlabel("ATXN2 Residue Position (1-Indexed)")
    ax.set_ylabel("3D Cα Deviation After Core Alignment (Å)")
    ax.set_ylim(0, max(15.0, float(df_aln["CA_3D_Deviation_A"].max()) * 1.05))
    ax.legend(loc="upper left", fontsize=8.5)
    plt.tight_layout()

    out_plot = os.path.join(PLOT_DIR, "step12_3d_structural_alignment.png")
    plt.savefig(out_plot)
    print(f"[+] Saved Step 12 3D Structural Alignment Plot to: {out_plot}")


if __name__ == "__main__":
    main()