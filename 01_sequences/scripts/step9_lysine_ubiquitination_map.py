#!/usr/bin/env python3
"""
Module 1 - Step 9: Ataxin-2 Lysine (K) Sequence Context & Disorder Accessibility Mapping
Maps every Lysine (K) in the exact WT 22Q construct to shifted ALS (31Q, +9) and SCA2 (45Q, +23)
coordinates using live Metapredict disorder/pLDDT and local physicochemical sequence features.
Avoids unvalidated heuristic propensity scores; structural SASA & E2 reachability are evaluated
in Steps 14 and 28 directly on physical 3D structures.
"""

import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from Bio import SeqIO  # type: ignore[import-untyped]
import metapredict as meta  # type: ignore[import-untyped]

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
SEQ_DIR = os.path.join(BASE_DIR, "01_sequences")
FASTA_DIR = os.path.join(SEQ_DIR, "fasta_constructs")
TABLE_DIR = os.path.join(SEQ_DIR, "tables")
PLOT_DIR = os.path.join(BASE_DIR, "07_plots")

for d in (TABLE_DIR, PLOT_DIR):
    os.makedirs(d, exist_ok=True)


def get_domain_label_22q(pos_1idx: int) -> str:
    if pos_1idx <= 165:
        return "IDR1_Nterm"
    if 166 <= pos_1idx <= 187:
        return "PolyQ_Tract"
    if 188 <= pos_1idx <= 252:
        return "PolyQ_to_LSm_Linker"
    if 253 <= pos_1idx <= 344:
        return "LSm_Domain"
    if 345 <= pos_1idx <= 351:
        return "LSm_Hinge"
    if 352 <= pos_1idx <= 474:
        return "LSm_AD_Domain"
    if 907 <= pos_1idx <= 924:
        return "PAM2_Motif"
    return "IDR_Cterm"


def main() -> None:
    wt_rec = next(SeqIO.parse(os.path.join(FASTA_DIR, "ATXN2_WT_22Q.fasta"), "fasta"))
    wt_seq = str(wt_rec.seq)
    disorder_wt = np.array(meta.predict_disorder(wt_seq), dtype=np.float64)
    plddt_wt = np.array(meta.predict_pLDDT(wt_seq), dtype=np.float64)

    rows = []
    for idx_0, aa in enumerate(wt_seq):
        if aa != "K":
            continue
        pos_22q = idx_0 + 1
        pos_canonical_23q = pos_22q if pos_22q < 166 else pos_22q + 1
        pos_31q = pos_22q if pos_22q < 166 else pos_22q + 9
        pos_45q = pos_22q if pos_22q < 166 else pos_22q + 23

        domain = get_domain_label_22q(pos_22q)
        dist_to_polyq = 0 if (166 <= pos_22q <= 187) else min(abs(pos_22q - 166), abs(pos_22q - 187))
        dist_to_lsm_ad = 0 if (352 <= pos_22q <= 474) else min(abs(pos_22q - 352), abs(pos_22q - 474))

        s_win = max(0, idx_0 - 7)
        e_win = min(len(wt_seq), idx_0 + 8)
        motif_15mer = wt_seq[s_win:e_win]
        acidic_frac = round(sum(1 for c in motif_15mer if c in {"D", "E"}) / len(motif_15mer), 3)
        hydro_frac = round(sum(1 for c in motif_15mer if c in {"L", "I", "V", "F", "Y"}) / len(motif_15mer), 3)

        if dist_to_polyq <= 85:
            pathway_role = "Pathway A Proximal (PolyQ Flank)"
        elif 250 <= pos_22q <= 490:
            pathway_role = "Pathway B Proximal (LSm / LSm-AD)"
        else:
            pathway_role = "Distal C-Terminal / Secondary"

        rows.append({
            "Lysine_ID_Canonical23Q": f"K{pos_canonical_23q}",
            "Lysine_ID_WT22Q": f"K{pos_22q}",
            "Pos_WT_22Q": pos_22q,
            "Pos_Canonical_23Q": pos_canonical_23q,
            "Pos_ALS_31Q": pos_31q,
            "Pos_SCA2_45Q": pos_45q,
            "Domain": domain,
            "Pathway_Target_Zone": pathway_role,
            "Seq_Dist_to_PolyQ": dist_to_polyq,
            "Seq_Dist_to_LSmAD": dist_to_lsm_ad,
            "Motif_Window_15aa": motif_15mer,
            "Local_Acidic_Frac_15aa": acidic_frac,
            "Local_Hydrophobic_Frac_15aa": hydro_frac,
            "Metapredict_Disorder": round(float(disorder_wt[idx_0]), 3),
            "Predicted_pLDDT": round(float(plddt_wt[idx_0]), 1),
        })

    df_k = pd.DataFrame(rows)
    out_csv = os.path.join(TABLE_DIR, "atxn2_target_lysines.csv")
    df_k.to_csv(out_csv, index=False)
    print(f"[+] Mapped {len(df_k)} Lysine (K) residues with exact 22Q/23Q/31Q/45Q coordinates in: {out_csv}")

    fig, ax = plt.subplots(figsize=(13, 5), dpi=300)
    pa_mask = df_k["Pathway_Target_Zone"].str.startswith("Pathway A")
    pb_mask = df_k["Pathway_Target_Zone"].str.startswith("Pathway B")
    dist_mask = ~(pa_mask | pb_mask)

    ax.vlines(df_k["Pos_WT_22Q"], 0, df_k["Metapredict_Disorder"], color="gray", alpha=0.4, lw=1.0)
    ax.scatter(df_k[dist_mask]["Pos_WT_22Q"], df_k[dist_mask]["Metapredict_Disorder"], color="#7f7f7f", s=36, label="Distal Lysines")
    ax.scatter(df_k[pa_mask]["Pos_WT_22Q"], df_k[pa_mask]["Metapredict_Disorder"], color="#e31a1c", s=70, marker="D", zorder=5, label="Pathway A Proximal Lysines")
    ax.scatter(df_k[pb_mask]["Pos_WT_22Q"], df_k[pb_mask]["Metapredict_Disorder"], color="#1f78b4", s=65, marker="o", zorder=5, label="Pathway B (LSm/LSm-AD) Lysines")

    for _, r in df_k[pa_mask | pb_mask].head(14).iterrows():
        ax.annotate(
            f"{r['Lysine_ID_WT22Q']}\n(45Q:K{r['Pos_SCA2_45Q']})",
            (float(r["Pos_WT_22Q"]), float(r["Metapredict_Disorder"])),
            textcoords="offset points",
            xytext=(0, 7),
            ha="center",
            fontsize=7.0,
            fontweight="bold",
        )

    ax.axvspan(166, 187, color="#e7298a", alpha=0.20, label="PolyQ Tract (22Q: aa 166-187)")
    ax.axvspan(253, 344, color="#7570b3", alpha=0.18, label="LSm Domain (aa 253-344)")
    ax.axvspan(352, 474, color="#386cb0", alpha=0.20, label="LSm-AD Domain (aa 352-474)")
    ax.set_title("Step 9: Ataxin-2 Lysine (K) Map — Live Metapredict Disorder & Shifted 45Q Coordinates", fontweight="bold")
    ax.set_xlabel("Residue Position on Exact WT 22Q Construct (1-Indexed)")
    ax.set_ylabel("Metapredict Disorder Score (0 - 1)")
    ax.set_xlim(1, len(wt_seq))
    ax.set_ylim(0, 1.15)
    ax.legend(loc="lower right", ncol=2, fontsize=8.0)
    plt.tight_layout()

    out_plot = os.path.join(PLOT_DIR, "step9_lysine_ubiquitination_map.png")
    plt.savefig(out_plot)
    plt.close("all")
    print(f"[+] Saved Step 9 Lysine Map to: {out_plot}")


if __name__ == "__main__":
    main()
