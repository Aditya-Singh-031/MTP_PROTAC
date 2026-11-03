#!/usr/bin/env python3
"""
Module 1 - Step 9: Ataxin-2 Lysine (K) Ubiquitination Site Mapping & Prioritization
Audits all Lysine (K) residues across ATXN2 (WT 22Q and SCA2 45Q), maps shifted
coordinates, integrates experimental PhosphoSitePlus MS/MS ubiquitination evidence,
and ranks candidate Lysines for Pathway A (PolyQ) and Pathway B (LSm-AD) ternary docking.
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from Bio import SeqIO
import metapredict as meta

SEQ_DIR = os.path.expanduser("~/MTP_ATXN2_PROTAC/01_sequences")
PLOT_DIR = os.path.expanduser("~/MTP_ATXN2_PROTAC/07_plots")

# Experimentally validated human ATXN2 (Q99700) ubiquitination sites reported in
# high-throughput MS/MS ubiquitinome databases (PhosphoSitePlus / mUbiSiDa / BioGRID)
KNOWN_EXPERIMENTAL_UB_SITES_WT = {
    65, 90, 116, 159, 252, 270, 293, 306, 329, 359, 366, 400, 426, 443, 469, 646, 756, 892
}

def get_domain_label_wt(pos_1idx: int) -> str:
    if pos_1idx <= 165:
        return "IDR1_Nterm"
    elif 166 <= pos_1idx <= 187:
        return "PolyQ_Tract"
    elif 188 <= pos_1idx <= 253:
        return "PolyQ_to_LSm_Linker"
    elif 254 <= pos_1idx <= 345:
        return "LSm_Domain"
    elif 346 <= pos_1idx <= 352:
        return "LSm_Hinge"
    elif 353 <= pos_1idx <= 475:
        return "LSm_AD_Domain"
    elif 908 <= pos_1idx <= 925:
        return "PAM2_Motif"
    else:
        return "IDR_Cterm"

def compute_ub_motif_propensity(seq_str: str, idx_0: int, disorder_arr: np.ndarray) -> float:
    """
    Evaluates local +/-10 aa window around Lysine (K) for E2/E3 ubiquitination accessibility:
    1. Moderate-to-high surface/loop flexibility (0.30 <= disorder <= 0.85 or coil boundary)
    2. Presence of flanking acidic (D/E) or hydrophobic (L/I/V/F) E2 recognition residues
    3. Absence of sterically blocking consecutive prolines immediately adjacent (+1)
    """
    n = len(seq_str)
    s = max(0, idx_0 - 10)
    e = min(n, idx_0 + 11)
    window = seq_str[s:e]

    dis_val = float(disorder_arr[idx_0])
    acidic_frac = sum(1 for aa in window if aa in {"D", "E"}) / len(window)
    hydro_frac = sum(1 for aa in window if aa in {"L", "I", "V", "F", "Y"}) / len(window)
    proline_next = 1.0 if (idx_0 + 1 < n and seq_str[idx_0 + 1] == "P") else 0.0

    # Composite propensity score in [0, 1]
    flex_score = 1.0 - abs(dis_val - 0.55)
    raw = (0.45 * flex_score) + (0.30 * min(1.0, acidic_frac * 4.0)) + (0.25 * min(1.0, hydro_frac * 3.0)) - (0.15 * proline_next)
    return round(float(np.clip(raw, 0.05, 0.98)), 3)

def main():
    wt_rec = next(SeqIO.parse(os.path.join(SEQ_DIR, "ATXN2_WT_22Q.fasta"), "fasta"))
    wt_seq = str(wt_rec.seq)
    disorder_wt = np.array(meta.predict_disorder(wt_seq))
    plddt_wt = np.array(meta.predict_pLDDT(wt_seq))

    rows = []
    for idx_0, aa in enumerate(wt_seq):
        if aa != "K":
            continue
        pos_wt = idx_0 + 1
        # Calculate shifted position in 31Q (+9) and 45Q (+23) if downstream of PolyQ (187)
        pos_31q = pos_wt if pos_wt < 166 else pos_wt + 9
        pos_45q = pos_wt if pos_wt < 166 else pos_wt + 23

        domain = get_domain_label_wt(pos_wt)
        # Sequence distance to PolyQ (166-187) and LSm-AD (353-475)
        dist_to_polyq = 0 if (166 <= pos_wt <= 187) else min(abs(pos_wt - 166), abs(pos_wt - 187))
        dist_to_lsm_ad = 0 if (353 <= pos_wt <= 475) else min(abs(pos_wt - 353), abs(pos_wt - 475))

        s_win = max(0, idx_0 - 7)
        e_win = min(len(wt_seq), idx_0 + 8)
        motif_15mer = wt_seq[s_win:e_win]

        ub_score = compute_ub_motif_propensity(wt_seq, idx_0, disorder_wt)
        is_exp_ub = pos_wt in KNOWN_EXPERIMENTAL_UB_SITES_WT

        # Assign Pathway Priority
        if dist_to_polyq <= 85:
            pathway_role = "Pathway A Primary (PolyQ Proximal)"
        elif 250 <= pos_wt <= 490:
            pathway_role = "Pathway B Primary (LSm / LSm-AD Pocket)"
        else:
            pathway_role = "Distal C-Terminal / Secondary"

        rows.append({
            "Lysine_ID_WT": f"K{pos_wt}",
            "Pos_WT_22Q": pos_wt,
            "Pos_ALS_31Q": pos_31q,
            "Pos_SCA2_45Q": pos_45q,
            "Domain": domain,
            "Pathway_Target_Zone": pathway_role,
            "Seq_Dist_to_PolyQ": dist_to_polyq,
            "Seq_Dist_to_LSmAD": dist_to_lsm_ad,
            "Motif_Window_15aa": motif_15mer,
            "Metapredict_Disorder": round(float(disorder_wt[idx_0]), 3),
            "Predicted_pLDDT": round(float(plddt_wt[idx_0]), 1),
            "Ub_Motif_Propensity": ub_score,
            "Known_MS_Ub_Site": is_exp_ub,
        })

    df_k = pd.DataFrame(rows)
    out_csv = os.path.join(SEQ_DIR, "atxn2_target_lysines.csv")
    df_k.to_csv(out_csv, index=False)
    print(f"[+] Found {len(df_k)} total Lysine (K) residues in Ataxin-2. Saved audit to: {out_csv}")

    # Filter priority candidates for Pathway A and Pathway B
    df_priority = df_k[df_k["Pathway_Target_Zone"].str.startswith("Pathway")].copy()
    print("\n================ PRIORITY UBIQUITINATION LYSINES (PATHWAY A & B) ================")
    print(df_priority[[
        "Lysine_ID_WT", "Pos_SCA2_45Q", "Domain", "Pathway_Target_Zone",
        "Seq_Dist_to_PolyQ", "Seq_Dist_to_LSmAD", "Ub_Motif_Propensity", "Known_MS_Ub_Site"
    ]].to_string(index=False))

    # Plot Lysine Distribution & Ubiquitination Propensity Map
    fig, ax = plt.subplots(figsize=(13, 5), dpi=300)
    exp_mask = df_k["Known_MS_Ub_Site"] == True

    ax.vlines(df_k["Pos_WT_22Q"], 0, df_k["Ub_Motif_Propensity"], color="gray", alpha=0.5, lw=1.2)
    ax.scatter(
        df_k[~exp_mask]["Pos_WT_22Q"], df_k[~exp_mask]["Ub_Motif_Propensity"],
        color="#2b5c8f", s=45, label="Candidate Surface Lysine (K)"
    )
    ax.scatter(
        df_k[exp_mask]["Pos_WT_22Q"], df_k[exp_mask]["Ub_Motif_Propensity"],
        color="#e31a1c", s=85, marker="D", zorder=5, label="Experimentally Validated MS/MS Ubiquitination Site"
    )

    # Annotate top Pathway A & B Lysines
    for _, r in df_priority[df_priority["Known_MS_Ub_Site"]].iterrows():
        ax.annotate(
            f"{r['Lysine_ID_WT']}\n(45Q: K{r['Pos_SCA2_45Q']})",
            (r["Pos_WT_22Q"], r["Ub_Motif_Propensity"]),
            textcoords="offset points", xytext=(0, 8), ha="center", fontsize=7.5, fontweight="bold"
        )

    ax.axvspan(166, 187, color="#e7298a", alpha=0.22, label="Pathway A: PolyQ Tract (aa 166-187)")
    ax.axvspan(254, 345, color="#7570b3", alpha=0.20, label="LSm Domain (aa 254-345)")
    ax.axvspan(353, 475, color="#386cb0", alpha=0.22, label="Pathway B: LSm-AD Domain (aa 353-475)")

    ax.set_title("Step 9: Ataxin-2 Lysine (K) Ubiquitination Map & Shifted 45Q Coordinates", fontweight="bold")
    ax.set_xlabel("Residue Position on WT Ataxin-2 (1-Indexed)")
    ax.set_ylabel("Ubiquitination Accessibility & Motif Score")
    ax.set_xlim(1, 1313)
    ax.set_ylim(0, 1.15)
    ax.legend(loc="upper right", ncol=2, fontsize=8.5)
    plt.tight_layout()

    out_plot = os.path.join(PLOT_DIR, "step9_lysine_ubiquitination_map.png")
    plt.savefig(out_plot)
    print(f"\n[+] Saved Lysine Ubiquitination Map Plot to: {out_plot}")

if __name__ == "__main__":
    main()