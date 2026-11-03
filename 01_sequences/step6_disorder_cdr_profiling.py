#!/usr/bin/env python3
"""
Module 1 - Step 6: IDR / CDR Disorder, pLDDT & Biophysical Profiling
Runs Metapredict (Disorder + AlphaFold2 pLDDT) and localCIDER (FCR, NCPR, Kappa)
across ATXN2 22Q, 31Q, and 45Q constructs.
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from Bio import SeqIO
import metapredict as meta
from localcider.sequenceParameters import SequenceParameters

SEQ_DIR = os.path.expanduser("~/MTP_ATXN2_PROTAC/01_sequences")
PLOT_DIR = os.path.expanduser("~/MTP_ATXN2_PROTAC/07_plots")
os.makedirs(PLOT_DIR, exist_ok=True)

def sliding_window_charge(seq_str: str, window: int = 15):
    """Computes sliding-window Fraction of Charged Residues (FCR) and Net Charge Per Residue (NCPR)."""
    pos_set = {"K", "R"}
    neg_set = {"D", "E"}
    n = len(seq_str)
    fcr = np.zeros(n)
    ncpr = np.zeros(n)
    half = window // 2

    for i in range(n):
        s = max(0, i - half)
        e = min(n, i + half + 1)
        sub = seq_str[s:e]
        w_len = len(sub)
        pos = sum(1 for aa in sub if aa in pos_set)
        neg = sum(1 for aa in sub if aa in neg_set)
        fcr[i] = (pos + neg) / w_len
        ncpr[i] = (pos - neg) / w_len
    return fcr, ncpr

def analyze_construct(fasta_path: str, label: str):
    rec = next(SeqIO.parse(fasta_path, "fasta"))
    seq_str = str(rec.seq)

    # 1. Metapredict Disorder & pLDDT
    disorder_scores = np.array(meta.predict_disorder(seq_str))
    plddt_scores = np.array(meta.predict_pLDDT(seq_str))
    idr_domains = meta.predict_disorder_domains(seq_str)

    # 2. localCIDER global & PolyQ-flanking parameters
    SeqOb = SequenceParameters(seq_str)
    fcr_arr, ncpr_arr = sliding_window_charge(seq_str, window=21)

    print(f"\n[*] Biophysical Summary for {label} ({len(seq_str)} aa):")
    print(f"    - Global Percent Disorder : {meta.percent_disorder(seq_str):.2f}%")
    print(f"    - Global FCR              : {SeqOb.get_FCR():.4f}")
    print(f"    - Global NCPR             : {SeqOb.get_NCPR():.4f}")
    print(f"    - Charge Segregation Kappa: {SeqOb.get_kappa():.4f}")
    print(f"    - Predicted IDR Boundaries: {idr_domains.disordered_domain_boundaries}")

    df = pd.DataFrame({
        "Construct": label,
        "Residue_Idx": np.arange(1, len(seq_str) + 1),
        "AA": list(seq_str),
        "Disorder_Score": disorder_scores,
        "Predicted_pLDDT": plddt_scores,
        "FCR_Window21": fcr_arr,
        "NCPR_Window21": ncpr_arr,
    })
    return df

def plot_disorder_and_cdrs(df_all: pd.DataFrame):
    fig, axes = plt.subplots(3, 1, figsize=(13, 11), dpi=300)

    # --- Panel A: Full-Length WT (22Q) Architecture (Disorder vs pLDDT) ---
    df_wt = df_all[df_all["Construct"] == "WT_22Q"]
    ax1 = axes[0]
    ax1.plot(df_wt["Residue_Idx"], df_wt["Disorder_Score"], color="#d95f02", lw=1.5, label="Metapredict Disorder (0-1)")
    ax1.plot(df_wt["Residue_Idx"], df_wt["Predicted_pLDDT"] / 100.0, color="#1b9e77", lw=1.5, alpha=0.85, label="Predicted pLDDT / 100 (Folding Propensity)")
    ax1.axhline(0.5, color="gray", linestyle="--", lw=0.8)

    # Highlight functional domains on WT (22Q)
    ax1.axvspan(166, 187, color="#e7298a", alpha=0.25, label="PolyQ Tract (aa 166-187)")
    ax1.axvspan(254, 345, color="#7570b3", alpha=0.25, label="LSm Domain (aa 254-345)")
    ax1.axvspan(353, 475, color="#386cb0", alpha=0.25, label="LSm-AD Domain (aa 353-475)")
    ax1.axvspan(908, 925, color="#66a61e", alpha=0.35, label="PAM2 Motif (aa 908-925)")

    ax1.set_title("A. Full-Length Ataxin-2 (WT 22Q) Structural Disorder vs. Globular Folding Profile", fontweight="bold")
    ax1.set_ylabel("Normalized Score")
    ax1.set_xlim(1, len(df_wt))
    ax1.legend(loc="lower right", ncol=3, fontsize=8)

    # --- Panel B: N-Terminal PolyQ Expansion Overlay (22Q vs 31Q vs 45Q, residues 120-250) ---
    ax2 = axes[1]
    colors = {"WT_22Q": "#2b5c8f", "ALS_31Q": "#e6ab02", "SCA2_45Q": "#d95f02"}
    for label, col in colors.items():
        sub = df_all[(df_all["Construct"] == label) & (df_all["Residue_Idx"] >= 120) & (df_all["Residue_Idx"] <= 260)]
        ax2.plot(sub["Residue_Idx"], sub["Predicted_pLDDT"], color=col, lw=2.0, label=f"{label} Predicted pLDDT")
        ax2.plot(sub["Residue_Idx"], sub["Disorder_Score"] * 100.0, color=col, lw=1.2, linestyle=":", label=f"{label} Disorder (%)")

    ax2.axvspan(166, 187, color="#2b5c8f", alpha=0.12)
    ax2.axvspan(166, 210, color="#d95f02", alpha=0.12, label="Expanded 45Q Span (aa 166-210)")
    ax2.set_title("B. N-Terminal PolyQ Expansion Shift (aa 120-260): 22Q (WT) vs. 31Q (ALS) vs. 45Q (SCA2)", fontweight="bold")
    ax2.set_ylabel("Score (0 - 100)")
    ax2.set_xlim(120, 260)
    ax2.legend(loc="upper right", ncol=3, fontsize=8)

    # --- Panel C: Charged Disordered Regions (CDR) Profile (FCR & NCPR) ---
    ax3 = axes[2]
    ax3.fill_between(df_wt["Residue_Idx"], df_wt["NCPR_Window21"], 0, where=(df_wt["NCPR_Window21"] >= 0), color="#386cb0", alpha=0.6, label="Positive Charge Cluster (+NCPR)")
    ax3.fill_between(df_wt["Residue_Idx"], df_wt["NCPR_Window21"], 0, where=(df_wt["NCPR_Window21"] < 0), color="#e41a1c", alpha=0.6, label="Negative Charge Cluster (-NCPR)")
    ax3.plot(df_wt["Residue_Idx"], df_wt["FCR_Window21"], color="black", lw=1.0, alpha=0.8, label="Fraction of Charged Residues (FCR, w=21)")
    ax3.set_title("C. Charged Disordered Regions (CDR) & Electrostatic Profile Across Ataxin-2", fontweight="bold")
    ax3.set_xlabel("Residue Position (1-Indexed)")
    ax3.set_ylabel("Charge Fraction")
    ax3.set_xlim(1, len(df_wt))
    ax3.legend(loc="upper right", ncol=3, fontsize=8)

    plt.tight_layout()
    out_png = os.path.join(PLOT_DIR, "step6_idr_cdr_profile.png")
    plt.savefig(out_png)
    print(f"\n[+] Saved 3-Panel IDR/CDR Publication Plot to: {out_png}")

def main():
    dfs = []
    for label in ["WT_22Q", "ALS_31Q", "SCA2_45Q"]:
        fpath = os.path.join(SEQ_DIR, f"ATXN2_{label}.fasta")
        dfs.append(analyze_construct(fpath, label))

    df_all = pd.concat(dfs, ignore_index=True)
    out_csv = os.path.join(SEQ_DIR, "atxn2_per_residue_disorder_pLDDT.csv")
    df_all.to_csv(out_csv, index=False)
    print(f"[+] Saved per-residue disorder, pLDDT, FCR, and NCPR table to: {out_csv}")
    plot_disorder_and_cdrs(df_all)

if __name__ == "__main__":
    main()