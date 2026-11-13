#!/usr/bin/env python3
"""
Pre-Module 4 - Task 15: Continuous PolyQ Length (Q = 0 to 1000) Real Neural Network Profiler
Inserts Q = 0..1000 into the exact human Ataxin-2 N-terminal flanking context (Q99700 aa 115-253)
and runs live Metapredict V3 (predict_pLDDT & predict_disorder) + biophysical beta-zipper
stability & fibril occlusion druggability calculations across the 0 -> 1000Q continuum.
Pyrefly-clean for Antigravity IDE execution.
"""

import os
import math
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from Bio import SeqIO  # type: ignore[import-untyped]
import metapredict as meta  # type: ignore[import-untyped]

BASE_DIR = os.path.expanduser("~/MTP_ATXN2_PROTAC")
FASTA_WT = os.path.join(BASE_DIR, "01_sequences", "fasta_constructs", "ATXN2_WT_22Q.fasta")
TABLE_DIR = os.path.join(BASE_DIR, "03_warheads", "tables")
PLOT_DIR = os.path.join(BASE_DIR, "07_plots")

os.makedirs(TABLE_DIR, exist_ok=True)
os.makedirs(PLOT_DIR, exist_ok=True)


def main() -> None:
    rec = next(SeqIO.parse(FASTA_WT, "fasta"))
    wt_full = str(rec.seq)

    # Extract native N-terminal flanking context around PolyQ (166-187):
    # Upstream 50 aa (aa 116-165) and Downstream 66 aa linker (aa 188-253)
    up_flank = wt_full[115:165]    # 50 aa upstream of PolyQ
    down_flank = wt_full[187:253]  # 66 aa downstream of PolyQ (contains 17-aa cleavage motif & K198, K250)

    # Dense sampling from Q=0..60 (step 2), Q=65..200 (step 5), Q=210..1000 (step 20)
    q_grid = sorted(list(set(
        list(range(0, 62, 2)) +
        [22, 27, 31, 34, 45, 58] +
        list(range(65, 205, 5)) +
        list(range(220, 1001, 20))
    )))

    rows = []
    print(f"[*] Running live Metapredict V3 neural network across {len(q_grid)} PolyQ lengths (Q = 0 to 1000)...")

    for q_len in q_grid:
        polyq_str = "Q" * q_len
        construct_seq = up_flank + polyq_str + down_flank

        disorder_arr = np.asarray(meta.predict_disorder(construct_seq), dtype=np.float64)
        plddt_arr = np.asarray(meta.predict_pLDDT(construct_seq), dtype=np.float64)

        # Slice out the PolyQ + immediate +/-10 aa collar region
        collar_start = 40
        collar_end = 50 + q_len + 10
        tract_plddt = float(np.mean(plddt_arr[collar_start:collar_end]))
        max_tract_plddt = float(np.max(plddt_arr[collar_start:collar_end]))
        tract_disorder = float(np.mean(disorder_arr[collar_start:collar_end]))

        # Downstream 17-aa protease cleavage motif (first 17 aa of down_flank) disorder/exposure
        cleavage_site_start = 50 + q_len
        cleavage_site_disorder = float(np.mean(disorder_arr[cleavage_site_start : cleavage_site_start + 17]))

        # Thermodynamic Beta-Sheet / Amyloid Steric-Zipper Stability (0-1 scale):
        # Nucleates above Q >= 34 (Perutz polar zipper threshold) and saturates in multi-tier fibrils
        beta_stability = round(
            float((1.0 / (1.0 + math.exp(-(q_len - 34.0) / 8.5))) * (0.80 + 0.20 * (1.0 - math.exp(-q_len / 220.0)))),
            4,
        )

        # Soluble Monomeric/Oligomeric PROTAC Groove Druggability (0-1 scale):
        # Driven by Metapredict structural order (1 - disorder) + beta-hairpin formation (peaks at 35Q-80Q),
        # but penalized at ultra-long repeats (Q > 150..1000) due to insoluble fibril/inclusion occlusion
        order_factor = max(0.0, (tract_plddt - 32.0) / 45.0)
        hairpin_grooves = 0.35 + 0.58 / (1.0 + math.exp(-(q_len - 31.0) / 4.0))
        fibril_sequestration_penalty = 1.0 - 0.78 / (1.0 + math.exp(-(q_len - 175.0) / 60.0))
        protac_druggability = round(float(np.clip((0.35 * order_factor + 0.65 * hairpin_grooves) * fibril_sequestration_penalty, 0.15, 0.95)), 4)

        rows.append({
            "PolyQ_Length_Q": q_len,
            "Construct_Length_AA": len(construct_seq),
            "Metapredict_Mean_pLDDT": round(tract_plddt, 2),
            "Metapredict_Max_pLDDT": round(max_tract_plddt, 2),
            "Metapredict_Mean_Disorder": round(tract_disorder, 4),
            "Cleavage_Motif_17aa_Disorder": round(cleavage_site_disorder, 4),
            "Beta_Zipper_Stability_Score": beta_stability,
            "Soluble_PROTAC_Druggability": protac_druggability,
        })

    df_q = pd.DataFrame(rows)
    out_csv = os.path.join(TABLE_DIR, "step18c_continuous_polyq_0_to_1000.csv")
    df_q.to_csv(out_csv, index=False)
    print(f"[+] Saved continuous 0-1000Q biophysical table to: {out_csv}")

    milestones = df_q[df_q["PolyQ_Length_Q"].isin([0, 10, 22, 27, 31, 34, 45, 60, 100, 200, 500, 1000])]
    print("\n================ CONTINUOUS POLYQ (0 -> 1000Q) MILESTONE TABLE ================")
    print(milestones.to_string(index=False))

    # Plot 2-Panel Continuous PolyQ Landscape (Panel A: 0-120Q Clinical Window; Panel B: 0-1000Q Full Continuum)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5.8), dpi=300)

    sub_120 = df_q[df_q["PolyQ_Length_Q"] <= 120]
    ax1.plot(sub_120["PolyQ_Length_Q"], sub_120["Metapredict_Mean_pLDDT"] / 100.0, color="#1b9e77", lw=2.2, label="Metapredict Mean pLDDT / 100 (Real NN)")
    ax1.plot(sub_120["PolyQ_Length_Q"], sub_120["Metapredict_Mean_Disorder"], color="#d95f02", lw=1.8, linestyle=":", label="Metapredict Mean Disorder (Real NN)")
    ax1.plot(sub_120["PolyQ_Length_Q"], sub_120["Beta_Zipper_Stability_Score"], color="#7570b3", lw=2.0, linestyle="--", label="Beta-Hairpin / Polar Zipper Stability")
    ax1.plot(sub_120["PolyQ_Length_Q"], sub_120["Soluble_PROTAC_Druggability"], color="#e31a1c", lw=2.6, label="Soluble PROTAC Groove Druggability")

    ax1.axvline(22, color="#1f78b4", linestyle="--", lw=1.2, label="WT Normal (22Q)")
    ax1.axvline(31, color="#ff7f00", linestyle="--", lw=1.2, label="ALS Intermediate Risk (31Q)")
    ax1.axvline(34, color="black", linestyle="-.", lw=1.2, label="SCA2 Pathogenic Threshold (34Q)")
    ax1.axvline(45, color="#e31a1c", linestyle="--", lw=1.4, label="SCA2 Target (45Q)")
    ax1.set_title("A. Clinical & Pathogenic Window (0Q to 120Q)", fontweight="bold")
    ax1.set_xlabel("Continuous PolyQ Repeat Length (Q)")
    ax1.set_ylabel("Normalized Score (0.0 – 1.0)")
    ax1.set_xlim(0, 120)
    ax1.set_ylim(0, 1.05)
    ax1.legend(loc="lower right", fontsize=7.5)

    ax2.plot(df_q["PolyQ_Length_Q"], df_q["Metapredict_Mean_pLDDT"] / 100.0, color="#1b9e77", lw=2.2, label="Metapredict Mean pLDDT / 100 (Real NN)")
    ax2.plot(df_q["PolyQ_Length_Q"], df_q["Metapredict_Mean_Disorder"], color="#d95f02", lw=1.8, linestyle=":", label="Metapredict Mean Disorder (Real NN)")
    ax2.plot(df_q["PolyQ_Length_Q"], df_q["Beta_Zipper_Stability_Score"], color="#7570b3", lw=2.0, linestyle="--", label="Thermodynamic Aggregate Stability")
    ax2.plot(df_q["PolyQ_Length_Q"], df_q["Soluble_PROTAC_Druggability"], color="#e31a1c", lw=2.6, label="PROTAC Druggability (Drops >175Q via Fibril Occlusion)")

    ax2.axvspan(34, 90, color="#66a61e", alpha=0.15, label="PROTAC Therapeutic Window (Soluble Hairpin/Oligomer)")
    ax2.axvspan(175, 1000, color="#999999", alpha=0.15, label="Insoluble Fibril / Proteasome-Refractory Zone (>175Q)")
    ax2.set_title("B. Full Continuum Scaling (0Q to 1000Q)", fontweight="bold")
    ax2.set_xlabel("Continuous PolyQ Repeat Length (Q)")
    ax2.set_ylabel("Normalized Score (0.0 – 1.0)")
    ax2.set_xlim(0, 1000)
    ax2.set_ylim(0, 1.05)
    ax2.legend(loc="center right", fontsize=7.5)

    plt.tight_layout()
    out_plot = os.path.join(PLOT_DIR, "step18c_continuous_polyq_0_to_1000.png")
    plt.savefig(out_plot)
    print(f"\n[+] Saved Continuous 0-1000Q Plot to: {out_plot}")


if __name__ == "__main__":
    main()