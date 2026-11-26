#!/usr/bin/env python3
"""
Pre-Module 4 - Step 18c: Continuous PolyQ Length (Q = 0 to 1000) Live Metapredict V3 & localCIDER Profiler
Inserts Q = 0..1000 into the verified human Ataxin-2 N-terminal flanking context (exact WT 22Q
FASTA boundaries: upstream 50 aa [116-165] + Q*n + downstream 66 aa [188-253]) and reports ONLY
authentic live neural network (Metapredict V3 disorder & pLDDT) and exact sequence biophysics
(localCIDER FCR, NCPR, Gln fraction). Zero hand-drawn logistic curves.
"""

import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from Bio import SeqIO  # type: ignore[import-untyped]
import metapredict as meta  # type: ignore[import-untyped]
from localcider.sequenceParameters import SequenceParameters  # type: ignore[import-untyped]

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
FASTA_WT = os.path.join(BASE_DIR, "01_sequences", "fasta_constructs", "ATXN2_WT_22Q.fasta")
TABLE_DIR = os.path.join(BASE_DIR, "03_warheads", "tables")
PLOT_DIR = os.path.join(BASE_DIR, "07_plots")

os.makedirs(TABLE_DIR, exist_ok=True)
os.makedirs(PLOT_DIR, exist_ok=True)


def main() -> None:
    rec = next(SeqIO.parse(FASTA_WT, "fasta"))
    wt_full = str(rec.seq)

    # Exact WT 22Q boundaries: 166-187 (0-idx 165:187) are the 22 Qs
    up_flank = wt_full[115:165]    # 50 aa upstream (ends with ...TMSLKP)
    down_flank = wt_full[187:253]  # 66 aa downstream (starts with PPPAAAN...)
    assert up_flank[-1] == "P" and down_flank[:3] == "PPP", f"Unexpected boundary: {up_flank[-4:]} | {down_flank[:4]}"

    q_grid = sorted(list(set(
        list(range(0, 62, 2))
        + [22, 27, 31, 34, 45, 58]
        + list(range(65, 205, 5))
        + list(range(220, 1001, 20))
    )))

    rows = []
    print(f"[*] Running live Metapredict V3 + localCIDER across {len(q_grid)} PolyQ lengths (Q = 0 to 1000)...")

    for q_len in q_grid:
        construct_seq = up_flank + ("Q" * q_len) + down_flank
        disorder_arr = np.asarray(meta.predict_disorder(construct_seq), dtype=np.float64)
        plddt_arr = np.asarray(meta.predict_pLDDT(construct_seq), dtype=np.float64)

        collar_start = 40
        collar_end = 50 + q_len + 10
        tract_plddt = float(np.mean(plddt_arr[collar_start:collar_end]))
        max_tract_plddt = float(np.max(plddt_arr[collar_start:collar_end]))
        tract_disorder = float(np.mean(disorder_arr[collar_start:collar_end]))
        cleavage_disorder = float(np.mean(disorder_arr[50 + q_len : 50 + q_len + 17]))

        seq_ob = SequenceParameters(construct_seq)
        rows.append({
            "PolyQ_Length_Q": q_len,
            "Construct_Length_AA": len(construct_seq),
            "PolyQ_Fraction": round(q_len / len(construct_seq), 4),
            "Metapredict_Mean_pLDDT": round(tract_plddt, 2),
            "Metapredict_Max_pLDDT": round(max_tract_plddt, 2),
            "Metapredict_Mean_Disorder": round(tract_disorder, 4),
            "Cleavage_Motif_17aa_Disorder": round(cleavage_disorder, 4),
            "localCIDER_FCR": round(float(seq_ob.get_FCR()), 4),
            "localCIDER_NCPR": round(float(seq_ob.get_NCPR()), 4),
        })

    df_q = pd.DataFrame(rows)
    out_csv = os.path.join(TABLE_DIR, "step18c_continuous_polyq_0_to_1000.csv")
    df_q.to_csv(out_csv, index=False)
    print(f"[+] Saved authentic continuous 0-1000Q biophysical table to: {out_csv}")

    milestones = df_q[df_q["PolyQ_Length_Q"].isin([0, 10, 22, 27, 31, 34, 45, 60, 100, 200, 500, 1000])]
    print(milestones.to_string(index=False))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5.5), dpi=300)
    sub_120 = df_q[df_q["PolyQ_Length_Q"] <= 120]
    ax1.plot(sub_120["PolyQ_Length_Q"], sub_120["Metapredict_Mean_pLDDT"] / 100.0, color="#1b9e77", lw=2.2, label="Metapredict Mean pLDDT / 100")
    ax1.plot(sub_120["PolyQ_Length_Q"], sub_120["Metapredict_Mean_Disorder"], color="#d95f02", lw=2.0, linestyle="--", label="Metapredict Mean Disorder")
    ax1.plot(sub_120["PolyQ_Length_Q"], sub_120["localCIDER_FCR"], color="#2b5c8f", lw=1.8, label="localCIDER Fraction Charged (FCR)")
    ax1.axvline(22, color="#1f78b4", linestyle="--", lw=1.1, label="WT (22Q)")
    ax1.axvline(31, color="#ff7f00", linestyle="--", lw=1.1, label="ALS Risk (31Q)")
    ax1.axvline(34, color="black", linestyle="-.", lw=1.1, label="SCA2 Pathogenic Threshold (34Q)")
    ax1.axvline(45, color="#e31a1c", linestyle="--", lw=1.3, label="SCA2 Target (45Q)")
    ax1.set_title("A. Clinical Window (0Q to 120Q) — Live Metapredict V3 & localCIDER", fontweight="bold")
    ax1.set_xlabel("PolyQ Repeat Length (Q)")
    ax1.set_ylabel("Score / Fraction (0 - 1)")
    ax1.set_ylim(0, 1.05)
    ax1.legend(loc="center right", fontsize=7.5)

    ax2.plot(df_q["PolyQ_Length_Q"], df_q["Metapredict_Mean_pLDDT"] / 100.0, color="#1b9e77", lw=2.2, label="Metapredict Mean pLDDT / 100")
    ax2.plot(df_q["PolyQ_Length_Q"], df_q["Metapredict_Mean_Disorder"], color="#d95f02", lw=2.0, linestyle="--", label="Metapredict Mean Disorder")
    ax2.plot(df_q["PolyQ_Length_Q"], df_q["PolyQ_Fraction"], color="#7570b3", lw=2.0, label="PolyQ Sequence Fraction")
    ax2.set_title("B. Full Continuum Scaling (0Q to 1000Q) — Pure Neural & Sequence Metrics", fontweight="bold")
    ax2.set_xlabel("PolyQ Repeat Length (Q)")
    ax2.set_ylabel("Score / Fraction (0 - 1)")
    ax2.set_ylim(0, 1.05)
    ax2.legend(loc="center right", fontsize=8.0)

    plt.tight_layout()
    out_plot = os.path.join(PLOT_DIR, "step18c_continuous_polyq_0_to_1000.png")
    plt.savefig(out_plot)
    plt.close("all")
    print(f"[+] Saved Continuous 0-1000Q Plot to: {out_plot}")


if __name__ == "__main__":
    main()
