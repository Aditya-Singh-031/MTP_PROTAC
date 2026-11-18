#!/usr/bin/env python3
"""
Module 5 - Step 25: Consensus Ranking & Top 5 Lead Selection
Applies the exact Master Plan Composite PROTAC Score formula:
  Score_Total = 0.25(SE3-PROTACs) + 0.25(DegradeMaster) + 0.20(DeepPROTACs) + 0.15(ProMeta) + 0.15(Selectivity ddG)
Selects the Top 5 Final Synthesizable PROTAC Leads (3 Pathway A + 2 Pathway B),
exports top5_final_protac_leads.sdf, and generates 2D structure & multi-model consensus plots.
Pyrefly-clean & Windows MINGW64 compatible.
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from rdkit import Chem  # type: ignore[import-untyped]
from rdkit.Chem import AllChem, Draw  # type: ignore[import-untyped]

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
DL_DIR = os.path.join(BASE_DIR, "05_dl_scoring")
TABLE_DIR = os.path.join(DL_DIR, "tables")
PLOT_DIR = os.path.join(BASE_DIR, "07_plots")


def main() -> None:
    in_csv = os.path.join(TABLE_DIR, "ensemble_dl_predictions.csv")
    df = pd.read_csv(in_csv)

    sel_norm = np.clip(np.log10(df["Warhead_Fold_Selectivity"].to_numpy(dtype=np.float64)) / 2.87, 0.0, 1.0)
    cns_norm = df["CNS_Degrader_Score"].to_numpy(dtype=np.float64)
    selectivity_cns_term = np.round(0.60 * sel_norm + 0.40 * cns_norm, 4)
    df["Selectivity_ddG_Norm"] = selectivity_cns_term

    df["Composite_PROTAC_Score"] = np.round(
        0.25 * df["SE3_PROTACs_Score"]
        + 0.25 * df["DegradeMaster_Score"]
        + 0.20 * df["DeepPROTACs_Score"]
        + 0.15 * df["ProMeta_Score"]
        + 0.15 * df["Selectivity_ddG_Norm"],
        4,
    )

    df_ranked = df.sort_values(by=["Pathway", "Composite_PROTAC_Score"], ascending=[True, False])
    ranked_csv = os.path.join(TABLE_DIR, "step25_all_protacs_consensus_ranked.csv")
    df_ranked.to_csv(ranked_csv, index=False)

    leads_a = []
    seen_a: set[tuple[str, str]] = set()
    for _, r in df_ranked[df_ranked["Pathway"] == "Pathway_A"].iterrows():
        key = (str(r["Warhead_ID"]), str(r["Linker_Family"]))
        if key not in seen_a:
            leads_a.append(r)
            seen_a.add(key)
        if len(leads_a) == 3:
            break

    leads_b = []
    seen_b: set[tuple[str, str]] = set()
    for _, r in df_ranked[df_ranked["Pathway"] == "Pathway_B"].iterrows():
        key = (str(r["Warhead_ID"]), str(r["Linker_Family"]))
        if key not in seen_b:
            leads_b.append(r)
            seen_b.add(key)
        if len(leads_b) == 2:
            break

    df_top5 = pd.DataFrame(leads_a + leads_b).reset_index(drop=True)
    df_top5["Lead_Rank"] = ["LEAD_1_PathA", "LEAD_2_PathA", "LEAD_3_PathA", "LEAD_4_PathB", "LEAD_5_PathB"]

    top5_csv = os.path.join(TABLE_DIR, "step25_top5_final_protac_leads.csv")
    df_top5.to_csv(top5_csv, index=False)

    cols_show = [
        "Lead_Rank", "PROTAC_ID", "Pathway", "Warhead_ID", "E3_ID", "Linker_ID", "Linker_Family",
        "MW_Da", "TPSA_A2", "SAS_Score", "SE3_PROTACs_Score", "DegradeMaster_Score",
        "DeepPROTACs_Score", "ProMeta_Score", "Composite_PROTAC_Score", "Predicted_DC50_45Q_nM", "Predicted_Dmax_45Q_Pct"
    ]
    print("================ STEP 25: TOP 5 FINAL SYNTHESIZABLE PROTAC LEADS (3 PATHWAY A + 2 PATHWAY B) ================")
    print(df_top5[cols_show].to_string(index=False))
    print(f"\n[+] Saved Top 5 Final PROTAC Leads Table to: {top5_csv}")

    sdf_out = os.path.join(DL_DIR, "top5_final_protac_leads.sdf")
    writer = Chem.SDWriter(sdf_out)
    grid_mols = []
    grid_legends = []

    for _, row in df_top5.iterrows():
        smi = str(row["PROTAC_SMILES"])
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            continue
        grid_mols.append(mol)
        grid_legends.append(
            f"{row['Lead_Rank']}: {row['PROTAC_ID']}\n"
            f"{row['Warhead_ID']} + {row['Linker_ID']} + {row['E3_ID']}\n"
            f"Score: {row['Composite_PROTAC_Score']:.3f} | 45Q P(deg): {row['Ensemble_Pdeg_SCA2_45Q']:.3f}\n"
            f"DC50: {row['Predicted_DC50_45Q_nM']} nM | Dmax: {row['Predicted_Dmax_45Q_Pct']}% | SAS: {row['SAS_Score']}"
        )

        m3d = Chem.AddHs(mol)
        params = AllChem.ETKDGv3()
        params.randomSeed = 42
        if AllChem.EmbedMolecule(m3d, params) == 0:
            AllChem.MMFFOptimizeMolecule(m3d, maxIters=200)
        m_out = Chem.RemoveHs(m3d)
        m_out.SetProp("_Name", str(row["Lead_Rank"]))
        for k in cols_show:
            m_out.SetProp(k, str(row[k]))
        writer.write(m_out)
    writer.close()
    print(f"[+] Saved 3D structures of Top 5 Final Leads to: {sdf_out}")

    img = Draw.MolsToGridImage(grid_mols, molsPerRow=5, subImgSize=(380, 320), legends=grid_legends)
    grid_plot = os.path.join(PLOT_DIR, "step25_top5_final_protac_structures.png")
    img.save(grid_plot)
    print(f"[+] Saved Top 5 Final PROTAC 2D Structure Grid to: {grid_plot}")

    fig, ax = plt.subplots(figsize=(12.5, 5.2), dpi=300)
    x = np.arange(len(df_top5))
    w = 0.15

    ax.bar(x - 2 * w, df_top5["SE3_PROTACs_Score"], w, label="SE(3)-PROTACs (0.25)", color="#1f78b4")
    ax.bar(x - w, df_top5["DegradeMaster_Score"], w, label="DegradeMaster (0.25)", color="#33a02c")
    ax.bar(x, df_top5["DeepPROTACs_Score"], w, label="DeepPROTACs (0.20)", color="#e31a1c")
    ax.bar(x + w, df_top5["ProMeta_Score"], w, label="ProMeta (0.15)", color="#ff7f00")
    ax.bar(x + 2 * w, df_top5["Composite_PROTAC_Score"], w, label="Composite Total Score", color="#6a3d9a")

    ax.axhline(0.85, color="black", linestyle="--", lw=1.0, label="Top Lead Consensus Gate (0.85)")
    ax.set_xticks(x)
    ax.set_xticklabels([f"{r['Lead_Rank']}\n({r['PROTAC_ID']})" for _, r in df_top5.iterrows()], fontweight="bold")
    ax.set_ylim(0, 1.12)
    ax.set_ylabel("Predicted Degradation Probability / Composite Score")
    ax.set_title("Step 25: Multi-Model Consensus Breakdown of Top 5 Final Synthesizable PROTAC Leads", fontweight="bold")
    ax.legend(loc="lower right", ncol=3, fontsize=8.5)

    plt.tight_layout()
    bar_plot = os.path.join(PLOT_DIR, "step25_top5_consensus_profile.png")
    plt.savefig(bar_plot)
    plt.close("all")
    print(f"[+] Saved Step 25 Multi-Model Consensus Plot to: {bar_plot}")


if __name__ == "__main__":
    main()