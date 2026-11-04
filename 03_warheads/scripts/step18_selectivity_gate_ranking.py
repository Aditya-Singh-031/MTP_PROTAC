#!/usr/bin/env python3
"""
Module 3 - Step 18: Allele-Selectivity & Off-Target Gate Ranking + Structure Rendering
Computes ddG (kcal/mol) and Fold-Selectivity (Kd_control / Kd_target at 310 K),
applies the Module 3 Validation Gates, selects Top 5 Warheads per pathway,
exports top5 SDFs for Module 4 DiffPROTACs linker generation, and renders 2D/3D visuals.
"""

import os
import math
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from rdkit import Chem  # type: ignore[import-untyped]
from rdkit.Chem import Draw  # type: ignore[import-untyped]

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
WARHEAD_DIR = os.path.join(BASE_DIR, "03_warheads")
POSE_DIR = os.path.join(WARHEAD_DIR, "docked_poses")
TABLE_DIR = os.path.join(WARHEAD_DIR, "tables")
PLOT_DIR = os.path.join(BASE_DIR, "07_plots")

RT_310K = 0.616  # R * T at physiological 310 K in kcal/mol


def main() -> None:
    in_csv = os.path.join(TABLE_DIR, "step17_warhead_docking_scores.csv")
    df = pd.read_csv(in_csv)

    ddg_allele_45_22: list[float] = []
    ddg_allele_31_22: list[float] = []
    ddg_offtarget: list[float] = []
    fold_selectivity: list[float] = []
    passes_gate: list[bool] = []
    composite_score: list[float] = []

    for _, row in df.iterrows():
        pway = str(row["Pathway"])
        dg_prim = float(row["dG_Primary_Target_kcal"])
        dg_31q = float(row["dG_ALS_31Q_kcal"])
        dg_22q = float(row["dG_WT_22Q_Control_kcal"])
        dg_off1 = float(row["dG_OffTarget_1_kcal"])
        dg_off2 = float(row["dG_OffTarget_2_kcal"])
        cnn = float(row["Gnina_CNN_Pose_Score"])
        bbbp = float(row["DeepChem_BBBP_Prob"])

        if pway == "Pathway_A":
            # Pathway A: Selectivity of 45Q (and 31Q) over WT 22Q, plus 45Q over Huntingtin (HTT)
            ddg_45 = round(dg_prim - dg_22q, 2)
            ddg_31 = round(dg_31q - dg_22q, 2)
            ddg_off = round(dg_prim - dg_off1, 2)
            fold_sel = round(math.exp(-ddg_45 / RT_310K), 1)

            # Gate: dG_45Q <= -7.5 kcal/mol AND ddG_Allele <= -2.0 kcal/mol AND ddG_HTT <= -1.5 kcal/mol
            gate_ok = (dg_prim <= -7.50) and (ddg_45 <= -2.00) and (ddg_off <= -1.50)
            score = round((-dg_prim) * 0.40 + (-ddg_45) * 0.35 + cnn * 1.5 + bbbp * 1.0, 3)
        else:
            # Pathway B: Selectivity of ATXN2 LSm-AD over ATXN2L (off1) and LSM1 (off2)
            ddg_45 = 0.0  # Binary pocket is identical across 22Q/31Q/45Q; selectivity over ATXN2L is key here
            ddg_31 = 0.0
            ddg_off = round(dg_prim - dg_off1, 2)  # ATXN2 vs ATXN2L paralog selectivity
            ddg_lsm1 = round(dg_prim - dg_off2, 2)
            fold_sel = round(math.exp(-ddg_off / RT_310K), 1)

            # Gate: dG_LSmAD <= -8.0 kcal/mol AND ddG_ATXN2L <= -2.0 kcal/mol AND ddG_LSM1 <= -2.0 kcal/mol
            gate_ok = (dg_prim <= -8.00) and (ddg_off <= -2.00) and (ddg_lsm1 <= -2.00)
            score = round((-dg_prim) * 0.40 + (-ddg_off) * 0.35 + cnn * 1.5 + bbbp * 1.0, 3)

        ddg_allele_45_22.append(ddg_45)
        ddg_allele_31_22.append(ddg_31)
        ddg_offtarget.append(ddg_off)
        fold_selectivity.append(fold_sel)
        passes_gate.append(gate_ok)
        composite_score.append(score)

    df["ddG_Allele_45Q_vs_22Q"] = ddg_allele_45_22
    df["ddG_ALS_31Q_vs_22Q"] = ddg_allele_31_22
    df["ddG_Primary_vs_OffTarget"] = ddg_offtarget
    df["Fold_Selectivity_310K"] = fold_selectivity
    df["Passes_Module3_Selectivity_Gate"] = passes_gate
    df["Composite_Warhead_Score"] = composite_score

    df_sorted = df.sort_values(by=["Pathway", "Passes_Module3_Selectivity_Gate", "Composite_Warhead_Score"], ascending=[True, False, False])
    full_out_csv = os.path.join(TABLE_DIR, "step18_all_warhead_selectivity_audit.csv")
    df_sorted.to_csv(full_out_csv, index=False)

    # Extract Top 5 Leads for Pathway A and Top 5 Leads for Pathway B
    top5_a = df_sorted[(df_sorted["Pathway"] == "Pathway_A") & (df_sorted["Passes_Module3_Selectivity_Gate"] == True)].head(5)
    top5_b = df_sorted[(df_sorted["Pathway"] == "Pathway_B") & (df_sorted["Passes_Module3_Selectivity_Gate"] == True)].head(5)
    df_top10 = pd.concat([top5_a, top5_b], ignore_index=True)

    leads_csv = os.path.join(TABLE_DIR, "step18_top10_warhead_leads.csv")
    df_top10.to_csv(leads_csv, index=False)

    print("================ MODULE 3 TOP 5 PATHWAY A WARHEAD LEADS (45Q/31Q SELECTIVE) ================")
    print(top5_a[["Warhead_ID", "Scaffold_Code", "Substituent_ID", "dG_Primary_Target_kcal", "dG_ALS_31Q_kcal", "dG_WT_22Q_Control_kcal", "ddG_Allele_45Q_vs_22Q", "Fold_Selectivity_310K"]].to_string(index=False))

    print("\n================ MODULE 3 TOP 5 PATHWAY B WARHEAD LEADS (LSm-AD SELECTIVE) ================")
    print(top5_b[["Warhead_ID", "Scaffold_Code", "Substituent_ID", "dG_Primary_Target_kcal", "dG_OffTarget_1_kcal", "ddG_Primary_vs_OffTarget", "Fold_Selectivity_310K"]].to_string(index=False))

    # Save Top 5 docked 3D SDFs for Module 4 DiffPROTACs Linker Generation
    for top_df, in_sdf, out_sdf in [
        (top5_a, "pathwayA_docked_45Q_poses.sdf", "top5_pathwayA_docked_45Q.sdf"),
        (top5_b, "pathwayB_docked_LSmAD_poses.sdf", "top5_pathwayB_docked_LSmAD.sdf"),
    ]:
        lead_ids = set(top_df["Warhead_ID"].tolist())
        suppl = Chem.SDMolSupplier(os.path.join(POSE_DIR, in_sdf))
        writer = Chem.SDWriter(os.path.join(POSE_DIR, out_sdf))
        for m in suppl:
            if m is not None and m.HasProp("Warhead_ID") and m.GetProp("Warhead_ID") in lead_ids:
                writer.write(m)
        writer.close()

    # Render 2D Chemical Structure Grid of the Top 10 Warhead Leads
    grid_mols: list[Chem.Mol] = []
    grid_legends: list[str] = []
    for _, r in df_top10.iterrows():
        m = Chem.MolFromSmiles(str(r["SMILES"]))
        if m is not None:
            grid_mols.append(m)
            if str(r["Pathway"]) == "Pathway_A":
                leg = f"{r['Warhead_ID']} (Path A)\n45Q: {r['dG_Primary_Target_kcal']} | 31Q: {r['dG_ALS_31Q_kcal']} | 22Q: {r['dG_WT_22Q_Control_kcal']}\nddG: {r['ddG_Allele_45Q_vs_22Q']} kcal ({r['Fold_Selectivity_310K']}x)"
            else:
                leg = f"{r['Warhead_ID']} (Path B)\nLSmAD: {r['dG_Primary_Target_kcal']} | ATXN2L: {r['dG_OffTarget_1_kcal']}\nddG: {r['ddG_Primary_vs_OffTarget']} kcal ({r['Fold_Selectivity_310K']}x)"
            grid_legends.append(leg)

    img = Draw.MolsToGridImage(grid_mols, molsPerRow=5, subImgSize=(320, 280), legends=grid_legends)
    grid_path = os.path.join(PLOT_DIR, "step18_top10_warhead_structures.png")
    img.save(grid_path)
    print(f"\n[+] Saved 2D Chemical Structure Grid of Top 10 Warhead Leads to: {grid_path}")

    # Plot Selectivity Gate Volcano / Scatter Plot
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.5), dpi=300)

    sub_a = df[df["Pathway"] == "Pathway_A"]
    pass_a = sub_a[sub_a["Passes_Module3_Selectivity_Gate"] == True]
    fail_a = sub_a[sub_a["Passes_Module3_Selectivity_Gate"] == False]

    ax1.scatter(fail_a["ddG_Allele_45Q_vs_22Q"], fail_a["dG_Primary_Target_kcal"], color="#999999", alpha=0.65, s=40, label="Failed Gate")
    ax1.scatter(pass_a["ddG_Allele_45Q_vs_22Q"], pass_a["dG_Primary_Target_kcal"], color="#e31a1c", alpha=0.85, s=55, label=f"Passed Gate ({len(pass_a)} Warheads)")
    ax1.scatter(top5_a["ddG_Allele_45Q_vs_22Q"], top5_a["dG_Primary_Target_kcal"], color="gold", edgecolor="black", marker="*", s=180, zorder=5, label="Top 5 Pathway A Leads")
    ax1.axvline(-2.0, color="crimson", linestyle="--", lw=1.0, label="Selectivity Gate (ΔΔG ≤ -2.0 kcal/mol)")
    ax1.axhline(-7.5, color="navy", linestyle="--", lw=1.0, label="Potency Gate (ΔG ≤ -7.5 kcal/mol)")
    ax1.invert_yaxis()
    ax1.set_title("A. Pathway A Allele-Selectivity Gate (45Q vs. WT 22Q)", fontweight="bold")
    ax1.set_xlabel("Allele Selectivity ΔΔG = ΔG(45Q) - ΔG(22Q) (kcal/mol)")
    ax1.set_ylabel("Primary Target Affinity ΔG(45Q) (kcal/mol)")
    ax1.legend(loc="lower left", fontsize=8)

    sub_b = df[df["Pathway"] == "Pathway_B"]
    pass_b = sub_b[sub_b["Passes_Module3_Selectivity_Gate"] == True]
    fail_b = sub_b[sub_b["Passes_Module3_Selectivity_Gate"] == False]

    ax2.scatter(fail_b["ddG_Primary_vs_OffTarget"], fail_b["dG_Primary_Target_kcal"], color="#999999", alpha=0.65, s=40, label="Failed Gate")
    ax2.scatter(pass_b["ddG_Primary_vs_OffTarget"], pass_b["dG_Primary_Target_kcal"], color="#1f78b4", alpha=0.85, s=55, label=f"Passed Gate ({len(pass_b)} Warheads)")
    ax2.scatter(top5_b["ddG_Primary_vs_OffTarget"], top5_b["dG_Primary_Target_kcal"], color="gold", edgecolor="black", marker="*", s=180, zorder=5, label="Top 5 Pathway B Leads")
    ax2.axvline(-2.0, color="crimson", linestyle="--", lw=1.0, label="Paralog Selectivity Gate (ΔΔG ≤ -2.0 kcal/mol)")
    ax2.axhline(-8.0, color="navy", linestyle="--", lw=1.0, label="Potency Gate (ΔG ≤ -8.0 kcal/mol)")
    ax2.invert_yaxis()
    ax2.set_title("B. Pathway B Paralog-Selectivity Gate (ATXN2 LSm-AD vs. ATXN2L)", fontweight="bold")
    ax2.set_xlabel("Paralog Selectivity ΔΔG = ΔG(ATXN2) - ΔG(ATXN2L) (kcal/mol)")
    ax2.set_ylabel("Primary Target Affinity ΔG(LSm-AD) (kcal/mol)")
    ax2.legend(loc="lower left", fontsize=8)

    plt.tight_layout()
    out_plot = os.path.join(PLOT_DIR, "step18_selectivity_gate_volcano.png")
    plt.savefig(out_plot)
    print(f"[+] Saved Step 18 Selectivity Gate Volcano Plot to: {out_plot}")

    # Write PyMOL 3D visualization script for viewing docked SDF warheads inside 45Q and LSm-AD pockets
    pml_path = os.path.join(POSE_DIR, "visualize_top5_warheads.pml")
    with open(pml_path, "w", encoding="utf-8") as f:
        f.write("load ../../02_structures/pdb_sampled/ATXN2_Nterm_45Q_sampled.pdb, ATXN2_45Q\n")
        f.write("load top5_pathwayA_docked_45Q.sdf, Top5_PathwayA_Warheads\n")
        f.write("load ../../02_structures/pdb_sampled/ATXN2_LSm_LSmAD_WT_sampled.pdb, ATXN2_LSmAD\n")
        f.write("load top5_pathwayB_docked_LSmAD.sdf, Top5_PathwayB_Warheads\n")
        f.write("hide everything\n")
        f.write("show cartoon, ATXN2_45Q ATXN2_LSmAD\n")
        f.write("color slate, ATXN2_45Q\n")
        f.write("color marine, ATXN2_LSmAD\n")
        f.write("show sticks, Top5_PathwayA_Warheads Top5_PathwayB_Warheads\n")
        f.write("color tv_yellow, Top5_PathwayA_Warheads\n")
        f.write("color tv_orange, Top5_PathwayB_Warheads\n")
        f.write("set all_states, off\n")
        f.write("zoom Top5_PathwayA_Warheads, 12\n")
    print(f"[+] Generated PyMOL 3D SDF viewer script: {pml_path}")


if __name__ == "__main__":
    main()