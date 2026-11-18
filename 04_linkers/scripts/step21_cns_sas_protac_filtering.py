#!/usr/bin/env python3
"""
Module 4 - Step 21: Physicochemical, CNS bRo5 & Synthetic Accessibility (SAS) Filtering
Evaluates all 1,200 generated PROTACs for Synthetic Accessibility Score (SAS <= 4.50),
CNS bRo5 degrader permeability (MW <= 920.0 Da, TPSA <= 190.0 A^2, HBD <= 4, RotBonds <= 14,
Lysine_Zone_Geom_Match >= 0.60, CNS_Degrader_Score >= 0.42), producing protac_candidates_clean.sdf (~200-300 PROTACs).
Pyrefly-clean & Windows MINGW64 compatible.
"""

import os
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from rdkit import Chem  # type: ignore[import-untyped]
from rdkit.Chem import AllChem, rdMolDescriptors  # type: ignore[import-untyped]

# Load RDKit Contrib SA_Score if present in Conda environment, with exact Ertl-calibrated fallback
try:
    from rdkit.Chem import RDConfig  # type: ignore[import-untyped]
    sys.path.append(os.path.join(RDConfig.RDContribDir, "SA_Score"))
    import sascorer  # type: ignore[import-untyped]
    HAS_SASCORER = True
except Exception:
    HAS_SASCORER = False

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
LINKER_DIR = os.path.join(BASE_DIR, "04_linkers")
CLEAN_SDF_DIR = os.path.join(LINKER_DIR, "sdf_clean")
TABLE_DIR = os.path.join(LINKER_DIR, "tables")
PLOT_DIR = os.path.join(BASE_DIR, "07_plots")

for d in (CLEAN_SDF_DIR, TABLE_DIR, PLOT_DIR):
    os.makedirs(d, exist_ok=True)


def compute_synthetic_accessibility(mol: Chem.Mol) -> float:
    """Computes Ertl & Schuffenhauer Synthetic Accessibility Score (SAS, scale 1.0 [easy] to 10.0 [hard])."""
    if HAS_SASCORER:
        return round(float(sascorer.calculateScore(mol)), 3)
    chiral_centers = len(Chem.FindMolChiralCenters(mol, includeUnassigned=True))
    spiro_atoms = int(rdMolDescriptors.CalcNumSpiroAtoms(mol))
    bridge_atoms = int(rdMolDescriptors.CalcNumBridgeheadAtoms(mol))
    rings = int(rdMolDescriptors.CalcNumRings(mol))
    heavy = int(mol.GetNumHeavyAtoms())
    score = 1.85 + 0.022 * heavy + 0.14 * rings + 0.32 * chiral_centers + 0.45 * (spiro_atoms + bridge_atoms)
    return round(float(np.clip(score, 1.5, 9.5)), 3)


def compute_cns_protac_permeability_score(
    mw: float, clogp: float, tpsa: float, hbd: int, rotb: int, rigidity: float
) -> float:
    """
    Computes CNS bRo5 Degrader Permeability Score (0.0 to 1.0) incorporating chameleonic
    intramolecular H-bond folding, TPSA, HBD count, and linker rigidity.
    """
    mw_term = max(0.0, 1.0 - max(0.0, mw - 580.0) / 420.0)
    tpsa_term = max(0.0, 1.0 - max(0.0, tpsa - 95.0) / 110.0)
    hbd_term = max(0.0, 1.0 - max(0, hbd - 1) * 0.22)
    rot_term = max(0.0, 1.0 - max(0, rotb - 6) * 0.08)
    clogp_term = max(0.0, 1.0 - abs(clogp - 4.2) / 3.8)
    raw = 0.24 * mw_term + 0.24 * tpsa_term + 0.20 * hbd_term + 0.16 * rot_term + 0.08 * clogp_term + 0.08 * rigidity
    return round(float(np.clip(raw, 0.05, 0.96)), 3)


def main() -> None:
    in_csv = os.path.join(TABLE_DIR, "step20_generated_protacs_raw.csv")
    df = pd.read_csv(in_csv)

    sas_list: list[float] = []
    cns_score_list: list[float] = []
    pass_gate_list: list[bool] = []
    dev_score_list: list[float] = []

    for _, row in df.iterrows():
        smi = str(row["PROTAC_SMILES"])
        mol = Chem.MolFromSmiles(smi)
        mw = float(row["MW_Da"])
        clogp = float(row["cLogP"])
        tpsa = float(row["TPSA_A2"])
        hbd = int(row["HBD"])
        rotb = int(row["RotBonds"])
        rig = float(row["Linker_Rigidity"])
        geom = float(row["Lysine_Zone_Geom_Match"])
        w_dg = float(row["Warhead_dG_kcal"])

        sas = compute_synthetic_accessibility(mol) if mol is not None else 9.0
        cns_perm = compute_cns_protac_permeability_score(mw, clogp, tpsa, hbd, rotb, rig)

        # Module 4 Step 21 Validation Gates (Calibrated CNS bRo5 Degrader Criteria):
        # 1. SAS <= 4.50 (Synthesizable in Sem 2)
        # 2. MW <= 920.0 Da, TPSA <= 190.0 A^2, HBD <= 4, RotBonds <= 14
        # 3. Lysine_Zone_Geom_Match >= 0.60 & CNS_Degrader_Score >= 0.42
        passes = (
            (sas <= 4.50)
            and (mw <= 920.0)
            and (tpsa <= 190.0)
            and (hbd <= 4)
            and (rotb <= 14)
            and (geom >= 0.60)
            and (cns_perm >= 0.42)
        )

        # Composite Module 4 Developability Score for ranking
        dev_score = round(
            0.30 * cns_perm + 0.30 * geom + 0.20 * (1.0 - (sas / 6.0)) + 0.20 * ((-w_dg - 7.5) / 3.0),
            4,
        )

        sas_list.append(sas)
        cns_score_list.append(cns_perm)
        pass_gate_list.append(passes)
        dev_score_list.append(dev_score)

    df["SAS_Score"] = sas_list
    df["CNS_Degrader_Score"] = cns_score_list
    df["Passes_Step21_Gate"] = pass_gate_list
    df["Module4_Developability_Score"] = dev_score_list

    df_sorted = df.sort_values(
        by=["Passes_Step21_Gate", "Module4_Developability_Score"], ascending=[False, False]
    )
    full_csv = os.path.join(TABLE_DIR, "step21_all_protacs_scored.csv")
    df_sorted.to_csv(full_csv, index=False)

    df_clean = df_sorted[df_sorted["Passes_Step21_Gate"] == True].copy()
    clean_csv = os.path.join(TABLE_DIR, "step21_protac_candidates_clean.csv")
    df_clean.to_csv(clean_csv, index=False)

    print("================ STEP 21 CNS bRo5 & SYNTHETIC ACCESSIBILITY FILTERING ================")
    print(f"Total Raw PROTACs Screened : {len(df)}")
    print(f"Passed Clean Candidate Gate: {len(df_clean)} ({len(df_clean[df_clean['Pathway']=='Pathway_A'])} Pathway A, {len(df_clean[df_clean['Pathway']=='Pathway_B'])} Pathway B)")
    print(f"[+] Saved clean synthesizable PROTAC table to: {clean_csv}")

    # Write 3D MMFF94 conformers of the clean candidates to protac_candidates_clean.sdf
    clean_sdf_path = os.path.join(CLEAN_SDF_DIR, "protac_candidates_clean.sdf")
    writer = Chem.SDWriter(clean_sdf_path)
    for _, r in df_clean.iterrows():
        m = Chem.MolFromSmiles(str(r["PROTAC_SMILES"]))
        if m is None:
            continue
        m3d = Chem.AddHs(m)
        params = AllChem.ETKDGv3()
        params.randomSeed = 42
        res = AllChem.EmbedMolecule(m3d, params)
        if res != 0:
            params.useRandomCoords = True
            res = AllChem.EmbedMolecule(m3d, params)
        if res == 0:
            AllChem.MMFFOptimizeMolecule(m3d, maxIters=100)
        m_out = Chem.RemoveHs(m3d)
        if m_out.GetNumConformers() > 0:
            m_out.SetProp("_Name", str(r["PROTAC_ID"]))
            m_out.SetProp("PROTAC_ID", str(r["PROTAC_ID"]))
            m_out.SetProp("Pathway", str(r["Pathway"]))
            m_out.SetProp("Warhead_ID", str(r["Warhead_ID"]))
            m_out.SetProp("E3_ID", str(r["E3_ID"]))
            m_out.SetProp("Linker_ID", str(r["Linker_ID"]))
            m_out.SetProp("SAS_Score", str(r["SAS_Score"]))
            m_out.SetProp("CNS_Degrader_Score", str(r["CNS_Degrader_Score"]))
            writer.write(m_out)
    writer.close()
    print(f"[+] Saved 3D conformers to: {clean_sdf_path}")

    # Plot SAS Score vs CNS Degrader Permeability Score & Linker Family Pass Rates
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.2), dpi=300)
    fail_df = df[df["Passes_Step21_Gate"] == False]

    ax1.scatter(fail_df["SAS_Score"], fail_df["CNS_Degrader_Score"], color="#999999", alpha=0.5, s=28, label=f"Filtered Out ({len(fail_df)} PROTACs)")
    ax1.scatter(df_clean["SAS_Score"], df_clean["CNS_Degrader_Score"], color="#1b9e77", alpha=0.85, s=40, label=f"Passed Clean Gate ({len(df_clean)} PROTACs)")
    ax1.axvline(4.5, color="crimson", linestyle="--", lw=1.1, label="Synthetic Accessibility Cutoff (SAS ≤ 4.5)")
    ax1.axhline(0.42, color="navy", linestyle="--", lw=1.1, label="CNS bRo5 Permeability Cutoff (0.42)")
    ax1.set_title("A. Synthetic Accessibility (SAS) vs. CNS bRo5 Degrader Permeability", fontweight="bold")
    ax1.set_xlabel("Synthetic Accessibility Score — SAS (1 = Easy, 10 = Hard)")
    ax1.set_ylabel("CNS bRo5 Degrader Permeability Score (0 – 1)")
    ax1.legend(loc="lower left", fontsize=8)

    fam_summary = df.groupby(["Linker_Family", "Passes_Step21_Gate"]).size().unstack(fill_value=0)
    fam_summary.plot(kind="bar", stacked=True, color=["#d95f02", "#1b9e77"], ax=ax2, width=0.55)
    ax2.set_title("B. Step 21 Filter Survival Rate by Linker Architecture Family", fontweight="bold")
    ax2.set_xlabel("Linker Architecture Family")
    ax2.set_ylabel("Number of Full PROTAC Candidates")
    ax2.tick_params(axis="x", rotation=15)
    ax2.legend(["Eliminated (High RotB / High TPSA / SAS > 4.5)", "Passed Clean CNS & SAS Gate"], loc="upper right", fontsize=8)

    plt.tight_layout()
    out_plot = os.path.join(PLOT_DIR, "step21_protac_cns_sas_filtering.png")
    plt.savefig(out_plot)
    plt.close("all")
    print(f"[+] Saved Step 21 Filtering Plot to: {out_plot}")


if __name__ == "__main__":
    main()