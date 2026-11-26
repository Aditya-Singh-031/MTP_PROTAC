#!/usr/bin/env python3
"""
Module 5 - Step 25: Consensus Ranking & Top 5 Final Lead Selection
Applies the Master Plan Composite PROTAC Score across our 4 genuine models + docking selectivity:
  Score_Total = 0.25(SE3-PROTACs) + 0.25(PROTACDB_MLP) + 0.20(DeepPROTACs)
              + 0.15(PROTACDB_LGBM) + 0.15(Selectivity_CNS_Term)
Enforces strict Top-5 CNS & Medicinal Chemistry invariants (cLogP <= 6.50, TPSA <= 160.0 A^2,
zero esters/carbonates/imides/PAINS/electrophiles, CRBN recruiter for crystallographic 6BOY
ternary complex & CRL4-DDB1-E2 modeling in Module 6), selects 3 Pathway A + 2 Pathway B leads,
and exports valid 3D ETKDGv3+MMFF94 conformers (with useRandomCoords fallback) to SDF.
"""

from __future__ import annotations

import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from rdkit import Chem  # type: ignore[import-untyped]
from rdkit.Chem import AllChem, Crippen, Draw, FilterCatalog, rdMolDescriptors  # type: ignore[import-untyped]

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
DL_DIR = os.path.join(BASE_DIR, "05_dl_scoring")
TABLE_DIR = os.path.join(DL_DIR, "tables")
PLOT_DIR = os.path.join(BASE_DIR, "07_plots")

for d in (TABLE_DIR, PLOT_DIR):
    os.makedirs(d, exist_ok=True)


def passes_strict_top5_medchem(smi: str) -> bool:
    mol = Chem.MolFromSmiles(smi)
    if mol is None:
        return False
    if round(float(Crippen.MolLogP(mol)), 2) > 6.50:
        return False
    if round(float(rdMolDescriptors.CalcTPSA(mol)), 2) > 160.0:
        return False
    for sm in (
        "[#6][CX3](=O)O[#6]",
        "[#8][CX3](=O)O[#6]",
        "[CX3;!R](=O)[NX3H1;!R][CX3;!R](=O)",
        "[C;!a]=[C;!a]-[CX3](=O)[#6,#7,#8,S]",
        "[C;!a]#[C;!a]-[CX3]=O",
        "[CX3H1](=O)[#6]",
        "[SX4](=O)(=O)[F,Cl]",
    ):
        pat = Chem.MolFromSmarts(sm)
        if pat is not None and mol.HasSubstructMatch(pat):
            return False
    p_params = FilterCatalog.FilterCatalogParams()
    p_params.AddCatalog(FilterCatalog.FilterCatalogParams.FilterCatalogs.PAINS)
    if FilterCatalog.FilterCatalog(p_params).HasMatch(mol):
        return False
    return True


def select_diverse_leads(sub_df: pd.DataFrame, k: int) -> list[pd.Series]:
    # Prefer CRBN recruiters passing strict cLogP <= 6.5 and TPSA <= 160.0 for Module 6 CRBN-DDB1 crystallography
    elig = sub_df[
        sub_df["E3_ID"].astype(str).str.contains("CRBN")
        & sub_df["PROTAC_SMILES"].astype(str).apply(passes_strict_top5_medchem)
    ]
    if len(elig) < k:
        elig = sub_df[sub_df["PROTAC_SMILES"].astype(str).apply(passes_strict_top5_medchem)]

    picked: list[pd.Series] = []
    seen_keys: set[tuple[str, str]] = set()
    seen_ids: set[str] = set()

    for _, r in elig.iterrows():
        key = (str(r["Warhead_ID"]), str(r["Linker_Family"]))
        pid = str(r["PROTAC_ID"])
        if key not in seen_keys and pid not in seen_ids:
            picked.append(r)
            seen_keys.add(key)
            seen_ids.add(pid)
        if len(picked) == k:
            break

    # If fewer than k distinct (warhead, family) pairs, allow distinct Linker_IDs
    if len(picked) < k:
        for _, r in elig.iterrows():
            pid = str(r["PROTAC_ID"])
            if pid not in seen_ids:
                picked.append(r)
                seen_ids.add(pid)
            if len(picked) == k:
                break

    assert len(picked) == k, f"Insufficient strict MedChem-clean leads ({len(picked)} < {k})"
    return picked


def main() -> None:
    in_csv = os.path.join(TABLE_DIR, "ensemble_dl_predictions.csv")
    df = pd.read_csv(in_csv)

    sel_vals = np.maximum(0.25, df["Warhead_Fold_Selectivity"].to_numpy(dtype=np.float64))
    sel_norm = np.clip((np.log10(sel_vals) + 0.5) / 2.5, 0.0, 1.0)
    cns_norm = df["CNS_Degrader_Score"].to_numpy(dtype=np.float64)
    df["Selectivity_ddG_Norm"] = np.round(0.60 * sel_norm + 0.40 * cns_norm, 6)

    df["Composite_PROTAC_Score"] = np.round(
        0.25 * df["SE3_PROTACs_Score"]
        + 0.25 * df["PROTACDB_MLP_Score"]
        + 0.20 * df["DeepPROTACs_Score"]
        + 0.15 * df["PROTACDB_LGBM_Score"]
        + 0.15 * df["Selectivity_ddG_Norm"],
        6,
    )

    df_ranked = df.sort_values(by=["Pathway", "Composite_PROTAC_Score"], ascending=[True, False])
    df_ranked.to_csv(os.path.join(TABLE_DIR, "step25_all_protacs_consensus_ranked.csv"), index=False)

    leads_a = select_diverse_leads(df_ranked[df_ranked["Pathway"] == "Pathway_A"], 3)
    leads_b = select_diverse_leads(df_ranked[df_ranked["Pathway"] == "Pathway_B"], 2)

    df_top5 = pd.DataFrame(leads_a + leads_b).reset_index(drop=True)
    df_top5["Lead_Rank"] = ["LEAD_1_PathA", "LEAD_2_PathA", "LEAD_3_PathA", "LEAD_4_PathB", "LEAD_5_PathB"]

    top5_csv = os.path.join(TABLE_DIR, "step25_top5_final_protac_leads.csv")
    df_top5.to_csv(top5_csv, index=False)

    cols_show = [
        "Lead_Rank", "PROTAC_ID", "Pathway", "Warhead_ID", "E3_ID", "Linker_ID", "Linker_Family",
        "MW_Da", "cLogP", "TPSA_A2", "SAS_Score", "SE3_PROTACs_Score", "PROTACDB_MLP_Score",
        "DeepPROTACs_Score", "PROTACDB_LGBM_Score", "Composite_PROTAC_Score",
        "Predicted_DC50_45Q_nM", "Predicted_Dmax_45Q_Pct",
    ]
    print("================ STEP 25: TOP 5 FINAL SYNTHESIZABLE PROTAC LEADS ================")
    print(df_top5[cols_show].to_string(index=False))

    sdf_out = os.path.join(DL_DIR, "top5_final_protac_leads.sdf")
    writer = Chem.SDWriter(sdf_out)
    grid_mols = []
    grid_legends = []

    for _, row in df_top5.iterrows():
        smi = str(row["PROTAC_SMILES"])
        mol = Chem.MolFromSmiles(smi)
        assert mol is not None
        grid_mols.append(mol)
        grid_legends.append(
            f"{row['Lead_Rank']}: {row['PROTAC_ID']}\n"
            f"{row['Warhead_ID']} + {row['Linker_ID']} + {row['E3_ID']}\n"
            f"Score: {row['Composite_PROTAC_Score']:.3f} | cLogP: {row['cLogP']} | TPSA: {row['TPSA_A2']}\n"
            f"DC50: {row['Predicted_DC50_45Q_nM']} nM | Dmax: {row['Predicted_Dmax_45Q_Pct']}% | SAS: {row['SAS_Score']}"
        )

        m3d = Chem.AddHs(mol)
        params = AllChem.ETKDGv3()
        params.randomSeed = 42
        res = AllChem.EmbedMolecule(m3d, params)
        if res != 0:
            params.useRandomCoords = True
            res = AllChem.EmbedMolecule(m3d, params)
        if res == 0:
            AllChem.MMFFOptimizeMolecule(m3d, maxIters=200)
        m_out = Chem.RemoveHs(m3d)
        assert m_out.GetNumConformers() > 0, f"3D embedding failed for {row['PROTAC_ID']}"
        m_out.SetProp("_Name", str(row["Lead_Rank"]))
        for k in cols_show:
            m_out.SetProp(k, str(row[k]))
        writer.write(m_out)
    writer.close()
    print(f"[+] Saved 5 verified 3D lead conformers -> {sdf_out}")

    img = Draw.MolsToGridImage(grid_mols, molsPerRow=5, subImgSize=(380, 320), legends=grid_legends)
    img.save(os.path.join(PLOT_DIR, "step25_top5_final_protac_structures.png"))

    fig, ax = plt.subplots(figsize=(12.8, 5.2), dpi=300)
    x = np.arange(len(df_top5))
    w = 0.15
    ax.bar(x - 2 * w, df_top5["SE3_PROTACs_Score"], w, label="Official SE(3)-PROTACs (0.25)", color="#1f78b4")
    ax.bar(x - w, df_top5["PROTACDB_MLP_Score"], w, label="PROTAC-DB PyTorch MLP (0.25)", color="#33a02c")
    ax.bar(x, df_top5["DeepPROTACs_Score"], w, label="Official DeepPROTACs (0.20)", color="#e31a1c")
    ax.bar(x + w, df_top5["PROTACDB_LGBM_Score"], w, label="PROTAC-DB LightGBM (0.15)", color="#ff7f00")
    ax.bar(x + 2 * w, df_top5["Composite_PROTAC_Score"], w, label="Composite Consensus Score", color="#6a3d9a")
    ax.set_xticks(x)
    ax.set_xticklabels([f"{r['Lead_Rank']}\n({r['PROTAC_ID']})" for _, r in df_top5.iterrows()], fontweight="bold")
    ax.set_ylim(0, 1.08)
    ax.set_ylabel("Calibrated Probability / Composite Score")
    ax.set_title("Step 25: Authentic Multi-Model Consensus Breakdown of Top 5 PROTAC Leads", fontweight="bold")
    ax.legend(loc="upper right", ncol=3, fontsize=8)
    plt.tight_layout()
    plt.savefig(os.path.join(PLOT_DIR, "step25_top5_consensus_profile.png"))
    plt.close("all")


if __name__ == "__main__":
    main()
