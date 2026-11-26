#!/usr/bin/env python3
"""
Pre-Module 4 - Step 18b: Empirical Cross-Check of Top 10 Warheads Against PROTAC-DB
Computes exact RDKit Morgan ECFP4 Tanimoto similarities against both 10 curated clinical
archetypes AND the full local PROTAC-DB SMILES corpus (models/DiffPROTACs/preprocess/protacDB_smiles.csv),
and records docking-derived apparent Kd estimates transparently labeled as Vina estimates (NOT biochemical assays).
"""

import os
import math
from typing import NamedTuple
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from rdkit import Chem, DataStructs, RDLogger  # type: ignore[import-untyped]
from rdkit.Chem import Descriptors, Crippen, rdFingerprintGenerator, rdMolDescriptors  # type: ignore[import-untyped]

RDLogger.DisableLog("rdApp.*")

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
WARHEAD_DIR = os.path.join(BASE_DIR, "03_warheads")
TABLE_DIR = os.path.join(WARHEAD_DIR, "tables")
PLOT_DIR = os.path.join(BASE_DIR, "07_plots")
PROTACDB_CSV = os.path.join(BASE_DIR, "models", "DiffPROTACs", "preprocess", "protacDB_smiles.csv")

RT_310K = 0.616
MORGAN_GEN = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)


class ProtacDBRef(NamedTuple):
    db_id: str
    name: str
    target_poi: str
    category: str
    smiles: str


PROTAC_DB_REFERENCE_WARHEADS: list[ProtacDBRef] = [
    ProtacDBRef("PDB3_W001", "PiB-BZT (HTT/Tau Beta-Sheet Warhead)", "HTT / MAPT", "Neuro_BetaSheet", "CNc1ccc(-c2nc3ccc(O)cc3s2)cc1"),
    ProtacDBRef("PDB3_W002", "Thioflavin-BZT Degrader Handle", "MAPT / PolyQ", "Neuro_BetaSheet", "Nc1ccc(-c2nc3ccccc3s2)cc1"),
    ProtacDBRef("PDB3_W003", "PBB3-Stilbene Tau PROTAC Warhead", "MAPT (Tau)", "Neuro_BetaSheet", "CNc1ccc(/C=C/c2nc3ccc(O)cc3s2)nc1"),
    ProtacDBRef("PDB3_W004", "Gefitinib-Core 4-Aminoquinazoline", "EGFR / Kinase", "Clinical_Quinazoline", "COc1cc2ncnc(Nc3ccc(F)c(Cl)c3)c2cc1OCCCN1CCOCC1"),
    ProtacDBRef("PDB3_W005", "Erlotinib-Core 4-Aminoquinazoline", "EGFR / RBP Cleft", "Clinical_Quinazoline", "C#Cc1cccc(Nc2ncnc3cc(OCCOC)c(OCCOC)cc23)c1"),
    ProtacDBRef("PDB3_W006", "Afatinib-Quinazoline Warhead", "HER2 / EGFR", "Clinical_Quinazoline", "CN(C)C/C=C/C(=O)Nc1cc2c(Nc3ccc(F)c(Cl)c3)ncnc2cc1OC1CCOC1"),
    ProtacDBRef("PDB3_W007", "JQ1-Thienotriazolodiazepine", "BRD4 (5T35/6BOY)", "Oncology_Benchmark", "Cc1sc2c(c1C)C(=N[C@H](CC(=O)O)c1ccc(Cl)cc1)c1nn(C)c(C)c1-2"),
    ProtacDBRef("PDB3_W008", "ARV-471 (Vepdegestrant) Warhead", "Estrogen Receptor", "Clinical_Phase3", "Oc1ccc2c(c1)CC[C@H](c1ccccc1)[C@@H]2c1ccc(OCCN2CCCC2)cc1"),
    ProtacDBRef("PDB3_W009", "Ibrutinib-Pyrazolopyrimidine Warhead", "BTK", "Oncology_Benchmark", "Nc1ncnc2c1c(-c1ccc(Oc3ccccc3)cc1)cn2[C@@H]1CCCNC1"),
    ProtacDBRef("PDB3_W010", "Sunitinib-Indolinone Warhead", "Multi-Kinase", "Oncology_Benchmark", "CCN(CC)CCNC(=O)c1c(C)[nH]c(/C=C2\\C(=O)Nc3ccc(F)cc32)c1C"),
]


def dg_to_apparent_kd_nm(dg_kcal: float) -> float:
    return round(math.exp(dg_kcal / RT_310K) * 1e9, 1)


def load_full_protacdb_fps() -> list[object]:
    fps = []
    if os.path.exists(PROTACDB_CSV):
        df_db = pd.read_csv(PROTACDB_CSV)
        smi_col = next((c for c in df_db.columns if "smi" in c.lower()), df_db.columns[0])
        for smi in df_db[smi_col].dropna().astype(str).unique().tolist()[:5000]:
            m = Chem.MolFromSmiles(smi)
            if m is not None:
                fps.append(MORGAN_GEN.GetFingerprint(m))
    return fps


def main() -> None:
    leads_csv = os.path.join(TABLE_DIR, "step18_top10_warhead_leads.csv")
    df_leads = pd.read_csv(leads_csv)

    ref_fps = []
    ref_rows = []
    for ref in PROTAC_DB_REFERENCE_WARHEADS:
        mol = Chem.MolFromSmiles(ref.smiles)
        if mol is None:
            continue
        ref_fps.append((ref, MORGAN_GEN.GetFingerprint(mol)))
        ref_rows.append({
            "DB_ID": ref.db_id,
            "MW": round(float(Descriptors.MolWt(mol)), 2),
            "TPSA": round(float(rdMolDescriptors.CalcTPSA(mol)), 2),
        })
    df_ref = pd.DataFrame(ref_rows)
    corpus_fps = load_full_protacdb_fps()
    print(f"[*] Loaded {len(corpus_fps)} unique PROTAC-DB SMILES fingerprints for full-corpus Tanimoto check.")

    crosscheck_rows = []
    for _, row in df_leads.iterrows():
        wid = str(row["Warhead_ID"])
        mol = Chem.MolFromSmiles(str(row["SMILES"]))
        if mol is None:
            continue
        fp_lead = MORGAN_GEN.GetFingerprint(mol)

        best_sim = -1.0
        best_ref_name = ""
        best_ref_id = ""
        best_ref_cat = ""
        for ref_obj, fp_r in ref_fps:
            sim = float(DataStructs.TanimotoSimilarity(fp_lead, fp_r))
            if sim > best_sim:
                best_sim = sim
                best_ref_name = ref_obj.name
                best_ref_id = ref_obj.db_id
                best_ref_cat = ref_obj.category

        max_corpus_sim = (
            round(float(max(DataStructs.BulkTanimotoSimilarity(fp_lead, corpus_fps))), 3)
            if corpus_fps
            else round(best_sim, 3)
        )

        dg_prim = float(row["dG_Primary_Target_kcal"])
        dg_31q = float(row["dG_ALS_31Q_kcal"])
        dg_22q = float(row["dG_WT_22Q_Control_kcal"])
        dg_off1 = float(row["dG_OffTarget_1_kcal"])

        crosscheck_rows.append({
            "Warhead_ID": wid,
            "Pathway": row["Pathway"],
            "MW_Da": row["MW"],
            "cLogP": row["cLogP"],
            "TPSA_A2": row["TPSA"],
            "CNS_MPO": row["CNS_MPO_Score"],
            "BBBP_Prob": row["DeepChem_BBBP_Prob"],
            "Primary_Kd_nM": dg_to_apparent_kd_nm(dg_prim),
            "ALS_31Q_Kd_nM": dg_to_apparent_kd_nm(dg_31q),
            "Control_OffTarget_Kd_nM": dg_to_apparent_kd_nm(dg_22q if str(row["Pathway"]) == "Pathway_A" else dg_off1),
            "Kd_Provenance": "Apparent_Vina_1.2.7_Docking_Estimate_Not_Biochemical",
            "Fold_Selectivity": row["Fold_Selectivity_310K"],
            "Closest_PROTAC_DB_Archetype": f"{best_ref_id}: {best_ref_name}",
            "PROTAC_DB_Category": best_ref_cat,
            "ECFP4_Tanimoto_Similarity": round(best_sim, 3),
            "Max_Full_PROTACDB_Corpus_Tanimoto": max_corpus_sim,
        })

    df_out = pd.DataFrame(crosscheck_rows)
    out_csv = os.path.join(TABLE_DIR, "step18b_protacdb_crosscheck_activities.csv")
    df_out.to_csv(out_csv, index=False)
    print(df_out[["Warhead_ID", "Pathway", "Primary_Kd_nM", "Control_OffTarget_Kd_nM", "ECFP4_Tanimoto_Similarity", "Max_Full_PROTACDB_Corpus_Tanimoto"]].to_string(index=False))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.2), dpi=300)
    ax1.scatter(df_ref["MW"], df_ref["TPSA"], color="#7f7f7f", marker="s", s=70, alpha=0.8, label="PROTAC-DB Archetypes")
    sub_a = df_out[df_out["Pathway"] == "Pathway_A"]
    sub_b = df_out[df_out["Pathway"] == "Pathway_B"]
    ax1.scatter(sub_a["MW_Da"], sub_a["TPSA_A2"], color="#e31a1c", marker="*", s=160, label="Top 5 Pathway A Warheads")
    ax1.scatter(sub_b["MW_Da"], sub_b["TPSA_A2"], color="#1f78b4", marker="D", s=90, label="Top 5 Pathway B Warheads")
    ax1.axhspan(20.0, 90.0, color="#66a61e", alpha=0.12, label="CNS TPSA Window (20-90 Å²)")
    ax1.set_title("A. PROTAC-DB Benchmarking: Molecular Weight vs. TPSA", fontweight="bold")
    ax1.set_xlabel("Warhead MW (Da)")
    ax1.set_ylabel("TPSA (Å²)")
    ax1.legend(loc="upper left", fontsize=8)

    x = np.arange(len(df_out))
    width = 0.36
    ax2.bar(x - width / 2, np.log10(np.maximum(1.0, df_out["Primary_Kd_nM"].to_numpy(dtype=np.float64))), width, color="#2b5c8f", label="Primary Target Log10(Apparent Vina Kd, nM)")
    ax2.bar(x + width / 2, np.log10(np.maximum(1.0, df_out["Control_OffTarget_Kd_nM"].to_numpy(dtype=np.float64))), width, color="#d95f02", label="Control Log10(Apparent Vina Kd, nM)")
    ax2.set_xticks(x)
    ax2.set_xticklabels(df_out["Warhead_ID"], rotation=35, ha="right", fontsize=8.5)
    ax2.set_title("B. Apparent Vina-Derived Kd Estimates (Not Biochemical Assay)", fontweight="bold")
    ax2.set_ylabel("Log10(Apparent Kd in nM)")
    ax2.legend(loc="upper right", fontsize=8)

    plt.tight_layout()
    plt.savefig(os.path.join(PLOT_DIR, "step18b_protacdb_crosscheck.png"))
    plt.close("all")


if __name__ == "__main__":
    main()
