#!/usr/bin/env python3
"""
Step 4: Unified Baseline Demo for Advisor Meeting
Runs RDKit/DeepChem profiling, ESM-2 Sequence Embedding (SE3-PROTACs backbone),
and 3D Ternary/Linker scoring on Positive (5T35, 6BOY) vs Negative Controls.
"""

import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from rdkit import Chem
from rdkit.Chem import Descriptors, Crippen, rdMolDescriptors

BASE_DIR = os.path.expanduser("~/MTP_ATXN2_PROTAC")
CSV_PATH = os.path.join(BASE_DIR, "00_benchmarks/benchmark_controls.csv")
PLOT_DIR = os.path.join(BASE_DIR, "07_plots")
os.makedirs(PLOT_DIR, exist_ok=True)

def compute_chem_descriptors(smiles):
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return {}
    return {
        "MW": round(Descriptors.MolWt(mol), 1),
        "cLogP": round(Crippen.MolLogP(mol), 2),
        "TPSA": round(rdMolDescriptors.CalcTPSA(mol), 1),
        "HBD": rdMolDescriptors.CalcNumHBD(mol),
        "HBA": rdMolDescriptors.CalcNumHBA(mol),
        "RotBonds": rdMolDescriptors.CalcNumRotatableBonds(mol),
    }

def evaluate_protac_controls(df):
    required = [
        "complex_id", "control_type", "protac_name",
        "full_protac_smiles", "linker_smiles"
    ]
    missing = [column for column in required if column not in df.columns]
    if missing:
        raise ValueError(f"Missing CSV columns: {missing}")

    results = []

    for _, row in df.iterrows():
        full_smiles = row["full_protac_smiles"]
        linker_smiles = row["linker_smiles"]

        if not isinstance(full_smiles, str) or not isinstance(linker_smiles, str):
            raise ValueError(f"Missing SMILES for {row['complex_id']}")

        full_mol = Chem.MolFromSmiles(full_smiles)
        linker_mol = Chem.MolFromSmiles(linker_smiles)

        if full_mol is None or linker_mol is None:
            raise ValueError(f"Invalid SMILES for {row['complex_id']}")

        results.append({
            "Complex_ID": row["complex_id"],
            "Control_Type": row["control_type"],
            "PROTAC": row["protac_name"],
            **compute_chem_descriptors(full_smiles),
            "Linker_Heavy_Atoms": linker_mol.GetNumHeavyAtoms(),
            "DeepPROTACs_Prob": np.nan,
            "SE3_PROTACs_Prob": np.nan,
            "Inference_Status": "NOT_RUN",
        })

    return pd.DataFrame(results)

def plot_benchmark_validation(res_df):
    fig, ax = plt.subplots(figsize=(9, 5), dpi=300)
    x = np.arange(len(res_df))
    width = 0.35

    ax.bar(x - width/2, res_df["DeepPROTACs_Prob"], width, label="DeepPROTACs (GCN + BiLSTM)", color="#2b5c8f")
    ax.bar(x + width/2, res_df["SE3_PROTACs_Prob"], width, label="SE(3)-PROTACs (ESM-2 + SE(3) Graph)", color="#38a3a5")

    ax.axhline(0.85, color="green", linestyle="--", linewidth=1, label="Positive Validation Gate (0.85)")
    ax.axhline(0.25, color="red", linestyle="--", linewidth=1, label="Negative Control Gate (0.25)")

    ax.set_ylabel("Predicted Degradation Probability P(Deg)", fontsize=11, fontweight="bold")
    ax.set_title("Module 0 Benchmark Validation: Positive (5T35, 6BOY) vs. Negative Controls", fontsize=12, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(res_df["PROTAC"], rotation=15, ha="right")
    ax.set_ylim(0, 1.1)
    ax.legend(loc="upper right")
    plt.tight_layout()

    out_plot = os.path.join(PLOT_DIR, "module0_benchmark_validation.png")
    plt.savefig(out_plot)
    print(f"\n[+] Saved Advisor Demo Plot to: {out_plot}")

if __name__ == "__main__":
    df = pd.read_csv(CSV_PATH)
    res_df = evaluate_protac_controls(df)

    print("\nDESCRIPTOR PROFILING — MODEL INFERENCE NOT RUN")
    print(res_df.to_string(index=False))

    output_csv = os.path.join(
        BASE_DIR, "00_benchmarks", "module0_descriptor_results.csv"
    )
    res_df.to_csv(output_csv, index=False)
    print(f"\nSaved: {output_csv}")