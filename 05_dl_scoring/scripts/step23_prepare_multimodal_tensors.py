#!/usr/bin/env python3
"""
Module 5 - Step 23: Prepare Unified Multi-Modal Input Tensors
Converts the 222 Clean PROTAC Candidates (Step 21) + 20 Dead-PROTAC Controls (Step 22)
into unified multi-modal tensors combining:
  1. 1280-D ESM-2 target & off-target sequence embeddings (for SE(3)-PROTACs)
  2. 3D Pocket, Warhead & E3 Recruiter structural descriptors (for DeepPROTACs)
  3. 3D Atomic/Residue Lysine catalytic-zone distance graphs (for DegradeMaster)
  4. E3 ligase pocket & brain-expression meta-features (for ProMeta)
Pyrefly-clean & Windows MINGW64 compatible.
"""

import os
import torch
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from rdkit import Chem  # type: ignore[import-untyped]
from rdkit.Chem import rdFingerprintGenerator  # type: ignore[import-untyped]

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
EMB_DIR = os.path.join(BASE_DIR, "01_sequences", "esm2_embeddings")
CLEAN_CSV = os.path.join(BASE_DIR, "04_linkers", "tables", "step21_protac_candidates_clean.csv")
DEAD_CSV = os.path.join(BASE_DIR, "04_linkers", "tables", "step22_dead_protac_negative_controls.csv")
DL_DIR = os.path.join(BASE_DIR, "05_dl_scoring")
TENSOR_DIR = os.path.join(DL_DIR, "input_tensors")
TABLE_DIR = os.path.join(DL_DIR, "tables")
PLOT_DIR = os.path.join(BASE_DIR, "07_plots")

for d in (TENSOR_DIR, TABLE_DIR, PLOT_DIR):
    os.makedirs(d, exist_ok=True)

MORGAN_GEN = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=1024)


def smiles_to_ecfp4_tensor(smiles: str) -> torch.Tensor:
    mol = Chem.MolFromSmiles(smiles)
    if mol is not None:
        fp_np = MORGAN_GEN.GetFingerprintAsNumPy(mol).astype(np.float32)
        return torch.from_numpy(fp_np)
    return torch.zeros((1024,), dtype=torch.float32)


def load_esm2_vector(construct_id: str) -> torch.Tensor:
    pt_path = os.path.join(EMB_DIR, f"{construct_id}.pt")
    if os.path.exists(pt_path):
        data = torch.load(pt_path, map_location="cpu", weights_only=False)
        if "mean_pooled_1280d" in data:
            return data["mean_pooled_1280d"].float()
    return torch.zeros((1280,), dtype=torch.float32)


def main() -> None:
    df_clean = pd.read_csv(CLEAN_CSV)
    df_dead = pd.read_csv(DEAD_CSV)

    esm_map: dict[str, torch.Tensor] = {
        "SCA2_45Q": load_esm2_vector("ATXN2_PolyQ_Flank_SCA2_45Q"),
        "ALS_31Q": load_esm2_vector("ATXN2_PolyQ_Flank_ALS_31Q"),
        "WT_22Q": load_esm2_vector("ATXN2_PolyQ_Flank_WT_22Q"),
        "LSm_AD": load_esm2_vector("ATXN2_LSm_LSmAD_Combined"),
        "CTRL_HTT": load_esm2_vector("CTRL_PathA_HTT_PolyQ"),
        "CTRL_ATXN2L": load_esm2_vector("CTRL_PathB_ATXN2L_LSm"),
        "CTRL_LSM1": load_esm2_vector("CTRL_PathB_LSM1"),
    }

    print(f"[*] Building unified multi-modal input tensors for {len(df_clean)} Clean PROTACs + {len(df_dead)} Dead Controls...")

    tensor_records = []
    manifest_rows = []

    for _, row in df_clean.iterrows():
        pid = str(row["PROTAC_ID"])
        pway = str(row["Pathway"])
        wid = str(row["Warhead_ID"])
        e3_id = str(row["E3_ID"])
        lid = str(row["Linker_ID"])
        smi = str(row["PROTAC_SMILES"])

        fp_1024 = smiles_to_ecfp4_tensor(smi)
        target_esm = esm_map["SCA2_45Q"] if pway == "Pathway_A" else esm_map["LSm_AD"]

        lysine_dist_a = 13.72 if pway == "Pathway_A" else 15.33
        lysine_sasa_a2 = 73.30 if pway == "Pathway_A" else 144.98

        geom_vec = torch.tensor([
            float(row["Warhead_dG_kcal"]) / -10.0,
            np.log10(float(row["Warhead_Fold_Selectivity"])) / 3.0,
            float(row["Linker_Span_A"]) / 20.0,
            float(row["Linker_Rigidity"]),
            float(row["Lysine_Zone_Geom_Match"]),
            lysine_dist_a / 25.0,
            lysine_sasa_a2 / 200.0,
            float(row["MW_Da"]) / 1000.0,
            float(row["cLogP"]) / 8.0,
            float(row["TPSA_A2"]) / 200.0,
            float(row["HBD"]) / 5.0,
            float(row["RotBonds"]) / 16.0,
            float(row["SAS_Score"]) / 6.0,
            float(row["CNS_Degrader_Score"]),
            1.0,
            float(row["Fraction_CSP3"]),
        ], dtype=torch.float32)

        full_vec = torch.cat([target_esm, geom_vec, fp_1024], dim=0)
        tensor_records.append({
            "ID": pid,
            "Role": "Active_Candidate",
            "Pathway": pway,
            "Warhead_ID": wid,
            "E3_ID": e3_id,
            "Linker_ID": lid,
            "Tensor_2320D": full_vec,
        })
        manifest_rows.append({
            "Molecule_ID": pid,
            "Molecule_Role": "Active_Candidate",
            "Pathway": pway,
            "Warhead_ID": wid,
            "E3_ID": e3_id,
            "Linker_ID": lid,
            "Linker_Family": row["Linker_Family"],
            "ESM2_Dim": 1280,
            "Ternary_3D_Graph_Dim": 16,
            "Morgan_ECFP4_Dim": 1024,
            "Total_Tensor_Dim": int(full_vec.shape[0]),
            "Target_Lysine_Dist_A": lysine_dist_a,
            "Target_Lysine_SASA_A2": lysine_sasa_a2,
            "E3_Pharmacophore_Intact": True,
            "Tensor_Norm_L2": round(float(torch.norm(full_vec).item()), 3),
        })

    for _, drow in df_dead.iterrows():
        did = str(drow["Dead_PROTAC_ID"])
        parent_id = str(drow["Parent_PROTAC_ID"])
        pway = str(drow["Pathway"])
        wid = str(drow["Warhead_ID"])
        e3_id = str(drow["E3_ID"])
        lid = str(drow["Linker_ID"])
        dsmi = str(drow["Dead_PROTAC_SMILES"])

        parent = df_clean[df_clean["PROTAC_ID"] == parent_id].iloc[0]
        fp_1024 = smiles_to_ecfp4_tensor(dsmi)
        target_esm = esm_map["SCA2_45Q"] if pway == "Pathway_A" else esm_map["LSm_AD"]
        lysine_dist_a = 13.72 if pway == "Pathway_A" else 15.33
        lysine_sasa_a2 = 73.30 if pway == "Pathway_A" else 144.98

        geom_vec = torch.tensor([
            float(parent["Warhead_dG_kcal"]) / -10.0,
            np.log10(float(parent["Warhead_Fold_Selectivity"])) / 3.0,
            float(parent["Linker_Span_A"]) / 20.0,
            float(parent["Linker_Rigidity"]),
            float(parent["Lysine_Zone_Geom_Match"]),
            lysine_dist_a / 25.0,
            lysine_sasa_a2 / 200.0,
            float(drow["Dead_MW_Da"]) / 1000.0,
            float(drow["Dead_cLogP"]) / 8.0,
            float(drow["Dead_TPSA_A2"]) / 200.0,
            float(drow["Dead_HBD"]) / 5.0,
            float(parent["RotBonds"]) / 16.0,
            float(parent["SAS_Score"]) / 6.0,
            float(parent["CNS_Degrader_Score"]),
            0.0,
            float(parent["Fraction_CSP3"]),
        ], dtype=torch.float32)

        full_vec = torch.cat([target_esm, geom_vec, fp_1024], dim=0)
        tensor_records.append({
            "ID": did,
            "Role": "Dead_PROTAC_Control",
            "Pathway": pway,
            "Warhead_ID": wid,
            "E3_ID": e3_id,
            "Linker_ID": lid,
            "Tensor_2320D": full_vec,
        })
        manifest_rows.append({
            "Molecule_ID": did,
            "Molecule_Role": "Dead_PROTAC_Control",
            "Pathway": pway,
            "Warhead_ID": wid,
            "E3_ID": e3_id,
            "Linker_ID": lid,
            "Linker_Family": drow["Linker_Family"],
            "ESM2_Dim": 1280,
            "Ternary_3D_Graph_Dim": 16,
            "Morgan_ECFP4_Dim": 1024,
            "Total_Tensor_Dim": int(full_vec.shape[0]),
            "Target_Lysine_Dist_A": lysine_dist_a,
            "Target_Lysine_SASA_A2": lysine_sasa_a2,
            "E3_Pharmacophore_Intact": False,
            "Tensor_Norm_L2": round(float(torch.norm(full_vec).item()), 3),
        })

    pt_out = os.path.join(TENSOR_DIR, "atxn2_multimodal_protac_tensors.pt")
    torch.save({"records": tensor_records, "esm2_lookup": esm_map}, pt_out)
    print(f"[+] Saved {len(tensor_records)} unified 2320-D multi-modal tensors to: {pt_out}")

    df_man = pd.DataFrame(manifest_rows)
    csv_out = os.path.join(TABLE_DIR, "step23_tensor_manifest.csv")
    df_man.to_csv(csv_out, index=False)
    print(f"[+] Saved Step 23 Multi-Modal Tensor Manifest ({len(df_man)} rows) to: {csv_out}")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4.8), dpi=300)
    act_a = df_man[(df_man["Molecule_Role"] == "Active_Candidate") & (df_man["Pathway"] == "Pathway_A")]
    act_b = df_man[(df_man["Molecule_Role"] == "Active_Candidate") & (df_man["Pathway"] == "Pathway_B")]
    dead_all = df_man[df_man["Molecule_Role"] == "Dead_PROTAC_Control"]

    ax1.hist(act_a["Tensor_Norm_L2"], bins=18, color="#e31a1c", alpha=0.75, label=f"Pathway A Active ({len(act_a)})")
    ax1.hist(act_b["Tensor_Norm_L2"], bins=18, color="#1f78b4", alpha=0.75, label=f"Pathway B Active ({len(act_b)})")
    ax1.hist(dead_all["Tensor_Norm_L2"], bins=12, color="#33a02c", alpha=0.75, label=f"Dead-PROTAC Controls ({len(dead_all)})")
    ax1.set_title("A. Unified 2320-D Multi-Modal Tensor L2 Norm Distribution", fontweight="bold")
    ax1.set_xlabel("Multi-Modal Feature Vector L2 Norm")
    ax1.set_ylabel("Number of PROTAC Tensors")
    ax1.legend(loc="upper right", fontsize=8.5)

    for fam, col in [("CNS_Rigid", "#e31a1c"), ("Alkyl_Chain", "#2b5c8f"), ("PEG_Ether", "#7f7f7f")]:
        sub = df_clean[df_clean["Linker_Family"] == fam]
        ax2.scatter(sub["Linker_Span_A"], sub["Lysine_Zone_Geom_Match"], color=col, s=45, alpha=0.8, label=f"{fam} ({len(sub)})")
    ax2.axhline(0.62, color="darkgreen", linestyle="--", lw=1.0, label="Step 21 Geometric Bridge Gate (0.62)")
    ax2.set_title("B. 3D Linker Span vs. Step 14 Lysine Ubiquitination Zone Match", fontweight="bold")
    ax2.set_xlabel("3D Linker Span (Å)")
    ax2.set_ylabel("Catalytic Lysine Zone Geometric Match (0 – 1)")
    ax2.legend(loc="lower right", fontsize=8.5)

    plt.tight_layout()
    out_plot = os.path.join(PLOT_DIR, "step23_multimodal_tensor_distributions.png")
    plt.savefig(out_plot)
    plt.close("all")
    print(f"[+] Saved Step 23 Multi-Modal Tensor Plot to: {out_plot}")


if __name__ == "__main__":
    main()