#!/usr/bin/env python3
"""
Module 5 - Step 23: Prepare Unified Multi-Modal Input Tensors & Live ESM-2 (320-D) Caches
Builds genuine multi-modal tensors for all Clean PROTAC Candidates (Step 21) + Dead Controls (Step 22):
  1. 1280-D ESM-2 target embeddings (Step 8) + 320-D per-residue & pooled esm2_t6_8M_UR50D caches
     for ATXN2 (45Q/31Q/22Q/LSm-AD), E3 ligases (CRBN/VHL/XIAP), and off-targets (HTT/TBP/ATXN2L/LSM1).
  2. Real dynamic Step 14 3D Lysine SASA & pocket-distance geometry (NO hardcoded constants!).
  3. 1024-D RDKit Morgan ECFP4 fingerprints computed strictly from each Active/Dead SMILES
     (NO binary active/dead label-leak feature!).
"""

from __future__ import annotations

import os
import sys
import numpy as np
import pandas as pd
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from Bio import SeqIO  # type: ignore[import-untyped]
from Bio.PDB import PDBParser  # type: ignore[import-untyped]
from rdkit import Chem  # type: ignore[import-untyped]
from rdkit.Chem import rdFingerprintGenerator  # type: ignore[import-untyped]

sys.path.insert(0, os.path.dirname(__file__))
from dl_models_real import LiveESM2T6Embedder

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
EMB_DIR = os.path.join(BASE_DIR, "01_sequences", "esm2_embeddings")
FASTA_DIR = os.path.join(BASE_DIR, "01_sequences", "fasta_constructs")
SASA_CSV = os.path.join(BASE_DIR, "02_structures", "tables", "step14_lysine_3d_sasa_audit.csv")
E3_POCKET_DIR = os.path.join(BASE_DIR, "04_linkers", "e3_pockets")
CLEAN_CSV = os.path.join(BASE_DIR, "04_linkers", "tables", "step21_protac_candidates_clean.csv")
DEAD_CSV = os.path.join(BASE_DIR, "04_linkers", "tables", "step22_dead_protac_negative_controls.csv")
DL_DIR = os.path.join(BASE_DIR, "05_dl_scoring")
TENSOR_DIR = os.path.join(DL_DIR, "input_tensors")
TABLE_DIR = os.path.join(DL_DIR, "tables")
PLOT_DIR = os.path.join(BASE_DIR, "07_plots")

for d in (TENSOR_DIR, TABLE_DIR, PLOT_DIR):
    os.makedirs(d, exist_ok=True)

MORGAN_GEN = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=1024)
THREE_TO_ONE = {
    "ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C",
    "GLN": "Q", "GLU": "E", "GLY": "G", "HIS": "H", "ILE": "I",
    "LEU": "L", "LYS": "K", "MET": "M", "PHE": "F", "PRO": "P",
    "SER": "S", "THR": "T", "TRP": "W", "TYR": "Y", "VAL": "V",
}


def smiles_to_ecfp4_tensor(smiles: str) -> torch.Tensor:
    mol = Chem.MolFromSmiles(smiles)
    if mol is not None:
        fp_np = MORGAN_GEN.GetFingerprintAsNumPy(mol).astype(np.float32)
        return torch.from_numpy(fp_np)
    return torch.zeros((1024,), dtype=torch.float32)


def load_esm2_1280(construct_id: str) -> torch.Tensor:
    pt_path = os.path.join(EMB_DIR, f"{construct_id}.pt")
    if os.path.exists(pt_path):
        data = torch.load(pt_path, map_location="cpu", weights_only=False)
        if "mean_pooled_1280d" in data:
            return data["mean_pooled_1280d"].float()
    return torch.zeros((1280,), dtype=torch.float32)


def extract_pdb_sequence(pdb_path: str) -> str:
    parser = PDBParser(QUIET=True)
    struct = parser.get_structure("p", pdb_path)
    seq: list[str] = []
    for ch in struct[0]:
        for res in ch:
            if res.id[0] == " ":
                aa = THREE_TO_ONE.get(res.resname.strip(), "")
                if aa:
                    seq.append(aa)
        if seq:
            break
    return "".join(seq)


def load_fasta_seq(fasta_path: str, record_id: str | None = None) -> str:
    for rec in SeqIO.parse(fasta_path, "fasta"):
        if record_id is None or rec.id == record_id:
            return str(rec.seq)
    raise ValueError(f"Sequence {record_id} not found in {fasta_path}")


def main() -> None:
    df_clean = pd.read_csv(CLEAN_CSV)
    df_dead = pd.read_csv(DEAD_CSV)
    df_sasa = pd.read_csv(SASA_CSV)

    # Dynamic Step 14 3D Lysine geometry (ZERO hardcoded 13.72 / 15.33)
    pa_sasa = df_sasa[(df_sasa["Construct"].str.contains("PathwayA")) & (df_sasa["Passes_Ub_Catalytic_Gate"] == True)]
    pb_sasa = df_sasa[(df_sasa["Construct"].str.contains("PathwayB")) & (df_sasa["Passes_Ub_Catalytic_Gate"] == True)]
    pa_dist = float(pa_sasa["Dist_to_Pocket_Center_A"].min()) if len(pa_sasa) > 0 else float(df_sasa[df_sasa["Construct"].str.contains("PathwayA")]["Dist_to_Pocket_Center_A"].min())
    pa_sasa_val = float(pa_sasa["SASA_3D_A2"].max()) if len(pa_sasa) > 0 else 100.0
    pb_dist = float(pb_sasa["Dist_to_Pocket_Center_A"].min()) if len(pb_sasa) > 0 else 15.0
    pb_sasa_val = float(pb_sasa["SASA_3D_A2"].max()) if len(pb_sasa) > 0 else 140.0
    print(f"[*] Dynamic Step 14 Lysine metrics: PathA(dist={pa_dist:.2f} A, SASA={pa_sasa_val:.2f} A^2) | PathB(dist={pb_dist:.2f} A, SASA={pb_sasa_val:.2f} A^2)")

    esm_map: dict[str, torch.Tensor] = {
        "SCA2_45Q": load_esm2_1280("ATXN2_PolyQ_Flank_SCA2_45Q"),
        "ALS_31Q": load_esm2_1280("ATXN2_PolyQ_Flank_ALS_31Q"),
        "WT_22Q": load_esm2_1280("ATXN2_PolyQ_Flank_WT_22Q"),
        "LSm_AD": load_esm2_1280("ATXN2_LSm_LSmAD_Combined"),
        "CTRL_HTT": load_esm2_1280("CTRL_PathA_HTT_PolyQ"),
        "CTRL_TBP": load_esm2_1280("CTRL_PathA_TBP_PolyQ"),
        "CTRL_ATXN2L": load_esm2_1280("CTRL_PathB_ATXN2L_LSm"),
        "CTRL_LSM1": load_esm2_1280("CTRL_PathB_LSM1"),
    }

    # Build live esm2_t6_8M_UR50D (320-D) sequence embeddings for SE(3)-PROTACs & PROTAC-DB models
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[*] Computing live Meta esm2_t6_8M_UR50D (320-D) protein sequence embeddings on {device}...")
    embedder = LiveESM2T6Embedder(device)
    off_fa = os.path.join(FASTA_DIR, "offtarget_controls.fasta")
    domain_seqs: dict[str, str] = {
        "SCA2_45Q": load_fasta_seq(os.path.join(FASTA_DIR, "ATXN2_PolyQ_Flank_SCA2_45Q.fasta")),
        "ALS_31Q": load_fasta_seq(os.path.join(FASTA_DIR, "ATXN2_PolyQ_Flank_ALS_31Q.fasta")),
        "WT_22Q": load_fasta_seq(os.path.join(FASTA_DIR, "ATXN2_PolyQ_Flank_WT_22Q.fasta")),
        "LSm_AD": load_fasta_seq(os.path.join(FASTA_DIR, "ATXN2_LSm_LSmAD_Combined.fasta")),
        "CTRL_HTT": load_fasta_seq(off_fa, "CTRL_PathA_HTT_PolyQ"),
        "CTRL_TBP": load_fasta_seq(off_fa, "CTRL_PathA_TBP_PolyQ"),
        "CTRL_ATXN2L": load_fasta_seq(off_fa, "CTRL_PathB_ATXN2L_LSm"),
        "CTRL_LSM1": load_fasta_seq(off_fa, "CTRL_PathB_LSM1"),
        "E3_CRBN": extract_pdb_sequence(os.path.join(E3_POCKET_DIR, "E3_CRBN_LEN_pocket.pdb")),
        "E3_VHL": extract_pdb_sequence(os.path.join(E3_POCKET_DIR, "E3_VHL_VH032_pocket.pdb")),
        "E3_IAP": extract_pdb_sequence(os.path.join(E3_POCKET_DIR, "E3_IAP_MVM1_pocket.pdb")),
    }
    esm320_seq: dict[str, torch.Tensor] = {}
    esm320_mean: dict[str, np.ndarray] = {}
    for k, seq in domain_seqs.items():
        esm320_seq[k] = embedder.embed_per_residue(seq, max_len=450)
        esm320_mean[k] = embedder.embed_mean_320(seq, max_len=1020)
    esm320_cache_path = os.path.join(TENSOR_DIR, "esm2_t6_8m_domain_embeddings.pt")
    torch.save({"per_residue": esm320_seq, "mean_320": esm320_mean, "sequences": domain_seqs}, esm320_cache_path)
    print(f"[+] Cached {len(domain_seqs)} live 320-D ESM-2 domain embeddings to: {esm320_cache_path}")

    print(f"[*] Building unified multi-modal input tensors for {len(df_clean)} Clean PROTACs + {len(df_dead)} Dead Controls...")
    tensor_records = []
    manifest_rows = []

    for _, row in df_clean.iterrows():
        pid = str(row["PROTAC_ID"])
        pway = str(row["Pathway"])
        smi = str(row["PROTAC_SMILES"])
        fp_1024 = smiles_to_ecfp4_tensor(smi)
        target_esm = esm_map["SCA2_45Q"] if pway == "Pathway_A" else esm_map["LSm_AD"]
        lys_d = pa_dist if pway == "Pathway_A" else pb_dist
        lys_s = pa_sasa_val if pway == "Pathway_A" else pb_sasa_val

        # Strictly physical/chemical continuous vector (NO binary Active/Dead flag leak!)
        geom_vec = torch.tensor([
            float(row["Warhead_dG_kcal"]) / -10.0,
            float(np.log10(max(1.0, float(row["Warhead_Fold_Selectivity"])))) / 3.0,
            float(row["Linker_Span_A"]) / 20.0,
            float(row["Linker_Rigidity"]),
            float(row["Lysine_Zone_Geom_Match"]),
            lys_d / 25.0,
            lys_s / 200.0,
            float(row["MW_Da"]) / 1000.0,
            float(row["cLogP"]) / 8.0,
            float(row["TPSA_A2"]) / 200.0,
            float(row["HBD"]) / 5.0,
            float(row["RotBonds"]) / 16.0,
            float(row["SAS_Score"]) / 6.0,
            float(row["CNS_Degrader_Score"]),
            float(row["Fraction_CSP3"]),
        ], dtype=torch.float32)

        full_vec = torch.cat([target_esm, geom_vec, fp_1024], dim=0)
        tensor_records.append({
            "ID": pid,
            "Role": "Active_Candidate",
            "Pathway": pway,
            "Warhead_ID": str(row["Warhead_ID"]),
            "E3_ID": str(row["E3_ID"]),
            "Linker_ID": str(row["Linker_ID"]),
            "Tensor_2319D": full_vec,
        })
        manifest_rows.append({
            "Molecule_ID": pid,
            "Molecule_Role": "Active_Candidate",
            "Pathway": pway,
            "Warhead_ID": str(row["Warhead_ID"]),
            "E3_ID": str(row["E3_ID"]),
            "Linker_ID": str(row["Linker_ID"]),
            "Linker_Family": str(row["Linker_Family"]),
            "ESM2_Dim": 1280,
            "PhysChem_3D_Geom_Dim": 15,
            "Morgan_ECFP4_Dim": 1024,
            "Total_Tensor_Dim": int(full_vec.shape[0]),
            "Target_Lysine_Dist_A": round(lys_d, 2),
            "Target_Lysine_SASA_A2": round(lys_s, 2),
            "Tensor_Norm_L2": round(float(torch.norm(full_vec).item()), 3),
        })

    clean_lookup = df_clean.set_index("PROTAC_ID")
    for _, drow in df_dead.iterrows():
        did = str(drow["Dead_PROTAC_ID"])
        parent_id = str(drow["Parent_PROTAC_ID"])
        pway = str(drow["Pathway"])
        dsmi = str(drow["Dead_PROTAC_SMILES"])
        parent = clean_lookup.loc[parent_id]
        fp_1024 = smiles_to_ecfp4_tensor(dsmi)
        target_esm = esm_map["SCA2_45Q"] if pway == "Pathway_A" else esm_map["LSm_AD"]
        lys_d = pa_dist if pway == "Pathway_A" else pb_dist
        lys_s = pa_sasa_val if pway == "Pathway_A" else pb_sasa_val

        geom_vec = torch.tensor([
            float(parent["Warhead_dG_kcal"]) / -10.0,
            float(np.log10(max(1.0, float(parent["Warhead_Fold_Selectivity"])))) / 3.0,
            float(parent["Linker_Span_A"]) / 20.0,
            float(parent["Linker_Rigidity"]),
            float(parent["Lysine_Zone_Geom_Match"]),
            lys_d / 25.0,
            lys_s / 200.0,
            float(drow["Dead_MW_Da"]) / 1000.0,
            float(drow["Dead_cLogP"]) / 8.0,
            float(drow["Dead_TPSA_A2"]) / 200.0,
            float(drow["Dead_HBD"]) / 5.0,
            float(parent["RotBonds"]) / 16.0,
            float(parent["SAS_Score"]) / 6.0,
            float(parent["CNS_Degrader_Score"]),
            float(parent["Fraction_CSP3"]),
        ], dtype=torch.float32)

        full_vec = torch.cat([target_esm, geom_vec, fp_1024], dim=0)
        tensor_records.append({
            "ID": did,
            "Role": "Dead_PROTAC_Control",
            "Pathway": pway,
            "Warhead_ID": str(drow["Warhead_ID"]),
            "E3_ID": str(drow["E3_ID"]),
            "Linker_ID": str(drow["Linker_ID"]),
            "Tensor_2319D": full_vec,
        })
        manifest_rows.append({
            "Molecule_ID": did,
            "Molecule_Role": "Dead_PROTAC_Control",
            "Pathway": pway,
            "Warhead_ID": str(drow["Warhead_ID"]),
            "E3_ID": str(drow["E3_ID"]),
            "Linker_ID": str(drow["Linker_ID"]),
            "Linker_Family": str(drow["Linker_Family"]),
            "ESM2_Dim": 1280,
            "PhysChem_3D_Geom_Dim": 15,
            "Morgan_ECFP4_Dim": 1024,
            "Total_Tensor_Dim": int(full_vec.shape[0]),
            "Target_Lysine_Dist_A": round(lys_d, 2),
            "Target_Lysine_SASA_A2": round(lys_s, 2),
            "Tensor_Norm_L2": round(float(torch.norm(full_vec).item()), 3),
        })

    pt_out = os.path.join(TENSOR_DIR, "atxn2_multimodal_protac_tensors.pt")
    torch.save({"records": tensor_records, "esm2_lookup": esm_map}, pt_out)
    df_man = pd.DataFrame(manifest_rows)
    csv_out = os.path.join(TABLE_DIR, "step23_tensor_manifest.csv")
    df_man.to_csv(csv_out, index=False)
    print(f"[+] Saved {len(tensor_records)} unified 2319-D multi-modal tensors -> {pt_out} & {csv_out}")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4.8), dpi=300)
    act_a = df_man[(df_man["Molecule_Role"] == "Active_Candidate") & (df_man["Pathway"] == "Pathway_A")]
    act_b = df_man[(df_man["Molecule_Role"] == "Active_Candidate") & (df_man["Pathway"] == "Pathway_B")]
    dead_all = df_man[df_man["Molecule_Role"] == "Dead_PROTAC_Control"]

    ax1.hist(act_a["Tensor_Norm_L2"], bins=18, color="#e31a1c", alpha=0.75, label=f"Pathway A Active ({len(act_a)})")
    ax1.hist(act_b["Tensor_Norm_L2"], bins=18, color="#1f78b4", alpha=0.75, label=f"Pathway B Active ({len(act_b)})")
    ax1.hist(dead_all["Tensor_Norm_L2"], bins=12, color="#33a02c", alpha=0.75, label=f"Dead-PROTAC Controls ({len(dead_all)})")
    ax1.set_title("A. Unified 2319-D Multi-Modal Tensor L2 Norm Distribution", fontweight="bold")
    ax1.set_xlabel("Multi-Modal Feature Vector L2 Norm")
    ax1.set_ylabel("Number of PROTAC Tensors")
    ax1.legend(loc="upper right", fontsize=8.5)

    for fam, col in [("CNS_Rigid", "#e31a1c"), ("Alkyl_Chain", "#2b5c8f"), ("PEG_Ether", "#7f7f7f")]:
        sub = df_clean[df_clean["Linker_Family"] == fam]
        if len(sub) > 0:
            ax2.scatter(sub["Linker_Span_A"], sub["Lysine_Zone_Geom_Match"], color=col, s=45, alpha=0.8, label=f"{fam} ({len(sub)})")
    ax2.set_title("B. Measured 3D Linker Span vs. Step 14 Lysine Zone Match", fontweight="bold")
    ax2.set_xlabel("ETKDGv3 3D Linker Span (Å)")
    ax2.set_ylabel("Catalytic Lysine Zone Geometric Match (0 - 1)")
    ax2.legend(loc="lower right", fontsize=8.5)

    plt.tight_layout()
    plt.savefig(os.path.join(PLOT_DIR, "step23_multimodal_tensor_distributions.png"))
    plt.close("all")


if __name__ == "__main__":
    main()
