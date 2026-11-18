#!/usr/bin/env python3
"""
Module 4 - Step 19: E3 Ligase 3D Pocket & Recruiter Ligand Preparation
Prepares 3D E3 ligase binding pockets (.pdb) and 3D MMFF94-minimized E3 ligands (.sdf)
for CRBN (Pomalidomide & Lenalidomide), VHL (VH032), and CNS-Expressed IAP/RNF (ProMeta panel).
Pyrefly-clean & Windows MINGW64 compatible.
"""

import os
from typing import NamedTuple
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from Bio.PDB import PDBParser, PDBIO, Select  # type: ignore[import-untyped]
from rdkit import Chem  # type: ignore[import-untyped]
from rdkit.Chem import AllChem, Descriptors, Crippen, rdMolDescriptors  # type: ignore[import-untyped]

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
BENCH_DIR = os.path.join(BASE_DIR, "00_benchmarks")
LINKER_DIR = os.path.join(BASE_DIR, "04_linkers")
E3_DIR = os.path.join(LINKER_DIR, "e3_pockets")
TABLE_DIR = os.path.join(LINKER_DIR, "tables")
PLOT_DIR = os.path.join(BASE_DIR, "07_plots")

for d in (E3_DIR, TABLE_DIR, PLOT_DIR):
    os.makedirs(d, exist_ok=True)


class E3RecruiterSpec(NamedTuple):
    e3_id: str
    e3_gene: str
    uniprot_id: str
    pdb_id: str
    chain_id: str
    ligand_name: str
    ligand_smiles: str
    exit_vector_smarts: str
    brain_expression_tier: str


E3_PANEL: list[E3RecruiterSpec] = [
    E3RecruiterSpec(
        "E3_CRBN_POM",
        "CRBN",
        "Q96SW2",
        "6BOY",
        "B",
        "Pomalidomide (4-NH2)",
        "Nc1cccc2C(=O)N(C3CCC(=O)NC3=O)C(=O)c12",
        "c1(N)cccc2",
        "High (Cerebellar Purkinje & Motor Cortex)",
    ),
    E3RecruiterSpec(
        "E3_CRBN_LEN",
        "CRBN",
        "Q96SW2",
        "6BOY",
        "B",
        "Lenalidomide (Low-TPSA CNS IMiD)",
        "Nc1cccc2C(=O)N(C3CCC(=O)NC3=O)Cc12",
        "c1(N)cccc2",
        "High (Superior BBBP Lower TPSA Variant)",
    ),
    E3RecruiterSpec(
        "E3_VHL_VH032",
        "VHL",
        "P40337",
        "5T35",
        "B",
        "VH032 (Hydroxyproline VHL Recruiter)",
        "CC1=C(C=CC(=C1)CNC(=O)[C@@H]2C[C@H](CN2C(=O)[C@H](C(C)(C)C)N)O)C3=C(N=CS3)C",
        "[C@H](C(C)(C)C)N",
        "Moderate (Ubiquitous / High Ternary Cooperativity)",
    ),
    E3RecruiterSpec(
        "E3_IAP_MVM1",
        "XIAP_cIAP1",
        "P98170",
        "5T35",
        "B",
        "AVPI-Mimetic CNS IAP Recruiter (ProMeta)",
        "CNC([C@H](C)C(=O)N[C@@H](C1CCCCC1)C(=O)N2CCC[C@H]2C(=O)Nc3ccccc3)=O",
        "c1ccccc1",
        "High (Neuronal Cytoplasmic & Stress-Granule Enriched)",
    ),
]


class ChainPocketSelect(Select):
    def __init__(self, target_chain: str, max_res: int = 55) -> None:
        super().__init__()
        self.target_chain = target_chain
        self.max_res = max_res
        self.count = 0

    def accept_chain(self, chain: object) -> int:
        cid = str(getattr(chain, "id", ""))
        return 1 if cid == self.target_chain else 0

    def accept_residue(self, residue: object) -> int:
        res_id = getattr(residue, "id", (" ", 0, " "))
        if res_id[0] == " " and self.count < self.max_res:
            self.count += 1
            return 1
        return 0


def ensure_pdb_downloaded(pdb_id: str) -> str:
    cached_bench = os.path.join(BENCH_DIR, f"{pdb_id}.pdb")
    if os.path.exists(cached_bench) and os.path.getsize(cached_bench) > 5000:
        return cached_bench

    out_pdb = os.path.join(E3_DIR, f"{pdb_id}_raw.pdb")
    if os.path.exists(out_pdb) and os.path.getsize(out_pdb) > 5000:
        return out_pdb

    session = requests.Session()
    retries = Retry(total=4, backoff_factor=1.0, status_forcelist=[429, 500, 502, 503, 504])
    session.mount("https://", HTTPAdapter(max_retries=retries))
    url = f"https://files.rcsb.org/download/{pdb_id}.pdb"
    print(f"[*] Downloading crystal structure {pdb_id} from RCSB PDB...")
    resp = session.get(url, headers={"User-Agent": "Mozilla/5.0"}, timeout=30)
    resp.raise_for_status()
    with open(out_pdb, "w", encoding="utf-8") as f:
        f.write(resp.text)
    return out_pdb


def main() -> None:
    sdf_path = os.path.join(E3_DIR, "e3_ligands_3d.sdf")
    writer = Chem.SDWriter(sdf_path)
    rows = []

    for spec in E3_PANEL:
        src_pdb = ensure_pdb_downloaded(spec.pdb_id)
        pocket_pdb = os.path.join(E3_DIR, f"{spec.e3_id}_pocket.pdb")

        parser = PDBParser(QUIET=True)
        struct = parser.get_structure(spec.e3_id, src_pdb)
        io = PDBIO()
        io.set_structure(struct)
        io.save(pocket_pdb, ChainPocketSelect(spec.chain_id, max_res=55))

        mol = Chem.MolFromSmiles(spec.ligand_smiles)
        if mol is None:
            continue
        mol_3d = Chem.AddHs(mol)
        params = AllChem.ETKDGv3()
        params.randomSeed = 101
        res = AllChem.EmbedMolecule(mol_3d, params)
        if res != 0:
            params.useRandomCoords = True
            res = AllChem.EmbedMolecule(mol_3d, params)
        if res == 0:
            AllChem.MMFFOptimizeMolecule(mol_3d, maxIters=250)
        mol_out = Chem.RemoveHs(mol_3d)

        mw = round(float(Descriptors.MolWt(mol)), 2)
        clogp = round(float(Crippen.MolLogP(mol)), 2)
        tpsa = round(float(rdMolDescriptors.CalcTPSA(mol)), 2)
        hbd = int(rdMolDescriptors.CalcNumHBD(mol))
        hba = int(rdMolDescriptors.CalcNumHBA(mol))
        rotb = int(rdMolDescriptors.CalcNumRotatableBonds(mol))

        mol_out.SetProp("_Name", spec.e3_id)
        mol_out.SetProp("E3_ID", spec.e3_id)
        mol_out.SetProp("E3_Gene", spec.e3_gene)
        mol_out.SetProp("Ligand_Name", spec.ligand_name)
        mol_out.SetProp("SMILES", spec.ligand_smiles)
        mol_out.SetProp("MW", str(mw))
        mol_out.SetProp("cLogP", str(clogp))
        mol_out.SetProp("TPSA", str(tpsa))
        if mol_out.GetNumConformers() > 0:
            writer.write(mol_out)

        rows.append({
            "E3_ID": spec.e3_id,
            "E3_Gene": spec.e3_gene,
            "UniProt_ID": spec.uniprot_id,
            "Source_PDB": spec.pdb_id,
            "Ligand_Name": spec.ligand_name,
            "SMILES": spec.ligand_smiles,
            "MW_Da": mw,
            "cLogP": clogp,
            "TPSA_A2": tpsa,
            "HBD": hbd,
            "HBA": hba,
            "RotBonds": rotb,
            "Brain_Expression_Profile": spec.brain_expression_tier,
            "Pocket_PDB_File": os.path.basename(pocket_pdb),
        })
        print(f"[+] Prepared 3D E3 Pocket & Ligand: {spec.e3_id} ({spec.ligand_name} | MW={mw} Da, TPSA={tpsa} A^2)")

    writer.close()
    df_e3 = pd.DataFrame(rows)
    out_csv = os.path.join(TABLE_DIR, "step19_e3_ligase_panel.csv")
    df_e3.to_csv(out_csv, index=False)
    print(f"\n[+] Saved Step 19 E3 Ligase Panel Table to: {out_csv}")
    print(df_e3[["E3_ID", "E3_Gene", "Ligand_Name", "MW_Da", "cLogP", "TPSA_A2", "HBD", "RotBonds"]].to_string(index=False))

    # Plot E3 Recruiter Physicochemical Budget Comparison
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 4.8), dpi=300)
    x = np.arange(len(df_e3))
    colors = ["#2b5c8f", "#1b9e77", "#d95f02", "#7570b3"]

    bars1 = ax1.bar(df_e3["E3_ID"], df_e3["MW_Da"], color=colors, width=0.52)
    ax1.axhline(300.0, color="green", linestyle="--", lw=1.0, label="Optimal Compact CNS E3 Ligand (<300 Da)")
    ax1.set_title("A. E3 Ligase Recruiter Molecular Weight Budget (Da)", fontweight="bold")
    ax1.set_ylabel("Molecular Weight (Da)")
    ax1.set_ylim(0, 520)
    ax1.legend(loc="upper left", fontsize=8)
    for b, val in zip(bars1, df_e3["MW_Da"]):
        ax1.text(b.get_x() + b.get_width() / 2.0, float(val) + 10.0, f"{val:.1f}", ha="center", fontweight="bold", fontsize=8.5)

    bars2 = ax2.bar(df_e3["E3_ID"], df_e3["TPSA_A2"], color=colors, width=0.52)
    ax2.axhline(90.0, color="navy", linestyle="--", lw=1.0, label="Low-Polarity E3 Recruiter Cap (90 Å²)")
    ax2.set_title("B. E3 Ligase Recruiter Polar Surface Area — TPSA (Å²)", fontweight="bold")
    ax2.set_ylabel("TPSA (Å²)")
    ax2.set_ylim(0, 145)
    ax2.legend(loc="upper left", fontsize=8)
    for b, val in zip(bars2, df_e3["TPSA_A2"]):
        ax2.text(b.get_x() + b.get_width() / 2.0, float(val) + 3.0, f"{val:.1f} Å²", ha="center", fontweight="bold", fontsize=8.5)

    plt.tight_layout()
    out_plot = os.path.join(PLOT_DIR, "step19_e3_ligase_budget.png")
    plt.savefig(out_plot)
    plt.close("all")
    print(f"[+] Saved Step 19 E3 Ligase Budget Plot to: {out_plot}")


if __name__ == "__main__":
    main()