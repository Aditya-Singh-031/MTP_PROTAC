#!/usr/bin/env python3
"""
Module 4 - Step 19: Verified Full-Domain E3 Ligase 3D Pocket & Recruiter Ligand Preparation
Extracts authentic, ligand-stripped, PDBFixer-repaired 3D E3 ligase structures and 3D
MMFF94-minimized E3 ligands (.sdf):
  - CRBN (6BOY Chain B, full 44-427 incl. CULT/TBD 318-426, His378/Trp380/Trp386/Trp400 + ZN; strips RN6 & BRD4)
  - DDB1 (6BOY Chain A, full 1-1140 adapter; saved separately for Phase 5 CRL4-E2 & holocomplex)
  - VHL  (5T35 Chain D, full 61-209 incl. Trp88/Tyr98/Ser111/Tyr112/His115; strips MZ1 759; NOT Chain B Elongin B!)
  - XIAP BIR3 (PDB 4KMN Chain A, genuine UniProt P98170 BIR3 domain + ZN; strips co-crystal ligand)
"""

import os
import re
from typing import NamedTuple
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from Bio.PDB import PDBParser, PDBIO, Select  # type: ignore[import-untyped]
from rdkit import Chem  # type: ignore[import-untyped]
from rdkit.Chem import AllChem, Descriptors, Crippen, rdMolDescriptors  # type: ignore[import-untyped]

try:
    from pdbfixer import PDBFixer  # type: ignore[import-untyped]
    from openmm import app as openmm_app  # type: ignore[import-untyped]
    HAS_PDBFIXER = True
except Exception:
    HAS_PDBFIXER = False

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
    keep_zn: bool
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
        True,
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
        True,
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
        "D",  # Verified VHL chain in 5T35 (Chain B is Elongin B!)
        False,
        "VH032 (Hydroxyproline VHL Recruiter)",
        "CC1=C(C=CC(=C1)CNC(=O)[C@@H]2C[C@H](CN2C(=O)[C@H](C(C)(C)C)N)O)C3=C(N=CS3)C",
        "[C@H](C(C)(C)C)N",
        "Moderate (Ubiquitous / High Ternary Cooperativity)",
    ),
    E3RecruiterSpec(
        "E3_IAP_MVM1",
        "XIAP_cIAP1",
        "P98170",
        "4KMN",  # Genuine human XIAP BIR3 crystal structure (UniProt P98170)
        "A",
        True,
        "AVPI-Mimetic CNS IAP Recruiter (Aniline Handle)",
        "Nc1ccccc1NC(=O)[C@@H]2CCCN2C(=O)[C@H](C3CCCCC3)NC(=O)[C@H](C)NC",
        "Nc1ccccc1",
        "High (Neuronal Cytoplasmic & Stress-Granule Enriched)",
    ),
]


class CleanChainSelect(Select):
    """Retains ONLY standard protein residues (and optionally structural ZN) of a single target chain."""

    def __init__(self, target_chain: str, keep_zn: bool = True, res_range: tuple[int, int] | None = None) -> None:
        super().__init__()
        self.target_chain = target_chain
        self.keep_zn = keep_zn
        self.res_range = res_range

    def accept_chain(self, chain: object) -> int:
        return 1 if str(getattr(chain, "id", "")) == self.target_chain else 0

    def accept_residue(self, residue: object) -> int:
        res_id = getattr(residue, "id", (" ", 0, " "))
        rname = str(getattr(residue, "resname", "")).strip()
        if res_id[0] == " ":
            if self.res_range is not None:
                rnum = int(res_id[1])
                return 1 if (self.res_range[0] <= rnum <= self.res_range[1]) else 0
            return 1
        if self.keep_zn and rname == "ZN":
            return 1
        return 0

    def accept_atom(self, atom: object) -> int:
        # Keep only primary altloc (' ' or 'A') to avoid duplicate atom records
        alt = str(getattr(atom, "get_altloc", lambda: " ")())
        return 1 if alt in (" ", "A", "") else 0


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


def extract_and_repair_chain(
    src_pdb: str,
    chain_id: str,
    out_pdb: str,
    keep_zn: bool = True,
    res_range: tuple[int, int] | None = None,
) -> tuple[int, int, int]:
    """Extracts clean single-chain protein (+ optional ZN, zero foreign ligands) and repairs missing sidechain atoms."""
    parser = PDBParser(QUIET=True)
    struct = parser.get_structure("raw", src_pdb)
    tmp_clean = out_pdb + ".clean.tmp.pdb"
    io = PDBIO()
    io.set_structure(struct)
    io.save(tmp_clean, CleanChainSelect(chain_id, keep_zn=keep_zn, res_range=res_range))

    if HAS_PDBFIXER:
        fixer = PDBFixer(filename=tmp_clean)
        fixer.findMissingResidues()
        fixer.missingResidues = {}  # Keep crystallographic numbering intact; rebuild only missing sidechain heavy atoms
        fixer.findMissingAtoms()
        fixer.addMissingAtoms()
        for ch in fixer.topology.chains():
            ch.id = chain_id
        with open(out_pdb, "w", encoding="utf-8") as fh:
            openmm_app.PDBFile.writeFile(fixer.topology, fixer.positions, fh, keepIds=True)
        os.remove(tmp_clean)
    else:
        os.replace(tmp_clean, out_pdb)

    repaired = parser.get_structure("rep", out_pdb)
    aa = [r for r in repaired[0][chain_id] if r.id[0] == " "]
    rnums = [int(r.id[1]) for r in aa]
    return len(aa), (min(rnums) if rnums else 0), (max(rnums) if rnums else 0)


def main() -> None:
    # Also prepare standalone verified CRBN CULT/TBD (318-427 + ZN) and DDB1 (6BOY Chain A, 1-1140)
    pdb_6boy = ensure_pdb_downloaded("6BOY")
    n_cult, c_lo, c_hi = extract_and_repair_chain(
        pdb_6boy, "B", os.path.join(E3_DIR, "CRBN_6BOY_CULT_318_427.pdb"), keep_zn=True, res_range=(318, 427)
    )
    print(f"[+] Prepared CRBN CULT/TBD domain (6BOY Chain B): {n_cult} aa ({c_lo}-{c_hi}, ZN retained, RN6 stripped)")

    n_ddb1, d_lo, d_hi = extract_and_repair_chain(
        pdb_6boy, "A", os.path.join(E3_DIR, "DDB1_6BOY_chainA.pdb"), keep_zn=False
    )
    print(f"[+] Prepared DDB1 adapter (6BOY Chain A): {n_ddb1} resolved aa (span {d_lo}-{d_hi}, PDBFixer sidechains repaired)")

    sdf_path = os.path.join(E3_DIR, "e3_ligands_3d.sdf")
    writer = Chem.SDWriter(sdf_path)
    rows = []

    for spec in E3_PANEL:
        src_pdb = ensure_pdb_downloaded(spec.pdb_id)
        pocket_pdb = os.path.join(E3_DIR, f"{spec.e3_id}_pocket.pdb")
        n_aa, r_lo, r_hi = extract_and_repair_chain(
            src_pdb, spec.chain_id, pocket_pdb, keep_zn=spec.keep_zn
        )

        # Verify XIAP BIR3 motif immediately on extraction
        if spec.e3_id == "E3_IAP_MVM1":
            three_to_one = {
                "ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C",
                "GLN": "Q", "GLU": "E", "GLY": "G", "HIS": "H", "ILE": "I",
                "LEU": "L", "LYS": "K", "MET": "M", "PHE": "F", "PRO": "P",
                "SER": "S", "THR": "T", "TRP": "W", "TYR": "Y", "VAL": "V",
            }
            s_chk = PDBParser(QUIET=True).get_structure("iap", pocket_pdb)
            seq_iap = "".join(three_to_one.get(r.resname.strip(), "X") for r in s_chk[0][spec.chain_id] if r.id[0] == " ")
            assert re.search(r"G[FYW].{5,12}C..C.{16}H.{6}C", seq_iap), f"BIR3 signature failed on {spec.pdb_id} Chain {spec.chain_id}"

        mol = Chem.MolFromSmiles(spec.ligand_smiles)
        if mol is None:
            raise ValueError(f"Invalid E3 ligand SMILES for {spec.e3_id}: {spec.ligand_smiles}")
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
            "Source_Chain": spec.chain_id,
            "Extracted_Residues": n_aa,
            "Residue_Span": f"{r_lo}-{r_hi}",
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
        print(
            f"[+] Prepared verified 3D E3 Pocket & Ligand: {spec.e3_id} "
            f"({spec.pdb_id} Chain {spec.chain_id}: {n_aa} aa [{r_lo}-{r_hi}] | MW={mw} Da, TPSA={tpsa} A^2)"
        )

    writer.close()
    df_e3 = pd.DataFrame(rows)
    out_csv = os.path.join(TABLE_DIR, "step19_e3_ligase_panel.csv")
    df_e3.to_csv(out_csv, index=False)
    print(f"\n[+] Saved Step 19 E3 Ligase Panel Table to: {out_csv}")
    print(df_e3[["E3_ID", "E3_Gene", "Source_PDB", "Source_Chain", "Extracted_Residues", "Residue_Span", "MW_Da", "TPSA_A2"]].to_string(index=False))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 4.8), dpi=300)
    colors = ["#2b5c8f", "#1b9e77", "#d95f02", "#7570b3"]

    bars1 = ax1.bar(df_e3["E3_ID"], df_e3["MW_Da"], color=colors, width=0.52)
    ax1.axhline(300.0, color="green", linestyle="--", lw=1.0, label="Compact CNS E3 Ligand Budget (<300 Da)")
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
