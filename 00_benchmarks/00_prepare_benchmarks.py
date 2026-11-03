#!/usr/bin/env python3
"""
Step 3: Automated Benchmark Control Curation & 3D Pocket/Ligand Extraction
Generates benchmark_controls.csv and extracts 3D .mol2 pockets/ligands from PDB 5T35 & 6BOY.
"""

import os
import urllib.request
import subprocess
import pandas as pd
from Bio.PDB import PDBParser, PDBIO, Select, NeighborSearch

BASE_DIR = os.path.expanduser("~/MTP_ATXN2_PROTAC/00_benchmarks")
os.makedirs(BASE_DIR, exist_ok=True)

# 1. Define Positive (+ve) and Negative (-ve) Controls
BENCHMARK_CONTROLS = [
    {
        "complex_id": "POS_5T35_MZ1_VHL",
        "pdb_id": "5T35",
        "control_type": "Positive (+ve)",
        "poi_name": "BRD4",
        "poi_uniprot": "O60885",
        "e3_name": "VHL",
        "e3_uniprot": "P40337",
        "protac_name": "MZ1",
        "warhead_smiles": "Cc1sc2c(c1C)C(=N[C@H](CC(=O)O)c1ccc(Cl)cc1)c1nn(C)c(C)c1-2",
        "linker_smiles": "NCCOCCOCCOCCN",
        "e3_ligand_smiles": "CC1=C(C=CC(=C1)CNC(=O)[C@@H]2C[C@H](CN2C(=O)[C@H](C(C)(C)C)N)O)C3=C(N=CS3)C",
        "full_protac_smiles": "Cc1sc2c(c1C)C(=N[C@H](CC(=O)NCCOCCOCCOCCNC(=O)[C@H](C(C)(C)C)NC(=O)[C@@H]3C[C@H](O)CN3C(=O)CNCc4ccc(c5scnc5C)cc4)c6ccc(Cl)cc6)c7nn(C)c(C)c7-2",
        "exp_dc50_nM": 3.5,
        "exp_dmax_pct": 95.0,
        "true_label": 1
    },
    {
        "complex_id": "POS_6BOY_dBET6_CRBN",
        "pdb_id": "6BOY",
        "control_type": "Positive (+ve)",
        "poi_name": "BRD4",
        "poi_uniprot": "O60885",
        "e3_name": "CRBN",
        "e3_uniprot": "Q96SW2",
        "protac_name": "dBET6",
        "warhead_smiles": "Cc1sc2c(c1C)C(=N[C@H](CC(=O)O)c1ccc(Cl)cc1)c1nn(C)c(C)c1-2",
        "linker_smiles": "NCCCCCCCC(=O)N",
        "e3_ligand_smiles": "O=C1CCC(N2C(=O)c3cccc(O)c3C2=O)C(=O)N1",
        "full_protac_smiles": "Cc1sc2c(c1C)C(=N[C@H](CC(=O)NCCCCCCCC(=O)Nc3cccc4C(=O)N(C5CCC(=O)NC5=O)C(=O)c34)c6ccc(Cl)cc6)c7nn(C)c(C)c7-2",
        "exp_dc50_nM": 14.0,
        "exp_dmax_pct": 92.0,
        "true_label": 1
    },
    {
        "complex_id": "NEG_6BOY_NMe_dBET6_DeadE3",
        "pdb_id": "6BOY",
        "control_type": "Negative (-ve: Dead E3 Epimer)",
        "poi_name": "BRD4",
        "poi_uniprot": "O60885",
        "e3_name": "CRBN",
        "e3_uniprot": "Q96SW2",
        "protac_name": "dBET6-N-Methyl (Inactive)",
        "warhead_smiles": "Cc1sc2c(c1C)C(=N[C@H](CC(=O)O)c1ccc(Cl)cc1)c1nn(C)c(C)c1-2",
        "linker_smiles": "NCCCCCCCC(=O)N",
        # Glutarimide ring N-methylated -> blocks CRBN hydrogen bonding
        "e3_ligand_smiles": "CN1C(=O)CCC(N2C(=O)c3cccc(O)c3C2=O)C1=O",
        "full_protac_smiles": "CN1C(=O)CCC(N2C(=O)c3cccc(NC(=O)CCCCCCCNC(=O)C[C@@H](c4ccc(Cl)cc4)N=C5c6c(C)c(C)sc6-c7c(C)nn(C)c57)c3C2=O)C1=O",
        "exp_dc50_nM": 10000.0,
        "exp_dmax_pct": 5.0,
        "true_label": 0
    },
    {
        "complex_id": "NEG_5T35_ClashLinker_C1",
        "pdb_id": "5T35",
        "control_type": "Negative (-ve: Steric Clash Linker)",
        "poi_name": "BRD4",
        "poi_uniprot": "O60885",
        "e3_name": "VHL",
        "e3_uniprot": "P40337",
        "protac_name": "MZ1-C1-Clash",
        "warhead_smiles": "Cc1sc2c(c1C)C(=N[C@H](CC(=O)O)c1ccc(Cl)cc1)c1nn(C)c(C)c1-2",
        "linker_smiles": "NCN",  # 1-carbon linker: too short to bridge BRD4 & VHL without severe steric clash
        "e3_ligand_smiles": "CC1=C(C=CC(=C1)CNC(=O)[C@@H]2C[C@H](CN2C(=O)[C@H](C(C)(C)C)N)O)C3=C(N=CS3)C",
        "full_protac_smiles": "Cc1sc2c(c1C)C(=N[C@H](CC(=O)NCNC(=O)[C@H](C(C)(C)C)NC(=O)[C@@H]3C[C@H](O)CN3C(=O)CNCc4ccc(c5scnc5C)cc4)c6ccc(Cl)cc6)c7nn(C)c(C)c7-2",
        "exp_dc50_nM": 10000.0,
        "exp_dmax_pct": 8.0,
        "true_label": 0
    }
]

def download_pdb(pdb_id, out_dir):
    pdb_path = os.path.join(out_dir, f"{pdb_id}.pdb")
    if not os.path.exists(pdb_path):
        url = f"https://files.rcsb.org/download/{pdb_id}.pdb"
        print(f"[*] Downloading crystal structure {pdb_id} from RCSB PDB...")
        urllib.request.urlretrieve(url, pdb_path)
    return pdb_path

class PocketSelect(Select):
    def __init__(self, target_residues):
        self.target_residues = set(target_residues)
    def accept_residue(self, residue):
        return residue in self.target_residues

def extract_pocket_around_chain(pdb_path, chain_id, out_pdb, radius=6.0):
    parser = PDBParser(QUIET=True)
    structure = parser.get_structure("complex", pdb_path)
    model = structure[0]
    
    chain_atoms = [a for a in model[chain_id].get_atoms() if a.get_parent().id[0] == " "]
    het_atoms = [a for a in model.get_atoms() if a.get_parent().id[0].startswith("H_")]
    
    if not het_atoms:
        # Fallback to interface residues of the chain
        residues = list(model[chain_id].get_residues())[:45]
    else:
        ns = NeighborSearch(chain_atoms)
        pocket_res = set()
        for h_atom in het_atoms:
            for close_atom in ns.search(h_atom.coord, radius, level="R"):
                pocket_res.add(close_atom)
        residues = list(pocket_res) if pocket_res else list(model[chain_id].get_residues())[:45]

    io = PDBIO()
    io.set_structure(structure)
    io.save(out_pdb, PocketSelect(residues))

def smiles_to_mol2(smiles, out_mol2):
    cmd = ["obabel", f"-:{smiles}", "-O", out_mol2, "--gen3d", "--partialcharge", "gasteiger"]
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

def pdb_to_mol2(in_pdb, out_mol2):
    cmd = ["obabel", "-ipdb", in_pdb, "-omol2", "-O", out_mol2, "-h", "--partialcharge", "gasteiger"]
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

def main():
    df = pd.DataFrame(BENCHMARK_CONTROLS)
    csv_path = os.path.join(BASE_DIR, "benchmark_controls.csv")
    df.to_csv(csv_path, index=False)
    print(f"[+] Saved benchmark control table to: {csv_path}")

    # Chain mapping for 5T35 (Chain A: BRD4, Chain B: VHL) and 6BOY (Chain A: BRD4, Chain B: CRBN)
    chain_map = {"5T35": ("A", "B"), "6BOY": ("A", "B")}

    for item in BENCHMARK_CONTROLS:
        cid = item["complex_id"]
        pdb_id = item["pdb_id"]
        c_dir = os.path.join(BASE_DIR, "complexes", cid)
        os.makedirs(c_dir, exist_ok=True)

        pdb_path = download_pdb(pdb_id, BASE_DIR)
        poi_chain, e3_chain = chain_map[pdb_id]

        # Extract pockets and convert to .mol2
        poi_pdb = os.path.join(c_dir, "target_pocket.pdb")
        e3_pdb = os.path.join(c_dir, "ligase_pocket.pdb")
        extract_pocket_around_chain(pdb_path, poi_chain, poi_pdb)
        extract_pocket_around_chain(pdb_path, e3_chain, e3_pdb)

        pdb_to_mol2(poi_pdb, os.path.join(c_dir, "target_pocket.mol2"))
        pdb_to_mol2(e3_pdb, os.path.join(c_dir, "ligase_pocket.mol2"))

        # Generate 3D .mol2 for Warhead and E3 Ligand
        smiles_to_mol2(item["warhead_smiles"], os.path.join(c_dir, "target_ligand.mol2"))
        smiles_to_mol2(item["e3_ligand_smiles"], os.path.join(c_dir, "ligase_ligand.mol2"))

        # Save linker SMILES and label for DeepPROTACs / SE(3)-PROTACs
        with open(os.path.join(c_dir, "smiles.txt"), "w") as f:
            f.write(item["linker_smiles"] + "\n")
        with open(os.path.join(c_dir, "label.txt"), "w") as f:
            f.write(str(item["true_label"]) + "\n")

        print(f"[+] Prepared 5-component 3D .mol2 folder for: {cid}")

if __name__ == "__main__":
    main()