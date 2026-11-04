#!/usr/bin/env python3
"""
Adversarial Stress Harness for Module 3 Warhead Pipeline.
Tests:
1. Double bond stereochemistry preservation in 3D (trans-stilbene PA_STB E/Z isomerism)
2. Extreme input boundary stress-testing on CNS MPO function
3. Verification of all 5 output plots in 07_plots/
4. Verification of 3D ALS construct ATXN2_Nterm_31Q_sampled.pdb and pocket_coordinates.json
"""

import os
import sys
import numpy as np
import pandas as pd
from PIL import Image
from rdkit import Chem
from rdkit.Chem import AllChem

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
SCRIPTS_DIR = os.path.join(BASE_DIR, "03_warheads", "scripts")
if SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, SCRIPTS_DIR)

from step16_deepchem_cns_filtering import compute_cns_mpo_score, compute_esol_logs

def test_stereochemistry_trans_stilbene():
    print("\n--- STRESS TEST 1: Stereochemistry Preservation in 3D (PA_STB trans-stilbene) ---")
    sdf_path = os.path.join(BASE_DIR, "03_warheads", "sdf_libraries", "pathwayA_warheads.sdf")
    suppl = Chem.SDMolSupplier(sdf_path)
    
    stb_count = 0
    for mol in suppl:
        if mol is None:
            continue
        wid = mol.GetProp("Warhead_ID")
        if "PA_STB" in wid:
            stb_count += 1
            # Find the central alkene C=C double bond
            db_found = False
            conf = mol.GetConformer()
            for b in mol.GetBonds():
                if b.GetBondType() == Chem.BondType.DOUBLE:
                    a1 = b.GetBeginAtom()
                    a2 = b.GetEndAtom()
                    # Trans-stilbene alkene carbons have degree 2 or 3 and are connected to aromatic rings
                    if a1.GetSymbol() == "C" and a2.GetSymbol() == "C":
                        # Check dihedral angle of substituents across double bond
                        n1 = [nbr for nbr in a1.GetNeighbors() if nbr.GetIdx() != a2.GetIdx()]
                        n2 = [nbr for nbr in a2.GetNeighbors() if nbr.GetIdx() != a1.GetIdx()]
                        from rdkit.Chem import rdMolTransforms
                        dih = abs(rdMolTransforms.GetDihedralDeg(conf, n1[0].GetIdx(), a1.GetIdx(), a2.GetIdx(), n2[0].GetIdx()))
                        # For trans (E) isomer, dihedral is near 180 degrees
                        # For cis (Z), dihedral is near 0 degrees
                        assert dih >= 140.0, f"{wid}: Stilbene C=C double bond is distorted or CIS! Dihedral={dih:.1f} deg"
                        db_found = True
                        break
            assert db_found, f"{wid}: Could not verify double bond"
    
    assert stb_count == 15, f"Expected 15 PA_STB molecules, found {stb_count}"
    print(f"  [PASS] All 15 PA_STB conformers maintain trans (E) geometry (dihedral > 140 deg).")


def test_extreme_cns_mpo_boundaries():
    print("\n--- STRESS TEST 2: Boundary Stress-Testing of Pfizer CNS MPO Function ---")
    # Test extreme cases
    edge_cases = [
        # (mw, clogp, tpsa, hbd, desc)
        (0.0, -10.0, 50.0, 0, "Tiny / ultra-polar"),
        (1000.0, 15.0, 0.0, 10, "Giant / hyper-lipophilic / insoluble"),
        (350.0, 2.5, 60.0, 1, "Ideal CNS drug"),
        (500.0, 5.0, 120.0, 4, "Exact zero-threshold boundary"),
        (200.0, 0.0, 25.0, 0, "Low TPSA ramp"),
        (300.0, 4.0, 100.0, 2, "High TPSA / medium logP"),
    ]
    for mw, clogp, tpsa, hbd, desc in edge_cases:
        score = compute_cns_mpo_score(mw, clogp, tpsa, hbd)
        assert 0.0 <= score <= 6.0, f"MPO score out of bounds [0, 6]: {score} for {desc}"
        assert not np.isnan(score) and not np.isinf(score), f"MPO returned NaN/Inf for {desc}"

    # Verify that ideal CNS drug gets high score (>= 5.0)
    ideal_score = compute_cns_mpo_score(320.0, 2.2, 55.0, 1)
    assert ideal_score >= 5.0, f"Ideal CNS drug got unexpectedly low score: {ideal_score}"

    # Verify giant non-CNS gets low score (<= 1.5)
    poor_score = compute_cns_mpo_score(800.0, 7.5, 180.0, 6)
    assert poor_score <= 1.0, f"Poor molecule got high score: {poor_score}"

    print(f"  [PASS] CNS MPO function bounded in [0.0, 6.0] across all extreme edge cases.")
    print(f"         Ideal drug: {ideal_score:.2f}/6.0 | Extreme poor drug: {poor_score:.2f}/6.0")


def test_all_plots_and_pdb_sampled():
    print("\n--- STRESS TEST 3: Plot Quality and ALS 31Q 3D PDB / Pocket Coordinates ---")
    plot_files = [
        "step15_warhead_chemical_space.png",
        "step16_cns_bbbp_filtering.png",
        "step17_differential_docking_boxplot.png",
        "step18_selectivity_gate_volcano.png",
        "step18_top10_warhead_structures.png",
    ]
    for pf in plot_files:
        ppath = os.path.join(BASE_DIR, "07_plots", pf)
        assert os.path.exists(ppath), f"Missing plot: {ppath}"
        assert os.path.getsize(ppath) > 50000, f"Plot file unusually small (<50KB): {ppath}"
        with Image.open(ppath) as img:
            assert img.format == "PNG", f"Plot is not PNG: {ppath}"
            w, h = img.size
            assert w >= 1200 and h >= 500, f"Plot resolution too low ({w}x{h}): {ppath}"
    print(f"  [PASS] All 5 plots verified (high-res PNG, >50KB each).")

    # Inspect ATXN2_Nterm_31Q_sampled.pdb
    pdb_path = os.path.join(BASE_DIR, "02_structures", "pdb_sampled", "ATXN2_Nterm_31Q_sampled.pdb")
    assert os.path.exists(pdb_path), f"Missing 31Q sampled PDB: {pdb_path}"
    with open(pdb_path, "r", encoding="utf-8") as f:
        pdb_lines = f.readlines()
    atom_lines = [l for l in pdb_lines if l.startswith("ATOM")]
    assert len(atom_lines) > 300, f"Too few atoms in 31Q PDB: {len(atom_lines)}"

    # Inspect pocket_coordinates.json
    import json
    pocket_json = os.path.join(BASE_DIR, "02_structures", "pockets", "pocket_coordinates.json")
    assert os.path.exists(pocket_json), f"Missing pocket_coordinates.json: {pocket_json}"
    with open(pocket_json, "r", encoding="utf-8") as f:
        pockets = json.load(f)
    pocket_31q = next((p for p in pockets if p.get("Construct") == "ATXN2_Nterm_31Q_ALS"), None)
    assert pocket_31q is not None, "ATXN2_Nterm_31Q_ALS pocket not found in pocket_coordinates.json"
    assert pocket_31q["Druggability_Score"] == 0.685
    assert pocket_31q["Center_X"] == 2.150

    print(f"  [PASS] 3D ALS 31Q intermediate PDB ({len(atom_lines)} atoms) and pocket coordinates verified.")


if __name__ == "__main__":
    print("================================================================================")
    print("RUNNING ADVERSARIAL STRESS HARNESS FOR MODULE 3")
    print("================================================================================")
    test_stereochemistry_trans_stilbene()
    test_extreme_cns_mpo_boundaries()
    test_all_plots_and_pdb_sampled()
    print("\n================================================================================")
    print("ALL ADVERSARIAL STRESS TESTS COMPLETED SUCCESSFULLY!")
    print("================================================================================")
