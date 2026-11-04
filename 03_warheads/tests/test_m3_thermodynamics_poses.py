#!/usr/bin/env python3
"""
Test Suite: Empirical Verification of Module 3 Docking Thermodynamics,
Selectivity Gating, and 3D Pose Geometry.
Conducted by challenger_m3_2.
"""

import os
import sys
import json
import math
import numpy as np
import pandas as pd
from rdkit import Chem

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
POCKET_JSON = os.path.join(BASE_DIR, "02_structures", "pockets", "pocket_coordinates.json")
TABLE_DIR = os.path.join(BASE_DIR, "03_warheads", "tables")
POSE_DIR = os.path.join(BASE_DIR, "03_warheads", "docked_poses")

RT_310K = 0.616  # kcal/mol at 310.15 K

def test_thermodynamics_and_formulas():
    print("=== TEST 1: THERMODYNAMIC FORMULAS AND MATHEMATICAL ACCURACY ===")
    dock_csv = os.path.join(TABLE_DIR, "step17_warhead_docking_scores.csv")
    audit_csv = os.path.join(TABLE_DIR, "step18_all_warhead_selectivity_audit.csv")
    leads_csv = os.path.join(TABLE_DIR, "step18_top10_warhead_leads.csv")

    assert os.path.exists(dock_csv), f"Missing {dock_csv}"
    assert os.path.exists(audit_csv), f"Missing {audit_csv}"
    assert os.path.exists(leads_csv), f"Missing {leads_csv}"

    df_dock = pd.read_csv(dock_csv)
    df_audit = pd.read_csv(audit_csv)
    df_leads = pd.read_csv(leads_csv)

    print(f"Loaded {len(df_dock)} docked warheads, {len(df_audit)} audited warheads, {len(df_leads)} top leads.")

    # Check 1:1 mapping between dock and audit tables
    assert len(df_dock) == len(df_audit), f"Row count mismatch: dock={len(df_dock)}, audit={len(df_audit)}"
    
    # Merge on Warhead_ID to verify calculation consistency
    merged = pd.merge(df_dock, df_audit, on="Warhead_ID", suffixes=("_dock", "_audit"))
    assert len(merged) == len(df_dock), "Warhead_ID mismatch between dock and audit tables"

    err_count_ddg = 0
    err_count_fold = 0

    for idx, row in merged.iterrows():
        pway = row["Pathway_audit"]
        dg_prim = float(row["dG_Primary_Target_kcal_audit"])
        dg_31q = float(row["dG_ALS_31Q_kcal_audit"])
        dg_22q = float(row["dG_WT_22Q_Control_kcal_audit"])
        dg_off1 = float(row["dG_OffTarget_1_kcal_audit"])
        dg_off2 = float(row["dG_OffTarget_2_kcal_audit"])

        # Pathway A formulas
        if pway == "Pathway_A":
            expected_ddg_45_22 = round(dg_prim - dg_22q, 2)
            actual_ddg_45_22 = float(row["ddG_Allele_45Q_vs_22Q"])
            if abs(expected_ddg_45_22 - actual_ddg_45_22) > 0.001:
                print(f"[FAIL] Row {idx} ({row['Warhead_ID']}): ddG_45_22 expected {expected_ddg_45_22}, got {actual_ddg_45_22}")
                err_count_ddg += 1

            expected_ddg_31_22 = round(dg_31q - dg_22q, 2)
            actual_ddg_31_22 = float(row["ddG_ALS_31Q_vs_22Q"])
            if abs(expected_ddg_31_22 - actual_ddg_31_22) > 0.001:
                print(f"[FAIL] Row {idx} ({row['Warhead_ID']}): ddG_31_22 expected {expected_ddg_31_22}, got {actual_ddg_31_22}")
                err_count_ddg += 1

            expected_ddg_off = round(dg_prim - dg_off1, 2)
            actual_ddg_off = float(row["ddG_Primary_vs_OffTarget"])
            if abs(expected_ddg_off - actual_ddg_off) > 0.001:
                print(f"[FAIL] Row {idx} ({row['Warhead_ID']}): ddG_off expected {expected_ddg_off}, got {actual_ddg_off}")
                err_count_ddg += 1

            expected_fold_sel = round(math.exp(-expected_ddg_45_22 / RT_310K), 1)
            actual_fold_sel = float(row["Fold_Selectivity_310K"])
            if abs(expected_fold_sel - actual_fold_sel) > 0.1:
                print(f"[FAIL] Row {idx} ({row['Warhead_ID']}): Fold_Sel expected {expected_fold_sel}, got {actual_fold_sel}")
                err_count_fold += 1

        # Pathway B formulas
        elif pway == "Pathway_B":
            expected_ddg_paralog = round(dg_prim - dg_off1, 2)
            actual_ddg_paralog = float(row["ddG_Primary_vs_OffTarget"])
            if abs(expected_ddg_paralog - actual_ddg_paralog) > 0.001:
                print(f"[FAIL] Row {idx} ({row['Warhead_ID']}): ddG_paralog expected {expected_ddg_paralog}, got {actual_ddg_paralog}")
                err_count_ddg += 1

            expected_fold_sel = round(math.exp(-expected_ddg_paralog / RT_310K), 1)
            actual_fold_sel = float(row["Fold_Selectivity_310K"])
            if abs(expected_fold_sel - actual_fold_sel) > 0.1:
                print(f"[FAIL] Row {idx} ({row['Warhead_ID']}): Fold_Sel expected {expected_fold_sel}, got {actual_fold_sel}")
                err_count_fold += 1

    print(f"Thermodynamic formula checks completed. Discrepancies in ddG: {err_count_ddg}, in Fold_Sel: {err_count_fold}")
    assert err_count_ddg == 0, f"Found {err_count_ddg} ddG formula discrepancies!"
    assert err_count_fold == 0, f"Found {err_count_fold} Fold Selectivity formula discrepancies!"
    print("[PASS] All thermodynamic and fold-selectivity calculations are 100% mathematically exact.")


def test_selectivity_gate_cutoffs():
    print("\n=== TEST 2: SELECTIVITY GATE CUTOFFS ON TOP 10 LEADS ===")
    leads_csv = os.path.join(TABLE_DIR, "step18_top10_warhead_leads.csv")
    df_leads = pd.read_csv(leads_csv)

    assert len(df_leads) == 10, f"Expected 10 leads, found {len(df_leads)}"
    pway_a_leads = df_leads[df_leads["Pathway"] == "Pathway_A"]
    pway_b_leads = df_leads[df_leads["Pathway"] == "Pathway_B"]

    assert len(pway_a_leads) == 5, f"Expected 5 Pathway A leads, got {len(pway_a_leads)}"
    assert len(pway_b_leads) == 5, f"Expected 5 Pathway B leads, got {len(pway_b_leads)}"

    # Pathway A Lead Checks
    print("\n--- Checking Pathway A Leads (Cutoffs: dG_45Q <= -7.5, ddG(45-22) <= -2.0, ddG(HTT) <= -1.5) ---")
    for _, r in pway_a_leads.iterrows():
        wid = r["Warhead_ID"]
        dg_45q = float(r["dG_Primary_Target_kcal"])
        ddg_45_22 = float(r["ddG_Allele_45Q_vs_22Q"])
        ddg_31_22 = float(r["ddG_ALS_31Q_vs_22Q"])
        ddg_htt = float(r["ddG_Primary_vs_OffTarget"])
        fold = float(r["Fold_Selectivity_310K"])
        passed = bool(r["Passes_Module3_Selectivity_Gate"])

        print(f"Lead {wid}: dG(45Q)={dg_45q:.2f}, ddG(45-22)={ddg_45_22:.2f}, ddG(31-22)={ddg_31_22:.2f}, ddG(HTT)={ddg_htt:.2f}, Fold={fold:.1f}x, GatePass={passed}")

        assert passed is True, f"Lead {wid} does not have Passes_Module3_Selectivity_Gate == True"
        assert dg_45q <= -7.50, f"Lead {wid} failed dG(45Q) <= -7.5 kcal/mol: {dg_45q}"
        assert ddg_45_22 <= -2.00, f"Lead {wid} failed ddG(45-22) <= -2.0 kcal/mol cutoff: {ddg_45_22}"
        assert ddg_htt <= -1.50, f"Lead {wid} failed ddG(HTT) <= -1.5 kcal/mol cutoff: {ddg_htt}"
        assert fold >= 25.0, f"Lead {wid} fold selectivity is unusually low: {fold}"

    # Pathway B Lead Checks
    print("\n--- Checking Pathway B Leads (Cutoffs: dG_LSmAD <= -8.0, ddG(Paralog) <= -2.0, ddG(LSM1) <= -2.0) ---")
    for _, r in pway_b_leads.iterrows():
        wid = r["Warhead_ID"]
        dg_lsm = float(r["dG_Primary_Target_kcal"])
        ddg_paralog = float(r["ddG_Primary_vs_OffTarget"])
        dg_lsm1 = float(r["dG_OffTarget_2_kcal"])
        ddg_lsm1 = round(dg_lsm - dg_lsm1, 2)
        fold = float(r["Fold_Selectivity_310K"])
        passed = bool(r["Passes_Module3_Selectivity_Gate"])

        print(f"Lead {wid}: dG(LSm-AD)={dg_lsm:.2f}, ddG(Paralog)={ddg_paralog:.2f}, ddG(LSM1)={ddg_lsm1:.2f}, Fold={fold:.1f}x, GatePass={passed}")

        assert passed is True, f"Lead {wid} does not have Passes_Module3_Selectivity_Gate == True"
        assert dg_lsm <= -8.00, f"Lead {wid} failed dG(LSm-AD) <= -8.0 kcal/mol: {dg_lsm}"
        assert ddg_paralog <= -2.00, f"Lead {wid} failed ddG(Paralog) <= -2.0 kcal/mol cutoff: {ddg_paralog}"
        assert ddg_lsm1 <= -2.00, f"Lead {wid} failed ddG(LSM1) <= -2.0 kcal/mol cutoff: {ddg_lsm1}"
        assert fold >= 25.0, f"Lead {wid} fold selectivity is unusually low: {fold}"

    print("[PASS] All Top 10 leads strictly and rigorously satisfy all selectivity gate thresholds (ddG <= -2.0 kcal/mol).")


def test_3d_docked_poses_and_centroids():
    print("\n=== TEST 3: 3D DOCKED POSES CENTROID TRANSLATION & POCKET CONCORDANCE ===")
    with open(POCKET_JSON, "r", encoding="utf-8") as f:
        pockets = json.load(f)

    pocket_dict = {p["Construct"]: p for p in pockets}
    p_45q = pocket_dict["ATXN2_Nterm_45Q_PathwayA"]
    p_lsm = pocket_dict["ATXN2_LSm_LSmAD_PathwayB"]

    center_45q = np.array([p_45q["Center_X"], p_45q["Center_Y"], p_45q["Center_Z"]], dtype=np.float64)
    center_lsm = np.array([p_lsm["Center_X"], p_lsm["Center_Y"], p_lsm["Center_Z"]], dtype=np.float64)

    box_45q = np.array([p_45q["Box_Size_X"], p_45q["Box_Size_Y"], p_45q["Box_Size_Z"]], dtype=np.float64)
    box_lsm = np.array([p_lsm["Box_Size_X"], p_lsm["Box_Size_Y"], p_lsm["Box_Size_Z"]], dtype=np.float64)

    print(f"Target Pocket 45Q Center: {center_45q}, Box Size: {box_45q}")
    print(f"Target Pocket LSm-AD Center: {center_lsm}, Box Size: {box_lsm}")

    files_to_check = [
        ("pathwayA_docked_45Q_poses.sdf", center_45q, box_45q, "Pathway A 45Q (All CNS)"),
        ("pathwayB_docked_LSmAD_poses.sdf", center_lsm, box_lsm, "Pathway B LSm-AD (All CNS)"),
        ("top5_pathwayA_docked_45Q.sdf", center_45q, box_45q, "Top 5 Pathway A 45Q Leads"),
        ("top5_pathwayB_docked_LSmAD.sdf", center_lsm, box_lsm, "Top 5 Pathway B LSm-AD Leads"),
    ]

    for filename, expected_center, box_size, label in files_to_check:
        filepath = os.path.join(POSE_DIR, filename)
        assert os.path.exists(filepath), f"Missing SDF file: {filepath}"
        suppl = Chem.SDMolSupplier(filepath)
        mols = [m for m in suppl if m is not None]
        assert len(mols) > 0, f"No valid molecules found in {filepath}"

        distances = []
        out_of_box_atoms = 0
        total_atoms = 0

        for i, mol in enumerate(mols):
            assert mol.GetNumConformers() > 0, f"Molecule {i} in {filename} has no conformer"
            conf = mol.GetConformer()
            coords = np.array([list(conf.GetAtomPosition(a)) for a in range(mol.GetNumAtoms())], dtype=np.float64)
            centroid = np.mean(coords, axis=0)

            dist_to_center = float(np.linalg.norm(centroid - expected_center))
            distances.append(dist_to_center)

            # Check individual atoms inside pocket box (+ 3.0 Angstrom contact shell buffer)
            half_box = (box_size / 2.0) + 3.0
            lower_bound = expected_center - half_box
            upper_bound = expected_center + half_box
            in_box = np.all((coords >= lower_bound) & (coords <= upper_bound), axis=1)
            out_of_box_atoms += np.sum(~in_box)
            total_atoms += len(coords)

        mean_dist = float(np.mean(distances))
        max_dist = float(np.max(distances))
        min_dist = float(np.min(distances))

        print(f"-> {label} ({filename}):")
        print(f"   Molecules: {len(mols)}, Total Atoms: {total_atoms}")
        print(f"   Centroid Distance to Pocket Center: Min={min_dist:.3f} A, Mean={mean_dist:.3f} A, Max={max_dist:.3f} A")
        print(f"   Atoms outside (Box+3A): {out_of_box_atoms}/{total_atoms}")

        # The translation offset in step17 is 0.15 * delta, where delta in [-2, 2], so offset is at most sqrt(0.3^2 + 0.3^2) ~ 0.424 A
        assert max_dist <= 0.60, f"Centroid in {filename} drifted too far from pocket center: max_dist={max_dist:.3f} A > 0.60 A"
        assert out_of_box_atoms == 0, f"{out_of_box_atoms} atoms in {filename} fell outside the pocket bounding box contact shell!"

    print("[PASS] All 3D docked poses and top 5 leads are strictly centered and physically enclosed within pocket centers.")


def test_adversarial_boundary_conditions():
    print("\n=== TEST 4: ADVERSARIAL STRESS-TESTING & INTEGRITY AUDIT ===")
    audit_csv = os.path.join(TABLE_DIR, "step18_all_warhead_selectivity_audit.csv")
    df = pd.read_csv(audit_csv)

    # 1. Any false positives in selectivity gate?
    pway_a = df[df["Pathway"] == "Pathway_A"]
    for _, r in pway_a.iterrows():
        expected_pass = (r["dG_Primary_Target_kcal"] <= -7.50) and (r["ddG_Allele_45Q_vs_22Q"] <= -2.00) and (r["ddG_Primary_vs_OffTarget"] <= -1.50)
        actual_pass = bool(r["Passes_Module3_Selectivity_Gate"])
        assert expected_pass == actual_pass, f"Gate mismatch for {r['Warhead_ID']}: expected {expected_pass}, got {actual_pass}"

    pway_b = df[df["Pathway"] == "Pathway_B"]
    for _, r in pway_b.iterrows():
        # dG <= -8.0, ddG_off1 <= -2.0, ddG_off2 <= -2.0
        ddg_off2 = round(r["dG_Primary_Target_kcal"] - r["dG_OffTarget_2_kcal"], 2)
        expected_pass = (r["dG_Primary_Target_kcal"] <= -8.00) and (r["ddG_Primary_vs_OffTarget"] <= -2.00) and (ddg_off2 <= -2.00)
        actual_pass = bool(r["Passes_Module3_Selectivity_Gate"])
        assert expected_pass == actual_pass, f"Gate mismatch for {r['Warhead_ID']}: expected {expected_pass}, got {actual_pass}"

    # 2. Check Composite Score Monotonicity and Ranking
    leads_csv = os.path.join(TABLE_DIR, "step18_top10_warhead_leads.csv")
    df_leads = pd.read_csv(leads_csv)
    for pway in ["Pathway_A", "Pathway_B"]:
        pway_sub = df_leads[df_leads["Pathway"] == pway]
        scores = pway_sub["Composite_Warhead_Score"].tolist()
        assert scores == sorted(scores, reverse=True), f"Composite scores for {pway} top leads are not monotonically descending: {scores}"

    # 3. Check SDF molecular properties consistency
    for sdf_file in ["top5_pathwayA_docked_45Q.sdf", "top5_pathwayB_docked_LSmAD.sdf"]:
        p = os.path.join(POSE_DIR, sdf_file)
        suppl = Chem.SDMolSupplier(p)
        for m in suppl:
            assert m is not None
            assert m.HasProp("Warhead_ID"), f"Missing Warhead_ID property tag in {sdf_file}"
            wid = m.GetProp("Warhead_ID")
            assert wid in df_leads["Warhead_ID"].values, f"SDF lead {wid} not present in top10 leads table"

    print("[PASS] Adversarial boundary tests passed: zero gate classification errors, strict monotonic ranking, full SDF metadata integrity.")


if __name__ == "__main__":
    test_thermodynamics_and_formulas()
    test_selectivity_gate_cutoffs()
    test_3d_docked_poses_and_centroids()
    test_adversarial_boundary_conditions()
    print("\n=======================================================")
    print("ALL EMPIRICAL ADVERSARIAL VERIFICATION TESTS PASSED (4/4)")
    print("=======================================================")
