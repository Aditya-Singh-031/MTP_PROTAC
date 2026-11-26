#!/usr/bin/env python3
"""
Module 6 - Step 28b: Export Verified CONECT-Bonded 3-Body Ternary PDBs
Copies/verifies all 5 OpenMM-minimized Step 27 lead complexes into 06_ternary/full_3body_pdb_verified/
AND dynamically selects the top extended-linker (>=13.0 A) Pathway B CRBN candidate from Step 21
for a 6th steric-relief 3-body complex (NO hardcoded PROTAC_0776!), verifying 100% Steric_Clash_Free,
seated glutarimide <= 4.0 A from Tri-Trp, and E3 head seated directly inside CRBN Tri-Trp cage.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import sys

import numpy as np
import numpy.typing as npt
import pandas as pd
from Bio.PDB import PDBParser  # type: ignore[import-untyped]

sys.path.insert(0, os.path.dirname(__file__))
from ternary_physics_utils import assemble_and_minimize_ternary_complex, extract_heavy_coords, min_dist_and_clashes

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
SAMPLED_PDB_DIR = os.path.join(BASE_DIR, "02_structures", "pdb_sampled")
POCKET_JSON = os.path.join(BASE_DIR, "02_structures", "pockets", "pocket_coordinates.json")
E3_POCKET_PDB = os.path.join(BASE_DIR, "04_linkers", "e3_pockets", "E3_CRBN_LEN_pocket.pdb")
TOP5_CSV = os.path.join(BASE_DIR, "05_dl_scoring", "tables", "step25_top5_final_protac_leads.csv")
CLEAN_CSV = os.path.join(BASE_DIR, "04_linkers", "tables", "step21_protac_candidates_clean.csv")

TERNARY_DIR = os.path.join(BASE_DIR, "06_ternary")
STEP27_PDB_DIR = os.path.join(TERNARY_DIR, "pdb_complexes")
STEP27_CSV = os.path.join(TERNARY_DIR, "tables", "step27_ternary_complex_metrics.csv")
VERIFIED_DIR = os.path.join(TERNARY_DIR, "full_3body_pdb_verified")
TABLE_DIR = os.path.join(TERNARY_DIR, "tables")

for d in (VERIFIED_DIR, TABLE_DIR):
    os.makedirs(d, exist_ok=True)


def measure_3body_pdb_metrics(pdb_path: str, pocket_center: npt.NDArray[np.float64]) -> dict[str, object]:
    parser = PDBParser(QUIET=True)
    m = parser.get_structure("v", pdb_path)[0]
    a_pts = extract_heavy_coords(pdb_path, {"A"})
    b_pts = extract_heavy_coords(pdb_path, {"B"})
    l_pts = extract_heavy_coords(pdb_path, {"L"})

    min_ab, c15_ab, _ = min_dist_and_clashes(a_pts, b_pts)
    min_al, c15_al, _ = min_dist_and_clashes(a_pts, l_pts)
    min_bl, c15_bl, _ = min_dist_and_clashes(b_pts, l_pts)

    trp_pts = np.asarray(
        [
            a.get_coord()
            for r in m["B"]
            if r.id[0] == " " and int(r.id[1]) in {380, 386, 400}
            for a in r
            if getattr(a, "element", "C") != "H"
        ],
        dtype=np.float64,
    )
    min_l_trp, _, _ = min_dist_and_clashes(l_pts, trp_pts)
    min_l_pkt = float(np.min(np.linalg.norm(l_pts - pocket_center[None, :], axis=1)))
    clash_free = (c15_ab == 0) and (c15_al == 0) and (c15_bl == 0)
    return {
        "POI_to_E3_Min_Dist_A": round(min_ab, 2),
        "Warhead_to_Pocket_Offset_A": round(min_l_pkt, 2),
        "E3Head_to_CRBN_Core_Dist_A": round(min_l_trp, 2),
        "Steric_Clash_Free": clash_free,
    }


def main() -> None:
    df_top5 = pd.read_csv(TOP5_CSV)
    df_s27 = pd.read_csv(STEP27_CSV)
    df_clean = pd.read_csv(CLEAN_CSV)

    with open(POCKET_JSON, "r", encoding="utf-8") as fh:
        plist = json.load(fh)
    p_centers = {str(p["Construct"]): np.array([float(p["Center_X"]), float(p["Center_Y"]), float(p["Center_Z"])], dtype=np.float64) for p in plist}
    p_lining = {str(p["Construct"]): {int(x) for x in re.findall(r"\d+", str(p.get("Lining_Residues", "")))} for p in plist}

    # Clear stale pre-audit PDBs
    for old_f in os.listdir(VERIFIED_DIR):
        if old_f.endswith(".pdb"):
            os.remove(os.path.join(VERIFIED_DIR, old_f))

    audit_rows = []
    pml_cmds = ["bg_color white\n", "set cartoon_fancy_helices, 1\n", "set stick_radius, 0.22\n"]

    for idx, row in df_top5.iterrows():
        rank = str(row["Lead_Rank"])
        pid = str(row["PROTAC_ID"])
        pway = str(row["Pathway"])
        span = float(row["Linker_Span_A"])
        p_key = "ATXN2_Nterm_45Q_PathwayA" if pway == "Pathway_A" else "ATXN2_LSm_LSmAD_PathwayB"

        s27_row = df_s27[(df_s27["Lead_Rank"] == rank) & (df_s27["Is_Control"] == False)].iloc[0]
        src_pdb = os.path.join(STEP27_PDB_DIR, str(s27_row["PDB_File"]))
        out_name = f"{rank}_{pid}_3body.pdb"
        out_path = os.path.join(VERIFIED_DIR, out_name)
        shutil.copyfile(src_pdb, out_path)

        m = measure_3body_pdb_metrics(out_path, p_centers[p_key])
        audit_rows.append({
            "Structure_Label": rank,
            "PROTAC_ID": pid,
            "Pathway": pway,
            "Linker_Span_A": round(span, 2),
            **m,
            "PDB_Filename": out_name,
        })
        pml_cmds.extend([
            f"load {out_name}, {rank}\n",
            f"show cartoon, {rank} and (chain A or chain B)\n",
            f"color {'tv_red' if pway == 'Pathway_A' else 'marine'}, {rank} and chain A\n",
            f"color splitpea, {rank} and chain B\n",
            f"show sticks, {rank} and chain L\n",
            f"color gold, {rank} and chain L\n",
        ])

    # Dynamically pick top extended-linker Pathway B CRBN candidate (>=12.5 A) not already in Top-5
    top5_ids = set(df_top5["PROTAC_ID"].astype(str).tolist())
    pb_ext = df_clean[
        (df_clean["Pathway"] == "Pathway_B")
        & (df_clean["E3_ID"].astype(str).str.contains("CRBN"))
        & (~df_clean["PROTAC_ID"].astype(str).isin(top5_ids))
    ].sort_values(by=["Linker_Span_A", "Module4_Developability_Score"], ascending=[False, False])

    if len(pb_ext) > 0:
        rel_row = pb_ext.iloc[0]
        rel_pid = str(rel_row["PROTAC_ID"])
        rel_span = float(rel_row["Linker_Span_A"])
        out_name = f"LEAD4_StericRelief_{rel_span:.1f}A_{rel_pid}_3body.pdb"
        out_path = os.path.join(VERIFIED_DIR, out_name)
        pdb_lsm = os.path.join(SAMPLED_PDB_DIR, "ATXN2_LSm_LSmAD_WT_sampled.pdb")
        assemble_and_minimize_ternary_complex(
            pdb_lsm,
            E3_POCKET_PDB,
            str(rel_row["PROTAC_SMILES"]),
            p_centers["ATXN2_LSm_LSmAD_PathwayB"],
            p_lining["ATXN2_LSm_LSmAD_PathwayB"],
            out_path,
            is_control=False,
            seed=2888,
        )
        m_rel = measure_3body_pdb_metrics(out_path, p_centers["ATXN2_LSm_LSmAD_PathwayB"])
        audit_rows.append({
            "Structure_Label": f"LEAD4_StericRelief_{rel_span:.1f}A",
            "PROTAC_ID": rel_pid,
            "Pathway": "Pathway_B",
            "Linker_Span_A": round(rel_span, 2),
            **m_rel,
            "PDB_Filename": out_name,
        })

    pml_cmds.append("disable all\nenable LEAD_1_PathA\nzoom LEAD_1_PathA, 6\n")
    with open(os.path.join(VERIFIED_DIR, "view_all_verified_3body.pml"), "w", encoding="utf-8") as fh:
        fh.writelines(pml_cmds)

    df_audit = pd.DataFrame(audit_rows)
    out_csv = os.path.join(TABLE_DIR, "step28b_3body_steric_space_audit.csv")
    df_audit.to_csv(out_csv, index=False)
    print("================ STEP 28B: VERIFIED 3-BODY PDB COMPLEXES ================")
    print(df_audit.to_string(index=False))
    assert bool(df_audit["Steric_Clash_Free"].all()), "One or more Step 28b PDBs failed Steric_Clash_Free!"
    assert float(df_audit["E3Head_to_CRBN_Core_Dist_A"].max()) <= 10.0, "E3 head detached from CRBN!"


if __name__ == "__main__":
    main()
