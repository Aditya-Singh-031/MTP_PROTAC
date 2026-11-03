#!/usr/bin/env python3
"""
Module 2 - Step 14: 3D Surface Accessibility (SASA) & Pocket Distance Audit of Target Lysines
Uses Shrake-Rupley 3D atomic SASA on ATXN2_Nterm_45Q and ATXN2_LSm_LSmAD_WT,
and computes exact 3D Euclidean distances (A) from each Lysine to the binding pocket center.
"""

import os
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from Bio.PDB import PDBParser  # type: ignore[import-untyped]
from Bio.PDB.SASA import ShrakeRupley  # type: ignore[import-untyped]

BASE_DIR = os.path.expanduser("~/MTP_ATXN2_PROTAC")
STRUCT_DIR = os.path.join(BASE_DIR, "02_structures")
SAMPLED_PDB_DIR = os.path.join(STRUCT_DIR, "pdb_sampled")
POCKET_DIR = os.path.join(STRUCT_DIR, "pockets")
TABLE_DIR = os.path.join(STRUCT_DIR, "tables")
PLOT_DIR = os.path.join(BASE_DIR, "07_plots")

MAX_LYSINE_SASA_A2 = 205.0  # Gly-Lys-Gly reference max SASA in A^2


def audit_lysines_in_structure(
    pdb_path: str, construct_label: str, pocket_center: tuple[float, float, float], is_45q_shifted: bool
) -> list[dict[str, object]]:
    parser = PDBParser(QUIET=True)
    struct = parser.get_structure(construct_label, pdb_path)

    sr = ShrakeRupley(probe_radius=1.40, n_points=100)
    sr.compute(struct, level="R")

    p_vec = np.asarray(pocket_center, dtype=np.float64)
    rows: list[dict[str, object]] = []

    for res in struct.get_residues():
        rname = str(getattr(res, "resname", "")).strip()
        if rname != "LYS":
            continue
        pos_3d = int(getattr(res, "id")[1])
        pos_wt = (pos_3d - 23) if (is_45q_shifted and pos_3d > 166) else pos_3d
        sasa_val = float(getattr(res, "sasa", 0.0))
        rel_sasa = min(1.0, sasa_val / MAX_LYSINE_SASA_A2)

        # Get NZ (epsilon-amino group) coordinates if present, else CA
        if "NZ" in res:
            k_coord = np.asarray(res["NZ"].get_coord(), dtype=np.float64)
        else:
            k_coord = np.asarray(res["CA"].get_coord(), dtype=np.float64)

        dist_to_pocket = float(np.linalg.norm(k_coord - p_vec))
        is_exposed = sasa_val >= 45.0
        in_catalytic_zone = (8.0 <= dist_to_pocket <= 35.0) and is_exposed

        rows.append({
            "Construct": construct_label,
            "Lysine_WT_ID": f"K{pos_wt}",
            "Pos_WT_22Q": pos_wt,
            "Pos_in_3D_PDB": pos_3d,
            "SASA_3D_A2": round(sasa_val, 2),
            "Relative_SASA": round(rel_sasa, 3),
            "Dist_to_Pocket_Center_A": round(dist_to_pocket, 2),
            "Solvent_Exposed": is_exposed,
            "Passes_Ub_Catalytic_Gate": in_catalytic_zone,
        })

    return rows


def main() -> None:
    json_path = os.path.join(POCKET_DIR, "pocket_coordinates.json")
    with open(json_path, "r", encoding="utf-8") as f:
        pocket_list = json.load(f)

    pockets_by_name: dict[str, tuple[float, float, float]] = {}
    for p in pocket_list:
        cname = str(p["Construct"])
        pockets_by_name[cname] = (
            float(p["Center_X"]),
            float(p["Center_Y"]),
            float(p["Center_Z"]),
        )

    pdb_45q = os.path.join(SAMPLED_PDB_DIR, "ATXN2_Nterm_45Q_sampled.pdb")
    pdb_lsm = os.path.join(SAMPLED_PDB_DIR, "ATXN2_LSm_LSmAD_WT_sampled.pdb")

    rows_a = audit_lysines_in_structure(
        pdb_45q, "PathwayA_Nterm_45Q", pockets_by_name["ATXN2_Nterm_45Q_PathwayA"], is_45q_shifted=True
    )
    rows_b = audit_lysines_in_structure(
        pdb_lsm, "PathwayB_LSm_LSmAD", pockets_by_name["ATXN2_LSm_LSmAD_PathwayB"], is_45q_shifted=False
    )

    df_sasa = pd.DataFrame(rows_a + rows_b)
    out_csv = os.path.join(TABLE_DIR, "step14_lysine_3d_sasa_audit.csv")
    df_sasa.to_csv(out_csv, index=False)

    n_pass = int(df_sasa["Passes_Ub_Catalytic_Gate"].sum())
    print(f"[+] Audited {len(df_sasa)} 3D Lysine (K) residues across Pathway A & Pathway B.")
    print(f"[+] Validation Gate Check: {n_pass} Lysines pass SASA >= 45 A^2 & Catalytic Distance (8-35 A) [Gate requires >= 3].")
    print(f"[+] Saved Step 14 3D SASA Table to: {out_csv}\n")
    print(df_sasa.to_string(index=False))

    # Plot 3D SASA vs. Distance to Binding Pocket Center
    fig, ax = plt.subplots(figsize=(10.5, 5.5), dpi=300)
    ax.axvspan(10.0, 28.0, color="#66a61e", alpha=0.15, label="Optimal E2/E3 Ubiquitin Transfer Zone (10–28 Å)")
    ax.axhline(45.0, color="crimson", linestyle="--", lw=1.0, label="Minimum Solvent Exposure Threshold (45 Å²)")

    for label, col, marker in [
        ("PathwayA_Nterm_45Q", "#e31a1c", "D"),
        ("PathwayB_LSm_LSmAD", "#1f78b4", "o"),
    ]:
        sub = df_sasa[df_sasa["Construct"] == label]
        ax.scatter(
            sub["Dist_to_Pocket_Center_A"],
            sub["SASA_3D_A2"],
            color=col,
            marker=marker,
            s=80,
            alpha=0.9,
            label=label,
        )
        for _, r in sub.iterrows():
            ax.annotate(
                f"{r['Lysine_WT_ID']}\n({r['Dist_to_Pocket_Center_A']}Å)",
                (float(r["Dist_to_Pocket_Center_A"]), float(r["SASA_3D_A2"])),
                textcoords="offset points",
                xytext=(0, 7),
                ha="center",
                fontsize=7.5,
                fontweight="bold",
            )

    ax.set_title("Step 14: 3D Shrake-Rupley Surface Accessibility (SASA) vs. Distance to Warhead Pocket", fontweight="bold")
    ax.set_xlabel("3D Euclidean Distance from Pocket Center to Lysine NZ (Å)")
    ax.set_ylabel("3D Solvent Accessible Surface Area — SASA (Å²)")
    ax.set_ylim(0, max(240.0, float(df_sasa["SASA_3D_A2"].max()) * 1.18))
    ax.legend(loc="upper right", fontsize=8.5)
    plt.tight_layout()

    out_plot = os.path.join(PLOT_DIR, "step14_lysine_3d_sasa_distance.png")
    plt.savefig(out_plot)
    print(f"\n[+] Saved Step 14 3D SASA & Distance Plot to: {out_plot}")


if __name__ == "__main__":
    main()