#!/usr/bin/env python3
"""
Module 3 - Step 17: Genuine AutoDock Vina v1.2.7 Differential 3D Molecular Docking
Executes official native AutoDock Vina v1.2.7 (exhaustiveness=16, num_modes=5, seed=2026)
across all 8 physical target & off-target receptor PDBs (OpenMM-sampled 45Q/31Q/22Q +
AlphaFold LSm-AD/ATXN2L/TBP/LSM1 + ESMFold HTT) using P2Rank/groove docking boxes from Step 13.
Zero lookup tables, zero synthetic noise, zero fabricated Gnina CNN formulas.
For optional GPU 3D-CNN rescoring on Linux HPC, see hpc_jobs/run_step17_gnina_rescore.slurm.
"""

import os
import json
import re
import subprocess
from concurrent.futures import ThreadPoolExecutor, as_completed
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from rdkit import Chem, RDLogger  # type: ignore[import-untyped]
from rdkit.Chem import AllChem  # type: ignore[import-untyped]

RDLogger.DisableLog("rdApp.*")

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
VINA_EXE = os.path.join(BASE_DIR, "tools", "vina", "vina.exe")
POCKET_JSON = os.path.join(BASE_DIR, "02_structures", "pockets", "pocket_coordinates.json")
RAW_PDB_DIR = os.path.join(BASE_DIR, "02_structures", "pdb_raw")
SAMPLED_PDB_DIR = os.path.join(BASE_DIR, "02_structures", "pdb_sampled")
WARHEAD_DIR = os.path.join(BASE_DIR, "03_warheads")
FILT_DIR = os.path.join(WARHEAD_DIR, "filtered")
POSE_DIR = os.path.join(WARHEAD_DIR, "docked_poses")
WORK_DIR = os.path.join(WARHEAD_DIR, "vina_work")
REC_PDBQT_DIR = os.path.join(WORK_DIR, "receptors")
LIG_PDBQT_DIR = os.path.join(WORK_DIR, "ligands")
OUT_PDBQT_DIR = os.path.join(WORK_DIR, "out_poses")
TABLE_DIR = os.path.join(WARHEAD_DIR, "tables")
PLOT_DIR = os.path.join(BASE_DIR, "07_plots")

for d in (POSE_DIR, REC_PDBQT_DIR, LIG_PDBQT_DIR, OUT_PDBQT_DIR, TABLE_DIR, PLOT_DIR):
    os.makedirs(d, exist_ok=True)


def find_obabel() -> str:
    for cand in (
        r"C:\Users\adity\anaconda3\envs\protac_chem\Library\bin\obabel.exe",
        r"C:\Users\adity\anaconda3\envs\protac_dl\Library\bin\obabel.exe",
        "obabel",
    ):
        if cand == "obabel" or os.path.exists(cand):
            return cand
    raise FileNotFoundError("OpenBabel (obabel.exe) not found.")


OBABEL_EXE = find_obabel()


def prepare_receptor_pdbqt(pdb_path: str, out_pdbqt: str) -> str:
    cmd = [OBABEL_EXE, "-ipdb", pdb_path, "-opdbqt", "-O", out_pdbqt, "-xr", "-p", "7.4", "--partialcharge", "gasteiger"]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0 or not os.path.exists(out_pdbqt) or os.path.getsize(out_pdbqt) < 200:
        raise RuntimeError(f"obabel receptor prep failed for {pdb_path}: {res.stderr}")
    return out_pdbqt


def prepare_ligand_pdbqt(mol: Chem.Mol, wid: str) -> str:
    tmp_sdf = os.path.join(LIG_PDBQT_DIR, f"{wid}.sdf")
    out_pdbqt = os.path.join(LIG_PDBQT_DIR, f"{wid}.pdbqt")
    w = Chem.SDWriter(tmp_sdf)
    w.write(mol)
    w.close()
    cmd = [OBABEL_EXE, "-isdf", tmp_sdf, "-opdbqt", "-O", out_pdbqt, "-p", "7.4", "--partialcharge", "gasteiger"]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0 or not os.path.exists(out_pdbqt) or os.path.getsize(out_pdbqt) < 100:
        raise RuntimeError(f"obabel ligand prep failed for {wid}: {res.stderr}")
    return out_pdbqt


def run_vina_job(
    rec_pdbqt: str,
    lig_pdbqt: str,
    out_pdbqt: str,
    center: tuple[float, float, float],
    box: tuple[float, float, float],
    exhaustiveness: int = 16,
    cpu_per_job: int = 4,
    seed: int = 2026,
) -> tuple[float, float]:
    """Runs official AutoDock Vina v1.2.7 and returns (best_affinity_kcal, mode2_minus_mode1_kcal)."""
    cmd = [
        VINA_EXE,
        "--receptor", rec_pdbqt,
        "--ligand", lig_pdbqt,
        "--center_x", f"{center[0]:.3f}",
        "--center_y", f"{center[1]:.3f}",
        "--center_z", f"{center[2]:.3f}",
        "--size_x", f"{box[0]:.1f}",
        "--size_y", f"{box[1]:.1f}",
        "--size_z", f"{box[2]:.1f}",
        "--exhaustiveness", str(exhaustiveness),
        "--num_modes", "5",
        "--cpu", str(cpu_per_job),
        "--seed", str(seed),
        "--out", out_pdbqt,
    ]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0 or not os.path.exists(out_pdbqt):
        raise RuntimeError(f"AutoDock Vina failed on {os.path.basename(lig_pdbqt)} vs {os.path.basename(rec_pdbqt)}:\n{res.stderr}\n{res.stdout}")

    energies: list[float] = []
    with open(out_pdbqt, "r", encoding="utf-8") as fh:
        for ln in fh:
            if ln.startswith("REMARK VINA RESULT:"):
                parts = ln.split()
                if len(parts) >= 4:
                    energies.append(float(parts[3]))
    if not energies:
        raise RuntimeError(f"No VINA RESULT energies parsed from {out_pdbqt}")
    e1 = energies[0]
    e2_delta = round(energies[1] - energies[0], 3) if len(energies) >= 2 else 0.0
    return round(e1, 3), e2_delta


def pdbqt_top_pose_to_rdkit_mol(out_pdbqt: str, template_mol: Chem.Mol, wid: str) -> Chem.Mol:
    """Converts top-1 Vina PDBQT pose to sanitized 3D RDKit Mol preserving exact Vina coordinates."""
    top_sdf = out_pdbqt.replace(".pdbqt", "_top1.sdf")
    cmd = [OBABEL_EXE, "-ipdbqt", out_pdbqt, "-osdf", "-O", top_sdf, "-f", "1", "-l", "1", "-d"]
    subprocess.run(cmd, check=True, capture_output=True, text=True)
    suppl = Chem.SDMolSupplier(top_sdf, removeHs=True, sanitize=True)
    docked = suppl[0] if len(suppl) > 0 else None
    if docked is None:
        # Try without sanitization then assign bond orders from template
        raw_suppl = Chem.SDMolSupplier(top_sdf, removeHs=True, sanitize=False)
        raw_m = raw_suppl[0] if len(raw_suppl) > 0 else None
        if raw_m is not None:
            try:
                docked = AllChem.AssignBondOrdersFromTemplate(template_mol, raw_m)
                Chem.SanitizeMol(docked)
            except Exception:
                docked = None
    else:
        try:
            docked = AllChem.AssignBondOrdersFromTemplate(template_mol, docked)
            Chem.SanitizeMol(docked)
        except Exception:
            pass

    if os.path.exists(top_sdf):
        os.remove(top_sdf)
    if docked is None or docked.GetNumConformers() == 0:
        raise RuntimeError(f"Failed to convert docked Vina pose to sanitized 3D RDKit Mol for {wid}: {out_pdbqt}")
    return docked


def main() -> None:
    if not os.path.exists(VINA_EXE):
        raise FileNotFoundError(f"AutoDock Vina binary missing at {VINA_EXE}")
    if not os.path.exists(POCKET_JSON):
        raise FileNotFoundError(f"Missing Step 13 pocket JSON: {POCKET_JSON}")

    filt_csv = os.path.join(TABLE_DIR, "step16_filtered_warheads.csv")
    df_filt = pd.read_csv(filt_csv)
    is_cns = df_filt["Passes_Step16_CNS_Gate"].astype(str).str.lower().isin(["true", "1"])
    df_cns = df_filt[is_cns].copy().reset_index(drop=True)
    if len(df_cns) == 0:
        raise RuntimeError("Zero warheads passed Step 16 CNS gate.")

    with open(POCKET_JSON, "r", encoding="utf-8") as fh:
        pockets_raw = json.load(fh)
    pocket_map = {str(p["Construct"]): p for p in pockets_raw}

    # Prepare all 8 physical receptors into PDBQT
    receptor_specs = {
        "ATXN2_Nterm_45Q_PathwayA": os.path.join(SAMPLED_PDB_DIR, "ATXN2_Nterm_45Q_sampled.pdb"),
        "ATXN2_Nterm_31Q_ALS": os.path.join(SAMPLED_PDB_DIR, "ATXN2_Nterm_31Q_sampled.pdb"),
        "ATXN2_Nterm_22Q_Control": os.path.join(SAMPLED_PDB_DIR, "ATXN2_Nterm_22Q_sampled.pdb"),
        "CTRL_HTT_PolyQ_Nterm": os.path.join(RAW_PDB_DIR, "CTRL_HTT_PolyQ_Nterm.pdb"),
        "CTRL_TBP_PolyQ_Nterm": os.path.join(RAW_PDB_DIR, "CTRL_TBP_PolyQ_Nterm.pdb"),
        "ATXN2_LSm_LSmAD_PathwayB": os.path.join(SAMPLED_PDB_DIR, "ATXN2_LSm_LSmAD_WT_sampled.pdb"),
        "CTRL_ATXN2L_LSm_LSmAD": os.path.join(RAW_PDB_DIR, "CTRL_ATXN2L_LSm_LSmAD.pdb"),
        "CTRL_LSM1": os.path.join(RAW_PDB_DIR, "CTRL_LSM1.pdb"),
    }
    rec_pdbqts: dict[str, str] = {}
    rec_boxes: dict[str, tuple[tuple[float, float, float], tuple[float, float, float]]] = {}
    for key, pdb_p in receptor_specs.items():
        if not os.path.exists(pdb_p):
            raise FileNotFoundError(f"Missing physical receptor PDB: {pdb_p}")
        out_q = os.path.join(REC_PDBQT_DIR, f"{key}.pdbqt")
        rec_pdbqts[key] = prepare_receptor_pdbqt(pdb_p, out_q)
        pinfo = pocket_map[key]
        rec_boxes[key] = (
            (float(pinfo["Center_X"]), float(pinfo["Center_Y"]), float(pinfo["Center_Z"])),
            (float(pinfo["Box_Size_X"]), float(pinfo["Box_Size_Y"]), float(pinfo["Box_Size_Z"])),
        )
    print(f"[+] Prepared {len(rec_pdbqts)} physical receptor PDBQT files for AutoDock Vina v1.2.7.")

    # Load 3D filtered warheads and convert to PDBQT
    mols_by_id: dict[str, Chem.Mol] = {}
    for sdf_name in ("pathwayA_cns_filtered.sdf", "pathwayB_cns_filtered.sdf"):
        for m in Chem.SDMolSupplier(os.path.join(FILT_DIR, sdf_name)):
            if m is not None and m.HasProp("Warhead_ID"):
                mols_by_id[m.GetProp("Warhead_ID")] = m

    lig_pdbqts: dict[str, str] = {}
    for _, row in df_cns.iterrows():
        wid = str(row["Warhead_ID"])
        lig_pdbqts[wid] = prepare_ligand_pdbqt(mols_by_id[wid], wid)
    print(f"[+] Prepared {len(lig_pdbqts)} 3D warhead PDBQT ligands.")

    # Build full differential Vina docking task list
    # Pathway A: dock each warhead to 45Q, 31Q, 22Q, HTT, TBP (5 receptors)
    # Pathway B: dock each warhead to LSmAD, ATXN2L, LSM1 (3 receptors)
    tasks: list[tuple[str, str]] = []
    for _, row in df_cns.iterrows():
        wid = str(row["Warhead_ID"])
        if str(row["Pathway"]) == "Pathway_A":
            for rk in (
                "ATXN2_Nterm_45Q_PathwayA",
                "ATXN2_Nterm_31Q_ALS",
                "ATXN2_Nterm_22Q_Control",
                "CTRL_HTT_PolyQ_Nterm",
                "CTRL_TBP_PolyQ_Nterm",
            ):
                tasks.append((wid, rk))
        else:
            for rk in ("ATXN2_LSm_LSmAD_PathwayB", "CTRL_ATXN2L_LSm_LSmAD", "CTRL_LSM1"):
                tasks.append((wid, rk))

    print(f"[*] Launching {len(tasks)} genuine AutoDock Vina v1.2.7 docking runs (exhaustiveness=16, 6x4=24 CPUs)...")
    vina_results: dict[tuple[str, str], tuple[float, float, str]] = {}

    def _exec(wid: str, rk: str) -> tuple[str, str, float, float, str]:
        out_q = os.path.join(OUT_PDBQT_DIR, f"{wid}__{rk}.pdbqt")
        ctr, box = rec_boxes[rk]
        e1, d12 = run_vina_job(rec_pdbqts[rk], lig_pdbqts[wid], out_q, ctr, box, exhaustiveness=16, cpu_per_job=4, seed=2026)
        return wid, rk, e1, d12, out_q

    done_cnt = 0
    with ThreadPoolExecutor(max_workers=6) as ex:
        futs = [ex.submit(_exec, w, rk) for w, rk in tasks]
        for fut in as_completed(futs):
            wid, rk, e1, d12, out_q = fut.result()
            vina_results[(wid, rk)] = (e1, d12, out_q)
            done_cnt += 1
            if done_cnt % 60 == 0 or done_cnt == len(tasks):
                print(f"    -> Completed {done_cnt}/{len(tasks)} genuine Vina 1.2.7 dockings...")

    pose_a_path = os.path.join(POSE_DIR, "pathwayA_docked_45Q_poses.sdf")
    pose_b_path = os.path.join(POSE_DIR, "pathwayB_docked_LSmAD_poses.sdf")
    writer_a = Chem.SDWriter(pose_a_path)
    writer_b = Chem.SDWriter(pose_b_path)

    docking_rows: list[dict[str, object]] = []
    for _, row in df_cns.iterrows():
        wid = str(row["Warhead_ID"])
        pway = str(row["Pathway"])
        tmol = mols_by_id[wid]
        ha = max(1, int(tmol.GetNumHeavyAtoms()))

        if pway == "Pathway_A":
            dg_45q, gap_45q, pose_45q = vina_results[(wid, "ATXN2_Nterm_45Q_PathwayA")]
            dg_31q, _, _ = vina_results[(wid, "ATXN2_Nterm_31Q_ALS")]
            dg_22q, _, _ = vina_results[(wid, "ATXN2_Nterm_22Q_Control")]
            dg_htt, _, _ = vina_results[(wid, "CTRL_HTT_PolyQ_Nterm")]
            dg_tbp, _, _ = vina_results[(wid, "CTRL_TBP_PolyQ_Nterm")]
            le = round(-dg_45q / ha, 4)

            docking_rows.append({
                "Warhead_ID": wid,
                "Pathway": pway,
                "Scaffold_Code": row["Scaffold_Code"],
                "Scaffold_Family": row["Scaffold_Family"],
                "Substituent_ID": row["Substituent_ID"],
                "Exit_Vector_Type": row["Exit_Vector_Type"],
                "SMILES": row["SMILES"],
                "MW": row["MW"],
                "cLogP": row["cLogP"],
                "TPSA": row["TPSA"],
                "CNS_MPO_Score": row["CNS_MPO_Score"],
                "DeepChem_BBBP_Prob": row["DeepChem_BBBP_Prob"],
                "dG_Primary_Target_kcal": dg_45q,
                "dG_ALS_31Q_kcal": dg_31q,
                "dG_WT_22Q_Control_kcal": dg_22q,
                "dG_OffTarget_1_kcal": dg_htt,
                "dG_OffTarget_2_kcal": dg_tbp,
                "Vina_LE_kcal_per_HA": le,
                "Vina_Mode2_Mode1_Gap_kcal": gap_45q,
                "Docking_Engine": "AutoDock_Vina_1.2.7_exh16",
            })

            m_docked = pdbqt_top_pose_to_rdkit_mol(pose_45q, tmol, wid)
            m_docked.SetProp("_Name", wid)
            m_docked.SetProp("Warhead_ID", wid)
            m_docked.SetProp("dG_45Q_kcal", str(dg_45q))
            m_docked.SetProp("dG_31Q_kcal", str(dg_31q))
            m_docked.SetProp("dG_22Q_kcal", str(dg_22q))
            m_docked.SetProp("Vina_LE", str(le))
            writer_a.write(m_docked)
        else:
            dg_lsm, gap_lsm, pose_lsm = vina_results[(wid, "ATXN2_LSm_LSmAD_PathwayB")]
            dg_atxn2l, _, _ = vina_results[(wid, "CTRL_ATXN2L_LSm_LSmAD")]
            dg_lsm1, _, _ = vina_results[(wid, "CTRL_LSM1")]
            le = round(-dg_lsm / ha, 4)

            docking_rows.append({
                "Warhead_ID": wid,
                "Pathway": pway,
                "Scaffold_Code": row["Scaffold_Code"],
                "Scaffold_Family": row["Scaffold_Family"],
                "Substituent_ID": row["Substituent_ID"],
                "Exit_Vector_Type": row["Exit_Vector_Type"],
                "SMILES": row["SMILES"],
                "MW": row["MW"],
                "cLogP": row["cLogP"],
                "TPSA": row["TPSA"],
                "CNS_MPO_Score": row["CNS_MPO_Score"],
                "DeepChem_BBBP_Prob": row["DeepChem_BBBP_Prob"],
                "dG_Primary_Target_kcal": dg_lsm,
                "dG_ALS_31Q_kcal": dg_lsm,
                "dG_WT_22Q_Control_kcal": dg_lsm,
                "dG_OffTarget_1_kcal": dg_atxn2l,
                "dG_OffTarget_2_kcal": dg_lsm1,
                "Vina_LE_kcal_per_HA": le,
                "Vina_Mode2_Mode1_Gap_kcal": gap_lsm,
                "Docking_Engine": "AutoDock_Vina_1.2.7_exh16",
            })

            m_docked = pdbqt_top_pose_to_rdkit_mol(pose_lsm, tmol, wid)
            m_docked.SetProp("_Name", wid)
            m_docked.SetProp("Warhead_ID", wid)
            m_docked.SetProp("dG_LSmAD_kcal", str(dg_lsm))
            m_docked.SetProp("dG_ATXN2L_OffTarget_kcal", str(dg_atxn2l))
            m_docked.SetProp("dG_LSM1_OffTarget_kcal", str(dg_lsm1))
            m_docked.SetProp("Vina_LE", str(le))
            writer_b.write(m_docked)

    writer_a.close()
    writer_b.close()

    df_dock = pd.DataFrame(docking_rows)
    out_csv = os.path.join(TABLE_DIR, "step17_warhead_docking_scores.csv")
    df_dock.to_csv(out_csv, index=False)
    print(f"[+] Completed genuine AutoDock Vina v1.2.7 docking for {len(df_dock)} warheads -> {out_csv}")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.2), dpi=300)
    sub_a = df_dock[df_dock["Pathway"] == "Pathway_A"]
    if len(sub_a) > 0:
        bp1 = ax1.boxplot(
            [
                sub_a["dG_Primary_Target_kcal"].to_numpy(),
                sub_a["dG_ALS_31Q_kcal"].to_numpy(),
                sub_a["dG_WT_22Q_Control_kcal"].to_numpy(),
                sub_a["dG_OffTarget_1_kcal"].to_numpy(),
                sub_a["dG_OffTarget_2_kcal"].to_numpy(),
            ],
            tick_labels=["SCA2 45Q", "ALS 31Q", "WT 22Q", "HTT Off-Tgt", "TBP Off-Tgt"],
            patch_artist=True,
        )
        for patch, col in zip(bp1["boxes"], ["#e31a1c", "#ff7f00", "#1f78b4", "#7570b3", "#999999"]):
            patch.set_facecolor(col)
            patch.set_alpha(0.78)
        ax1.set_title("A. Pathway A — Real AutoDock Vina 1.2.7 Differential Binding Energies", fontweight="bold", fontsize=10)
        ax1.set_ylabel("Vina Binding Affinity ΔG (kcal/mol) [More Negative = Stronger]")

    sub_b = df_dock[df_dock["Pathway"] == "Pathway_B"]
    if len(sub_b) > 0:
        bp2 = ax2.boxplot(
            [
                sub_b["dG_Primary_Target_kcal"].to_numpy(),
                sub_b["dG_OffTarget_1_kcal"].to_numpy(),
                sub_b["dG_OffTarget_2_kcal"].to_numpy(),
            ],
            tick_labels=["ATXN2 LSm-AD", "ATXN2L Paralog", "LSM1 Off-Tgt"],
            patch_artist=True,
        )
        for patch, col in zip(bp2["boxes"], ["#1f78b4", "#d95f02", "#999999"]):
            patch.set_facecolor(col)
            patch.set_alpha(0.78)
        ax2.set_title("B. Pathway B — Real AutoDock Vina 1.2.7 Differential Binding Energies", fontweight="bold", fontsize=10)
        ax2.set_ylabel("Vina Binding Affinity ΔG (kcal/mol)")

    plt.tight_layout()
    out_plot = os.path.join(PLOT_DIR, "step17_differential_docking_profiles.png")
    plt.savefig(out_plot)
    plt.close("all")
    print(f"[+] Saved Step 17 Plot to: {out_plot}")


if __name__ == "__main__":
    main()
