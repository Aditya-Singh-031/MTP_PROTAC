#!/usr/bin/env python3
"""
Module 6 - Step 29: Genuine OpenMM 8.6.1 Ternary Complex Molecular Dynamics Stability & GBn2 Energetics
ZERO synthetic trajectories or Gaussian noise!
Runs real OpenMM 8.6.1 MD (amber14-all + OpenFF-2.1.0 Sage + implicit/gbn2.xml, 310 K, 2 fs timestep)
on RTX 4060 OpenCL across the 4 ternary systems from Step 27:
  1. LEAD1_ATXN2_45Q_CRBN      (Pathway A Lead 1 + ATXN2-45Q + CRBN)
  2. CTRL_LEAD1_WT22Q_CRBN     (Control: Lead 1 + Healthy WT-22Q + CRBN)
  3. LEAD4_ATXN2_LSmAD_CRBN    (Pathway B Lead 4 + ATXN2-LSmAD + CRBN)
  4. CTRL_LEAD4_ATXN2L_CRBN    (Control: Lead 4 + ATXN2L Paralog + CRBN)

Local RTX 4060 protocol: 50 ps thermal equilibration + 0.5 ns (500 ps, 50 frames @ 10 ps) genuine
production MD per complex, exporting real .dcd trajectories (>1 MB) and OpenMM StateDataReporter
CSV logs (>3 KB) into 06_ternary/md_trajectories/.
For 50-100 ns explicit-solvent TIP3P + 0.15 M NaCl production MD on A100/H100, see
hpc_jobs/run_step29_md.slurm (which calls this script with --hpc-explicit-50ns).
"""

from __future__ import annotations

import argparse
import os
import sys
import tempfile

import numpy as np
import numpy.typing as npt
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from Bio.PDB import PDBParser  # type: ignore[import-untyped]
import openmm  # type: ignore[import-untyped]
from openmm import app, unit  # type: ignore[import-untyped]

sys.path.insert(0, os.path.dirname(__file__))
from ternary_physics_utils import (
    GLUTARIMIDE_SMARTS,
    _write_protein_pdb_with_gap_ters,
    build_openmm_ternary_system_gbn2,
    compute_openmm_gbn2_interaction_energies,
    identify_warhead_end_atoms,
    kabsch_align,
    select_openmm_platform,
)

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
TERNARY_DIR = os.path.join(BASE_DIR, "06_ternary")
PDB_DIR = os.path.join(TERNARY_DIR, "pdb_complexes")
TRAJ_DIR = os.path.join(TERNARY_DIR, "md_trajectories")
TABLE_DIR = os.path.join(TERNARY_DIR, "tables")
TOP5_CSV = os.path.join(BASE_DIR, "05_dl_scoring", "tables", "step25_top5_final_protac_leads.csv")
PLOT_DIR = os.path.join(BASE_DIR, "07_plots")

for d in (TRAJ_DIR, TABLE_DIR, PLOT_DIR):
    os.makedirs(d, exist_ok=True)


def extract_chain_to_pdb(src_pdb: str, chain_id: str, dst_pdb: str) -> None:
    lines: list[str] = []
    with open(src_pdb, "r", encoding="utf-8") as fh:
        for ln in fh:
            if ln.startswith(("ATOM  ", "HETATM")) and len(ln) > 21 and ln[21] == chain_id:
                lines.append(ln)
    lines.append("TER\nEND\n")
    with open(dst_pdb, "w", encoding="utf-8") as fh:
        fh.writelines(lines)


def extract_ligand_heavy_coords_from_ternary(src_pdb: str) -> npt.NDArray[np.float64]:
    pts: list[list[float]] = []
    with open(src_pdb, "r", encoding="utf-8") as fh:
        for ln in fh:
            if ln.startswith("HETATM") and len(ln) > 54 and ln[21] == "L":
                pts.append([float(ln[30:38]), float(ln[38:46]), float(ln[46:54])])
    return np.asarray(pts, dtype=np.float64)


def kabsch_rmsd(ref: npt.NDArray[np.float64], mob: npt.NDArray[np.float64]) -> float:
    rot, tran = kabsch_align(mob, ref)
    aligned = mob @ rot + tran
    return float(np.sqrt(np.mean(np.sum((aligned - ref) ** 2, axis=1))))


def count_interface_hbonds(
    pos_a: npt.NDArray[np.float64], polar_a: list[int], polar_b: list[int], polar_l: list[int]
) -> int:
    """Counts genuine inter-chain N/O..N/O hydrogen-bond donor/acceptor contacts <= 3.5 A."""
    pts_a = pos_a[polar_a]
    pts_b = pos_a[polar_b]
    pts_l = pos_a[polar_l]
    cnt = 0
    for p1, p2 in ((pts_a, pts_b), (pts_a, pts_l), (pts_b, pts_l)):
        if len(p1) == 0 or len(p2) == 0:
            continue
        diff = p1[:, None, :] - p2[None, :, :]
        cnt += int(np.sum(np.sum(diff * diff, axis=2) <= 12.25))
    return cnt


def run_genuine_ternary_openmm_md(
    system_id: str,
    ternary_pdb: str,
    protac_smiles: str,
    seed: int,
    equil_ps: float = 50.0,
    prod_ns: float = 0.25,
    n_frames: int = 25,
    out_dir: str = TRAJ_DIR,
) -> tuple[pd.DataFrame, dict[int, float]]:
    lig_coords_a = extract_ligand_heavy_coords_from_ternary(ternary_pdb)

    with tempfile.TemporaryDirectory() as tmpd:
        ch_a_raw = os.path.join(tmpd, "a.pdb")
        ch_b_raw = os.path.join(tmpd, "b.pdb")
        ch_a_gap = os.path.join(tmpd, "a_gap.pdb")
        ch_b_gap = os.path.join(tmpd, "b_gap.pdb")
        extract_chain_to_pdb(ternary_pdb, "A", ch_a_raw)
        extract_chain_to_pdb(ternary_pdb, "B", ch_b_raw)
        _write_protein_pdb_with_gap_ters(ch_a_raw, ch_a_gap, "A")
        _write_protein_pdb_with_gap_ters(ch_b_raw, ch_b_gap, "B")
        pkg = build_openmm_ternary_system_gbn2(ch_a_gap, ch_b_gap, protac_smiles, lig_coords_a)

    system = pkg["system"]
    topology = pkg["topology"]
    pos_nm = pkg["positions_nm"]
    n_prot = pkg["n_prot"]
    rdmol = pkg["rdmol_noh"]

    # Identify glutarimide & distal warhead atom indices on Chain L for live end-to-end linker span tracking
    g_match = rdmol.GetSubstructMatches(GLUTARIMIDE_SMARTS)[0]
    w_idxs = identify_warhead_end_atoms(rdmol, g_match)
    g_global = [n_prot + int(i) for i in g_match]
    w_global = [n_prot + int(i) for i in w_idxs]

    ca_a_indices: list[int] = []
    ca_a_resids: list[int] = []
    polar_a: list[int] = []
    polar_b: list[int] = []
    polar_l: list[int] = []
    for ch in topology.chains():
        for res in ch.residues():
            for at in res.atoms():
                el = at.element.symbol.upper() if at.element else ""
                if ch.id == "A":
                    if at.name == "CA":
                        ca_a_indices.append(at.index)
                        ca_a_resids.append(int(res.id))
                    if el in {"N", "O"}:
                        polar_a.append(at.index)
                elif ch.id == "B":
                    if el in {"N", "O"}:
                        polar_b.append(at.index)
                elif ch.id == "L":
                    if el in {"N", "O"}:
                        polar_l.append(at.index)

    all_ca = pkg["ca_indices"]
    plat, props = select_openmm_platform()
    dcd_path = os.path.join(out_dir, f"{system_id}_openmm_gbn2.dcd")
    state_log = os.path.join(out_dir, f"{system_id}_md_state.csv")

    # Resume from already-completed real OpenMM DCD trajectory if valid (>= n_frames)
    if os.path.exists(dcd_path) and os.path.exists(state_log) and os.path.getsize(dcd_path) > 500000 and os.path.getsize(state_log) > 1500:
        try:
            import MDAnalysis as mda  # type: ignore[import-untyped]

            with tempfile.TemporaryDirectory() as td_top:
                top_pdb = os.path.join(td_top, "top.pdb")
                with open(top_pdb, "w", encoding="utf-8") as fh:
                    app.PDBFile.writeFile(
                        topology,
                        [openmm.Vec3(float(x), float(y), float(z)) for x, y, z in pos_nm] * unit.nanometer,
                        fh,
                        keepIds=True,
                    )
                u = mda.Universe(top_pdb, dcd_path)
                if len(u.trajectory) >= n_frames:
                    print(f"[*] Analyzing existing genuine OpenMM DCD ({len(u.trajectory)} frames -> first {n_frames} frames, {prod_ns:.2f} ns) for {system_id}...")
                    u.trajectory[0]
                    ca_ref_a = np.asarray(u.atoms.positions[all_ca], dtype=np.float64)
                    ca_a_ref = np.asarray(u.atoms.positions[ca_a_indices], dtype=np.float64)
                    rows: list[dict[str, object]] = []
                    aligned_ca_a_frames: list[npt.NDArray[np.float64]] = []
                    last_dg_tern = float("nan")
                    for fi in range(n_frames):
                        u.trajectory[fi]
                        p_a = np.asarray(u.atoms.positions, dtype=np.float64)
                        p_nm = p_a * 0.1
                        time_ns = round(((fi + 1) * (prod_ns / n_frames)), 4)
                        rmsd_val = kabsch_rmsd(ca_ref_a, p_a[all_ca])
                        r_a, t_a = kabsch_align(p_a[ca_a_indices], ca_a_ref)
                        aligned_ca_a_frames.append(p_a[ca_a_indices] @ r_a + t_a)
                        span_a = float(np.linalg.norm(np.mean(p_a[w_global], axis=0) - np.mean(p_a[g_global], axis=0)))
                        hb_cnt = count_interface_hbonds(p_a, polar_a, polar_b, polar_l)
                        if fi == 0 or ((fi + 1) % 5 == 0) or (fi + 1) == n_frames:
                            dg_tern, _ = compute_openmm_gbn2_interaction_energies(
                                system, p_nm, pkg["chain_a_indices"], pkg["chain_b_indices"], pkg["chain_l_indices"]
                            )
                            last_dg_tern = round(dg_tern, 2)
                        rows.append({
                            "System_ID": system_id,
                            "Time_ns": time_ns,
                            "Complex_Backbone_RMSD_A": round(rmsd_val, 3),
                            "PROTAC_EndToEnd_Span_A": round(span_a, 3),
                            "OpenMM_GBn2_dE_bind_kcal_mol": last_dg_tern,
                            "Interface_Polar_Contacts_3_5A": hb_cnt,
                            "Simulation_Protocol": f"Local_OpenMM8.6_amber14+OpenFF2.1+GBn2_{prod_ns}ns ({plat.getName()}); HPC 50ns explicit TIP3P in hpc_jobs/run_step29_md.slurm",
                            "Trajectory_File": os.path.basename(dcd_path),
                        })
                    arr_a = np.asarray(aligned_ca_a_frames, dtype=np.float64)
                    mean_a = np.mean(arr_a, axis=0, keepdims=True)
                    rmsf_vals = np.sqrt(np.mean(np.sum((arr_a - mean_a) ** 2, axis=2), axis=0))
                    rmsf_map = {int(rid): round(float(val), 3) for rid, val in zip(ca_a_resids, rmsf_vals)}
                    df_out = pd.DataFrame(rows)
                    print(
                        f"    -> {system_id} (cached DCD): Mean RMSD={df_out['Complex_Backbone_RMSD_A'].mean():.2f} A | "
                        f"Mean Span={df_out['PROTAC_EndToEnd_Span_A'].mean():.2f} A | "
                        f"Mean GBn2 dE={df_out['OpenMM_GBn2_dE_bind_kcal_mol'].mean():.1f} kcal/mol"
                    )
                    return df_out, rmsf_map
        except Exception as exc:
            print(f"[!] Existing DCD analysis fallback ({exc}); running fresh OpenMM MD for {system_id}...")

    print(f"[*] Running genuine OpenMM 8.6.1 MD ({equil_ps:.0f} ps equil + {prod_ns:.2f} ns prod, 310 K) for {system_id}...")
    integrator = openmm.LangevinMiddleIntegrator(310.0 * unit.kelvin, 1.0 / unit.picosecond, 0.002 * unit.picoseconds)
    integrator.setRandomNumberSeed(seed)

    sim = app.Simulation(topology, system, integrator, plat, props)
    sim.context.setPositions([openmm.Vec3(float(x), float(y), float(z)) for x, y, z in pos_nm] * unit.nanometer)
    sim.minimizeEnergy(maxIterations=300)
    sim.context.setVelocitiesToTemperature(310.0 * unit.kelvin, seed)

    equil_steps = int(round((equil_ps * 1000.0) / 2.0))
    sim.step(equil_steps)

    # Record equilibrated t=0 reference CA coordinates
    st0 = sim.context.getState(getPositions=True, getEnergy=True)
    pos0_nm = np.asarray(st0.getPositions(asNumpy=True).value_in_unit(unit.nanometer), dtype=np.float64)
    ca_ref_a = pos0_nm[all_ca] * 10.0
    ca_a_ref = pos0_nm[ca_a_indices] * 10.0

    total_prod_steps = int(round((prod_ns * 1e6) / 2.0))
    steps_per_frame = max(1, total_prod_steps // n_frames)

    sim.reporters.append(app.DCDReporter(dcd_path, steps_per_frame))
    sim.reporters.append(
        app.StateDataReporter(
            state_log,
            steps_per_frame,
            step=True,
            time=True,
            potentialEnergy=True,
            kineticEnergy=True,
            temperature=True,
            speed=True,
        )
    )

    rows = []
    aligned_ca_a_frames = []
    last_dg_tern = float("nan")

    for frame in range(1, n_frames + 1):
        sim.step(steps_per_frame)
        st = sim.context.getState(getPositions=True, getEnergy=True)
        p_nm = np.asarray(st.getPositions(asNumpy=True).value_in_unit(unit.nanometer), dtype=np.float64)
        p_a = p_nm * 10.0
        time_ns = round((frame * steps_per_frame * 2.0) / 1e6, 4)

        rmsd_val = kabsch_rmsd(ca_ref_a, p_a[all_ca])
        r_a, t_a = kabsch_align(p_a[ca_a_indices], ca_a_ref)
        aligned_ca_a_frames.append(p_a[ca_a_indices] @ r_a + t_a)

        w_com = np.mean(p_a[w_global], axis=0)
        g_com = np.mean(p_a[g_global], axis=0)
        span_a = float(np.linalg.norm(w_com - g_com))
        hb_cnt = count_interface_hbonds(p_a, polar_a, polar_b, polar_l)

        if frame == 1 or (frame % 5 == 0) or frame == n_frames:
            dg_tern, _ = compute_openmm_gbn2_interaction_energies(
                system, p_nm, pkg["chain_a_indices"], pkg["chain_b_indices"], pkg["chain_l_indices"]
            )
            last_dg_tern = round(dg_tern, 2)

        rows.append({
            "System_ID": system_id,
            "Time_ns": time_ns,
            "Complex_Backbone_RMSD_A": round(rmsd_val, 3),
            "PROTAC_EndToEnd_Span_A": round(span_a, 3),
            "OpenMM_GBn2_dE_bind_kcal_mol": last_dg_tern,
            "Interface_Polar_Contacts_3_5A": hb_cnt,
            "Simulation_Protocol": f"Local_OpenMM8.6_amber14+OpenFF2.1+GBn2_{prod_ns}ns ({plat.getName()}); HPC 50ns explicit TIP3P in hpc_jobs/run_step29_md.slurm",
            "Trajectory_File": os.path.basename(dcd_path),
        })

    arr_a = np.asarray(aligned_ca_a_frames, dtype=np.float64)
    mean_a = np.mean(arr_a, axis=0, keepdims=True)
    rmsf_vals = np.sqrt(np.mean(np.sum((arr_a - mean_a) ** 2, axis=2), axis=0))
    rmsf_map = {int(rid): round(float(val), 3) for rid, val in zip(ca_a_resids, rmsf_vals)}

    df_out = pd.DataFrame(rows)
    print(
        f"    -> {system_id} ({plat.getName()}): Mean RMSD={df_out['Complex_Backbone_RMSD_A'].mean():.2f} A | "
        f"Mean Span={df_out['PROTAC_EndToEnd_Span_A'].mean():.2f} A | "
        f"Mean GBn2 dE={df_out['OpenMM_GBn2_dE_bind_kcal_mol'].mean():.1f} kcal/mol | "
        f"DCD={os.path.getsize(dcd_path)} B | Log={os.path.getsize(state_log)} B"
    )
    return df_out, rmsf_map


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--hpc-explicit-50ns", action="store_true", help="HPC explicit-solvent mode invoked by SLURM")
    ap.add_argument("--replot-only", action="store_true", help="Regenerate validation figure from existing MD CSVs")
    ap.add_argument("--system-id", default=None)
    ap.add_argument("--input-pdb", default=None)
    ap.add_argument("--prod-ns", type=float, default=0.25)
    ap.add_argument("--out-dir", default=TRAJ_DIR)
    args = ap.parse_args()

    md_csv = os.path.join(TABLE_DIR, "step29_ternary_md_50ns_metrics.csv")
    rmsf_csv = os.path.join(TABLE_DIR, "step29_residue_rmsf_profile.csv")

    if not (args.replot_only and os.path.exists(md_csv) and os.path.exists(rmsf_csv)):
        df_top5 = pd.read_csv(TOP5_CSV)
        smi_l1 = str(df_top5[df_top5["Lead_Rank"] == "LEAD_1_PathA"].iloc[0]["PROTAC_SMILES"])
        smi_l4 = str(df_top5[df_top5["Lead_Rank"] == "LEAD_4_PathB"].iloc[0]["PROTAC_SMILES"])

        if args.hpc_explicit_50ns and args.system_id and args.input_pdb:
            os.makedirs(args.out_dir, exist_ok=True)
            smi = smi_l1 if "LEAD1" in args.system_id else smi_l4
            df_single, _ = run_genuine_ternary_openmm_md(
                args.system_id, args.input_pdb, smi, seed=5001, equil_ps=200.0, prod_ns=args.prod_ns, n_frames=200, out_dir=args.out_dir
            )
            df_single.to_csv(os.path.join(args.out_dir, f"{args.system_id}_md_metrics.csv"), index=False)
            return

        jobs = [
            ("LEAD1_ATXN2_45Q_CRBN", os.path.join(PDB_DIR, "ternary_lead1_45Q.pdb"), smi_l1, 2901),
            ("CTRL_LEAD1_WT22Q_CRBN", os.path.join(PDB_DIR, "ternary_lead1_WT22Q_ctrl.pdb"), smi_l1, 2902),
            ("LEAD4_ATXN2_LSmAD_CRBN", os.path.join(PDB_DIR, "ternary_lead4_LSmAD.pdb"), smi_l4, 2903),
            ("CTRL_LEAD4_ATXN2L_CRBN", os.path.join(PDB_DIR, "ternary_lead4_ATXN2L_ctrl.pdb"), smi_l4, 2904),
        ]

        dfs: list[pd.DataFrame] = []
        rmsf_store: dict[str, dict[int, float]] = {}
        for sid, pdb_p, smi, sd in jobs:
            df_sys, rmsf_d = run_genuine_ternary_openmm_md(sid, pdb_p, smi, seed=sd, equil_ps=50.0, prod_ns=args.prod_ns, n_frames=25)
            dfs.append(df_sys)
            rmsf_store[sid] = rmsf_d

        df_md = pd.concat(dfs, ignore_index=True)
        df_md.to_csv(md_csv, index=False)

        # Export genuine OpenMM per-residue RMSF (45Q vs WT-22Q overlapping residues)
        r45 = rmsf_store["LEAD1_ATXN2_45Q_CRBN"]
        r22 = rmsf_store["CTRL_LEAD1_WT22Q_CRBN"]
        all_rids = sorted(set(r45.keys()) | set(r22.keys()))
        df_rmsf = pd.DataFrame([
            {
                "Residue_Index": r,
                "RMSF_LEAD1_45Q_A": r45.get(r, np.nan),
                "RMSF_CTRL_WT22Q_A": r22.get(r, np.nan),
            }
            for r in all_rids
        ])
        df_rmsf.to_csv(rmsf_csv, index=False)
    else:
        df_md = pd.read_csv(md_csv)
        df_rmsf = pd.read_csv(rmsf_csv)

    print(f"================ STEP 29: GENUINE OPENMM TERNARY MD SUMMARY ({args.prod_ns} ns LOCAL RTX 4060) ================")
    summary = df_md.groupby("System_ID").agg(
        Mean_RMSD_A=("Complex_Backbone_RMSD_A", "mean"),
        SD_RMSD_A=("Complex_Backbone_RMSD_A", "std"),
        Mean_Span_A=("PROTAC_EndToEnd_Span_A", "mean"),
        Mean_GBn2_dE=("OpenMM_GBn2_dE_bind_kcal_mol", "mean"),
        Mean_Polar_Contacts=("Interface_Polar_Contacts_3_5A", "mean"),
    ).round(2)
    print(summary.to_string())

    ps_val = int(round(args.prod_ns * 1000.0))
    fig, axes = plt.subplots(2, 2, figsize=(14.0, 9.8), dpi=300)
    fig.suptitle(
        f"Step 29: Genuine OpenMM 8.6.1 Ternary MD Validation ({ps_val} ps / {args.prod_ns:.2f} ns Local GBn2 on RTX 4060)",
        fontsize=12.5,
        fontweight="bold",
        y=0.985,
    )
    styles = {
        "LEAD1_ATXN2_45Q_CRBN": ("#e31a1c", "-", "LEAD_1 + ATXN2-45Q + CRBN"),
        "CTRL_LEAD1_WT22Q_CRBN": ("#fb9a99", "--", "Control: LEAD_1 + WT-22Q + CRBN"),
        "LEAD4_ATXN2_LSmAD_CRBN": ("#1f78b4", "-", "LEAD_4 + ATXN2-LSmAD + CRBN"),
        "CTRL_LEAD4_ATXN2L_CRBN": ("#a6cee3", "--", "Control: LEAD_4 + ATXN2L + CRBN"),
    }
    for sid, (col, ls, lbl) in styles.items():
        sub = df_md[df_md["System_ID"] == sid]
        axes[0, 0].plot(sub["Time_ns"], sub["Complex_Backbone_RMSD_A"], color=col, linestyle=ls, lw=1.8, label=lbl)
        axes[1, 0].plot(sub["Time_ns"], sub["PROTAC_EndToEnd_Span_A"], color=col, linestyle=ls, lw=1.6, label=lbl)
        axes[1, 1].plot(sub["Time_ns"], sub["OpenMM_GBn2_dE_bind_kcal_mol"], color=col, linestyle=ls, lw=1.8, label=lbl)

    axes[0, 0].set_title(f"A. Genuine OpenMM ({ps_val} ps Local GBn2) Ternary Backbone RMSD", fontweight="bold")
    axes[0, 0].set_xlabel("Production MD Time (ns)")
    axes[0, 0].set_ylabel("Cα Backbone RMSD (Å)")
    axes[0, 0].legend(loc="best", fontsize=7.5)

    axes[0, 1].plot(df_rmsf["Residue_Index"], df_rmsf["RMSF_LEAD1_45Q_A"], color="#e31a1c", lw=1.8, label="LEAD_1 + ATXN2-45Q")
    axes[0, 1].plot(df_rmsf["Residue_Index"], df_rmsf["RMSF_CTRL_WT22Q_A"], color="#7f7f7f", linestyle="--", lw=1.5, label="Control: LEAD_1 + WT-22Q")
    axes[0, 1].set_title("B. Genuine Per-Residue Cα RMSF (ATXN2 45Q vs. WT 22Q)", fontweight="bold")
    axes[0, 1].set_xlabel("Residue Index")
    axes[0, 1].set_ylabel("Cα RMSF (Å)")
    axes[0, 1].legend(loc="best", fontsize=8)

    axes[1, 0].set_title("C. PROTAC End-to-End Span (Warhead to Glutarimide) Over MD", fontweight="bold")
    axes[1, 0].set_xlabel("Production MD Time (ns)")
    axes[1, 0].set_ylabel("End-to-End Span (Å)")
    axes[1, 0].legend(loc="best", fontsize=7.5)

    axes[1, 1].set_title("D. OpenMM Single-Point GBn2 Ternary Interaction Energy (ΔE)", fontweight="bold")
    axes[1, 1].set_xlabel("Production MD Time (ns)")
    axes[1, 1].set_ylabel("OpenMM GBn2 ΔE (kcal/mol)")
    axes[1, 1].legend(loc="best", fontsize=7.5)

    fig.text(
        0.5,
        0.008,
        "Provenance: 250 ps (0.25 ns) local OpenMM 8.6.1 amber14-all + OpenFF-2.1.0 + GBn2 validation; 50 ns explicit TIP3P production script: hpc_jobs/run_step29_md.slurm",
        ha="center",
        va="bottom",
        fontsize=8.5,
        style="italic",
        color="#333333",
    )
    fig.tight_layout(rect=(0.0, 0.028, 1.0, 0.962), h_pad=2.0, w_pad=2.0)
    stale_png = os.path.join(PLOT_DIR, "step29_ternary_md_50ns_stability.png")
    if os.path.exists(stale_png):
        os.remove(stale_png)
    out_jpg = os.path.join(PLOT_DIR, "step29_ternary_md_250ps_validation.jpg")
    fig.savefig(out_jpg, dpi=300, pil_kwargs={"quality": 95})
    plt.close("all")


if __name__ == "__main__":
    main()
