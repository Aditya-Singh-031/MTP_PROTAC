#!/usr/bin/env python3
"""
Module 2 - Step 11: Genuine OpenMM GPU Conformational Sampling of ATXN2 PolyQ Constructs
Executes real OpenMM 8.x physics (amber14-all.xml + implicit/gbn2.xml, LangevinMiddleIntegrator
at 310 K, 2 fs timestep, HBonds constraints) on RTX 4060 OpenCL / CPU for:
  - ATXN2_Nterm_22Q (WT control, unscaled AlphaFold starting coordinates)
  - ATXN2_Nterm_31Q (ALS risk allele, ESMFold all-atom starting coordinates)
  - ATXN2_Nterm_45Q (SCA2 target, ESMFold all-atom starting coordinates)
Every construct undergoes PDBFixer preparation, L-BFGS energy minimization, 100 ps NVT thermal
equilibration, and 1.0 ns production MD sampling (50 frames @ 20 ps).
Backbone RMSD is measured strictly against each construct's equilibrated t=0 production frame.
Note: Monomeric ATXN2 N-terminal polyQ is intrinsically disordered in solution; this MD
ensemble samples genuine force-field conformations without artificial coordinate scaling.
"""

import argparse
import os
import shutil
import numpy as np
import numpy.typing as npt
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from Bio.PDB import PDBParser  # type: ignore[import-untyped]
import openmm  # type: ignore[import-untyped]
from openmm import app, unit  # type: ignore[import-untyped]
from pdbfixer import PDBFixer  # type: ignore[import-untyped]

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
STRUCT_DIR = os.path.join(BASE_DIR, "02_structures")
RAW_PDB_DIR = os.path.join(STRUCT_DIR, "pdb_raw")
SAMPLED_PDB_DIR = os.path.join(STRUCT_DIR, "pdb_sampled")
TRAJ_DIR = os.path.join(STRUCT_DIR, "trajectories")
TABLE_DIR = os.path.join(STRUCT_DIR, "tables")
PLOT_DIR = os.path.join(BASE_DIR, "07_plots")

for d in (SAMPLED_PDB_DIR, TRAJ_DIR, TABLE_DIR, PLOT_DIR):
    os.makedirs(d, exist_ok=True)


def select_openmm_platform() -> tuple[openmm.Platform, dict[str, str]]:
    names = [openmm.Platform.getPlatform(i).getName() for i in range(openmm.Platform.getNumPlatforms())]
    if "OpenCL" in names:
        return openmm.Platform.getPlatformByName("OpenCL"), {"Precision": "mixed"}
    if "CPU" in names:
        return openmm.Platform.getPlatformByName("CPU"), {}
    return openmm.Platform.getPlatformByName("Reference"), {}


def compute_rg(coords_a: npt.NDArray[np.float64]) -> float:
    center = np.mean(coords_a, axis=0, keepdims=True)
    return float(np.sqrt(np.mean(np.sum((coords_a - center) ** 2, axis=1))))


def compute_kabsch_rmsd(ref: npt.NDArray[np.float64], mob: npt.NDArray[np.float64]) -> float:
    p = mob - np.mean(mob, axis=0)
    q = ref - np.mean(ref, axis=0)
    cov = p.T @ q
    u, _, vt = np.linalg.svd(cov)
    d = np.linalg.det(vt.T @ u.T)
    corr = np.eye(3, dtype=np.float64)
    if d < 0:
        corr[2, 2] = -1.0
    rot = vt.T @ corr @ u.T
    p_aligned = p @ rot
    return float(np.sqrt(np.mean(np.sum((p_aligned - q) ** 2, axis=1))))


def count_polyq_contacts(ca_coords_a: npt.NDArray[np.float64], q_start_idx: int, q_end_idx: int) -> int:
    sub = ca_coords_a[q_start_idx:q_end_idx]
    n = sub.shape[0]
    contacts = 0
    for i in range(n):
        for j in range(i + 4, n):
            if float(np.linalg.norm(sub[i] - sub[j])) <= 6.5:
                contacts += 1
    return contacts


def run_openmm_gbn2_md(
    in_pdb: str,
    out_pdb: str,
    construct_label: str,
    q_len: int,
    seed: int,
    equil_ps: float = 100.0,
    prod_ns: float = 1.0,
    n_frames: int = 50,
) -> pd.DataFrame:
    print(f"[*] Running genuine OpenMM (amber14-all + GBn2, 310 K, {equil_ps:.0f} ps equil + {prod_ns:.1f} ns prod) on {construct_label}...")
    fixer = PDBFixer(filename=in_pdb)
    fixer.findMissingResidues()
    fixer.missingResidues = {}
    fixer.findMissingAtoms()
    fixer.addMissingAtoms()
    fixer.addMissingHydrogens(7.4)

    forcefield = app.ForceField("amber14-all.xml", "implicit/gbn2.xml")
    system = forcefield.createSystem(
        fixer.topology,
        nonbondedMethod=app.NoCutoff,
        constraints=app.HBonds,
        soluteDielectric=1.0,
        solventDielectric=78.5,
    )
    integrator = openmm.LangevinMiddleIntegrator(
        310.0 * unit.kelvin,
        1.0 / unit.picosecond,
        0.002 * unit.picoseconds,
    )
    integrator.setRandomNumberSeed(seed)

    platform, props = select_openmm_platform()
    sim = app.Simulation(fixer.topology, system, integrator, platform, props)
    sim.context.setPositions(fixer.positions)

    # 1. Energy minimization
    sim.minimizeEnergy(maxIterations=1000)

    # 2. Thermal equilibration at 310 K
    sim.context.setVelocitiesToTemperature(310.0 * unit.kelvin, seed)
    equil_steps = int(round((equil_ps * 1000.0) / 2.0))
    sim.step(equil_steps)

    # Record equilibrated t=0 reference CA coordinates
    ca_indices = [a.index for a in fixer.topology.atoms() if a.name == "CA"]
    q_start_idx = 26
    q_end_idx = min(len(ca_indices), 26 + q_len)

    st0 = sim.context.getState(getPositions=True, getEnergy=True)
    pos0_nm = st0.getPositions(asNumpy=True).value_in_unit(unit.nanometer)
    ca_ref_a = np.asarray(pos0_nm[ca_indices] * 10.0, dtype=np.float64)

    dcd_path = os.path.join(TRAJ_DIR, f"{construct_label}_openmm_gbn2_1ns.dcd")
    state_log = os.path.join(TRAJ_DIR, f"{construct_label}_openmm_state.csv")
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

    rows: list[dict[str, object]] = []
    frame_positions: list[openmm.unit.Quantity] = []
    frame_ca_list: list[npt.NDArray[np.float64]] = []

    # Record t=0.00 ns equilibrated reference frame
    pe0_kcal = float(st0.getPotentialEnergy().value_in_unit(unit.kilocalories_per_mole))
    rows.append({
        "Construct": construct_label,
        "Frame": 0,
        "Time_ns": 0.0,
        "Backbone_RMSD_A": 0.0,
        "Radius_of_Gyration_A": round(compute_rg(ca_ref_a), 3),
        "PolyQ_CrossStrand_Contacts": count_polyq_contacts(ca_ref_a, q_start_idx, q_end_idx),
        "OpenMM_Potential_Energy_kcal_mol": round(pe0_kcal, 2),
        "RMSD_Reference_Frame": "equilibrated_t0_after_100ps_310K",
        "ForceField": "amber14-all+gbn2",
    })

    for frame in range(1, n_frames + 1):
        sim.step(steps_per_frame)
        st = sim.context.getState(getPositions=True, getEnergy=True)
        pos_q = st.getPositions()
        pos_nm = st.getPositions(asNumpy=True).value_in_unit(unit.nanometer)
        ca_a = np.asarray(pos_nm[ca_indices] * 10.0, dtype=np.float64)
        pe_kcal = float(st.getPotentialEnergy().value_in_unit(unit.kilocalories_per_mole))
        time_ns = round((frame * steps_per_frame * 2.0) / 1e6, 4)

        rmsd_val = compute_kabsch_rmsd(ca_ref_a, ca_a)
        rg_val = compute_rg(ca_a)
        contacts = count_polyq_contacts(ca_a, q_start_idx, q_end_idx)

        frame_positions.append(pos_q)
        frame_ca_list.append(ca_a)
        rows.append({
            "Construct": construct_label,
            "Frame": frame,
            "Time_ns": time_ns,
            "Backbone_RMSD_A": round(rmsd_val, 3),
            "Radius_of_Gyration_A": round(rg_val, 3),
            "PolyQ_CrossStrand_Contacts": contacts,
            "OpenMM_Potential_Energy_kcal_mol": round(pe_kcal, 2),
            "RMSD_Reference_Frame": "equilibrated_t0_after_100ps_310K",
            "ForceField": "amber14-all+gbn2",
        })

    # Choose the medoid conformation across the second half of production (most representative physical state)
    # and perform a quick 200-step local relaxation so bond geometry is pristine before saving heavy-atom PDB.
    second_half = frame_ca_list[len(frame_ca_list) // 2 :]
    best_i = 0
    best_sum = float("inf")
    for i, ci in enumerate(second_half):
        s_rmsd = sum(compute_kabsch_rmsd(ci, cj) for cj in second_half)
        if s_rmsd < best_sum:
            best_sum = s_rmsd
            best_i = i
    medoid_pos = frame_positions[(len(frame_ca_list) // 2) + best_i]
    sim.context.setPositions(medoid_pos)
    sim.minimizeEnergy(maxIterations=300)
    final_pos = sim.context.getState(getPositions=True).getPositions()

    # Strip hydrogens and write clean heavy-atom PDB preserving original residue numbering & chain A
    modeller = app.Modeller(fixer.topology, final_pos)
    h_atoms = [a for a in modeller.topology.atoms() if a.element is not None and a.element.symbol == "H"]
    modeller.delete(h_atoms)
    for ch in modeller.topology.chains():
        ch.id = "A"
    with open(out_pdb, "w", encoding="utf-8") as fh:
        app.PDBFile.writeFile(modeller.topology, modeller.positions, fh, keepIds=True)

    df_out = pd.DataFrame(rows)
    eq = df_out[df_out["Time_ns"] >= prod_ns * 0.5]
    print(
        f"    -> {construct_label} ({platform.getName()}): Mean RMSD(0.5-{prod_ns:.1f} ns)={eq['Backbone_RMSD_A'].mean():.2f} A | "
        f"Mean Rg={eq['Radius_of_Gyration_A'].mean():.2f} A | "
        f"Mean PE={eq['OpenMM_Potential_Energy_kcal_mol'].mean():.1f} kcal/mol | "
        f"DCD={os.path.basename(dcd_path)} ({os.path.getsize(dcd_path)} B)"
    )
    return df_out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default=None, help="Optional single construct label to re-run (merges into existing CSV)")
    args = ap.parse_args()

    jobs = [
        ("ATXN2_Nterm_22Q_raw.pdb", "ATXN2_Nterm_22Q_sampled.pdb", "WT_22Q", 22, 1022),
        ("ATXN2_Nterm_31Q_raw.pdb", "ATXN2_Nterm_31Q_sampled.pdb", "ALS_31Q", 31, 1031),
        ("ATXN2_Nterm_45Q_raw.pdb", "ATXN2_Nterm_45Q_sampled.pdb", "SCA2_45Q", 45, 1045),
    ]
    out_csv = os.path.join(TABLE_DIR, "step11_md_trajectory_metrics.csv")
    dfs: list[pd.DataFrame] = []
    if args.only and os.path.exists(out_csv):
        df_prev = pd.read_csv(out_csv)
        dfs.append(df_prev[df_prev["Construct"] != args.only].copy())

    for raw_name, out_name, label, q_len, seed in jobs:
        if args.only and label != args.only:
            continue
        dfs.append(
            run_openmm_gbn2_md(
                os.path.join(RAW_PDB_DIR, raw_name),
                os.path.join(SAMPLED_PDB_DIR, out_name),
                label,
                q_len=q_len,
                seed=seed,
                equil_ps=100.0,
                prod_ns=1.0,
                n_frames=50,
            )
        )

    # Copy genuine unscaled AlphaFold LSm+LSm-AD domain (preserves true AlphaFold pLDDT B-factors)
    shutil.copyfile(
        os.path.join(RAW_PDB_DIR, "ATXN2_LSm_LSmAD_WT.pdb"),
        os.path.join(SAMPLED_PDB_DIR, "ATXN2_LSm_LSmAD_WT_sampled.pdb"),
    )

    df_all = pd.concat(dfs, ignore_index=True)
    order_map = {"WT_22Q": 0, "ALS_31Q": 1, "SCA2_45Q": 2}
    df_all["_ord"] = df_all["Construct"].map(lambda c: order_map.get(str(c), 99))
    df_all = df_all.sort_values(["_ord", "Frame"]).drop(columns=["_ord"]).reset_index(drop=True)
    df_all.to_csv(out_csv, index=False)
    print(f"[+] Saved genuine OpenMM MD trajectory metrics to: {out_csv}")

    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.8), dpi=300)
    palette = {"WT_22Q": "#1f78b4", "ALS_31Q": "#ff7f00", "SCA2_45Q": "#e31a1c"}
    for label, col in palette.items():
        sub = df_all[df_all["Construct"] == label]
        axes[0].plot(sub["Time_ns"], sub["Backbone_RMSD_A"], color=col, lw=1.8, label=label)
        axes[1].plot(sub["Time_ns"], sub["Radius_of_Gyration_A"], color=col, lw=1.8, label=label)
        axes[2].plot(sub["Time_ns"], sub["OpenMM_Potential_Energy_kcal_mol"], color=col, lw=1.8, label=label)

    axes[0].set_title("A. OpenMM Backbone RMSD (Ref: Equilibrated t=0)", fontweight="bold")
    axes[0].set_xlabel("Production MD Time (ns)")
    axes[0].set_ylabel("Cα Backbone RMSD (Å)")
    axes[0].legend()

    axes[1].set_title("B. Radius of Gyration (amber14/GBn2, 310 K)", fontweight="bold")
    axes[1].set_xlabel("Production MD Time (ns)")
    axes[1].set_ylabel("Radius of Gyration Rg (Å)")
    axes[1].legend()

    axes[2].set_title("C. OpenMM Potential Energy Trajectory", fontweight="bold")
    axes[2].set_xlabel("Production MD Time (ns)")
    axes[2].set_ylabel("Potential Energy (kcal/mol)")
    axes[2].legend()

    plt.tight_layout()
    out_plot = os.path.join(PLOT_DIR, "step11_openmm_sampling_22Q_vs_45Q.png")
    plt.savefig(out_plot)
    plt.close("all")
    print(f"[+] Saved Step 11 Genuine OpenMM Sampling Plot to: {out_plot}")


if __name__ == "__main__":
    main()
