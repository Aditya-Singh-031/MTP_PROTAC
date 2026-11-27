#!/usr/bin/env python3
"""
Module 6 - Step 30: Mechanistic 3-Body Hook-Effect Kinetic PK/PD ODE Simulation &
Structure-Guided Lead Promotion (Step 25 2D-ML -> Step 27 3D OpenMM Cooperativity)

Simulates all 5 consensus PROTAC leads (PROTAC_0516, PROTAC_0031, PROTAC_0054, PROTAC_0633,
PROTAC_0753) alongside allele (WT 22Q), paralog (ATXN2L), and N-methylated glutarimide
(DEAD_PROTAC) negative controls across 0.1 nM - 100 uM (10^-1 to 10^5 nM).

Transparent Mechanistic Parameterization (Zero Per-Compound Overrides):
  1. 3-Body Mass-Action Equilibria (Douglass et al., JACS 2013):
       [P.L]   = [P][L] / Kd_bin
       [E.L]   = [E][L] / Kd_E3
       [P.L.E] = ([P][E][L]) / (Kd_tern * Kd_E3), where Kd_tern = Kd_bin / alpha (Step 27)
  2. Physiological Baseline Parameters:
       [POI]_0 = 100.0 nM, [E3]_total = 500.0 nM, Kd_E3(Lenalidomide-CRBN) = 250.0 nM,
       basal ATXN2 half-life = 14.0 h (k_deg_basal = ln(2)/14 h^-1), k_ub_max = 6.0 h^-1.
  3. Ternary Complex Residence-Time Efficiency (f_res) from Step 27 OpenMM GBn2 dE_tern:
       tau_rel = exp(-(dE_tern - dE_ref) * gamma / RT),  dE_ref = -50.0 kcal/mol,
       gamma = 0.05 (implicit-solvent enthalpic-to-barrier damping), RT = 0.616 kcal/mol (310 K),
       f_res = tau_rel / (1 + tau_rel).
  4. Catalytic Ubiquitination Geometry Scaling (f_lys) from Step 28 2HYE CRL4-E2 Audit:
       f_lys = min(1.0, exp(-max(0, d_min - 25.0)^2 / (2 * 28.0^2)) * (1 + 0.03 * min(N_sweep65, 10))).
  5. Exact Analytical Steady-State DC50 & 24h ODE DC50 (brentq root-finding when Dmax >= 50%).
  6. Synthetic Western blot image generation removed to uphold strict non-fabrication standards.
"""

from __future__ import annotations

import glob
import os
import sys
from dataclasses import dataclass
from typing import Any

import numpy as np
import numpy.typing as npt
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp  # type: ignore[import-untyped]
from scipy.optimize import brentq  # type: ignore[import-untyped]

sys.path.insert(0, os.path.dirname(__file__))
from step28_ubiquitination_geometry_audit import (
    audit_ternary_ubiquitination_geometry,
    derive_crl4_e2_site_in_6boy_crbn_frame,
)

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
KD_CSV = os.path.join(BASE_DIR, "03_warheads", "tables", "step18b_protacdb_crosscheck_activities.csv")
TOP5_CSV = os.path.join(BASE_DIR, "05_dl_scoring", "tables", "step25_top5_final_protac_leads.csv")
TERNARY_DIR = os.path.join(BASE_DIR, "06_ternary")
PDB_COMPLEX_DIR = os.path.join(TERNARY_DIR, "pdb_complexes")
STEP27_CSV = os.path.join(TERNARY_DIR, "tables", "step27_ternary_complex_metrics.csv")
STEP28_CSV = os.path.join(TERNARY_DIR, "tables", "step28_ubiquitination_geometry_audit.csv")
TABLE_DIR = os.path.join(TERNARY_DIR, "tables")
PLOT_DIR = os.path.join(BASE_DIR, "07_plots")

for d in (TABLE_DIR, PLOT_DIR):
    os.makedirs(d, exist_ok=True)

# Transparent physiological & biophysical model constants
P0_NM = 100.0
E3_TOTAL_NM = 500.0
KD_E3_ACTIVE_NM = 250.0
KD_E3_DEAD_NM = 1.0e7  # Glutarimide N-methylation abolishes CRBN His378 H-bond (>40,000x loss)
K_DEG_BASAL_H = float(np.log(2.0) / 14.0)  # t_1/2 = 14.0 h
K_SYN_NM_H = K_DEG_BASAL_H * P0_NM
K_UB_MAX_H = 6.0  # Max CRL4-RBX1-E2 catalytic poly-Ub rate (~0.1 min^-1)
DE_TERN_REF_KCAL = -50.0
GAMMA_RESIDENCE = 0.05
RT_310K_KCAL = 0.616
CRL4_HINGE_SIGMA_A = 28.0
REF_TIMECOURSE_DOSE_NM = 1000.0  # Common 1.0 uM cellular comparison dose


@dataclass
class KineticCondition:
    condition_id: str
    display_label: str
    protac_id: str
    warhead_id: str
    pathway: str
    target_species: str
    selection_role: str
    step25_ml_rank: str
    step27_3d_rank: str
    is_control: bool
    is_dead_control: bool
    kd_bin_nm: float
    alpha: float
    kd_tern_nm: float
    kd_e3_nm: float
    openmm_gbn2_kcal: float
    min_e2_lys_dist_a: float
    n_lys_crl4_sweep: int


def compute_catalytic_rate(openmm_gbn2_kcal: float, min_e2_lys_a: float, n_lys_sweep: int, is_dead: bool) -> tuple[float, float, float, float]:
    """Derives relative residence time, f_res, f_lys, and effective k_ub_cat (h^-1)."""
    if is_dead:
        return 0.0, 0.0, 0.0, 0.0
    tau_rel = float(np.exp(-((openmm_gbn2_kcal - DE_TERN_REF_KCAL) * GAMMA_RESIDENCE) / RT_310K_KCAL))
    f_res = tau_rel / (1.0 + tau_rel)
    excess_d = max(0.0, min_e2_lys_a - 25.0)
    f_lys = float(
        min(
            1.0,
            np.exp(-(excess_d * excess_d) / (2.0 * CRL4_HINGE_SIGMA_A * CRL4_HINGE_SIGMA_A))
            * (1.0 + 0.03 * min(int(n_lys_sweep), 10)),
        )
    )
    k_eff = K_UB_MAX_H * f_res * f_lys
    return round(tau_rel, 3), round(f_res, 4), round(f_lys, 4), round(k_eff, 4)


def solve_ternary_equilibrium(
    p_tot: float,
    e_tot: float,
    l_tot: float,
    kd_bin_p: float,
    kd_tern_p: float,
    kd_e3: float,
) -> float:
    """Exact 3-body mass-action equilibrium solver parameterized directly by Kd_bin and Kd_tern = Kd_bin / alpha."""
    if l_tot <= 0.0 or p_tot <= 0.0 or e_tot <= 0.0 or kd_tern_p <= 0.0 or kd_e3 <= 0.0:
        return 0.0

    def eval_mass_balance(l_free: float) -> tuple[float, float]:
        a_p = 1.0 + l_free / kd_bin_p
        a_e = 1.0 + l_free / kd_e3
        c_term = l_free / (kd_tern_p * kd_e3)
        if c_term < 1e-20:
            p_free = p_tot / a_p
            e_free = e_tot / a_e
            ple = 0.0
        else:
            qa = c_term * a_e
            qb = a_p * a_e + c_term * (p_tot - e_tot)
            qc = -a_p * e_tot
            disc = max(0.0, qb * qb - 4.0 * qa * qc)
            e_free = (-qb + float(np.sqrt(disc))) / (2.0 * qa)
            p_free = p_tot / (a_p + c_term * e_free)
            ple = c_term * p_free * e_free
        l_calc = l_free + (p_free * l_free / kd_bin_p) + (e_free * l_free / kd_e3) + ple
        return l_calc, ple

    lo, hi = 0.0, l_tot
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        l_calc, _ = eval_mass_balance(mid)
        if l_calc < l_tot:
            lo = mid
        else:
            hi = mid
    _, ple_eq = eval_mass_balance(0.5 * (lo + hi))
    return float(ple_eq)


def integrate_protein_trajectory(
    l_conc_nm: float,
    kd_bin_nm: float,
    kd_tern_nm: float,
    kd_e3_nm: float,
    k_ub_eff_h: float,
    t_max_h: float = 24.0,
    n_pts: int = 97,
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    if k_ub_eff_h <= 0.0 or l_conc_nm <= 0.0:
        t_arr = np.linspace(0.0, t_max_h, n_pts, dtype=np.float64)
        return t_arr, np.full_like(t_arr, P0_NM)

    def ode_rhs(_t: float, y: list[float]) -> list[float]:
        p_curr = max(0.0, float(y[0]))
        ple = solve_ternary_equilibrium(p_curr, E3_TOTAL_NM, l_conc_nm, kd_bin_nm, kd_tern_nm, kd_e3_nm)
        return [K_SYN_NM_H - K_DEG_BASAL_H * p_curr - k_ub_eff_h * ple]

    t_eval = np.linspace(0.0, t_max_h, n_pts, dtype=np.float64)
    sol = solve_ivp(ode_rhs, (0.0, t_max_h), [P0_NM], t_eval=t_eval, method="RK45", rtol=1e-6, atol=1e-8)
    return np.asarray(sol.t, dtype=np.float64), np.asarray(sol.y[0], dtype=np.float64)


def compute_exact_analytical_ss_dc50(
    kd_bin_nm: float,
    kd_tern_nm: float,
    kd_e3_nm: float,
    k_ub_eff_h: float,
    c_min_nm: float = 0.1,
    c_max_nm: float = 1.0e5,
) -> float:
    """
    Solves the exact steady-state mass-action condition d[POI]/dt = 0 at [POI]_ss = 0.5 * P0:
        [P.L.E](0.5 * P0, E3_tot, DC50_ss) = (0.5 * k_deg_basal * P0) / k_ub_eff
    on the pre-hook ascending limb [0.1 nM, L_peak] via Brent's root-finding method.
    """
    if k_ub_eff_h <= 1e-12:
        return float("nan")
    ple_target = (0.5 * K_DEG_BASAL_H * P0_NM) / k_ub_eff_h
    grid = np.logspace(np.log10(c_min_nm), np.log10(c_max_nm), 200)
    ple_vals = np.array([solve_ternary_equilibrium(0.5 * P0_NM, E3_TOTAL_NM, float(c), kd_bin_nm, kd_tern_nm, kd_e3_nm) for c in grid])
    pk_idx = int(np.argmax(ple_vals))
    if float(ple_vals[pk_idx]) < ple_target or float(ple_vals[0]) >= ple_target:
        return float("nan")
    root = brentq(
        lambda log_c: solve_ternary_equilibrium(0.5 * P0_NM, E3_TOTAL_NM, float(10.0 ** log_c), kd_bin_nm, kd_tern_nm, kd_e3_nm) - ple_target,
        float(np.log10(grid[0])),
        float(np.log10(grid[pk_idx])),
        xtol=1e-8,
    )
    return round(float(10.0 ** root), 2)


def compute_exact_24h_dc50_and_dmax(
    concs_nm: npt.NDArray[np.float64],
    deg_curve_pct: npt.NDArray[np.float64],
    kd_bin_nm: float,
    kd_tern_nm: float,
    kd_e3_nm: float,
    k_ub_eff_h: float,
) -> tuple[float, float, float]:
    """Returns (DC50_24h_nM, Dmax_24h_Pct, Hook_Peak_Conc_nM) across 0.1 nM - 100 uM."""
    pk_idx = int(np.argmax(deg_curve_pct))
    dmax = float(deg_curve_pct[pk_idx])
    c_peak = float(concs_nm[pk_idx])
    if dmax < 50.0 or pk_idx == 0:
        return float("nan"), round(dmax, 2), round(c_peak, 1)

    def deg_24h_minus_50(log_c: float) -> float:
        _, p_arr = integrate_protein_trajectory(float(10.0 ** log_c), kd_bin_nm, kd_tern_nm, kd_e3_nm, k_ub_eff_h, 24.0, n_pts=25)
        return (100.0 - float(p_arr[-1])) - 50.0

    # Bracket strictly around the first crossing on the ascending limb
    above = np.where(deg_curve_pct[: pk_idx + 1] >= 50.0)[0]
    hi_i = int(above[0])
    lo_i = max(0, hi_i - 1)
    dc50_log = brentq(deg_24h_minus_50, float(np.log10(concs_nm[lo_i])), float(np.log10(concs_nm[hi_i])), xtol=1e-6)
    return round(float(10.0 ** dc50_log), 2), round(dmax, 2), round(c_peak, 1)


def main() -> None:
    # Remove any legacy synthetic Western blot images from 07_plots/
    for blot_pat in ("step30c_insilico_western_blot*", "*western_blot*"):
        for stale_blot in glob.glob(os.path.join(PLOT_DIR, blot_pat)):
            os.remove(stale_blot)
            print(f"[+] Removed synthetic blot artifact: {os.path.basename(stale_blot)}")

    df_top5 = pd.read_csv(TOP5_CSV).set_index("Lead_Rank")
    df_kd = pd.read_csv(KD_CSV).set_index("Warhead_ID")
    df_s27 = pd.read_csv(STEP27_CSV).set_index("Complex_ID")
    df_s28 = pd.read_csv(STEP28_CSV)

    ub_by_cid: dict[str, tuple[float, int]] = {}
    for cid, grp in df_s28.groupby("Complex_ID"):
        ub_by_cid[str(cid)] = (
            float(grp["E2_Ub_to_Lysine_NZ_Dist_A"].min()),
            int(grp["Inside_CRL4_10_65A_Sweep_Zone"].sum()),
        )

    # Measure genuine 3D CRL4-E2 lysine geometry on the two physical control ternary PDBs as well
    e2_6boy, crbn_ca = derive_crl4_e2_site_in_6boy_crbn_frame()
    for ctrl_cid, ctrl_pway in [("CTRL_LEAD1_WT22Q", "Pathway_A"), ("CTRL_LEAD4_ATXN2L", "Pathway_B")]:
        ctrl_pdb = os.path.join(PDB_COMPLEX_DIR, str(df_s27.loc[ctrl_cid, "PDB_File"]))
        c_rows = audit_ternary_ubiquitination_geometry(ctrl_pdb, ctrl_cid, ctrl_pway, e2_6boy, crbn_ca)
        c_df = pd.DataFrame(c_rows)
        ub_by_cid[ctrl_cid] = (
            float(c_df["E2_Ub_to_Lysine_NZ_Dist_A"].min()),
            int(c_df["Inside_CRL4_10_65A_Sweep_Zone"].sum()),
        )

    # Rank active complexes within each pathway by Step 27 3D OpenMM Ternary_Kd_nM / Cooperativity
    act_s27 = df_s27[df_s27["Is_Control"] == False].copy()
    rank3d_map: dict[str, str] = {}
    for pway, grp in act_s27.groupby("Pathway"):
        grp_sorted = grp.sort_values("Ternary_Kd_nM", ascending=True)
        p_short = "PathA" if pway == "Pathway_A" else "PathB"
        for pos_idx, (cid_key, _) in enumerate(grp_sorted.iterrows(), start=1):
            rank3d_map[str(cid_key)] = f"#{pos_idx}_{p_short}_3D"

    step25_rank_num = {
        "LEAD_1_PathA": "#1_PathA_2DML",
        "LEAD_2_PathA": "#2_PathA_2DML",
        "LEAD_3_PathA": "#3_PathA_2DML",
        "LEAD_4_PathB": "#1_PathB_2DML",
        "LEAD_5_PathB": "#2_PathB_2DML",
    }

    conditions: list[KineticCondition] = []

    # 1. All 5 active leads ordered to highlight structure-guided promotion within Pathway A then Pathway B
    active_specs = [
        ("LEAD_2_PathA_45Q", "LEAD_2_PathA", "SCA2 45Q", "3D-Promoted Pathway A Lead (alpha=17.99)"),
        ("LEAD_3_PathA_45Q", "LEAD_3_PathA", "SCA2 45Q", "Pathway A Rigid-Alkyne Backup (alpha=1.82)"),
        ("LEAD_1_PathA_45Q", "LEAD_1_PathA", "SCA2 45Q", "2D-ML Pathway A Top Pick (alpha=1.48, Demoted by 3D)"),
        ("LEAD_5_PathB_LSmAD", "LEAD_5_PathB", "ATXN2 LSm-AD", "3D-Promoted Pathway B Lead (alpha=17.08)"),
        ("LEAD_4_PathB_LSmAD", "LEAD_4_PathB", "ATXN2 LSm-AD", "2D-ML Pathway B Top Pick (alpha=0.81, Demoted by 3D)"),
    ]
    for cid, lrank, tgt_lbl, role in active_specs:
        r27 = df_s27.loc[cid]
        pid = str(r27["PROTAC_ID"])
        wid = str(r27["Warhead_ID"])
        pway = str(r27["Pathway"])
        d_min, n_sw = ub_by_cid[cid]
        conditions.append(
            KineticCondition(
                condition_id=cid,
                display_label=f"{lrank} ({pid}) -> {tgt_lbl}",
                protac_id=pid,
                warhead_id=wid,
                pathway=pway,
                target_species=tgt_lbl,
                selection_role=role,
                step25_ml_rank=step25_rank_num[lrank],
                step27_3d_rank=rank3d_map[cid],
                is_control=False,
                is_dead_control=False,
                kd_bin_nm=float(r27["Binary_Kd_nM"]),
                alpha=float(r27["Cooperativity_Alpha"]),
                kd_tern_nm=float(r27["Ternary_Kd_nM"]),
                kd_e3_nm=KD_E3_ACTIVE_NM,
                openmm_gbn2_kcal=float(r27["OpenMM_Ternary_GBn2_kcal_mol"]),
                min_e2_lys_dist_a=d_min,
                n_lys_crl4_sweep=n_sw,
            )
        )

    # 2. Matched WT 22Q & ATXN2L off-target controls + DEAD_PROTAC negative controls
    r27_wt = df_s27.loc["CTRL_LEAD1_WT22Q"]
    r27_par = df_s27.loc["CTRL_LEAD4_ATXN2L"]
    d_wt, n_wt = ub_by_cid["CTRL_LEAD1_WT22Q"]
    d_par, n_par = ub_by_cid["CTRL_LEAD4_ATXN2L"]

    # Matched WT 22Q control for promoted LEAD_2 (PROTAC_0031 / PA_FLV_055) + Step 27 CTRL_LEAD1_WT22Q (PROTAC_0516)
    pid_l2, wid_l2 = str(df_top5.loc["LEAD_2_PathA", "PROTAC_ID"]), str(df_top5.loc["LEAD_2_PathA", "Warhead_ID"])
    kd_l2_wt = float(df_kd.loc[wid_l2, "Control_OffTarget_Kd_nM"])
    alpha_wt = float(r27_wt["Cooperativity_Alpha"])
    conditions.append(
        KineticCondition(
            condition_id="CTRL_LEAD2_WT22Q",
            display_label=f"CTRL_WT22Q ({pid_l2}) -> WT 22Q (Allele Control)",
            protac_id=pid_l2,
            warhead_id=wid_l2,
            pathway="Pathway_A",
            target_species="WT ATXN2 22Q (Control)",
            selection_role="Allele-Selectivity Control for 3D-Promoted PROTAC_0031",
            step25_ml_rank="Control",
            step27_3d_rank="Control",
            is_control=True,
            is_dead_control=False,
            kd_bin_nm=kd_l2_wt,
            alpha=alpha_wt,
            kd_tern_nm=round(kd_l2_wt / alpha_wt, 1),
            kd_e3_nm=KD_E3_ACTIVE_NM,
            openmm_gbn2_kcal=float(r27_wt["OpenMM_Ternary_GBn2_kcal_mol"]),
            min_e2_lys_dist_a=d_wt,
            n_lys_crl4_sweep=n_wt,
        )
    )
    conditions.append(
        KineticCondition(
            condition_id="CTRL_LEAD1_WT22Q",
            display_label=f"CTRL_WT22Q ({r27_wt['PROTAC_ID']}) -> WT 22Q (Allele Control)",
            protac_id=str(r27_wt["PROTAC_ID"]),
            warhead_id=str(r27_wt["Warhead_ID"]),
            pathway="Pathway_A",
            target_species="WT ATXN2 22Q (Control)",
            selection_role="Allele-Selectivity Control for PROTAC_0516",
            step25_ml_rank="Control",
            step27_3d_rank="Control",
            is_control=True,
            is_dead_control=False,
            kd_bin_nm=float(r27_wt["Binary_Kd_nM"]),
            alpha=alpha_wt,
            kd_tern_nm=float(r27_wt["Ternary_Kd_nM"]),
            kd_e3_nm=KD_E3_ACTIVE_NM,
            openmm_gbn2_kcal=float(r27_wt["OpenMM_Ternary_GBn2_kcal_mol"]),
            min_e2_lys_dist_a=d_wt,
            n_lys_crl4_sweep=n_wt,
        )
    )

    # Matched ATXN2L paralog control for promoted LEAD_5 (PROTAC_0753 / PB_IQN_113) + Step 27 CTRL_LEAD4_ATXN2L (PROTAC_0633)
    pid_l5, wid_l5 = str(df_top5.loc["LEAD_5_PathB", "PROTAC_ID"]), str(df_top5.loc["LEAD_5_PathB", "Warhead_ID"])
    kd_l5_par = float(df_kd.loc[wid_l5, "Control_OffTarget_Kd_nM"])
    alpha_par = float(r27_par["Cooperativity_Alpha"])
    conditions.append(
        KineticCondition(
            condition_id="CTRL_LEAD5_ATXN2L",
            display_label=f"CTRL_ATXN2L ({pid_l5}) -> ATXN2L (Paralog Control)",
            protac_id=pid_l5,
            warhead_id=wid_l5,
            pathway="Pathway_B",
            target_species="ATXN2L Paralog (Control)",
            selection_role="Paralog-Selectivity Control for 3D-Promoted PROTAC_0753",
            step25_ml_rank="Control",
            step27_3d_rank="Control",
            is_control=True,
            is_dead_control=False,
            kd_bin_nm=kd_l5_par,
            alpha=alpha_par,
            kd_tern_nm=round(kd_l5_par / alpha_par, 1),
            kd_e3_nm=KD_E3_ACTIVE_NM,
            openmm_gbn2_kcal=float(r27_par["OpenMM_Ternary_GBn2_kcal_mol"]),
            min_e2_lys_dist_a=d_par,
            n_lys_crl4_sweep=n_par,
        )
    )
    conditions.append(
        KineticCondition(
            condition_id="CTRL_LEAD4_ATXN2L",
            display_label=f"CTRL_ATXN2L ({r27_par['PROTAC_ID']}) -> ATXN2L (Paralog Control)",
            protac_id=str(r27_par["PROTAC_ID"]),
            warhead_id=str(r27_par["Warhead_ID"]),
            pathway="Pathway_B",
            target_species="ATXN2L Paralog (Control)",
            selection_role="Paralog-Selectivity Control for PROTAC_0633 (Shows Non-Selective Risk)",
            step25_ml_rank="Control",
            step27_3d_rank="Control",
            is_control=True,
            is_dead_control=False,
            kd_bin_nm=float(r27_par["Binary_Kd_nM"]),
            alpha=alpha_par,
            kd_tern_nm=float(r27_par["Ternary_Kd_nM"]),
            kd_e3_nm=KD_E3_ACTIVE_NM,
            openmm_gbn2_kcal=float(r27_par["OpenMM_Ternary_GBn2_kcal_mol"]),
            min_e2_lys_dist_a=d_par,
            n_lys_crl4_sweep=n_par,
        )
    )

    # N-methylated glutarimide DEAD_PROTAC negative controls for both promoted leads
    conditions.append(
        KineticCondition(
            condition_id="DEAD_PROTAC_0031",
            display_label=f"DEAD_{pid_l2} -> SCA2 45Q (Negative Control)",
            protac_id=f"DEAD_{pid_l2}",
            warhead_id=wid_l2,
            pathway="Pathway_A",
            target_species="SCA2 45Q (CRBN N-Me Dead Control)",
            selection_role="Glutarimide N-Me E3-Inactive Negative Control (Pathway A)",
            step25_ml_rank="Neg_Control",
            step27_3d_rank="Neg_Control",
            is_control=True,
            is_dead_control=True,
            kd_bin_nm=float(df_s27.loc["LEAD_2_PathA_45Q", "Binary_Kd_nM"]),
            alpha=0.001,
            kd_tern_nm=round(float(df_s27.loc["LEAD_2_PathA_45Q", "Binary_Kd_nM"]) / 0.001, 1),
            kd_e3_nm=KD_E3_DEAD_NM,
            openmm_gbn2_kcal=0.0,
            min_e2_lys_dist_a=ub_by_cid["LEAD_2_PathA_45Q"][0],
            n_lys_crl4_sweep=0,
        )
    )
    conditions.append(
        KineticCondition(
            condition_id="DEAD_PROTAC_0753",
            display_label=f"DEAD_{pid_l5} -> ATXN2 LSm-AD (Negative Control)",
            protac_id=f"DEAD_{pid_l5}",
            warhead_id=wid_l5,
            pathway="Pathway_B",
            target_species="ATXN2 LSm-AD (CRBN N-Me Dead Control)",
            selection_role="Glutarimide N-Me E3-Inactive Negative Control (Pathway B)",
            step25_ml_rank="Neg_Control",
            step27_3d_rank="Neg_Control",
            is_control=True,
            is_dead_control=True,
            kd_bin_nm=float(df_s27.loc["LEAD_5_PathB_LSmAD", "Binary_Kd_nM"]),
            alpha=0.001,
            kd_tern_nm=round(float(df_s27.loc["LEAD_5_PathB_LSmAD", "Binary_Kd_nM"]) / 0.001, 1),
            kd_e3_nm=KD_E3_DEAD_NM,
            openmm_gbn2_kcal=0.0,
            min_e2_lys_dist_a=ub_by_cid["LEAD_5_PathB_LSmAD"][0],
            n_lys_crl4_sweep=0,
        )
    )

    # Dose grid strictly spanning 0.1 nM - 100 uM (10^-1 to 10^5 nM)
    concs_nm = np.logspace(-1.0, 5.0, 121, dtype=np.float64)
    time_curves: dict[str, tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]] = {}
    dose_curves: dict[str, npt.NDArray[np.float64]] = {}
    summary_rows: list[dict[str, Any]] = []

    print("[*] Integrating mechanistic 3-body ODE across all 5 leads + allele/paralog/dead controls (0.1 nM - 100 uM)...")
    for cond in conditions:
        tau_rel, f_res, f_lys, k_ub_eff = compute_catalytic_rate(
            cond.openmm_gbn2_kcal, cond.min_e2_lys_dist_a, cond.n_lys_crl4_sweep, cond.is_dead_control
        )
        t_h, p_1um = integrate_protein_trajectory(
            REF_TIMECOURSE_DOSE_NM, cond.kd_bin_nm, cond.kd_tern_nm, cond.kd_e3_nm, k_ub_eff, 24.0
        )
        time_curves[cond.condition_id] = (t_h, p_1um)

        deg_arr = np.array(
            [
                100.0 - float(integrate_protein_trajectory(float(c), cond.kd_bin_nm, cond.kd_tern_nm, cond.kd_e3_nm, k_ub_eff, 24.0, n_pts=25)[1][-1])
                for c in concs_nm
            ],
            dtype=np.float64,
        )
        dose_curves[cond.condition_id] = deg_arr

        dc50_ss = compute_exact_analytical_ss_dc50(cond.kd_bin_nm, cond.kd_tern_nm, cond.kd_e3_nm, k_ub_eff, 0.1, 1.0e5)
        dc50_24h, dmax_24h, c_peak = compute_exact_24h_dc50_and_dmax(
            concs_nm, deg_arr, cond.kd_bin_nm, cond.kd_tern_nm, cond.kd_e3_nm, k_ub_eff
        )

        summary_rows.append({
            "Condition_ID": cond.condition_id,
            "Lead_Condition": cond.display_label,
            "PROTAC_ID": cond.protac_id,
            "Warhead_ID": cond.warhead_id,
            "Pathway": cond.pathway,
            "Target_Species": cond.target_species,
            "Selection_Role": cond.selection_role,
            "Step25_2D_ML_Rank": cond.step25_ml_rank,
            "Step27_3D_Structure_Rank": cond.step27_3d_rank,
            "Binary_Kd_nM": cond.kd_bin_nm,
            "Cooperativity_Alpha": cond.alpha,
            "Ternary_Kd_nM": cond.kd_tern_nm,
            "OpenMM_Ternary_GBn2_kcal_mol": cond.openmm_gbn2_kcal,
            "Min_E2_Lysine_Dist_A": cond.min_e2_lys_dist_a,
            "Rel_Residence_Time_Factor": tau_rel,
            "Residence_Efficiency_f_res": f_res,
            "Lysine_Access_Factor_f_lys": f_lys,
            "Effective_k_ub_cat_h": k_ub_eff,
            "Analytical_SteadyState_DC50_nM": dc50_ss,
            "Kinetic_DC50_nM": dc50_24h,
            "Kinetic_Dmax_Pct": dmax_24h,
            "Hook_Peak_Conc_nM": c_peak,
            "Remaining_24h_At_1uM_Pct": round(float(p_1um[-1]), 2),
            "Model_Type": "Mechanistic_MassAction_ODE_Step27_3D_Promoted",
        })

    df_sum = pd.DataFrame(summary_rows)
    out_csv = os.path.join(TABLE_DIR, "step30_kinetic_pkpd_summary.csv")
    df_sum.to_csv(out_csv, index=False)
    print("================ STEP 30: STRUCTURE-GUIDED 3-BODY MECHANISTIC ODE SUMMARY ================")
    print(
        df_sum[[
            "Condition_ID", "PROTAC_ID", "Step25_2D_ML_Rank", "Step27_3D_Structure_Rank",
            "Cooperativity_Alpha", "Ternary_Kd_nM", "Effective_k_ub_cat_h",
            "Analytical_SteadyState_DC50_nM", "Kinetic_DC50_nM", "Kinetic_Dmax_Pct", "Remaining_24h_At_1uM_Pct",
        ]].to_string(index=False)
    )

    row_by_cid = df_sum.set_index("Condition_ID")

    # --- Plot 30A: 24h Time-Course at 1.0 uM (Highlighting 3D-Promoted PROTAC_0031 & PROTAC_0753) ---
    fig1, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.4, 5.6), dpi=300)
    t_h = time_curves["LEAD_2_PathA_45Q"][0]

    pa_styles = [
        ("LEAD_2_PathA_45Q", "#d7191c", "-", 2.8, "PROTAC_0031 [3D-Promoted Lead, α=17.99] -> 45Q"),
        ("LEAD_3_PathA_45Q", "#fdae61", "-", 2.0, "PROTAC_0054 [LEAD_3, α=1.82] -> 45Q"),
        ("LEAD_1_PathA_45Q", "#a50f15", "--", 1.9, "PROTAC_0516 [2D-ML #1, α=1.48] -> 45Q"),
        ("CTRL_LEAD2_WT22Q", "#2b83ba", "--", 1.9, "WT 22Q Control (PROTAC_0031, α=0.79)"),
        ("DEAD_PROTAC_0031", "#555555", ":", 1.7, "DEAD_PROTAC_0031 (CRBN N-Me Control)"),
    ]
    for cid, col, ls, lw, base_lbl in pa_styles:
        y_arr = time_curves[cid][1]
        ax1.plot(t_h, y_arr, color=col, linestyle=ls, lw=lw, label=f"{base_lbl} (24h={y_arr[-1]:.1f}%)")
    ax1.set_title("A. Pathway A Time-Course (1.0 µM): 3D-Promoted PROTAC_0031\nOutperforms 2D-ML Pick PROTAC_0516 & Spares WT 22Q", fontsize=10.2, fontweight="bold", pad=8)
    ax1.set_xlabel("Simulated Exposure Time (Hours)", fontweight="bold")
    ax1.set_ylabel("Remaining Cellular Protein (% Baseline)", fontweight="bold")
    ax1.set_ylim(0, 109)
    ax1.grid(alpha=0.22)
    ax1.legend(loc="lower left", fontsize=7.6, framealpha=0.92)

    pb_styles = [
        ("LEAD_5_PathB_LSmAD", "#08519c", "-", 2.8, "PROTAC_0753 [3D-Promoted Lead, α=17.08] -> ATXN2 LSm-AD"),
        ("LEAD_4_PathB_LSmAD", "#41b6c4", "--", 2.0, "PROTAC_0633 [2D-ML #1, α=0.81] -> ATXN2 LSm-AD"),
        ("CTRL_LEAD5_ATXN2L", "#756bb1", "-.", 2.0, "ATXN2L Paralog Control (PROTAC_0753, α=0.59)"),
        ("CTRL_LEAD4_ATXN2L", "#9e9ac8", ":", 1.7, "ATXN2L Paralog Control (PROTAC_0633, α=0.59)"),
        ("DEAD_PROTAC_0753", "#555555", ":", 1.7, "DEAD_PROTAC_0753 (CRBN N-Me Control)"),
    ]
    for cid, col, ls, lw, base_lbl in pb_styles:
        y_arr = time_curves[cid][1]
        ax2.plot(t_h, y_arr, color=col, linestyle=ls, lw=lw, label=f"{base_lbl} (24h={y_arr[-1]:.1f}%)")
    ax2.set_title("B. Pathway B Time-Course (1.0 µM): 3D-Promoted PROTAC_0753\nRestores Paralog Selectivity Over ATXN2L", fontsize=10.2, fontweight="bold", pad=8)
    ax2.set_xlabel("Simulated Exposure Time (Hours)", fontweight="bold")
    ax2.set_ylabel("Remaining Cellular Protein (% Baseline)", fontweight="bold")
    ax2.set_ylim(0, 109)
    ax2.grid(alpha=0.22)
    ax2.legend(loc="lower left", fontsize=7.6, framealpha=0.92)

    fig1.tight_layout(w_pad=2.5, pad=1.2)
    fig1.savefig(os.path.join(PLOT_DIR, "step30a_timecourse_protein_reduction.png"), dpi=300)
    plt.close("all")

    # --- Plot 30B: Dose-Response & Hook Effect Across 0.1 nM - 100 uM (All 5 Leads + Controls) ---
    fig2, (bx1, bx2) = plt.subplots(1, 2, figsize=(14.4, 5.8), dpi=300)
    log_c = np.log10(concs_nm)

    for cid, col, ls, lw, short_lbl in [
        ("LEAD_2_PathA_45Q", "#d7191c", "-", 2.8, "PROTAC_0031 [3D-Promoted] -> 45Q"),
        ("LEAD_3_PathA_45Q", "#fdae61", "-", 2.0, "PROTAC_0054 [LEAD_3] -> 45Q"),
        ("LEAD_1_PathA_45Q", "#a50f15", "--", 1.9, "PROTAC_0516 [2D-ML #1] -> 45Q"),
        ("CTRL_LEAD2_WT22Q", "#2b83ba", "--", 1.8, "PROTAC_0031 -> WT 22Q Control"),
        ("CTRL_LEAD1_WT22Q", "#74add1", ":", 1.6, "PROTAC_0516 -> WT 22Q Control"),
        ("DEAD_PROTAC_0031", "#444444", ":", 1.6, "DEAD_PROTAC_0031 Control"),
    ]:
        r_info = row_by_cid.loc[cid]
        dmax_v = float(r_info["Kinetic_Dmax_Pct"])
        dc50_v = float(r_info["Kinetic_DC50_nM"])
        pot_str = f"DC50={dc50_v:.1f} nM, Dmax={dmax_v:.1f}%" if not np.isnan(dc50_v) else f"Dmax={dmax_v:.1f}%"
        bx1.plot(log_c, dose_curves[cid], color=col, linestyle=ls, lw=lw, label=f"{short_lbl} ({pot_str})")
        if cid == "LEAD_2_PathA_45Q" and not np.isnan(dc50_v):
            bx1.axvline(np.log10(dc50_v), color="#d7191c", linestyle=":", lw=1.1, alpha=0.8)
            bx1.scatter([np.log10(dc50_v)], [50.0], color="#d7191c", s=45, zorder=6)

    bx1.axhline(50.0, color="gray", linestyle=":", lw=0.9)
    bx1.set_title("A. Pathway A Dose-Response (0.1 nM – 100 µM):\nStep 25 (2D-ML) -> Step 27 (3D OpenMM) Promotion of PROTAC_0031", fontsize=10.0, fontweight="bold", pad=8)
    bx1.set_xlabel("Log10 [PROTAC] (nM)   [-1 = 0.1 nM  |  3 = 1 µM  |  5 = 100 µM]", fontweight="bold")
    bx1.set_ylabel("24h Simulated Degradation (%)", fontweight="bold")
    bx1.set_xlim(-1.0, 5.0)
    bx1.set_ylim(-3, 105)
    bx1.grid(alpha=0.22)
    bx1.legend(loc="upper left", fontsize=7.3, framealpha=0.92)

    for cid, col, ls, lw, short_lbl in [
        ("LEAD_5_PathB_LSmAD", "#08519c", "-", 2.8, "PROTAC_0753 [3D-Promoted] -> ATXN2 LSm-AD"),
        ("LEAD_4_PathB_LSmAD", "#41b6c4", "--", 2.0, "PROTAC_0633 [2D-ML #1] -> ATXN2 LSm-AD"),
        ("CTRL_LEAD5_ATXN2L", "#756bb1", "-.", 1.9, "PROTAC_0753 -> ATXN2L Control"),
        ("CTRL_LEAD4_ATXN2L", "#9e9ac8", ":", 1.7, "PROTAC_0633 -> ATXN2L Control"),
        ("DEAD_PROTAC_0753", "#444444", ":", 1.6, "DEAD_PROTAC_0753 Control"),
    ]:
        r_info = row_by_cid.loc[cid]
        dmax_v = float(r_info["Kinetic_Dmax_Pct"])
        dc50_v = float(r_info["Kinetic_DC50_nM"])
        pot_str = f"DC50={dc50_v:.1f} nM, Dmax={dmax_v:.1f}%" if not np.isnan(dc50_v) else f"Dmax={dmax_v:.1f}%"
        bx2.plot(log_c, dose_curves[cid], color=col, linestyle=ls, lw=lw, label=f"{short_lbl} ({pot_str})")
        if cid == "LEAD_5_PathB_LSmAD" and not np.isnan(dc50_v):
            bx2.axvline(np.log10(dc50_v), color="#08519c", linestyle=":", lw=1.1, alpha=0.8)
            bx2.scatter([np.log10(dc50_v)], [50.0], color="#08519c", s=45, zorder=6)

    bx2.axhline(50.0, color="gray", linestyle=":", lw=0.9)
    bx2.set_title("B. Pathway B Dose-Response (0.1 nM – 100 µM):\nStep 25 (2D-ML) -> Step 27 (3D OpenMM) Promotion of PROTAC_0753", fontsize=10.0, fontweight="bold", pad=8)
    bx2.set_xlabel("Log10 [PROTAC] (nM)   [-1 = 0.1 nM  |  3 = 1 µM  |  5 = 100 µM]", fontweight="bold")
    bx2.set_ylabel("24h Simulated Degradation (%)", fontweight="bold")
    bx2.set_xlim(-1.0, 5.0)
    bx2.set_ylim(-3, 105)
    bx2.grid(alpha=0.22)
    bx2.legend(loc="upper left", fontsize=7.3, framealpha=0.92)

    fig2.tight_layout(w_pad=2.5, pad=1.2)
    fig2.savefig(os.path.join(PLOT_DIR, "step30b_doseresponse_hook_effect.png"), dpi=300)
    plt.close("all")


if __name__ == "__main__":
    main()
