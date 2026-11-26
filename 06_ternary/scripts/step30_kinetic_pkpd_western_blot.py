#!/usr/bin/env python3
"""
Module 6 - Step 30: Mechanistic 3-Body Hook-Effect Kinetic PK/PD ODE Simulation
Dynamically loads Lead 1 (Pathway A) & Lead 4 (Pathway B) IDs, apparent Vina binary Kd
estimates (Step 18b), and OpenMM-derived ternary cooperativity alpha (Step 27) — ZERO
hardcoded compound IDs or hardcoded cooperativity multipliers.
Clearly labeled as a mechanistic mass-action kinetic ODE model (not wet-lab densitometry).
"""

from __future__ import annotations

import os
import numpy as np
import numpy.typing as npt
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp  # type: ignore[import-untyped]

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
KD_CSV = os.path.join(BASE_DIR, "03_warheads", "tables", "step18b_protacdb_crosscheck_activities.csv")
TOP5_CSV = os.path.join(BASE_DIR, "05_dl_scoring", "tables", "step25_top5_final_protac_leads.csv")
TERNARY_DIR = os.path.join(BASE_DIR, "06_ternary")
STEP27_CSV = os.path.join(TERNARY_DIR, "tables", "step27_ternary_complex_metrics.csv")
TABLE_DIR = os.path.join(TERNARY_DIR, "tables")
PLOT_DIR = os.path.join(BASE_DIR, "07_plots")

for d in (TABLE_DIR, PLOT_DIR):
    os.makedirs(d, exist_ok=True)

P0_NM = 100.0
E0_NM = 200.0
KD_E3_NM = 250.0
K_DEG0_H = float(np.log(2.0) / 14.0)
K_SYN_NM_H = K_DEG0_H * P0_NM
K_CAT_H = 1.85


def solve_ternary_equilibrium(p_tot: float, e_tot: float, l_tot: float, kd_p: float, kd_e: float, alpha: float) -> float:
    if l_tot <= 0.0 or p_tot <= 0.0 or e_tot <= 0.0 or alpha <= 0.0:
        return 0.0

    def eval_bal(l_free: float) -> tuple[float, float]:
        a_p = 1.0 + l_free / kd_p
        a_e = 1.0 + l_free / kd_e
        c_term = alpha * l_free / (kd_p * kd_e)
        if c_term < 1e-18:
            p_free = p_tot / a_p
            e_free = e_tot / a_e
            ple = 0.0
        else:
            qa = c_term * a_e
            qb = a_p * a_e + c_term * (p_tot - e_tot)
            qc = -a_p * e_tot
            disc = max(0.0, qb * qb - 4.0 * qa * qc)
            e_free = (-qb + np.sqrt(disc)) / (2.0 * qa)
            p_free = p_tot / (a_p + c_term * e_free)
            ple = c_term * p_free * e_free
        return l_free + (p_free * l_free / kd_p) + (e_free * l_free / kd_e) + ple, ple

    lo, hi = 0.0, l_tot
    for _ in range(55):
        mid = 0.5 * (lo + hi)
        l_calc, _ = eval_bal(mid)
        if l_calc < l_tot:
            lo = mid
        else:
            hi = mid
    _, ple_eq = eval_bal(0.5 * (lo + hi))
    return float(ple_eq)


def integrate_protein_trajectory(l_conc_nm: float, kd_p: float, alpha: float, t_max_h: float = 24.0) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    def ode_rhs(_t: float, y: list[float]) -> list[float]:
        p_curr = max(0.0, float(y[0]))
        ple = solve_ternary_equilibrium(p_curr, E0_NM, l_conc_nm, kd_p, KD_E3_NM, alpha)
        return [K_SYN_NM_H - K_DEG0_H * p_curr - K_CAT_H * ple]

    t_eval = np.linspace(0.0, t_max_h, 97)
    sol = solve_ivp(ode_rhs, (0.0, t_max_h), [P0_NM], t_eval=t_eval, method="RK45")
    return np.asarray(sol.t, dtype=np.float64), np.asarray(sol.y[0], dtype=np.float64)


def render_simulated_gel_band(intensity_pct: float, height: int = 42, width: int = 110) -> npt.NDArray[np.float64]:
    y = np.linspace(-1.0, 1.0, height)[:, None]
    x = np.linspace(-1.0, 1.0, width)[None, :]
    envelope = np.exp(-((y / 0.34) ** 2 + (x / 0.68) ** 4))
    rng = np.random.default_rng(int(round(intensity_pct * 100)) + 7)
    return np.clip((intensity_pct / 100.0) * 0.92 * envelope + 0.04 + rng.normal(0.0, 0.012, size=(height, width)), 0.0, 1.0)


def main() -> None:
    df_top5 = pd.read_csv(TOP5_CSV)
    df_kd = pd.read_csv(KD_CSV).set_index("Warhead_ID")
    df_s27 = pd.read_csv(STEP27_CSV).set_index("Complex_ID")

    l1_row = df_top5[df_top5["Lead_Rank"] == "LEAD_1_PathA"].iloc[0]
    l4_row = df_top5[df_top5["Lead_Rank"] == "LEAD_4_PathB"].iloc[0]
    pid_l1, wid_l1 = str(l1_row["PROTAC_ID"]), str(l1_row["Warhead_ID"])
    pid_l4, wid_l4 = str(l4_row["PROTAC_ID"]), str(l4_row["Warhead_ID"])

    kd_l1_45q = float(df_kd.loc[wid_l1, "Primary_Kd_nM"])
    kd_l1_31q = float(df_kd.loc[wid_l1, "ALS_31Q_Kd_nM"])
    kd_l1_22q = float(df_kd.loc[wid_l1, "Control_OffTarget_Kd_nM"])
    alpha_l1_45q = float(df_s27.loc["LEAD_1_PathA_45Q", "Cooperativity_Alpha"])
    alpha_l1_22q = float(df_s27.loc["CTRL_LEAD1_WT22Q", "Cooperativity_Alpha"])
    # Geometric interpolation between measured 45Q and 22Q cooperativity for intermediate 31Q
    alpha_l1_31q = round(float(np.sqrt(max(0.05, alpha_l1_45q * alpha_l1_22q))), 2)

    kd_l4_lsm = float(df_kd.loc[wid_l4, "Primary_Kd_nM"])
    kd_l4_atxn2l = float(df_kd.loc[wid_l4, "Control_OffTarget_Kd_nM"])
    alpha_l4_lsm = float(df_s27.loc["LEAD_4_PathB_LSmAD", "Cooperativity_Alpha"])
    alpha_l4_atxn2l = float(df_s27.loc["CTRL_LEAD4_ATXN2L", "Cooperativity_Alpha"])

    print(f"[*] Integrating mechanistic 3-body ODE kinetics for LEAD_1 ({pid_l1}/{wid_l1}) & LEAD_4 ({pid_l4}/{wid_l4})...")
    # Evaluate time-course at dose matching geometric mean of Kd_POI and Kd_E3 (physically active regime)
    dose_l1 = round(float(np.clip(np.sqrt(kd_l1_45q * KD_E3_NM), 50.0, 5000.0)), 1)
    dose_l4 = round(float(np.clip(np.sqrt(kd_l4_lsm * KD_E3_NM), 50.0, 5000.0)), 1)

    t_h, p_l1_45q = integrate_protein_trajectory(dose_l1, kd_l1_45q, alpha_l1_45q, 24.0)
    _, p_l1_31q = integrate_protein_trajectory(dose_l1, kd_l1_31q, alpha_l1_31q, 24.0)
    _, p_l1_22q = integrate_protein_trajectory(dose_l1, kd_l1_22q, alpha_l1_22q, 24.0)
    _, p_l1_dead = integrate_protein_trajectory(dose_l1, kd_l1_45q, 0.001, 24.0)

    _, p_l4_45q = integrate_protein_trajectory(dose_l4, kd_l4_lsm, alpha_l4_lsm, 24.0)
    _, p_l4_atxn2l = integrate_protein_trajectory(dose_l4, kd_l4_atxn2l, alpha_l4_atxn2l, 24.0)

    fig1, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.2), dpi=300)
    ax1.plot(t_h, p_l1_45q, color="#e31a1c", lw=2.4, label=f"SCA2 45Q (24h={p_l1_45q[-1]:.1f}%)")
    ax1.plot(t_h, p_l1_31q, color="#ff7f00", lw=2.0, linestyle="-.", label=f"ALS 31Q (24h={p_l1_31q[-1]:.1f}%)")
    ax1.plot(t_h, p_l1_22q, color="#1f78b4", lw=2.0, label=f"WT 22Q (24h={p_l1_22q[-1]:.1f}%)")
    ax1.plot(t_h, p_l1_dead, color="#7f7f7f", lw=1.6, linestyle=":", label=f"Dead-PROTAC (24h={p_l1_dead[-1]:.1f}%)")
    ax1.set_title(f"A. ODE Kinetic Model — LEAD_1 ({pid_l1}, {dose_l1:.0f} nM)", fontweight="bold")
    ax1.set_xlabel("Simulated Time (Hours)")
    ax1.set_ylabel("Simulated Remaining ATXN2 (% Baseline)")
    ax1.set_ylim(0, 110)
    ax1.legend(loc="best", fontsize=8)

    ax2.plot(t_h, p_l4_45q, color="#1f78b4", lw=2.4, label=f"ATXN2 LSm-AD (24h={p_l4_45q[-1]:.1f}%)")
    ax2.plot(t_h, p_l4_atxn2l, color="#7570b3", lw=2.0, label=f"Off-Target ATXN2L (24h={p_l4_atxn2l[-1]:.1f}%)")
    ax2.plot(t_h, p_l1_dead, color="#7f7f7f", lw=1.6, linestyle=":", label=f"Dead-PROTAC (24h={p_l1_dead[-1]:.1f}%)")
    ax2.set_title(f"B. ODE Kinetic Model — LEAD_4 ({pid_l4}, {dose_l4:.0f} nM)", fontweight="bold")
    ax2.set_xlabel("Simulated Time (Hours)")
    ax2.set_ylabel("Simulated Remaining Protein (% Baseline)")
    ax2.set_ylim(0, 110)
    ax2.legend(loc="best", fontsize=8)
    plt.tight_layout()
    plt.savefig(os.path.join(PLOT_DIR, "step30a_timecourse_protein_reduction.png"))
    plt.close("all")

    concs_nm = np.logspace(-1, 6, 48)
    deg_l1_45q = np.array([100.0 - integrate_protein_trajectory(float(c), kd_l1_45q, alpha_l1_45q, 24.0)[1][-1] for c in concs_nm])
    deg_l1_31q = np.array([100.0 - integrate_protein_trajectory(float(c), kd_l1_31q, alpha_l1_31q, 24.0)[1][-1] for c in concs_nm])
    deg_l1_22q = np.array([100.0 - integrate_protein_trajectory(float(c), kd_l1_22q, alpha_l1_22q, 24.0)[1][-1] for c in concs_nm])
    deg_l4_lsm = np.array([100.0 - integrate_protein_trajectory(float(c), kd_l4_lsm, alpha_l4_lsm, 24.0)[1][-1] for c in concs_nm])
    deg_l4_par = np.array([100.0 - integrate_protein_trajectory(float(c), kd_l4_atxn2l, alpha_l4_atxn2l, 24.0)[1][-1] for c in concs_nm])
    deg_dead = np.array([100.0 - integrate_protein_trajectory(float(c), kd_l1_45q, 0.001, 24.0)[1][-1] for c in concs_nm])

    def calc_dc50_dmax(arr: npt.NDArray[np.float64]) -> tuple[float, float]:
        dmax = float(np.max(arr))
        if dmax < 50.0:
            return float("nan"), round(dmax, 2)
        idx_pk = int(np.argmax(arr))
        dc50 = float(np.interp(50.0, arr[: idx_pk + 1], concs_nm[: idx_pk + 1]))
        return round(dc50, 2), round(dmax, 2)

    dc50_l1_45, dmax_l1_45 = calc_dc50_dmax(deg_l1_45q)
    dc50_l1_31, dmax_l1_31 = calc_dc50_dmax(deg_l1_31q)
    dc50_l1_22, dmax_l1_22 = calc_dc50_dmax(deg_l1_22q)
    dc50_l4, dmax_l4 = calc_dc50_dmax(deg_l4_lsm)
    dc50_l4_p, dmax_l4_p = calc_dc50_dmax(deg_l4_par)

    fig2, ax = plt.subplots(figsize=(11.5, 5.4), dpi=300)
    log_c = np.log10(concs_nm)
    ax.plot(log_c, deg_l1_45q, color="#e31a1c", lw=2.5, label=f"LEAD_1 ({pid_l1}) SCA2 45Q (Dmax={dmax_l1_45}%)")
    ax.plot(log_c, deg_l1_31q, color="#ff7f00", lw=2.0, linestyle="-.", label=f"LEAD_1 ALS 31Q (Dmax={dmax_l1_31}%)")
    ax.plot(log_c, deg_l4_lsm, color="#1f78b4", lw=2.4, label=f"LEAD_4 ({pid_l4}) LSm-AD (Dmax={dmax_l4}%)")
    ax.plot(log_c, deg_l4_par, color="#7570b3", lw=1.8, linestyle="--", label=f"LEAD_4 ATXN2L Control (Dmax={dmax_l4_p}%)")
    ax.plot(log_c, deg_l1_22q, color="#33a02c", lw=1.8, linestyle="--", label=f"LEAD_1 WT 22Q Control (Dmax={dmax_l1_22}%)")
    ax.plot(log_c, deg_dead, color="black", lw=1.5, linestyle=":", label="Dead-PROTAC Control")
    ax.axhline(50.0, color="gray", linestyle=":", lw=0.9)
    ax.set_title("Step 30B: Mechanistic 3-Body Mass-Action ODE Dose-Response & Hook Effect (In-Silico Simulation)", fontweight="bold")
    ax.set_xlabel("Log10 [PROTAC Concentration (nM)]")
    ax.set_ylabel("Simulated Protein Degradation (%)")
    ax.set_ylim(-3, 108)
    ax.legend(loc="best", fontsize=8)
    plt.tight_layout()
    plt.savefig(os.path.join(PLOT_DIR, "step30b_doseresponse_hook_effect.png"))
    plt.close("all")

    wb_concs = [0.0, 10.0, 100.0, 500.0, 1000.0, 10000.0]
    wb_rows = [
        (f"ATXN2-45Q\n[{pid_l1}]", [integrate_protein_trajectory(c, kd_l1_45q, alpha_l1_45q, 24.0)[1][-1] for c in wb_concs]),
        (f"ATXN2-31Q\n[{pid_l1}]", [integrate_protein_trajectory(c, kd_l1_31q, alpha_l1_31q, 24.0)[1][-1] for c in wb_concs]),
        (f"ATXN2-22Q\n[{pid_l1}]", [integrate_protein_trajectory(c, kd_l1_22q, alpha_l1_22q, 24.0)[1][-1] for c in wb_concs]),
        (f"ATXN2-45Q + Dead\n[DEAD_{pid_l1}]", [integrate_protein_trajectory(c, kd_l1_45q, 0.001, 24.0)[1][-1] for c in wb_concs]),
        ("GAPDH Control", [100.0 for _ in wb_concs]),
    ]
    fig3, axes_wb = plt.subplots(len(wb_rows), len(wb_concs), figsize=(12.5, 5.8), dpi=300)
    fig3.suptitle(f"Step 30C: Mechanistic ODE-Simulated Densitometry Illustration — {pid_l1} (Not Wet-Lab Assay)", fontsize=12, fontweight="bold", y=0.98)
    for r_idx, (rlbl, vals) in enumerate(wb_rows):
        for c_idx, vp in enumerate(vals):
            ax_c = axes_wb[r_idx, c_idx]
            ax_c.imshow(render_simulated_gel_band(float(vp)), cmap="Greys", vmin=0.0, vmax=1.0, aspect="auto")
            ax_c.set_xticks([])
            ax_c.set_yticks([])
            if r_idx == 0:
                ax_c.set_title(f"{int(wb_concs[c_idx])} nM" if wb_concs[c_idx] > 0 else "0 nM", fontsize=9, fontweight="bold")
            if c_idx == 0:
                ax_c.set_ylabel(rlbl, rotation=0, ha="right", va="center", fontsize=8.5, fontweight="bold", labelpad=10)
            ax_c.text(55, 39, f"{vp:.1f}%", ha="center", va="bottom", fontsize=7.5, color="#b2182b" if vp < 35 else "#222222", fontweight="bold")
    plt.subplots_adjust(left=0.23, right=0.97, top=0.88, bottom=0.05, wspace=0.08, hspace=0.18)
    plt.savefig(os.path.join(PLOT_DIR, "step30c_insilico_western_blot.png"))
    plt.close("all")

    summary_rows = [
        {"Lead_Condition": f"LEAD_1 ({pid_l1}) -> SCA2 45Q", "Apparent_Vina_Kd_nM": kd_l1_45q, "Cooperativity_Alpha": alpha_l1_45q, "Kinetic_DC50_nM": dc50_l1_45, "Kinetic_Dmax_Pct": dmax_l1_45, "Remaining_24h_RefDose_Pct": round(float(p_l1_45q[-1]), 2), "Model_Type": "Mechanistic_MassAction_ODE_InSilico"},
        {"Lead_Condition": f"LEAD_1 ({pid_l1}) -> ALS 31Q", "Apparent_Vina_Kd_nM": kd_l1_31q, "Cooperativity_Alpha": alpha_l1_31q, "Kinetic_DC50_nM": dc50_l1_31, "Kinetic_Dmax_Pct": dmax_l1_31, "Remaining_24h_RefDose_Pct": round(float(p_l1_31q[-1]), 2), "Model_Type": "Mechanistic_MassAction_ODE_InSilico"},
        {"Lead_Condition": f"LEAD_1 ({pid_l1}) -> WT 22Q (Control)", "Apparent_Vina_Kd_nM": kd_l1_22q, "Cooperativity_Alpha": alpha_l1_22q, "Kinetic_DC50_nM": dc50_l1_22, "Kinetic_Dmax_Pct": dmax_l1_22, "Remaining_24h_RefDose_Pct": round(float(p_l1_22q[-1]), 2), "Model_Type": "Mechanistic_MassAction_ODE_InSilico"},
        {"Lead_Condition": f"LEAD_4 ({pid_l4}) -> LSm-AD", "Apparent_Vina_Kd_nM": kd_l4_lsm, "Cooperativity_Alpha": alpha_l4_lsm, "Kinetic_DC50_nM": dc50_l4, "Kinetic_Dmax_Pct": dmax_l4, "Remaining_24h_RefDose_Pct": round(float(p_l4_45q[-1]), 2), "Model_Type": "Mechanistic_MassAction_ODE_InSilico"},
        {"Lead_Condition": f"LEAD_4 ({pid_l4}) -> ATXN2L (Control)", "Apparent_Vina_Kd_nM": kd_l4_atxn2l, "Cooperativity_Alpha": alpha_l4_atxn2l, "Kinetic_DC50_nM": dc50_l4_p, "Kinetic_Dmax_Pct": dmax_l4_p, "Remaining_24h_RefDose_Pct": round(float(p_l4_atxn2l[-1]), 2), "Model_Type": "Mechanistic_MassAction_ODE_InSilico"},
        {"Lead_Condition": f"DEAD_{pid_l1} -> SCA2 45Q (Negative Control)", "Apparent_Vina_Kd_nM": kd_l1_45q, "Cooperativity_Alpha": 0.001, "Kinetic_DC50_nM": float("nan"), "Kinetic_Dmax_Pct": round(float(np.max(deg_dead)), 2), "Remaining_24h_RefDose_Pct": round(float(p_l1_dead[-1]), 2), "Model_Type": "Mechanistic_MassAction_ODE_InSilico"},
    ]
    df_sum = pd.DataFrame(summary_rows)
    out_csv = os.path.join(TABLE_DIR, "step30_kinetic_pkpd_summary.csv")
    df_sum.to_csv(out_csv, index=False)
    print(df_sum.to_string(index=False))


if __name__ == "__main__":
    main()
