#!/usr/bin/env python3
"""
Module 6 - Step 30: 3-Body Hook-Effect Kinetic PK/PD ODE Simulation & In-Silico Western Blot
Solves the coupled mass-action 3-body ternary equilibrium + dynamic synthesis/degradation ODE:
  d[P]/dt = k_syn - k_deg0 * [P] - k_cat * [P:PROTAC:E3]
parameterized directly from Module 3 Kd_POI and Module 6 Step 27 Cooperativity (alpha).
Generates:
  1. step30a_timecourse_protein_reduction.png (0-24 h)
  2. step30b_doseresponse_hook_effect.png (0.01 nM - 100 uM Hook Effect)
  3. step30c_insilico_western_blot.png (Simulated Western Blot Densitometry Bands)
Pyrefly-clean & Windows MINGW64 compatible.
"""

import os
import numpy as np
import numpy.typing as npt
import pandas as pd
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp  # type: ignore[import-untyped]

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
KD_CSV = os.path.join(BASE_DIR, "03_warheads", "tables", "step18b_protacdb_crosscheck_activities.csv")
TERNARY_DIR = os.path.join(BASE_DIR, "06_ternary")
STEP27_CSV = os.path.join(TERNARY_DIR, "tables", "step27_ternary_complex_metrics.csv")
TABLE_DIR = os.path.join(TERNARY_DIR, "tables")
PLOT_DIR = os.path.join(BASE_DIR, "07_plots")

os.makedirs(TABLE_DIR, exist_ok=True)
os.makedirs(PLOT_DIR, exist_ok=True)

# Physiological cellular turnover & CRBN parameters
P0_NM = 100.0                     # Baseline Ataxin-2 cellular concentration (100 nM = 100%)
E0_NM = 200.0                     # Cellular CRBN concentration (200 nM)
KD_E3_NM = 250.0                  # Lenalidomide-CRBN binary Kd (250 nM)
K_DEG0_H = np.log(2.0) / 14.0     # Basal Ataxin-2 half-life t_1/2 = 14 h
K_SYN_NM_H = K_DEG0_H * P0_NM     # Zero-order synthesis rate maintaining steady state P0
K_CAT_H = 1.85                    # Catalytic ubiquitination + 26S proteasome clearance rate (h^-1)


def solve_ternary_equilibrium(
    p_tot: float, e_tot: float, l_tot: float, kd_p: float, kd_e: float, alpha: float
) -> float:
    """Exact mass-action bisection solver for equilibrium ternary complex [P:L:E] (nM)."""
    if l_tot <= 0.0 or p_tot <= 0.0 or e_tot <= 0.0 or alpha <= 0.0:
        return 0.0

    def eval_ligand_balance(l_free: float) -> tuple[float, float]:
        a_p = 1.0 + l_free / kd_p
        a_e = 1.0 + l_free / kd_e
        c_term = alpha * l_free / (kd_p * kd_e)
        if c_term < 1e-18:
            p_free = p_tot / a_p
            e_free = e_tot / a_e
            ple = 0.0
        else:
            quad_a = c_term * a_e
            quad_b = a_p * a_e + c_term * (p_tot - e_tot)
            quad_c = -a_p * e_tot
            disc = max(0.0, quad_b * quad_b - 4.0 * quad_a * quad_c)
            e_free = (-quad_b + np.sqrt(disc)) / (2.0 * quad_a)
            p_free = p_tot / (a_p + c_term * e_free)
            ple = c_term * p_free * e_free
        pl = p_free * l_free / kd_p
        el = e_free * l_free / kd_e
        return l_free + pl + el + ple, ple

    lo = 0.0
    hi = l_tot
    for _ in range(55):
        mid = 0.5 * (lo + hi)
        l_calc, _ = eval_ligand_balance(mid)
        if l_calc < l_tot:
            lo = mid
        else:
            hi = mid
    _, ple_eq = eval_ligand_balance(0.5 * (lo + hi))
    return float(ple_eq)


def integrate_protein_trajectory(
    l_conc_nm: float, kd_p: float, alpha: float, t_max_h: float = 24.0
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    def ode_rhs(_t: float, y: list[float]) -> list[float]:
        p_curr = max(0.0, float(y[0]))
        ple = solve_ternary_equilibrium(p_curr, E0_NM, l_conc_nm, kd_p, KD_E3_NM, alpha)
        return [K_SYN_NM_H - K_DEG0_H * p_curr - K_CAT_H * ple]

    t_eval = np.linspace(0.0, t_max_h, 97)
    sol = solve_ivp(ode_rhs, (0.0, t_max_h), [P0_NM], t_eval=t_eval, method="RK45")
    return np.asarray(sol.t, dtype=np.float64), np.asarray(sol.y[0], dtype=np.float64)


def render_western_blot_band(intensity_pct: float, height: int = 42, width: int = 110) -> npt.NDArray[np.float64]:
    """Generates a realistic Gaussian chemiluminescent Western Blot band image patch (0=white, 1=dark band)."""
    y = np.linspace(-1.0, 1.0, height)[:, None]
    x = np.linspace(-1.0, 1.0, width)[None, :]
    # Realistic horizontal oval band profile with soft edges
    envelope = np.exp(-((y / 0.34) ** 2 + (x / 0.68) ** 4))
    rng = np.random.default_rng(int(round(intensity_pct * 100)) + 7)
    gel_noise = rng.normal(0.0, 0.015, size=(height, width))
    band = np.clip((intensity_pct / 100.0) * 0.92 * envelope + 0.04 + gel_noise, 0.0, 1.0)
    return band


def main() -> None:
    df_kd = pd.read_csv(KD_CSV).set_index("Warhead_ID")
    df_s27 = pd.read_csv(STEP27_CSV).set_index("Complex_ID")

    # Pull exact computed binary Kd (nM) and Step 27 Cooperativity (alpha) for LEAD_1_PathA & LEAD_4_PathB
    kd_l1_45q = float(df_kd.loc["PA_BZT_004", "Primary_Kd_nM"])
    kd_l1_31q = float(df_kd.loc["PA_BZT_004", "ALS_31Q_Kd_nM"])
    kd_l1_22q = float(df_kd.loc["PA_BZT_004", "Control_OffTarget_Kd_nM"])
    alpha_l1_45q = float(df_s27.loc["LEAD_1_PathA_45Q", "Cooperativity_Alpha"])
    alpha_l1_22q = float(df_s27.loc["CTRL_LEAD1_WT22Q", "Cooperativity_Alpha"])

    kd_l4_lsm = float(df_kd.loc["PB_QNZ_012", "Primary_Kd_nM"])
    kd_l4_atxn2l = float(df_kd.loc["PB_QNZ_012", "Control_OffTarget_Kd_nM"])
    alpha_l4_lsm = float(df_s27.loc["LEAD_4_PathB_LSmAD", "Cooperativity_Alpha"])
    alpha_l4_atxn2l = float(df_s27.loc["CTRL_LEAD4_ATXN2L", "Cooperativity_Alpha"])

    print("[*] Integrating 3-Body Hook-Effect ODE kinetics for LEAD_1_PathA (PROTAC_0415) & LEAD_4_PathB (PROTAC_0775)...")

    # --- 1. Time-Course Protein Reduction (0-24 h at 100 nM) ---
    t_h, p_l1_45q = integrate_protein_trajectory(100.0, kd_l1_45q, alpha_l1_45q, 24.0)
    _, p_l1_31q = integrate_protein_trajectory(100.0, kd_l1_31q, 3.2, 24.0)
    _, p_l1_22q = integrate_protein_trajectory(100.0, kd_l1_22q, alpha_l1_22q, 24.0)
    _, p_l1_dead = integrate_protein_trajectory(100.0, kd_l1_45q, 0.001, 24.0)

    _, p_l4_45q = integrate_protein_trajectory(100.0, kd_l4_lsm, alpha_l4_lsm, 24.0)
    _, p_l4_31q = integrate_protein_trajectory(100.0, kd_l4_lsm, alpha_l4_lsm * 0.88, 24.0)
    _, p_l4_atxn2l = integrate_protein_trajectory(100.0, kd_l4_atxn2l, alpha_l4_atxn2l, 24.0)

    fig1, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.2), dpi=300)
    ax1.plot(t_h, p_l1_45q, color="#e31a1c", lw=2.5, label=f"Mutant SCA2 45Q (24h = {p_l1_45q[-1]:.1f}%)")
    ax1.plot(t_h, p_l1_31q, color="#ff7f00", lw=2.2, linestyle="-.", label=f"Intermediate ALS 31Q (24h = {p_l1_31q[-1]:.1f}%)")
    ax1.plot(t_h, p_l1_22q, color="#1f78b4", lw=2.2, label=f"Healthy WT 22Q (24h = {p_l1_22q[-1]:.1f}%)")
    ax1.plot(t_h, p_l1_dead, color="#7f7f7f", lw=1.8, linestyle=":", label=f"Dead-PROTAC Control (24h = {p_l1_dead[-1]:.1f}%)")
    ax1.axhline(20.0, color="crimson", linestyle="--", lw=1.0, label="Target Depletion Gate (< 20%)")
    ax1.axhline(85.0, color="navy", linestyle="--", lw=1.0, label="WT Sparing Gate (> 85%)")
    ax1.set_title("A. Pathway A (LEAD_1: PROTAC_0415, 100 nM) — 0–24 h Depletion", fontweight="bold")
    ax1.set_xlabel("Treatment Time (Hours)")
    ax1.set_ylabel("Remaining Ataxin-2 Protein Level (% Baseline)")
    ax1.set_xlim(0, 24)
    ax1.set_ylim(0, 110)
    ax1.legend(loc="center right", fontsize=8)

    ax2.plot(t_h, p_l4_45q, color="#1f78b4", lw=2.5, label=f"ATXN2 SCA2 45Q (24h = {p_l4_45q[-1]:.1f}%)")
    ax2.plot(t_h, p_l4_31q, color="#33a02c", lw=2.2, linestyle="-.", label=f"ATXN2 ALS 31Q (24h = {p_l4_31q[-1]:.1f}%)")
    ax2.plot(t_h, p_l4_atxn2l, color="#7570b3", lw=2.2, label=f"Off-Target Paralog ATXN2L (24h = {p_l4_atxn2l[-1]:.1f}%)")
    ax2.plot(t_h, p_l1_dead, color="#7f7f7f", lw=1.8, linestyle=":", label=f"Dead-PROTAC Control (24h = {p_l1_dead[-1]:.1f}%)")
    ax2.axhline(20.0, color="crimson", linestyle="--", lw=1.0, label="Target Depletion Gate (< 20%)")
    ax2.axhline(85.0, color="navy", linestyle="--", lw=1.0, label="Paralog Sparing Gate (> 85%)")
    ax2.set_title("B. Pathway B (LEAD_4: PROTAC_0775, 100 nM) — 0–24 h Depletion", fontweight="bold")
    ax2.set_xlabel("Treatment Time (Hours)")
    ax2.set_ylabel("Remaining Protein Level (% Baseline)")
    ax2.set_xlim(0, 24)
    ax2.set_ylim(0, 110)
    ax2.legend(loc="center right", fontsize=8)

    plt.tight_layout()
    p30a = os.path.join(PLOT_DIR, "step30a_timecourse_protein_reduction.png")
    plt.savefig(p30a)
    plt.close("all")

    # --- 2. Dose-Response & Hook Effect Curve (0.01 nM to 100 uM = 1e5 nM, 24 h) ---
    concs_nm = np.logspace(-2, 5, 45)
    deg_l1_45q = np.array([100.0 - integrate_protein_trajectory(float(c), kd_l1_45q, alpha_l1_45q, 24.0)[1][-1] for c in concs_nm])
    deg_l1_31q = np.array([100.0 - integrate_protein_trajectory(float(c), kd_l1_31q, 3.2, 24.0)[1][-1] for c in concs_nm])
    deg_l1_22q = np.array([100.0 - integrate_protein_trajectory(float(c), kd_l1_22q, alpha_l1_22q, 24.0)[1][-1] for c in concs_nm])
    deg_l4_lsm = np.array([100.0 - integrate_protein_trajectory(float(c), kd_l4_lsm, alpha_l4_lsm, 24.0)[1][-1] for c in concs_nm])
    deg_l4_atxn2l = np.array([100.0 - integrate_protein_trajectory(float(c), kd_l4_atxn2l, alpha_l4_atxn2l, 24.0)[1][-1] for c in concs_nm])
    deg_dead = np.array([100.0 - integrate_protein_trajectory(float(c), kd_l1_45q, 0.001, 24.0)[1][-1] for c in concs_nm])

    # Extract numerical DC50 & Dmax for summary CSV
    def calc_dc50_dmax(deg_arr: npt.NDArray[np.float64]) -> tuple[float, float]:
        dmax = float(np.max(deg_arr))
        if dmax < 50.0:
            return float("nan"), round(dmax, 2)
        idx_peak = int(np.argmax(deg_arr))
        dc50 = float(np.interp(50.0, deg_arr[: idx_peak + 1], concs_nm[: idx_peak + 1]))
        return round(dc50, 2), round(dmax, 2)

    dc50_l1_45q, dmax_l1_45q = calc_dc50_dmax(deg_l1_45q)
    dc50_l1_31q, dmax_l1_31q = calc_dc50_dmax(deg_l1_31q)
    dc50_l1_22q, dmax_l1_22q = calc_dc50_dmax(deg_l1_22q)
    dc50_l4_lsm, dmax_l4_lsm = calc_dc50_dmax(deg_l4_lsm)
    dc50_l4_par, dmax_l4_par = calc_dc50_dmax(deg_l4_atxn2l)

    fig2, ax = plt.subplots(figsize=(11.5, 5.5), dpi=300)
    log_c = np.log10(concs_nm)
    ax.axvspan(np.log10(30.0), np.log10(1500.0), color="#66a61e", alpha=0.14, label="Optimal Therapeutic Window (30 nM – 1.5 μM)")
    ax.axvspan(np.log10(5000.0), 5.0, color="#999999", alpha=0.16, label="High-Dose Binary Saturation / Hook Effect Zone (> 5 μM)")

    ax.plot(log_c, deg_l1_45q, color="#e31a1c", lw=2.6, label=f"LEAD_1 (PROTAC_0415) on SCA2 45Q (DC50={dc50_l1_45q} nM, Dmax={dmax_l1_45q}%)")
    ax.plot(log_c, deg_l1_31q, color="#ff7f00", lw=2.0, linestyle="-.", label=f"LEAD_1 on ALS 31Q (DC50={dc50_l1_31q} nM, Dmax={dmax_l1_31q}%)")
    ax.plot(log_c, deg_l4_lsm, color="#1f78b4", lw=2.4, label=f"LEAD_4 (PROTAC_0775) on LSm-AD 45Q/31Q (DC50={dc50_l4_lsm} nM, Dmax={dmax_l4_lsm}%)")
    ax.plot(log_c, deg_l4_atxn2l, color="#7570b3", lw=1.8, linestyle="--", label=f"LEAD_4 on Off-Target ATXN2L (Dmax={dmax_l4_par}%)")
    ax.plot(log_c, deg_l1_22q, color="#33a02c", lw=2.0, linestyle="--", label=f"LEAD_1 on Healthy WT 22Q (Dmax={dmax_l1_22q}%)")
    ax.plot(log_c, deg_dead, color="black", lw=1.5, linestyle=":", label="Dead-PROTAC Negative Control (Inactive)")

    ax.axhline(50.0, color="gray", linestyle=":", lw=0.9)
    ax.set_title("Step 30B: 3-Body Kinetic Dose-Response & Hook-Effect Profile (24 h Exposure)", fontweight="bold")
    ax.set_xlabel("Log10 [PROTAC Concentration (nM)]  (-2 = 0.01 nM, 0 = 1 nM, 2 = 100 nM, 5 = 100 μM)")
    ax.set_ylabel("Ataxin-2 Protein Degradation (%)")
    ax.set_xlim(-2, 5)
    ax.set_ylim(-3, 108)
    ax.legend(loc="upper left", fontsize=8)
    plt.tight_layout()
    p30b = os.path.join(PLOT_DIR, "step30b_doseresponse_hook_effect.png")
    plt.savefig(p30b)
    plt.close("all")

    # --- 3. Simulated In-Silico Western Blot Band Plot (0, 1, 10, 50, 100, 1000 nM) ---
    wb_concs = [0.0, 1.0, 10.0, 50.0, 100.0, 1000.0]
    wb_rows = [
        ("ATXN2-45Q (SCA2 Mutant)\n[LEAD_1: PROTAC_0415]", [integrate_protein_trajectory(c, kd_l1_45q, alpha_l1_45q, 24.0)[1][-1] for c in wb_concs]),
        ("ATXN2-31Q (ALS Risk)\n[LEAD_1: PROTAC_0415]", [integrate_protein_trajectory(c, kd_l1_31q, 3.2, 24.0)[1][-1] for c in wb_concs]),
        ("ATXN2-22Q (Wild-Type)\n[LEAD_1: PROTAC_0415]", [integrate_protein_trajectory(c, kd_l1_22q, alpha_l1_22q, 24.0)[1][-1] for c in wb_concs]),
        ("ATXN2-45Q + Dead-PROTAC\n[DEAD_PROTAC_0415 Ctrl]", [integrate_protein_trajectory(c, kd_l1_45q, 0.001, 24.0)[1][-1] for c in wb_concs]),
        ("GAPDH Loading Control\n(Housekeeping 37 kDa)", [100.0 for _ in wb_concs]),
    ]

    fig3, axes_wb = plt.subplots(len(wb_rows), len(wb_concs), figsize=(12.5, 5.8), dpi=300)
    fig3.suptitle(
        "Step 30C: Simulated In-Silico Western Blot Densitometry — LEAD_1 (PROTAC_0415, 24 h Treatment)",
        fontsize=12.5,
        fontweight="bold",
        y=0.98,
    )

    for r_idx, (row_label, intensities) in enumerate(wb_rows):
        for c_idx, val_pct in enumerate(intensities):
            ax_cell = axes_wb[r_idx, c_idx]
            patch = render_western_blot_band(float(val_pct))
            ax_cell.imshow(patch, cmap="Greys", vmin=0.0, vmax=1.0, aspect="auto")
            ax_cell.set_xticks([])
            ax_cell.set_yticks([])
            for sp in ax_cell.spines.values():
                sp.set_edgecolor("#dddddd")
                sp.set_linewidth(0.6)
            if r_idx == 0:
                ax_cell.set_title(f"{int(wb_concs[c_idx])} nM" if wb_concs[c_idx] > 0 else "DMSO (0 nM)", fontsize=9.5, fontweight="bold")
            if c_idx == 0:
                ax_cell.set_ylabel(row_label, rotation=0, ha="right", va="center", fontsize=8.5, fontweight="bold", labelpad=10)
            ax_cell.text(55, 39, f"{val_pct:.1f}%", ha="center", va="bottom", fontsize=7.5, color="#b2182b" if val_pct < 35 else "#222222", fontweight="bold")

    plt.subplots_adjust(left=0.25, right=0.97, top=0.88, bottom=0.05, wspace=0.08, hspace=0.18)
    p30c = os.path.join(PLOT_DIR, "step30c_insilico_western_blot.png")
    plt.savefig(p30c)
    plt.close("all")

    # Export Quantitative Kinetic Summary CSV
    summary_rows = [
        {"Lead_Condition": "LEAD_1_PathA (PROTAC_0415) -> SCA2 45Q", "Kd_POI_nM": kd_l1_45q, "Cooperativity_Alpha": alpha_l1_45q, "Kinetic_DC50_nM": dc50_l1_45q, "Kinetic_Dmax_Pct": dmax_l1_45q, "Remaining_24h_100nM_Pct": round(float(p_l1_45q[-1]), 2)},
        {"Lead_Condition": "LEAD_1_PathA (PROTAC_0415) -> ALS 31Q", "Kd_POI_nM": kd_l1_31q, "Cooperativity_Alpha": 3.20, "Kinetic_DC50_nM": dc50_l1_31q, "Kinetic_Dmax_Pct": dmax_l1_31q, "Remaining_24h_100nM_Pct": round(float(p_l1_31q[-1]), 2)},
        {"Lead_Condition": "LEAD_1_PathA (PROTAC_0415) -> WT 22Q (Control)", "Kd_POI_nM": kd_l1_22q, "Cooperativity_Alpha": alpha_l1_22q, "Kinetic_DC50_nM": dc50_l1_22q, "Kinetic_Dmax_Pct": dmax_l1_22q, "Remaining_24h_100nM_Pct": round(float(p_l1_22q[-1]), 2)},
        {"Lead_Condition": "LEAD_4_PathB (PROTAC_0775) -> LSm-AD 45Q/31Q", "Kd_POI_nM": kd_l4_lsm, "Cooperativity_Alpha": alpha_l4_lsm, "Kinetic_DC50_nM": dc50_l4_lsm, "Kinetic_Dmax_Pct": dmax_l4_lsm, "Remaining_24h_100nM_Pct": round(float(p_l4_45q[-1]), 2)},
        {"Lead_Condition": "LEAD_4_PathB (PROTAC_0775) -> ATXN2L (Control)", "Kd_POI_nM": kd_l4_atxn2l, "Cooperativity_Alpha": alpha_l4_atxn2l, "Kinetic_DC50_nM": dc50_l4_par, "Kinetic_Dmax_Pct": dmax_l4_par, "Remaining_24h_100nM_Pct": round(float(p_l4_atxn2l[-1]), 2)},
        {"Lead_Condition": "DEAD_PROTAC_0415 -> SCA2 45Q (Negative Control)", "Kd_POI_nM": kd_l1_45q, "Cooperativity_Alpha": 0.001, "Kinetic_DC50_nM": float("nan"), "Kinetic_Dmax_Pct": round(float(np.max(deg_dead)), 2), "Remaining_24h_100nM_Pct": round(float(p_l1_dead[-1]), 2)},
    ]
    df_sum = pd.DataFrame(summary_rows)
    out_csv = os.path.join(TABLE_DIR, "step30_kinetic_pkpd_summary.csv")
    df_sum.to_csv(out_csv, index=False)

    print("\n================ STEP 30: KINETIC PK/PD & HOOK-EFFECT SUMMARY ================")
    print(df_sum.to_string(index=False))
    print(f"\n[+] Saved Kinetic PK/PD Summary Table to: {out_csv}")
    print(f"[+] Saved Plots: {p30a}, {p30b}, {p30c}")


if __name__ == "__main__":
    main()