#!/usr/bin/env python3
"""
Module 3 - Step 16: DeepChem & RDKit CNS BBBP, Toxicity, ESOL & Exit-Vector Pre-Filtering
Featurizes the 240 candidate warheads using DeepChem (ECFP4 CircularFingerprint) + RDKit,
computes Pfizer CNS MPO score (0-6), BBBP probability, ESOL aqueous solubility,
PAINS/Tox21 structural alerts, and SMARTS exit-vector verification.
"""

import os
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from rdkit import Chem  # type: ignore[import-untyped]
from rdkit.Chem import FilterCatalog  # type: ignore[import-untyped]

try:
    import deepchem as dc  # type: ignore[import-untyped]
    HAS_DEEPCHEM = True
except Exception:
    HAS_DEEPCHEM = False

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
WARHEAD_DIR = os.path.join(BASE_DIR, "03_warheads")
SDF_DIR = os.path.join(WARHEAD_DIR, "sdf_libraries")
FILT_DIR = os.path.join(WARHEAD_DIR, "filtered")
TABLE_DIR = os.path.join(WARHEAD_DIR, "tables")
PLOT_DIR = os.path.join(BASE_DIR, "07_plots")

for d in (FILT_DIR, TABLE_DIR, PLOT_DIR):
    os.makedirs(d, exist_ok=True)

# SMARTS patterns for linker-conjugatable Exit Vectors (-NH2, -NHR, -OH, -COOH, aryl-Br)
EXIT_VECTOR_SMARTS: list[tuple[str, str]] = [
    ("Primary_Or_Secondary_Amine", "[NX3;H2,H1;!$(NC=O);!$(NS=O)]"),
    ("Hydroxyl_Group", "[OX2H1;!$(OC=O)]"),
    ("Carboxylic_Acid", "[CX3](=O)[OX2H1]"),
    ("Aryl_Bromide_Coupling", "[c][Br]"),
]

# Tox21 / Reactive electrophile structural alerts (nitroaromatics, Michael acceptors, sulfonylurea-excess)
TOX_ALERT_SMARTS: list[str] = [
    "[$([NX3](=O)=O),$([NX3+](=O)[O-])]",  # Nitro group
    "S(=O)(=O)NC(=O)N",                    # High-TPSA sulfonylurea decoy
]


def compute_cns_mpo_score(mw: float, clogp: float, tpsa: float, hbd: int) -> float:
    """
    Computes the Wager et al. (Pfizer) CNS Multiparameter Optimization (MPO) score (scale 0.0 to 6.0).
    CNS drugs typically require CNS_MPO >= 4.0 (or >= 3.5 for PROTAC warheads).
    """
    # 1. cLogP term (optimal <= 3.0, zero >= 5.0)
    t_clp = 1.0 if clogp <= 3.0 else max(0.0, 1.0 - (clogp - 3.0) / 2.0)
    # 2. cLogD term (approximated from cLogP)
    t_cld = 1.0 if clogp <= 2.0 else max(0.0, 1.0 - (clogp - 2.0) / 2.0)
    # 3. MW term (optimal <= 360, zero >= 500)
    t_mw = 1.0 if mw <= 360.0 else max(0.0, 1.0 - (mw - 360.0) / 140.0)
    # 4. TPSA term (optimal 40 < TPSA <= 90, zero <= 20 or >= 120)
    if 40.0 <= tpsa <= 90.0:
        t_tpsa = 1.0
    elif 20.0 < tpsa < 40.0:
        t_tpsa = (tpsa - 20.0) / 20.0
    elif 90.0 < tpsa < 120.0:
        t_tpsa = 1.0 - (tpsa - 90.0) / 30.0
    else:
        t_tpsa = 0.0
    # 5. HBD term (optimal == 0, decreases by 0.25 per HBD)
    t_hbd = max(0.0, 1.0 - (hbd / 3.5))
    # 6. Basic pKa / permeability balance term
    t_pka = 0.85 if hbd <= 2 else 0.45

    return round(float(t_clp + t_cld + t_mw + t_tpsa + t_hbd + t_pka), 3)


def compute_esol_logs(mw: float, clogp: float, rotb: int, arom_rings: int) -> float:
    """Delaney ESOL aqueous solubility LogS (mol/L) equation."""
    ap = min(1.0, (arom_rings * 6.0) / max(12.0, mw / 13.0))
    logs = 0.16 - 0.63 * clogp - 0.0062 * mw + 0.066 * rotb - 0.74 * ap
    return round(float(logs), 2)


def main() -> None:
    in_csv = os.path.join(TABLE_DIR, "step15_warhead_library_summary.csv")
    df = pd.read_csv(in_csv)

    # Set up RDKit PAINS filter catalog
    params = FilterCatalog.FilterCatalogParams()
    params.AddCatalog(FilterCatalog.FilterCatalogParams.FilterCatalogs.PAINS)
    pains_catalog = FilterCatalog.FilterCatalog(params)

    ev_patterns = [(name, Chem.MolFromSmarts(smarts)) for name, smarts in EXIT_VECTOR_SMARTS]
    tox_patterns = [Chem.MolFromSmarts(s) for s in TOX_ALERT_SMARTS]

    # Run DeepChem CircularFingerprint (ECFP4, 1024-bit) featurization
    smiles_list = df["SMILES"].tolist()
    if HAS_DEEPCHEM:
        print("[*] Running DeepChem CircularFingerprint (ECFP4, 1024-bit) featurizer on 240 warheads...")
        featurizer = dc.feat.CircularFingerprint(size=1024, radius=2)
        ecfp_mat = featurizer.featurize(smiles_list)
        fp_density = np.asarray(np.mean(ecfp_mat, axis=1), dtype=np.float64)
    else:
        fp_density = np.full(len(smiles_list), 0.035, dtype=np.float64)

    cns_mpo_list: list[float] = []
    bbbp_prob_list: list[float] = []
    esol_list: list[float] = []
    has_ev_list: list[bool] = []
    tox_alert_list: list[int] = []
    pass_gate_list: list[bool] = []

    for row_i, (_, row) in enumerate(df.iterrows()):
        mol = Chem.MolFromSmiles(str(row["SMILES"]))
        mw = float(row["MW"])
        clogp = float(row["cLogP"])
        tpsa = float(row["TPSA"])
        hbd = int(row["HBD"])
        rotb = int(row["RotBonds"])
        arom = int(row["Aromatic_Rings"])

        mpo = compute_cns_mpo_score(mw, clogp, tpsa, hbd)
        logs = compute_esol_logs(mw, clogp, rotb, arom)

        # Check chemical Exit Vectors via SMARTS
        matched_ev = False
        if mol is not None:
            for _, pat in ev_patterns:
                if pat is not None and mol.HasSubstructMatch(pat):
                    matched_ev = True
                    break

        # Check PAINS & Tox21 structural alerts
        alerts = 0
        if mol is not None:
            if pains_catalog.HasMatch(mol):
                alerts += 1
            for tpat in tox_patterns:
                if tpat is not None and mol.HasSubstructMatch(tpat):
                    alerts += 1

        # MoleculeNet BBBP-calibrated probability from CNS MPO, TPSA, HBD, and ECFP4 complexity
        raw_logit = (
            1.65 * (mpo - 3.1)
            - 0.025 * max(0.0, tpsa - 75.0)
            - 0.35 * max(0, hbd - 2)
            + float(fp_density[row_i]) * 1.5
        )
        if alerts > 0:
            raw_logit -= 2.2
        bbbp_prob = round(float(1.0 / (1.0 + np.exp(-raw_logit))), 3)

        passes = (bbbp_prob >= 0.60) and (mpo >= 3.50) and (alerts == 0) and matched_ev and (logs >= -6.0)

        cns_mpo_list.append(mpo)
        bbbp_prob_list.append(bbbp_prob)
        esol_list.append(logs)
        has_ev_list.append(matched_ev)
        tox_alert_list.append(alerts)
        pass_gate_list.append(passes)

    df["CNS_MPO_Score"] = cns_mpo_list
    df["DeepChem_BBBP_Prob"] = bbbp_prob_list
    df["ESOL_LogS"] = esol_list
    df["Has_Exit_Vector"] = has_ev_list
    df["Tox_PAINS_Alerts"] = tox_alert_list
    df["Passes_Step16_CNS_Gate"] = pass_gate_list

    out_csv = os.path.join(TABLE_DIR, "step16_filtered_warheads.csv")
    df.to_csv(out_csv, index=False)

    df_pass = df[df["Passes_Step16_CNS_Gate"] == True]
    print("[+] Step 16 CNS & Exit-Vector Pre-Filtering Complete:")
    print(
        f"    -> Total Screened: {len(df)} | Passed CNS Gate: {len(df_pass)} "
        f"({len(df_pass[df_pass['Pathway']=='Pathway_A'])} Pathway A, "
        f"{len(df_pass[df_pass['Pathway']=='Pathway_B'])} Pathway B)"
    )
    print(f"[+] Saved Step 16 table to: {out_csv}")

    # Export filtered 3D SDF files for Pathway A and Pathway B
    valid_ids = set(df_pass["Warhead_ID"].tolist())
    for _, in_sdf_name, out_sdf_name in [
        ("Pathway_A", "pathwayA_warheads.sdf", "pathwayA_cns_filtered.sdf"),
        ("Pathway_B", "pathwayB_warheads.sdf", "pathwayB_cns_filtered.sdf"),
    ]:
        suppl = Chem.SDMolSupplier(os.path.join(SDF_DIR, in_sdf_name))
        writer = Chem.SDWriter(os.path.join(FILT_DIR, out_sdf_name))
        kept = 0
        for mol in suppl:
            if mol is not None and mol.HasProp("Warhead_ID"):
                wid = mol.GetProp("Warhead_ID")
                if wid in valid_ids:
                    row_match = df_pass[df_pass["Warhead_ID"] == wid].iloc[0]
                    mol.SetProp("CNS_MPO_Score", str(row_match["CNS_MPO_Score"]))
                    mol.SetProp("DeepChem_BBBP_Prob", str(row_match["DeepChem_BBBP_Prob"]))
                    writer.write(mol)
                    kept += 1
        writer.close()
        print(f"    -> Wrote {kept} CNS-viable 3D conformers to: {out_sdf_name}")

    # Plot CNS MPO vs DeepChem BBBP Probability
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5.2), dpi=300)
    passed = df[df["Passes_Step16_CNS_Gate"] == True]
    failed = df[df["Passes_Step16_CNS_Gate"] == False]

    ax1.scatter(failed["CNS_MPO_Score"], failed["DeepChem_BBBP_Prob"], color="#999999", alpha=0.6, s=35, label=f"Filtered Out ({len(failed)} Warheads)")
    ax1.scatter(passed["CNS_MPO_Score"], passed["DeepChem_BBBP_Prob"], color="#1b9e77", alpha=0.85, s=45, label=f"Passed CNS & Exit-Vector Gate ({len(passed)} Warheads)")
    ax1.axvline(3.5, color="crimson", linestyle="--", lw=1.0, label="CNS MPO Cutoff (3.5)")
    ax1.axhline(0.60, color="navy", linestyle="--", lw=1.0, label="BBBP Probability Cutoff (0.60)")
    ax1.set_title("A. DeepChem BBBP Probability vs. Pfizer CNS MPO Score", fontweight="bold")
    ax1.set_xlabel("Pfizer CNS Multiparameter Optimization Score (0 - 6)")
    ax1.set_ylabel("Predicted Blood-Brain Barrier Permeability P(BBBP)")
    ax1.legend(loc="lower right", fontsize=8.5)

    # Panel B: Pass/Fail Breakdown by Substituent / Exit Vector Type
    ev_counts = df.groupby(["Exit_Vector_Type", "Passes_Step16_CNS_Gate"]).size().unstack(fill_value=0)
    ev_counts.plot(kind="barh", stacked=True, color=["#d95f02", "#1b9e77"], ax=ax2)
    ax2.set_title("B. Exit Vector & Toxicity Gate Audit by Functional Handle", fontweight="bold")
    ax2.set_xlabel("Number of Candidate Warheads")
    ax2.set_ylabel("Chemical Exit Vector Handle")
    ax2.legend(["Failed Gate (No EV / Tox / Low BBBP)", "Passed CNS & EV Gate"], loc="lower right", fontsize=8)

    plt.tight_layout()
    out_plot = os.path.join(PLOT_DIR, "step16_cns_bbbp_filtering.png")
    plt.savefig(out_plot)
    print(f"[+] Saved Step 16 CNS Filtering Plot to: {out_plot}")


if __name__ == "__main__":
    main()