#!/usr/bin/env python3
"""
Module 3 - Step 15: Candidate Warhead Library Curation (240 3D MMFF94 Conformers)
Verifies that physical OpenMM-sampled 3D target structures (45Q, 31Q, 22Q, LSm-AD) from
Module 2 exist on disk (ZERO synthetic PDB construction here), and generates 240 genuine
RDKit ETKDGv3 + MMFF94 3D warhead conformers across Pathway A (120) and Pathway B (120).
"""

import os
from typing import Any, NamedTuple
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from rdkit import Chem  # type: ignore[import-untyped]
from rdkit.Chem import (  # type: ignore[import-untyped]
    AllChem as _AllChem,
    Descriptors as _Descriptors,
    Crippen as _Crippen,
    rdMolDescriptors,
)

AllChem: Any = _AllChem
Descriptors: Any = _Descriptors
Crippen: Any = _Crippen

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
SAMPLED_PDB_DIR = os.path.join(BASE_DIR, "02_structures", "pdb_sampled")
POCKET_JSON = os.path.join(BASE_DIR, "02_structures", "pockets", "pocket_coordinates.json")
WARHEAD_DIR = os.path.join(BASE_DIR, "03_warheads")
SDF_DIR = os.path.join(WARHEAD_DIR, "sdf_libraries")
TABLE_DIR = os.path.join(WARHEAD_DIR, "tables")
PLOT_DIR = os.path.join(BASE_DIR, "07_plots")

for d in (SDF_DIR, TABLE_DIR, PLOT_DIR):
    os.makedirs(d, exist_ok=True)


class ScaffoldSpec(NamedTuple):
    code: str
    family: str
    core_smiles: str
    pathway: str


class SubstituentSpec(NamedTuple):
    sub_id: str
    smiles_frag: str
    exit_vector_type: str
    is_cns_favorable: bool


PATHWAY_A_SCAFFOLDS: list[ScaffoldSpec] = [
    ScaffoldSpec("PA_BZT", "2-Arylbenzothiazole (Thioflavin/PiB Groove Binder)", "c1ccc2sc(c3ccc({R1})cc3)nc2c1", "Pathway_A"),
    ScaffoldSpec("PA_PHT", "Phenothiazine Tricyclic (Beta-Sheet Intercalator)", "c1ccc2c(c1)Sc3ccccc3N2CC{R1}", "Pathway_A"),
    ScaffoldSpec("PA_STB", "Trans-Stilbene (Amyloid/PolyQ Groove Binder)", "c1ccc(/C=C/c2ccc({R1})cc2)cc1", "Pathway_A"),
    ScaffoldSpec("PA_FLV", "Flavone / Myricetin Core (PolyQ Hairpin Modulator)", "O=c1cc(c2ccc({R1})cc2)oc3ccccc13", "Pathway_A"),
    ScaffoldSpec("PA_BZO", "2-Arylbenzoxazole (Planar Groove Anchor)", "c1ccc2oc(c3ccc({R1})cc3)nc2c1", "Pathway_A"),
    ScaffoldSpec("PA_CBZ", "Carbazole Beta-Trench Core", "c1ccc2c(c1)[nH]c3ccc({R1})cc23", "Pathway_A"),
    ScaffoldSpec("PA_PYR", "Pyridazinone Flanking-Collar Binder", "O=c1cc(c2ccc({R1})cc2)cnn1C", "Pathway_A"),
    ScaffoldSpec("PA_DUR", "Diaryl-Urea Hydrogen-Bond Clamp", "O=C(Nc1ccc(F)cc1)Nc2ccc({R1})cc2", "Pathway_A"),
]

PATHWAY_B_SCAFFOLDS: list[ScaffoldSpec] = [
    ScaffoldSpec("PB_QNZ", "4-Aminoquinazoline (LSm-AD Cleft Anchor)", "c1ccc2ncnc(Nc3ccc({R1})cc3)c2c1", "Pathway_B"),
    ScaffoldSpec("PB_PZP", "Pyrazolo[1,5-a]pyrimidine (RBP Pocket Modulator)", "c1cn2nc(c3ccc({R1})cc3)cc2nc1", "Pathway_B"),
    ScaffoldSpec("PB_IND", "Indazole-3-carboxamide (H-Bond Cleft Binder)", "O=C(Nc1ccc({R1})cc1)c2cnn3ccccc23", "Pathway_B"),
    ScaffoldSpec("PB_BZM", "2-Arylbenzimidazole (Acidic Cleft Anchor)", "c1ccc2[nH]c(c3ccc({R1})cc3)nc2c1", "Pathway_B"),
    ScaffoldSpec("PB_THP", "Thieno[3,2-d]pyrimidine (Globular Pocket Core)", "c1cc2c(s1)ncnc2Nc3ccc({R1})cc3", "Pathway_B"),
    ScaffoldSpec("PB_PPR", "Pyrrolo[2,3-d]pyrimidine (Hinge/Cleft Binder)", "c1cc2c(Nc3ccc({R1})cc3)ncnc2[nH]1", "Pathway_B"),
    ScaffoldSpec("PB_OXI", "Oxindole-3-ylidene (LSm-AD Selectivity Core)", "O=C1Nc2ccccc2/C1=C/c3ccc({R1})cc3", "Pathway_B"),
    ScaffoldSpec("PB_IQN", "Isoquinoline-1-carboxamide (Deep Cleft Binder)", "O=C(Nc1ccc({R1})cc1)c2c3ccccc3ccn2", "Pathway_B"),
]

R1_VARIATIONS: list[SubstituentSpec] = [
    SubstituentSpec("EV01_NH2", "N", "Primary_Amine (-NH2)", True),
    SubstituentSpec("EV02_CH2NH2", "CN", "Benzylamine (-CH2NH2)", True),
    SubstituentSpec("EV03_OH", "O", "Phenolic_Hydroxyl (-OH)", True),
    SubstituentSpec("EV04_CH2OH", "CO", "Hydroxymethyl (-CH2OH)", True),
    SubstituentSpec("EV05_COOH", "C(=O)O", "Carboxylic_Acid (-COOH)", True),
    SubstituentSpec("EV06_PIP_NH", "N4CCNCC4", "Piperazine_NH (Rigid Exit Vector)", True),
    SubstituentSpec("EV07_ME_PIP_OH", "N4CCN(CCO)CC4", "Hydroxyethyl_Piperazine (-OH)", True),
    SubstituentSpec("EV08_NHCH3", "NC", "Secondary_Amine (-NHMe)", True),
    SubstituentSpec("EV09_ARYL_BR", "Br", "Aryl_Bromide (Cross-Coupling Vector)", True),
    SubstituentSpec("EV10_F_NH2", "c4cc(F)c(N)cc4", "Fluoro_Aniline (-NH2)", True),
    SubstituentSpec("EV11_OME_OH", "OCCO", "Hydroxyethoxy (-OCH2CH2OH)", True),
    SubstituentSpec("EV12_PRO_NH", "C4CCNC4", "Pyrrolidine_NH (Cyclic Amine Vector)", True),
    SubstituentSpec("CTRL13_NO_EV_CF3", "C(F)(F)F", "NONE (Blocked CF3 - No Exit Vector)", False),
    SubstituentSpec("CTRL14_TOX_NO2", "[N+](=O)[O-]", "NONE (Tox21/PAINS Nitro Alert)", False),
    SubstituentSpec("CTRL15_HIGH_TPSA", "S(=O)(=O)NC(=O)NS(=O)(=O)C", "Sulfonylurea (Poor BBBP High TPSA)", False),
]


def build_library_sdf(scaffolds: list[ScaffoldSpec], out_sdf_path: str) -> list[dict[str, object]]:
    writer = Chem.SDWriter(out_sdf_path)
    records: list[dict[str, object]] = []
    idx_counter = 1

    for scaf in scaffolds:
        for sub in R1_VARIATIONS:
            smi_raw = scaf.core_smiles.replace("{R1}", sub.smiles_frag)
            mol = Chem.MolFromSmiles(smi_raw)
            if mol is None:
                continue
            can_smi = Chem.CanonSmiles(smi_raw)
            mol = Chem.MolFromSmiles(can_smi)
            if mol is None:
                continue

            wid = f"{scaf.code}_{idx_counter:03d}"
            idx_counter += 1

            mol_3d = Chem.AddHs(mol)
            params = AllChem.ETKDGv3()
            params.randomSeed = 42
            res_embed = int(AllChem.EmbedMolecule(mol_3d, params))
            if res_embed != 0:
                params.useRandomCoords = True
                res_embed = int(AllChem.EmbedMolecule(mol_3d, params))
            if res_embed == 0:
                AllChem.MMFFOptimizeMolecule(mol_3d, maxIters=250)
            mol_out = Chem.RemoveHs(mol_3d)
            if mol_out.GetNumConformers() == 0:
                continue

            mw = round(float(Descriptors.MolWt(mol)), 2)
            clogp = round(float(Crippen.MolLogP(mol)), 2)
            tpsa = round(float(rdMolDescriptors.CalcTPSA(mol)), 2)
            hbd = int(rdMolDescriptors.CalcNumHBD(mol))
            hba = int(rdMolDescriptors.CalcNumHBA(mol))
            rotb = int(rdMolDescriptors.CalcNumRotatableBonds(mol))
            rings = int(rdMolDescriptors.CalcNumAromaticRings(mol))

            mol_out.SetProp("_Name", wid)
            mol_out.SetProp("Warhead_ID", wid)
            mol_out.SetProp("Pathway", scaf.pathway)
            mol_out.SetProp("Scaffold_Family", scaf.family)
            mol_out.SetProp("Substituent_ID", sub.sub_id)
            mol_out.SetProp("Exit_Vector_Type", sub.exit_vector_type)
            mol_out.SetProp("SMILES", can_smi)
            mol_out.SetProp("MW", str(mw))
            mol_out.SetProp("cLogP", str(clogp))
            mol_out.SetProp("TPSA", str(tpsa))
            writer.write(mol_out)

            records.append({
                "Warhead_ID": wid,
                "Pathway": scaf.pathway,
                "Scaffold_Code": scaf.code,
                "Scaffold_Family": scaf.family,
                "Substituent_ID": sub.sub_id,
                "Exit_Vector_Type": sub.exit_vector_type,
                "SMILES": can_smi,
                "MW": mw,
                "cLogP": clogp,
                "TPSA": tpsa,
                "HBD": hbd,
                "HBA": hba,
                "RotBonds": rotb,
                "Aromatic_Rings": rings,
            })

    writer.close()
    return records


def main() -> None:
    # Verify physical Module 2 structures & P2Rank pockets exist (no synthetic PDB generation here!)
    for req in (
        os.path.join(SAMPLED_PDB_DIR, "ATXN2_Nterm_22Q_sampled.pdb"),
        os.path.join(SAMPLED_PDB_DIR, "ATXN2_Nterm_31Q_sampled.pdb"),
        os.path.join(SAMPLED_PDB_DIR, "ATXN2_Nterm_45Q_sampled.pdb"),
        os.path.join(SAMPLED_PDB_DIR, "ATXN2_LSm_LSmAD_WT_sampled.pdb"),
        POCKET_JSON,
    ):
        if not os.path.exists(req):
            raise FileNotFoundError(f"Missing required Module 2 physical structure/pocket file: {req}")

    sdf_a = os.path.join(SDF_DIR, "pathwayA_warheads.sdf")
    sdf_b = os.path.join(SDF_DIR, "pathwayB_warheads.sdf")

    print("[*] Generating 3D ETKDGv3+MMFF94 conformers for Pathway A Warhead Library...")
    recs_a = build_library_sdf(PATHWAY_A_SCAFFOLDS, sdf_a)
    print(f"    -> Saved {len(recs_a)} 3D warheads to: {sdf_a}")

    print("[*] Generating 3D ETKDGv3+MMFF94 conformers for Pathway B Warhead Library...")
    recs_b = build_library_sdf(PATHWAY_B_SCAFFOLDS, sdf_b)
    print(f"    -> Saved {len(recs_b)} 3D warheads to: {sdf_b}")

    df_all = pd.DataFrame(recs_a + recs_b)
    out_csv = os.path.join(TABLE_DIR, "step15_warhead_library_summary.csv")
    df_all.to_csv(out_csv, index=False)
    print(f"[+] Saved master warhead library table ({len(df_all)} compounds) to: {out_csv}")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5.2), dpi=300)
    colors = {"Pathway_A": "#e31a1c", "Pathway_B": "#1f78b4"}
    for pway, col in colors.items():
        sub = df_all[df_all["Pathway"] == pway]
        ax1.scatter(sub["MW"], sub["cLogP"], color=col, alpha=0.75, s=40, label=f"{pway} ({len(sub)} compounds)")
        ax2.scatter(sub["TPSA"], sub["cLogP"], color=col, alpha=0.75, s=40, label=pway)

    ax1.axvline(450.0, color="gray", linestyle="--", lw=1.0, label="Lead-like Warhead MW Cap (450 Da)")
    ax1.set_title("A. Warhead Library Chemical Space: Molecular Weight vs. Lipophilicity", fontweight="bold")
    ax1.set_xlabel("Molecular Weight (Da)")
    ax1.set_ylabel("Calculated LogP (cLogP)")
    ax1.legend(loc="lower right", fontsize=8.5)

    ax2.axvspan(20.0, 90.0, color="#66a61e", alpha=0.15, label="Optimal CNS BBBP TPSA Window (20-90 Å²)")
    ax2.set_title("B. Blood-Brain Barrier Polar Surface Area Window (TPSA vs. cLogP)", fontweight="bold")
    ax2.set_xlabel("Topological Polar Surface Area — TPSA (Å²)")
    ax2.set_ylabel("Calculated LogP (cLogP)")
    ax2.legend(loc="upper right", fontsize=8.5)

    plt.tight_layout()
    out_plot = os.path.join(PLOT_DIR, "step15_warhead_chemical_space.png")
    plt.savefig(out_plot)
    plt.close("all")
    print(f"[+] Saved Step 15 Plot to: {out_plot}")


if __name__ == "__main__":
    main()
