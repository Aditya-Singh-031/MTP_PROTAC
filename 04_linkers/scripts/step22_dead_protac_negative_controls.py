#!/usr/bin/env python3
"""
Module 4 - Step 22: Chemical Negative Control ("Dead-PROTAC") Generation & Top Lead Grid
Selects the Top 20 Clean PROTAC Candidates (10 Pathway A + 10 Pathway B) and programmatically
synthesizes their matched E3-inactive "Dead-PROTAC" negative controls (N-methylated glutarimide
for CRBN; cis-methoxyproline epimer for VHL). Saves negative_control_dead_protacs.sdf & 2D grids.
Pyrefly-clean & Windows MINGW64 compatible.
"""

import os
import pandas as pd
import matplotlib.pyplot as plt
from rdkit import Chem  # type: ignore[import-untyped]
from rdkit.Chem import AllChem, Descriptors, Crippen, rdMolDescriptors, Draw  # type: ignore[import-untyped]

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
LINKER_DIR = os.path.join(BASE_DIR, "04_linkers")
CTRL_SDF_DIR = os.path.join(LINKER_DIR, "sdf_controls")
TABLE_DIR = os.path.join(LINKER_DIR, "tables")
PLOT_DIR = os.path.join(BASE_DIR, "07_plots")

for d in (CTRL_SDF_DIR, TABLE_DIR, PLOT_DIR):
    os.makedirs(d, exist_ok=True)


def convert_to_dead_e3_smiles(active_smiles: str, e3_id: str) -> tuple[str, str]:
    """
    Programmatically modifies the E3 recruiter moiety to abolish E3 ligase binding:
    - CRBN (POM / LEN): N-methylates the glutarimide imide NH (O=C1CCC(...)C(=O)N1 -> CN1C(=O)CCC(...)C1=O)
    - VHL (VH032): Inverts and O-methylates the (4R)-hydroxyproline OH -> cis-(4S)-OMe epimer
    - IAP (MVM1): N-dimethylates the N-terminal Ala-Val-Pro-Ile recognition amine
    """
    if "CRBN" in e3_id:
        dead_smi = (
            active_smiles.replace("C(=O)NC3=O", "C(=O)N(C)C3=O")
            .replace("C(=O)NC2=O", "C(=O)N(C)C2=O")
            .replace("C(=O)NC1=O", "C(=O)N(C)C1=O")
        )
        if dead_smi == active_smiles and active_smiles.endswith("C(=O)N1"):
            dead_smi = active_smiles + "C"
        mech = "CRBN Glutarimide N-Methyl Block (Breaks His378 H-Bond)"
    elif "VHL" in e3_id:
        dead_smi = active_smiles.replace("[C@H](O)", "[C@@H](OC)").replace("[C@@H](O)", "[C@H](OC)")
        mech = "VHL cis-Hydroxyproline O-Methyl Epimer (Breaks Tyr98/His115 H-Bond)"
    else:
        dead_smi = (
            active_smiles.replace("NC(=O)[C@H](C)NC", "NC(=O)[C@H](C)N(C)C(=O)C")
            .replace("CN[C@@H](C)C(=O)N", "CC(=O)N(C)[C@@H](C)C(=O)N")
        )
        mech = "IAP N-Terminal AVPI N-Acetyl Block (Breaks BIR3 Groove Binding)"

    mol_check = Chem.MolFromSmiles(dead_smi)
    if mol_check is not None:
        dead_smi = str(Chem.CanonSmiles(dead_smi))
    return dead_smi, mech


def main() -> None:
    clean_csv = os.path.join(TABLE_DIR, "step21_protac_candidates_clean.csv")
    df_clean = pd.read_csv(clean_csv)

    # Select Top 10 Pathway A and Top 10 Pathway B clean candidates for paired Dead-PROTAC synthesis
    top_a = df_clean[df_clean["Pathway"] == "Pathway_A"].head(10)
    top_b = df_clean[df_clean["Pathway"] == "Pathway_B"].head(10)
    df_top20 = pd.concat([top_a, top_b], ignore_index=True)

    sdf_path = os.path.join(CTRL_SDF_DIR, "negative_control_dead_protacs.sdf")
    writer = Chem.SDWriter(sdf_path)

    rows = []
    for _, row in df_top20.iterrows():
        pid = str(row["PROTAC_ID"])
        dead_id = f"DEAD_{pid}"
        active_smi = str(row["PROTAC_SMILES"])
        e3_id = str(row["E3_ID"])

        dead_smi, mechanism = convert_to_dead_e3_smiles(active_smi, e3_id)
        mol_dead = Chem.MolFromSmiles(dead_smi)
        if mol_dead is None:
            continue

        m3d = Chem.AddHs(mol_dead)
        params = AllChem.ETKDGv3()
        params.randomSeed = 42
        res = AllChem.EmbedMolecule(m3d, params)
        if res != 0:
            params.useRandomCoords = True
            res = AllChem.EmbedMolecule(m3d, params)
        if res == 0:
            AllChem.MMFFOptimizeMolecule(m3d, maxIters=120)
        m_out = Chem.RemoveHs(m3d)

        mw_dead = round(float(Descriptors.MolWt(mol_dead)), 2)
        clogp_dead = round(float(Crippen.MolLogP(mol_dead)), 2)
        tpsa_dead = round(float(rdMolDescriptors.CalcTPSA(mol_dead)), 2)
        hbd_dead = int(rdMolDescriptors.CalcNumHBD(mol_dead))

        m_out.SetProp("_Name", dead_id)
        m_out.SetProp("Dead_PROTAC_ID", dead_id)
        m_out.SetProp("Parent_PROTAC_ID", pid)
        m_out.SetProp("Inactivation_Mechanism", mechanism)
        m_out.SetProp("SMILES", dead_smi)
        if m_out.GetNumConformers() > 0:
            writer.write(m_out)

        rows.append({
            "Dead_PROTAC_ID": dead_id,
            "Parent_PROTAC_ID": pid,
            "Pathway": row["Pathway"],
            "Warhead_ID": row["Warhead_ID"],
            "E3_ID": e3_id,
            "Linker_ID": row["Linker_ID"],
            "Linker_Family": row["Linker_Family"],
            "Inactivation_Mechanism": mechanism,
            "Active_MW_Da": row["MW_Da"],
            "Dead_MW_Da": mw_dead,
            "Mass_Shift_Da": round(mw_dead - float(row["MW_Da"]), 2),
            "Active_TPSA_A2": row["TPSA_A2"],
            "Dead_TPSA_A2": tpsa_dead,
            "Active_HBD": row["HBD"],
            "Dead_HBD": hbd_dead,
            "Dead_cLogP": clogp_dead,
            "Dead_PROTAC_SMILES": dead_smi,
        })

    writer.close()
    df_dead = pd.DataFrame(rows)
    out_csv = os.path.join(TABLE_DIR, "step22_dead_protac_negative_controls.csv")
    df_dead.to_csv(out_csv, index=False)

    print("================ STEP 22: CHEMICAL NEGATIVE CONTROL ('DEAD-PROTAC') TABLE ================")
    print(df_dead[["Dead_PROTAC_ID", "Parent_PROTAC_ID", "Pathway", "Warhead_ID", "E3_ID", "Linker_ID", "Active_MW_Da", "Dead_MW_Da", "Mass_Shift_Da", "Active_HBD", "Dead_HBD"]].head(10).to_string(index=False))
    print(f"\n[+] Saved {len(df_dead)} Dead-PROTAC Negative Controls to: {out_csv} and {sdf_path}")

    # Render 2D Chemical Structure Grid of Top 6 Active PROTACs vs. Their Paired Dead-PROTAC Controls
    grid_mols: list[Chem.Mol] = []
    grid_legends: list[str] = []
    sample_actives = pd.concat([top_a.head(3), top_b.head(3)], ignore_index=True)
    for _, act_row in sample_actives.iterrows():
        dead_matches = df_dead[df_dead["Parent_PROTAC_ID"] == str(act_row["PROTAC_ID"])]
        if dead_matches.empty:
            continue
        dead_row = dead_matches.iloc[0]
        m_act = Chem.MolFromSmiles(str(act_row["PROTAC_SMILES"]))
        m_dead = Chem.MolFromSmiles(str(dead_row["Dead_PROTAC_SMILES"]))
        if m_act is not None and m_dead is not None:
            grid_mols.extend([m_act, m_dead])
            grid_legends.append(
                f"ACTIVE: {act_row['PROTAC_ID']} ({act_row['Pathway']})\n"
                f"{act_row['Warhead_ID']} + {act_row['Linker_ID']} + {act_row['E3_ID']}\n"
                f"MW: {act_row['MW_Da']} Da | SAS: {act_row['SAS_Score']} | CNS: {act_row['CNS_Degrader_Score']}"
            )
            grid_legends.append(
                f"DEAD CONTROL: {dead_row['Dead_PROTAC_ID']}\n"
                f"{dead_row['Inactivation_Mechanism'][:36]}...\n"
                f"MW: {dead_row['Dead_MW_Da']} Da (Δm = +{dead_row['Mass_Shift_Da']} Da) | HBD: {dead_row['Dead_HBD']}"
            )

    img = Draw.MolsToGridImage(grid_mols, molsPerRow=4, subImgSize=(380, 300), legends=grid_legends)
    out_grid = os.path.join(PLOT_DIR, "step22_active_vs_dead_protac_structures.png")
    img.save(out_grid)
    plt.close("all")
    print(f"[+] Saved 2D Active vs. Dead-PROTAC Structure Grid to: {out_grid}")


if __name__ == "__main__":
    main()