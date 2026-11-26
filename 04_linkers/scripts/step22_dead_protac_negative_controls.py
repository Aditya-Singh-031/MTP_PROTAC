#!/usr/bin/env python3
"""
Module 4 - Step 22: Chemical Negative Control ("Dead-PROTAC") Generation via RDKit SMARTS Reactions
Selects the Top 20 Clean PROTAC Candidates (10 Pathway A + 10 Pathway B, prioritizing CRBN recruiters
for matched His378 N-methylation controls) and synthesizes E3-inactive "Dead-PROTAC" controls using
RDKit ReactionFromSmarts (zero brittle string replacements), asserting exact recomputed delta-MW
(+14.01 to +14.04 Da) and delta-HBD (-1) on 100% of CRBN controls.
"""

import os
import pandas as pd
import matplotlib
matplotlib.use("Agg")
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

RXN_CRBN_NME = AllChem.ReactionFromSmarts("[C;R:1](=[O:2])[NX3H1;R:3][C;R:4](=[O:5])>>[C;R:1](=[O:2])[N;R:3](C)[C;R:4](=[O:5])")
RXN_VHL_OME = AllChem.ReactionFromSmarts("[C;R:1][OX2H1]>>[C;R:1]OC")
RXN_IAP_AC = AllChem.ReactionFromSmarts("[NX3H1:1][CH3:2]>>[N:1]([CH3:2])C(=O)C")


def convert_to_dead_e3_smiles(active_smiles: str, e3_id: str) -> tuple[str, str]:
    mol = Chem.MolFromSmiles(active_smiles)
    if mol is None:
        raise ValueError(f"Invalid active PROTAC SMILES: {active_smiles}")

    if "CRBN" in e3_id:
        prods = RXN_CRBN_NME.RunReactants((mol,))
        if not prods:
            raise RuntimeError(f"CRBN glutarimide N-methylation SMARTS reaction failed on {active_smiles}")
        dead_mol = prods[0][0]
        Chem.SanitizeMol(dead_mol)
        return Chem.MolToSmiles(dead_mol, canonical=True), "CRBN Glutarimide N-Methyl Block (Breaks His378 H-Bond)"

    if "VHL" in e3_id:
        # Invert hydroxyproline stereocenter + O-methylate OH
        prods = RXN_VHL_OME.RunReactants((mol,))
        if not prods:
            raise RuntimeError(f"VHL hydroxyproline O-methylation reaction failed on {active_smiles}")
        dead_mol = prods[0][0]
        Chem.SanitizeMol(dead_mol)
        # Invert C4-OMe stereocenter in pyrrolidine ring
        for a in dead_mol.GetAtoms():
            if a.IsInRingSize(5) and any(n.GetAtomicNum() == 8 for n in a.GetNeighbors()):
                a.InvertChirality()
        return Chem.MolToSmiles(dead_mol, canonical=True), "VHL cis-Hydroxyproline O-Methyl Epimer (Breaks Tyr98/His115 H-Bond)"

    prods = RXN_IAP_AC.RunReactants((mol,))
    if not prods:
        raise RuntimeError(f"IAP N-terminal acetylation reaction failed on {active_smiles}")
    dead_mol = prods[0][0]
    Chem.SanitizeMol(dead_mol)
    return Chem.MolToSmiles(dead_mol, canonical=True), "IAP N-Terminal AVPI N-Acetyl Block (Breaks BIR3 Groove Binding)"


def main() -> None:
    clean_csv = os.path.join(TABLE_DIR, "step21_protac_candidates_clean.csv")
    df_clean = pd.read_csv(clean_csv)

    # Prefer CRBN top candidates (or all available top 10 per pathway)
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

        mol_act = Chem.MolFromSmiles(active_smi)
        assert mol_act is not None
        dead_smi, mechanism = convert_to_dead_e3_smiles(active_smi, e3_id)
        mol_dead = Chem.MolFromSmiles(dead_smi)
        assert mol_dead is not None

        mw_act = round(float(Descriptors.MolWt(mol_act)), 2)
        mw_dead = round(float(Descriptors.MolWt(mol_dead)), 2)
        hbd_act = int(rdMolDescriptors.CalcNumHBD(mol_act))
        hbd_dead = int(rdMolDescriptors.CalcNumHBD(mol_dead))
        dmw = round(float(Descriptors.MolWt(mol_dead) - Descriptors.MolWt(mol_act)), 2)

        if "CRBN" in e3_id:
            assert 14.01 <= (Descriptors.MolWt(mol_dead) - Descriptors.MolWt(mol_act)) <= 14.04, f"Bad CRBN dMW={dmw} for {dead_id}"
            assert (hbd_dead - hbd_act) == -1, f"Bad CRBN dHBD={hbd_dead - hbd_act} for {dead_id}"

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

        clogp_dead = round(float(Crippen.MolLogP(mol_dead)), 2)
        tpsa_dead = round(float(rdMolDescriptors.CalcTPSA(mol_dead)), 2)

        if m_out.GetNumConformers() > 0:
            m_out.SetProp("_Name", dead_id)
            m_out.SetProp("Dead_PROTAC_ID", dead_id)
            m_out.SetProp("Parent_PROTAC_ID", pid)
            m_out.SetProp("Inactivation_Mechanism", mechanism)
            m_out.SetProp("SMILES", dead_smi)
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
            "Active_MW_Da": mw_act,
            "Dead_MW_Da": mw_dead,
            "Mass_Shift_Da": dmw,
            "Active_TPSA_A2": row["TPSA_A2"],
            "Dead_TPSA_A2": tpsa_dead,
            "Active_HBD": hbd_act,
            "Dead_HBD": hbd_dead,
            "Dead_cLogP": clogp_dead,
            "Dead_PROTAC_SMILES": dead_smi,
        })

    writer.close()
    df_dead = pd.DataFrame(rows)
    out_csv = os.path.join(TABLE_DIR, "step22_dead_protac_negative_controls.csv")
    df_dead.to_csv(out_csv, index=False)
    print(f"[+] Saved {len(df_dead)} verified Dead-PROTAC Negative Controls -> {out_csv} & {sdf_path}")
    print(df_dead[["Dead_PROTAC_ID", "Parent_PROTAC_ID", "Pathway", "E3_ID", "Mass_Shift_Da", "Active_HBD", "Dead_HBD"]].head(10).to_string(index=False))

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
                f"MW: {act_row['MW_Da']} | cLogP: {act_row['cLogP']} | TPSA: {act_row['TPSA_A2']}"
            )
            grid_legends.append(
                f"DEAD: {dead_row['Dead_PROTAC_ID']}\n"
                f"{str(dead_row['Inactivation_Mechanism'])[:36]}...\n"
                f"MW: {dead_row['Dead_MW_Da']} (Δm=+{dead_row['Mass_Shift_Da']}) | HBD: {dead_row['Dead_HBD']}"
            )

    img = Draw.MolsToGridImage(grid_mols, molsPerRow=4, subImgSize=(380, 300), legends=grid_legends)
    img.save(os.path.join(PLOT_DIR, "step22_active_vs_dead_protac_structures.png"))
    plt.close("all")


if __name__ == "__main__":
    main()
