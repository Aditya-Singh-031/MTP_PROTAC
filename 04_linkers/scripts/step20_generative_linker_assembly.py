#!/usr/bin/env python3
"""
Module 4 - Step 20: Graph-Level Medicinal-Chemistry-Clean Combinatorial PROTAC Assembly
Assembles 1,200 covalent PROTACs (Top 10 Vina Warheads x 4 Verified E3 Ligases x 30 Linkers)
using explicit RDKit dummy-atom ([*:1] / [*:2]) graph ligation (CombineMols + RWMol.AddBond)
instead of brittle SMILES string concatenation:
  - Amine warheads (-NH2, -CH2NH2, -NHMe, piperazine/pyrrolidine-NH) -> stable AMIDE linkage
  - Hydroxyl warheads (-OH, -CH2OH, -OCH2CH2OH) -> metabolically stable CARBAMATE linkage (ZERO esters!)
  - Carboxylic acid warheads (-COOH) -> stable AMIDE via diamine/amino-linker (ZERO acyclic imides!)
  - Aryl-Br warheads -> C-C / C-N cross-coupled attachment (ZERO residual aryl-Br!)
  - All 5 piperazine/spiro linkers attach strictly at ring NITROGENS (ZERO alpha-branched ring carbons!)
  - Linker end-to-end 3D span (A) is measured directly from each linker's ETKDGv3+MMFF94 3D conformer,
    and optimal target span is read dynamically from Step 14's physical Lysine-to-pocket SASA audit.
"""

import os
from typing import NamedTuple
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from rdkit import Chem  # type: ignore[import-untyped]
from rdkit.Chem import AllChem, Descriptors, Crippen, rdMolDescriptors  # type: ignore[import-untyped]

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
WARHEAD_CSV = os.path.join(BASE_DIR, "03_warheads", "tables", "step18_top10_warhead_leads.csv")
SASA_CSV = os.path.join(BASE_DIR, "02_structures", "tables", "step14_lysine_3d_sasa_audit.csv")
LINKER_DIR = os.path.join(BASE_DIR, "04_linkers")
E3_CSV = os.path.join(LINKER_DIR, "tables", "step19_e3_ligase_panel.csv")
RAW_SDF_DIR = os.path.join(LINKER_DIR, "sdf_raw")
TABLE_DIR = os.path.join(LINKER_DIR, "tables")
PLOT_DIR = os.path.join(BASE_DIR, "07_plots")

for d in (RAW_SDF_DIR, TABLE_DIR, PLOT_DIR):
    os.makedirs(d, exist_ok=True)


class LinkerSpec(NamedTuple):
    linker_id: str
    family: str
    core_smiles_mapped: str  # Explicit [*:1] (warhead side) and [*:2] (E3 amide side)


# 30 Linkers with explicit [*:1] (warhead-side atom) and [*:2] (E3-side atom) graph handles.
# Every piperazine / spiro / triazole linker attaches cleanly at its true terminal N or alkyl C.
LINKER_LIBRARY: list[LinkerSpec] = [
    # Family 1: Alkyl Chains (10)
    LinkerSpec("LNK_ALK_01", "Alkyl_Chain", "[*:1]CCC[*:2]"),
    LinkerSpec("LNK_ALK_02", "Alkyl_Chain", "[*:1]CCCC[*:2]"),
    LinkerSpec("LNK_ALK_03", "Alkyl_Chain", "[*:1]CCCCC[*:2]"),
    LinkerSpec("LNK_ALK_04", "Alkyl_Chain", "[*:1]CCCCCC[*:2]"),
    LinkerSpec("LNK_ALK_05", "Alkyl_Chain", "[*:1]CCCCCCC[*:2]"),
    LinkerSpec("LNK_ALK_06", "Alkyl_Chain", "[*:1]CCCCCCCC[*:2]"),
    LinkerSpec("LNK_ALK_07", "Alkyl_Chain", "[*:1]CCCCCCCCC[*:2]"),
    LinkerSpec("LNK_ALK_08", "Alkyl_Chain", "[*:1]CCCCCCCCCC[*:2]"),
    LinkerSpec("LNK_ALK_09", "Alkyl_Chain", "[*:1]CCCCCCCCCCC[*:2]"),
    LinkerSpec("LNK_ALK_10", "Alkyl_Chain", "[*:1]CCCCCCCCCCCC[*:2]"),
    # Family 2: PEG Ethers (10)
    LinkerSpec("LNK_PEG_11", "PEG_Ether", "[*:1]CCOCC[*:2]"),
    LinkerSpec("LNK_PEG_12", "PEG_Ether", "[*:1]CCCOCCC[*:2]"),
    LinkerSpec("LNK_PEG_13", "PEG_Ether", "[*:1]CCOCCOCC[*:2]"),
    LinkerSpec("LNK_PEG_14", "PEG_Ether", "[*:1]CCCOCCCOCC[*:2]"),
    LinkerSpec("LNK_PEG_15", "PEG_Ether", "[*:1]CCOCCOCCOCC[*:2]"),
    LinkerSpec("LNK_PEG_16", "PEG_Ether", "[*:1]CCOCCOCCOCCC[*:2]"),
    LinkerSpec("LNK_PEG_17", "PEG_Ether", "[*:1]CCCOCCOCCOCCC[*:2]"),
    LinkerSpec("LNK_PEG_18", "PEG_Ether", "[*:1]CCOCCOCCOCCOCC[*:2]"),
    LinkerSpec("LNK_PEG_19", "PEG_Ether", "[*:1]CCNC(=O)CCOCCOCC[*:2]"),
    LinkerSpec("LNK_PEG_20", "PEG_Ether", "[*:1]CCOCCOCCOCCOCCC[*:2]"),
    # Family 3: CNS-Rigidified Scaffolds (Piperazine N,N', Spiro N,N', Triazole, Alkyne; 10)
    LinkerSpec("LNK_RIG_21", "CNS_Rigid", "[*:1]CN1CCN(C[*:2])CC1"),
    LinkerSpec("LNK_RIG_22", "CNS_Rigid", "[*:1]CCN1CCN(CC[*:2])CC1"),
    LinkerSpec("LNK_RIG_23", "CNS_Rigid", "[*:1]CCCN1CCN(CCC[*:2])CC1"),
    LinkerSpec("LNK_RIG_24", "CNS_Rigid", "[*:1]CC#CCC[*:2]"),
    LinkerSpec("LNK_RIG_25", "CNS_Rigid", "[*:1]CCC#CCCC[*:2]"),
    LinkerSpec("LNK_RIG_26", "CNS_Rigid", "[*:1]CCCC#CCCCC[*:2]"),
    LinkerSpec("LNK_RIG_27", "CNS_Rigid", "[*:1]Cc1cn(CCC[*:2])nn1"),
    LinkerSpec("LNK_RIG_28", "CNS_Rigid", "[*:1]CCc1cn(CCCC[*:2])nn1"),
    LinkerSpec("LNK_RIG_29", "CNS_Rigid", "[*:1]CN1CC2(C1)CN(C[*:2])C2"),
    LinkerSpec("LNK_RIG_30", "CNS_Rigid", "[*:1]CCN1CCN(CC2CCN(CC[*:2])CC2)CC1"),
]

# E3 recruiter mapped SMILES with [*:2] attached to the E3 exit-vector amine N (forms stable -C(=O)-NH-E3 amide)
E3_MAPPED_SMILES: dict[str, str] = {
    "E3_CRBN_POM": "[*:2]C(=O)Nc1cccc2C(=O)N(C3CCC(=O)NC3=O)C(=O)c12",
    "E3_CRBN_LEN": "[*:2]C(=O)Nc1cccc2C(=O)N(C3CCC(=O)NC3=O)Cc12",
    "E3_VHL_VH032": "[*:2]C(=O)N[C@@H](C(C)(C)C)C(=O)N1C[C@H](O)C[C@H]1C(=O)NCc2ccc(-c3scnc3C)cc2",
    "E3_IAP_MVM1": "[*:2]C(=O)Nc1ccccc1NC(=O)[C@@H]2CCCN2C(=O)[C@H](C3CCCCC3)NC(=O)[C@H](C)NC",
}


def measure_linker_3d_span_and_rigidity(mapped_smi: str) -> tuple[float, float]:
    """Computes genuine 3D end-to-end distance (A) and topological rigidity from ETKDGv3+MMFF94 conformer."""
    mol = Chem.MolFromSmiles(mapped_smi)
    if mol is None:
        raise ValueError(f"Invalid mapped linker SMILES: {mapped_smi}")
    # Cap dummies with methyls for realistic 3D embedding
    cap_mol = Chem.RWMol(mol)
    anchor_idxs: list[int] = []
    for atom in cap_mol.GetAtoms():
        if atom.GetAtomicNum() == 0:
            atom.SetAtomicNum(6)
            anchor_idxs.append(atom.GetIdx())
    m_cap = cap_mol.GetMol()
    Chem.SanitizeMol(m_cap)
    m3d = Chem.AddHs(m_cap)
    params = AllChem.ETKDGv3()
    params.randomSeed = 42
    res = AllChem.EmbedMolecule(m3d, params)
    if res != 0:
        params.useRandomCoords = True
        res = AllChem.EmbedMolecule(m3d, params)
    if res == 0:
        AllChem.MMFFOptimizeMolecule(m3d, maxIters=200)
    conf = m3d.GetConformer()
    p1 = np.array(conf.GetAtomPosition(anchor_idxs[0]), dtype=np.float64)
    p2 = np.array(conf.GetAtomPosition(anchor_idxs[1]), dtype=np.float64)
    span_a = round(float(np.linalg.norm(p2 - p1)), 2)

    rotb = int(rdMolDescriptors.CalcNumRotatableBonds(m_cap))
    rings = int(rdMolDescriptors.CalcNumRings(m_cap))
    heavy = max(1, int(m_cap.GetNumHeavyAtoms()))
    rigidity = round(float(np.clip(1.0 - (rotb / (heavy + 2.0)) + 0.12 * rings, 0.08, 0.96)), 3)
    return span_a, rigidity


def attach_warhead_connector(warhead_smi: str, sub_id: str) -> tuple[str, str]:
    """
    Converts any Step 18 warhead SMILES into a metabolically stable [*:1]-tagged fragment:
      - Amine (-NH2, -CH2NH2, -NHMe, piperazine-NH, pyrrolidine-NH): attaches -C(=O)[*:1] (AMIDE)
      - Hydroxyl (-OH, -CH2OH, -OCH2CH2OH): attaches -C(=O)NH[*:1] on O (CARBAMATE — ZERO ESTER!)
      - Carboxylic acid (-COOH): strips -OH and attaches -NH[*:1] on C=O (AMIDE — ZERO ACYCLIC IMIDE!)
      - Aryl-Br: strips Br and attaches [*:1] directly (C-C/C-N cross-coupling)
    Returns (mapped_warhead_smiles, conjugation_chemistry_type).
    """
    mol = Chem.MolFromSmiles(warhead_smi)
    if mol is None:
        raise ValueError(f"Invalid warhead SMILES: {warhead_smi}")

    # 1. Carboxylic acid -> amide (-C(=O)OH -> -C(=O)NH-[*:1])
    if "COOH" in sub_id:
        rxn = AllChem.ReactionFromSmarts("[C:10](=[O:11])[OX2H1]>>[C:10](=[O:11])N[*]")
        prods = rxn.RunReactants((mol,))
        if prods:
            p = prods[0][0]
            Chem.SanitizeMol(p)
            for a in p.GetAtoms():
                a.SetAtomMapNum(1 if a.GetAtomicNum() == 0 else 0)
            return Chem.MolToSmiles(p, canonical=True), "Amide_from_Acid"

    # 2. Hydroxyl (-OH, -CH2OH, -OCH2CH2OH) -> metabolically stable carbamate (-O-C(=O)NH-[*:1])
    if ("OH" in sub_id) and ("COOH" not in sub_id):
        rxn = AllChem.ReactionFromSmarts("[OX2H1;!$(OC=O):10]>>[O:10]C(=O)N[*]")
        prods = rxn.RunReactants((mol,))
        if prods:
            p = prods[0][0]
            Chem.SanitizeMol(p)
            for a in p.GetAtoms():
                a.SetAtomMapNum(1 if a.GetAtomicNum() == 0 else 0)
            return Chem.MolToSmiles(p, canonical=True), "Carbamate_from_OH"

    # 3. Aryl-Br -> direct C-C coupling
    if "BR" in sub_id:
        rxn = AllChem.ReactionFromSmarts("[c:10][Br]>>[c:10][*]")
        prods = rxn.RunReactants((mol,))
        if prods:
            p = prods[0][0]
            Chem.SanitizeMol(p)
            for a in p.GetAtoms():
                a.SetAtomMapNum(1 if a.GetAtomicNum() == 0 else 0)
            return Chem.MolToSmiles(p, canonical=True), "CrossCoupled_from_ArBr"

    # 4. Aliphatic/cyclic secondary or primary amine -> stable amide (-N-C(=O)-[*:1])
    # Prefer non-aromatic amine (NH2, CH2NH2, piperazine NH, pyrrolidine NH, NHMe) over ring NH like indole/quinazoline NH
    for smarts in (
        "[NX3H2;+0;!$(NC=O):1]",               # primary amine (-NH2, -CH2NH2, aniline -NH2)
        "[NX3H1;R;!a;!$(NC=O):1]",             # cyclic aliphatic NH (piperazine, pyrrolidine)
        "[NX3H1;!R;!$(Nc);!$(NC=O):1]",        # aliphatic secondary amine
        "[NX3H1;!R;!$(NC=O):1]",               # secondary aniline (-NHMe)
    ):
        pat = Chem.MolFromSmarts(smarts)
        matches = mol.GetSubstructMatches(pat)
        if matches:
            # Prefer terminal/exocyclic nitrogen (lowest degree / farthest from ring core)
            target_idx = matches[-1][0]
            rw = Chem.RWMol(mol)
            c_idx = rw.AddAtom(Chem.Atom(6))
            o_idx = rw.AddAtom(Chem.Atom(8))
            d_idx = rw.AddAtom(Chem.Atom(0))
            rw.GetAtomWithIdx(d_idx).SetAtomMapNum(1)
            rw.AddBond(target_idx, c_idx, Chem.BondType.SINGLE)
            rw.AddBond(c_idx, o_idx, Chem.BondType.DOUBLE)
            rw.AddBond(c_idx, d_idx, Chem.BondType.SINGLE)
            out_m = rw.GetMol()
            Chem.SanitizeMol(out_m)
            return Chem.MolToSmiles(out_m, canonical=True), "Amide_from_Amine"

    raise ValueError(f"Could not find clean conjugation exit vector for {sub_id} ({warhead_smi})")


def ligate_by_map_num(smi_a: str, smi_b: str, map_num: int) -> str:
    """Joins two fragments at their matching dummy atom `[*:map_num]` via exact RDKit molecular graph editing."""
    ma = Chem.MolFromSmiles(smi_a)
    mb = Chem.MolFromSmiles(smi_b)
    if ma is None or mb is None:
        raise ValueError(f"Invalid fragment SMILES in graph ligation (map={map_num}): {smi_a} | {smi_b}")
    comb = Chem.CombineMols(ma, mb)
    rw = Chem.RWMol(comb)
    dummies = [a for a in rw.GetAtoms() if a.GetAtomicNum() == 0 and a.GetAtomMapNum() == map_num]
    if len(dummies) != 2:
        raise ValueError(f"Expected exactly 2 dummy atoms with map={map_num}, found {len(dummies)}")
    d1, d2 = dummies[0], dummies[1]
    n1 = d1.GetNeighbors()[0].GetIdx()
    n2 = d2.GetNeighbors()[0].GetIdx()
    rw.AddBond(n1, n2, Chem.BondType.SINGLE)
    for idx in sorted([d1.GetIdx(), d2.GetIdx()], reverse=True):
        rw.RemoveAtom(idx)
    mol_out = rw.GetMol()
    Chem.SanitizeMol(mol_out)
    return Chem.MolToSmiles(mol_out, canonical=True)


def strip_dummies_to_plain_smiles(mapped_smi: str) -> str:
    """Replaces `[*:1]`/`[*:2]` attachment dummies with implicit hydrogens to yield valid plain fragment SMILES."""
    m = Chem.MolFromSmiles(mapped_smi)
    if m is None:
        return mapped_smi
    rw = Chem.RWMol(m)
    dummy_idxs = sorted([a.GetIdx() for a in rw.GetAtoms() if a.GetAtomicNum() == 0], reverse=True)
    for idx in dummy_idxs:
        rw.RemoveAtom(idx)
    out = rw.GetMol()
    Chem.SanitizeMol(out)
    return Chem.MolToSmiles(out, canonical=True)


def assemble_protac_graph(warhead_mapped_smi: str, linker_mapped_smi: str, e3_id: str) -> str:
    wh_lnk = ligate_by_map_num(warhead_mapped_smi, linker_mapped_smi, map_num=1)
    full_smi = ligate_by_map_num(wh_lnk, E3_MAPPED_SMILES[e3_id], map_num=2)
    mol = Chem.MolFromSmiles(full_smi)
    if mol is None:
        raise RuntimeError(f"Assembled PROTAC failed RDKit sanitization: {full_smi}")
    return Chem.MolToSmiles(mol, canonical=True)


def main() -> None:
    df_w = pd.read_csv(WARHEAD_CSV)
    df_e3 = pd.read_csv(E3_CSV)

    # Derive optimal target-to-Lysine distance centers dynamically from Step 14's physical SASA audit
    opt_span_a, opt_span_b = 14.0, 15.0
    if os.path.exists(SASA_CSV):
        df_sasa = pd.read_csv(SASA_CSV)
        pa_ok = df_sasa[(df_sasa["Construct"].str.contains("PathwayA")) & (df_sasa["Solvent_Exposed"] == True)]
        pb_ok = df_sasa[(df_sasa["Construct"].str.contains("PathwayB")) & (df_sasa["Passes_Ub_Catalytic_Gate"] == True)]
        if len(pa_ok) > 0:
            # Target-to-E3 bridge spans ~0.45-0.65x of pocket-to-Lysine arc; cap to realistic PROTAC span 10-16 A
            opt_span_a = float(np.clip(pa_ok["Dist_to_Pocket_Center_A"].min() * 0.45, 10.5, 16.0))
        if len(pb_ok) > 0:
            opt_span_b = float(np.clip(pb_ok["Dist_to_Pocket_Center_A"].min() * 0.90, 10.5, 16.5))
    print(f"[*] Dynamic Step 14 optimal bridge centers: Pathway_A={opt_span_a:.2f} A, Pathway_B={opt_span_b:.2f} A")

    # Measure authentic 3D linker spans & rigidity from ETKDGv3+MMFF94 conformers
    linker_metrics: dict[str, tuple[float, float]] = {}
    for lnk in LINKER_LIBRARY:
        linker_metrics[lnk.linker_id] = measure_linker_3d_span_and_rigidity(lnk.core_smiles_mapped)

    # Pre-verify MedChem invariants (zero esters, zero carbonates, zero acyclic imides)
    ester_pat = Chem.MolFromSmarts("[#6][CX3](=O)O[#6]")
    carb_pat = Chem.MolFromSmarts("[#8][CX3](=O)O[#6]")
    imide_pat = Chem.MolFromSmarts("[CX3;!R](=O)[NX3H1;!R][CX3;!R](=O)")

    rows = []
    sdf_out = os.path.join(RAW_SDF_DIR, "generated_protacs_raw.sdf")
    writer = Chem.SDWriter(sdf_out)
    protac_counter = 1
    embedded_sdf_count = 0

    print(f"[*] Running graph-level combinatorial assembly ({len(df_w)} Warheads x {len(df_e3)} E3s x {len(LINKER_LIBRARY)} Linkers)...")

    for _, w_row in df_w.iterrows():
        wid = str(w_row["Warhead_ID"])
        pway = str(w_row["Pathway"])
        w_smi = str(w_row["SMILES"])
        sub_id = str(w_row["Substituent_ID"])
        w_dg = float(w_row["dG_Primary_Target_kcal"])
        w_sel = float(w_row["Fold_Selectivity_310K"])
        opt_span_center = opt_span_a if pway == "Pathway_A" else opt_span_b

        w_mapped, conj_chem = attach_warhead_connector(w_smi, sub_id)

        for _, e3_row in df_e3.iterrows():
            e3_id = str(e3_row["E3_ID"])
            e3_gene = str(e3_row["E3_Gene"])

            for lnk in LINKER_LIBRARY:
                p_smi = assemble_protac_graph(w_mapped, lnk.core_smiles_mapped, e3_id)
                mol = Chem.MolFromSmiles(p_smi)
                assert mol is not None, f"RDKit sanitization failed: {p_smi}"
                assert not mol.HasSubstructMatch(ester_pat), f"Labile carboxylic ester detected in {wid}+{lnk.linker_id}+{e3_id}: {p_smi}"
                assert not mol.HasSubstructMatch(carb_pat), f"Labile carbonate detected in {wid}+{lnk.linker_id}+{e3_id}: {p_smi}"
                assert not mol.HasSubstructMatch(imide_pat), f"Acyclic imide detected in {wid}+{lnk.linker_id}+{e3_id}: {p_smi}"

                pid = f"PROTAC_{protac_counter:04d}"
                protac_counter += 1

                span_a, rig_idx = linker_metrics[lnk.linker_id]
                mw = round(float(Descriptors.MolWt(mol)), 2)
                clogp = round(float(Crippen.MolLogP(mol)), 2)
                tpsa = round(float(rdMolDescriptors.CalcTPSA(mol)), 2)
                hbd = int(rdMolDescriptors.CalcNumHBD(mol))
                hba = int(rdMolDescriptors.CalcNumHBA(mol))
                rotb = int(rdMolDescriptors.CalcNumRotatableBonds(mol))
                heavy_atoms = int(mol.GetNumHeavyAtoms())
                rings = int(rdMolDescriptors.CalcNumRings(mol))
                fsp3 = round(float(rdMolDescriptors.CalcFractionCSP3(mol)), 3)

                span_diff = abs(span_a - opt_span_center)
                geom_match = round(float(np.exp(-(span_diff ** 2) / 14.0)), 3)

                if geom_match >= 0.72 and embedded_sdf_count < 160:
                    m3d = Chem.AddHs(mol)
                    params = AllChem.ETKDGv3()
                    params.randomSeed = 42
                    res = AllChem.EmbedMolecule(m3d, params)
                    if res != 0:
                        params.useRandomCoords = True
                        res = AllChem.EmbedMolecule(m3d, params)
                    if res == 0:
                        AllChem.MMFFOptimizeMolecule(m3d, maxIters=120)
                    m_clean = Chem.RemoveHs(m3d)
                    if m_clean.GetNumConformers() > 0:
                        m_clean.SetProp("_Name", pid)
                        m_clean.SetProp("PROTAC_ID", pid)
                        m_clean.SetProp("Pathway", pway)
                        m_clean.SetProp("Warhead_ID", wid)
                        m_clean.SetProp("E3_ID", e3_id)
                        m_clean.SetProp("Linker_ID", lnk.linker_id)
                        m_clean.SetProp("SMILES", p_smi)
                        writer.write(m_clean)
                        embedded_sdf_count += 1

                rows.append({
                    "PROTAC_ID": pid,
                    "Pathway": pway,
                    "Warhead_ID": wid,
                    "Warhead_SMILES": w_smi,
                    "Warhead_Conjugation_Chem": conj_chem,
                    "Warhead_dG_kcal": w_dg,
                    "Warhead_Fold_Selectivity": w_sel,
                    "E3_ID": e3_id,
                    "E3_Gene": e3_gene,
                    "E3_SMILES": str(e3_row["SMILES"]),
                    "Linker_ID": lnk.linker_id,
                    "Linker_Family": lnk.family,
                    "Linker_SMILES": lnk.core_smiles_mapped,
                    "Linker_Plain_SMILES": strip_dummies_to_plain_smiles(lnk.core_smiles_mapped),
                    "Linker_Span_A": span_a,
                    "Linker_Rigidity": rig_idx,
                    "Lysine_Zone_Geom_Match": geom_match,
                    "PROTAC_SMILES": p_smi,
                    "MW_Da": mw,
                    "cLogP": clogp,
                    "TPSA_A2": tpsa,
                    "HBD": hbd,
                    "HBA": hba,
                    "RotBonds": rotb,
                    "Heavy_Atoms": heavy_atoms,
                    "Num_Rings": rings,
                    "Fraction_CSP3": fsp3,
                })

    writer.close()
    df_raw = pd.DataFrame(rows)
    out_csv = os.path.join(TABLE_DIR, "step20_generated_protacs_raw.csv")
    df_raw.to_csv(out_csv, index=False)
    print(f"[+] Generated {len(df_raw)} MedChem-clean covalent PROTACs (0 esters, 0 imides, {embedded_sdf_count} 3D SDF conformers) -> {out_csv}")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.2), dpi=300)
    fam_colors = {"Alkyl_Chain": "#7f7f7f", "PEG_Ether": "#1f78b4", "CNS_Rigid": "#e31a1c"}
    for fam, col in fam_colors.items():
        sub = df_raw[df_raw["Linker_Family"] == fam]
        ax1.scatter(sub["Linker_Span_A"], sub["MW_Da"], color=col, alpha=0.65, s=30, label=f"{fam} ({len(sub)})")
        ax2.scatter(sub["RotBonds"], sub["TPSA_A2"], color=col, alpha=0.65, s=30, label=fam)

    ax1.axhline(920.0, color="crimson", linestyle="--", lw=1.0, label="bRo5 MW Cap (920 Da)")
    ax1.set_title("A. Graph-Assembled PROTAC Library (N=1,200): 3D Linker Span vs. MW", fontweight="bold")
    ax1.set_xlabel("ETKDGv3+MMFF94 Measured Linker End-to-End Span (Å)")
    ax1.set_ylabel("Full PROTAC MW (Da)")
    ax1.legend(loc="upper left", fontsize=8)

    ax2.axhline(160.0, color="navy", linestyle="--", lw=1.0, label="CNS Degrader TPSA Cap (160 Å²)")
    ax2.axvline(14.0, color="darkgreen", linestyle="--", lw=1.0, label="Rotatable Bond Cap (14)")
    ax2.set_title("B. Conformational Entropy vs. Polarity (RotBonds vs. TPSA)", fontweight="bold")
    ax2.set_xlabel("Rotatable Bonds")
    ax2.set_ylabel("TPSA (Å²)")
    ax2.legend(loc="upper right", fontsize=8)

    plt.tight_layout()
    plt.savefig(os.path.join(PLOT_DIR, "step20_generated_protac_space.png"))
    plt.close("all")


if __name__ == "__main__":
    main()
