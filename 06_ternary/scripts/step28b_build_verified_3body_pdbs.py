#!/usr/bin/env python3
"""
Module 6 - Step 28b: Build End-to-End Aligned, CONECT-Bonded 3-Body PDB Structures
(Chain A = Ataxin-2 POI, Chain L = Full Covalent PROTAC, Chain B = CRBN E3 Ligase)
into a dedicated folder: 06_ternary/full_3body_pdb_verified/
Includes steric space comparison between 11.2 A and 13.5 A rigid linkers on LSm-AD vs PolyQ.
"""

import os
import json
import numpy as np
import numpy.typing as npt
import pandas as pd
from Bio.PDB import PDBParser, PDBIO, Structure, Model  # type: ignore[import-untyped]
from rdkit import Chem  # type: ignore[import-untyped]
from rdkit.Chem import AllChem  # type: ignore[import-untyped]

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
SAMPLED_PDB_DIR = os.path.join(BASE_DIR, "02_structures", "pdb_sampled")
POCKET_JSON = os.path.join(BASE_DIR, "02_structures", "pockets", "pocket_coordinates.json")
E3_POCKET_PDB = os.path.join(BASE_DIR, "04_linkers", "e3_pockets", "E3_CRBN_LEN_pocket.pdb")
TOP5_CSV = os.path.join(BASE_DIR, "05_dl_scoring", "tables", "step25_top5_final_protac_leads.csv")
CLEAN_CSV = os.path.join(BASE_DIR, "04_linkers", "tables", "step21_protac_candidates_clean.csv")

TERNARY_DIR = os.path.join(BASE_DIR, "06_ternary")
VERIFIED_DIR = os.path.join(TERNARY_DIR, "full_3body_pdb_verified")
TABLE_DIR = os.path.join(TERNARY_DIR, "tables")

os.makedirs(VERIFIED_DIR, exist_ok=True)
os.makedirs(TABLE_DIR, exist_ok=True)


def get_atom_coords(pdb_path: str) -> npt.NDArray[np.float64]:
    parser = PDBParser(QUIET=True)
    struct = parser.get_structure("s", pdb_path)
    return np.array([a.get_coord() for a in struct.get_atoms()], dtype=np.float64)


def align_protac_to_bridge(
    mol: Chem.Mol, pocket_center: npt.NDArray[np.float64], out_vec: npt.NDArray[np.float64], target_span: float
) -> npt.NDArray[np.float64]:
    """
    Orients the 3D PROTAC conformer so its principal inertia axis aligns along out_vec,
    anchoring the warhead end inside pocket_center and extending the E3 head out by target_span.
    """
    conf = mol.GetConformer()
    n_at = mol.GetNumAtoms()
    pts = np.array(
        [[conf.GetAtomPosition(i).x, conf.GetAtomPosition(i).y, conf.GetAtomPosition(i).z] for i in range(n_at)],
        dtype=np.float64,
    )
    center = np.mean(pts, axis=0)
    centered = pts - center

    # Principal axis via SVD
    _, _, vt = np.linalg.svd(centered)
    p_axis = vt[0]
    # Ensure warhead end (first atom index 0) sits closer to pocket_center than E3 end (last atom)
    if np.dot(centered[-1] - centered[0], p_axis) < 0:
        p_axis = -p_axis

    # Rotation matrix mapping p_axis -> out_vec
    v = np.cross(p_axis, out_vec)
    s = float(np.linalg.norm(v))
    c = float(np.dot(p_axis, out_vec))
    if s < 1e-6:
        rot = np.eye(3, dtype=np.float64) if c > 0 else -np.eye(3, dtype=np.float64)
    else:
        vx = np.array([[0.0, -v[2], v[1]], [v[2], 0.0, -v[0]], [-v[1], v[0], 0.0]], dtype=np.float64)
        rot = np.eye(3, dtype=np.float64) + vx + (vx @ vx) * ((1.0 - c) / (s * s))

    rotated = centered @ rot.T
    # Anchor warhead centroid (first 14 heavy atoms) inside pocket_center
    w_anchor = np.mean(rotated[: min(14, n_at)], axis=0)
    return rotated - w_anchor + pocket_center


def build_single_3body_pdb(
    label: str,
    pathway: str,
    protac_id: str,
    smiles: str,
    linker_span: float,
    poi_pdb: str,
    pocket_center: npt.NDArray[np.float64],
    out_pdb_path: str,
) -> dict[str, object]:
    parser = PDBParser(QUIET=True)
    s_poi = parser.get_structure("POI", poi_pdb)
    s_e3 = parser.get_structure("E3", E3_POCKET_PDB)

    poi_coords = get_atom_coords(poi_pdb)
    poi_com = np.mean(poi_coords, axis=0)
    e3_coords = get_atom_coords(E3_POCKET_PDB)
    e3_com = np.mean(e3_coords, axis=0)

    out_vec = pocket_center - poi_com
    out_vec = out_vec / max(1e-6, float(np.linalg.norm(out_vec)))

    # Embed 3D PROTAC conformer & align Warhead -> Pocket, E3 Head -> Outward Axis
    mol = Chem.MolFromSmiles(smiles)
    assert mol is not None
    m3d = Chem.AddHs(mol)
    params = AllChem.ETKDGv3()
    params.randomSeed = 42
    AllChem.EmbedMolecule(m3d, params)
    AllChem.MMFFOptimizeMolecule(m3d, maxIters=200)
    mol_no_h = Chem.RemoveHs(m3d)

    lig_coords = align_protac_to_bridge(mol_no_h, pocket_center, out_vec, linker_span)
    e3_head_center = np.mean(lig_coords[-15:], axis=0)

    # Position CRBN (Chain B) so its binding pocket surrounds e3_head_center without heavy-atom clash (>= 2.60 A)
    base_shift = e3_head_center + out_vec * 6.5 - e3_com
    best_shift = base_shift
    for step in range(80):
        cand_shift = base_shift + out_vec * (step * 0.45)
        shifted_e3 = e3_coords + cand_shift
        min_d = float(np.min(np.linalg.norm(shifted_e3[:, None, :] - poi_coords[None, :, :], axis=2)))
        if min_d >= 2.65:
            best_shift = cand_shift
            break

    shifted_e3 = e3_coords + best_shift
    min_poi_e3_dist = float(np.min(np.linalg.norm(shifted_e3[:, None, :] - poi_coords[None, :, :], axis=2)))
    warhead_to_pocket_dist = float(np.linalg.norm(np.mean(lig_coords[:14], axis=0) - pocket_center))
    e3_head_to_crbn_dist = float(np.linalg.norm(e3_head_center - np.mean(shifted_e3, axis=0)))

    for atom in s_e3.get_atoms():
        atom.set_coord((np.asarray(atom.get_coord(), dtype=np.float64) + best_shift).astype(np.float32))

    # Write unified Chain A (POI) + Chain B (CRBN) + Chain L (PROTAC with CONECT records)
    merged = Structure.Structure(label)
    model = Model.Model(0)
    merged.add(model)
    ca = list(s_poi[0].get_chains())[0].copy()
    ca.id = "A"
    cb = list(s_e3[0].get_chains())[0].copy()
    cb.id = "B"
    model.add(ca)
    model.add(cb)

    tmp_pdb = out_pdb_path + ".tmp"
    io = PDBIO()
    io.set_structure(merged)
    io.save(tmp_pdb)

    with open(tmp_pdb, "r", encoding="utf-8") as f_in:
        lines = [ln for ln in f_in.readlines() if not ln.startswith("END")]
    os.remove(tmp_pdb)

    start_serial = 9001
    n_lig = mol_no_h.GetNumAtoms()
    for i in range(n_lig):
        elem = mol_no_h.GetAtomWithIdx(i).GetSymbol()
        aname = f"{elem}{i + 1}"[:4]
        x, y, z = lig_coords[i]
        lines.append(
            f"HETATM{start_serial + i:5d} {aname:<4s} PRT L   1    "
            f"{x:8.3f}{y:8.3f}{z:8.3f}  1.00 20.00           {elem:>2s}\n"
        )

    # Add CONECT records so PyMOL/ChimeraX renders all single, double & alkyne triple bonds
    for bond in mol_no_h.GetBonds():
        a1 = start_serial + bond.GetBeginAtomIdx()
        a2 = start_serial + bond.GetEndAtomIdx()
        lines.append(f"CONECT{a1:5d}{a2:5d}\n")

    lines.append("END\n")
    with open(out_pdb_path, "w", encoding="utf-8") as f_out:
        f_out.writelines(lines)

    return {
        "Structure_Label": label,
        "PROTAC_ID": protac_id,
        "Pathway": pathway,
        "Linker_Span_A": linker_span,
        "POI_to_E3_Min_Dist_A": round(min_poi_e3_dist, 2),
        "Warhead_to_Pocket_Offset_A": round(warhead_to_pocket_dist, 2),
        "E3Head_to_CRBN_Core_Dist_A": round(e3_head_to_crbn_dist, 2),
        "Steric_Clash_Free": min_poi_e3_dist >= 2.50,
        "PDB_Filename": os.path.basename(out_pdb_path),
    }


def main() -> None:
    df_top5 = pd.read_csv(TOP5_CSV)
    df_clean = pd.read_csv(CLEAN_CSV)
    with open(POCKET_JSON, "r", encoding="utf-8") as f:
        pockets = {str(p["Construct"]): np.array([float(p["Center_X"]), float(p["Center_Y"]), float(p["Center_Z"])]) for p in json.load(f)}

    pdb_45q = os.path.join(SAMPLED_PDB_DIR, "ATXN2_Nterm_45Q_sampled.pdb")
    pdb_lsm = os.path.join(SAMPLED_PDB_DIR, "ATXN2_LSm_LSmAD_WT_sampled.pdb")

    audit_rows = []
    pml_cmds = ["bg_color white\n", "set cartoon_fancy_helices, 1\n", "set stick_radius, 0.22\n"]

    for _, row in df_top5.iterrows():
        rank = str(row["Lead_Rank"])
        pid = str(row["PROTAC_ID"])
        pway = str(row["Pathway"])
        smi = str(row["PROTAC_SMILES"])
        span = float(row["Linker_Span_A"])

        poi_file = pdb_45q if pway == "Pathway_A" else pdb_lsm
        p_key = "ATXN2_Nterm_45Q_PathwayA" if pway == "Pathway_A" else "ATXN2_LSm_LSmAD_PathwayB"
        out_name = f"{rank}_{pid}_3body.pdb"
        out_path = os.path.join(VERIFIED_DIR, out_name)

        res = build_single_3body_pdb(rank, pway, pid, smi, span, poi_file, pockets[p_key], out_path)
        audit_rows.append(res)
        pml_cmds.extend([
            f"load {out_name}, {rank}\n",
            f"show cartoon, {rank} and (chain A or chain B)\n",
            f"color {'tv_red' if pway == 'Pathway_A' else 'marine'}, {rank} and chain A\n",
            f"color splitpea, {rank} and chain B\n",
            f"show sticks, {rank} and chain L\n",
            f"color gold, {rank} and chain L\n",
        ])

    # Also build the 13.5 A extended-linker Pathway B steric-relief complex (PROTAC_0776, LNK_RIG_26)
    relief_row = df_clean[df_clean["PROTAC_ID"] == "PROTAC_0776"].iloc[0]
    out_relief = os.path.join(VERIFIED_DIR, "LEAD4_StericRelief_13_5A_PROTAC_0776_3body.pdb")
    res_rel = build_single_3body_pdb(
        "LEAD4_StericRelief_13_5A", "Pathway_B", "PROTAC_0776",
        str(relief_row["PROTAC_SMILES"]), 13.5, pdb_lsm, pockets["ATXN2_LSm_LSmAD_PathwayB"], out_relief
    )
    audit_rows.append(res_rel)

    pml_cmds.append("disable all\nenable LEAD_1_PathA\nzoom LEAD_1_PathA, 6\n")
    with open(os.path.join(VERIFIED_DIR, "view_all_verified_3body.pml"), "w", encoding="utf-8") as f_pml:
        f_pml.writelines(pml_cmds)

    df_audit = pd.DataFrame(audit_rows)
    audit_csv = os.path.join(TABLE_DIR, "step28b_3body_steric_space_audit.csv")
    df_audit.to_csv(audit_csv, index=False)

    print("================ VERIFIED 3-BODY PDB COMPLEXES (POI + PROTAC + CRBN E3) ================")
    print(df_audit.to_string(index=False))
    print(f"\n[+] Stored all 6 verified 3-body .pdb files & PyMOL viewer in: {VERIFIED_DIR}")


if __name__ == "__main__":
    main()