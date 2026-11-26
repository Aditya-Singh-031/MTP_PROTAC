#!/usr/bin/env python3
"""
Automated Red-Team Scientific Integrity Validator for the ATXN2 PROTAC Pipeline (Steps 01-31).

Audits all pipeline PDBs, SDFs, FASTAs, and CSVs across 6 non-negotiable gates:
  - Gate 1: PDB Covalent Geometry & Side-Chain Heavy-Atom Completeness
  - Gate 2: E3 Ligase (CRBN/VHL/XIAP), Benchmark & Full-Length Holocomplex Identity
  - Gate 3: Ternary Steric Clashes & Physical Binding Pose Geometry
  - Gate 4: Anti-Proxy Statistical & Physicality Checks (CSVs)
  - Gate 5: Medicinal Chemistry, SDF Conformer & Negative-Control Transformation Checks
  - Gate 6: Sequence Construct PolyQ Length Fidelity

Runnable BOTH via pytest (`pytest tests/audit_pipeline_integrity.py`) and as a
standalone CLI validator (`python tests/audit_pipeline_integrity.py [--json out.json]`).
Exits non-zero (exit code 1) whenever ANY gate fails.
"""

from __future__ import annotations

import argparse
from collections import deque
import glob
import json
import math
import os
import re
import sys
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from Bio import SeqIO  # type: ignore[import-untyped]
from Bio.PDB import PDBParser  # type: ignore[import-untyped]
from rdkit import Chem  # type: ignore[import-untyped]
from rdkit.Chem import Crippen, Descriptors, FilterCatalog, rdMolDescriptors  # type: ignore[import-untyped]

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))

THREE_TO_ONE: dict[str, str] = {
    "ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C",
    "GLN": "Q", "GLU": "E", "GLY": "G", "HIS": "H", "ILE": "I",
    "LEU": "L", "LYS": "K", "MET": "M", "PHE": "F", "PRO": "P",
    "SER": "S", "THR": "T", "TRP": "W", "TYR": "Y", "VAL": "V",
}

GLN_REQUIRED_HEAVY_ATOMS: set[str] = {"N", "CA", "C", "O", "CB", "CG", "CD", "OE1", "NE2"}
LYS_REQUIRED_HEAVY_ATOMS: set[str] = {"N", "CA", "C", "O", "CB", "CG", "CD", "CE", "NZ"}

# Foreign co-crystallized small molecules / PROTACs that must never remain in prepared receptors
FORBIDDEN_COCRYSTAL_LIGANDS: set[str] = {
    "RN6",   # dBET6 in 6BOY
    "759",   # MZ1 in 5T35
    "MZ1",
    "LVY",
    "VFV",
    "J4K",
    "49U",
    "THL",
    "LEN",
    "POM",
    "VH0",
}

ALLOWED_RECEPTOR_HETATMS: set[str] = {"ZN", "MG", "CA", "NA", "CL", "K", "HOH", "WAT"}

# Bond length bounds (Angstroms)
MEDIAN_BOUNDS: dict[str, tuple[float, float]] = {
    "N-CA": (1.35, 1.58),
    "CA-C": (1.40, 1.64),
    "C-O": (1.15, 1.35),
    "C-N": (1.22, 1.45),
    "CA-CA": (3.40, 4.10),
}

OUTLIER_BOUNDS: dict[str, tuple[float, float]] = {
    "N-CA": (1.25, 1.68),
    "CA-C": (1.30, 1.75),
    "C-O": (1.05, 1.45),
    "C-N": (1.10, 1.65),
    "CA-CA": (2.80, 4.30),  # allows cis-Pro / cis-peptide ~2.85-3.15 A
}

# Known signature sequences for E3/off-target identity verification
BRD4_BD1_PREFIX = "SMNPPPPETSN"
ELOB_PREFIX = "MDVFLMIRRH"
DDB1_PREFIX = "MSYNYVVTAQ"
VHL_POCKET_REQUIRED: dict[int, str] = {88: "TRP", 98: "TYR", 111: "SER", 112: "TYR", 115: "HIS"}
CRBN_CULT_REQUIRED: dict[int, str] = {378: "HIS", 380: "TRP", 386: "TRP", 400: "TRP"}
# Canonical PROSITE PS01282 / Pfam PF00653 BIR domain Zn-binding motif (verified on 4KMN/3EYL/3MUP/4HY4; 0/11 FP on 6BOY/5T35)
BIR3_STRICT_REGEX = re.compile(r"G[FYW].{5,12}C..C.{16}H.{6}C")
TWO_LETTER_ELEMENTS: tuple[str, ...] = ("CL", "BR", "ZN", "MG", "FE", "NA", "MN", "CU", "SE", "SI")


@dataclass
class GateResult:
    gate_id: str
    title: str
    passed: bool = True
    failures: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    checked_count: int = 0

    def fail(self, msg: str) -> None:
        self.passed = False
        self.failures.append(msg)

    def warn(self, msg: str) -> None:
        self.warnings.append(msg)


def relpath(path: str) -> str:
    return os.path.relpath(path, BASE_DIR).replace("\\", "/")


def first_model(struct: Any) -> Any | None:
    models = list(struct.get_models())
    return models[0] if models else None


def parse_pdb(pdb_path: str) -> Any:
    parser = PDBParser(QUIET=True)
    return parser.get_structure(os.path.basename(pdb_path), pdb_path)


def chain_std_residues(chain: Any) -> list[Any]:
    return [r for r in chain if r.id[0] == " " and r.resname.strip() in THREE_TO_ONE]


def chain_sequence(chain: Any) -> str:
    return "".join(THREE_TO_ONE.get(r.resname.strip(), "X") for r in chain_std_residues(chain))


def chain_hetatms(chain: Any, exclude_water: bool = True) -> list[tuple[str, int]]:
    out: list[tuple[str, int]] = []
    for r in chain:
        if r.id[0] != " ":
            rname = r.resname.strip()
            if exclude_water and rname in {"HOH", "WAT"}:
                continue
            out.append((rname, int(r.id[1])))
    return out


def atom_element_symbol(atom: Any) -> str:
    """Robustly resolve atom element symbol even when PDB columns 77-78 are shifted (Biopython 'X')."""
    elem = str(getattr(atom, "element", "") or "").strip().upper()
    if elem and elem != "X":
        return elem
    name_alpha = re.sub(r"[^A-Za-z]", "", atom.get_name().strip()).upper()
    for two in TWO_LETTER_ELEMENTS:
        if name_alpha.startswith(two):
            return two
    return name_alpha[:1] if name_alpha else ""


def is_alphafold_plddt_chain(aa: list[Any]) -> bool:
    """Distinguish AlphaFold per-residue pLDDT B-factors from X-ray thermal B-factors and zeroed MD outputs."""
    ca_bfs: list[float] = []
    uniform_res = 0
    checked_res = 0
    for res in aa:
        bfs = [float(a.get_bfactor()) for a in res if atom_element_symbol(a) != "H"]
        if len(bfs) >= 3:
            checked_res += 1
            if max(bfs) - min(bfs) < 1e-3:
                uniform_res += 1
        if "CA" in res:
            ca_bfs.append(float(res["CA"].get_bfactor()))
    if not ca_bfs or checked_res == 0:
        return False
    min_b, max_b = min(ca_bfs), max(ca_bfs)
    unique_b = len({round(b, 2) for b in ca_bfs})
    return (min_b > 0.0) and (max_b <= 100.0) and (unique_b > 3) and ((uniform_res / checked_res) >= 0.95)


# =============================================================================
# GATE 1 — PDB COVALENT GEOMETRY & SIDE-CHAIN COMPLETENESS
# =============================================================================
def audit_pdb_covalent_geometry(pdb_path: str) -> tuple[list[str], list[str]]:
    """Audits all protein chains in a single PDB file for physical covalent geometry & GLN completeness.

    Returns (errors, warnings).
    """
    errors: list[str] = []
    warnings: list[str] = []
    tag = relpath(pdb_path)
    try:
        struct = parse_pdb(pdb_path)
    except Exception as exc:
        return [f"{tag}: failed to parse PDB ({exc})"], []

    models = list(struct.get_models())
    if not models:
        return [f"{tag}: empty PDB structure (0 models)"], []
    model = models[0]
    protein_chains = 0
    for chain in model:
        aa = chain_std_residues(chain)
        if len(aa) < 5:
            continue
        protein_chains += 1
        is_af_plddt = is_alphafold_plddt_chain(aa)

        bonds: dict[str, list[float]] = {k: [] for k in MEDIAN_BOUNDS}
        caca_strict_nonpro: list[float] = []
        caca_nonpro_outliers: list[tuple[int, int, str, float]] = []
        incomplete_glns: list[tuple[int, int]] = []
        incomplete_lys: list[tuple[int, int]] = []

        for idx, res in enumerate(aa):
            rnum = int(res.id[1])
            rname = res.resname.strip()
            if "N" in res and "CA" in res:
                bonds["N-CA"].append(float(np.linalg.norm(res["N"].coord - res["CA"].coord)))
            if "CA" in res and "C" in res:
                bonds["CA-C"].append(float(np.linalg.norm(res["CA"].coord - res["C"].coord)))
            if "C" in res and "O" in res:
                bonds["C-O"].append(float(np.linalg.norm(res["C"].coord - res["O"].coord)))

            if idx + 1 < len(aa) and int(aa[idx + 1].id[1]) == rnum + 1:
                nxt = aa[idx + 1]
                nxt_name = nxt.resname.strip()
                if "C" in res and "N" in nxt:
                    bonds["C-N"].append(float(np.linalg.norm(res["C"].coord - nxt["N"].coord)))
                if "CA" in res and "CA" in nxt:
                    d_ca = float(np.linalg.norm(res["CA"].coord - nxt["CA"].coord))
                    bonds["CA-CA"].append(d_ca)
                    # Only cis-PRO is allowed down to 2.80 A; non-PRO pairs must satisfy strict bounds
                    # except genuine AlphaFold low-pLDDT (<50) IDR loops which may dip to 3.00 A.
                    if nxt_name != "PRO":
                        bf1 = float(res["CA"].get_bfactor())
                        bf2 = float(nxt["CA"].get_bfactor())
                        is_af_low_idr = is_af_plddt and (bf1 < 50.0 or bf2 < 50.0)
                        if is_af_low_idr:
                            if d_ca < 3.00 or d_ca > 4.25:
                                caca_nonpro_outliers.append((rnum, rnum + 1, nxt_name, d_ca))
                        else:
                            caca_strict_nonpro.append(d_ca)
                            if d_ca < 3.30 or d_ca > 4.25:
                                caca_nonpro_outliers.append((rnum, rnum + 1, nxt_name, d_ca))

            if rname == "GLN":
                heavy = {a.get_name().strip() for a in res if atom_element_symbol(a) != "H"}
                if not GLN_REQUIRED_HEAVY_ATOMS.issubset(heavy):
                    incomplete_glns.append((rnum, len(heavy)))
            elif rname == "LYS":
                heavy = {a.get_name().strip() for a in res if atom_element_symbol(a) != "H"}
                if not LYS_REQUIRED_HEAVY_ATOMS.issubset(heavy):
                    incomplete_lys.append((rnum, len(heavy)))

        for bname, vals in bonds.items():
            if not vals:
                errors.append(f"{tag} Chain {chain.id}: missing all {bname} atom pairs")
                continue
            arr = np.asarray(vals, dtype=np.float64)
            med = float(np.median(arr))
            lo_m, hi_m = MEDIAN_BOUNDS[bname]
            if not (lo_m <= med <= hi_m):
                errors.append(
                    f"{tag} Chain {chain.id}: {bname} median={med:.3f} A outside physical [{lo_m:.2f}, {hi_m:.2f}] A"
                )
            lo_o, hi_o = OUTLIER_BOUNDS[bname]
            n_out = int(np.sum((arr < lo_o) | (arr > hi_o)))
            if n_out > 0:
                errors.append(
                    f"{tag} Chain {chain.id}: {n_out}/{len(arr)} {bname} outliers outside "
                    f"[{lo_o:.2f}, {hi_o:.2f}] A (min={arr.min():.3f}, max={arr.max():.3f})"
                )

        if caca_nonpro_outliers:
            sample_np = ", ".join(f"{r1}-{r2}({rn}:{d:.3f}A)" for r1, r2, rn, d in caca_nonpro_outliers[:5])
            errors.append(
                f"{tag} Chain {chain.id}: {len(caca_nonpro_outliers)} non-Pro CA-CA outliers outside "
                f"physical [3.30, 4.25] A (cis-Pro relaxation not applicable); e.g. {sample_np}"
            )

        if caca_strict_nonpro:
            arr_hc = np.asarray(caca_strict_nonpro, dtype=np.float64)
            frac_ok = float(np.mean((arr_hc >= 3.40) & (arr_hc <= 4.10)))
            if frac_ok < 0.98:
                errors.append(
                    f"{tag} Chain {chain.id}: only {frac_ok * 100:.1f}% of structured/non-IDR non-Pro CA-CA in [3.40, 4.10] A"
                )

        if incomplete_glns:
            sample = ", ".join(f"GLN{r}({n}ha)" for r, n in incomplete_glns[:5])
            errors.append(
                f"{tag} Chain {chain.id}: {len(incomplete_glns)} GLN residues missing side-chain heavy atoms "
                f"(need 9: N,CA,C,O,CB,CG,CD,OE1,NE2); e.g. {sample}"
            )
        if incomplete_lys:
            sample = ", ".join(f"LYS{r}({n}ha)" for r, n in incomplete_lys[:5])
            if chain.id == "A" or len(incomplete_lys) > 2:
                errors.append(
                    f"{tag} Chain {chain.id}: {len(incomplete_lys)} LYS residues missing side-chain heavy atoms "
                    f"(need 9 incl. NZ); e.g. {sample}"
                )
            else:
                warnings.append(
                    f"{tag} Chain {chain.id}: {len(incomplete_lys)} crystal-unresolved LYS side-chain(s) "
                    f"(rebuild with PDBFixer before MD): {sample}"
                )

    if protein_chains == 0:
        errors.append(f"{tag}: contains zero protein chains (>= 5 aa)")
    return errors, warnings


def run_gate1_pdb_covalent_geometry() -> GateResult:
    res = GateResult("GATE_1", "PDB Covalent Geometry & Side-Chain Completeness")
    pdb_dirs = [
        "02_structures/pdb_raw",
        "02_structures/pdb_sampled",
        "04_linkers/e3_pockets",
        "06_ternary/pdb_complexes",
        "06_ternary/full_3body_pdb_verified",
        "06_ternary/full_length_holocomplex_audit",
    ]
    pdb_files: list[str] = []
    for d in pdb_dirs:
        pdb_files.extend(sorted(glob.glob(os.path.join(BASE_DIR, d, "*.pdb"))))

    if not pdb_files:
        res.fail("No pipeline PDB files found to audit.")
        return res

    for pdb_path in pdb_files:
        res.checked_count += 1
        errs, warns = audit_pdb_covalent_geometry(pdb_path)
        for err in errs:
            res.fail(err)
        for w in warns:
            res.warn(w)
    return res


# =============================================================================
# GATE 2 — E3 LIGASE, BENCHMARK & HOLOCOMPLEX IDENTITY
# =============================================================================
def check_crbn_chain(chain: Any, tag: str, require_zn: bool = True) -> list[str]:
    errs: list[str] = []
    aa = chain_std_residues(chain)
    res_map = {int(r.id[1]): r.resname.strip() for r in aa}

    cult_count = sum(1 for rnum in res_map if 318 <= rnum <= 426)
    if cult_count < 90:
        r_min = min(res_map) if res_map else -1
        r_max = max(res_map) if res_map else -1
        errs.append(
            f"{tag} Chain {chain.id}: CRBN CULT/TBD domain (318-426) amputated — "
            f"only {cult_count} residues in 318-426 (found {len(aa)} aa spanning {r_min}-{r_max})"
        )

    missing_key = [
        f"{expected}{rnum}" for rnum, expected in CRBN_CULT_REQUIRED.items() if res_map.get(rnum) != expected
    ]
    if missing_key:
        errs.append(f"{tag} Chain {chain.id}: missing CRBN Tri-Trp/His pocket residues: {', '.join(missing_key)}")

    hets = chain_hetatms(chain, exclude_water=True)
    het_names = {h[0] for h in hets}
    if require_zn and "ZN" not in het_names:
        errs.append(f"{tag} Chain {chain.id}: missing structural ZN ion in CRBN CULT domain")

    foreign = [f"{rn}{rid}" for rn, rid in hets if rn in FORBIDDEN_COCRYSTAL_LIGANDS or rn not in ALLOWED_RECEPTOR_HETATMS]
    if foreign:
        errs.append(f"{tag} Chain {chain.id}: retained co-crystallized foreign ligand(s): {', '.join(foreign)}")
    return errs


def _foreign_ligands_across_model(model: Any, skip_chains: set[str] | None = None) -> list[str]:
    skip = skip_chains or set()
    found: list[str] = []
    for ch in model:
        if ch.id in skip:
            continue
        for rn, rid in chain_hetatms(ch, exclude_water=True):
            if rn in FORBIDDEN_COCRYSTAL_LIGANDS or rn not in ALLOWED_RECEPTOR_HETATMS:
                found.append(f"Chain {ch.id}:{rn}{rid}")
    return found


def run_gate2_e3_and_holocomplex_identity() -> GateResult:
    res = GateResult("GATE_2", "E3 Ligase, Benchmark & Holocomplex Identity")

    # 2A. CRBN pocket PDBs
    crbn_pdbs = sorted(glob.glob(os.path.join(BASE_DIR, "04_linkers/e3_pockets/E3_CRBN*_pocket.pdb")))
    if not crbn_pdbs:
        res.fail("Missing CRBN pocket PDBs in 04_linkers/e3_pockets/")
    for p in crbn_pdbs:
        res.checked_count += 1
        tag = relpath(p)
        m = first_model(parse_pdb(p))
        chains = list(m.get_chains()) if m is not None else []
        if not chains:
            res.fail(f"{tag}: empty structure")
            continue
        protein_chains = [c for c in chains if len(chain_std_residues(c)) > 0]
        if len(protein_chains) > 1:
            res.fail(f"{tag}: expected single CRBN chain, found {len(protein_chains)} protein chains ({[c.id for c in protein_chains]})")
        for err in check_crbn_chain(protein_chains[0] if protein_chains else chains[0], tag, require_zn=True):
            res.fail(err)
        extra_foreign = [
            f for f in _foreign_ligands_across_model(m, skip_chains={chains[0].id})
        ]
        if extra_foreign:
            res.fail(f"{tag}: retained foreign ligand(s) on secondary chain(s): {', '.join(extra_foreign)}")

    # 2B. VHL pocket PDB
    vhl_pdbs = sorted(glob.glob(os.path.join(BASE_DIR, "04_linkers/e3_pockets/E3_VHL*_pocket.pdb")))
    if not vhl_pdbs:
        res.fail("Missing VHL pocket PDB in 04_linkers/e3_pockets/")
    for p in vhl_pdbs:
        res.checked_count += 1
        tag = relpath(p)
        m = first_model(parse_pdb(p))
        chains = list(m.get_chains()) if m is not None else []
        if not chains:
            res.fail(f"{tag}: empty structure")
            continue
        protein_chains = [c for c in chains if len(chain_std_residues(c)) > 0]
        if len(protein_chains) > 1:
            res.fail(f"{tag}: expected single VHL chain, found {len(protein_chains)} protein chains ({[c.id for c in protein_chains]})")
        ch = protein_chains[0] if protein_chains else chains[0]
        aa = chain_std_residues(ch)
        seq = chain_sequence(ch)
        res_map = {int(r.id[1]): r.resname.strip() for r in aa}
        if seq.startswith(ELOB_PREFIX):
            res.fail(f"{tag}: Chain {ch.id} is Elongin B (Q15370, '{seq[:15]}...'), NOT VHL (P40337)!")
        if len(aa) < 120:
            res.fail(f"{tag}: VHL chain length is {len(aa)} aa (expected >= 120 aa spanning VHL pocket 60-213)")
        missing_vhl = [f"{aa_name}{rn}" for rn, aa_name in VHL_POCKET_REQUIRED.items() if res_map.get(rn) != aa_name]
        if missing_vhl:
            res.fail(f"{tag}: missing VHL hydroxyproline pocket residues: {', '.join(missing_vhl)}")
        foreign = _foreign_ligands_across_model(m)
        if foreign:
            res.fail(f"{tag}: retained co-crystallized ligand(s): {', '.join(foreign)}")

    # 2C. XIAP / cIAP1 BIR3 pocket PDB
    iap_pdbs = sorted(glob.glob(os.path.join(BASE_DIR, "04_linkers/e3_pockets/E3_IAP*_pocket.pdb")))
    if not iap_pdbs:
        res.fail("Missing XIAP/cIAP1 pocket PDB in 04_linkers/e3_pockets/")
    for p in iap_pdbs:
        res.checked_count += 1
        tag = relpath(p)
        m = first_model(parse_pdb(p))
        chains = list(m.get_chains()) if m is not None else []
        if not chains:
            res.fail(f"{tag}: empty structure")
            continue
        protein_chains = [c for c in chains if len(chain_std_residues(c)) > 0]
        if len(protein_chains) > 1:
            res.fail(f"{tag}: expected single XIAP/cIAP1 BIR3 chain, found {len(protein_chains)} protein chains")
        ch = protein_chains[0] if protein_chains else chains[0]
        aa = chain_std_residues(ch)
        seq = chain_sequence(ch)
        res_map = {int(r.id[1]): r.resname.strip() for r in aa}
        if seq.startswith(ELOB_PREFIX):
            res.fail(f"{tag}: Chain {ch.id} is Elongin B (from 5T35 Chain B, '{seq[:15]}...'), NOT XIAP/cIAP1 BIR3!")
        if all(res_map.get(rn) == aa_name for rn, aa_name in CRBN_CULT_REQUIRED.items()):
            res.fail(f"{tag}: Chain {ch.id} carries CRBN Tri-Trp/His signature (Q96SW2), NOT XIAP/cIAP1 BIR3!")
        if all(res_map.get(rn) == aa_name for rn, aa_name in VHL_POCKET_REQUIRED.items()):
            res.fail(f"{tag}: Chain {ch.id} carries VHL hydroxyproline pocket signature (P40337), NOT XIAP/cIAP1 BIR3!")
        if vhl_pdbs:
            vm = first_model(parse_pdb(vhl_pdbs[0]))
            vhl_seq = chain_sequence(list(vm.get_chains())[0]) if vm is not None and list(vm.get_chains()) else ""
            if vhl_seq and seq == vhl_seq:
                res.fail(f"{tag}: sequence is 100% identical to {os.path.basename(vhl_pdbs[0])} (mismapped E3 PDB)")
        if not BIR3_STRICT_REGEX.search(seq):
            res.fail(
                f"{tag}: sequence (len={len(seq)}, '{seq[:15]}...') lacks canonical PROSITE/Pfam BIR3 "
                f"Zn-binding signature (G[FYW]..CxxC-x16-H-x6-C)"
            )
        foreign = _foreign_ligands_across_model(m)
        if foreign:
            res.fail(f"{tag}: retained co-crystallized ligand(s): {', '.join(foreign)}")

    # 2D. Benchmark complex pocket identity (Step 03)
    for b_dir in sorted(glob.glob(os.path.join(BASE_DIR, "00_benchmarks/complexes/*"))):
        if not os.path.isdir(b_dir):
            continue
        bname = os.path.basename(b_dir)
        t_pdb = os.path.join(b_dir, "target_pocket.pdb")
        e_pdb = os.path.join(b_dir, "ligase_pocket.pdb")
        if "6BOY" in bname:
            if os.path.exists(t_pdb):
                res.checked_count += 1
                m = first_model(parse_pdb(t_pdb))
                chains = list(m.get_chains()) if m is not None else []
                if not chains:
                    res.fail(f"{relpath(t_pdb)}: empty structure")
                else:
                    ch = chains[0]
                    seq = chain_sequence(ch)
                    if ch.id == "A" or seq.startswith(DDB1_PREFIX):
                        res.fail(f"{relpath(t_pdb)}: extracted 6BOY Chain A (DDB1) instead of BRD4 (Chain C)")
                    foreign = _foreign_ligands_across_model(m)
                    if foreign:
                        res.fail(f"{relpath(t_pdb)}: retained foreign ligand(s): {', '.join(foreign)}")
            if os.path.exists(e_pdb):
                res.checked_count += 1
                m = first_model(parse_pdb(e_pdb))
                chains = list(m.get_chains()) if m is not None else []
                if not chains:
                    res.fail(f"{relpath(e_pdb)}: empty structure")
                else:
                    rmap = {int(r.id[1]): r.resname.strip() for r in chain_std_residues(chains[0])}
                    missing_crbn = [f"{a}{rn}" for rn, a in CRBN_CULT_REQUIRED.items() if rmap.get(rn) != a]
                    if missing_crbn:
                        res.fail(f"{relpath(e_pdb)}: 6BOY CRBN benchmark pocket missing {', '.join(missing_crbn)}")
                    foreign = _foreign_ligands_across_model(m)
                    if foreign:
                        res.fail(f"{relpath(e_pdb)}: retained foreign ligand(s): {', '.join(foreign)}")
        if "5T35" in bname:
            if os.path.exists(e_pdb):
                res.checked_count += 1
                m = first_model(parse_pdb(e_pdb))
                chains = list(m.get_chains()) if m is not None else []
                if not chains:
                    res.fail(f"{relpath(e_pdb)}: empty structure")
                else:
                    ch = chains[0]
                    seq = chain_sequence(ch)
                    rmap = {int(r.id[1]): r.resname.strip() for r in chain_std_residues(ch)}
                    if ch.id == "B" or seq.startswith(ELOB_PREFIX):
                        res.fail(f"{relpath(e_pdb)}: extracted 5T35 Chain B (Elongin B) instead of VHL (Chain D)")
                    else:
                        missing_v = [f"{a}{rn}" for rn, a in VHL_POCKET_REQUIRED.items() if rmap.get(rn) != a]
                        if missing_v:
                            res.fail(f"{relpath(e_pdb)}: 5T35 VHL benchmark pocket missing {', '.join(missing_v)}")
                    foreign = _foreign_ligands_across_model(m)
                    if foreign:
                        res.fail(f"{relpath(e_pdb)}: retained foreign ligand(s): {', '.join(foreign)}")
            if os.path.exists(t_pdb):
                res.checked_count += 1
                m = first_model(parse_pdb(t_pdb))
                if m is None or not list(m.get_chains()):
                    res.fail(f"{relpath(t_pdb)}: empty structure")
                else:
                    foreign = _foreign_ligands_across_model(m)
                    if foreign:
                        res.fail(f"{relpath(t_pdb)}: retained foreign ligand(s): {', '.join(foreign)}")

    # 2E. Ternary complexes (Step 27 & 28b) CRBN Chain B identity
    for folder in ("06_ternary/pdb_complexes", "06_ternary/full_3body_pdb_verified"):
        for p in sorted(glob.glob(os.path.join(BASE_DIR, folder, "*.pdb"))):
            res.checked_count += 1
            tag = relpath(p)
            m = first_model(parse_pdb(p))
            if m is None or "B" not in m:
                res.fail(f"{tag}: missing CRBN Chain B")
                continue
            for err in check_crbn_chain(m["B"], tag, require_zn=True):
                res.fail(err)
            other_foreign = _foreign_ligands_across_model(m, skip_chains={"B", "L"})
            if other_foreign:
                res.fail(f"{tag}: retained foreign ligand(s) on non-PROTAC chain(s): {', '.join(other_foreign)}")

    # 2F. Full-length holocomplex PDBs (Step 31)
    holo_pdbs = sorted(glob.glob(os.path.join(BASE_DIR, "06_ternary/full_length_holocomplex_audit/*.pdb")))
    if not holo_pdbs:
        res.fail("Missing full-length holocomplex PDBs in 06_ternary/full_length_holocomplex_audit/")
    for p in holo_pdbs:
        res.checked_count += 1
        tag = relpath(p)
        model = first_model(parse_pdb(p))
        if model is None:
            res.fail(f"{tag}: empty structure")
            continue

        if "B" not in model:
            res.fail(f"{tag}: missing CRBN Chain B")
        else:
            for err in check_crbn_chain(model["B"], tag, require_zn=True):
                res.fail(err)

        other_foreign = _foreign_ligands_across_model(model, skip_chains={"B", "L"})
        if other_foreign:
            res.fail(f"{tag}: retained foreign ligand(s) on non-PROTAC chain(s): {', '.join(other_foreign)}")

        ddb1_candidates = [
            ch for ch in model if ch.id not in {"A", "B", "L"} and len(chain_std_residues(ch)) > 0
        ]
        # Reject BRD4 BD1 on ANY non-A/B/L chain even if DDB1 is also present!
        non_brd4_candidates = []
        for ch in ddb1_candidates:
            c_seq = chain_sequence(ch)
            if c_seq.startswith(BRD4_BD1_PREFIX):
                res.fail(
                    f"{tag} Chain {ch.id}: sequence starts '{c_seq[:15]}' (127-aa BRD4 BD1 from 6BOY Chain C), "
                    f"NOT DDB1 (6BOY Chain A)!"
                )
            else:
                non_brd4_candidates.append(ch)

        if not ddb1_candidates:
            res.fail(f"{tag}: missing DDB1 adapter chain")
        elif non_brd4_candidates:
            ddb1_ch = max(non_brd4_candidates, key=lambda c: len(chain_std_residues(c)))
            ddb1_aa = chain_std_residues(ddb1_ch)
            ddb1_rnums = [int(r.id[1]) for r in ddb1_aa]
            ddb1_span = (max(ddb1_rnums) - min(ddb1_rnums) + 1) if ddb1_rnums else 0
            # Genuine crystallographic 6BOY Chain A has 808 resolved residues spanning sequence indices 1-1140;
            # reject anything < 750 resolved aa or <= 1000 sequence span, and warn if crystal loops need completion.
            if ddb1_span <= 1000 or len(ddb1_aa) < 750:
                res.fail(
                    f"{tag} Chain {ddb1_ch.id}: DDB1 chain has {len(ddb1_aa)} resolved aa "
                    f"(sequence span {ddb1_span} aa; requires >1,000 aa span and >=750 resolved aa)"
                )
            elif len(ddb1_aa) <= 1000:
                res.warn(
                    f"{tag} Chain {ddb1_ch.id}: crystallographic DDB1 (span {min(ddb1_rnums)}-{max(ddb1_rnums)} = "
                    f"{ddb1_span} aa) has {len(ddb1_aa)} resolved residues (missing crystal loops; rebuild with PDBFixer/AF before MD)"
                )

        if "PathA" in os.path.basename(p) and "A" in model:
            seq_a = chain_sequence(model["A"])
            q_runs = [len(m.group(0)) for m in re.finditer(r"Q+", seq_a)]
            max_q = max(q_runs) if q_runs else 0
            if max_q < 40:
                res.fail(
                    f"{tag} Chain A: PathA holocomplex max contiguous polyQ = {max_q}Q "
                    f"(uses WT 22Q/23Q coordinates instead of 45Q construct!)"
                )

    return res


# =============================================================================
# GATE 3 — TERNARY STERIC CLASHES & BINDING POSE GEOMETRY
# =============================================================================
def extract_chain_heavy_coords(chain: Any, exclude_zn: bool = True) -> np.ndarray:
    pts: list[np.ndarray] = []
    for r in chain:
        rname = r.resname.strip()
        if rname in {"HOH", "WAT"}:
            continue
        if exclude_zn and rname == "ZN":
            continue
        if rname in FORBIDDEN_COCRYSTAL_LIGANDS:
            continue
        for a in r:
            if atom_element_symbol(a) != "H":
                pts.append(np.asarray(a.coord, dtype=np.float64))
    return np.asarray(pts, dtype=np.float64) if pts else np.empty((0, 3), dtype=np.float64)


def extract_chain_polar_coords(chain: Any, resnums: set[int] | None = None) -> np.ndarray:
    pts: list[np.ndarray] = []
    for r in chain:
        if r.resname.strip() in {"HOH", "WAT", "ZN"}:
            continue
        if resnums is not None and (r.id[0] != " " or int(r.id[1]) not in resnums):
            continue
        for a in r:
            if atom_element_symbol(a) in {"N", "O"}:
                pts.append(np.asarray(a.coord, dtype=np.float64))
    return np.asarray(pts, dtype=np.float64) if pts else np.empty((0, 3), dtype=np.float64)


def pairwise_min_and_clashes(pts1: np.ndarray, pts2: np.ndarray) -> tuple[float, int, int]:
    """Memory-safe blockwise pairwise Euclidean distance computation."""
    if len(pts1) == 0 or len(pts2) == 0:
        return float("inf"), 0, 0
    min_d = float("inf")
    c15 = 0
    c20 = 0
    block = 512
    for i in range(0, len(pts1), block):
        sub = pts1[i : i + block]
        diff = sub[:, None, :] - pts2[None, :, :]
        d2 = np.sum(diff * diff, axis=2)
        dmin = float(np.sqrt(np.min(d2)))
        if dmin < min_d:
            min_d = dmin
        c15 += int(np.sum(d2 < 1.5 * 1.5))
        c20 += int(np.sum(d2 < 2.0 * 2.0))
    return min_d, c15, c20


def find_glutarimide_and_warhead_atoms(
    chain_l: Any,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Identify exact glutarimide ring atoms (and its N/O atoms) and distal warhead-end atoms on Chain L.

    Builds the heavy-atom covalent adjacency graph directly from 3D coordinates (0.9-1.85 A),
    so it does not rely on PDB CONECT records and cannot be fooled by backwards-inserted PROTACs.
    Returns (glut_heavy_coords, glut_polar_coords, warhead_end_coords).
    """
    atoms: list[Any] = []
    for r in chain_l:
        if r.resname.strip() in {"HOH", "WAT", "ZN"}:
            continue
        for a in r:
            if atom_element_symbol(a) != "H":
                atoms.append(a)
    n = len(atoms)
    if n == 0:
        empty = np.empty((0, 3), dtype=np.float64)
        return empty, empty, empty

    coords = np.asarray([a.coord for a in atoms], dtype=np.float64)
    elems = [atom_element_symbol(a) for a in atoms]
    adj: list[list[int]] = [[] for _ in range(n)]
    for i in range(n):
        for j in range(i + 1, n):
            d = float(np.linalg.norm(coords[i] - coords[j]))
            if 0.90 <= d <= 1.85:
                adj[i].append(j)
                adj[j].append(i)

    glut_indices: set[int] = set()
    glut_n_idx: int | None = None
    for n_idx in range(n):
        if elems[n_idx] != "N":
            continue
        c_nbrs = [u for u in adj[n_idx] if elems[u] == "C"]
        if len(c_nbrs) < 2:
            continue
        carb_c: list[tuple[int, int]] = []
        for c in c_nbrs:
            o_nbrs = [
                o for o in adj[c]
                if elems[o] == "O" and float(np.linalg.norm(coords[c] - coords[o])) < 1.42
            ]
            if o_nbrs:
                carb_c.append((c, o_nbrs[0]))
        if len(carb_c) < 2:
            continue
        for a_i in range(len(carb_c)):
            for b_i in range(a_i + 1, len(carb_c)):
                c1, o1 = carb_c[a_i]
                c2, o2 = carb_c[b_i]
                for x1 in adj[c1]:
                    if x1 == n_idx or elems[x1] != "C":
                        continue
                    for x2 in adj[x1]:
                        if x2 in (c1, n_idx) or elems[x2] != "C":
                            continue
                        for x3 in adj[x2]:
                            if x3 in (x1, c1, n_idx) or elems[x3] != "C":
                                continue
                            if c2 in adj[x3]:
                                glut_indices.update([n_idx, c1, c2, o1, o2, x1, x2, x3])
                                if glut_n_idx is None:
                                    glut_n_idx = n_idx

    if not glut_indices or glut_n_idx is None:
        empty = np.empty((0, 3), dtype=np.float64)
        return empty, empty, coords

    g_sorted = sorted(glut_indices)
    glut_heavy = coords[g_sorted]
    g_polar_idx = [i for i in g_sorted if elems[i] in {"N", "O"}]
    glut_polar = coords[g_polar_idx] if g_polar_idx else np.empty((0, 3), dtype=np.float64)

    # BFS shortest-path graph distance from glutarimide imide N isolates the distal warhead end
    # (IMiD head lies at graph distance <= 7; distal warhead sits at >= max(9, max_d - 8)).
    dist_g = [-1] * n
    dist_g[glut_n_idx] = 0
    q: deque[int] = deque([glut_n_idx])
    while q:
        u = q.popleft()
        for v in adj[u]:
            if dist_g[v] == -1:
                dist_g[v] = dist_g[u] + 1
                q.append(v)
    reachable = [d for d in dist_g if d >= 0]
    max_d = max(reachable) if reachable else 0
    cutoff = max(9, max_d - 8)
    warhead_idx = [i for i in range(n) if dist_g[i] >= cutoff]
    if not warhead_idx:
        warhead_idx = [i for i in range(n) if i not in glut_indices]
    warhead_pts = coords[warhead_idx] if warhead_idx else coords
    return glut_heavy, glut_polar, warhead_pts


def run_gate3_ternary_sterics_and_pose() -> GateResult:
    res = GateResult("GATE_3", "Ternary Steric Clashes & Binding Pose Engagement")
    ternary_dirs = [
        "06_ternary/pdb_complexes",
        "06_ternary/full_3body_pdb_verified",
        "06_ternary/full_length_holocomplex_audit",
    ]
    pdbs: list[str] = []
    for d in ternary_dirs:
        pdbs.extend(sorted(glob.glob(os.path.join(BASE_DIR, d, "*.pdb"))))

    if not pdbs:
        res.fail("No ternary or holocomplex PDBs found to audit.")
        return res

    pocket_lining_by_pathway: dict[str, set[int]] = {}
    pjson = os.path.join(BASE_DIR, "02_structures/pockets/pocket_coordinates.json")
    if os.path.exists(pjson):
        try:
            with open(pjson, "r", encoding="utf-8") as fh:
                for p in json.load(fh):
                    nums = {int(m) for m in re.findall(r"\d+", str(p.get("Lining_Residues", "")))}
                    cname = str(p.get("Construct", ""))
                    if "ATXN2_Nterm_45Q" in cname:
                        pocket_lining_by_pathway["PathA"] = nums
                    elif "ATXN2_LSm" in cname:
                        pocket_lining_by_pathway["PathB"] = nums
        except Exception:
            pass

    for pdb_path in pdbs:
        res.checked_count += 1
        tag = relpath(pdb_path)
        fname = os.path.basename(pdb_path)
        fname_lo = fname.lower()
        is_dead_ctrl = ("dead" in fname_lo) or ("nme" in fname_lo)
        is_poi_ctrl = ("ctrl" in fname_lo) or ("wt22q" in fname_lo) or ("atxn2l" in fname_lo)

        model = first_model(parse_pdb(pdb_path))
        if model is None:
            res.fail(f"{tag}: empty PDB structure (0 models)")
            continue

        chain_coords: dict[str, np.ndarray] = {}
        for ch in model:
            pts = extract_chain_heavy_coords(ch, exclude_zn=True)
            if len(pts) > 0:
                chain_coords[ch.id] = pts

        # 3A. Heavy-atom inter-chain clash gate (< 1.5 A MUST be 0)
        cids = sorted(chain_coords.keys())
        for i in range(len(cids)):
            for j in range(i + 1, len(cids)):
                c1, c2 = cids[i], cids[j]
                min_d, n15, n20 = pairwise_min_and_clashes(chain_coords[c1], chain_coords[c2])
                if n15 > 0:
                    res.fail(
                        f"{tag}: {c1}<->{c2} severe steric clashes: {n15} pairs < 1.5 A "
                        f"({n20} pairs < 2.0 A, min={min_d:.3f} A)"
                    )
                elif n20 > 0:
                    res.warn(
                        f"{tag}: {c1}<->{c2} moderate steric contacts: {n20} pairs < 2.0 A (min={min_d:.3f} A)"
                    )

        # 3B. Glutarimide ring specific engagement with CRBN Tri-Trp cage & His378/Trp380
        if "L" not in model or "L" not in chain_coords:
            res.fail(f"{tag}: missing PROTAC ligand Chain L")
            continue
        if "B" not in model:
            res.fail(f"{tag}: missing E3 ligase Chain B")
            continue

        glut_pts, glut_polar, warhead_pts = find_glutarimide_and_warhead_atoms(model["L"])

        trp_pts_list: list[np.ndarray] = []
        hb_pts_list: list[np.ndarray] = []
        for r in chain_std_residues(model["B"]):
            rnum = int(r.id[1])
            rname = r.resname.strip()
            if (rnum, rname) in {(380, "TRP"), (386, "TRP"), (400, "TRP")}:
                for a in r:
                    if atom_element_symbol(a) != "H":
                        trp_pts_list.append(np.asarray(a.coord, dtype=np.float64))
            if (rnum, rname) in {(378, "HIS"), (380, "TRP")}:
                for a in r:
                    if atom_element_symbol(a) in {"N", "O"}:
                        hb_pts_list.append(np.asarray(a.coord, dtype=np.float64))

        if not trp_pts_list:
            res.fail(f"{tag}: CRBN Tri-Trp cage (TRP380/386/400) missing in Chain B — cannot validate glutarimide pose")
        elif not is_dead_ctrl:
            if len(glut_pts) == 0:
                res.fail(f"{tag}: unable to identify 2,6-piperidinedione glutarimide ring on Chain L")
            else:
                trp_pts = np.asarray(trp_pts_list, dtype=np.float64)
                min_trp, _, _ = pairwise_min_and_clashes(glut_pts, trp_pts)
                if min_trp > 4.0:
                    res.fail(
                        f"{tag}: PROTAC glutarimide ring is {min_trp:.2f} A from CRBN Tri-Trp cage "
                        f"(must be <= 4.0 A; glutarimide not seated in pocket)"
                    )
                if hb_pts_list and len(glut_polar) > 0:
                    hb_pts = np.asarray(hb_pts_list, dtype=np.float64)
                    min_hb, _, _ = pairwise_min_and_clashes(glut_polar, hb_pts)
                    if min_hb > 3.5:
                        res.fail(
                            f"{tag}: PROTAC glutarimide N/O is {min_hb:.2f} A from CRBN His378/Trp380 polar atoms "
                            f"(must be <= 3.5 A H-bond distance)"
                        )

        # 3C. Distal warhead-end engagement with target pocket on Chain A (for active leads)
        if (not is_poi_ctrl) and (not is_dead_ctrl) and "A" in model:
            is_path_a = ("45Q" in fname) or ("PathA" in fname)
            if is_path_a:
                target_res_range = pocket_lining_by_pathway.get("PathA") or set(range(140, 236))
            else:
                target_res_range = pocket_lining_by_pathway.get("PathB") or set(range(254, 476))

            pocket_pts_list: list[np.ndarray] = []
            for r in chain_std_residues(model["A"]):
                if int(r.id[1]) in target_res_range:
                    for a in r:
                        if atom_element_symbol(a) != "H":
                            pocket_pts_list.append(np.asarray(a.coord, dtype=np.float64))
            if pocket_pts_list:
                pocket_pts = np.asarray(pocket_pts_list, dtype=np.float64)
                min_w, _, _ = pairwise_min_and_clashes(warhead_pts, pocket_pts)
                if min_w > 4.5:
                    res.fail(
                        f"{tag}: PROTAC warhead-end atoms are {min_w:.2f} A from target pocket lining residues (must be <= 4.5 A)"
                    )

    return res


# =============================================================================
# GATE 4 — ANTI-PROXY STATISTICAL & PHYSICALITY GATE (CSVs)
# =============================================================================
def run_gate4_anti_proxy_statistics() -> GateResult:
    res = GateResult("GATE_4", "Anti-Proxy Statistical & Physicality Audit (CSVs)")

    # 4A. DL score & DC50 ceiling saturation (>25% identical floating-point values)
    dl_csv = os.path.join(BASE_DIR, "05_dl_scoring/tables/ensemble_dl_predictions.csv")
    if os.path.exists(dl_csv):
        res.checked_count += 1
        df_dl = pd.read_csv(dl_csv)
        check_cols = [
            c for c in df_dl.columns
            if (c.endswith("_Score") or c.endswith("_Prob") or "DC50" in c or "Dmax" in c)
            and c != "CNS_Degrader_Score"
        ]
        for col in check_cols:
            vals = df_dl[col].dropna()
            if len(vals) < 10:
                continue
            vc = vals.value_counts()
            top_val, top_cnt = vc.index[0], int(vc.iloc[0])
            frac = top_cnt / len(vals)
            if frac > 0.25:
                res.fail(
                    f"{relpath(dl_csv)} [{col}]: ceiling/mode saturation — {top_cnt}/{len(vals)} "
                    f"({frac * 100:.1f}% > 25%) rows share identical value {top_val}"
                )
    else:
        res.fail(f"Missing DL predictions table: {relpath(dl_csv)}")

    top5_csv = os.path.join(BASE_DIR, "05_dl_scoring/tables/step25_top5_final_protac_leads.csv")
    if os.path.exists(top5_csv):
        res.checked_count += 1
        df_t5 = pd.read_csv(top5_csv)
        t5_cols = [
            c for c in df_t5.columns
            if (c.endswith("_Score") or c.endswith("_Prob") or "Pdeg" in c or "DC50" in c or "Dmax" in c)
            and c not in {"CNS_Degrader_Score", "SAS_Score"}
        ]
        for col in t5_cols:
            if len(df_t5) >= 3 and df_t5[col].nunique(dropna=True) == 1:
                res.fail(
                    f"{relpath(top5_csv)} [{col}]: all {len(df_t5)} final leads have identical value "
                    f"{df_t5[col].iloc[0]} (saturated proxy)"
                )

    s26_csv = os.path.join(BASE_DIR, "05_dl_scoring/tables/step26_ablation_control_verification.csv")
    if os.path.exists(s26_csv):
        res.checked_count += 1
        df26 = pd.read_csv(s26_csv)
        for col in [c for c in df26.columns if "Pdeg" in c or c.endswith("_Score") or c.endswith("_Prob")]:
            vals = df26[col].dropna()
            if len(vals) >= 10:
                vc = vals.value_counts()
                top_val, top_cnt = vc.index[0], int(vc.iloc[0])
                frac = top_cnt / len(vals)
                if frac > 0.25:
                    res.fail(
                        f"{relpath(s26_csv)} [{col}]: ablation table saturation — {top_cnt}/{len(vals)} "
                        f"({frac * 100:.1f}% > 25%) rows share identical value {top_val}"
                    )

    # 4B. Surrogate BBBP & Docking correlation (|r| > 0.99) & constant off-target delta (sigma < 1e-4)
    s16_csv = os.path.join(BASE_DIR, "03_warheads/tables/step16_filtered_warheads.csv")
    if os.path.exists(s16_csv):
        res.checked_count += 1
        df16 = pd.read_csv(s16_csv)
        req16 = {"DeepChem_BBBP_Prob", "CNS_MPO_Score", "TPSA", "HBD", "Tox_PAINS_Alerts"}
        if req16.issubset(df16.columns) and len(df16) >= 10:
            y16 = df16["DeepChem_BBBP_Prob"].to_numpy(dtype=np.float64)
            mpo16 = df16["CNS_MPO_Score"].to_numpy(dtype=np.float64)
            tpsa16 = df16["TPSA"].to_numpy(dtype=np.float64)
            hbd16 = df16["HBD"].to_numpy(dtype=np.float64)
            al16 = df16["Tox_PAINS_Alerts"].to_numpy(dtype=np.float64)
            logit_proxy = (
                1.65 * (mpo16 - 3.1)
                - 0.025 * np.maximum(0.0, tpsa16 - 75.0)
                - 0.35 * np.maximum(0.0, hbd16 - 2.0)
                - 2.2 * (al16 > 0)
            )
            sig_proxy = 1.0 / (1.0 + np.exp(-logit_proxy))
            if np.std(y16) > 0 and np.std(sig_proxy) > 0:
                r16 = float(np.corrcoef(y16, sig_proxy)[0, 1])
                if abs(r16) > 0.99:
                    res.fail(
                        f"{relpath(s16_csv)}: DeepChem_BBBP_Prob correlates r={r16:.6f} (>0.99) with "
                        f"hand-coded CNS-MPO/TPSA/HBD sigmoid proxy (not a trained MoleculeNet BBBP model)"
                    )

    for rel_csv in (
        "03_warheads/tables/step17_warhead_docking_scores.csv",
        "03_warheads/tables/step18_all_warhead_selectivity_audit.csv",
    ):
        fpath = os.path.join(BASE_DIR, rel_csv)
        if not os.path.exists(fpath):
            res.fail(f"Missing docking table: {rel_csv}")
            continue
        res.checked_count += 1
        df = pd.read_csv(fpath)
        groups = list(df.groupby("Pathway")) if "Pathway" in df.columns else [("ALL", df)]
        aff_cols = [c for c in df.columns if ("dG_Primary" in c or "Vina_Affinity" in c)]
        cnn_cols = [c for c in df.columns if "CNN" in c]
        for gname, gdf in groups:
            if len(gdf) >= 5:
                for ac in aff_cols:
                    for cc in cnn_cols:
                        x = gdf[ac].to_numpy(dtype=np.float64)
                        y = gdf[cc].to_numpy(dtype=np.float64)
                        if np.std(x) > 0 and np.std(y) > 0:
                            r_val = float(np.corrcoef(x, y)[0, 1])
                            if abs(r_val) > 0.99:
                                res.fail(
                                    f"{rel_csv} [{gname}]: |r({ac}, {cc})| = {abs(r_val):.6f} > 0.99 "
                                    f"(r={r_val:.6f}; deterministic formula, not independent 3D CNN scoring)"
                                )
            if {"dG_OffTarget_1_kcal", "dG_OffTarget_2_kcal"}.issubset(gdf.columns) and len(gdf) >= 5:
                delta = (gdf["dG_OffTarget_1_kcal"] - gdf["dG_OffTarget_2_kcal"]).to_numpy(dtype=np.float64)
                sigma = float(np.std(delta))
                if sigma < 1e-4:
                    res.fail(
                        f"{rel_csv} [{gname}]: constant off-target delta (dG_Off1 - dG_Off2 = "
                        f"{np.mean(delta):.4f}, std={sigma:.2e} < 1e-4)"
                    )

    # 4C. Distinct pocket volumes (fail if distinct constructs match within 0.1 A^3)
    p_csv = os.path.join(BASE_DIR, "02_structures/tables/step13_detected_pockets.csv")
    if os.path.exists(p_csv):
        res.checked_count += 1
        df_p = pd.read_csv(p_csv)
        if {"Construct", "Volume_A3"}.issubset(df_p.columns) and len(df_p) >= 2:
            rows = list(df_p[["Construct", "Volume_A3"]].itertuples(index=False))
            dup_pairs: list[str] = []
            for i in range(len(rows)):
                for j in range(i + 1, len(rows)):
                    if rows[i][0] != rows[j][0] and abs(float(rows[i][1]) - float(rows[j][1])) <= 0.1:
                        dup_pairs.append(f"{rows[i][0]}=={rows[j][0]} ({rows[i][1]} A^3)")
            if dup_pairs:
                res.fail(f"{relpath(p_csv)}: identical pocket volumes across distinct constructs: {'; '.join(dup_pairs)}")
    else:
        res.fail(f"Missing pocket table: {relpath(p_csv)}")

    p_json = os.path.join(BASE_DIR, "02_structures/pockets/pocket_coordinates.json")
    if os.path.exists(p_json):
        res.checked_count += 1
        with open(p_json, "r", encoding="utf-8") as fh:
            plist = json.load(fh)
        vols = [(str(p.get("Construct")), float(p.get("Volume_A3", float("nan")))) for p in plist]
        dup_j = [
            f"{vols[i][0]}=={vols[j][0]} ({vols[i][1]})"
            for i in range(len(vols))
            for j in range(i + 1, len(vols))
            if vols[i][0] != vols[j][0] and abs(vols[i][1] - vols[j][1]) <= 0.1
        ]
        if dup_j:
            res.fail(f"{relpath(p_json)}: identical pocket volumes across distinct constructs: {'; '.join(dup_j)}")

    # 4D. MD trajectory RMSD reference-frame sanity (Step 11)
    md11_csv = os.path.join(BASE_DIR, "02_structures/tables/step11_md_trajectory_metrics.csv")
    if os.path.exists(md11_csv):
        res.checked_count += 1
        df11 = pd.read_csv(md11_csv)
        if {"Construct", "Time_ns", "Backbone_RMSD_A"}.issubset(df11.columns):
            has_doc_ref = False
            if "RMSD_Reference_Frame" in df11.columns:
                ref_vals = df11["RMSD_Reference_Frame"].dropna().astype(str).str.strip()
                non_trivial = [
                    v for v in ref_vals
                    if v and v.lower() not in {"nan", "none", "initial", "t=0", "frame_0", "0"}
                ]
                has_doc_ref = len(non_trivial) == len(df11) and len(df11) > 0
            for cname, g in df11.groupby("Construct"):
                g_sorted = g.sort_values("Time_ns")
                early = g_sorted[g_sorted["Time_ns"] <= 0.5]
                if early.empty:
                    early = g_sorted.head(1)
                rmsd_init = float(early["Backbone_RMSD_A"].iloc[0])
                n_tail = max(1, int(math.ceil(0.2 * len(g_sorted))))
                rmsd_final = float(g_sorted["Backbone_RMSD_A"].tail(n_tail).mean())
                if rmsd_final > 0 and rmsd_init > 2.0 * rmsd_final and not has_doc_ref:
                    res.fail(
                        f"{relpath(md11_csv)} [{cname}]: initial RMSD at t={early['Time_ns'].iloc[0]} ns "
                        f"({rmsd_init:.3f} A) is {rmsd_init / rmsd_final:.1f}x higher than final equilibrated mean "
                        f"({rmsd_final:.3f} A) without documented non-initial reference-frame justification"
                    )
    else:
        res.fail(f"Missing Step 11 MD table: {relpath(md11_csv)}")

    # 4E. Step 27 identical BSA / dG_PPI across distinct active complexes
    s27_csv = os.path.join(BASE_DIR, "06_ternary/tables/step27_ternary_complex_metrics.csv")
    if os.path.exists(s27_csv):
        res.checked_count += 1
        df27 = pd.read_csv(s27_csv)
        act27 = df27[df27["Is_Control"].astype(str).str.lower().isin(["false", "0"])] if "Is_Control" in df27.columns else df27
        for pway, g in act27.groupby("Pathway"):
            if len(g) >= 2:
                for col in ("Protein_Protein_BSA_A2", "Total_Ternary_BSA_A2", "dG_PPI_kcal_mol"):
                    if col in g.columns and g[col].nunique() == 1:
                        res.fail(
                            f"{relpath(s27_csv)} [{pway}]: all {len(g)} distinct active PROTACs share identical "
                            f"{col} = {g[col].iloc[0]}"
                        )

    # 4F. Step 28 identical hardcoded E2 site coordinates across distinct complexes
    s28_csv = os.path.join(BASE_DIR, "06_ternary/tables/step28_ubiquitination_geometry_audit.csv")
    if os.path.exists(s28_csv):
        res.checked_count += 1
        df28 = pd.read_csv(s28_csv)
        if {"Complex_ID", "Pathway", "E2_Site_X", "E2_Site_Y", "E2_Site_Z"}.issubset(df28.columns):
            for pway, g in df28.groupby("Pathway"):
                per_complex = g.groupby("Complex_ID")[["E2_Site_X", "E2_Site_Y", "E2_Site_Z"]].first()
                if len(per_complex) >= 2:
                    unique_sites = per_complex.drop_duplicates()
                    if len(unique_sites) == 1:
                        coords = tuple(unique_sites.iloc[0].tolist())
                        res.fail(
                            f"{relpath(s28_csv)} [{pway}]: all {len(per_complex)} distinct complexes share "
                            f"identical E2_Site coordinates {coords} (no CRL4-CRBN-E2 structural alignment)"
                        )

    # 4G. Step 29 MD provenance check (non-empty trajectory/log files must accompany MD CSV)
    s29_csv = os.path.join(BASE_DIR, "06_ternary/tables/step29_ternary_md_50ns_metrics.csv")
    if os.path.exists(s29_csv):
        res.checked_count += 1
        traj_files: list[str] = []
        for ext in ("*.dcd", "*.xtc", "*.trr", "*.nc", "*_md_state*.log", "*_md_state*.csv"):
            for fp in glob.glob(os.path.join(BASE_DIR, "06_ternary", "**", ext), recursive=True):
                if os.path.getsize(fp) > 1024:
                    traj_files.append(fp)
        if not traj_files:
            res.fail(
                f"{relpath(s29_csv)}: 50 ns MD metrics CSV exists with ZERO non-empty (>1 KB) OpenMM trajectory/state-log "
                f"artifacts (.dcd/.xtc/.log) anywhere under 06_ternary/ (synthetic trajectory)"
            )

    # 4H. Step 28b & Step 31 steric audit tables
    s28b_csv = os.path.join(BASE_DIR, "06_ternary/tables/step28b_3body_steric_space_audit.csv")
    if os.path.exists(s28b_csv):
        res.checked_count += 1
        df28b = pd.read_csv(s28b_csv)
        if "Steric_Clash_Free" in df28b.columns:
            bad_clash = df28b[~df28b["Steric_Clash_Free"].astype(str).str.lower().isin(["true", "1"])]
            if len(bad_clash) > 0:
                res.fail(
                    f"{relpath(s28b_csv)}: {len(bad_clash)}/{len(df28b)} 'verified' 3-body PDBs fail "
                    f"Steric_Clash_Free ({', '.join(bad_clash['Structure_Label'].astype(str).tolist())})"
                )
        if "E3Head_to_CRBN_Core_Dist_A" in df28b.columns:
            detached = df28b[df28b["E3Head_to_CRBN_Core_Dist_A"].astype(float) > 10.0]
            if len(detached) > 0:
                res.fail(
                    f"{relpath(s28b_csv)}: {len(detached)}/{len(df28b)} 3-body PDBs detach E3 head > 10 A "
                    f"from CRBN core (max={detached['E3Head_to_CRBN_Core_Dist_A'].max():.2f} A)"
                )

    s31_csv = os.path.join(BASE_DIR, "06_ternary/tables/step31_fulllength_holocomplex_steric_audit.csv")
    if os.path.exists(s31_csv):
        res.checked_count += 1
        df31 = pd.read_csv(s31_csv)
        has_strat = any("plddt" in c.lower() or "structured" in c.lower() or "idr" in c.lower() for c in df31.columns)
        if "Clash_Free_Rotational_Cone_Pct" in df31.columns and len(df31) > 0:
            if float(df31["Clash_Free_Rotational_Cone_Pct"].max()) == 0.0 and not has_strat:
                res.fail(
                    f"{relpath(s31_csv)}: all {len(df31)} rows report 0.0% clash-free cones with zero "
                    f"structured (pLDDT>=70) vs. dynamic IDR (pLDDT<50) stratification"
                )

    return res


# =============================================================================
# GATE 5 — MEDICINAL CHEMISTRY, SDF CONFORMERS & DEAD-PROTAC CONTROLS
# =============================================================================
def run_gate5_medicinal_chemistry() -> GateResult:
    res = GateResult("GATE_5", "Medicinal Chemistry, SDF Conformers & Negative-Control Audit")

    # Carboxylic ester ([#6][CX3](=O)O[#6]) excludes metabolically stable carbamates ([#7][CX3](=O)O[#6])!
    ester_smarts = Chem.MolFromSmarts("[#6][CX3](=O)O[#6]")
    carbonate_smarts = Chem.MolFromSmarts("[#8][CX3](=O)O[#6]")
    acyclic_imide_smarts = Chem.MolFromSmarts("[CX3;!R](=O)[NX3H1;!R][CX3;!R](=O)")
    michael_smarts_list = [
        ("Enone/Acrylate Michael Acceptor", Chem.MolFromSmarts("[C;!a]=[C;!a]-[CX3](=O)[#6,#7,#8,S]")),
        ("Ynone Michael Acceptor", Chem.MolFromSmarts("[C;!a]#[C;!a]-[CX3]=O")),
        ("Aldehyde Electrophile", Chem.MolFromSmarts("[CX3H1](=O)[#6]")),
        ("Sulfonyl Halide", Chem.MolFromSmarts("[SX4](=O)(=O)[F,Cl]")),
    ]
    pains_params = FilterCatalog.FilterCatalogParams()
    pains_params.AddCatalog(FilterCatalog.FilterCatalogParams.FilterCatalogs.PAINS)
    pains_catalog = FilterCatalog.FilterCatalog(pains_params)

    # 5A. Audit Final Top-5 PROTAC Leads
    top5_csv = os.path.join(BASE_DIR, "05_dl_scoring/tables/step25_top5_final_protac_leads.csv")
    if not os.path.exists(top5_csv):
        res.fail(f"Missing final leads table: {relpath(top5_csv)}")
    else:
        df_top5 = pd.read_csv(top5_csv)
        smi_col = "PROTAC_SMILES" if "PROTAC_SMILES" in df_top5.columns else "SMILES"
        for _, row in df_top5.iterrows():
            res.checked_count += 1
            pid = str(row.get("PROTAC_ID", row.get("Lead_Rank", "UNKNOWN")))
            smi = str(row[smi_col])
            mol = Chem.MolFromSmiles(smi)
            if mol is None:
                res.fail(f"{relpath(top5_csv)} [{pid}]: invalid SMILES '{smi}'")
                continue

            clogp = round(float(Crippen.MolLogP(mol)), 2)
            tpsa = round(float(rdMolDescriptors.CalcTPSA(mol)), 2)

            if ester_smarts is not None and mol.HasSubstructMatch(ester_smarts):
                res.fail(f"{relpath(top5_csv)} [{pid}]: contains metabolically labile carboxylic ester ([#6][CX3](=O)O[#6])")
            if carbonate_smarts is not None and mol.HasSubstructMatch(carbonate_smarts):
                res.fail(f"{relpath(top5_csv)} [{pid}]: contains labile carbonate linkage ([#8][CX3](=O)O[#6])")
            if acyclic_imide_smarts is not None and mol.HasSubstructMatch(acyclic_imide_smarts):
                res.fail(f"{relpath(top5_csv)} [{pid}]: contains hydrolytically unstable acyclic imide")
            if pains_catalog.HasMatch(mol):
                res.fail(f"{relpath(top5_csv)} [{pid}]: triggers RDKit PAINS structural alert")
            for m_name, m_pat in michael_smarts_list:
                if m_pat is not None and mol.HasSubstructMatch(m_pat):
                    res.fail(f"{relpath(top5_csv)} [{pid}]: triggers reactive electrophile alert ({m_name})")
            if clogp > 6.5:
                res.fail(f"{relpath(top5_csv)} [{pid}]: extreme CNS lipophilicity cLogP={clogp:.2f} > 6.5")
            if tpsa > 160.0:
                res.fail(f"{relpath(top5_csv)} [{pid}]: excessive CNS polarity TPSA={tpsa:.2f} A^2 > 160.0")

    # 5B. Audit Raw Combinatorial Grid (Step 20) & Clean Candidate Pool (Step 21)
    raw20_csv = os.path.join(BASE_DIR, "04_linkers/tables/step20_generated_protacs_raw.csv")
    if os.path.exists(raw20_csv):
        res.checked_count += 1
        df_r20 = pd.read_csv(raw20_csv)
        bad_raw = sum(1 for s in df_r20["PROTAC_SMILES"] if Chem.MolFromSmiles(str(s)) is None)
        if bad_raw > 0:
            res.fail(f"{relpath(raw20_csv)}: {bad_raw}/{len(df_r20)} raw combinatorial PROTAC SMILES fail RDKit sanitization")

    clean_csv = os.path.join(BASE_DIR, "04_linkers/tables/step21_protac_candidates_clean.csv")
    active_smiles_map: dict[str, str] = {}
    if os.path.exists(clean_csv):
        res.checked_count += 1
        df_c = pd.read_csv(clean_csv)
        if "Pathway" in df_c.columns:
            pway_counts = df_c["Pathway"].value_counts().to_dict()
            for req_p in ("Pathway_A", "Pathway_B"):
                if pway_counts.get(req_p, 0) == 0:
                    res.fail(f"{relpath(clean_csv)}: 0 surviving candidates for {req_p} (dual-pathway gate failure)")
        n_est = n_carb = n_imide = n_pains = n_elec = n_hi_logp = n_hi_tpsa = 0
        for _, row in df_c.iterrows():
            pid = str(row["PROTAC_ID"])
            smi = str(row["PROTAC_SMILES"])
            active_smiles_map[pid] = smi
            mol = Chem.MolFromSmiles(smi)
            if mol is None:
                res.fail(f"{relpath(clean_csv)} [{pid}]: invalid SMILES")
                continue
            if ester_smarts is not None and mol.HasSubstructMatch(ester_smarts):
                n_est += 1
            if carbonate_smarts is not None and mol.HasSubstructMatch(carbonate_smarts):
                n_carb += 1
            if acyclic_imide_smarts is not None and mol.HasSubstructMatch(acyclic_imide_smarts):
                n_imide += 1
            if pains_catalog.HasMatch(mol):
                n_pains += 1
            if any(m_pat is not None and mol.HasSubstructMatch(m_pat) for _, m_pat in michael_smarts_list):
                n_elec += 1
            if round(float(Crippen.MolLogP(mol)), 2) > 6.5:
                n_hi_logp += 1
            if round(float(rdMolDescriptors.CalcTPSA(mol)), 2) > 160.0:
                n_hi_tpsa += 1
        if n_est > 0:
            res.fail(f"{relpath(clean_csv)}: {n_est}/{len(df_c)} clean candidates contain labile carboxylic ester linkages")
        if n_carb > 0:
            res.fail(f"{relpath(clean_csv)}: {n_carb}/{len(df_c)} clean candidates contain labile carbonate linkages")
        if n_imide > 0:
            res.fail(f"{relpath(clean_csv)}: {n_imide}/{len(df_c)} clean candidates contain hydrolytically unstable acyclic imides")
        if n_pains > 0:
            res.fail(f"{relpath(clean_csv)}: {n_pains}/{len(df_c)} clean candidates trigger PAINS alerts")
        if n_elec > 0:
            res.fail(f"{relpath(clean_csv)}: {n_elec}/{len(df_c)} clean candidates trigger reactive electrophile alerts")
        if n_hi_logp > 0:
            res.warn(f"{relpath(clean_csv)}: {n_hi_logp}/{len(df_c)} clean candidates have cLogP > 6.5 (rounded to 2 dp)")
        if n_hi_tpsa > 0:
            res.warn(f"{relpath(clean_csv)}: {n_hi_tpsa}/{len(df_c)} clean candidates have TPSA > 160 A^2")

    # 5C. Verify Dead-PROTAC Negative Control chemical edit invariants (recomputed directly from SMILES!)
    dead_csv = os.path.join(BASE_DIR, "04_linkers/tables/step22_dead_protac_negative_controls.csv")
    if os.path.exists(dead_csv):
        res.checked_count += 1
        df_d = pd.read_csv(dead_csv)
        for _, row in df_d.iterrows():
            did = str(row["Dead_PROTAC_ID"])
            parent_id = str(row.get("Parent_PROTAC_ID", ""))
            e3_id = str(row["E3_ID"])
            dead_mol = Chem.MolFromSmiles(str(row["Dead_PROTAC_SMILES"]))
            if dead_mol is None:
                res.fail(f"{relpath(dead_csv)} [{did}]: invalid Dead-PROTAC SMILES")
                continue
            parent_smi = active_smiles_map.get(parent_id, "")
            parent_mol = Chem.MolFromSmiles(parent_smi) if parent_smi else None
            if "CRBN" in e3_id:
                if parent_mol is not None:
                    dm = float(Descriptors.MolWt(dead_mol) - Descriptors.MolWt(parent_mol))
                    dhbd = int(rdMolDescriptors.CalcNumHBD(dead_mol) - rdMolDescriptors.CalcNumHBD(parent_mol))
                else:
                    dm = float(row["Mass_Shift_Da"])
                    dhbd = int(row["Dead_HBD"]) - int(row["Active_HBD"])
                if not (14.01 <= dm <= 14.04):
                    res.fail(f"{relpath(dead_csv)} [{did}]: CRBN N-methyl recomputed mass shift {dm:.4f} Da outside [+14.01, +14.04]")
                if dhbd != -1:
                    res.fail(f"{relpath(dead_csv)} [{did}]: CRBN N-methyl recomputed HBD delta is {dhbd} (expected -1)")

    # 5D. Audit ALL pipeline SDF files for RDKit sanitization, 3D conformers & covalent bond sanity
    sdf_files: list[str] = []
    for mod_dir in ("03_warheads", "04_linkers", "05_dl_scoring"):
        sdf_files.extend(sorted(glob.glob(os.path.join(BASE_DIR, mod_dir, "**", "*.sdf"), recursive=True)))
    if not sdf_files:
        res.fail("No pipeline SDF files found under 03_warheads/, 04_linkers/, or 05_dl_scoring/")
    for sdf_path in sdf_files:
        rel_sdf = relpath(sdf_path)
        res.checked_count += 1
        suppl = Chem.SDMolSupplier(sdf_path)
        n_mols = 0
        n_bad_3d = 0
        n_bad_bonds = 0
        for idx, m in enumerate(suppl):
            if m is None:
                res.fail(f"{rel_sdf}: record #{idx} failed RDKit sanitization")
                continue
            n_mols += 1
            if m.GetNumConformers() == 0:
                n_bad_3d += 1
                continue
            conf = m.GetConformer()
            coords = np.array(
                [[conf.GetAtomPosition(i).x, conf.GetAtomPosition(i).y, conf.GetAtomPosition(i).z] for i in range(m.GetNumAtoms())],
                dtype=np.float64,
            )
            has_sp3 = any(a.GetHybridization() == Chem.rdchem.HybridizationType.SP3 for a in m.GetAtoms())
            is_flat_sp3 = has_sp3 and float(np.std(coords[:, 2])) < 1e-4
            if (not conf.Is3D()) or (not np.all(np.isfinite(coords))) or is_flat_sp3:
                n_bad_3d += 1
            for b in m.GetBonds():
                blen = float(np.linalg.norm(coords[b.GetBeginAtomIdx()] - coords[b.GetEndAtomIdx()]))
                if blen < 0.80 or blen > 2.50:
                    n_bad_bonds += 1
                    break
        if n_mols == 0:
            res.fail(f"{rel_sdf}: contains 0 valid molecules")
        if n_bad_3d > 0:
            res.fail(f"{rel_sdf}: {n_bad_3d}/{n_mols} molecules lack valid non-flat 3D conformers")
        if n_bad_bonds > 0:
            res.fail(f"{rel_sdf}: {n_bad_bonds}/{n_mols} molecules have non-physical covalent bond lengths (<0.80 or >2.50 A)")

    return res


# =============================================================================
# GATE 6 — SEQUENCE CONSTRUCT POLYQ FIDELITY
# =============================================================================
def run_gate6_sequence_fidelity() -> GateResult:
    res = GateResult("GATE_6", "Sequence Construct PolyQ Length Fidelity")
    expected_q: list[tuple[str, int]] = [
        ("01_sequences/fasta_constructs/ATXN2_WT_22Q.fasta", 22),
        ("01_sequences/fasta_constructs/ATXN2_ALS_31Q.fasta", 31),
        ("01_sequences/fasta_constructs/ATXN2_SCA2_45Q.fasta", 45),
        ("01_sequences/fasta_constructs/ATXN2_PolyQ_Flank_WT_22Q.fasta", 22),
        ("01_sequences/fasta_constructs/ATXN2_PolyQ_Flank_ALS_31Q.fasta", 31),
        ("01_sequences/fasta_constructs/ATXN2_PolyQ_Flank_SCA2_45Q.fasta", 45),
    ]
    for rel_fa, target_q in expected_q:
        fpath = os.path.join(BASE_DIR, rel_fa)
        if not os.path.exists(fpath):
            res.fail(f"Missing FASTA construct: {rel_fa}")
            continue
        res.checked_count += 1
        rec = next(SeqIO.parse(fpath, "fasta"))
        seq = str(rec.seq)
        runs = [len(m.group(0)) for m in re.finditer(r"Q{10,}", seq)]
        actual_q = max(runs) if runs else 0
        if actual_q != target_q:
            res.fail(
                f"{rel_fa}: contiguous polyQ length is {actual_q}Q, expected {target_q}Q "
                f"(Step 5 off-by-one bug: UniProt Q99700 has 23Q at 166-188)"
            )
    return res


# =============================================================================
# PYTEST ENTRY POINTS
# =============================================================================
def _assert_gate(gate: GateResult) -> None:
    if not gate.passed:
        summary = f"[{gate.gate_id}] {gate.title} FAILED ({len(gate.failures)} failures):\n" + "\n".join(
            f"  - {m}" for m in gate.failures
        )
        raise AssertionError(summary)


def test_gate1_pdb_covalent_geometry() -> None:
    _assert_gate(run_gate1_pdb_covalent_geometry())


def test_gate2_e3_and_holocomplex_identity() -> None:
    _assert_gate(run_gate2_e3_and_holocomplex_identity())


def test_gate3_ternary_sterics_and_pose() -> None:
    _assert_gate(run_gate3_ternary_sterics_and_pose())


def test_gate4_anti_proxy_statistics() -> None:
    _assert_gate(run_gate4_anti_proxy_statistics())


def test_gate5_medicinal_chemistry() -> None:
    _assert_gate(run_gate5_medicinal_chemistry())


def test_gate6_sequence_fidelity() -> None:
    _assert_gate(run_gate6_sequence_fidelity())


# =============================================================================
# STANDALONE CLI RUNNER
# =============================================================================
def run_all_gates() -> list[GateResult]:
    return [
        run_gate1_pdb_covalent_geometry(),
        run_gate2_e3_and_holocomplex_identity(),
        run_gate3_ternary_sterics_and_pose(),
        run_gate4_anti_proxy_statistics(),
        run_gate5_medicinal_chemistry(),
        run_gate6_sequence_fidelity(),
    ]


def main() -> int:
    ap = argparse.ArgumentParser(description="Red-team scientific integrity validator for ATXN2 PROTAC pipeline.")
    ap.add_argument("--json", dest="json_out", default=None, help="Optional path to save machine-readable JSON report.")
    args = ap.parse_args()

    results = run_all_gates()
    total_failures = sum(len(r.failures) for r in results)
    total_warnings = sum(len(r.warnings) for r in results)
    gates_passed = sum(1 for r in results if r.passed)

    print("=" * 88)
    print("ATXN2 PROTAC PIPELINE — RED-TEAM SCIENTIFIC INTEGRITY AUDIT")
    print(f"Repository Root: {BASE_DIR}")
    print("=" * 88)

    for g in results:
        status = "PASS" if g.passed else "FAIL"
        print(f"\n[{status}] {g.gate_id}: {g.title} (checked={g.checked_count}, failures={len(g.failures)}, warnings={len(g.warnings)})")
        for fmsg in g.failures:
            print(f"  [FAIL] {fmsg}")
        for wmsg in g.warnings:
            print(f"  [WARN] {wmsg}")

    print("\n" + "=" * 88)
    print(
        f"OVERALL VERDICT: {'PASS' if total_failures == 0 else 'FAIL'} | "
        f"Gates Passed: {gates_passed}/{len(results)} | "
        f"Total Failures: {total_failures} | Total Warnings: {total_warnings}"
    )
    print("=" * 88)

    if args.json_out:
        payload = {
            "overall_passed": total_failures == 0,
            "gates_passed": gates_passed,
            "gates_total": len(results),
            "total_failures": total_failures,
            "total_warnings": total_warnings,
            "gates": [
                {
                    "gate_id": g.gate_id,
                    "title": g.title,
                    "passed": g.passed,
                    "checked_count": g.checked_count,
                    "failures": g.failures,
                    "warnings": g.warnings,
                }
                for g in results
            ],
        }
        os.makedirs(os.path.dirname(os.path.abspath(args.json_out)), exist_ok=True)
        with open(args.json_out, "w", encoding="utf-8") as fh:
            json.dump(payload, fh, indent=2)
        print(f"[+] Wrote JSON audit report to: {args.json_out}")

    return 0 if total_failures == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
