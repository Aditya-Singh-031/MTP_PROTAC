#!/usr/bin/env python3
"""
Module 2 - Step 10: Authentic 3D Structure Retrieval & Prediction (AlphaFold DB + ESMFold)
1. Downloads/reuses canonical AlphaFold DB models for Q99700 (ATXN2), Q8WWM7 (ATXN2L),
   P42858 (HTT), P20226 (TBP), and O15116 (LSM1) with ZERO coordinate rescaling.
2. Crops unscaled physical domains:
   - ATXN2_Nterm_22Q_raw.pdb (unscaled AlphaFold Q99700 aa 140-212; native 23Q reference)
   - ATXN2_LSm_LSmAD_WT.pdb (unscaled AlphaFold Q99700 aa 254-475)
   - CTRL_ATXN2L_LSm_LSmAD.pdb (unscaled AlphaFold Q8WWM7 aa 115-345)
   - Off-target docking receptors: CTRL_HTT_PolyQ_Nterm.pdb, CTRL_TBP_PolyQ_Nterm.pdb, CTRL_LSM1.pdb
3. Predicts physically valid all-atom 3D starting structures for ATXN2_Nterm_31Q (exact 31Q, 82 aa)
   and ATXN2_Nterm_45Q (exact 45Q, 96 aa) via the live ESMFold REST API (Meta ESM Atlas),
   renumbering Chain A to 140..221 and 140..235 and preserving true ESMFold pLDDT B-factors
   (0-100 scale) and all side-chain heavy atoms (including all 9 heavy atoms on every GLN/LYS).
"""

import os
from typing import NamedTuple
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from Bio import SeqIO  # type: ignore[import-untyped]
from Bio.PDB import PDBParser, PDBIO, Select  # type: ignore[import-untyped]

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
FASTA_DIR = os.path.join(BASE_DIR, "01_sequences", "fasta_constructs")
STRUCT_DIR = os.path.join(BASE_DIR, "02_structures")
RAW_PDB_DIR = os.path.join(STRUCT_DIR, "pdb_raw")
TABLE_DIR = os.path.join(STRUCT_DIR, "tables")
PLOT_DIR = os.path.join(BASE_DIR, "07_plots")

for d in (RAW_PDB_DIR, TABLE_DIR, PLOT_DIR):
    os.makedirs(d, exist_ok=True)


class DomainCropSpec(NamedTuple):
    name: str
    uniprot_id: str
    start_res: int
    end_res: int
    out_pdb: str


class RangeSelect(Select):
    def __init__(self, start_res: int, end_res: int) -> None:
        super().__init__()
        self.start_res = start_res
        self.end_res = end_res

    def accept_residue(self, residue: object) -> int:
        res_id = getattr(residue, "id", (" ", 0, " "))
        res_seq = int(res_id[1])
        return 1 if (self.start_res <= res_seq <= self.end_res and res_id[0] == " ") else 0


def make_session() -> requests.Session:
    session = requests.Session()
    retries = Retry(
        total=4,
        backoff_factor=1.5,
        status_forcelist=[429, 500, 502, 503, 504],
        raise_on_status=False,
    )
    session.mount("https://", HTTPAdapter(max_retries=retries))
    return session


def download_alphafold_pdb(uniprot_id: str, out_dir: str) -> str:
    out_path = os.path.join(out_dir, f"AF_{uniprot_id}_full.pdb")
    if os.path.exists(out_path) and os.path.getsize(out_path) > 10000:
        print(f"[*] Using cached AlphaFold structure: {out_path}")
        return out_path

    headers = {"User-Agent": "Mozilla/5.0", "Accept": "application/json, text/plain, */*"}
    session = make_session()
    pdb_url = None
    api_url = f"https://alphafold.ebi.ac.uk/api/prediction/{uniprot_id}"
    try:
        resp = session.get(api_url, headers=headers, timeout=25)
        if resp.status_code == 200:
            entries = resp.json()
            if isinstance(entries, list) and entries:
                for item in entries:
                    if item.get("entryId") == f"AF-{uniprot_id}-F1" and item.get("pdbUrl"):
                        pdb_url = str(item["pdbUrl"])
                        break
                if not pdb_url and entries[0].get("pdbUrl"):
                    pdb_url = str(entries[0]["pdbUrl"])
    except Exception as exc:
        print(f"[!] AlphaFold API warning for {uniprot_id}: {exc}")

    if not pdb_url:
        for ver in ("v6", "v4"):
            cand = f"https://alphafold.ebi.ac.uk/files/AF-{uniprot_id}-F1-model_{ver}.pdb"
            try:
                r = session.get(cand, headers=headers, stream=True, timeout=15)
                if r.status_code == 200:
                    pdb_url = cand
                    break
            except Exception:
                pass

    if not pdb_url:
        raise RuntimeError(f"Failed to resolve AlphaFold DB PDB URL for {uniprot_id}")

    print(f"[*] Downloading AlphaFold DB model for {uniprot_id}: {pdb_url}")
    tmp_path = out_path + ".tmp"
    with session.get(pdb_url, headers=headers, stream=True, timeout=60) as r:
        r.raise_for_status()
        with open(tmp_path, "wb") as f:
            for chunk in r.iter_content(chunk_size=16384):
                if chunk:
                    f.write(chunk)
    os.replace(tmp_path, out_path)
    return out_path


def crop_pdb_domain(in_pdb: str, start_res: int, end_res: int, out_pdb: str) -> tuple[int, float, float]:
    parser = PDBParser(QUIET=True)
    structure = parser.get_structure("target", in_pdb)
    io = PDBIO()
    io.set_structure(structure)
    io.save(out_pdb, RangeSelect(start_res, end_res))

    cropped = parser.get_structure("cropped", out_pdb)
    plddts = [float(res["CA"].get_bfactor()) for res in cropped.get_residues() if res.id[0] == " " and "CA" in res]
    arr = np.asarray(plddts, dtype=np.float64)
    return len(arr), float(np.mean(arr)), float(np.max(arr))


def relax_pdb_openmm_preserve_plddt(pdb_path: str) -> None:
    """Runs fast amber14-all + GBn2 energy minimization to relieve any ESMFold raw bond strain
    while strictly preserving residue IDs, Chain A, and original ESMFold pLDDT B-factors."""
    import openmm  # type: ignore[import-untyped]
    from openmm import app  # type: ignore[import-untyped]
    from pdbfixer import PDBFixer  # type: ignore[import-untyped]

    parser = PDBParser(QUIET=True)
    orig = parser.get_structure("orig", pdb_path)
    plddt_map: dict[int, float] = {}
    for res in orig[0].get_residues():
        if res.id[0] == " " and "CA" in res:
            plddt_map[int(res.id[1])] = float(res["CA"].get_bfactor())

    fixer = PDBFixer(filename=pdb_path)
    fixer.findMissingResidues()
    fixer.missingResidues = {}
    fixer.findMissingAtoms()
    fixer.addMissingAtoms()
    fixer.addMissingHydrogens(7.4)

    ff = app.ForceField("amber14-all.xml", "implicit/gbn2.xml")
    system = ff.createSystem(fixer.topology, nonbondedMethod=app.NoCutoff, constraints=app.HBonds)
    integrator = openmm.VerletIntegrator(0.001)
    platform = openmm.Platform.getPlatformByName("CPU")
    sim = app.Simulation(fixer.topology, system, integrator, platform)
    sim.context.setPositions(fixer.positions)
    sim.minimizeEnergy(maxIterations=600)
    pos = sim.context.getState(getPositions=True).getPositions()

    modeller = app.Modeller(fixer.topology, pos)
    h_atoms = [a for a in modeller.topology.atoms() if a.element is not None and a.element.symbol == "H"]
    modeller.delete(h_atoms)
    for ch in modeller.topology.chains():
        ch.id = "A"

    tmp_min = pdb_path + ".min.pdb"
    with open(tmp_min, "w", encoding="utf-8") as fh:
        app.PDBFile.writeFile(modeller.topology, modeller.positions, fh, keepIds=True)

    # Restore exact ESMFold pLDDT B-factors
    s_min = parser.get_structure("min", tmp_min)
    for res in s_min[0].get_residues():
        if res.id[0] == " ":
            bf = plddt_map.get(int(res.id[1]), 65.0)
            for atom in res:
                atom.set_bfactor(round(bf, 2))
    io = PDBIO()
    io.set_structure(s_min)
    io.save(pdb_path)
    if os.path.exists(tmp_min):
        os.remove(tmp_min)


def predict_esmfold_pdb(seq_str: str, start_res_num: int, out_pdb_path: str, label: str) -> tuple[int, float, float]:
    """
    Runs genuine Meta ESMFold structure prediction via the ESM Atlas API, renumbers
    residues sequentially starting at `start_res_num` on Chain A, scales pLDDT to 0-100,
    and performs OpenMM amber14-all/GBn2 local energy minimization to relieve raw bond strain.
    """
    if os.path.exists(out_pdb_path) and os.path.getsize(out_pdb_path) > 10000:
        try:
            parser_chk = PDBParser(QUIET=True)
            st_chk = parser_chk.get_structure(label, out_pdb_path)
            res_chk = [r for r in st_chk[0].get_residues() if r.id[0] == " "]
            if len(res_chk) == len(seq_str) and all("CA" in r for r in res_chk):
                relax_pdb_openmm_preserve_plddt(out_pdb_path)
                plddts_chk = [float(r["CA"].get_bfactor()) for r in res_chk]
                arr_chk = np.asarray(plddts_chk, dtype=np.float64)
                print(f"[*] Using cached & OpenMM-relaxed ESMFold PDB {label}: {len(arr_chk)} aa | Mean pLDDT={arr_chk.mean():.2f}, Max={arr_chk.max():.2f}")
                return len(arr_chk), float(np.mean(arr_chk)), float(np.max(arr_chk))
        except Exception:
            pass

    session = make_session()
    url = "https://api.esmatlas.com/foldSequence/v1/pdb/"
    print(f"[*] Calling live Meta ESMFold API for {label} ({len(seq_str)} aa)...")
    resp = session.post(url, data=seq_str.encode("utf-8"), timeout=90)
    resp.raise_for_status()
    pdb_text = resp.text
    if "ATOM  " not in pdb_text:
        raise RuntimeError(f"ESMFold API returned non-PDB payload for {label}: {pdb_text[:200]}")

    tmp_raw = out_pdb_path + ".esmraw.pdb"
    with open(tmp_raw, "w", encoding="utf-8") as fh:
        fh.write(pdb_text)

    parser = PDBParser(QUIET=True)
    struct = parser.get_structure(label, tmp_raw)
    model = struct[0]
    chain = list(model.get_chains())[0]
    chain.id = "A"
    residues = [r for r in chain if r.id[0] == " "]
    if len(residues) != len(seq_str):
        raise RuntimeError(f"ESMFold length mismatch for {label}: got {len(residues)} vs expected {len(seq_str)}")

    # Detect whether ESMFold returned pLDDT on 0-1 scale vs 0-100 scale
    raw_ca_b = [float(r["CA"].get_bfactor()) for r in residues if "CA" in r]
    scale_100 = 100.0 if (raw_ca_b and max(raw_ca_b) <= 1.01) else 1.0

    # Temporarily shift IDs to avoid Bio.PDB residue ID collision during renumbering
    for idx, res in enumerate(residues):
        res.id = (" ", 10000 + idx, " ")
    plddts: list[float] = []
    for idx, res in enumerate(residues):
        res.id = (" ", start_res_num + idx, " ")
        for atom in res:
            atom.set_bfactor(round(float(atom.get_bfactor()) * scale_100, 2))
        if "CA" in res:
            plddts.append(float(res["CA"].get_bfactor()))

    io = PDBIO()
    io.set_structure(struct)
    io.save(out_pdb_path)
    if os.path.exists(tmp_raw):
        os.remove(tmp_raw)

    relax_pdb_openmm_preserve_plddt(out_pdb_path)
    arr = np.asarray(plddts, dtype=np.float64)
    print(f"[+] Saved OpenMM-relaxed ESMFold all-atom PDB {label}: {len(arr)} aa | Mean pLDDT={arr.mean():.2f}, Max={arr.max():.2f}")
    return len(arr), float(np.mean(arr)), float(np.max(arr))


def main() -> None:
    af_atxn2 = download_alphafold_pdb("Q99700", RAW_PDB_DIR)
    af_atxn2l = download_alphafold_pdb("Q8WWM7", RAW_PDB_DIR)
    af_tbp = download_alphafold_pdb("P20226", RAW_PDB_DIR)
    af_lsm1 = download_alphafold_pdb("O15116", RAW_PDB_DIR)
    try:
        af_htt: str | None = download_alphafold_pdb("P42858", RAW_PDB_DIR)
    except Exception as exc:
        print(f"[!] AlphaFold DB unavailable for P42858 ({exc}); will fold HTT 1-90 via ESMFold.")
        af_htt = None

    crops: list[DomainCropSpec] = [
        DomainCropSpec("ATXN2_LSm_LSmAD_WT", "Q99700", 254, 475, os.path.join(RAW_PDB_DIR, "ATXN2_LSm_LSmAD_WT.pdb")),
        DomainCropSpec("CTRL_ATXN2L_LSm_LSmAD", "Q8WWM7", 115, 345, os.path.join(RAW_PDB_DIR, "CTRL_ATXN2L_LSm_LSmAD.pdb")),
        DomainCropSpec("CTRL_TBP_PolyQ_Nterm", "P20226", 45, 125, os.path.join(RAW_PDB_DIR, "CTRL_TBP_PolyQ_Nterm.pdb")),
        DomainCropSpec("CTRL_LSM1", "O15116", 1, 133, os.path.join(RAW_PDB_DIR, "CTRL_LSM1.pdb")),
    ]
    if af_htt is not None:
        crops.append(DomainCropSpec("CTRL_HTT_PolyQ_Nterm", "P42858", 1, 90, os.path.join(RAW_PDB_DIR, "CTRL_HTT_PolyQ_Nterm.pdb")))

    af_map = {"Q99700": af_atxn2, "Q8WWM7": af_atxn2l, "P20226": af_tbp, "O15116": af_lsm1, "P42858": af_htt or ""}

    summary_rows: list[dict[str, object]] = []
    for spec in crops:
        n_res, mean_plddt, max_plddt = crop_pdb_domain(af_map[spec.uniprot_id], spec.start_res, spec.end_res, spec.out_pdb)
        print(f"[+] Extracted unscaled AlphaFold {spec.name}: {n_res} aa | Mean pLDDT={mean_plddt:.2f} | Max={max_plddt:.2f}")
        summary_rows.append({
            "Construct": spec.name,
            "Source": f"AlphaFold DB ({spec.uniprot_id})",
            "Residue_Range": f"{spec.start_res}-{spec.end_res}",
            "Length_AA": n_res,
            "Mean_3D_pLDDT": round(mean_plddt, 2),
            "Max_3D_pLDDT": round(max_plddt, 2),
            "PDB_File": os.path.basename(spec.out_pdb),
        })

    if af_htt is None:
        off_fa = os.path.join(FASTA_DIR, "offtarget_controls.fasta")
        htt_seq = next(str(r.seq) for r in SeqIO.parse(off_fa, "fasta") if r.id == "CTRL_PathA_HTT_PolyQ")
        out_htt = os.path.join(RAW_PDB_DIR, "CTRL_HTT_PolyQ_Nterm.pdb")
        n_h, mean_h, max_h = predict_esmfold_pdb(htt_seq, 1, out_htt, "CTRL_HTT_PolyQ_Nterm")
        summary_rows.append({
            "Construct": "CTRL_HTT_PolyQ_Nterm",
            "Source": "ESMFold + OpenMM-min (P42858 aa 1-90)",
            "Residue_Range": "1-90",
            "Length_AA": n_h,
            "Mean_3D_pLDDT": round(mean_h, 2),
            "Max_3D_pLDDT": round(max_h, 2),
            "PDB_File": os.path.basename(out_htt),
        })

    # Predict genuine all-atom 3D structures on identical methodological footing (ESMFold + OpenMM min)
    # for exact 22Q, 31Q, and 45Q ATXN2 N-terminal polyQ constructs
    for construct_name, fasta_name, out_pdb_name in [
        ("ATXN2_Nterm_22Q", "ATXN2_PolyQ_Flank_WT_22Q.fasta", "ATXN2_Nterm_22Q_raw.pdb"),
        ("ATXN2_Nterm_31Q", "ATXN2_PolyQ_Flank_ALS_31Q.fasta", "ATXN2_Nterm_31Q_raw.pdb"),
        ("ATXN2_Nterm_45Q", "ATXN2_PolyQ_Flank_SCA2_45Q.fasta", "ATXN2_Nterm_45Q_raw.pdb"),
    ]:
        rec = next(SeqIO.parse(os.path.join(FASTA_DIR, fasta_name), "fasta"))
        seq_str = str(rec.seq)
        out_pdb = os.path.join(RAW_PDB_DIR, out_pdb_name)
        n_aa, mean_p, max_p = predict_esmfold_pdb(seq_str, 140, out_pdb, construct_name)
        summary_rows.append({
            "Construct": construct_name,
            "Source": "Meta ESMFold v1 API + OpenMM-min (all-atom)",
            "Residue_Range": f"140-{140 + n_aa - 1}",
            "Length_AA": n_aa,
            "Mean_3D_pLDDT": round(mean_p, 2),
            "Max_3D_pLDDT": round(max_p, 2),
            "PDB_File": out_pdb_name,
        })

    df_sum = pd.DataFrame(summary_rows)
    out_csv = os.path.join(TABLE_DIR, "step10_structure_summary.csv")
    df_sum.to_csv(out_csv, index=False)
    print(f"\n[+] Saved Step 10 3D Structure Summary to: {out_csv}")
    print(df_sum.to_string(index=False))

    # Plot AlphaFold pLDDT profile across Q99700
    parser = PDBParser(QUIET=True)
    full_struct = parser.get_structure("Q99700", af_atxn2)
    res_nums = []
    plddts = []
    for res in full_struct.get_residues():
        if res.id[0] == " " and "CA" in res:
            res_nums.append(int(res.id[1]))
            plddts.append(float(res["CA"].get_bfactor()))

    fig, ax = plt.subplots(figsize=(12.5, 4.5), dpi=300)
    ax.plot(res_nums, plddts, color="#2b5c8f", lw=1.4, label="AlphaFold DB Q99700 Per-Residue pLDDT")
    ax.axhline(70.0, color="green", linestyle="--", lw=1.0, label="High-Confidence Folded Threshold (pLDDT >= 70)")
    ax.axhline(50.0, color="crimson", linestyle=":", lw=1.0, label="Intrinsic Disorder Threshold (pLDDT < 50)")
    ax.axvspan(166, 188, color="#e7298a", alpha=0.22, label="Native PolyQ Tract (aa 166-188)")
    ax.axvspan(254, 475, color="#1b9e77", alpha=0.18, label="LSm + LSm-AD Globular Core (aa 254-475)")
    ax.set_title("Step 10: AlphaFold DB Q99700 Structural Confidence (pLDDT) Profile", fontweight="bold")
    ax.set_xlabel("Canonical Q99700 Residue Position")
    ax.set_ylabel("AlphaFold pLDDT (0 - 100)")
    ax.set_ylim(0, 105)
    ax.legend(loc="upper right", fontsize=8)
    plt.tight_layout()
    out_plot = os.path.join(PLOT_DIR, "step10_alphafold_3d_plddt.png")
    plt.savefig(out_plot)
    plt.close("all")
    print(f"[+] Saved Step 10 Plot to: {out_plot}")


if __name__ == "__main__":
    main()
