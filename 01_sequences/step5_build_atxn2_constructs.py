#!/usr/bin/env python3
"""
Module 1 - Step 5: Build Ataxin-2 (Q99700) Full-Length & Domain Constructs
Fetches canonical Q99700 from UniProt REST API, engineers 22Q (WT), 31Q (ALS),
and 45Q (SCA2) constructs, extracts Pathway A (PolyQ+flanking) and Pathway B
(LSm + LSm-AD) sub-sequences, and logs exact shifted domain coordinates.
"""

import os
import requests
import pandas as pd
from Bio.Seq import Seq
from Bio.SeqRecord import SeqRecord
from Bio import SeqIO

OUT_DIR = os.path.expanduser("~/MTP_ATXN2_PROTAC/01_sequences")
os.makedirs(OUT_DIR, exist_ok=True)

UNIPROT_ID = "Q99700"
# Canonical 1-indexed boundaries in UniProt Q99700
POLYQ_START, POLYQ_END = 166, 187  # 22 residues in WT reference
BASE_DOMAINS = [
    ("IDR1_Nterm", 1, 165),
    ("PolyQ_Tract", 166, 187),
    ("Linker_Region", 188, 253),
    ("LSm_Domain", 254, 345),
    ("LSm_AD_Domain", 353, 475),
    ("IDR2_Mid", 476, 907),
    ("PAM2_Motif", 908, 925),
    ("IDR3_Cterm", 926, 1313),
]

def fetch_uniprot_sequence(uniprot_id: str) -> str:
    url = f"https://rest.uniprot.org/uniprotkb/{uniprot_id}.fasta"
    resp = requests.get(url, timeout=30)
    resp.raise_for_status()
    lines = [line.strip() for line in resp.text.splitlines() if not line.startswith(">")]
    seq = "".join(lines)
    print(f"[+] Retrieved {uniprot_id} from UniProt: {len(seq)} aa")
    return seq

def engineer_polyq_variant(wt_seq: str, q_length: int) -> str:
    """
    Replaces the native 166-187 polyQ region (0-indexed: 165:187)
    with an uninterrupted glutamine repeat of length `q_length`.
    """
    prefix = wt_seq[:POLYQ_START - 1]   # Residues 1..165
    suffix = wt_seq[POLYQ_END:]         # Residues 188..1313
    polyq_tract = "Q" * q_length
    return prefix + polyq_tract + suffix

def shift_domain_coordinates(q_length: int):
    delta = q_length - (POLYQ_END - POLYQ_START + 1)  # q_length - 22
    shifted = []
    for name, start, end in BASE_DOMAINS:
        if end < POLYQ_START:
            s_start, s_end = start, end
        elif start == POLYQ_START and end == POLYQ_END:
            s_start, s_end = start, start + q_length - 1
        else:
            s_start, s_end = start + delta, end + delta
        shifted.append((name, s_start, s_end, s_end - s_start + 1))
    return shifted

def save_fasta(seq_str: str, rec_id: str, description: str, filename: str):
    filepath = os.path.join(OUT_DIR, filename)
    record = SeqRecord(Seq(seq_str), id=rec_id, description=description)
    SeqIO.write([record], filepath, "fasta")
    print(f"    -> Saved {filename} ({len(seq_str)} aa)")
    return filepath

def main():
    wt_canonical = fetch_uniprot_sequence(UNIPROT_ID)
    native_tract = wt_canonical[POLYQ_START - 1 : POLYQ_END]
    print(f"[*] Native Q99700 residues {POLYQ_START}-{POLYQ_END}: {native_tract} (len={len(native_tract)})")

    # Save exact native UniProt reference
    save_fasta(wt_canonical, "ATXN2_Q99700_Canonical", "Native UniProt Q99700 (22aa tract with P180)", "ATXN2_Q99700_native.fasta")

    variants = {
        "WT_22Q": (22, "Normal healthy allele (Shorter PolyQ Negative Control)"),
        "ALS_31Q": (31, "Intermediate ALS risk allele (31Q)"),
        "SCA2_45Q": (45, "Pathogenic SCA2 allele (Longer PolyQ Primary Target)"),
    }

    coord_rows = []
    all_full_records = []

    for label, (q_len, desc) in variants.items():
        full_seq = engineer_polyq_variant(wt_canonical, q_len)
        delta = q_len - 22

        # 1. Save Full-Length Construct
        fname_full = f"ATXN2_{label}.fasta"
        save_fasta(full_seq, f"ATXN2_{label}", desc, fname_full)
        all_full_records.append(SeqRecord(Seq(full_seq), id=f"ATXN2_{label}", description=desc))

        # 2. Save Pathway A Sub-Construct: PolyQ + Flanking Region (26 aa upstream, 25 aa downstream)
        # In WT coordinates: aa 140 to 212 (1-indexed) -> 0-indexed [139 : 212 + delta]
        flank_start_1idx = 140
        flank_end_1idx = 212 + delta
        polyq_flank_seq = full_seq[flank_start_1idx - 1 : flank_end_1idx]
        save_fasta(
            polyq_flank_seq,
            f"ATXN2_PolyQ_Flank_{label}",
            f"Pathway A region aa {flank_start_1idx}-{flank_end_1idx} ({q_len}Q)",
            f"ATXN2_PolyQ_Flank_{label}.fasta"
        )

        # Log shifted coordinates
        for dom_name, s_start, s_end, length in shift_domain_coordinates(q_len):
            coord_rows.append({
                "Construct": f"ATXN2_{label}",
                "PolyQ_Length": q_len,
                "Index_Shift_Delta": delta,
                "Domain": dom_name,
                "Start_1Idx": s_start,
                "End_1Idx": s_end,
                "Length_AA": length
            })

    # 3. Save Combined Multi-FASTA for batch tools
    SeqIO.write(all_full_records, os.path.join(OUT_DIR, "ATXN2_all_variants.fasta"), "fasta")

    # 4. Save Pathway B Sub-Constructs (LSm, LSm-AD, and combined LSm+LSm-AD from WT 254-475)
    lsm_only = wt_canonical[254 - 1 : 345]
    lsm_ad_only = wt_canonical[353 - 1 : 475]
    lsm_combined = wt_canonical[254 - 1 : 475]

    save_fasta(lsm_only, "ATXN2_LSm_Domain", "Pathway B LSm domain aa 254-345", "ATXN2_LSm_Domain.fasta")
    save_fasta(lsm_ad_only, "ATXN2_LSm_AD_Domain", "Pathway B LSm-AD domain aa 353-475", "ATXN2_LSm_AD_Domain.fasta")
    save_fasta(lsm_combined, "ATXN2_LSm_LSmAD_Combined", "Pathway B Combined LSm+LSm-AD aa 254-475", "ATXN2_LSm_LSmAD_Combined.fasta")

    # 5. Export coordinate table
    df_coords = pd.DataFrame(coord_rows)
    coord_csv = os.path.join(OUT_DIR, "construct_domain_coordinates.csv")
    df_coords.to_csv(coord_csv, index=False)
    print(f"\n[+] Saved shifted domain coordinate table to: {coord_csv}")
    print(df_coords[df_coords["Construct"] == "ATXN2_SCA2_45Q"].to_string(index=False))

if __name__ == "__main__":
    main()