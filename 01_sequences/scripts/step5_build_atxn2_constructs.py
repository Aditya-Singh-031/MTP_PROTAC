#!/usr/bin/env python3
"""
Module 1 - Step 5: Build Ataxin-2 (Q99700) Full-Length & Domain Constructs
Fetches canonical UniProt Q99700 (native 1,313 aa carrying 23 uninterrupted Qs at 166-188),
cleanly replaces the full 166-188 tract to engineer exact 22Q (WT control), 31Q (ALS risk),
and 45Q (SCA2 pathogenic) constructs, extracts Pathway A (PolyQ + flanking) and Pathway B
(LSm + LSm-AD) sub-sequences into 01_sequences/fasta_constructs/, and logs shifted coordinates
to 01_sequences/tables/construct_domain_coordinates.csv.
"""

import os
import re
import requests
import pandas as pd
from Bio.Seq import Seq
from Bio.SeqRecord import SeqRecord
from Bio import SeqIO

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
SEQ_DIR = os.path.join(BASE_DIR, "01_sequences")
FASTA_DIR = os.path.join(SEQ_DIR, "fasta_constructs")
TABLE_DIR = os.path.join(SEQ_DIR, "tables")

for d in (FASTA_DIR, TABLE_DIR):
    os.makedirs(d, exist_ok=True)

UNIPROT_ID = "Q99700"
# Verified 1-indexed boundaries in canonical UniProt Q99700 (1,313 aa):
# Residues 166-188 are 23 uninterrupted glutamines (P[Q*23]PPP).
NATIVE_POLYQ_START, NATIVE_POLYQ_END = 166, 188
NATIVE_POLYQ_LEN = NATIVE_POLYQ_END - NATIVE_POLYQ_START + 1  # 23

# Reference domain boundaries on the exact 22Q WT construct (1,312 aa; delta_vs_canonical = -1)
BASE_DOMAINS_22Q = [
    ("IDR1_Nterm", 1, 165),
    ("PolyQ_Tract", 166, 187),
    ("Linker_Region", 188, 252),
    ("LSm_Domain", 253, 344),
    ("LSm_AD_Domain", 352, 474),
    ("IDR2_Mid", 475, 906),
    ("PAM2_Motif", 907, 924),
    ("IDR3_Cterm", 925, 1312),
]


def fetch_uniprot_sequence(uniprot_id: str) -> str:
    cached_native = os.path.join(FASTA_DIR, f"ATXN2_{uniprot_id}_native.fasta")
    url = f"https://rest.uniprot.org/uniprotkb/{uniprot_id}.fasta"
    try:
        resp = requests.get(url, timeout=30)
        resp.raise_for_status()
        lines = [line.strip() for line in resp.text.splitlines() if not line.startswith(">")]
        seq = "".join(lines)
        print(f"[+] Retrieved {uniprot_id} from UniProt REST API: {len(seq)} aa")
        return seq
    except Exception as exc:
        if os.path.exists(cached_native):
            rec = next(SeqIO.parse(cached_native, "fasta"))
            seq = str(rec.seq)
            print(f"[!] UniProt REST offline ({exc}); loaded cached {cached_native} ({len(seq)} aa)")
            return seq
        raise


def engineer_polyq_variant(canonical_seq: str, q_length: int) -> str:
    """
    Replaces the entire canonical 23Q tract (residues 166-188, 0-indexed [165:188])
    with an uninterrupted glutamine repeat of exact length `q_length`.
    """
    prefix = canonical_seq[: NATIVE_POLYQ_START - 1]  # Residues 1..165 (ends with ...TMSLKP)
    suffix = canonical_seq[NATIVE_POLYQ_END:]          # Residues 189..1313 (starts with PPPAAAN...)
    assert prefix[-1] == "P" and suffix[:3] == "PPP", (
        f"Unexpected polyQ boundary context: prefix_tail={prefix[-5:]}, suffix_head={suffix[:5]}"
    )
    engineered = prefix + ("Q" * q_length) + suffix
    runs = [len(m.group(0)) for m in re.finditer(r"Q{10,}", engineered)]
    assert max(runs) == q_length, f"Expected exact {q_length}Q, got {max(runs)}Q"
    return engineered


def shift_domain_coordinates(q_length: int) -> list[tuple[str, int, int, int]]:
    delta_vs_22q = q_length - 22
    shifted: list[tuple[str, int, int, int]] = []
    for name, start, end in BASE_DOMAINS_22Q:
        if end < 166:
            s_start, s_end = start, end
        elif name == "PolyQ_Tract":
            s_start, s_end = 166, 166 + q_length - 1
        else:
            s_start, s_end = start + delta_vs_22q, end + delta_vs_22q
        shifted.append((name, s_start, s_end, s_end - s_start + 1))
    return shifted


def save_fasta(seq_str: str, rec_id: str, description: str, filename: str) -> str:
    filepath = os.path.join(FASTA_DIR, filename)
    record = SeqRecord(Seq(seq_str), id=rec_id, description=description)
    SeqIO.write([record], filepath, "fasta")
    print(f"    -> Saved {filename} ({len(seq_str)} aa)")
    return filepath


def main() -> None:
    wt_canonical = fetch_uniprot_sequence(UNIPROT_ID)
    native_tract = wt_canonical[NATIVE_POLYQ_START - 1 : NATIVE_POLYQ_END]
    print(
        f"[*] Canonical Q99700 residues {NATIVE_POLYQ_START}-{NATIVE_POLYQ_END}: "
        f"{native_tract} (len={len(native_tract)}, all_Q={set(native_tract) == {'Q'}})"
    )

    # Save exact unmodified canonical UniProt reference (23Q, 1,313 aa)
    save_fasta(
        wt_canonical,
        "ATXN2_Q99700_Canonical",
        f"Native UniProt Q99700 ({len(wt_canonical)} aa; native uninterrupted {len(native_tract)}Q at 166-188)",
        "ATXN2_Q99700_native.fasta",
    )

    variants = {
        "WT_22Q": (22, "Normal healthy allele engineered to exact 22Q (WT negative control; canonical Q99700 has 23Q)"),
        "ALS_31Q": (31, "Intermediate ALS risk allele (exact 31Q)"),
        "SCA2_45Q": (45, "Pathogenic SCA2 allele (exact 45Q primary target)"),
    }

    coord_rows: list[dict[str, object]] = []
    all_full_records: list[SeqRecord] = []

    for label, (q_len, desc) in variants.items():
        full_seq = engineer_polyq_variant(wt_canonical, q_len)
        delta_vs_22q = q_len - 22

        fname_full = f"ATXN2_{label}.fasta"
        save_fasta(full_seq, f"ATXN2_{label}", desc, fname_full)
        all_full_records.append(SeqRecord(Seq(full_seq), id=f"ATXN2_{label}", description=desc))

        # Pathway A Sub-Construct: 26 aa upstream (140-165) + q_len Qs + 25 aa downstream (PPP...)
        flank_start_1idx = 140
        flank_end_1idx = 165 + q_len + 25
        polyq_flank_seq = full_seq[flank_start_1idx - 1 : flank_end_1idx]
        runs_f = [len(m.group(0)) for m in re.finditer(r"Q{10,}", polyq_flank_seq)]
        assert max(runs_f) == q_len, f"Flank construct {label} has {max(runs_f)}Q != {q_len}Q"
        save_fasta(
            polyq_flank_seq,
            f"ATXN2_PolyQ_Flank_{label}",
            f"Pathway A region aa {flank_start_1idx}-{flank_end_1idx} (exact {q_len}Q)",
            f"ATXN2_PolyQ_Flank_{label}.fasta",
        )

        for dom_name, s_start, s_end, length in shift_domain_coordinates(q_len):
            coord_rows.append({
                "Construct": f"ATXN2_{label}",
                "PolyQ_Length": q_len,
                "Index_Shift_Delta_vs_22Q": delta_vs_22q,
                "Index_Shift_Delta_vs_Canonical23Q": q_len - NATIVE_POLYQ_LEN,
                "Domain": dom_name,
                "Start_1Idx": s_start,
                "End_1Idx": s_end,
                "Length_AA": length,
            })

    SeqIO.write(all_full_records, os.path.join(FASTA_DIR, "ATXN2_all_variants.fasta"), "fasta")

    # Pathway B Sub-Constructs from canonical Q99700 (aa 254-475; sequence identical across polyQ alleles)
    lsm_only = wt_canonical[254 - 1 : 345]
    lsm_ad_only = wt_canonical[353 - 1 : 475]
    lsm_combined = wt_canonical[254 - 1 : 475]

    save_fasta(lsm_only, "ATXN2_LSm_Domain", "Pathway B LSm domain canonical Q99700 aa 254-345", "ATXN2_LSm_Domain.fasta")
    save_fasta(lsm_ad_only, "ATXN2_LSm_AD_Domain", "Pathway B LSm-AD domain canonical Q99700 aa 353-475", "ATXN2_LSm_AD_Domain.fasta")
    save_fasta(lsm_combined, "ATXN2_LSm_LSmAD_Combined", "Pathway B Combined LSm+LSm-AD canonical Q99700 aa 254-475", "ATXN2_LSm_LSmAD_Combined.fasta")

    df_coords = pd.DataFrame(coord_rows)
    coord_csv = os.path.join(TABLE_DIR, "construct_domain_coordinates.csv")
    df_coords.to_csv(coord_csv, index=False)
    print(f"\n[+] Saved shifted domain coordinate table to: {coord_csv}")
    print(df_coords[df_coords["Construct"] == "ATXN2_SCA2_45Q"].to_string(index=False))


if __name__ == "__main__":
    main()
