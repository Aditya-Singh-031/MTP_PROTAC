#!/usr/bin/env python3
"""
Module 1 - Step 7: Curated Human Homolog Smith-Waterman (BLOSUM62) Off-Target Panel Audit
Performs local Smith-Waterman sequence alignments with the BLOSUM62 substitution matrix
against curated human polyQ and LSm paralogs retrieved via UniProt REST API (not proteome-wide BLASTp).
"""

import os
from typing import NamedTuple
import requests
import pandas as pd
from Bio import SeqIO  # type: ignore[import-untyped]
from Bio.Seq import Seq  # type: ignore[import-untyped]
from Bio.SeqRecord import SeqRecord  # type: ignore[import-untyped]
from Bio.Align import PairwiseAligner, substitution_matrices  # type: ignore[import-untyped]

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
SEQ_DIR = os.path.join(BASE_DIR, "01_sequences")
FASTA_DIR = os.path.join(SEQ_DIR, "fasta_constructs")
TABLE_DIR = os.path.join(SEQ_DIR, "tables")
os.makedirs(FASTA_DIR, exist_ok=True)
os.makedirs(TABLE_DIR, exist_ok=True)


class HomologSpec(NamedTuple):
    accession: str
    gene: str
    description: str


class ControlSpec(NamedTuple):
    ctrl_id: str
    uniprot: str
    gene: str
    start: int
    end: int


HUMAN_HOMOLOG_PANEL: dict[str, list[HomologSpec]] = {
    "PathwayA_PolyQ_Flank": [
        HomologSpec("P42858", "HTT", "Huntingtin (HD PolyQ)"),
        HomologSpec("P20226", "TBP", "TATA-box-binding protein (SCA17 PolyQ)"),
        HomologSpec("P54252", "ATXN3", "Ataxin-3 (SCA3 PolyQ)"),
        HomologSpec("P54253", "ATXN1", "Ataxin-1 (SCA1 PolyQ)"),
        HomologSpec("O15265", "ATXN7", "Ataxin-7 (SCA7 PolyQ)"),
        HomologSpec("P10275", "AR", "Androgen Receptor (SBMA PolyQ)"),
        HomologSpec("Q8WWM7", "ATXN2L", "Ataxin-2-like protein (Paralog)"),
    ],
    "PathwayB_LSm_LSmAD": [
        HomologSpec("Q8WWM7", "ATXN2L", "Ataxin-2-like protein (Closest Human Paralog)"),
        HomologSpec("O15116", "LSM1", "U6 snRNA-associated Sm-like protein LSm1"),
        HomologSpec("Q9Y333", "LSM2", "U6 snRNA-associated Sm-like protein LSm2"),
        HomologSpec("P62310", "LSM3", "U6 snRNA-associated Sm-like protein LSm3"),
        HomologSpec("Q9Y4Z0", "LSM4", "U6 snRNA-associated Sm-like protein LSm4"),
        HomologSpec("P14678", "SNRPB", "Small nuclear ribonucleoprotein-associated proteins B/B'"),
    ],
}

CONTROL_PANEL: list[ControlSpec] = [
    ControlSpec("CTRL_PathA_HTT_PolyQ", "P42858", "HTT", 1, 90),
    ControlSpec("CTRL_PathA_TBP_PolyQ", "P20226", "TBP", 45, 125),
    ControlSpec("CTRL_PathA_ATXN3_PolyQ", "P54252", "ATXN3", 275, 345),
    ControlSpec("CTRL_PathB_ATXN2L_LSm", "Q8WWM7", "ATXN2L", 115, 345),
    ControlSpec("CTRL_PathB_LSM1", "O15116", "LSM1", 1, 133),
    ControlSpec("CTRL_PathB_SNRPB", "P14678", "SNRPB", 1, 120),
]


def fetch_seq(uniprot_id: str) -> str:
    url = f"https://rest.uniprot.org/uniprotkb/{uniprot_id}.fasta"
    r = requests.get(url, timeout=25)
    r.raise_for_status()
    return "".join([line.strip() for line in r.text.splitlines() if not line.startswith(">")])


def align_panel(query_fasta: str, pathway_key: str) -> pd.DataFrame:
    query_rec = next(SeqIO.parse(query_fasta, "fasta"))
    query_seq = str(query_rec.seq)

    aligner = PairwiseAligner()
    aligner.mode = "local"
    aligner.substitution_matrix = substitution_matrices.load("BLOSUM62")
    aligner.open_gap_score = -11.0
    aligner.extend_gap_score = -1.0

    rows = []
    for spec in HUMAN_HOMOLOG_PANEL[pathway_key]:
        subj_seq = fetch_seq(spec.accession)
        aln = aligner.align(query_seq, subj_seq)[0]
        aligned_q = str(aln[0])
        aligned_s = str(aln[1])
        matches = sum(1 for a, b in zip(aligned_q, aligned_s) if a == b and a != "-")
        aln_len = len(aligned_q)
        pct_id = round((matches / aln_len) * 100.0, 2) if aln_len > 0 else 0.0

        rows.append({
            "Pathway": pathway_key,
            "Accession": spec.accession,
            "Gene": spec.gene,
            "Hit_Def": spec.description,
            "Scoring_Matrix": "BLOSUM62",
            "Alignment_Score": round(float(aln.score), 1),
            "Align_Length": aln_len,
            "Pct_Identity": pct_id,
        })
    return pd.DataFrame(rows).sort_values(by="Alignment_Score", ascending=False)


def build_offtarget_fasta() -> None:
    records: list[SeqRecord] = []
    for item in CONTROL_PANEL:
        full_seq = fetch_seq(item.uniprot)
        sub_seq: str = full_seq[item.start - 1 : item.end]
        records.append(
            SeqRecord(
                Seq(sub_seq),
                id=item.ctrl_id,
                description=f"{item.gene} ({item.uniprot}) aa {item.start}-{item.end}",
            )
        )
    out_fasta = os.path.join(FASTA_DIR, "offtarget_controls.fasta")
    SeqIO.write(records, out_fasta, "fasta")
    print(f"[+] Saved 6 Off-Target Controls to: {out_fasta}")


if __name__ == "__main__":
    f_path_a = os.path.join(FASTA_DIR, "ATXN2_PolyQ_Flank_WT_22Q.fasta")
    f_path_b = os.path.join(FASTA_DIR, "ATXN2_LSm_LSmAD_Combined.fasta")

    df_a = align_panel(f_path_a, "PathwayA_PolyQ_Flank")
    df_b = align_panel(f_path_b, "PathwayB_LSm_LSmAD")

    csv_a = os.path.join(TABLE_DIR, "blast_offtargets_pathwayA_polyQ.csv")
    csv_b = os.path.join(TABLE_DIR, "blast_offtargets_pathwayB_lsm.csv")
    df_a.to_csv(csv_a, index=False)
    df_b.to_csv(csv_b, index=False)

    print("\n=== Pathway A (PolyQ+Flank) Curated Human Homologs (BLOSUM62) ===")
    print(df_a.to_string(index=False))
    print("\n=== Pathway B (LSm+LSm-AD) Curated Human Homologs (BLOSUM62) ===")
    print(df_b.to_string(index=False))
    build_offtarget_fasta()
