#!/usr/bin/env python3
"""
Module 1 - Step 7: Live Human Swiss-Prot BLASTp Off-Target Audit
Runs NCBI BLASTp on Pathway A (PolyQ+Flanking) and Pathway B (LSm+LSm-AD)
restricted to Homo sapiens (txid9606), logs top homologs, and builds
offtarget_controls.fasta for selectivity screening.
"""

import os
import requests
import pandas as pd
from Bio import SeqIO
from Bio.Seq import Seq
from Bio.SeqRecord import SeqRecord
from Bio.Blast import NCBIWWW, NCBIXML

SEQ_DIR = os.path.expanduser("~/MTP_ATXN2_PROTAC/01_sequences")

def run_human_blastp(fasta_file: str, pathway_label: str, hitlist_size: int = 25) -> pd.DataFrame:
    rec = next(SeqIO.parse(fasta_file, "fasta"))
    query_seq = str(rec.seq)
    xml_cache = os.path.join(SEQ_DIR, f"blast_{pathway_label}.xml")

    if not os.path.exists(xml_cache):
        print(f"[*] Submitting live NCBI BLASTp for {pathway_label} ({len(query_seq)} aa) against Human Swiss-Prot...")
        result_handle = NCBIWWW.qblast(
            program="blastp",
            database="swissprot",
            sequence=query_seq,
            entrez_query="txid9606[ORGN]",
            hitlist_size=hitlist_size,
            expect=10.0,
        )
        with open(xml_cache, "w") as out_f:
            out_f.write(result_handle.read())
        result_handle.close()
        print(f"    -> Cached raw BLAST XML to {xml_cache}")
    else:
        print(f"[*] Loading cached BLAST XML from {xml_cache}")

    rows = []
    with open(xml_cache, "r") as in_f:
        blast_record = NCBIXML.read(in_f)
        for alignment in blast_record.alignments:
            for hsp in alignment.hsps:
                accession = alignment.accession
                # Skip self-hit (ATXN2 Q99700)
                if "Q99700" in accession or "ATX2_HUMAN" in alignment.hit_def:
                    continue
                pct_identity = round((hsp.identities / hsp.align_length) * 100.0, 2)
                rows.append({
                    "Pathway": pathway_label,
                    "Accession": accession,
                    "Hit_Def": alignment.hit_def.split(" OS=")[0],
                    "E_Value": hsp.expect,
                    "Bit_Score": hsp.bits,
                    "Align_Length": hsp.align_length,
                    "Pct_Identity": pct_identity,
                    "Query_Range": f"{hsp.query_start}-{hsp.query_end}",
                    "Subject_Range": f"{hsp.sbjct_start}-{hsp.sbjct_end}",
                    "Aligned_Subject_Seq": hsp.sbjct,
                })
    df = pd.DataFrame(rows).sort_values(by=["Bit_Score", "Pct_Identity"], ascending=[False, False])
    return df

def fetch_offtarget_control_panel():
    """
    Downloads canonical sequences and extracts target homologous domains for the
    primary Off-Target Negative Control panel across Pathway A and Pathway B.
    """
    control_panel = [
        # Pathway A: PolyQ Off-Target Controls
        {"id": "CTRL_PathA_HTT_PolyQ", "uniprot": "P42858", "gene": "HTT", "start": 1, "end": 90, "role": "Pathway A Off-Target (Huntingtin N-term PolyQ)"},
        {"id": "CTRL_PathA_TBP_PolyQ", "uniprot": "P20226", "gene": "TBP", "start": 45, "end": 125, "role": "Pathway A Off-Target (TATA-Binding Protein PolyQ)"},
        {"id": "CTRL_PathA_ATXN3_PolyQ", "uniprot": "P54252", "gene": "ATXN3", "start": 275, "end": 345, "role": "Pathway A Off-Target (Ataxin-3 PolyQ)"},
        # Pathway B: LSm / LSm-AD Off-Target Controls
        {"id": "CTRL_PathB_ATXN2L_LSm", "uniprot": "Q8WWM7", "gene": "ATXN2L", "start": 115, "end": 345, "role": "Pathway B Close Paralog (Ataxin-2-Like LSm+LSmAD)"},
        {"id": "CTRL_PathB_LSM1", "uniprot": "O15116", "gene": "LSM1", "start": 1, "end": 133, "role": "Pathway B Core Spliceosomal/mRNA Decay LSm1"},
        {"id": "CTRL_PathB_SNRPB", "uniprot": "P14678", "gene": "SNRPB", "start": 1, "end": 120, "role": "Pathway B Spliceosomal SmB/B' LSm-fold"},
    ]

    records = []
    for item in control_panel:
        url = f"https://rest.uniprot.org/uniprotkb/{item['uniprot']}.fasta"
        resp = requests.get(url, timeout=30)
        resp.raise_for_status()
        full_seq = "".join([l.strip() for l in resp.text.splitlines() if not l.startswith(">")])
        sub_seq = full_seq[item["start"] - 1 : item["end"]]
        rec = SeqRecord(
            Seq(sub_seq),
            id=item["id"],
            description=f"{item['gene']} ({item['uniprot']}) aa {item['start']}-{item['end']} | {item['role']}"
        )
        records.append(rec)
        print(f"[+] Added Off-Target Control: {item['id']} ({len(sub_seq)} aa)")

    out_fasta = os.path.join(SEQ_DIR, "offtarget_controls.fasta")
    SeqIO.write(records, out_fasta, "fasta")
    print(f"[+] Saved Off-Target Control Panel FASTA to: {out_fasta}")

def main():
    f_pathA = os.path.join(SEQ_DIR, "ATXN2_PolyQ_Flank_WT_22Q.fasta")
    f_pathB = os.path.join(SEQ_DIR, "ATXN2_LSm_LSmAD_Combined.fasta")

    df_a = run_human_blastp(f_pathA, "PathwayA_PolyQ_Flank")
    df_b = run_human_blastp(f_pathB, "PathwayB_LSm_LSmAD")

    csv_a = os.path.join(SEQ_DIR, "blast_offtargets_pathwayA_polyQ.csv")
    csv_b = os.path.join(SEQ_DIR, "blast_offtargets_pathwayB_lsm.csv")
    df_a.to_csv(csv_a, index=False)
    df_b.to_csv(csv_b, index=False)

    print("\n=== Top Human BLASTp Off-Targets: Pathway A (PolyQ + Flanking) ===")
    if not df_a.empty:
        print(df_a[["Accession", "Hit_Def", "Pct_Identity", "Align_Length", "E_Value"]].head(8).to_string(index=False))

    print("\n=== Top Human BLASTp Off-Targets: Pathway B (LSm + LSm-AD) ===")
    if not df_b.empty:
        print(df_b[["Accession", "Hit_Def", "Pct_Identity", "Align_Length", "E_Value"]].head(8).to_string(index=False))

    fetch_offtarget_control_panel()

if __name__ == "__main__":
    main()