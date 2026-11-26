#!/bin/bash
#SBATCH --job-name=atxn2_boltz1_cofold
#SBATCH --partition=gpu
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=06:00:00
#SBATCH --output=hpc_jobs/logs/boltz1_cofold_%j.out
#SBATCH --error=hpc_jobs/logs/boltz1_cofold_%j.err
#
# ==============================================================================
# Ready-to-Submit HPC SLURM Job: All-Atom Ternary Complex Co-Folding
# Predicts de novo 3-body ternary structures (ATXN2 + PROTAC SMILES + CRBN + ZN)
# for the Top 5 Final Leads (Step 25) + 2 Controls (WT-22Q, ATXN2L) using Boltz-1
# (or Chai-1) on an A100/H100 GPU node (>40 GB VRAM).
#
# Local RTX 4060 Laptop GPU (8 GB VRAM) cannot fit full all-atom diffusion
# co-folding of ~600-aa + 60-heavy-atom ternary complexes with MSAs; hence this
# script is generated transparently alongside local OpenMM-minimized ternary poses.
# ==============================================================================
set -euo pipefail

mkdir -p hpc_jobs/logs hpc_jobs/boltz_inputs hpc_jobs/boltz_outputs
source ~/.bashrc
conda activate boltz_env || { echo "[ERROR] Install Boltz-1 via: pip install boltz"; exit 1; }

python3 - <<'PYEOF'
import os, json, pandas as pd
from Bio import SeqIO

top5 = pd.read_csv("05_dl_scoring/tables/step25_top5_final_protac_leads.csv")
seqs = {
    "45Q": str(next(SeqIO.parse("01_sequences/fasta_constructs/ATXN2_PolyQ_Flank_SCA2_45Q.fasta", "fasta")).seq),
    "22Q": str(next(SeqIO.parse("01_sequences/fasta_constructs/ATXN2_PolyQ_Flank_WT_22Q.fasta", "fasta")).seq),
    "LSmAD": str(next(SeqIO.parse("01_sequences/fasta_constructs/ATXN2_LSm_LSmAD_Combined.fasta", "fasta")).seq),
    "ATXN2L": str(next(r.seq for r in SeqIO.parse("01_sequences/fasta_constructs/offtarget_controls.fasta", "fasta") if r.id == "CTRL_PathB_ATXN2L_LSm")),
    "CRBN": (
        "MAGEGDQQDAAHNMGNHLPLLPAESEEEDEMEVEDQDSKEAKKPNIINFDTSLPTSHTYLGADMEEFHGRTLHDDDSCQVIPVLPQVMMILIPGQTLPLQLFHPQEVSMVRNLIQKDRTFAVLAYSNVQEREAQFGTTAEIYAYREEQDFGIEIVKVKAIGRQRFKVLELRTQSDGIQQAKVQILPECVLPSTMSAVQLESLNKCQIFPSKPVSREDQCSYKWWQKYQKRKFHCANLTSWPRWLYSLYDAETLMDRIKKQLREWDENLKDDSLPSNPIDFSYRVAACLPIDDVLRIQLLKIGSAIQRLRCELDIMNKCTSLCCKQCQETEITTKNEIFSLSLCGPMAAYVNPHGYVHETLTVYKACNLNLIGRPSTEHSWFPGYAWTVAQCKICASHIGWKFTATKKDMSPQKFWGLTRSALLPTIPDTEDEISPDKVILCL"
    ),
}

jobs = []
for idx, r in top5.iterrows():
    pway = str(r["Pathway"])
    tkey = "45Q" if pway == "Pathway_A" else "LSmAD"
    jobs.append((f"lead{idx+1}_{tkey}_{r['PROTAC_ID']}", seqs[tkey], str(r["PROTAC_SMILES"])))
jobs.append(("ctrl_lead1_WT22Q", seqs["22Q"], str(top5.iloc[0]["PROTAC_SMILES"])))
jobs.append(("ctrl_lead4_ATXN2L", seqs["ATXN2L"], str(top5.iloc[3]["PROTAC_SMILES"])))

for name, poi_seq, smi in jobs:
    yml_path = f"hpc_jobs/boltz_inputs/{name}.yaml"
    with open(yml_path, "w") as fh:
        fh.write("version: 1\nsequences:\n")
        fh.write(f"  - protein:\n      id: A\n      sequence: {poi_seq}\n")
        fh.write(f"  - protein:\n      id: B\n      sequence: {seqs['CRBN']}\n")
        fh.write(f"  - ligand:\n      id: L\n      smiles: '{smi}'\n")
        fh.write("  - ligand:\n      id: Z\n      ccd: ZN\n")
    print(f"[+] Wrote Boltz-1 YAML: {yml_path}")
PYEOF

for yml in hpc_jobs/boltz_inputs/*.yaml; do
    echo "[*] Running Boltz-1 diffusion co-folding for ${yml}..."
    boltz predict "${yml}" \
        --out_dir hpc_jobs/boltz_outputs \
        --use_msa_server \
        --diffusion_samples 5 \
        --recycling_steps 3 \
        --output_format pdb
done

echo "[+] Boltz-1 ternary co-folding complete. Validate outputs via: pytest tests/audit_pipeline_integrity.py"
