#!/bin/bash
#SBATCH --job-name=atxn2_protac_md50ns
#SBATCH --partition=gpu
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=24:00:00
#SBATCH --array=0-3
#SBATCH --output=hpc_jobs/logs/md50ns_%A_%a.out
#SBATCH --error=hpc_jobs/logs/md50ns_%A_%a.err
#
# ==============================================================================
# Ready-to-Submit HPC SLURM Array Job: 50 ns Explicit-Solvent (TIP3P + 0.15 M NaCl)
# OpenMM 8.x Production Molecular Dynamics (amber14-all + OpenFF-2.1.0 Sage)
# Runs 4 ternary systems (LEAD_1 45Q, CTRL WT-22Q, LEAD_4 LSm-AD, CTRL ATXN2L)
# across 4 parallel A100 GPU array tasks (310 K, 1 atm MonteCarloBarostat, PME).
#
# Companion to local RTX 4060 OpenMM GBn2 stability run in step29_ternary_md_stability_50ns.py.
# ==============================================================================
set -euo pipefail

mkdir -p hpc_jobs/logs 06_ternary/md_trajectories_50ns
source ~/.bashrc
conda activate protac_md

SYSTEMS=(
    "LEAD1_ATXN2_45Q_CRBN:06_ternary/pdb_complexes/ternary_lead1_45Q.pdb"
    "CTRL_LEAD1_WT22Q_CRBN:06_ternary/pdb_complexes/ternary_lead1_WT22Q_ctrl.pdb"
    "LEAD4_ATXN2_LSmAD_CRBN:06_ternary/pdb_complexes/ternary_lead4_LSmAD.pdb"
    "CTRL_LEAD4_ATXN2L_CRBN:06_ternary/pdb_complexes/ternary_lead4_ATXN2L_ctrl.pdb"
)

ENTRY="${SYSTEMS[$SLURM_ARRAY_TASK_ID]}"
SYS_ID="${ENTRY%%:*}"
PDB_IN="${ENTRY#*:}"
echo "[*] Starting 50 ns explicit TIP3P OpenMM MD on A100 for ${SYS_ID} (${PDB_IN})..."

python3 06_ternary/scripts/step29_ternary_md_stability_50ns.py \
    --hpc-explicit-50ns \
    --system-id "${SYS_ID}" \
    --input-pdb "${PDB_IN}" \
    --prod-ns 50.0 \
    --out-dir 06_ternary/md_trajectories_50ns

echo "[+] Completed 50 ns explicit-solvent OpenMM MD for ${SYS_ID}."
