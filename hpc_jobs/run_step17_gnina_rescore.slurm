#!/bin/bash
#SBATCH --job-name=atxn2_step17_gnina
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=24G
#SBATCH --time=02:00:00
#SBATCH --output=hpc_jobs/logs/step17_gnina_%j.out
#SBATCH --error=hpc_jobs/logs/step17_gnina_%j.err

# Optional Linux GPU 3D-CNN Rescoring of Step 17 AutoDock Vina v1.2.7 Docked Poses using Gnina
# Local Windows workstation runs genuine AutoDock Vina v1.2.7 (exhaustiveness=16); submit this
# SLURM script on a Linux CUDA node to add authentic Gnina default-ensemble CNNscore & CNNaffinity.

set -euo pipefail
mkdir -p hpc_jobs/logs 03_warheads/docked_poses/gnina_rescored

# Requires gnina binary (https://github.com/gnina/gnina/releases) or singularity/apptainer container
GNINA_BIN="${GNINA_BIN:-gnina}"

echo "[*] Rescoring Pathway A docked poses against ATXN2_Nterm_45Q_sampled.pdb..."
"${GNINA_BIN}" --score_only \
  -r 02_structures/pdb_sampled/ATXN2_Nterm_45Q_sampled.pdb \
  -l 03_warheads/docked_poses/pathwayA_docked_45Q_poses.sdf \
  --cnn_scoring rescore \
  --device 0 \
  -o 03_warheads/docked_poses/gnina_rescored/pathwayA_45Q_gnina_rescored.sdf

echo "[*] Rescoring Pathway B docked poses against ATXN2_LSm_LSmAD_WT_sampled.pdb..."
"${GNINA_BIN}" --score_only \
  -r 02_structures/pdb_sampled/ATXN2_LSm_LSmAD_WT_sampled.pdb \
  -l 03_warheads/docked_poses/pathwayB_docked_LSmAD_poses.sdf \
  --cnn_scoring rescore \
  --device 0 \
  -o 03_warheads/docked_poses/gnina_rescored/pathwayB_LSmAD_gnina_rescored.sdf

echo "[+] Gnina 3D-CNN rescoring complete."
