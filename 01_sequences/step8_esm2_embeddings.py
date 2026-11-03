#!/usr/bin/env python3
"""
Module 1 - Step 8: ESM-2 (esm2_t33_650M_UR50D) Protein Language Model Analysis
Extracts real 1280-D Layer-33 ESM-2 embeddings for ATXN2 (22Q, 31Q, 45Q),
LSm-AD, and BLAST Off-Target controls. Saves .pt tensors for SE(3)-PROTACs.
"""

import os
import torch
import esm
import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from Bio import SeqIO
from sklearn.decomposition import PCA
from sklearn.metrics.pairwise import cosine_similarity

SEQ_DIR = os.path.expanduser("~/MTP_ATXN2_PROTAC/01_sequences")
EMB_DIR = os.path.join(SEQ_DIR, "esm2_embeddings")
PLOT_DIR = os.path.expanduser("~/MTP_ATXN2_PROTAC/07_plots")
os.makedirs(EMB_DIR, exist_ok=True)
os.makedirs(PLOT_DIR, exist_ok=True)

def collect_target_sequences():
    seq_list = []
    # Load Pathway A & B ATXN2 domain constructs
    for fname in [
        "ATXN2_PolyQ_Flank_WT_22Q.fasta",
        "ATXN2_PolyQ_Flank_ALS_31Q.fasta",
        "ATXN2_PolyQ_Flank_SCA2_45Q.fasta",
        "ATXN2_LSm_Domain.fasta",
        "ATXN2_LSm_AD_Domain.fasta",
        "ATXN2_LSm_LSmAD_Combined.fasta",
    ]:
        rec = next(SeqIO.parse(os.path.join(SEQ_DIR, fname), "fasta"))
        seq_list.append((rec.id, str(rec.seq)))

    # Load Off-Target Controls from Step 7
    offtarget_fasta = os.path.join(SEQ_DIR, "offtarget_controls.fasta")
    if os.path.exists(offtarget_fasta):
        for rec in SeqIO.parse(offtarget_fasta, "fasta"):
            seq_list.append((rec.id, str(rec.seq)))
    return seq_list

def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[*] Loading ESM-2 model (esm2_t33_650M_UR50D) on {device}...")
    model, alphabet = esm.pretrained.esm2_t33_650M_UR50D()
    batch_converter = alphabet.get_batch_converter()
    model = model.to(device)
    model.eval()

    data = collect_target_sequences()
    mean_embeddings = {}
    per_residue_embeddings = {}

    with torch.no_grad():
        for seq_id, seq_str in data:
            _, _, batch_tokens = batch_converter([(seq_id, seq_str)])
            batch_tokens = batch_tokens.to(device)
            results = model(batch_tokens, repr_layers=[33], return_contacts=False)
            # Token 0 is <cls>, Token len+1 is <eos>
            token_repr = results["representations"][33][0, 1 : len(seq_str) + 1].cpu()

            # Save .pt tensor for Module 5 SE(3)-PROTACs pipeline
            pt_path = os.path.join(EMB_DIR, f"{seq_id}.pt")
            torch.save({
                "id": seq_id,
                "sequence": seq_str,
                "per_residue_1280d": token_repr,
                "mean_pooled_1280d": token_repr.mean(dim=0)
            }, pt_path)

            mean_embeddings[seq_id] = token_repr.mean(dim=0).numpy()
            per_residue_embeddings[seq_id] = token_repr.numpy()
            print(f"[+] Extracted & saved 1280-D ESM-2 tensor: {seq_id} -> shape {tuple(token_repr.shape)}")

    # 1. Compute Cosine Similarity Matrix across all Targets & Off-Targets
    labels = list(mean_embeddings.keys())
    mat = np.vstack([mean_embeddings[k] for k in labels])
    cos_sim = cosine_similarity(mat)
    df_sim = pd.DataFrame(cos_sim, index=labels, columns=labels)
    df_sim.to_csv(os.path.join(SEQ_DIR, "esm2_cosine_similarity_matrix.csv"))

    # 2. Compute Residue-Level PCA on Flanking Residues (26 upstream + 25 downstream of PolyQ)
    # Upstream flank is indices [0:26], downstream flank is [-25:]
    flank_vectors = []
    flank_meta = []
    for variant in ["ATXN2_PolyQ_Flank_WT_22Q", "ATXN2_PolyQ_Flank_ALS_31Q", "ATXN2_PolyQ_Flank_SCA2_45Q"]:
        emb = per_residue_embeddings[variant]
        up_flank = emb[:26]     # aa 140-165
        down_flank = emb[-25:]  # 25 aa immediately following PolyQ
        combined_flank = np.vstack([up_flank, down_flank])
        flank_vectors.append(combined_flank)
        flank_meta.append((variant.replace("ATXN2_PolyQ_Flank_", ""), combined_flank.shape[0]))

    all_flanks = np.vstack(flank_vectors)
    pca = PCA(n_components=2)
    coords_2d = pca.fit_transform(all_flanks)

    # 3. Plot Cosine Similarity Heatmap + Flanking Residue Embedding Shift
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6.5), dpi=300)

    sns.heatmap(
        df_sim, annot=True, fmt=".3f", cmap="YlGnBu", ax=ax1,
        cbar_kws={"label": "Cosine Similarity"}
    )
    ax1.set_title("A. ESM-2 (1280-D) Target vs. Off-Target Similarity Matrix", fontweight="bold")
    ax1.tick_params(axis="x", rotation=40)

    idx = 0
    palette = {"WT_22Q": "#1f78b4", "ALS_31Q": "#ff7f00", "SCA2_45Q": "#e31a1c"}
    for var_label, count in flank_meta:
        sub_2d = coords_2d[idx : idx + count]
        idx += count
        ax2.scatter(sub_2d[:, 0], sub_2d[:, 1], label=f"{var_label} Flanking Residues", color=palette[var_label], alpha=0.8, s=40)

    # Connect corresponding flanking residues between WT_22Q and SCA2_45Q to show repeat-induced shift
    wt_2d = coords_2d[:51]
    sca2_2d = coords_2d[102:153]
    for i in range(51):
        ax2.plot([wt_2d[i, 0], sca2_2d[i, 0]], [wt_2d[i, 1], sca2_2d[i, 1]], color="gray", alpha=0.35, lw=0.8)

    ax2.set_title(
        f"B. ESM-2 Contextual Shift on PolyQ-Flanking Residues (22Q -> 45Q)\n"
        f"(PC1: {pca.explained_variance_ratio_[0]*100:.1f}%, PC2: {pca.explained_variance_ratio_[1]*100:.1f}%)",
        fontweight="bold"
    )
    ax2.set_xlabel("ESM-2 Principal Component 1")
    ax2.set_ylabel("ESM-2 Principal Component 2")
    ax2.legend()

    plt.tight_layout()
    out_plot = os.path.join(PLOT_DIR, "step8_esm2_embedding_analysis.png")
    plt.savefig(out_plot)
    print(f"\n[+] Saved ESM-2 Embedding Analysis Plot to: {out_plot}")

if __name__ == "__main__":
    main()