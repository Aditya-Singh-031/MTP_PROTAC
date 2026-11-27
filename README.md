# Deep Learning-Guided PROTAC Design for Targeting Proteins Implicated in Neurodegeneration (Ataxin-2)

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](envs/protac_chem.yml)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.3.0%20%2B%20CUDA%2011.8-EE4C2C?logo=pytorch&logoColor=white)](envs/protac_dl.yml)
[![OpenMM](https://img.shields.io/badge/OpenMM-8.6-2C7BB6)](envs/protac_md.yml)
[![RDKit](https://img.shields.io/badge/RDKit-2026.03-green)](envs/protac_chem.yml)
[![DeepChem](https://img.shields.io/badge/DeepChem-%E2%89%A52.7.1-orange)](envs/protac_chem.yml)
[![Integrity Audit](https://img.shields.io/badge/Integrity%20Audit-6%2F6%20Passing-brightgreen)](tests/audit_pipeline_integrity.py)
[![Pyrefly](https://img.shields.io/badge/Pyrefly-0%20Errors-brightgreen)](pyrefly.toml)

**Major Technical Project (MTP)**, B.Tech in Bioengineering, Indian Institute of Technology Mandi.
**Author:** Aditya Kumar Singh

An end-to-end, audit-verified computational pipeline (**Modules 0-6, Steps 01-31**) that designs CNS-penetrant, CRBN-recruiting PROTACs against **Ataxin-2 (ATXN2, UniProt `Q99700`)**, a modifier of spinocerebellar ataxia type 2 (SCA2) and ALS. The pipeline couples sequence engineering, structure prediction, pocket detection, warhead docking, combinatorial PROTAC assembly, deep-learning scoring, OpenMM ternary-complex modelling, CRL4-E2 ubiquitination geometry and mass-action degradation kinetics.

> [!IMPORTANT]
> Every number in this README is read from a table in this repository. All results are **in-silico predictions**. Nothing here is wet-lab data. See [Methods Actually Executed vs. Planned](#7-methods-actually-executed-vs-planned-and-honest-limitations) before citing any figure.

---

## Contents

1. [Scientific Problem and Dual-Pathway Strategy](#1-scientific-problem-and-dual-pathway-strategy)
2. [End-to-End Pipeline Architecture](#2-end-to-end-pipeline-architecture)
3. [Module-by-Module Technical Breakdown](#3-module-by-module-technical-breakdown)
4. [Key Quantitative Results and Structure-Guided Lead Discovery](#4-key-quantitative-results-and-structure-guided-lead-discovery)
5. [Visual Results Gallery](#5-visual-results-gallery)
6. [Repository Structure, Installation, Reproducibility and HPC](#6-repository-structure-installation-reproducibility-and-hpc-execution)
7. [Methods Actually Executed vs. Planned, and Honest Limitations](#7-methods-actually-executed-vs-planned-and-honest-limitations)
8. [Author and Academic Attribution](#8-author-and-academic-attribution)

---

## 1. Scientific Problem and Dual-Pathway Strategy

ATXN2 carries an N-terminal polyglutamine (polyQ) tract. Expansion to roughly 33 or more glutamines causes SCA2, and intermediate expansions (27-33Q) are an ALS risk factor. Lowering ATXN2 is therefore therapeutically attractive, but total depletion is risky because its paralog **ATXN2L (`Q8WWM7`)** is essential. Two complementary degrader strategies are evaluated:

| | **Pathway A: Allele-Selective** | **Pathway B: Paralog-Selective** |
| :--- | :--- | :--- |
| **Goal** | Degrade expanded `SCA2_45Q` (1,335 aa) while sparing wild-type `WT_22Q` (1,312 aa; native `Q99700` has 23Q, 1,313 aa) and intermediate `ALS_31Q` (1,321 aa) | Degrade total ATXN2 while sparing the essential paralog ATXN2L |
| **Target region** | Expanded polyQ beta-hairpin groove (residues 140-235 construct) | Conserved structured cleft in the `LSm/LSm-AD` domain (residues 254-475) |
| **Warhead scaffolds** | `PA_BZT`, `PA_FLV`, `PA_PYR`, `PA_BZO` (and 4 others) | `PB_QNZ`, `PB_IQN`, `PB_IND` (and 5 others) |
| **Selectivity must come from** | Ternary-complex cooperativity or oligomeric states, since monomeric polyQ has no deep pocket (P2Rank: 0 pockets) | Ternary-complex cooperativity and ubiquitination geometry, since the LSm cleft is conserved in ATXN2L |

---

## 2. End-to-End Pipeline Architecture

```mermaid
flowchart TB
    subgraph M0["Module 0 - Steps 01-04 - Environments and Benchmarks"]
        direction TB
        S01["Three Conda environments<br/>protac_chem, protac_dl, protac_md"]
        S03["RCSB crystal benchmarks<br/>6BOY CRBN-DDB1-dBET6<br/>5T35 VHL-MZ1-BRD4"]
        S04["Target curation<br/>UniProt Q99700 ATXN2<br/>Q8WWM7 ATXN2L"]
        S01 --> S03 --> S04
    end

    subgraph M1["Module 1 - Steps 05-09 - Sequences"]
        direction TB
        S05["Construct engineering<br/>WT_22Q, ALS_31Q, SCA2_45Q<br/>exact polyQ lengths"]
        S06["Metapredict V3 and localCIDER<br/>IDR and CDR profiling"]
        S07["Curated homolog audit<br/>Smith-Waterman BLOSUM62"]
        S08["ESM-2 embeddings"]
        S09["Surface lysine mapping"]
        S05 --> S06 --> S07 --> S08 --> S09
    end

    subgraph M2["Module 2 - Steps 10-14 - Structures and Pockets"]
        direction TB
        S10["AlphaFold DB and ESMFold<br/>all-atom 3D structures"]
        S11["OpenMM amber14-all GBn2<br/>minimization and 1 ns sampling"]
        S12["ATXN2 vs ATXN2L<br/>3D structural divergence"]
        S13["P2Rank 2.5.1<br/>pockets and voxel cavity volumes"]
        S14["Shrake-Rupley lysine SASA"]
        S10 --> S11 --> S12 --> S13 --> S14
    end

    subgraph M3["Module 3 - Steps 15-18c - Warheads"]
        direction TB
        S15["Warhead library<br/>240 compounds, 16 scaffolds"]
        S16["MoleculeNet BBBP random forest<br/>CNS MPO, PAINS, exit vector<br/>138 of 240 pass"]
        S17["AutoDock Vina 1.2.7<br/>544 differential dockings"]
        S18["Selectivity ranking<br/>PROTAC-DB benchmark<br/>0-1000Q polyQ profiling"]
        S15 --> S16 --> S17 --> S18
    end

    subgraph M4["Module 4 - Steps 19-22 - PROTAC Assembly"]
        direction TB
        S19["E3 recruiters<br/>CRBN Len and Pom, VHL VH032, IAP"]
        S20["Graph-level assembly<br/>10 warheads x 4 E3 x 30 linkers<br/>1,200 PROTACs"]
        S21["CNS bRo5 and SAS gating<br/>51 clean candidates"]
        S22["20 paired N-methyl glutarimide<br/>Dead-PROTAC controls"]
        S19 --> S20 --> S21 --> S22
    end

    subgraph M5["Module 5 - Steps 23-26 - Deep Learning Scoring"]
        direction TB
        S23["Multimodal tensor encoding"]
        S24["Pretrained DeepPROTACs and SE3-PROTACs<br/>PROTAC-DB LightGBM and MLP<br/>scaffold cross-validation"]
        S25["Consensus Top-5 leads"]
        S26["20-control ablation check"]
        S23 --> S24 --> S25 --> S26
    end

    subgraph M6["Module 6 - Steps 27-31 - Ternary Physics and Kinetics"]
        direction TB
        S27["Step 27: ATXN2-PROTAC-CRBN ternary assembly<br/>OpenMM amber14-all + OpenFF-2.1.0 + GBn2"]
        RERANK{{"Structure-guided re-ranking<br/>2D-ML rank 2 becomes 3D rank 1<br/>PROTAC_0031 and PROTAC_0753"}}
        S28["Steps 28 and 28b: CRL4-DDB1-CUL4A-RBX1-E2<br/>RCSB 2HYE ubiquitination geometry"]
        S29["Step 29: OpenMM ternary MD<br/>250 ps local validation"]
        S30["Step 30: three-body mass-action ODE<br/>Douglass et al. PK/PD kinetics"]
        S31["Step 31: full-length 1,313-1,335 aa<br/>holocomplex steric audit"]
        S27 --> RERANK --> S28 --> S29 --> S30 --> S31
    end

    subgraph CC["Cross-Cutting Tracks"]
        direction TB
        TEST["Red-team integrity suite<br/>tests/audit_pipeline_integrity.py<br/>6 of 6 gates"]
        HPC["SLURM production scripts<br/>hpc_jobs/"]
    end

    S04 --> S05
    S09 --> S10
    S14 --> S15
    S18 --> S19
    S22 --> S23
    S26 --> S27
    TEST -.->|"verifies PDB, CSV, SDF, FASTA outputs"| M6
    HPC -.->|"Gnina rescoring, Boltz-1 co-folding, 50 ns MD"| M6
```

---

## 3. Module-by-Module Technical Breakdown

| Module | Steps | Core Methods and Tools | Key Outputs |
| :--- | :---: | :--- | :--- |
| **0. Benchmarks** | 01-04 | Three Conda environments ([`protac_chem`](envs/protac_chem.yml), [`protac_dl`](envs/protac_dl.yml), [`protac_md`](envs/protac_md.yml)); RCSB `6BOY` (CRBN chain B, DDB1 chain A) and `5T35` (VHL chain D); RDKit baseline descriptors | [`00_prepare_benchmarks.py`](00_benchmarks/00_prepare_benchmarks.py), [`00_run_baseline_demo.py`](00_benchmarks/00_run_baseline_demo.py), [`5T35.pdb`](00_benchmarks/5T35.pdb), [`6BOY.pdb`](00_benchmarks/6BOY.pdb), [`2HYE.pdb`](00_benchmarks/2HYE.pdb) |
| **1. Sequences** | 05-09 | UniProt REST; exact polyQ splicing; Metapredict V3 and localCIDER; Smith-Waterman (BLOSUM62) against curated human homologs; Meta ESM-2 embeddings; lysine ubiquitination-motif map | [`fasta_constructs/`](01_sequences/fasta_constructs) (22Q = 1,312 aa, 31Q = 1,321 aa, 45Q = 1,335 aa), [`tables/`](01_sequences/tables), [`esm2_embeddings/`](01_sequences/esm2_embeddings) |
| **2. Structures** | 10-14 | AlphaFold DB models; ESMFold for exact 31Q/45Q constructs; OpenMM `amber14-all` + GBn2 minimization and 1 ns sampling; Zhang-Skolnick TM-score; P2Rank 2.5.1 with 1.0 A voxel cavity volumes; Biopython Shrake-Rupley SASA | [`pdb_sampled/`](02_structures/pdb_sampled), [`pocket_coordinates.json`](02_structures/pockets/pocket_coordinates.json), [`step13_detected_pockets.csv`](02_structures/tables/step13_detected_pockets.csv), [`step14_lysine_3d_sasa_audit.csv`](02_structures/tables/step14_lysine_3d_sasa_audit.csv) |
| **3. Warheads** | 15-18c | 240-compound library (16 scaffolds x 15); scikit-learn random forest trained on MoleculeNet BBBP (5-fold Bemis-Murcko scaffold CV); Pfizer CNS MPO; RDKit PAINS/Brenk; AutoDock Vina 1.2.7 (`exhaustiveness=16`); PROTAC-DB cross-check; Metapredict across 0-1000Q | [`step16_filtered_warheads.csv`](03_warheads/tables/step16_filtered_warheads.csv), [`step17_warhead_docking_scores.csv`](03_warheads/tables/step17_warhead_docking_scores.csv), [`step18_top10_warhead_leads.csv`](03_warheads/tables/step18_top10_warhead_leads.csv) |
| **4. Linkers / E3** | 19-22 | Full-domain E3 pockets (CRBN `6BOY`, VHL `5T35`, XIAP BIR3 `4KMN`); RDKit reaction-graph assembly (no SMILES string concatenation); CNS bRo5 and Ertl SAS gating; SMARTS-built N-methyl glutarimide controls | [`step19_e3_ligase_panel.csv`](04_linkers/tables/step19_e3_ligase_panel.csv), [`step20_generated_protacs_raw.csv`](04_linkers/tables/step20_generated_protacs_raw.csv), [`step21_protac_candidates_clean.csv`](04_linkers/tables/step21_protac_candidates_clean.csv), [`step22_dead_protac_negative_controls.csv`](04_linkers/tables/step22_dead_protac_negative_controls.csv) |
| **5. DL scoring** | 23-26 | Official pretrained DeepPROTACs and SE(3)-PROTACs (CUDA); ESM-2 8M embeddings; PROTAC-DB LightGBM and PyTorch MLP (5-fold scaffold CV); Platt calibration; ablation against Dead-PROTACs | [`step24_protacdb_cv_metrics.csv`](05_dl_scoring/tables/step24_protacdb_cv_metrics.csv), [`step25_top5_final_protac_leads.csv`](05_dl_scoring/tables/step25_top5_final_protac_leads.csv), [`top5_final_protac_leads.sdf`](05_dl_scoring/top5_final_protac_leads.sdf), [`step26_ablation_control_verification.csv`](05_dl_scoring/tables/step26_ablation_control_verification.csv) |
| **6. Ternary physics** | 27-31 | CRBN Tri-Trp-seated ternary assembly; OpenMM 8.6 `amber14-all` + OpenFF-2.1.0 + GBn2; RCSB `2HYE` CRL4 alignment (808 shared DDB1 C-alpha, RMSD 1.17 A); local OpenMM MD; Douglass three-body mass-action ODE; full-length holocomplex sweeps stratified by pLDDT | [`step27_ternary_complex_metrics.csv`](06_ternary/tables/step27_ternary_complex_metrics.csv), [`step28_ubiquitination_geometry_audit.csv`](06_ternary/tables/step28_ubiquitination_geometry_audit.csv), [`step29_ternary_md_50ns_metrics.csv`](06_ternary/tables/step29_ternary_md_50ns_metrics.csv), [`step30_kinetic_pkpd_summary.csv`](06_ternary/tables/step30_kinetic_pkpd_summary.csv), [`step31_fulllength_holocomplex_steric_audit.csv`](06_ternary/tables/step31_fulllength_holocomplex_steric_audit.csv) |
| **Verification** | all | Six-gate red-team suite; Pyrefly static typing; SHA-256 manifest | [`audit_pipeline_integrity.py`](tests/audit_pipeline_integrity.py), [`REMEDIATION_SUMMARY.md`](docs/REMEDIATION_SUMMARY.md), [`FORENSIC_AUDIT_REPORT.md`](docs/FORENSIC_AUDIT_REPORT.md), [`post_remediation_audit.json`](docs/post_remediation_audit.json) |

---

## 4. Key Quantitative Results and Structure-Guided Lead Discovery

### 4.1 Screening and Filtering Funnel

| Stage | Step | Count | Detail |
| :--- | :---: | :---: | :--- |
| Warhead library | 15 | **240** | 120 Pathway A + 120 Pathway B; 16 scaffolds x 15 |
| CNS gate (BBBP, MPO, PAINS, exit vector) | 16 | **138** | 65 Pathway A + 73 Pathway B; BBBP random forest scaffold-CV AUROC 0.9060 +/- 0.0222 |
| Native Vina dockings | 17 | **544** | Pathway A: 65 warheads x 5 receptors; Pathway B: 73 warheads x 3 receptors |
| Combinatorial PROTACs | 20 | **1,200** | 10 warheads x 4 E3 ligands x 30 linkers (600 per pathway); 0 esters, 0 acyclic imides |
| CNS bRo5 + SAS gate | 21 | **51** | 33 Pathway A + 18 Pathway B (see below) |
| Dead-PROTAC controls | 22 | **20** | Each: +14.03 Da, mean -8.79 A² TPSA, -1 HBD |
| ML consensus leads | 25 | **5** | 3 Pathway A + 2 Pathway B |
| Structure-guided promotion | 27, 30 | **2** | `PROTAC_0031` (A) and `PROTAC_0753` (B) |

**Step 21 gate:** `MW <= 920`, `cLogP <= 6.50`, `TPSA <= 160`, `SAS <= 4.50`, no esters or acyclic imides. All 51 survivors have 0 PAINS alerts, but every one carries at least one RDKit Brenk structural alert (advisory only, not used as a hard filter). The 51 survivors span MW 632.68-871.05 Da (max cLogP 6.32, max TPSA 159.94 A², max SAS 4.13). **All survivors are CRBN-based** (48 lenalidomide `E3_CRBN_LEN`, 3 pomalidomide `E3_CRBN_POM`); the VHL and IAP recruiters did not pass the CNS/TPSA gate. Linker families: 25 alkyl, 22 `CNS_Rigid`, 4 PEG.

### 4.2 Top Warheads (AutoDock Vina 1.2.7, `step18_top10_warhead_leads.csv`)

| Warhead | Pathway | CNS MPO | BBBP prob. | dG primary (kcal/mol) | dG ALS 31Q | dG WT 22Q | dG off-target | Fold selectivity |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `PA_FLV_055` | A | 3.64 | 0.775 | -5.49 (45Q) | -6.41 | -5.68 | -5.82 (HTT) | 0.73 |
| `PA_PYR_100` | A | 5.14 | 0.842 | -4.92 (45Q) | -5.88 | -5.23 | -5.63 (HTT) | 0.60 |
| `PB_IQN_117` | B | 4.22 | 0.722 | -6.62 (LSm-AD) | n/a | n/a | -7.47 (ATXN2L) | 0.25 |
| `PB_IQN_113` | B | 4.25 | 0.690 | -6.26 (LSm-AD) | n/a | n/a | -7.05 (ATXN2L) | 0.28 |

> [!NOTE]
> **Binary docking alone shows no selectivity.** Pathway A warheads bind `WT_22Q` as well as or better than `45Q` (fold selectivity below 1), and the Pathway B isoquinolines bind ATXN2L more strongly than LSm-AD. This is expected for a disordered monomeric polyQ tract (P2Rank detects **0 pockets** on 45Q, 31Q and 22Q; the LSm-AD domain has 1 pocket, probability 0.057, 757 A³) and a conserved LSm cleft. It is the reason selectivity is pursued through **ternary-complex cooperativity** in Module 6.

### 4.3 Step 25 ML Consensus Leads (2D / sequence ML)

| Lead | PROTAC | Pathway | Warhead + Linker + E3 | MW (Da) | cLogP | TPSA (A²) | SAS | Ensemble P(deg) |
| :--- | :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: |
| `LEAD_1_PathA` | `PROTAC_0516` | A | `PA_PYR_100 + LNK_ALK_06 + E3_CRBN_LEN` | 720.80 | 5.71 | 159.57 | 3.57 | 0.517 |
| `LEAD_2_PathA` | `PROTAC_0031` | A | `PA_FLV_055 + LNK_ALK_01 + E3_CRBN_LEN` | 686.70 | 5.77 | 154.89 | 3.45 | 0.485 |
| `LEAD_3_PathA` | `PROTAC_0054` | A | `PA_FLV_055 + LNK_RIG_24 + E3_CRBN_LEN` | 710.72 | 5.78 | 154.89 | 3.73 | 0.480 |
| `LEAD_4_PathB` | `PROTAC_0633` | B | `PB_IQN_117 + LNK_ALK_03 + E3_CRBN_LEN` | 700.80 | 5.15 | 157.88 | 3.77 | 0.362 |
| `LEAD_5_PathB` | `PROTAC_0753` | B | `PB_IQN_113 + LNK_ALK_03 + E3_CRBN_LEN` | 660.73 | 4.80 | 157.88 | 3.44 | 0.353 |

The underlying PROTAC-DB models are only modestly discriminative (5-fold scaffold-CV out-of-fold AUROC: LightGBM 0.6836, MLP 0.6699; Platt-calibrated SE(3)-PROTACs 0.6322 on N=60; DC50 and Dmax regressors have negative R²). On all 20 Dead-PROTAC pairs the Active score exceeded the Dead score, but only by 0.012-0.023 (mean 0.0168), so **the 2D ML ranking is a weak prior, not a verdict**. This is why 3D physics re-ranks the leads.

### 4.4 Structure-Guided Lead Re-Ranking (Step 25 ML -> Step 27 OpenMM -> Step 30 ODE)

Step 27 (`step27_ternary_complex_metrics.csv`):

| Complex | PROTAC | Total BSA (A²) | PPI BSA (A²) | dG PPI (kcal/mol) | OpenMM GBn2 (kcal/mol) | alpha | Ternary Kd (nM) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `LEAD_1_PathA_45Q` | `PROTAC_0516` | 706.1 | 145.8 | -2.42 | -60.41 | 1.48 | 229,626.8 |
| **`LEAD_2_PathA_45Q`** | **`PROTAC_0031`** | **1,010.2** | **442.2** | **-17.80** | **-79.56** | **17.99** | **7,537.2** |
| `LEAD_3_PathA_45Q` | `PROTAC_0054` | 640.1 | 172.6 | -3.70 | -57.65 | 1.82 | 74,502.3 |
| `LEAD_4_PathB_LSmAD` | `PROTAC_0633` | 895.6 | 353.5 | +1.27 | -63.35 | 0.81 | 26,432.8 |
| **`LEAD_5_PathB_LSmAD`** | **`PROTAC_0753`** | **924.2** | **441.9** | **-17.48** | **-70.39** | **17.08** | **2,274.5** |
| `CTRL_LEAD1_WT22Q` | `PROTAC_0516` | 338.9 | 0.0 | +1.48 | -36.43 | 0.79 | 259,653.9 |
| `CTRL_LEAD4_ATXN2L` | `PROTAC_0633` | 371.4 | 18.3 | +3.24 | -40.22 | 0.59 | 9,175.4 |

Step 30 (`step30_kinetic_pkpd_summary.csv`; 24 h, 0.1 nM to 100 uM, `[POI]0 = 100 nM`, `[CRBN] = 500 nM`):

| Condition | PROTAC | Step 25 rank | Step 27 3D rank | alpha | Analytical SS DC50 (nM) | 24 h ODE DC50 (nM) | Dmax (%) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`PROTAC_0031` -> SCA2 45Q** | `PROTAC_0031` | 2 (Path A) | **1 (Path A)** | **17.99** | **122.70** | **146.65** | **85.03** |
| `PROTAC_0054` -> SCA2 45Q | `PROTAC_0054` | 3 (Path A) | 2 (Path A) | 1.82 | n/a | n/a | 26.47 |
| `PROTAC_0516` -> SCA2 45Q | `PROTAC_0516` | 1 (Path A) | 3 (Path A) | 1.48 | n/a | n/a | 5.33 |
| `PROTAC_0031` -> WT 22Q (control) | `PROTAC_0031` | control | control | 0.79 | n/a | n/a | 5.84 |
| **`PROTAC_0753` -> ATXN2 LSm-AD** | `PROTAC_0753` | 2 (Path B) | **1 (Path B)** | **17.08** | **34.93** | **41.42** | **94.15** |
| `PROTAC_0633` -> ATXN2 LSm-AD | `PROTAC_0633` | 1 (Path B) | 2 (Path B) | 0.81 | 679.02 | 997.90 | 54.38 |
| `PROTAC_0753` -> ATXN2L (control) | `PROTAC_0753` | control | control | 0.59 | n/a | n/a | 37.99 |
| `PROTAC_0633` -> ATXN2L (control) | `PROTAC_0633` | control | control | 0.59 | 544.50 | 775.13 | 53.68 |
| `DEAD_PROTAC_0031` -> SCA2 45Q | N-Me glutarimide | neg. control | neg. control | 0.001 | n/a | n/a | 0.00 |
| `DEAD_PROTAC_0753` -> LSm-AD | N-Me glutarimide | neg. control | neg. control | 0.001 | n/a | n/a | 0.00 |

**Outcome.** The two ML rank-1 picks fail in the kinetic model: `PROTAC_0516` (alpha 1.48) reaches only 5.33 % Dmax, and `PROTAC_0633` (alpha 0.81) is **non-selective** (54.38 % on LSm-AD vs 53.68 % on ATXN2L). The 3D-promoted compounds restore selectivity. `PROTAC_0031` reaches 85.03 % Dmax (WT 22Q: 5.84 %), and `PROTAC_0753` reaches 94.15 % Dmax (ATXN2L: 37.99 %). Both N-methylated Dead-PROTACs give 0.00 % degradation. DC50 is reported only where Dmax is at least 50 % (`n/a` otherwise).

### 4.5 CRL4-E2 Ubiquitination Reach, OpenMM MD and Full-Length Holocomplex (Steps 28-31)

**Step 28:** `2HYE` CRL4-DDB1-CUL4A-RBX1 aligned onto `6BOY` DDB1 (808 shared C-alpha, RMSD 1.17 A), then E2~Ub-to-lysine NZ distances per complex.

| Complex | Lysines | In 10-25 A direct zone | In 10-65 A CRL4 sweep | Closest lysine (A) |
| :--- | :---: | :---: | :---: | :---: |
| `LEAD_1_PathA_45Q` | 2 | 0 | 1 | 60.73 (K197) |
| `LEAD_2_PathA_45Q` (`PROTAC_0031`) | 2 | 0 | 2 | 41.40 (K197) |
| `LEAD_3_PathA_45Q` | 2 | 0 | 1 | 34.13 (K197) |
| `LEAD_4_PathB_LSmAD` | 15 | 4 | 10 | 18.11 (K285) |
| `LEAD_5_PathB_LSmAD` (`PROTAC_0753`) | 15 | 1 | **15** | 24.12 (K470) |

For `PROTAC_0031`, K197 (41.40 A) sits inside the 10-65 A CRL4 sweep zone. For `PROTAC_0753`, K470 (24.12 A) is inside the 10-25 A direct-transfer zone and all 15 lysines fall within the 10-65 A sweep.

**Step 29** (local OpenMM 8.6, GBn2, 310 K, 50 ps equilibration + 250 ps production, 25 frames; `step29_ternary_md_50ns_metrics.csv`):

| System | Mean backbone RMSD (A) | Mean GBn2 dE (kcal/mol) | Mean polar contacts |
| :--- | :---: | :---: | :---: |
| `LEAD1_ATXN2_45Q_CRBN` | 4.05 +/- 1.75 | -93.87 | 10.84 |
| `CTRL_LEAD1_WT22Q_CRBN` | 4.82 +/- 1.92 | -58.93 | 4.08 |
| `LEAD4_ATXN2_LSmAD_CRBN` | 4.16 +/- 1.11 | -122.09 | 19.60 |
| `CTRL_LEAD4_ATXN2L_CRBN` | 5.75 +/- 1.83 | -90.82 | 8.92 |

The MD systems use the ML rank-1 compounds (`PROTAC_0516`, `PROTAC_0633`) and their matched controls. The 50 ns explicit-solvent runs are provided as [`run_step29_md.slurm`](hpc_jobs/run_step29_md.slurm) and have **not** been executed.

**Step 31** (full-length holocomplex, `step31_fulllength_holocomplex_steric_audit.csv`):

| Pathway | Linker span (A) | Clash-free cone vs. structured core (pLDDT >= 70) | Static IDR overlap (pLDDT < 50) |
| :--- | :---: | :---: | :---: |
| A (45Q, 1,335 aa) | 11.2 / 13.5 / 16.4 / 18.0 | **100.0 %** at every span | 90.3 / 72.2 / 69.4 / 63.9 % |
| B (LSm-AD, 1,313 aa) | 11.2 / 13.5 / 16.4 / 18.0 | **1.4 -> 5.6 -> 25.0 -> 29.2 %** | 100 % at every span |

Pathway B needs the extended 16.4-18.0 A linkers and IDR hinge opening to engage the structured LSm core. The exported full-length holocomplex PDBs are clash-free (no heavy-atom contacts under 1.5 A across chains A/B/C/L) in [`full_length_holocomplex_audit/`](06_ternary/full_length_holocomplex_audit).

---

## 5. Visual Results Gallery

All plots are in [`07_plots/`](07_plots); Steps 25-31 are exported at 300 DPI.

<table>
<tr>
<td width="50%"><b>Step 6.</b> IDR / CDR profile<br><img src="07_plots/step6_idr_cdr_profile.png" width="100%"></td>
<td width="50%"><b>Step 10.</b> AlphaFold / ESMFold pLDDT<br><img src="07_plots/step10_alphafold_3d_plddt.png" width="100%"></td>
</tr>
<tr>
<td><b>Step 13.</b> Pocket druggability (P2Rank)<br><img src="07_plots/step13_pocket_druggability_comparison.png" width="100%"></td>
<td><b>Step 14.</b> Lysine SASA and pocket distance<br><img src="07_plots/step14_lysine_3d_sasa_distance.png" width="100%"></td>
</tr>
<tr>
<td><b>Step 17.</b> Differential docking profiles (Vina)<br><img src="07_plots/step17_differential_docking_profiles.png" width="100%"></td>
<td><b>Step 18.</b> Selectivity gate<br><img src="07_plots/step18_selectivity_gate_volcano.png" width="100%"></td>
</tr>
<tr>
<td><b>Step 21.</b> CNS / SAS PROTAC filtering<br><img src="07_plots/step21_protac_cns_sas_filtering.png" width="100%"></td>
<td><b>Step 22.</b> Active vs. Dead-PROTAC structures<br><img src="07_plots/step22_active_vs_dead_protac_structures.png" width="100%"></td>
</tr>
<tr>
<td><b>Step 24.</b> DL ensemble predictions<br><img src="07_plots/step24_dl_ensemble_predictions.png" width="100%"></td>
<td><b>Step 25.</b> Top-5 consensus profile<br><img src="07_plots/step25_top5_consensus_profile.png" width="100%"></td>
</tr>
<tr>
<td><b>Step 26.</b> Ablation / control verification<br><img src="07_plots/step26_ablation_control_verification.png" width="100%"></td>
<td><b>Step 27.</b> Ternary BSA and OpenMM GBn2 energy<br><img src="07_plots/step27_ternary_bsa_cooperativity.png" width="100%"></td>
</tr>
<tr>
<td><b>Step 28.</b> CRL4-E2 ubiquitination geometry<br><img src="07_plots/step28_ubiquitination_geometry_audit.png" width="100%"></td>
<td><b>Step 29.</b> Ternary MD, 250 ps validation<br><img src="07_plots/step29_ternary_md_250ps_validation.jpg" width="100%"></td>
</tr>
<tr>
<td><b>Step 30a.</b> 24 h degradation time-course<br><img src="07_plots/step30a_timecourse_protein_reduction.png" width="100%"></td>
<td><b>Step 30b.</b> Dose-response and hook effect<br><img src="07_plots/step30b_doseresponse_hook_effect.png" width="100%"></td>
</tr>
<tr>
<td><b>Step 31.</b> Full-length holocomplex steric audit<br><img src="07_plots/step31_fulllength_holocomplex_steric_audit.png" width="100%"></td>
<td><b>Step 25.</b> Top-5 final PROTAC structures<br><img src="07_plots/step25_top5_final_protac_structures.png" width="100%"></td>
</tr>
</table>

---

## 6. Repository Structure, Installation, Reproducibility and HPC Execution

### 6.1 Directory Structure

```text
MTP_ATXN2_PROTAC/
├── 00_benchmarks/        # Module 0: 5T35 / 6BOY / 2HYE crystal benchmarks, baseline demo
├── 01_sequences/         # Module 1: fasta_constructs/, scripts/ (steps 5-9), tables/, esm2_embeddings/
├── 02_structures/        # Module 2: pdb_raw/, pdb_sampled/, pockets/ (P2Rank), trajectories/, scripts/ (steps 10-14), tables/
├── 03_warheads/          # Module 3: scripts/ (steps 15-18c), tables/, docked_poses/
├── 04_linkers/           # Module 4: scripts/ (steps 19-22), tables/, e3_pockets/
├── 05_dl_scoring/        # Module 5: scripts/ (steps 23-26), tables/, top5_final_protac_leads.sdf
├── 06_ternary/           # Module 6: scripts/ (steps 27-31 + ternary_physics_utils.py),
│                         #   tables/, pdb_complexes/, full_3body_pdb_verified/,
│                         #   full_length_holocomplex_audit/, md_trajectories/, pymol_renders/
├── 07_plots/             # Publication figures for every step
├── envs/                 # protac_chem.yml, protac_dl.yml, protac_md.yml
├── hpc_jobs/             # run_step17_gnina_rescore.slurm, run_cofolding_boltz.slurm, run_step29_md.slurm
├── tests/                # audit_pipeline_integrity.py (6-gate red-team suite)
├── docs/                 # FORENSIC_AUDIT_REPORT.md, REMEDIATION_SUMMARY.md, post_remediation_audit.json
├── MTP-1 mideval/        # Mid-evaluation slides and AlphaFold visuals
└── pyrefly.toml          # Static type-checker configuration
```

`models/` (pretrained DeepPROTACs, SE(3)-PROTACs, DegradeMaster and DiffPROTACs checkpoints and code), `tools/` (AutoDock Vina 1.2.7 binary, P2Rank 2.5.1), `00_benchmarks/zenodo_protacdb/` and `03_warheads/vina_work/` are **git-ignored**. Obtain the checkpoints from the upstream model repositories, place the Vina binary at `tools/vina/vina.exe` and P2Rank under `tools/p2rank/p2rank_2.5.1/` (needs JDK 21).

### 6.2 Installation

Three environments are used because the CUDA PyTorch stack and the OpenMM/OpenFF stack have conflicting pins:

```bash
conda env create -f envs/protac_chem.yml   # RDKit, DeepChem, Biopython, scikit-learn, pytest   (steps 03-07, 12-22, 30; audit suite)
conda env create -f envs/protac_dl.yml     # PyTorch 2.3.0+cu118, PyG 2.5.2, ESM, LightGBM, Metapredict (steps 08, 23-26, 31)
conda env create -f envs/protac_md.yml     # OpenMM >= 8.6, OpenFF 0.18, PDBFixer, MDAnalysis (steps 10-11, 19, 27-29)

conda activate protac_chem                 # switch directly with `conda activate <env>`; run bare `conda deactivate` (no arguments) to leave
```

On Windows, set `KMP_DUPLICATE_LIB_OK=TRUE` before running scripts that load both MKL and OpenBLAS. Steps 29 may additionally require `<env>\Library\bin` on `PATH`.

### 6.3 Reproducing Results and Running the Integrity Suite

```bash
# Re-run a step (each script derives its own paths from __file__)
python 06_ternary/scripts/step27_ternary_complex_docking.py
python 06_ternary/scripts/step30_kinetic_pkpd_western_blot.py

# Regenerate figures only, from existing tables
python 06_ternary/scripts/step27_ternary_complex_docking.py --replot-only
python 06_ternary/scripts/step29_ternary_md_stability_50ns.py --replot-only
python 06_ternary/scripts/step31_fulllength_holocomplex_steric_audit.py --replot-only

# Red-team scientific integrity suite: 6 gates (PDB geometry, E3/holocomplex identity,
# ternary sterics, anti-proxy statistics, medicinal chemistry, polyQ length fidelity)
pytest -v tests/audit_pipeline_integrity.py
python tests/audit_pipeline_integrity.py --json docs/post_remediation_audit.json

# Static type check (all scripts)
pyrefly check
```

> [!TIP]
> Run the audit suite in `protac_chem`. Intermittent Windows access-violation crashes were observed when Biopython's parser ran under `protac_dl`.
> [`pyrefly.toml`](pyrefly.toml) pins `python-interpreter-path` to a local Windows path. Edit it to your own interpreter before running `pyrefly check`.

**Audit status:** `6/6` gates pass with `0` failures and `2` informational warnings (crystallographic DDB1 has 808 of 1,140 residues resolved because of native disordered loops). The pre-remediation baseline was `0/6` with `305` failures; see [`FORENSIC_AUDIT_REPORT.md`](docs/FORENSIC_AUDIT_REPORT.md) and [`REMEDIATION_SUMMARY.md`](docs/REMEDIATION_SUMMARY.md) (includes a SHA-256 provenance manifest).

### 6.4 HPC Execution (SLURM)

Three jobs cover workloads that exceed the local 8 GB RTX 4060 laptop GPU or need Linux-only binaries. They use a generic `--partition=gpu` and have **not been executed**. Adjust partition, GPU type and conda activation to your cluster (for example, the PARAM Himalaya cluster at IIT Mandi):

```bash
sbatch hpc_jobs/run_step17_gnina_rescore.slurm   # 1 GPU,  2 h:  Gnina CNN rescoring of the Vina poses (needs a gnina binary)
sbatch hpc_jobs/run_cofolding_boltz.slurm        # A100, 6 h:  Boltz-1 all-atom ternary co-folding of the 5 leads + 2 controls
sbatch hpc_jobs/run_step29_md.slurm              # A100 array 0-3, 24 h:  50 ns explicit-solvent (TIP3P, 0.15 M NaCl) OpenMM MD
```

Logs are written to `hpc_jobs/logs/`.

---

## 7. Methods Actually Executed vs. Planned, and Honest Limitations

### 7.1 What was run vs. what the original design called for

| Planned in design | What the repository actually does |
| :--- | :--- |
| AlphaFold 3 and PDBFixer 3D structures | AlphaFold DB models (cropped, unscaled) plus ESMFold for exact 31Q/45Q constructs, then OpenMM minimization |
| P2Rank + fpocket consensus | **P2Rank 2.5.1 only**, plus a 1.0 A voxel cavity volume; fpocket was not run |
| `DeepChem` BBBP model | scikit-learn random forest trained on the MoleculeNet BBBP dataset (DeepChem is installed in `protac_chem`) |
| UniProt/BLAST homology audit | Smith-Waterman (BLOSUM62) against a **curated** human homolog panel, not proteome-wide BLASTp |
| AutoDock Vina / Gnina docking | Native **Vina 1.2.7** (544 dockings). Gnina CNN rescoring is an unexecuted SLURM job |
| 4-model DL consensus: DeepPROTACs, SE(3)-PROTACs, DegradeMaster, ProMeta | DeepPROTACs and SE(3)-PROTACs (official checkpoints) plus PROTAC-DB LightGBM and MLP. **DegradeMaster** (needs an unavailable PCA-30 protein encoder) and **ProMeta** (checkpoints not mirrored) were **not run and not mocked** |
| 50 ns ternary MD | 250 ps local GBn2 MD; 50 ns explicit-solvent script provided, not run |
| Boltz-1 co-folding | SLURM script provided, not run |

### 7.2 Limitations that affect interpretation of the headline results

1. **Cooperativity alpha is a heuristic, not a measurement.** Step 27 maps the OpenMM GBn2 protein-protein interaction energy to alpha as `alpha = exp(-clip(0.10 x dG_PPI, -2.2, 1.5) / 0.616)`. The 0.10 damping factor and the clip bounds are assumptions, so alpha is capped near 35.6. The ranking of `PROTAC_0031` and `PROTAC_0753` depends on this mapping and on one minimized pose per complex.
2. **Binary Kd values are Vina-derived estimates**, labelled `Apparent_Vina_1.2.7_Docking_Estimate_Not_Biochemical` in [`step18b_protacdb_crosscheck_activities.csv`](03_warheads/tables/step18b_protacdb_crosscheck_activities.csv). They are in the micromolar range and are not biochemical affinities.
3. **The Step 30 ODE is an in-silico mechanistic model.** `[CRBN]`, `Kd_E3`, the 14 h basal half-life, `k_ub,max = 6 h^-1`, the residence-time damping factor and the lysine-accessibility function are stated assumptions (documented in the script docstring), not fitted parameters. No Western blot or other synthetic assay imagery is produced.
4. **Some Step 30 controls reuse a sibling complex.** The WT 22Q control for `PROTAC_0031` uses the alpha and OpenMM energy of the `PROTAC_0516`/WT-22Q complex, and the ATXN2L control for `PROTAC_0753` uses those of the `PROTAC_0633`/ATXN2L complex, because no matched ternary complex was built for them.
5. **Step 29 MD does not cover the promoted leads.** It uses the ML rank-1 compounds and is only 250 ps, which supports stability and contact retention but is not a free-energy result.
6. **ML ranking is a weak prior** (OOF AUROC around 0.67-0.68; negative R² for DC50 and Dmax regression) and the Active-vs-Dead margin is small, because PROTAC-DB lacks matched N-methylated glutarimide decoys. The 3D CRBN Tri-Trp gating, not the 2D ML, carries the E3-dependence argument.
7. **Static full-length models** treat low-pLDDT regions as fixed snapshots (100 % IDR overlap for Pathway B), which is resolved by an explicit dihedral hinge opening rather than ensemble sampling.

### 7.3 Suggested experimental validation

NanoBRET CRBN engagement with matched Dead-PROTACs; TR-FRET or AlphaLISA ternary cooperativity (alpha) for `PROTAC_0031` and `PROTAC_0753`; HiBiT / quantitative immunoblot dose-response (DC50, Dmax) in SCA2 45Q vs. 22Q cells and ATXN2L counter-screen, with MLN4924 and MG132 rescue and an IMiD neosubstrate panel (GSPT1, IKZF1, SALL4); MDCK-MDR1 permeability and brain/plasma Kp,uu for the CNS-filtered leads.

---

## 8. Author and Academic Attribution

**Aditya Kumar Singh**
B.Tech in Bioengineering, Indian Institute of Technology Mandi (IIT Mandi)
Major Technical Project (MTP)

Third-party methods and data used under their respective licenses: AlphaFold DB, ESMFold, RCSB PDB (`6BOY`, `5T35`, `4KMN`, `2HYE`), UniProt, MoleculeNet BBBP, PROTAC-DB, AutoDock Vina, P2Rank, OpenMM, OpenFF, RDKit, Biopython, Metapredict, localCIDER, ESM-2, DeepPROTACs and SE(3)-PROTACs. The three-body ternary-complex mass-action formalism follows Douglass et al., *J. Am. Chem. Soc.* 2013, 135, 6092.
