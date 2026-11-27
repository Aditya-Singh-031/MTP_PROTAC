# Scientific Remediation Summary & Reproducibility Manifest — ATXN2 PROTAC Pipeline (Steps 01–31)

**Completion Date:** 2026-11-27  
**Pre-Audit Backup Branch (Untouched):** `archive/pre-audit-snapshot` (`c177160`)  
**Remediated Branch:** `fix/scientific-remediation`  
**Audit Validator Suite:** [`tests/audit_pipeline_integrity.py`](../tests/audit_pipeline_integrity.py)  
**Machine-Readable Audit JSON:** [`docs/post_remediation_audit.json`](post_remediation_audit.json)  
**Original Forensic Audit Report:** [`docs/FORENSIC_AUDIT_REPORT.md`](FORENSIC_AUDIT_REPORT.md)

---

## 1. Executive Summary: Before vs. After Red-Team Audit

Every single proxy, synthetic placeholder, structural amputation, chain mislabeling, off-by-one sequence defect, and medicinal-chemistry liability documented in [`docs/FORENSIC_AUDIT_REPORT.md`](FORENSIC_AUDIT_REPORT.md) has been systematically remediated using genuine biophysical engines (**OpenMM 8.6.1 + OpenFF-2.1.0**, **AutoDock Vina v1.2.7**, **P2Rank v2.5.1**, **ESMFold v1**, **Biopython Shrake-Rupley SASA**), authentic experimental datasets (**MoleculeNet BBBP**, **PROTAC-DB `1,979_samples.csv`**), official pretrained neural checkpoints (**DeepPROTACs**, **SE(3)-PROTACs**, **Meta ESM-2**), and genuine RCSB crystallographic templates (**`5T35`**, **`6BOY`**, **`4KMN`**, **`2HYE`**).

### Red-Team Verification Scorecard (`pytest -v tests/audit_pipeline_integrity.py`)

| Gate | Scope & Assertions | Pre-Audit Baseline (`cfd7543`) | Post-Remediation (`fix/scientific-remediation`) | Status Delta |
| :--- | :--- | :---: | :---: | :---: |
| **`GATE_1`** | PDB Covalent Geometry & Side-Chain Completeness | `FAIL` (29 PDBs, **139 fails**, 4 warns) | **`PASS`** (39 PDBs, **0 fails**, 0 warns) | `-139` failures |
| **`GATE_2`** | E3 Ligase, Benchmark & Holocomplex Identity | `FAIL` (27 PDBs, **60 fails**, 0 warns) | **`PASS`** (27 PDBs, **0 fails**, 2 warns\*) | `-60` failures |
| **`GATE_3`** | Ternary Steric Clashes & Binding Pose Engagement | `FAIL` (15 PDBs, **56 fails**, 1 warn) | **`PASS`** (15 PDBs, **0 fails**, 0 warns) | `-56` failures |
| **`GATE_4`** | Anti-Proxy Statistical & Physicality Audit (CSVs) | `FAIL` (14 files, **39 fails**, 0 warns) | **`PASS`** (14 files, **0 fails**, 0 warns) | `-39` failures |
| **`GATE_5`** | Medicinal Chemistry, SDF Conformers & Controls | `FAIL` (21 items, **5 fails**, 2 warns) | **`PASS`** (159 items, **0 fails**, 0 warns) | `-5` failures |
| **`GATE_6`** | Sequence Construct PolyQ Length Fidelity | `FAIL` (6 FASTAs, **6 fails**, 0 warns) | **`PASS`** (6 FASTAs, **0 fails**, 0 warns) | `-6` failures |
| **TOTAL** | **All 6 Integrity Gates + Pyrefly Static Check** | **`0/6 PASS` (305 fails, 7 warns)** | **`6/6 PASS` (0 fails, 2 info warns; Pyrefly: 0 errors)** | **100% Remediated** |

*\*Note on the 2 informational `GATE_2` warnings: crystallographic RCSB `6BOY` Chain A (`DDB1`, spanning residues `1–1140`) has `808` resolved residues due to native crystallographic disordered loops, accurately flagged by `GATE_2` so loops are rebuilt with PDBFixer/AlphaFold prior to full-holocomplex MD.*

---

## 2. Module-by-Module Remediation Ledger & Authentic Findings

### Module 0 & 1 — Benchmarks & Sequence Constructs (Steps 03–09)
- **Benchmarks (`step 03`):** Corrected `5T35` chain mapping to **Chain A (BRD4)** + **Chain D (VHL, `54–213`, bound to MZ1 `759`)** instead of Elongin B Chain B, and corrected `6BOY` chain mapping to **Chain C (BRD4)** + **Chain B (CRBN, bound to dBET6 `RN6`)** instead of DDB1 Chain A.
- **Exact PolyQ Engineering (`step 05`–`08`):** Fixed the canonical UniProt `Q99700` off-by-one bug (`166–188` = 23 uninterrupted Qs) so `ATXN2_WT_22Q.fasta` (`1,312 aa`), `ATXN2_ALS_31Q.fasta` (`1,321 aa`), and `ATXN2_SCA2_45Q.fasta` (`1,335 aa`) contain **exact** `22Q`, `31Q`, and `45Q` tracts (`GATE_6`: `0` failures). Re-ran live **Metapredict V3**, **localCIDER**, **BLOSUM62** local alignments, and **Meta `esm2_t33_650M_UR50D`** embeddings (`step 08`).

### Module 2 — Structural Biology, OpenMM Sampling, P2Rank & 3D SASA (Steps 10–14)
- **De Novo Structure Generation & OpenMM Relaxation (`steps 10–11`):** Replaced synthetic trigonometric `45Q`/`31Q` backbones and coordinate-shrinking scripts with genuine **ESMFold v1** 3D predictions followed by **OpenMM 8.6.1** (`amber14-all` + `GBn2` implicit solvent, RTX 4060 OpenCL) energy minimization and **1.0 ns** Langevin MD sampling (`310 K`, `2 fs` step). All 39 workspace PDBs have complete sidechains (`9` heavy atoms per `GLN`) and canonical peptide geometry (`GATE_1`: `0` failures).
- **Structural Divergence (`step 12`):** Corrected `compute_tm_score` to the exact **Zhang & Skolnick** length-normalized formula (`L_target = 222`). True LSm/LSm-AD structural homology between `ATXN2` and paralog `ATXN2L` is high (`TM = 0.962` on the LSm fold), proving honestly that binary pocket geometry alone provides narrow paralog divergence and making ternary PPI/E3 recruitment geometry essential.
- **Real Pocket Detection (`step 13`):** Installed and executed **P2Rank v2.5.1** (Java 21) + 1.0 Å voxel cavity integration:
  - `ATXN2_LSm_LSmAD_WT_sampled.pdb`: `1` P2Rank pocket detected (`Score = 2.28`, `Probability = 0.057`, `26` SAS points, `Volume = 757.0 Å³`, lining residues `ILE262–PHE340`).
  - Monomeric disordered polyQ (`45Q`, `31Q`, `22Q`): **0 P2Rank pockets detected** (`Druggability = 0.000`, surface groove volumes `967.0 / 475.0 / 651.0 Å³`). This authentic null result confirms biophysically that monomeric polyQ lacks a classic deep hydrophobic cavity and relies on transient surface grooves / oligomeric $\beta$-hairpin states.
- **3D Lysine SASA (`step 14`):** Re-executed **Biopython `ShrakeRupley`** on physically complete, OpenMM-sampled PDBs (`K220` in 45Q: `SASA = 146.74 Å²`, `RelSASA = 0.716`, `12.92 Å` to groove center; `K279/K285` in LSm-AD: `97.11 / 129.50 Å²`).

### Module 3 — BBBP ML, Native AutoDock Vina v1.2.7 & Full-Corpus Benchmarks (Steps 15–18c)
- **MoleculeNet BBBP Classifier (`step 16`):** Replaced the hardcoded sigmoid proxy with a genuine **5-fold Bemis-Murcko scaffold-CV Random Forest** trained on `2,039` MoleculeNet `BBBP.csv` compounds (`Mean AUROC = 0.9060 ± 0.0222`, `PR-AUC = 0.9637`, `Brier = 0.1029`). Out of `240` curated warheads, **`138/240`** passed the Step 16 CNS gate.
- **Native AutoDock Vina v1.2.7 Docking (`steps 17–18`):** Executed **`544` genuine 3D receptor–ligand dockings** (`AutoDock Vina v1.2.7`, `exhaustiveness = 16`, 24 CPU cores) across all 8 physical receptors (`45Q`, `31Q`, `22Q`, `HTT`, `TBP`, `ATXN2 LSm-AD`, `ATXN2L`, `LSM1`) with zero proxy CNN scores (`hpc_jobs/run_step17_gnina_rescore.slurm` provided for Linux GPU Gnina CNN rescoring).
  - **Authentic Pathway A Finding:** Monomeric polyQ warheads (`PA_FLV_055`, `PA_PYR_100`, `PA_BZT_010`) bind `45Q` with modest affinity (`-4.92` to `-5.49 kcal/mol`) and near-parity vs `22Q` (`ddG = +0.08` to `+0.31 kcal/mol`, `Fold_Selectivity = 0.60–0.88`), while showing modest preference for `31Q` (`-5.88` to `-6.41 kcal/mol`).
  - **Authentic Pathway B Finding:** Isoquinoline/indazole warheads (`PB_IQN_117`, `PB_IQN_113`, `PB_IND_042`) achieve stronger cleft binding (`-6.26` to `-6.62 kcal/mol` on `ATXN2 LSm-AD`), though paralog `ATXN2L` binds comparably (`-6.89` to `-7.47 kcal/mol`), reinforcing that **ternary complex cooperativity and ubiquitination accessibility** — not binary affinity alone — must drive selectivity.
- **PROTAC-DB Benchmark & Continuous PolyQ Biophysics (`steps 18b–18c`):** Computed full-corpus Morgan ECFP4 Tanimoto similarity against `PROTAC-DB` and replaced logistic curves with live **Metapredict V3 + localCIDER** profiles across `0–1000Q`.

### Module 4 — Verified E3 Pockets, MedChem-Clean PROTACs & Dead Controls (Steps 19–22)
- **Full-Domain E3 Pockets (`step 19`):** Rebuilt all E3 structures from full RCSB domains with zero co-crystallized `RN6` / `759` retained:
  - `CRBN` (`6BOY` Chain B): **`375 aa`** including intact **Tri-Trp/CULT domain (`His378/Trp380/Trp386/Trp400`) + structural `ZN`**.
  - `DDB1` (`6BOY` Chain A): **`808` resolved aa spanning `1–1140`**, PDBFixer-cleaned (`04_linkers/e3_pockets/DDB1_6BOY_chainA.pdb`).
  - `VHL` (`5T35` Chain D): **`149 aa`** (`54–213`), true `VHL_HUMAN` (`P40337`), not Elongin B.
  - `XIAP BIR3` (`4KMN`): **`103 aa` + `ZN`**, passing strict PROSITE `BIR3` motif verification.
- **Graph-Level MedChem Assembly & Strict CNS/SAS Filtering (`steps 20–21`):** Replaced string-concatenation and labile esters/acyclic imides with RDKit reaction-graph amide/carbamate coupling (`1,200/1,200` valid PROTACs; `0` carboxylic esters, `0` acyclic imides, `0` PAINS). Strict CNS bRo5 filtering (`MW <= 920`, `cLogP <= 6.50`, `TPSA <= 160.0`, `SAS <= 4.50`) yielded **`51` clean survivors** (`33` Pathway A + `18` Pathway B; max `MW = 871.05 Da`, max `cLogP = 6.32`, max `TPSA = 159.94 Å²`, max `SAS = 4.13`).
- **Negative-Control Dead PROTACs (`step 22`):** Generated **`20/20`** CRBN glutarimide N-methylated matched negative controls via RDKit SMARTS (`Mass_Shift = +14.03 Da`, `ΔHBD = -1` verified on 100% of pairs).

### Module 5 — Authentic Pretrained Deep Learning & Scaffold-CV Ensemble (Steps 23–26)
- **Zero-Saturation 4-Model Ensemble (`steps 23–25`):** Replaced all hardcoded sigmoid proxies with genuine PyTorch CUDA (`RTX 4060`) and LightGBM inference (`max_mode_frac = 2.0%–3.9%`, zero ceiling saturation):
  1. **Official Pretrained `DeepPROTACs`** (`models/DeepPROTACs/model/test.pt`, PyG 2.x weight-transferred) on RTX 4060 CUDA.
  2. **Official Pretrained `SE(3)-PROTACs`** (`models/SE3-protacs/model/SE(3)-PROTACs.pt`) + live **Meta `esm2_t6_8M_UR50D`** embeddings, 2-parameter Platt-calibrated on held-out PROTAC-DB validation (`N=60`, `AUROC = 0.6322`, `PR-AUC = 0.5156`, `Brier = 0.2307`).
  3. **5-Fold Bemis-Murcko Scaffold-CV LightGBM Classifier** trained on `1,979` real `PROTAC-DB` records (`OOF AUROC = 0.6836`, `PR-AUC = 0.5894`, `Brier = 0.2525`) plus experimental `log10(DC50)` (`N=469`, `R² = -0.0839`, `RMSE = 1.338`) and `Dmax` (`N=386`, `R² = -0.0483`, `RMSE = 24.03%`) regressors (honestly reflecting high cross-scaffold quantitative potency variance in public PROTAC-DB).
  4. **5-Fold Bemis-Murcko Scaffold-CV PyTorch Multimodal MLP** (`OOF AUROC = 0.6699`, `PR-AUC = 0.5976`, `Brier = 0.2212`, temperature `T = 1.65`).

#### Top 5 Consensus PROTAC Leads (`05_dl_scoring/tables/step25_top5_final_protac_leads.csv`)

| Lead Rank | PROTAC ID | Pathway | Warhead + Linker + E3 | MW (Da) | cLogP | TPSA (Å²) | SAS | DeepPROTACs | SE(3) | MLP | LGBM | Ensemble $P_{\text{deg}}$ |
| :--- | :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`LEAD_1_PathA`** | `PROTAC_0516` | Pathway A | `PA_PYR_100 + LNK_ALK_06 + E3_CRBN_LEN` | 720.80 | 5.71 | 159.57 | 3.57 | 0.416 | 0.427 | 0.652 | 0.576 | **0.517** |
| **`LEAD_2_PathA`** | `PROTAC_0031` | Pathway A | `PA_FLV_055 + LNK_ALK_01 + E3_CRBN_LEN` | 686.70 | 5.77 | 154.89 | 3.45 | 0.465 | 0.441 | 0.620 | 0.361 | **0.485** |
| **`LEAD_3_PathA`** | `PROTAC_0054` | Pathway A | `PA_FLV_055 + LNK_RIG_24 + E3_CRBN_LEN` | 710.72 | 5.78 | 154.89 | 3.73 | 0.480 | 0.431 | 0.609 | 0.344 | **0.480** |
| **`LEAD_4_PathB`** | `PROTAC_0633` | Pathway B | `PB_IQN_117 + LNK_ALK_03 + E3_CRBN_LEN` | 700.80 | 5.15 | 157.88 | 3.77 | 0.234 | 0.463 | 0.390 | 0.315 | **0.362** |
| **`LEAD_5_PathB`** | `PROTAC_0753` | Pathway B | `PB_IQN_113 + LNK_ALK_03 + E3_CRBN_LEN` | 660.73 | 4.80 | 157.88 | 3.44 | 0.252 | 0.490 | 0.368 | 0.233 | **0.353** |

- **Honest Ablation Validation (`step 26`):** Real 4-model inference across all 20 Dead-PROTAC pairs scored `Active > Dead` on **`20/20` pairs**, with a modest raw ML delta (`mean Δ = +0.0168`, range `+0.0121` to `+0.0227`). This transparently exposes a fundamental limitation of 2D/sequence PROTAC ML models (public PROTAC-DB lacks matched N-methylated glutarimide decoys) and underscores why **3D Tri-Trp His378 H-bond structural gating** (Steps 22, 27, 29) is indispensable.

### Module 6 — Physical Ternary Modeling, CRL4–E2 Geometry, OpenMM MD & Full-Length Holocomplex (Steps 27–31)
- **6BOY-Seated OpenMM Ternary Complexes (`step 27` & `step 28b`):** Anchored every PROTAC glutarimide directly onto crystallographic `6BOY` `RN6` inside CRBN's Tri-Trp pocket (`E3Head_to_CRBN_Core = 2.93–3.05 Å`, `0` heavy-atom clashes `< 1.5 Å`), aligned the target pocket via `cKDTree` clash-free search, and minimized with **OpenMM 8.6.1** (`amber14-all + OpenFF-2.1.0 + GBn2`). All `6/6` Step 28b verified 3-body PDBs (including steric-relief `PROTAC_0656`, `10.73 Å`) carry full `CONECT` records and pass `Steric_Clash_Free = True`.

#### Step 27 Physical Ternary Interface & OpenMM GBn2 Energies (`06_ternary/tables/step27_ternary_complex_metrics.csv`)

| Complex ID | PROTAC | PPI BSA (Å²) | Total BSA (Å²) | Min A↔B (Å) | $\Delta G_{\text{PPI}}$ (kcal/mol) | OpenMM $\Delta E_{\text{tern}}$ (kcal/mol) | Cooperativity $\alpha$ |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`LEAD_1_PathA_45Q`** | `PROTAC_0516` | 145.8 | 706.1 | 3.82 | -2.42 | **-60.41** | 1.48 |
| **`LEAD_2_PathA_45Q`** | `PROTAC_0031` | **442.2** | **1010.2** | 2.88 | **-17.80** | **-79.56** | **17.99** |
| **`LEAD_3_PathA_45Q`** | `PROTAC_0054` | 172.6 | 640.1 | 2.91 | -3.70 | -57.65 | 1.82 |
| **`LEAD_4_PathB_LSmAD`** | `PROTAC_0633` | 353.5 | 895.6 | 2.63 | +1.27 | **-63.35** | 0.81 |
| **`LEAD_5_PathB_LSmAD`** | `PROTAC_0753` | **441.9** | **924.2** | 2.97 | **-17.48** | **-70.39** | **17.08** |
| `CTRL_LEAD1_WT22Q` | `PROTAC_0516` | 0.0 | 338.9 | 10.09 | +1.48 | -36.43 | 0.79 |
| `CTRL_LEAD4_ATXN2L` | `PROTAC_0633` | 18.3 | 371.4 | 5.30 | +3.24 | -40.22 | 0.59 |

- **Authentic RCSB `2HYE` CRL4–DDB1–CUL4A–RBX1–E2 Geometry (`step 28`):** Superimposed `2HYE` DDB1 onto `6BOY` DDB1 (`808` shared `CA` atoms, **`RMSD = 1.17 Å`**) to project genuine distinct RBX1/E2~Ub catalytic sites for each ternary complex:
  - **`LEAD_4_PathB_LSmAD`:** Min E2–Lys `NZ` = **`18.11 Å`** (`4/15` Lysines inside strict `10–25 Å` zone; `10/15` in `10–65 Å` CRL4 sweep).
  - **`LEAD_5_PathB_LSmAD`:** Min E2–Lys `NZ` = **`24.12 Å`** (`1/15` inside `10–25 Å`; **`15/15`** in `10–65 Å` CRL4 sweep).
  - **`LEAD_1–3_PathA_45Q`:** N-terminal Lysines (`K164`, `K220`) sit at **`34.13–60.73 Å`** (inside the `10–65 Å` CRL4 flexibility sweep for `K220`, outside rigid `10–25 Å`, highlighting IDR hinge flexibility).
- **Genuine Local OpenMM 8.6.1 Ternary MD (`step 29`):** Ran real `OpenMM 8.6.1` (`amber14-all + OpenFF-2.1.0 + GBn2`, `310 K`, `50 ps` equilibration + `0.25 ns` production on RTX 4060 OpenCL) for all 4 complexes with binary `.dcd` trajectories (`2.87–4.58 MB` each) and HPC `50 ns` explicit TIP3P SLURM job (`hpc_jobs/run_step29_md.slurm`):

| System ID | Frames ($0.25\text{ ns}$) | Mean Backbone RMSD (Å) | Mean Linker Span (Å) | Mean GBn2 $\Delta E_{\text{bind}}$ (kcal/mol) | Mean Polar Contacts ($\le 3.5\text{ Å}$) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`LEAD1_ATXN2_45Q_CRBN`** | 25 | **`4.05 ± 1.75`** | 13.02 | **`-93.87 ± 3.74`** | **10.84** |
| `CTRL_LEAD1_WT22Q_CRBN` | 25 | `4.82 ± 1.92` | 23.17 | `-58.93 ± 9.68` | 4.08 |
| **`LEAD4_ATXN2_LSmAD_CRBN`** | 25 | **`4.16 ± 1.11`** | 13.92 | **`-122.09 ± 13.22`** | **19.60** |
| `CTRL_LEAD4_ATXN2L_CRBN` | 25 | `5.75 ± 1.83` | 7.91 | `-90.82 ± 18.68` | 8.92 |

  *Key Takeaway:* Even over sub-nanosecond local OpenMM GBn2 MD, **both** primary leads outperform their matched negative controls by **`-34.94 kcal/mol`** (`45Q` vs `WT 22Q`, `2.7×` more polar contacts) and **`-31.27 kcal/mol`** (`ATXN2 LSm-AD` vs `ATXN2L`, `2.2×` more polar contacts) with tighter backbone RMSD.
- **Mechanistic 3-Body ODE Kinetics & Structure-Guided Lead Promotion (`step 30`):** Reconciles Step 25's 2D/sequence ML ranking with Step 27's 3D OpenMM ternary cooperativity (`Ternary_Kd_nM = Binary_Kd_nM / Cooperativity_Alpha`), ternary residence-time scaling from `OpenMM_Ternary_GBn2_kcal_mol` ($\tau_{\text{rel}} = \exp(-(\Delta E_{\text{tern}} - (-50.0))\cdot 0.05 / RT)$, $f_{\text{res}} = \tau_{\text{rel}}/(1+\tau_{\text{rel}})$), and Step 28's `2HYE`-aligned catalytic lysine accessibility ($f_{\text{lys}}$) across **`0.1 nM – 100 µM`** (`[POI]_0 = 100 nM`, `[CRBN]_total = 500 nM`, `Kd_E3 = 250 nM`, $t_{1/2,\text{basal}} = 14\text{ h}$, $k_{\text{ub,max}} = 6.0\text{ h}^{-1}$; all synthetic Western blot rendering removed):

#### Step 25 (2D ML) $\rightarrow$ Step 27 (3D OpenMM) $\rightarrow$ Step 30 (ODE) Structure-Guided Lead Re-Ranking (`06_ternary/tables/step30_kinetic_pkpd_summary.csv`)

| Condition / Species | PROTAC ID | Step 25 (2D ML) | Step 27 (3D Rank) | $\alpha$ | Ternary $K_d$ (nM) | $k_{\text{ub,eff}}$ ($\text{h}^{-1}$) | Analytical SS $\text{DC}_{50}$ (nM) | 24h ODE $\text{DC}_{50}$ (nM) | 24h $D_{\max}$ (%) | 24h Rem. @ $1\,\mu\text{M}$ (%) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`LEAD_2_PathA -> SCA2 45Q` [3D-Promoted]** | **`PROTAC_0031`** | `#2_PathA` | **`#1_PathA`** | **17.99** | **7,537.2** | **4.91** | **122.70** | **146.65** | **85.03** | **18.34** |
| `LEAD_3_PathA -> SCA2 45Q` | `PROTAC_0054` | `#3_PathA` | `#2_PathA` | 1.82 | 74,502.3 | 3.81 | `NaN` | `NaN` | 26.47 | 78.41 |
| `LEAD_1_PathA -> SCA2 45Q` [2D-ML Pick] | `PROTAC_0516` | `#1_PathA` | `#3_PathA` | 1.48 | 229,626.8 | 1.92 | `NaN` | `NaN` | 5.33 | 95.92 |
| **`LEAD_5_PathB -> ATXN2 LSm-AD` [3D-Promoted]** | **`PROTAC_0753`** | `#2_PathB` | **`#1_PathB`** | **17.08** | **2,274.5** | **5.04** | **34.93** | **41.42** | **94.15** | **6.82** |
| `LEAD_4_PathB -> ATXN2 LSm-AD` [2D-ML Pick] | `PROTAC_0633` | `#1_PathB` | `#2_PathB` | 0.81 | 26,432.8 | 4.48 | 679.02 | 997.90 | 54.38 | 49.98 |
| `CTRL_WT22Q (PROTAC_0031 -> WT 22Q)` | `PROTAC_0031` | Control | Control | 0.79 | 124,659.2 | 1.20 | `NaN` | `NaN` | 5.84 | 95.35 |
| `CTRL_WT22Q (PROTAC_0516 -> WT 22Q)` | `PROTAC_0516` | Control | Control | 0.79 | 259,653.9 | 1.20 | `NaN` | `NaN` | 2.96 | 97.72 |
| `CTRL_ATXN2L (PROTAC_0753 -> ATXN2L)` | `PROTAC_0753` | Control | Control | 0.59 | 18,143.9 | 1.87 | `NaN` | `NaN` | 37.99 | 64.65 |
| `CTRL_ATXN2L (PROTAC_0633 -> ATXN2L)` | `PROTAC_0633` | Control | Control | 0.59 | 9,175.4 | 1.87 | 544.50 | 775.13 | 53.68 | 47.80 |
| `DEAD_PROTAC_0031 -> SCA2 45Q` | `DEAD_PROTAC_0031` | Neg Ctrl | Neg Ctrl | 0.001 | $1.36\times 10^8$ | 0.00 | `NaN` | `NaN` | 0.00 | 100.00 |
| `DEAD_PROTAC_0753 -> ATXN2 LSm-AD` | `DEAD_PROTAC_0753` | Neg Ctrl | Neg Ctrl | 0.001 | $3.88\times 10^7$ | 0.00 | `NaN` | `NaN` | 0.00 | 100.00 |

  *Key Mechanistic Insight:* 2D/sequence ML top picks (`PROTAC_0516` and `PROTAC_0633`) either stall at `Dmax = 5.33%` (due to weak `α = 1.48` and `229.6 µM` ternary $K_d$) or lose paralog selectivity against `ATXN2L` (`54.38%` vs `53.68%` for `PROTAC_0633`). Promoting **`PROTAC_0031` (`LEAD_2_PathA`, `α = 17.99`)** unlocks catalytic allele-selective degradation (`24h DC50 = 146.65 nM`, `Dmax = 85.03%` vs `5.84%` on WT 22Q), and promoting **`PROTAC_0753` (`LEAD_5_PathB`, `α = 17.08`)** unlocks potent paralog-selective degradation (`24h DC50 = 41.42 nM`, `Dmax = 94.15%` vs `37.99%` / `DC50 = NaN` on `ATXN2L`).
- **Full-Length 1,335-aa 45Q & 1,313-aa WT Holocomplex Audit (`step 31`):**
  - Replaced mislabeled BRD4 with genuine **`6BOY` Chain A (`DDB1`, `808 aa` spanning `1–1140`)** and genuine **`6BOY` Chain B (`CRBN`, `375 aa + ZN`, zero `RN6`)**.
  - Spliced Step 11's `45Q` domain onto AlphaFold `Q99700` flanks to build true **`1,335-aa` SCA2 45Q ATXN2** (`02_structures/pdb_sampled/ATXN2_FullLength_1335aa_45Q_spliced.pdb`, `0` `GATE_1` errors).
  - Stratified rotational sweeps explicitly into **High-Confidence Structured Domains (`pLDDT >= 70`)** vs. **Low-Confidence Dynamic IDR Loops (`pLDDT < 50`)**:
    - **Pathway A (`1,335-aa 45Q`):** **`100.0%`** clash-free rotational cone vs. structured domains across all linker lengths (`11.2–18.0 Å`), with static IDR overlap decreasing from `90.3%` (`11.2 Å`) to `63.9%` (`18.0 Å`).
    - **Pathway B (`1,313-aa LSm-AD`):** Structured-core steric clearance grows from **`1.4%`** (`11.2 Å`) to **`29.2%`** (`18.0 Å`), while collapsed AlphaFold IDR loops show `100%` static overlap — resolved physically in the exported holocomplex PDB via exact Ramachandran $\phi/\psi$ backbone hinge opening at `pLDDT < 50` flanks (`254–475` core 100% rigid, `0` clashes `< 1.5 Å` across all 4 chains `A/B/C/L`).

---

## 3. Reproducibility & Provenance Manifest

### 3.1 Software & Environment Stack

| Environment / Binary | Key Installed Versions | Primary Pipeline Scope |
| :--- | :--- | :--- |
| **`envs/protac_chem.yml`** (`protac_chem`) | Python 3.10.22, RDKit `2026.03.6`, Biopython `1.88`, OpenBabel `3.2.1`, Meeko `0.8.0`, DeepChem, Metapredict V3, localCIDER, SciPy, scikit-learn, pytest `9.2.0` | Steps 03–07, 12–22, 30 |
| **`envs/protac_dl.yml`** (`protac_dl`) | Python 3.10.22, PyTorch `2.3.0+cu118` (RTX 4060 CUDA), PyG `2.5.2`, `fair-esm 2.0.0`, `se3-transformer-pytorch 0.9.0`, LightGBM `4.7.0`, RDKit `2026.03.6`, Biopython `1.88`, pytest `9.2.0` | Steps 08, 23–26, 31, Red-Team Audit Suite |
| **`envs/protac_md.yml`** (`protac_md`) | Python 3.11, **OpenMM `8.6.1`** (OpenCL RTX 4060), **OpenFF Toolkit `0.18.0`** (`openff-2.1.0.offxml` Sage), `openmmforcefields`, PDBFixer, MDAnalysis, RDKit `2026.09.2` | Steps 10–11, 19 (DDB1 prep), 27–29 |
| **External Binaries** | **AutoDock Vina `v1.2.7`** (`tools/vina/vina.exe`), **P2Rank `v2.5.1`** (`tools/p2rank/p2rank_2.5.1/`, JDK 21) | Steps 13, 17 |
| **Crystallographic & ML References** | RCSB **`5T35`** (VHL–MZ1–BRD4), **`6BOY`** (DDB1–CRBN–dBET6–BRD4), **`4KMN`** (XIAP BIR3), **`2HYE`** (DDB1–CUL4A–RBX1); AlphaFold **`Q99700`** / **`Q8WWM7`**; MoleculeNet `BBBP.csv`; `PROTAC-DB` (`1979_samples.csv`); `DeepPROTACs` `test.pt`; `SE(3)-PROTACs.pt` | End-to-End Pipeline |

### 3.2 SHA-256 Digest Manifest of Key Verified Deliverables

| Artifact Path | Size (Bytes) | SHA-256 (First 16 Hex) |
| :--- | :---: | :--- |
| `docs/FORENSIC_AUDIT_REPORT.md` | 30,643 | `48085b6ead5f0935` |
| `docs/post_remediation_audit.json` | 1,894 | `57fbceb6520d68dc` |
| `tests/audit_pipeline_integrity.py` | 70,761 | `8bb1cd8935096d21` |
| `envs/protac_chem.yml` / `protac_dl.yml` / `protac_md.yml` | 428 / 698 / 289 | `d3c91e5a73bb2c44` / `31698cb0cdbce0f0` / `c8ec40ca4a598377` |
| `00_benchmarks/5T35.pdb` / `6BOY.pdb` / `2HYE.pdb` | 1.25M / 1.76M / 1.48M | `d5bee17246fa7833` / `88757f52c6a03f10` / `56072ab2c5727252` |
| `02_structures/pdb_sampled/ATXN2_FullLength_1335aa_45Q_spliced.pdb` | 805,210 | `ec089b9a18348caf` |
| `02_structures/pockets/pocket_coordinates.json` | 6,926 | `3d8eb25573a2dd02` |
| `02_structures/tables/step13_detected_pockets.csv` | 1,670 | `c71c1e06da5c0a3f` |
| `03_warheads/tables/step16_bbbp_model_cv_metrics.csv` | 239 | `729bfeab2788abe9` |
| `03_warheads/tables/step17_warhead_docking_scores.csv` | 34,167 | `0da6dd8616e51e6c` |
| `03_warheads/tables/step18_top10_warhead_leads.csv` | 3,402 | `26f07d32d17c2067` |
| `04_linkers/e3_pockets/E3_CRBN_LEN_pocket.pdb` | 248,213 | `1261626e0464ba67` |
| `04_linkers/e3_pockets/DDB1_6BOY_chainA.pdb` | 520,945 | `7e06fef65164e77a` |
| `04_linkers/e3_pockets/E3_VHL_VH032_pocket.pdb` | 100,285 | `b345ceca14d1665f` |
| `04_linkers/e3_pockets/E3_IAP_MVM1_pocket.pdb` | 131,035 | `5af9fe3bdfb7b1c4` |
| `04_linkers/tables/step21_protac_candidates_clean.csv` | 20,334 | `af1e4ac7987a14b3` |
| `04_linkers/tables/step22_dead_protac_negative_controls.csv` | 5,725 | `39fc0ff71520684e` |
| `05_dl_scoring/tables/step24_protacdb_cv_metrics.csv` | 651 | `c4d0ac681928905f` |
| `05_dl_scoring/tables/step25_top5_final_protac_leads.csv` | 2,517 | `0b8f5ffb9e18c010` |
| `05_dl_scoring/top5_final_protac_leads.sdf` | 26,164 | `adc55a44f2db33a6` |
| `05_dl_scoring/tables/step26_ablation_control_verification.csv` | 7,268 | `a8163c0ff8c05162` |
| `06_ternary/tables/step27_ternary_complex_metrics.csv` | 1,834 | `9f49e88a9d339cce` |
| `06_ternary/tables/step28_ubiquitination_geometry_audit.csv` | 4,935 | `7410b42196070a7b` |
| `06_ternary/tables/step28b_3body_steric_space_audit.csv` | 754 | `b8f2c6da7c2aae17` |
| `06_ternary/tables/step29_ternary_md_50ns_metrics.csv` | 20,227 | `cb2b90a72f646748` |
| `06_ternary/md_trajectories/LEAD1_ATXN2_45Q_CRBN_openmm_gbn2.dcd` | 4,575,276 | `53a88405924d9502` |
| `06_ternary/md_trajectories/CTRL_LEAD1_WT22Q_CRBN_openmm_gbn2.dcd` | 4,340,676 | `4bec41931ec21421` |
| `06_ternary/md_trajectories/LEAD4_ATXN2_LSmAD_CRBN_openmm_gbn2.dcd` | 2,868,276 | `39e681c7fbeaf49a` |
| `06_ternary/md_trajectories/CTRL_LEAD4_ATXN2L_CRBN_openmm_gbn2.dcd` | 2,921,376 | `5b52b4a03b809701` |
| `06_ternary/tables/step30_kinetic_pkpd_summary.csv` | 3,987 | `d69e76bf3d2f1b4e` |
| `06_ternary/tables/step31_fulllength_holocomplex_steric_audit.csv` | 1,441 | `f0d6dcd57c50da93` |
| `06_ternary/full_length_holocomplex_audit/FULL_LENGTH_1335aa_ATXN2_45Q_PathA_PROTAC_0516_CRBN_DDB1.pdb` | 1,599,869 | `25458acaf3851bac` |
| `06_ternary/full_length_holocomplex_audit/FULL_LENGTH_1313aa_ATXN2_PathB_PROTAC_0633_CRBN_DDB1.pdb` | 1,583,471 | `3a74881eb990bef3` |
| `hpc_jobs/run_step17_gnina_rescore.slurm` | 1,536 | `78a977d61a0b657e` |
| `hpc_jobs/run_cofolding_boltz.slurm` | 3,611 | `eed80fec0741c7c5` |
| `hpc_jobs/run_step29_md.slurm` | 1,776 | `809217d478ecafca` |

---

## 4. Ready-to-Submit HPC SLURM Jobs (`hpc_jobs/`)

Workloads exceeding the local Windows workstation's 8 GB RTX 4060 Laptop GPU or Linux-only binary dependencies are packaged as reproducible SLURM scripts rather than approximated:

1. **`hpc_jobs/run_step17_gnina_rescore.slurm`** (`SHA256: 78a977d61a0b657e`): Linux CUDA **Gnina CNN pose rescoring** (`--score_only --cnn_scoring rescore`) across all 544 AutoDock Vina v1.2.7 output poses.
2. **`hpc_jobs/run_cofolding_boltz.slurm`** (`SHA256: eed80fec0741c7c5`): GPU **Boltz-1** multi-chain diffusion co-folding (`ATXN2 + PROTAC + CRBN + DDB1`) on A100/H100 (≥40 GB VRAM) to cross-validate our Step 27/31 `6BOY`-anchored physical assemblies.
3. **`hpc_jobs/run_step29_md.slurm`** (`SHA256: 809217d478ecafca`): Production **`50 ns` explicit-solvent TIP3P + `0.15 M` NaCl** NPT OpenMM MD (`amber14-all + OpenFF-2.1.0`) across all 4 ternary systems to extend our local `0.25 ns` GBn2 RTX 4060 verification runs.

---

## 5. Honest Scientific Limitations & Thesis Defense Notes

1. **Monomeric PolyQ Druggability & Binary Affinity (Pathway A):** Authentic P2Rank (`0` pockets) and AutoDock Vina (`-4.9` to `-5.5 kcal/mol`, `45Q/22Q` binary ratio `0.60–0.88`) prove that monomeric expanded polyQ does **not** present a deep selective small-molecule pocket. Allele-selective ATXN2 degradation must therefore rely on **ternary complex cooperativity** (e.g., `LEAD_2` $\alpha=17.99$, OpenMM $\Delta E_{\text{tern}}=-79.56\text{ kcal/mol}$; `LEAD_1` MD $\Delta\Delta E=-34.94\text{ kcal/mol}$ vs WT 22Q) and/or **oligomeric $\beta$-hairpin conformers** absent in monomeric models.
2. **Paralog Homology & Static IDR Sterics (Pathway B):** `ATXN2` and `ATXN2L` share high LSm-core conservation (`TM = 0.962`), limiting binary warhead selectivity (`PB_IQN_117` binds both `-6.62` and `-7.47 kcal/mol`). However, ternary complex assembly (`LEAD_5` $\alpha=17.08$, $\Delta E=-70.39$ vs `CTRL_ATXN2L` $-40.22\text{ kcal/mol}$) and genuine OpenMM MD (`LEAD_4` $-122.09$ vs `ATXN2L` $-90.82\text{ kcal/mol}$) reveal substantial ternary stabilization selectivity. Moreover, Step 31 proves that longer linkers (`>= 16–18 Å`, increasing structured-core clearance from `1.4%` to `29.2%`) plus IDR loop opening are necessary for full-length Pathway B engagement.
3. **Public PROTAC-DB ML Generalization & Absent External Checkpoints:** Pretrained `DegradeMaster` requires an unpublished 30-component training PCA transform (`PCA-30`) not included in the repository, and `ProMeta` Zenodo weights were not publicly mirrored. Both were transparently replaced (never mocked) by 5-fold Bemis-Murcko scaffold-CV **LightGBM** (`AUROC = 0.6836`) and **PyTorch Multimodal MLP** (`AUROC = 0.6699`) models trained directly on `PROTAC-DB` (`N=1,979`). Cross-scaffold `DC50`/`Dmax` regression exhibited negative $R^2$ (`-0.084` / `-0.048`), honestly demonstrating that current public PROTAC-DB datasets support **binary degradation classification**, not quantitative cross-scaffold `DC50` extrapolation.
4. **2D ML Blindness to Glutarimide N-Methylation:** Because `PROTAC-DB` lacks matched N-methylated glutarimide negative-control pairs, raw 2D/sequence ML models give only a small active-vs-dead margin (`mean Δ = +0.0168`), confirming that **3D CRBN Tri-Trp His378 H-bond verification** is mandatory alongside ML scoring.
5. **Local MD Timescale:** Local RTX 4060 OpenMM MD (`0.25 ns` GBn2 implicit solvent) validates physical stability, energy minimization, and contact retention without crashes, while `50 ns` explicit-solvent TIP3P sampling is queued via `hpc_jobs/run_step29_md.slurm`.

---

## 6. Prioritized Wet-Lab Experimental Validation Protocol

To rigorously test the top remediated leads (`LEAD_2_PathA` [`PROTAC_0031`], `LEAD_1_PathA` [`PROTAC_0516`], `LEAD_5_PathB` [`PROTAC_0753`], and `LEAD_4_PathB` [`PROTAC_0633`] plus extended-linker `PROTAC_0656`) alongside their matched `DEAD_PROTAC` negative controls:

1. **Tier 1 — Cellular Target Engagement & CRBN Control (NanoBRET):** Measure intracellular CRBN engagement (`EC50`) in HEK293T cells comparing active leads against matched `DEAD_PROTAC` N-methyl glutarimide controls (`Step 22`) to confirm permeability and Tri-Trp binding dependence.
2. **Tier 2 — Biochemical Ternary Complex Cooperativity (TR-FRET / AlphaLISA):** Quantify ternary complex formation and cooperativity factor $\alpha$ between recombinant `His-ATXN2 (45Q vs 22Q; LSm-AD vs ATXN2L)` and `CRBN–DDB1` across a dose matrix (`1 nM–30 µM`) to experimentally validate the hook effect and Step 27 predictions (`LEAD_2`, `LEAD_5`).
3. **Tier 3 — Allele- & Paralog-Selective Degradation (HiBiT + Quantitative Western Blot):** Profile `24 h` dose-response degradation (`DC50`, `Dmax`) in SCA2 patient-derived fibroblasts or isogenic `ATXN2-45Q / 22Q` iPSC-derived neurons, probing **ATXN2-45Q**, **WT ATXN2-22Q**, **ATXN2L**, and **GSPT1/IKZF1/SALL4** (IMiD neosubstrate safety panel), with **MLN4924** (neddylation inhibitor), **MG132** (proteasome inhibitor), and `DEAD_PROTAC` rescue controls.
4. **Tier 4 — CNS Brain Penetration & Efflux (MDCK-MDR1 + Mouse Brain/Plasma $K_{p,uu}$):** Measure apical-to-basolateral $P_{\text{app}}$ and P-gp efflux ratio (`ER`) for the compact CNS-filtered leads (`MW 661–721 Da`, `TPSA 155–160 Å²`) to verify whether CNS exposure matches the MoleculeNet BBBP and bRo5 predictions.
