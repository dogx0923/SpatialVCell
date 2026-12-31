# SpatialVCell: Resolving Micron-Scale Perivascular Signaling, Organotypic Barrier Tipping, and Dynamic Disease Motifs via Virtual Tissue Reaction–Diffusion

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB.svg)](pyproject.toml)
[![Invariants: AST=0 | Zero-Drift | Zero-Leakage](https://img.shields.io/badge/Invariants-AST%3D0%20%7C%20Zero--Drift%20%7C%20Gate%20102--B-00A087.svg)](scripts/01_verify_invariants.py)

Official source code, programmatic invariant auditors, donor-deduplicated source tables, and one-command figure/benchmark reproduction suite for **SpatialVCell** (*KDD 2027 AI for Sciences Track*).

---

## 1. Scientific Overview

Chronic non-malignant human vascular and metabolic organ failure—spanning **diabetic kidney disease (DKD)**, **myocardial infarction (MI)**, **proliferative diabetic retinopathy (PDR)**, **carotid plaque destabilization**, and **type 1 / type 2 diabetic islet failure (T1D/T2D)**—is driven by spatially coupled multicellular reaction–diffusion cascades across injured microvascular beds rather than isolated single-cell defects.

**SpatialVCell** bridges donor-isolated spatial transcriptomics reconstruction (**Track A**: `S2potAE + NicheDeSig v2` on 100 µm Visium; **Track B**: `Banksy + scANVI + SpotDiff-Full v2` on 300–1,000-gene single-cell CosMx/Xenium/MERFISH) with **12 vascular/immune specialists** (`8` B3-Ridge-gated standalone foundation models + `4` domain-adapted lineage-shared* heads) and **~80% explicit organ-specific parenchymal responders** coupled over six soluble ligand–receptor diffusion waves (`t = 1..6`).

All evaluations enforce **100% primary human non-cancer, zero-acute-kidney-injury (zero-AKI)** tissue scope across three donor-deduplicated cohorts:
- **67 unique single-cell spatial donors** (`82` tissue units, `72` physical sections across CosMx, Xenium, and MERFISH; `55` non-carotid donors);
- **175 deduplicated sc/snRNA-seq endothelial-barrier donors** (`118` healthy baseline + `57` diseased, choroid and AKI excluded);
- **127 unique clinical spatial donors** (`148` native sections across `8` clinical cohorts: Kidney `N = 69`, Pancreas `N = 38`, Cardiac MI `N = 20` patients / `28` biopsies with `0%` calibrator donor overlap).

---

## 2. Three Programmatically Verified System Invariants

| Invariant | Biophysical / Algorithmic Guarantee | Automated Verification Command |
| :--- | :--- | :--- |
| **Invariant I (Zero Resting Drift)** | At physiological `5.5 mM` glucose and zero co-stressors, `max\|Δx(t)\| == 0.00000` and `T(u_0) == 0` across all `t = 1..6` waves, all 12 specialists, parenchyma, and all 42 symbolic operators. | `python scripts/01_verify_invariants.py` |
| **Invariant II (`AST = 0` Calibration)** | Static Python AST inspection across `spatialvcell/spatial_sim/*.py` enforces **0 hardcoded single-gene stressor weights** in four-axis microenvironmental calibration. | `python scripts/01_verify_invariants.py` |
| **Invariant III (Zero Label Leakage)** | Pre-simulation clinical permutation (`Gate 101-A`) and held-out LODO sentinel corruption `y_test <- 99999.0` (`Gate 102-B`) yield `0` motif selection change, `max\|Δβ\| = 0.00000`, and `max\|Δŷ\| = 0.00000`. | `python scripts/01_verify_invariants.py` |

---

## 3. Quickstart (< 2 Minutes on Any CPU Laptop — No Multi-GB Weights Required)

All donor-deduplicated source tables (`~7.3 MB`) and a deterministic 120-cell human microvascular niche tensor (`< 80 KB`) are bundled directly in `data/`, enabling full verification of all invariants, statistical discoveries, and manuscript figures out of the box.

### Installation

```bash
git clone https://github.com/<your-org>/SpatialVCell.git
cd SpatialVCell
pip install -r requirements.txt
pip install -e .
```

### One-Command Verification & Reproduction

```bash
# 1. [~10s] Run pytest suite + programmatic Invariants I, II, III & MD5 manifest check
pytest -q
python scripts/01_verify_invariants.py

# 2. [~25s] Live-recompute Discoveries I, II, III & Tables 1-11 from donor-deduplicated source data
python scripts/02_reproduce_discoveries.py

# 3. [~40s] Regenerate all 6 AI for Sciences Main Figures (vector PDF + SVG + 600-DPI PNG + Source Data CSVs)
python scripts/03_reproduce_figures.py

# 4. [~2s] Run 6-wave reaction-diffusion & 42-operator compilation on the bundled mini vascular niche
python scripts/05_run_gpu_simulation.py --glucose-mM 8.0 --intervention baricitinib
```

---

## 4. Manuscript Figure & Table Mapping (KDD 2027 AI for Sciences Track)

| Manuscript Display Item | Core Scientific Finding | Reproduction Script | Bundled Source Data (`data/source_data/`) |
| :--- | :--- | :--- | :--- |
| **Figure 1** | SpatialVCell dual-track virtual tissue & zero-leakage motif architecture | `scripts/03_reproduce_figures.py` | `overview_schematic/fig1_ai4science_overview.pdf` |
| **Figure 2** | 3D isometric multi-wave (`t = 1, 2, 4, 6`) cascade on human DKD kidney (`HK2844`, `n = 98,300`) | `scripts/figures/plot_fig2_3d_cascade.py` | `cascade_3d/exp98_cascade_t1246_bundle.npz` |
| **Figure 3** | Spatial bridge fidelity (`97.4–98.0%`), 12-subtype router vs. B3-Ridge, JAK–STAT sign inversion | `scripts/figures/plot_fig3_bridge_benchmark.py` | `bridge_benchmark/*` + `configs/registry_v2_4.yaml` |
| **Figure 4 (Discovery I)** | `<50 µm` perivascular cuff amplification across `N = 67` unique sc-ST donors (`+106.8%`, `p = 1e-4`), organ dissociation, & `100 µm` coarsening bridge | `scripts/figures/plot_fig4_micron_topology.py` | `discovery1_topology/exp104_sc_topology_68unique_donors.csv` |
| **Figure 5 (Discovery II)** | Organotypic barrier hierarchy `R_TJ/Fen` (`N = 118` healthy: `16.83 > 2.81 > 0.88`; PDR `-80.3%`), 4-axis `G*` collapse (`-0.98 mM`), & counterfactual blockade | `scripts/figures/plot_fig5_triorgan_tipping.py` | `discovery2_triorgan/*` |
| **Figure 6 & Table 1 (Discovery III)** | `127`-donor LODO/LOPO benchmark, external Calgary CosMx DKD needle biopsies (`N = 14`, `-50.4%` MAE, `p = 0.0002`, `ρ = 0.859`), & partial correlations | `scripts/figures/plot_fig6_clinical_lodo.py` | `discovery3_clinical_lodo/*` |
| **Appendix Tables 2–11 & Alg. 1** | Cohort ledger, 42-operator grammar (`spatialvcell/spatial_sim/symbolic_motif_agent.py`), `DF1–DF5`, full LODO/LOPO + external baselines, `R_TJ/Fen` & `Λ_crit` sweeps, invariant gates | `scripts/02_reproduce_discoveries.py` & `scripts/01_verify_invariants.py` | `discovery1_topology/*`, `discovery2_triorgan/*`, `discovery3_clinical_lodo/*` |

---

## 5. Repository Structure

```text
SpatialVCell/
├── configs/
│   ├── registry_v2_4.yaml                 # 12-subtype router provenance (8 Standalone + 4 Lineage-Shared*)
│   ├── release_v2_2_checkpoints_md5.json  # Structured MD5 manifest for 15 frozen upstream files (46.8 MB)
│   └── release_v2_2_manifest.md5          # Standard md5sum -c checklist
├── data/
│   ├── demo_mini_tissue/                  # 120-cell microvascular niche tensor for fast CPU wave verification
│   └── source_data/                       # Donor-deduplicated read-only CSV/JSON tables behind Figs 1-6 & Tables 1-11
├── spatialvcell/
│   ├── bridge/                            # Dual-track spatial reconstruction (Track A Visium & Track B sc-ST)
│   ├── router/                            # 12-subtype SpecialistRouter v2.4
│   ├── adapters/ & bridges/ & tokenizers/ # Foundation LoRA adapters, SMILES/cytokine bridges, rank tokenizers
│   ├── calibrators/                       # Post-hoc direction-preserving calibrators
│   ├── spatial_sim/                       # 4-axis AST=0 calibrator, T=6 reaction-diffusion, G* scanner, 42-motif agent
│   └── audits/                            # Programmatic auditors for Invariants I, II, III & checkpoint MD5s
├── scripts/
│   ├── 01_verify_invariants.py            # Programmatic invariant & zero-leakage gate verification
│   ├── 02_reproduce_discoveries.py        # Live statistical reproduction of Discoveries I, II, III & Tables 1-11
│   ├── 03_reproduce_figures.py            # End-to-end vector PDF/SVG/PNG regeneration of Main Figures 1-6
│   ├── 04_download_checkpoints.py         # Frozen checkpoint archive fetcher, 15/15 MD5 checker & GEO accession list
│   ├── 05_run_gpu_simulation.py           # CLI simulation runner
│   └── figures/                           # Self-contained ggplot2::theme_bw + NPG publication plotting modules
└── tests/
    └── test_invariants.py                 # Automated pytest regression tests
```

---

## 6. Frozen Checkpoints & Public Human Cohort Accessions

To list all 10 public de-identified human transcriptomic cohorts (NCBI GEO, KPMP, HPAP, Zenodo) and verify downloaded `release_v2_2` checkpoints (`46.8 MB`, `15/15` MD5 hashes):

```bash
python scripts/04_download_checkpoints.py --list-cohorts
python scripts/04_download_checkpoints.py --archive-url <ZENODO_OR_HF_RELEASE_TAR_URL>
```

---

## 7. Scientific Operating Boundaries & Ethics

- **De-identified Public Human Data Only**: All analyses reuse de-identified, publicly archived human datasets under their original institutional ethics approvals (`0` cancer specimens/cell lines, `0` AKI biopsies, `0` new patient recruitment, `0` animal experiments).
- **Transparent Model Provenance**: Virtual cell specialists explicitly distinguish `8` B3-Ridge-gated standalone models from `4` domain-adapted lineage-shared* heads (`capillary_ec*`, `macrophage*`, `vsmc*`, `pericyte*`) and empirical organ-specific parenchymal responders; retinal PDR constructs project surgical scRNA-seq (`GSE165784`) onto an idealized perifoveal BRB template rather than native macular spatial sections.
- **Preclinical Hypothesis Generation**: Simulated pathway and drug blockades (`anti-VEGFA`, `anti-CCL2`, `anti-TNFα`, `Baricitinib`) represent model-internal counterfactual target prioritizations over transcriptomic/stoichiometric proxies rather than clinical treatment directives.
