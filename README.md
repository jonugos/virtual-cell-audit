# Virtual-Cell Forensic Audit (`CellGemma`)

[![bioRxiv](https://img.shields.io/badge/bioRxiv-2026.12.06.771718-B31B1B.svg)](https://doi.org/10.64898/2026.12.06.771718) [![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24902487.svg)](https://doi.org/10.5281/zenodo.24902487)

Reproducible research codebase, canonical verification tables, publication figures, and preprint manuscript for *Benchmark Shortcuts, Literature Bias, and Clinical Confounding in Virtual-Cell Foundation Models* (auditing `google/cellgemma-e4b` across statistical formulation, knowledge-graph and cis-regulatory priors, demographic/clinical cohort confounding, `EquiCalib`, and translational target-safety gating; bioRxiv DOI `https://doi.org/10.64898/2026.12.06.771718`, Zenodo Concept DOI `https://doi.org/10.5281/zenodo.24902487`, `v1.0.0` DOI `https://doi.org/10.5281/zenodo.24902488`).

> **Author:** João Rocha-Gomes, MD, MSc (RISE-Health, Faculty of Medicine, University of Porto · ORCID `https://orcid.org/0000-0002-8306-4952`).

## Repository Structure & Preprint Manuscript

- **Primary Preprint & Submission PDFs (`papers/flagship-cellgemma-audit/` & `submissions/`):**
  - [`papers/flagship-cellgemma-audit/manuscript/main.md`](papers/flagship-cellgemma-audit/manuscript/main.md) & [`supplementary.md`](papers/flagship-cellgemma-audit/manuscript/supplementary.md)
  - [`submissions/Manuscript_A_Flagship_CellGemma_Audit.pdf`](submissions/Manuscript_A_Flagship_CellGemma_Audit.pdf) & [`submissions/Supplementary_A_Flagship_CellGemma_Audit.pdf`](submissions/Supplementary_A_Flagship_CellGemma_Audit.pdf) (`Fig1`–`Fig6`, `39` canonical verified claims in [`flagship_master_claims.csv`](papers/flagship-cellgemma-audit/results/flagship_master_claims.csv)).

### Supporting Reproducibility Modules (Backing the Audit Manuscript)
- [`papers/01-residual-vs-capacity/`](papers/01-residual-vs-capacity/STATUS_CONSOLIDATED_INTO_FLAGSHIP.md): Factorial design (`N = 416` runs across 13 three-way disjoint-control splits), `Rhaister+`, Stage-2 `alpha` sweep, 4-bit `CellGemma` 24-KD `M = 10` audit, and `n = 1,151` deduplicated inert specificity audit.
- [`papers/04-polypharmacology-chromatin-priors/`](papers/04-polypharmacology-chromatin-priors/STATUS_CONSOLIDATED_INTO_FLAGSHIP.md): `293,630` `STRING v12` edge channels, `ChEMBL v37` single-protein dose–occupancy curves, `ENCODE SCREEN v4`, `UniBind`, and `AlphaGenome` `PolyChrom-Gate`.
- [`papers/05-donor-ancestry-clinical-generalization/`](papers/05-donor-ancestry-clinical-generalization/STATUS_CONSOLIDATED_INTO_FLAGSHIP.md): `Cellosaurus v50` / `DepMap` ancestry tiers, 20 `TISCH2` GEO cohorts, `ClinPerturb-Clean`, and `EquiCalib` across `GSE162632` & `GSE96583`.
- [`papers/03-therapeutic-window-immunotherapy/`](papers/03-therapeutic-window-immunotherapy/STATUS_SUPERSEDED.md): Archived module preserving verified `UPenn GSE346114` and `HPA v24` JSONs integrated into Section 2.4 of the flagship manuscript.
- [`shared/src/cellgemma_shared/`](shared/src/cellgemma_shared/__init__.py): Shared PyTorch/HuggingFace loader, `ExpressionDecoder`, and prompt helpers.

## System Requirements, Installation & Reproduction

### System & Hardware Requirements
- **Operating System:** Tested on Windows 11 (64-bit) and Linux (`x86_64`) with Python `>= 3.11` (verified on Python `3.13`).
- **Software Dependencies:** Core dependencies pinned in [`pyproject.toml`](pyproject.toml) (`numpy>=1.26`, `scipy>=1.13`, `pandas>=2.2`, `scikit-learn>=1.5`, `anndata>=0.10`, `scanpy>=1.10`, `statsmodels>=0.14`, `matplotlib>=3.9`, `seaborn>=0.13`, `safetensors>=0.4`, `huggingface-hub>=0.25`, `typst>=0.15`; optional `[llm]` stack `torch>=2.5`, `transformers>=4.49`, `accelerate>=1.0`, `bitsandbytes>=0.45`, `peft>=0.13`).
- **Hardware:** Any standard CPU desktop (`>= 8 GB` RAM) reproduces all canonical audit tables, statistical checks, publication figures, and submission PDFs from archived outputs; live 4-bit NF4 `google/cellgemma-e4b` GPU evaluations require an `8 GB` VRAM CUDA GPU with `>= 32 GB` host RAM.

### Installation (Typical time: ~2–3 minutes)
```bash
python -m venv .venv
source .venv/bin/activate  # On Windows: .\.venv\Scripts\activate
pip install -e ".[core,pdf]"
# Optional, for live 4-bit GPU model evaluation:
# pip install -e ".[core,pdf,llm]"
```

### Quick Demo (Expected runtime: < 30 seconds on CPU)
```powershell
.\.venv\Scripts\python.exe papers\flagship-cellgemma-audit\src\build_flagship_audit.py
.\.venv\Scripts\python.exe scripts\build_submission_pdfs.py
```
- **Expected Output:** Deterministically verifies all `39/39` canonical quantitative claims in [`papers/flagship-cellgemma-audit/results/flagship_master_claims.csv`](papers/flagship-cellgemma-audit/results/flagship_master_claims.csv), renders `Fig1`–`Fig6`, and compiles [`submissions/Manuscript_A_Flagship_CellGemma_Audit.pdf`](submissions/Manuscript_A_Flagship_CellGemma_Audit.pdf) alongside [`submissions/Supplementary_A_Flagship_CellGemma_Audit.pdf`](submissions/Supplementary_A_Flagship_CellGemma_Audit.pdf).

### Full Reproduction Instructions
Each pillar inside `papers/` provides standalone end-to-end scripts that load datasets from Hugging Face (`google/cellgemma-e4b`) and primary repositories. Scripts accepting external genomics or chemistry wrappers (such as `ALPHAGENOME_API_KEY`) read standard environment variables with zero embedded credentials.

## License

Code and audit artifacts are released under the [MIT License](LICENSE). Third-party `ExpressionDecoder` configurations and dataset priors under `shared/hf_assets/` remain subject to their upstream Apache 2.0 license (`google/cellgemma-e4b`).
