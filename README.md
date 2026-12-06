# Virtual-Cell Forensic Audit (`CellGemma`)

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24902487.svg)](https://doi.org/10.5281/zenodo.24902487)

Reproducible research codebase, canonical verification tables, publication figures, and preprint manuscript for *Benchmark Shortcuts, Literature Bias, and Clinical Confounding in Virtual-Cell Foundation Models* (auditing `google/cellgemma-e4b` across statistical formulation, knowledge-graph and cis-regulatory priors, demographic/clinical cohort confounding, `EquiCalib`, and translational target-safety gating; Zenodo Concept DOI `https://doi.org/10.5281/zenodo.24902487`, `v1.0.0` DOI `https://doi.org/10.5281/zenodo.24902488`).

> **Companion & Related Repositories:** For the standalone inference systems, single-pass logit readout, covariate-conditioned `UnifiedAssayDecoder`, and `Mondrian-CRC` conformal calibration software & manuscript, see [`jonugos/flash-cellgemma`](https://github.com/jonugos/flash-cellgemma) (Zenodo Concept DOI `https://doi.org/10.5281/zenodo.24902490`; `v1.0.0` `https://doi.org/10.5281/zenodo.24902491`). For the related multi-format CRISPR screen-ontology and donor-overlap benchmark, see [`jonugos/crispr-screen-hygiene-case-study`](https://github.com/jonugos/crispr-screen-hygiene-case-study). Author ORCID: `https://orcid.org/0000-0002-8306-4952`.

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

## Environment Setup & Reproduction

```bash
python -m venv .venv
source .venv/bin/activate  # On Windows: .\.venv\Scripts\activate
pip install -e ".[core]"
```

```powershell
.\.venv\Scripts\python.exe papers\flagship-cellgemma-audit\src\build_flagship_audit.py
.\.venv\Scripts\python.exe scripts\build_submission_pdfs.py
```

Large raw perturbation datasets and model checkpoints are downloaded dynamically or loaded from Hugging Face (`google/cellgemma-e4b`); scripts accepting external genomics/chemistry CLI wrappers or API keys (such as `ALPHAGENOME_API_KEY`) read standard environment variables with zero embedded credentials.

## License

Code and audit artifacts are released under the [MIT License](LICENSE). Third-party `ExpressionDecoder` configurations and dataset priors under `shared/hf_assets/` remain subject to their upstream Apache 2.0 license (`google/cellgemma-e4b`).
