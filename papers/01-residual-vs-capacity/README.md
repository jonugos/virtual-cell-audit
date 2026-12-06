# Module 01 (Archived Under Manuscript A): Residual Priors, Asymmetric Shrinkage, and QC Survivorship Bias

> **Consolidation Status:** Reproducibility pillar module backing **Manuscript A** ([`papers/flagship-cellgemma-audit/`](../flagship-cellgemma-audit/README.md)); not for standalone submission ([`STATUS_CONSOLIDATED_INTO_FLAGSHIP.md`](STATUS_CONSOLIDATED_INTO_FLAGSHIP.md)).

Scripts, factorial evaluation outputs, 4-bit `google/cellgemma-e4b` K562 ablation tables, vector figures (`fig1`–`fig5`), and extended technical report (`manuscript/main.md`, `manuscript/supplementary.md`).

## Key Scripts (`src/`)
- `00_parse_cellgemma_tables.py` & `01b_audit_pretrained_decoders_and_priors.py`: Parse published 32-setting tables and inspect official `ExpressionDecoder` `bn0.running_mean` & global shift priors.
- `01_download_datasets.py`, `01c_resolve_sciplex3_smiles.py`, `02_curate_and_preprocess.py`, `02b_audit_tahoe_qc_distribution.py`: Curate 5 separate perturbation datasets with three-way disjoint controls and PubChem/ChEMBL SMILES resolution.
- `03_run_factorial_benchmark.py` & `04_eval_decoder_and_cellgemma.py`: Run the 13-split `4 × 2 × 4` factorial benchmark (`N = 416`), Stage-2 `alpha` sweep, and 24-knockdown 4-bit `CellGemma` evaluation (`max_new_tokens = 1,024`).
- `05_generate_figures_and_tables.py` & `06_build_supplementary.py`: Generate `DM Sans` PDF/PNG figures and compile `manuscript/supplementary.md`.
