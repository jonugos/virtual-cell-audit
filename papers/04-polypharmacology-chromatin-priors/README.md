# Module 04 (Archived Under Manuscript A): Polypharmacology and Cis-Regulatory Chromatin Grounding

> **Consolidation Status:** Reproducibility pillar module backing **Manuscript A** ([`papers/flagship-cellgemma-audit/`](../flagship-cellgemma-audit/README.md)); not for standalone submission ([`STATUS_CONSOLIDATED_INTO_FLAGSHIP.md`](STATUS_CONSOLIDATED_INTO_FLAGSHIP.md)).

Scripts, results, vector figures (`fig1`–`fig5`), and extended technical report (`manuscript/main.md`, `manuscript/supplementary.md`) auditing `STRING v12` text-mining dependence, `ChEMBL v37` single-protein dose–occupancy curves, `ENCODE SCREEN v4` / `UniBind` / `AlphaGenome` cis-regulatory priors (`PolyChrom-Gate`), and live 4-bit `CellGemma-E4B` prompt ablations.

## Reproduction Order (`src/`)
1. `01_kg_literature_audit.py`
2. `02_chembl_polypharmacology.py`
3. `03_chromatin_alphagenome_priors.py`
4. `04_cellgemma_prompt_ablations.py`
5. `05_generate_figures.py`
