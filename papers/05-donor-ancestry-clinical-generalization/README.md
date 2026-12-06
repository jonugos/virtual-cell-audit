# Module 05 (Archived Under Manuscript A): Donor, Ancestry, and Clinical Generalization Audit (`ClinPerturb-Clean` & `EquiCalib`)

> **Consolidation Status:** Reproducibility pillar module backing **Manuscript A** ([`papers/flagship-cellgemma-audit/`](../flagship-cellgemma-audit/README.md)); not for standalone submission ([`STATUS_CONSOLIDATED_INTO_FLAGSHIP.md`](STATUS_CONSOLIDATED_INTO_FLAGSHIP.md)).

Scripts, demographic/ancestry/clinical cohort tables, TRIPOD+AI/STROBE-Equity checklists, `DM Sans` vector figures (`fig1`–`fig5`), and extended technical report (`manuscript/main.md`, `manuscript/supplementary.md`).

## Key Scripts (`src/`)
- `build_cellosaurus_235_census.py` & `parse_tisch2_cohorts.py`: 3-tier `Cellosaurus v50`/`DepMap` ancestry census and GSM-level audit of all 20 `TISCH2` cohorts.
- `curate_gtex_gnomad_eqtls.py`, `prepare_empirical_cohorts.py`, `prepare_gse96583_and_clinical_matrices.py`, `exact_sex_typing.py`: `GTEx V10` / `gnomAD v4` curation, `GSE162632` (`N=89`), `GSE96583` (`N=57`), and disjoint-control clinical cohorts.
- `run_cellgemma_4bit_audit.py`, `run_equicalib_full_benchmark.py`, `build_publication_tables.py`, `generate_figures.py`: Complete `N=198 × M=5` 4-bit audit, `EquiCalib` calibration, publication tables, and `DM Sans` figures.
