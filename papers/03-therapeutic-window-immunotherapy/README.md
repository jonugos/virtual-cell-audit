# Retired Track 3: Verified `GSE346114` & `HPA v24` Translational Safety Module

> **Status:** Retired as a standalone manuscript ([`STATUS_SUPERSEDED.md`](STATUS_SUPERSEDED.md)). Empirically verified `UPenn GSE346114` thyroid carcinoma RNA-seq and `Human Protein Atlas v24` vital-organ safety data are preserved here and integrated into Section 2.4 (`Fig. 6`) of [`../flagship-cellgemma-audit/`](../flagship-cellgemma-audit/).

## Preserved Assets
- `src/audit_upenn_thyroid_empirical.py`: Replicate-level `GSE346114` expression analysis (`TPC-1`, `B-CPAP`, `IHH-4`, `FTC-133`).
- `src/build_cell_sentences.py`: Exports verified `GSE346114` and `HPA v24` single-cell consensus `nCPM` metrics.
- `src/curate_antigens_and_organs.py`: Curates `GTEx v10` / `HPA v24` vital-organ reference profiles.
- `results/upenn_thyroid_empirical_summary.json` & `results/gse346114_hpa_verified_module.json`: Verified metrics cited in [`../flagship-cellgemma-audit/`](../flagship-cellgemma-audit/).
