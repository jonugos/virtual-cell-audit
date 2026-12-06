# Manuscript A: Benchmark Shortcuts, Literature Bias, and Clinical Confounding in Virtual-Cell Foundation Models

Canonical primary preprint synthesis compiling verified empirical, mathematical, biochemical, cis-regulatory, population-genetic, clinical-cohort, and translational target-safety audits of `CellGemma` (`google/cellgemma-e4b`) from supporting modules `01`, `03` (verified `GSE346114` / `HPA v24` module), `04`, and `05`, paired with the companion `FlashCellGemma` repository ([`jonugos/flash-cellgemma`](https://github.com/jonugos/flash-cellgemma)).

> **Publication Scope:** Manuscript A is the sole preprint/journal submission consolidating Pillars `01`, `03`, `04`, and `05`, and is orthogonal to `FlashCellGemma` ([`jonugos/flash-cellgemma`](https://github.com/jonugos/flash-cellgemma)).

## Directory Layout
- `src/build_flagship_audit.py`: Reads exact source CSV/JSON outputs from companion tracks, exports `results/flagship_master_claims.csv` (`39` verified claims) and `results/flagship_verified_summary.json`, renders `Fig1`–`Fig6` in `.pdf` (`DM Sans`, `Type3 = 0`) and `300 DPI` `.png`, and verifies PDF font embedding.
- `manuscript/main.md`: Unified flagship manuscript.
- `manuscript/supplementary.md`: Canonical claims registry (`Table S1`) and `UPenn GSE346114` / `HPA v24` module summary (`Table S2`).
- `results/`: Machine-readable canonical summary files (`flagship_master_claims.csv`, `flagship_verified_summary.json`).
- `figures/`: Vector `.pdf` and `300 DPI` `.png` figures (`Fig1`–`Fig6`).

## Reproduction
```powershell
..\..\.venv\Scripts\python.exe src\build_flagship_audit.py
```
