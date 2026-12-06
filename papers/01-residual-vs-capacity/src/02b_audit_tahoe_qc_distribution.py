"""Compute empirical condition-level Wilcoxon/FDR survivorship distribution on Tahoe-100M DE shard."""

from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[3]
SHARD = ROOT / "shared/data_cache/tahoe_metadata/metadata/pseudobulk_differential_expression/train-00000-of-01026.parquet"
RESULTS_DIR = Path(__file__).resolve().parents[1] / "results"


def main() -> None:
    df = pd.read_parquet(SHARD, columns=["Cell_Name_Vevo", "drug", "concentration", "padj", "log2FoldChange"])
    df = df.dropna(subset=["padj"])
    rows = []
    for (cl, drug, conc), grp in df.groupby(["Cell_Name_Vevo", "drug", "concentration"], observed=True):
        q = np.clip(grp["padj"].to_numpy(dtype=np.float64), 1e-45, 1.0 - 1e-12)
        z_fdr = stats.norm.isf(q / 2.0)
        z_fdr = np.where(np.isfinite(z_fdr), z_fdr, 0.0)
        top10 = np.partition(z_fdr, -min(10, len(z_fdr)))[-min(10, len(z_fdr)) :]
        w_score = float(np.mean(top10))
        n_sig = int(np.sum((q < 0.05) & (np.abs(grp["log2FoldChange"].to_numpy()) > 0.25)))
        rows.append(
            {
                "cell_line": str(cl),
                "drug": str(drug),
                "concentration_uM": float(conc),
                "wilcoxon_score_fdr": w_score,
                "n_sig_degs": n_sig,
                "stratum": "Weak (<2.0)" if w_score < 2.0 else ("Moderate (2.0-4.2)" if w_score < 4.2 else "Strong (>=4.2)"),
            }
        )
    out = pd.DataFrame(rows)
    out.to_csv(RESULTS_DIR / "tahoe_shard_qc_distribution.csv", index=False)
    print(f"=== TAHOE-100M EMPIRICAL DE SHARD ({len(out)} drug-dose-cell conditions) ===")
    vc = out["stratum"].value_counts()
    for k, v in vc.items():
        print(f"  {k:20s}: {v:4d} ({100*v/len(out):5.1f}%)")


if __name__ == "__main__":
    main()
