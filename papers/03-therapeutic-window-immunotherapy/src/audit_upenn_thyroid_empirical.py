"""Quantitative empirical baseline audit of UPenn Baker Lab GSE346114 thyroid RNA-seq (B-CPAP, IHH-4, TPC-1, FTC-133)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.multitest import multipletests

from constants import (
    CYTOLYTIC_ANTI_RESISTANCE_GENES,
    CYTOLYTIC_PRO_SENSITIZING_GENES,
    SHEDDASE_ENDOGENOUS_INHIBITORS,
    SHEDDASE_PRO_CLEAVAGE_GENES,
)
from tw_prime_scoring import compute_cytolytic_modules, get_cytolytic_reference_stats

PAPER_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = PAPER_DIR / "data"
RESULTS_DIR = PAPER_DIR / "results"


def main() -> None:
    df = pd.read_csv(RESULTS_DIR / "table2a_upenn_gse346114_thyroid_baseline_audit.csv")
    rep_map = {
        "BCPAP": ["BCPAPR1", "BCPAPR2", "BCPAPR3"],
        "IHH4": ["IHH4R1", "IHH4R2", "IHH4R3"],
        "TPC1": ["TPC1R1", "TPC1R2", "TPC1R3"],
        "FTC133": ["FTC133R1", "FTC133R2", "FTC133R3"],
    }

    # Compute per-gene statistical comparisons on log2(TPM + 0.5): TPC-1 vs IHH-4 and TPC-1 vs B-CPAP
    stat_rows = []
    for _, r in df.iterrows():
        sym = str(r["symbol"])
        v_tpc = np.log2(np.array([float(r[c]) for c in rep_map["TPC1"]]) + 0.5)
        v_ihh = np.log2(np.array([float(r[c]) for c in rep_map["IHH4"]]) + 0.5)
        v_bcp = np.log2(np.array([float(r[c]) for c in rep_map["BCPAP"]]) + 0.5)
        v_ftc = np.log2(np.array([float(r[c]) for c in rep_map["FTC133"]]) + 0.5)

        t_ihh, p_ihh = stats.ttest_ind(v_tpc, v_ihh, equal_var=False)
        t_bcp, p_bcp = stats.ttest_ind(v_tpc, v_bcp, equal_var=False)
        stat_rows.append(
            {
                "symbol": sym,
                "FTC133_mean_TPM": float(r["FTC133_mean_TPM"]),
                "BCPAP_mean_TPM": float(r["BCPAP_mean_TPM"]),
                "IHH4_mean_TPM": float(r["IHH4_mean_TPM"]),
                "TPC1_mean_TPM": float(r["TPC1_mean_TPM"]),
                "log2FC_TPC1_vs_IHH4": round(float(v_tpc.mean() - v_ihh.mean()), 3),
                "p_TPC1_vs_IHH4": float(p_ihh) if not np.isnan(p_ihh) else 1.0,
                "log2FC_TPC1_vs_BCPAP": round(float(v_tpc.mean() - v_bcp.mean()), 3),
                "p_TPC1_vs_BCPAP": float(p_bcp) if not np.isnan(p_bcp) else 1.0,
                "shedding_protection_ratio_FTC_vs_BCPAP": round(float((v_ftc.mean() - v_bcp.mean())), 3),
            }
        )
    st_df = pd.DataFrame(stat_rows)
    st_df["fdr_TPC1_vs_IHH4"] = multipletests(st_df["p_TPC1_vs_IHH4"], method="fdr_bh")[1]
    st_df["fdr_TPC1_vs_BCPAP"] = multipletests(st_df["p_TPC1_vs_BCPAP"], method="fdr_bh")[1]
    st_df.to_csv(RESULTS_DIR / "upenn_gse346114_statistical_contrasts.csv", index=False)

    # Module-level replicate scores + calibrated Tahoe-scale basal S_cytolytic across the 4 lines
    npz = np.load(DATA_DIR / "baseline_cell_contexts.npz", allow_pickle=True)
    tahoe_genes = [str(g) for g in npz["genes"].tolist()]
    tahoe_g2i = {g: i for i, g in enumerate(tahoe_genes)}
    ctx_ids = [str(c) for c in npz["context_ids"].tolist()]
    ctrl_arr = npz["ctrl_expr"]
    ref_stats = get_cytolytic_reference_stats()

    by_sym = df.set_index("symbol")
    mod_summary = {}
    for line_name, cols in rep_map.items():
        ctx_id = f"THCA_{line_name}"
        c_vec = ctrl_arr[ctx_ids.index(ctx_id)]
        cyto_cal = compute_cytolytic_modules(np.zeros_like(c_vec), tahoe_g2i, ctrl_vec=c_vec, ref_stats=ref_stats)
        log_mat = np.log2(by_sym[cols] + 1.0)
        shed_sc = log_mat.loc[["ADAM10", "ADAM17", "MMP14"]].mean(axis=0).to_numpy()
        timp3_sc = log_mat.loc["TIMP3"].to_numpy()
        net_shed_hazard = shed_sc - 0.5 * timp3_sc
        mod_summary[line_name] = {
            "GPNMB_TPM_mean_sd": f"{by_sym.loc['GPNMB', cols].mean():.2f} ± {by_sym.loc['GPNMB', cols].std():.2f}",
            "TIMP3_TPM_mean_sd": f"{by_sym.loc['TIMP3', cols].mean():.2f} ± {by_sym.loc['TIMP3', cols].std():.2f}",
            "ADAM10_TPM_mean_sd": f"{by_sym.loc['ADAM10', cols].mean():.2f} ± {by_sym.loc['ADAM10', cols].std():.2f}",
            "TIMP3_to_ADAM10_ratio": round(float(by_sym.loc["TIMP3", cols].mean() / max(by_sym.loc["ADAM10", cols].mean(), 1e-6)), 4),
            "BCL2L1_TPM_mean_sd": f"{by_sym.loc['BCL2L1', cols].mean():.2f} ± {by_sym.loc['BCL2L1', cols].std():.2f}",
            "PVR_TPM_mean_sd": f"{by_sym.loc['PVR', cols].mean():.2f} ± {by_sym.loc['PVR', cols].std():.2f}",
            "BIRC3_TPM_mean_sd": f"{by_sym.loc['BIRC3', cols].mean():.2f} ± {by_sym.loc['BIRC3', cols].std():.2f}",
            "RET_TPM_mean_sd": f"{by_sym.loc['RET', cols].mean():.2f} ± {by_sym.loc['RET', cols].std():.2f}",
            "PPARA_TPM_mean_sd": f"{by_sym.loc['PPARA', cols].mean():.2f} ± {by_sym.loc['PPARA', cols].std():.2f}",
            "net_shedding_hazard_log2": round(float(net_shed_hazard.mean()), 3),
            "basal_S_cytolytic": round(float(cyto_cal["basal_S_cytolytic"]), 4),
        }

    assert mod_summary["TPC1"]["basal_S_cytolytic"] < mod_summary["BCPAP"]["basal_S_cytolytic"]
    assert mod_summary["TPC1"]["basal_S_cytolytic"] < mod_summary["FTC133"]["basal_S_cytolytic"]
    assert mod_summary["TPC1"]["basal_S_cytolytic"] < mod_summary["IHH4"]["basal_S_cytolytic"]

    with open(RESULTS_DIR / "upenn_thyroid_empirical_summary.json", "w", encoding="utf-8") as f:
        json.dump(mod_summary, f, indent=2)
    print("=== UPenn GSE346114 Empirical Module Summary (Calibrated S_cytolytic) ===")
    print(json.dumps(mod_summary, indent=2))


if __name__ == "__main__":
    main()
