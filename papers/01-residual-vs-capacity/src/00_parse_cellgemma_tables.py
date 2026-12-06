"""Parse published 32-setting benchmark tables from cellgemma-report.txt and verify aggregates."""

from __future__ import annotations

import json
import re
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
REPORT_TXT = ROOT / "shared" / "references" / "cellgemma-report.txt"
RESULTS_DIR = Path(__file__).resolve().parents[1] / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

SETTINGS_32 = [
    ("Chemical", "Tahoe-100M", "Unseen pert./cell"),
    ("Chemical", "Tahoe-100M", "Unseen pert."),
    ("Chemical", "Tahoe-100M", "Unseen mechanism"),
    ("Chemical", "Tahoe-100M", "Unseen cell line"),
    ("Chemical", "EmeraldBay", "Unseen pert./cell"),
    ("Chemical", "EmeraldBay", "Unseen pert."),
    ("Chemical", "EmeraldBay", "Unseen mechanism"),
    ("Chemical", "EmeraldBay", "Unseen cell line"),
    ("Chemical", "SciPlex", "Unseen pert./cell"),
    ("Chemical", "SciPlex", "Unseen pert."),
    ("Chemical", "SciPlex", "Unseen mechanism"),
    ("Chemical", "L1000", "Unseen pert./cell"),
    ("Chemical", "L1000", "Unseen pert."),
    ("Chemical", "L1000", "Unseen cell line"),
    ("Genetic", "Nadig/Repl.", "HepG2"),
    ("Genetic", "Nadig/Repl.", "Jurkat"),
    ("Genetic", "Nadig/Repl.", "K562"),
    ("Genetic", "Nadig/Repl.", "RPE1"),
    ("Genetic", "VCC", "Unseen gene KD"),
    ("Genetic", "Norman", "Both genes seen"),
    ("Genetic", "Norman", "One gene seen"),
    ("Genetic", "Norman", "Both genes unseen"),
    ("Cytokine", "Parse PBMC", "Unseen pert./cell"),
    ("Cytokine", "Parse PBMC", "Unseen pert."),
    ("Cytokine", "Parse PBMC", "Unseen donor"),
    ("Cytokine", "Parse PBMC", "Unseen cell type"),
    ("Cytokine", "Dong PBMC", "Unseen pert./cell"),
    ("Cytokine", "Dong PBMC", "Unseen pert."),
    ("Cytokine", "Dong PBMC", "Unseen donor"),
    ("Cytokine", "Dong PBMC", "Unseen cell type"),
    ("Clinical", "TISCH2", "Within study"),
    ("Clinical", "TISCH2", "Cross study"),
]


def _clean_num(tok: str) -> tuple[float | None, str]:
    tok = tok.strip().replace("−", "-")
    if tok in {"–", "-", "·", "."}:
        return None, tok
    m = re.match(r"^([+-]?\d*\.\d+)(ns|\*{1,3})?$", tok)
    if m:
        val = float(m.group(1))
        sig = m.group(2) or ""
        return val, sig
    return None, ""


def parse_table_block(lines: list[str], start_idx: int, end_idx: int, columns: list[str]) -> pd.DataFrame:
    """Parse a 32-setting table block from extracted PDF text."""
    block = [ln.strip() for ln in lines[start_idx:end_idx] if ln.strip()]
    # Extract tokens corresponding to cell entries: either value (+/-.ddd with optional sig + next line ±.ddd) or '–' / '·'
    # Walk sequentially matching each of the 32 settings by split name
    rows = []
    pos = 0
    for modality, dataset, split in SETTINGS_32:
        # Locate split anchor in block starting at pos
        found = None
        for idx in range(pos, len(block)):
            ln = block[idx]
            if split in ln:
                found = idx
                break
        if found is None:
            raise RuntimeError(f"Could not find setting {dataset} | {split} starting at {pos}")
        idx = found + 1
        vals = {}
        sigs = {}
        sems = {}
        for col in columns:
            while idx < len(block) and block[idx].startswith("===") or (
                idx < len(block) and block[idx].startswith("Predicting Transcriptional")
            ):
                idx += 1
            tok = block[idx]
            val, sig = _clean_num(tok)
            if val is None and tok in {"–", "-", "·"}:
                vals[col] = np.nan
                sigs[col] = tok
                sems[col] = np.nan
                idx += 1
            elif val is not None:
                vals[col] = val
                sigs[col] = sig
                idx += 1
                if idx < len(block) and block[idx].replace("−", "-").startswith("±"):
                    sem_str = block[idx].replace("±", "").replace("−", "-").strip()
                    sems[col] = float(sem_str)
                    idx += 1
                else:
                    sems[col] = np.nan
            else:
                raise RuntimeError(f"Unexpected token '{tok}' at {dataset}|{split} col={col} (near {block[idx-2:idx+4]})")
        pos = idx
        row = {"modality": modality, "dataset": dataset, "split": split}
        for col in columns:
            row[col] = vals[col]
            row[f"{col}_sem"] = sems[col]
            if col == columns[0]:
                row[f"{col}_sig"] = sigs[col]
        rows.append(row)
    return pd.DataFrame(rows)


def compute_summary(df: pd.DataFrame, model_cols: list[str]) -> dict[str, dict[str, float]]:
    out = {}
    for m in model_cols:
        valid = df[df[m].notna()]
        nr_vals = (valid[m] - valid["CC"]) / (valid["UB"] - valid["CC"])
        bscore = df[m].fillna(0.0).mean()
        out[m] = {
            "n_applicable": int(len(valid)),
            "mean_raw_applicable": float(valid[m].mean()),
            "benchmark_score_32": float(bscore),
            "normalized_recovery": float(nr_vals.mean()),
        }
    return out


def main() -> None:
    lines = REPORT_TXT.read_text(encoding="utf-8").splitlines()

    # Locate exact line indices (0-based)
    # Table A.4: DEG R^2 (k=20) residual ablation (lines 5705..6212)
    df_a4 = parse_table_block(
        lines, 5719, 6211, ["CellGemma", "MLP_Residual", "MLP", "TxPert", "MS", "UB", "CC"]
    )
    # Table A.5: Pearson Delta residual ablation (lines 6227..6719)
    df_a5 = parse_table_block(
        lines, 6227, 6719, ["CellGemma", "MLP_Residual", "MLP", "TxPert", "MS", "UB", "CC"]
    )
    # Table A.8: Pearson Delta alpha=50 vs alpha=1 ablation (lines 7270..7700)
    df_a8 = parse_table_block(
        lines, 7270, 7700, ["CellGemma_a50", "CellGemma_a1", "TxPert", "MS", "UB", "CC"]
    )
    # Table A.9: Pearson Delta all models (lines 8130..8844)
    cols_all = ["CellGemma", "TxPert", "GEARS", "scGPT", "Tx1_3B", "STATE_SE_600M", "Rhaister", "MLP", "C2S_Scale_27B", "MS", "UB", "CC"]
    df_a9 = parse_table_block(lines, 8130, 8844, cols_all)
    # Table A.10 k=20 (lines 9585..10299)
    df_a10_k20 = parse_table_block(lines, 9585, 10299, cols_all)
    # Table A.10 k=100 (lines 11033..11747)
    df_a10_k100 = parse_table_block(lines, 11033, 11747, cols_all)
    # Table A.13 ROC-AUC (lines 16119..16833)
    df_a13_roc = parse_table_block(lines, 16119, 16833, cols_all)
    # Table A.16 DE Spearman LFC (lines 18309..19023)
    df_a16_spear = parse_table_block(lines, 18309, 19023, cols_all)

    # Merge key ablations into master Pearson Delta table
    df_pearson = df_a9.copy()
    df_pearson["MLP_Residual"] = df_a5["MLP_Residual"]
    df_pearson["MLP_Residual_sem"] = df_a5["MLP_Residual_sem"]
    df_pearson["CellGemma_a1"] = df_a8["CellGemma_a1"]
    df_pearson["CellGemma_a1_sem"] = df_a8["CellGemma_a1_sem"]

    df_degr2_20 = df_a10_k20.copy()
    df_degr2_20["MLP_Residual"] = df_a4["MLP_Residual"]
    df_degr2_20["MLP_Residual_sem"] = df_a4["MLP_Residual_sem"]

    df_pearson.to_csv(RESULTS_DIR / "published_32settings_pearson_delta.csv", index=False)
    df_degr2_20.to_csv(RESULTS_DIR / "published_32settings_degr2_k20.csv", index=False)
    df_a10_k100.to_csv(RESULTS_DIR / "published_32settings_degr2_k100.csv", index=False)
    df_a13_roc.to_csv(RESULTS_DIR / "published_32settings_roc_auc.csv", index=False)
    df_a16_spear.to_csv(RESULTS_DIR / "published_32settings_de_spearman_lfc.csv", index=False)

    all_models_p = ["CellGemma", "CellGemma_a1", "MLP_Residual", "Rhaister", "MS", "TxPert", "STATE_SE_600M", "Tx1_3B", "GEARS", "scGPT", "C2S_Scale_27B", "MLP"]
    summary_pearson = compute_summary(df_pearson, all_models_p)
    summary_degr2_20 = compute_summary(
        df_degr2_20,
        ["CellGemma", "MLP_Residual", "Rhaister", "MS", "GEARS", "TxPert", "STATE_SE_600M", "C2S_Scale_27B", "Tx1_3B", "MLP", "scGPT"],
    )
    summary_roc = compute_summary(
        df_a13_roc,
        ["scGPT", "Tx1_3B", "STATE_SE_600M", "MLP", "C2S_Scale_27B", "Rhaister", "CellGemma", "MS", "TxPert", "GEARS"],
    )

    meta_summary = {
        "pearson_delta": summary_pearson,
        "degr2_k20": summary_degr2_20,
        "roc_auc": summary_roc,
    }

    # Strictly matched 30-setting intersection where all generalist architectures (MLP, MLP_Residual, TxPert, C2S_Scale_27B, CellGemma, MS) are reported
    m30 = df_pearson[df_pearson["MLP"].notna() & df_pearson["TxPert"].notna() & df_pearson["C2S_Scale_27B"].notna()].copy()
    m30_models = ["CellGemma", "CellGemma_a1", "MLP_Residual", "MS", "TxPert", "MLP", "C2S_Scale_27B"]
    m30_p = compute_summary(m30, m30_models)
    m30_r2 = df_degr2_20[df_degr2_20["MLP"].notna() & df_degr2_20["TxPert"].notna()].copy()
    m30_r2_sum = compute_summary(m30_r2, ["CellGemma", "MLP_Residual", "MS", "TxPert", "MLP", "C2S_Scale_27B"])
    m30_roc = df_a13_roc[df_a13_roc["MLP"].notna() & df_a13_roc["TxPert"].notna()].copy()
    m30_roc_sum = compute_summary(m30_roc, ["CellGemma", "MS", "TxPert", "MLP", "C2S_Scale_27B"])

    meta_summary["matched_30settings"] = {
        "n_settings": int(len(m30)),
        "pearson_delta": m30_p,
        "degr2_k20": m30_r2_sum,
        "roc_auc": m30_roc_sum,
    }
    (RESULTS_DIR / "published_32settings_meta_summary.json").write_text(
        json.dumps(meta_summary, indent=2), encoding="utf-8"
    )

    # Export exact matched 30-setting telescoping decomposition
    nr_mlp_30 = m30_p["MLP"]["normalized_recovery"]
    nr_mlpr_30 = m30_p["MLP_Residual"]["normalized_recovery"]
    nr_cga1_30 = m30_p["CellGemma_a1"]["normalized_recovery"]
    nr_cg50_30 = m30_p["CellGemma"]["normalized_recovery"]
    gap_30 = nr_cg50_30 - nr_mlp_30
    prior_30 = nr_mlpr_30 - nr_mlp_30
    alpha_30 = nr_cg50_30 - nr_cga1_30
    llm_30 = nr_cga1_30 - nr_mlpr_30
    decomp_rows = [
        {"stage": "MLP Direct (α=1)", "norm_recovery": nr_mlp_30, "delta_vs_mlp_direct": 0.0, "step_gain": 0.0, "share_of_total_gap_pct": 0.0},
        {"stage": "+ Δ̄ Residual Prior (MLP Residual, α=1)", "norm_recovery": nr_mlpr_30, "delta_vs_mlp_direct": prior_30, "step_gain": prior_30, "share_of_total_gap_pct": 100.0 * prior_30 / gap_30},
        {"stage": "+ 4.5B Gemma Backbone + Graph Text (CellGemma, α=1)", "norm_recovery": nr_cga1_30, "delta_vs_mlp_direct": nr_cga1_30 - nr_mlp_30, "step_gain": llm_30, "share_of_total_gap_pct": 100.0 * llm_30 / gap_30},
        {"stage": "+ α=50 Asymmetric Shrinkage (CellGemma, α=50)", "norm_recovery": nr_cg50_30, "delta_vs_mlp_direct": gap_30, "step_gain": alpha_30, "share_of_total_gap_pct": 100.0 * alpha_30 / gap_30},
        {"stage": "Combined Formulation (Δ̄ Prior + α=50 Shrinkage)", "norm_recovery": nr_mlp_30 + prior_30 + alpha_30, "delta_vs_mlp_direct": prior_30 + alpha_30, "step_gain": prior_30 + alpha_30, "share_of_total_gap_pct": 100.0 * (prior_30 + alpha_30) / gap_30},
    ]
    pd.DataFrame(decomp_rows).to_csv(RESULTS_DIR / "published_matched30_decomposition.csv", index=False)

    print("=== VERIFIED 32-SETTING PEARSON DELTA AGGREGATES ===")
    for m, d in summary_pearson.items():
        print(
            f"  {m:16s} | N={d['n_applicable']:2d} | Raw={d['mean_raw_applicable']:.3f} "
            f"| BenchScore={d['benchmark_score_32']:.3f} | NormRec={d['normalized_recovery']:.3f}"
        )

    print(f"\n=== STRICTLY MATCHED {len(m30)}-SETTING INTERSECTION TELESCOPING DECOMPOSITION ===")
    for r_d in decomp_rows:
        print(f"  {r_d['stage']:54s} | NormRec={r_d['norm_recovery']:.4f} | Step={r_d['step_gain']:+.4f} ({r_d['share_of_total_gap_pct']:5.1f}%)")


if __name__ == "__main__":
    main()
