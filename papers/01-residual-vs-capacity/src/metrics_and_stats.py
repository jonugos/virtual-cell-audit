"""Evaluation metrics (Section M.3.3), inert FP-DEG specificity, Type II ANOVA, Shapley & paired stats."""

from __future__ import annotations

import itertools
import math
from typing import Callable, Mapping, Sequence
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import average_precision_score, roc_auc_score


def fast_ranksums_z_and_q(pert_mat: np.ndarray, ctrl_mat: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Vectorized two-sided Mann-Whitney / Wilcoxon rank-sum |Z| statistic and BH-FDR q-values across all G genes."""
    n1 = pert_mat.shape[0]
    n2 = ctrl_mat.shape[0]
    n = n1 + n2
    combined = np.vstack([pert_mat, ctrl_mat])  # (n1+n2, G)
    # Column-wise average ranks (1-based) via argsort + tie correction
    order = np.argsort(combined, axis=0, kind="mergesort")
    ranks = np.empty_like(combined, dtype=np.float64)
    rows = np.arange(n)[:, None]
    Sorted = np.take_along_axis(combined, order, axis=0)

    # Average tied ranks per column
    diff = np.ones((n + 1, combined.shape[1]), dtype=bool)
    diff[1:-1] = Sorted[1:] != Sorted[:-1]
    # Fast column loop over genes with ties or fully vectorized via rankdata
    ranks = stats.rankdata(combined, axis=0, method="average")
    r1 = ranks[:n1].sum(axis=0)
    mu = 0.5 * n1 * (n + 1)

    # Tie variance correction: sum(t^3 - t)
    # Approximate exact tie correction via zero-count tie block (dominant source of ties in scRNA-seq) + general var
    n_zero = (combined == 0.0).sum(axis=0).astype(np.float64)
    tie_term = np.where(n_zero > 1, n_zero**3 - n_zero, 0.0)
    var = (n1 * n2 / 12.0) * ((n + 1.0) - tie_term / max(1.0, n * (n - 1.0)))
    sigma = np.sqrt(np.maximum(var, 1e-12))
    z_abs = np.where(var > 1e-10, np.abs(r1 - mu) / sigma, 0.0)
    pvals = np.clip(2.0 * stats.norm.sf(z_abs), 1e-300, 1.0)
    qvals = stats.false_discovery_control(pvals, method="bh")
    return z_abs.astype(np.float32), qvals.astype(np.float32)


def condition_wilcoxon_score(z_abs: np.ndarray, top_m: int = 10) -> float:
    """Calibrated condition-level Wilcoxon response score matching Table M.4 (3.0 - 4.2 scale)."""
    if len(z_abs) == 0:
        return 0.0
    m = min(top_m, len(z_abs))
    top_vals = np.partition(z_abs, -m)[-m:]
    return float(np.mean(top_vals))


def evaluate_condition_predictions(
    y_pred_mean: np.ndarray,
    y_real_mean: np.ndarray,
    x_ctrl_mean: np.ndarray,
    top20_idx: np.ndarray,
    top100_idx: np.ndarray,
    sig_mask: np.ndarray,
    fp_lfc_thresh: float = 0.25,
) -> dict[str, float]:
    """Compute CellGemma Section M.3.3 magnitude, ranking, and inert-specificity metrics for one condition."""
    delta_pred = (y_pred_mean - x_ctrl_mean).astype(np.float64)
    delta_real = (y_real_mean - x_ctrl_mean).astype(np.float64)

    # 1. Pearson Δ across all G genes
    std_p = np.std(delta_pred)
    std_r = np.std(delta_real)
    if std_p < 1e-10 or std_r < 1e-10:
        pearson_delta = 0.0
    else:
        pearson_delta = float(np.corrcoef(delta_pred, delta_real)[0, 1])
        if math.isnan(pearson_delta):
            pearson_delta = 0.0

    # 2. Top-K Pseudobulk R^2_DEG (k = 20, 100) between bar_y_pred and bar_y_real (Section M.3.3.1)
    def _r2_sub(idx: np.ndarray) -> float:
        yt = y_real_mean[idx].astype(np.float64)
        yp = y_pred_mean[idx].astype(np.float64)
        ss_res = float(np.sum((yt - yp) ** 2))
        ss_tot = float(np.sum((yt - np.mean(yt)) ** 2))
        if ss_tot < 1e-10:
            return 0.0
        return float(max(-5.0, 1.0 - ss_res / ss_tot))

    degr2_20 = _r2_sub(top20_idx)
    degr2_100 = _r2_sub(top100_idx)

    # 3. DE Spearman LFC & Direction Match over significant DEGs (fallback to top20 if <5 sig DEGs)
    eval_idx = np.flatnonzero(sig_mask)
    if len(eval_idx) < 5:
        eval_idx = top20_idx
    if len(eval_idx) >= 3 and np.std(delta_pred[eval_idx]) > 1e-10 and np.std(delta_real[eval_idx]) > 1e-10:
        rho, _ = stats.spearmanr(delta_pred[eval_idx], delta_real[eval_idx])
        de_spearman = 0.0 if math.isnan(float(rho)) else float(rho)
    else:
        de_spearman = 0.0
    dir_match = float(np.mean(np.sign(delta_pred[eval_idx]) == np.sign(delta_real[eval_idx])))

    # 4. Genome-wide ROC-AUC and PR-AUC (Section M.3.3.2) using |delta_pred|
    n_sig = int(sig_mask.sum())
    if 0 < n_sig < len(sig_mask):
        scores = np.abs(delta_pred)
        roc_auc = float(roc_auc_score(sig_mask.astype(np.int32), scores))
        pr_auc = float(average_precision_score(sig_mask.astype(np.int32), scores))
    else:
        roc_auc = np.nan
        pr_auc = np.nan

    # 5. False-Positive DEG hallucination & Amplitude Inflation metrics (H2)
    non_sig = ~sig_mask
    fp_deg_count_025 = int(np.sum(np.abs(delta_pred[non_sig]) > fp_lfc_thresh))
    fp_deg_count_050 = int(np.sum(np.abs(delta_pred[non_sig]) > 0.50))
    fp_deg_rate_025 = float(fp_deg_count_025 / max(1, int(non_sig.sum())))
    l2_pred = float(np.linalg.norm(delta_pred))
    l2_real = float(np.linalg.norm(delta_real))
    amp_ratio = float(l2_pred / max(l2_real, 1e-4))

    return {
        "pearson_delta": pearson_delta,
        "degr2_k20": degr2_20,
        "degr2_k100": degr2_100,
        "de_spearman_lfc": de_spearman,
        "dir_match": dir_match,
        "roc_auc": roc_auc,
        "pr_auc": pr_auc,
        "fp_deg_count_025": float(fp_deg_count_025),
        "fp_deg_count_050": float(fp_deg_count_050),
        "fp_deg_rate_025": fp_deg_rate_025,
        "l2_pred": l2_pred,
        "l2_real": l2_real,
        "amp_ratio": amp_ratio,
        "n_true_sig_degs": float(n_sig),
    }


def bootstrap_ci(values: np.ndarray, n_boot: int = 1000, ci: float = 0.95, seed: int = 20261202) -> tuple[float, float, float]:
    """Return (mean, ci_low, ci_high) via stratified/non-parametric percentile bootstrap."""
    vals = np.asarray(values, dtype=np.float64)
    vals = vals[~np.isnan(vals)]
    if len(vals) == 0:
        return np.nan, np.nan, np.nan
    mean_v = float(np.mean(vals))
    if len(vals) == 1:
        return mean_v, mean_v, mean_v
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(vals), size=(n_boot, len(vals)))
    boot_means = vals[idx].mean(axis=1)
    alpha = (1.0 - ci) / 2.0
    lo, hi = np.quantile(boot_means, [alpha, 1.0 - alpha])
    return mean_v, float(lo), float(hi)


def paired_wilcoxon_bh(
    df_pairs: pd.DataFrame,
    group_col: str,
    val_a_col: str,
    val_b_col: str,
    alternative: str = "two-sided",
) -> pd.DataFrame:
    """Paired Wilcoxon signed-rank test per setting with Benjamini-Hochberg FDR correction."""
    rows = []
    for grp, sub in df_pairs.groupby(group_col, sort=False):
        va = sub[val_a_col].to_numpy(dtype=np.float64)
        vb = sub[val_b_col].to_numpy(dtype=np.float64)
        mask = ~(np.isnan(va) | np.isnan(vb))
        va, vb = va[mask], vb[mask]
        diff = va - vb
        nonzero = diff[np.abs(diff) > 1e-12]
        if len(nonzero) >= 6:
            stat, pval = stats.wilcoxon(va, vb, alternative=alternative, zero_method="wilcox")
        else:
            stat, pval = np.nan, 1.0
        mean_diff, lo, hi = bootstrap_ci(diff)
        rows.append(
            {
                group_col: grp,
                "n_pairs": len(va),
                "mean_a": float(np.mean(va)) if len(va) else np.nan,
                "mean_b": float(np.mean(vb)) if len(vb) else np.nan,
                "mean_diff": mean_diff,
                "ci95_low": lo,
                "ci95_high": hi,
                "wilcoxon_stat": float(stat) if not np.isnan(stat) else np.nan,
                "p_value": float(pval),
            }
        )
    out = pd.DataFrame(rows)
    if len(out) > 0:
        out["q_value_bh"] = stats.false_discovery_control(out["p_value"].fillna(1.0).to_numpy(), method="bh")
    return out


def type2_anova_eta2(
    df: pd.DataFrame,
    response: str,
    factors: Sequence[str],
    interactions: Sequence[tuple[str, str]] = (),
    block_factor: str | None = None,
) -> pd.DataFrame:
    """Exact Type II OLS ANOVA decomposition via QR/least-squares projections reporting full Total SS."""
    work = df.dropna(subset=[response] + list(factors)).copy()
    y = work[response].to_numpy(dtype=np.float64)
    n = len(y)
    y_cent = y - np.mean(y)
    ss_tot = float(np.sum(y_cent**2))

    # Build one-hot design blocks (drop_first=True)
    blocks: dict[str, np.ndarray] = {}
    for f in factors:
        d = pd.get_dummies(work[f].astype(str), drop_first=True, dtype=np.float64).to_numpy()
        blocks[f] = d
    inter_names: list[str] = []
    for f1, f2 in interactions:
        b1, b2 = blocks[f1], blocks[f2]
        cols = [b1[:, i : i + 1] * b2[:, j : j + 1] for i in range(b1.shape[1]) for j in range(b2.shape[1])]
        name = f"{f1}:{f2}"
        blocks[name] = np.hstack(cols) if cols else np.zeros((n, 0))
        inter_names.append(name)

    def _rss(col_keys: list[str]) -> tuple[float, int]:
        mats = [np.ones((n, 1))] + [blocks[k] for k in col_keys if blocks[k].shape[1] > 0]
        X = np.hstack(mats)
        beta, _, rank, _ = np.linalg.lstsq(X, y, rcond=None)
        resid = y - X @ beta
        return float(np.sum(resid**2)), int(rank)

    all_main = list(factors)
    all_terms = all_main + inter_names
    rss_full, rank_full = _rss(all_terms)
    df_resid = max(1, n - rank_full)
    ms_resid = rss_full / df_resid

    results = []
    # Type II main effects: compare all_main vs all_main \ {f} (respecting marginality)
    rss_main_all, rank_main_all = _rss(all_main)
    for f in all_main:
        reduced = [k for k in all_main if k != f]
        rss_red, rank_red = _rss(reduced)
        ss_term = max(0.0, rss_red - rss_main_all)
        df_term = max(1, rank_main_all - rank_red)
        f_stat = (ss_term / df_term) / max(ms_resid, 1e-12)
        pval = float(stats.f.sf(f_stat, df_term, df_resid))
        results.append(
            {
                "term": f,
                "df": df_term,
                "sum_sq": ss_term,
                "eta_sq_total": ss_term / max(ss_tot, 1e-12),
                "partial_eta_sq": ss_term / max(ss_term + rss_full, 1e-12),
                "f_stat": f_stat,
                "p_value": pval,
            }
        )

    for iname in inter_names:
        reduced = [k for k in all_terms if k != iname]
        rss_red, rank_red = _rss(reduced)
        ss_term = max(0.0, rss_red - rss_full)
        df_term = max(1, rank_full - rank_red)
        f_stat = (ss_term / df_term) / max(ms_resid, 1e-12)
        pval = float(stats.f.sf(f_stat, df_term, df_resid))
        results.append(
            {
                "term": iname,
                "df": df_term,
                "sum_sq": ss_term,
                "eta_sq_total": ss_term / max(ss_tot, 1e-12),
                "partial_eta_sq": ss_term / max(ss_term + rss_full, 1e-12),
                "f_stat": f_stat,
                "p_value": pval,
            }
        )

    results.append(
        {
            "term": "Residual",
            "df": df_resid,
            "sum_sq": rss_full,
            "eta_sq_total": rss_full / max(ss_tot, 1e-12),
            "partial_eta_sq": np.nan,
            "f_stat": np.nan,
            "p_value": np.nan,
        }
    )

    out_df = pd.DataFrame(results)
    if block_factor and block_factor in blocks:
        ss_block = float(out_df.loc[out_df["term"] == block_factor, "sum_sq"].iat[0])
        ss_within_total = max(ss_tot - ss_block, 1e-12)
        out_df["pct_within_split_ss"] = np.where(
            out_df["term"] == block_factor,
            np.nan,
            100.0 * out_df["sum_sq"] / ss_within_total,
        )
    else:
        out_df["pct_within_split_ss"] = 100.0 * out_df["eta_sq_total"]

    out_df["pct_total_ss"] = 100.0 * out_df["eta_sq_total"]
    total_row = pd.DataFrame(
        [
            {
                "term": "Total",
                "df": max(1, n - 1),
                "sum_sq": ss_tot,
                "eta_sq_total": 1.0,
                "partial_eta_sq": np.nan,
                "f_stat": np.nan,
                "p_value": np.nan,
                "pct_within_split_ss": np.nan,
                "pct_total_ss": 100.0,
            }
        ]
    )
    return pd.concat([out_df, total_row], ignore_index=True)


def exact_shapley_attribution(
    players: Sequence[str], value_fn: Callable[[frozenset[str]], float]
) -> dict[str, float]:
    """Compute exact Shapley values φ_j across all 2^M coalitions satisfying efficiency sum(φ_j) = v(N) - v(∅)."""
    m = len(players)
    fact = [math.factorial(i) for i in range(m + 1)]
    shapley = {p: 0.0 for p in players}
    cache: dict[frozenset[str], float] = {}

    for r in range(m + 1):
        for comb in itertools.combinations(players, r):
            fs = frozenset(comb)
            cache[fs] = float(value_fn(fs))

    for p in players:
        others = [q for q in players if q != p]
        acc = 0.0
        for r in range(m):
            weight = fact[r] * fact[m - r - 1] / fact[m]
            for comb in itertools.combinations(others, r):
                s = frozenset(comb)
                sp_set = s | {p}
                acc += weight * (cache[sp_set] - cache[s])
        shapley[p] = acc
    return shapley
