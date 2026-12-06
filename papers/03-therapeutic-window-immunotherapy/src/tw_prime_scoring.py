"""TW-Prime multi-objective therapeutic window, calibrated cytolytic balance, and sheddase scoring."""

from __future__ import annotations

from pathlib import Path
from typing import Mapping, Sequence

import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.multitest import multipletests

from constants import (
    CYTOLYTIC_ANTI_RESISTANCE_GENES,
    CYTOLYTIC_PRO_SENSITIZING_GENES,
    SHEDDASE_ENDOGENOUS_INHIBITORS,
    SHEDDASE_PRO_CLEAVAGE_GENES,
    SOLID_TUMOR_ANTIGENS,
)

ANTIGEN_PRIMARY_SHEDDASSE_MAP: dict[str, list[str]] = {
    str(item["symbol"]): list(item["primary_sheddases"])  # type: ignore[arg-type]
    for item in SOLID_TUMOR_ANTIGENS
}

PRO_GENES_FLAT: list[str] = sum(CYTOLYTIC_PRO_SENSITIZING_GENES.values(), [])
ANTI_GENES_FLAT: list[str] = sum(CYTOLYTIC_ANTI_RESISTANCE_GENES.values(), [])

_DEFAULT_CTX_NPZ = Path(__file__).resolve().parents[1] / "data" / "baseline_cell_contexts.npz"
_REF_STATS_CACHE: tuple[dict[str, float], dict[str, float]] | None = None


def get_cytolytic_reference_stats(npz_path: Path | None = None) -> tuple[dict[str, float], dict[str, float]]:
    """Compute per-gene mean and SD across the 21 clean baseline contexts for scale-free basal z-scoring."""
    global _REF_STATS_CACHE
    if npz_path is None and _REF_STATS_CACHE is not None:
        return _REF_STATS_CACHE
    target = npz_path if npz_path is not None else _DEFAULT_CTX_NPZ
    npz = np.load(target, allow_pickle=True)
    genes = [str(g) for g in npz["genes"].tolist()]
    g2i = {g: i for i, g in enumerate(genes)}
    ctrl = npz["ctrl_expr"]
    tracked = PRO_GENES_FLAT + ANTI_GENES_FLAT
    ref_mean = {g: float(ctrl[:, g2i[g]].mean()) for g in tracked if g in g2i}
    ref_sd = {g: float(max(ctrl[:, g2i[g]].std(), 0.05)) for g in tracked if g in g2i}
    if npz_path is None:
        _REF_STATS_CACHE = (ref_mean, ref_sd)
    return ref_mean, ref_sd


def mean_over_genes(vec: np.ndarray, gene_to_idx: Mapping[str, int], symbols: Sequence[str]) -> float:
    """Compute mean value across available gene symbols in `gene_to_idx`."""
    idxs = [gene_to_idx[g] for g in symbols if g in gene_to_idx]
    if not idxs:
        return 0.0
    return float(np.mean(vec[idxs]))


def compute_cytolytic_modules(
    lfc_vec: np.ndarray,
    gene_to_idx: Mapping[str, int],
    ctrl_vec: np.ndarray | None = None,
    ref_stats: tuple[Mapping[str, float], Mapping[str, float]] | None = None,
) -> dict[str, float]:
    """Compute pillar-balanced delta_S_cytolytic and bottleneck-weighted basal/post cytolytic balance."""
    out: dict[str, float] = {}
    for mod_name, genes in CYTOLYTIC_PRO_SENSITIZING_GENES.items():
        out[f"delta_{mod_name}"] = mean_over_genes(lfc_vec, gene_to_idx, genes)
    for mod_name, genes in CYTOLYTIC_ANTI_RESISTANCE_GENES.items():
        out[f"delta_{mod_name}"] = mean_over_genes(lfc_vec, gene_to_idx, genes)

    # Equal pillar weights across the 4 functional pro-sensitizing axes and 2 resistance axes
    delta_pro = 0.25 * (
        out["delta_synapse_adhesion"]
        + out["delta_death_receptor_extrinsic"]
        + out["delta_mitochondrial_pro_apoptotic"]
        + out["delta_ifng_sensing"]
    )
    delta_anti = 0.50 * (out["delta_anti_apoptotic_brakes"] + out["delta_immune_checkpoints_evasion"])
    delta_s = float(delta_pro - delta_anti)
    out["delta_cytolytic_pro"] = float(delta_pro)
    out["delta_cytolytic_anti"] = float(delta_anti)
    out["delta_S_cytolytic"] = delta_s

    if ctrl_vec is not None:
        r_mean, r_sd = ref_stats if ref_stats is not None else get_cytolytic_reference_stats()

        def z_list(gs: Sequence[str]) -> list[float]:
            vals = []
            for g in gs:
                if g in gene_to_idx and g in r_mean:
                    vals.append((float(ctrl_vec[gene_to_idx[g]]) - float(r_mean[g])) / max(float(r_sd[g]), 0.05))
            return vals if vals else [0.0]

        pro_z = (
            0.30 * float(np.mean(z_list(CYTOLYTIC_PRO_SENSITIZING_GENES["ifng_sensing"])))
            + 0.30 * float(np.mean(z_list(CYTOLYTIC_PRO_SENSITIZING_GENES["synapse_adhesion"])))
            + 0.25 * float(np.mean(z_list(CYTOLYTIC_PRO_SENSITIZING_GENES["death_receptor_extrinsic"])))
            + 0.15 * float(np.mean(z_list(CYTOLYTIC_PRO_SENSITIZING_GENES["mitochondrial_pro_apoptotic"])))
        )
        ap_pos = [max(0.0, zv) for zv in z_list(CYTOLYTIC_ANTI_RESISTANCE_GENES["anti_apoptotic_brakes"])]
        ch_pos = [max(0.0, zv) for zv in z_list(CYTOLYTIC_ANTI_RESISTANCE_GENES["immune_checkpoints_evasion"])]
        chk_armor = 0.50 * float(np.mean(ch_pos)) + 0.50 * float(np.sqrt(np.mean(np.square(ch_pos))))
        apop_armor = 0.50 * float(np.mean(ap_pos)) + 0.50 * float(np.sqrt(np.mean(np.square(ap_pos))))
        anti_armor = 0.55 * chk_armor + 0.45 * apop_armor

        basal_s = float(0.05 * (pro_z - 1.50 * anti_armor))
        out["basal_cytolytic_pro"] = float(0.05 * pro_z)
        out["basal_cytolytic_anti"] = float(0.05 * 1.50 * anti_armor)
        out["basal_S_cytolytic"] = basal_s
        out["post_S_cytolytic"] = float(basal_s + delta_s)
    return out


def compute_sheddase_score(
    lfc_vec: np.ndarray,
    gene_to_idx: Mapping[str, int],
    antigen: str,
    ctrl_vec: np.ndarray | None = None,
) -> dict[str, float]:
    """Compute antigen-specific ectodomain sheddase induction penalty (`delta_S_sheddase`)."""
    prim_genes = ANTIGEN_PRIMARY_SHEDDASSE_MAP.get(antigen, ["ADAM10", "ADAM17"])
    d_prim = mean_over_genes(lfc_vec, gene_to_idx, prim_genes)
    d_pan = mean_over_genes(lfc_vec, gene_to_idx, SHEDDASE_PRO_CLEAVAGE_GENES)
    d_timp = mean_over_genes(lfc_vec, gene_to_idx, SHEDDASE_ENDOGENOUS_INHIBITORS)
    delta_shed = 0.70 * d_prim + 0.30 * d_pan - 0.50 * d_timp
    res: dict[str, float] = {
        "delta_primary_sheddase": d_prim,
        "delta_pan_sheddase": d_pan,
        "delta_timp_inhibitors": d_timp,
        "delta_S_sheddase": float(delta_shed),
    }
    if ctrl_vec is not None:
        b_prim = mean_over_genes(ctrl_vec, gene_to_idx, prim_genes)
        b_timp = mean_over_genes(ctrl_vec, gene_to_idx, SHEDDASE_ENDOGENOUS_INHIBITORS)
        res["basal_primary_sheddase"] = b_prim
        res["basal_timp_inhibitors"] = b_timp
    return res


def compute_tw_prime_score(
    delta_lfc_tumor: float,
    organ_basal: Mapping[str, float],
    organ_delta_lfc: Mapping[str, float],
    delta_s_cytolytic: float,
    delta_s_sheddase: float,
    lambda_tox: float = 0.80,
    lambda_syn: float = 0.60,
    lambda_shed: float = 0.50,
    organ_weights: Mapping[str, float] | None = None,
) -> dict[str, float | str]:
    """Compute TW-Prime therapeutic window objective and decomposed vital-organ safety metrics."""
    worst_organ = "none"
    max_post_burden = 0.0
    max_basal_burden = 0.0
    max_organ_delta = -1e9
    worst_delta_organ = "none"
    max_induced_hazard = 0.0

    for org, b_val in organ_basal.items():
        w = float(organ_weights.get(org, 1.0)) if organ_weights else 1.0
        b_pos = max(0.0, float(b_val))
        d_val = float(organ_delta_lfc.get(org, 0.0))
        post_burden = w * max(0.0, b_pos + d_val)
        basal_only = w * b_pos
        ind_haz = w * (1.0 + 0.35 * b_pos) * max(0.0, d_val)
        if post_burden >= max_post_burden:
            max_post_burden = post_burden
            worst_organ = org
        if basal_only > max_basal_burden:
            max_basal_burden = basal_only
        if d_val > max_organ_delta:
            max_organ_delta = d_val
            worst_delta_organ = org
        if ind_haz > max_induced_hazard:
            max_induced_hazard = ind_haz

    if max_organ_delta < -1e8:
        max_organ_delta = 0.0

    score_tw = (
        float(delta_lfc_tumor)
        - lambda_tox * max_post_burden
        + lambda_syn * float(delta_s_cytolytic)
        - lambda_shed * float(delta_s_sheddase)
    )
    ceiling_shift = max_post_burden - max_basal_burden
    effective_delta_tox = max(ceiling_shift, max_induced_hazard) if max_induced_hazard > 0.0 else ceiling_shift
    net_gain_tw = (
        float(delta_lfc_tumor)
        - lambda_tox * effective_delta_tox
        + lambda_syn * float(delta_s_cytolytic)
        - lambda_shed * float(delta_s_sheddase)
    )
    differential_lfc_window = float(delta_lfc_tumor) - max_organ_delta

    return {
        "Score_TW": float(score_tw),
        "Net_Gain_TW": float(net_gain_tw),
        "Effective_Delta_Tox": float(effective_delta_tox),
        "Differential_LFC_Window": float(differential_lfc_window),
        "Max_Post_Vital_Burden": float(max_post_burden),
        "Max_Basal_Vital_Burden": float(max_basal_burden),
        "Max_Vital_Delta_LFC": float(max_organ_delta),
        "Dose_Limiting_Organ": worst_organ,
        "Peak_Induction_Organ": worst_delta_organ,
    }


def bootstrap_ci(
    values: Sequence[float] | np.ndarray,
    stat_fn=np.mean,
    n_boot: int = 1000,
    ci: float = 0.95,
    seed: int = 20261202,
) -> tuple[float, float, float]:
    """Return (point_estimate, ci_low, ci_high) via non-parametric bootstrap (1,000x default)."""
    arr = np.asarray(values, dtype=np.float64)
    arr = arr[~np.isnan(arr)]
    if arr.size == 0:
        return (float("nan"), float("nan"), float("nan"))
    est = float(stat_fn(arr))
    if arr.size == 1:
        return (est, est, est)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, arr.size, size=(n_boot, arr.size))
    boot_stats = np.apply_along_axis(stat_fn, 1, arr[idx])
    alpha = (1.0 - ci) / 2.0
    lo, hi = np.quantile(boot_stats, [alpha, 1.0 - alpha])
    return (est, float(lo), float(hi))


def paired_wilcoxon_with_fdr(
    df: pd.DataFrame,
    group_col: str,
    col_a: str,
    col_b: str,
    alternative: str = "two-sided",
) -> pd.DataFrame:
    """Compute paired Wilcoxon signed-rank tests + 1,000x bootstrap CIs + Benjamini-Hochberg FDR."""
    rows = []
    for grp, sub in df.groupby(group_col, sort=False):
        diff = (sub[col_a] - sub[col_b]).dropna().to_numpy(dtype=np.float64)
        n = int(diff.size)
        est, lo, hi = bootstrap_ci(diff, np.median, n_boot=1000)
        mean_est, m_lo, m_hi = bootstrap_ci(diff, np.mean, n_boot=1000)
        if n >= 5 and not np.allclose(diff, 0.0):
            res = stats.wilcoxon(diff, alternative=alternative, zero_method="wilcox")
            pval = float(res.pvalue)
            stat_v = float(res.statistic)
        else:
            pval = 1.0
            stat_v = float("nan")
        rows.append(
            {
                group_col: grp,
                "n_pairs": n,
                "mean_diff": mean_est,
                "mean_ci95_low": m_lo,
                "mean_ci95_high": m_hi,
                "median_diff": est,
                "median_ci95_low": lo,
                "median_ci95_high": hi,
                "wilcoxon_stat": stat_v,
                "p_value": pval,
            }
        )
    out = pd.DataFrame(rows)
    if not out.empty:
        out["fdr_bh"] = multipletests(out["p_value"].to_numpy(), method="fdr_bh")[1]
    return out


def pareto_frontier_mask(points: np.ndarray) -> np.ndarray:
    """Identify non-dominated Pareto-optimal rows where ALL columns are to be MAXIMIZED."""
    n = points.shape[0]
    is_efficient = np.ones(n, dtype=bool)
    for i in range(n):
        if is_efficient[i]:
            dominated_by_other = np.any(
                np.all(points >= points[i], axis=1) & np.any(points > points[i], axis=1)
            )
            if dominated_by_other:
                is_efficient[i] = False
    return is_efficient
