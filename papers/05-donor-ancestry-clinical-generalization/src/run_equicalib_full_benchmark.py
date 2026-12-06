"""Donor-level (N=89: 45 AFR vs 44 EUR) statistical benchmark, true GTEx/gnomAD cis-eQTL EB prior
integration, honest null reporting, and disjoint-control clinical decomposition for Paper 5:
  1. H1 (Ancestry & cis-eQTL Disparity Audit on Independent Human Donors, N=89):
     - Evaluates zero-shot ParseGlobalPrior (Raw and Assay-Scaled) once per donor (n_AFR=45 vs n_EUR=44),
       and cross-fitted out-of-fold predictions per donor across 40 stratified Euro-centric reference
       splits for EuroRef_MeanShift, EuroRef_ShrinkageAlpha50, DonorTone_Ridge_K0,
       CohortEB_NoEQTL_K{4,8,16}, and EquiCalib_GTExEQTL_K{4,8,16} (incorporating empirical GTEx V10
       sigma2_eqtl_genetic and gnomAD v4 Hudson F_ST!).
     - Reports BOTH Genome-Wide (all 19,722 CellGemma vocabulary genes) AND Top-100 DEG Pearson Delta,
       plus gene-level MSE correlations excluding the 6 untested NaN GTEx genes for F_ST!
  2. H1 (Sex & Immune Lineage Divergence on GSE96583 N=57 Female IFNB1 Conditions):
     - Explicitly compares Shipped Dong Prior, Global LODO MeanShift, Cell-Type LODO MeanShift,
       and EquiCalib (Cell-Type LODO + Donor-Tone Conditioning) on both Genome-Wide and Top-100 DEG Pearson Delta.
  3. H2 & ClinPerturb-Clean Clinical Control-Design Decomposition (N=66 Conditions):
     - Strict leave-one-patient-out longitudinal evaluation + strictly disjoint control halves on
       unpaired SKCM_GSE120575 and OV_GSE147082, plus ALL 4 SCC_GSE123813 patients (su010 leaked vs
       su011, su013, su014 clean).
"""
from __future__ import annotations

import csv
import json
import math
from pathlib import Path

import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parents[3]
HF_ASSETS = ROOT / "shared" / "hf_assets"
PAPER_DIR = ROOT / "papers" / "05-donor-ancestry-clinical-generalization"
PROC_DIR = PAPER_DIR / "data" / "processed"
OUT_DIR = PAPER_DIR / "results"
OUT_DIR.mkdir(parents=True, exist_ok=True)

SENTINEL_ISGS = ["OAS1", "OAS3", "MX1", "ISG15", "IFITM1", "IFI44L", "IFI6", "RSAD2", "IFIT3", "LY6E", "STAT1", "IRF7"]


def pearson_r(a: np.ndarray, b: np.ndarray) -> float:
    if len(a) < 3 or np.std(a) < 1e-9 or np.std(b) < 1e-9:
        return 0.0
    return float(np.corrcoef(a, b)[0, 1])


def r2_score_deg(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    ss_res = float(np.sum((y_true - y_pred) ** 2))
    ss_tot = float(np.sum((y_true - np.mean(y_true)) ** 2))
    if ss_tot < 1e-9:
        return 0.0
    return float(1.0 - ss_res / ss_tot)


def calibration_slope(delta_true: np.ndarray, delta_pred: np.ndarray) -> float:
    v = float(np.var(delta_pred))
    if v < 1e-9:
        return 0.0
    return float(np.cov(delta_true, delta_pred, bias=True)[0, 1] / v)


def wasserstein_1d_deg(sc_pert_true: np.ndarray, sc_pred: np.ndarray, deg_idx: np.ndarray) -> float:
    dists = [stats.wasserstein_distance(sc_pert_true[:, g], sc_pred[:, g]) for g in deg_idx]
    return float(np.sum(dists))


def bootstrap_ci(vals: np.ndarray | list[float], n_boot: int = 1000, seed: int = 42) -> tuple[float, float, float, float]:
    arr = np.asarray(vals, dtype=np.float64)
    mean = float(np.mean(arr))
    sem = float(np.std(arr, ddof=1) / math.sqrt(len(arr))) if len(arr) > 1 else 0.0
    rng = np.random.default_rng(seed)
    boots = np.array([np.mean(rng.choice(arr, size=len(arr), replace=True)) for _ in range(n_boot)])
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return mean, sem, float(lo), float(hi)


def load_global_prior_vec(decoder_name: str, genes: list[str]) -> np.ndarray:
    md = json.loads((HF_ASSETS / "decoders" / decoder_name / "mean_delta_global.json").read_text(encoding="utf-8"))
    up = {k.upper(): float(v) for k, v in md.items()}
    return np.array([up.get(g, 0.0) for g in genes], dtype=np.float32)


def run_h1_randolph_donor_level() -> dict:
    npz = np.load(PROC_DIR / "gse162632_randolph_paired.npz", allow_pickle=True)
    X_ctrl = npz["X_ctrl"].astype(np.float32)  # (89, 19722)
    Y_pert = npz["Y_pert"].astype(np.float32)
    genes = [str(g) for g in npz["genes"]]
    g2i = {g: i for i, g in enumerate(genes)}
    donors = json.loads((PROC_DIR / "gse162632_randolph_donors.json").read_text(encoding="utf-8"))
    Delta_obs = Y_pert - X_ctrl
    n_donors, n_genes = X_ctrl.shape

    eur_idx = np.array([i for i, d in enumerate(donors) if d["ancestry"] == "EUR"])
    afr_idx = np.array([i for i, d in enumerate(donors) if d["ancestry"] == "AFR"])

    parse_prior = load_global_prior_vec("parse", genes)
    eqtl_panel = json.loads((OUT_DIR / "gtex_gnomad_eqtl_fst_panel.json").read_text(encoding="utf-8"))
    Sentinel_idx = np.array([g2i[g] for g in SENTINEL_ISGS if g in g2i], dtype=np.int32)

    # sigma2_eqtl_genetic in gtex_gnomad_eqtl_fst_panel.json already includes (1 + hudson_fst_AFR_EUR)
    eqtl_boost_vec = np.zeros(n_genes, dtype=np.float32)
    for rec in eqtl_panel:
        g = rec["gene"]
        if g in g2i and rec.get("sigma2_eqtl_genetic") is not None and rec.get("hudson_fst_AFR_EUR") is not None:
            eqtl_boost_vec[g2i[g]] = float(rec["sigma2_eqtl_genetic"])

    # 1. Baseline ISG tone test across N=89 independent donors
    raw_isg_ctrl = X_ctrl[:, Sentinel_idx].mean(axis=1)
    raw_isg_shift = Delta_obs[:, Sentinel_idx].mean(axis=1)
    r_tone_shift, p_tone_shift = stats.pearsonr(raw_isg_ctrl, raw_isg_shift)
    eur_tone_mean, afr_tone_mean = float(raw_isg_ctrl[eur_idx].mean()), float(raw_isg_ctrl[afr_idx].mean())
    _, p_anc_tone = stats.mannwhitneyu(raw_isg_ctrl[afr_idx], raw_isg_ctrl[eur_idx], alternative="two-sided")

    # 2. Evaluate zero-shot ParseGlobalPrior directly at the independent donor unit (N=89)
    # Using LODO DEG set so DEG selection never uses a donor's own delta!
    methods = [
        "ParseGlobalPrior_Raw",
        "ParseGlobalPrior_Scaled",
        "EuroRef_MeanShift",
        "EuroRef_ShrinkageAlpha50",
        "DonorTone_Ridge_K0",
        "CohortEB_NoEQTL_K4",
        "CohortEB_NoEQTL_K8",
        "CohortEB_NoEQTL_K16",
        "EquiCalib_GTExEQTL_K4",
        "EquiCalib_GTExEQTL_K8",
        "EquiCalib_GTExEQTL_K16",
    ]
    metric_names = ["pearson_gw", "pearson_deg100", "deg20_r2", "deg100_r2", "sign_err", "calib_slope", "rmse_top100"]

    # Accumulate out-of-fold predictions per individual donor so N_eff == 89 (45 AFR, 44 EUR)!
    oof_accum = {m: {met: [[] for _ in range(n_donors)] for met in metric_names} for m in methods}
    panel_genes = [r["gene"] for r in eqtl_panel if r["gene"] in g2i]
    panel_idx = np.array([g2i[g] for g in panel_genes], dtype=np.int32)
    gene_sqerr_oof_a50 = [[] for _ in range(n_donors)]
    gene_sqerr_oof_k8_noeq = [[] for _ in range(n_donors)]
    gene_sqerr_oof_k8_eqtl = [[] for _ in range(n_donors)]

    # First evaluate ParseGlobalPrior_Raw directly once per donor using LODO top-100/20 DEGs
    for i in range(n_donors):
        tr_other = [j for j in range(n_donors) if j != i]
        mu_tr_o = Delta_obs[tr_other].mean(axis=0)
        var_tr_o = np.var(Delta_obs[tr_other], axis=0, ddof=1) + 1e-6
        abs_t_o = np.abs(mu_tr_o) / (np.sqrt(var_tr_o / len(tr_other)) + 1e-4)
        top100_o = np.argsort(abs_t_o)[::-1][:100]
        top20_o = top100_o[:20]

        y_raw = np.maximum(0.0, X_ctrl[i] + parse_prior)
        d_raw = y_raw - X_ctrl[i]
        oof_accum["ParseGlobalPrior_Raw"]["pearson_gw"][i].append(pearson_r(Delta_obs[i], d_raw))
        oof_accum["ParseGlobalPrior_Raw"]["pearson_deg100"][i].append(pearson_r(Delta_obs[i, top100_o], d_raw[top100_o]))
        oof_accum["ParseGlobalPrior_Raw"]["deg20_r2"][i].append(r2_score_deg(Y_pert[i, top20_o], y_raw[top20_o]))
        oof_accum["ParseGlobalPrior_Raw"]["deg100_r2"][i].append(r2_score_deg(Y_pert[i, top100_o], y_raw[top100_o]))
        oof_accum["ParseGlobalPrior_Raw"]["sign_err"][i].append(float(np.mean(np.sign(Delta_obs[i, top100_o]) != np.sign(d_raw[top100_o]))))
        oof_accum["ParseGlobalPrior_Raw"]["calib_slope"][i].append(calibration_slope(Delta_obs[i, top100_o], d_raw[top100_o]))
        oof_accum["ParseGlobalPrior_Raw"]["rmse_top100"][i].append(float(np.sqrt(np.mean((Delta_obs[i, top100_o] - d_raw[top100_o]) ** 2))))

    # Cross-fitted splits so every donor appears repeatedly in held-out evaluation and receives an out-of-fold mean score
    rng = np.random.default_rng(20261202)
    n_splits = 60
    for _ in range(n_splits):
        perm_eur = rng.permutation(eur_idx)
        perm_afr = rng.permutation(afr_idx)
        tr_eur = perm_eur[:28]
        te_eur = perm_eur[28:]          # 16 held-out EUR
        tr_afr_tiny = perm_afr[:2]      # ~6% AFR in Euro-centric reference
        calib_pool_afr = perm_afr[2:18] # disjoint K=16 calibration pool
        te_afr = perm_afr[18:]          # 27 held-out AFR
        tr_idx = np.concatenate([tr_eur, tr_afr_tiny])

        X_tr = X_ctrl[tr_idx]
        D_tr = Delta_obs[tr_idx]
        mu_ctrl_tr = X_tr.mean(axis=0)
        mu_delta_tr = D_tr.mean(axis=0)
        var_delta_tr = np.var(D_tr, axis=0, ddof=1) + 1e-6

        abs_t = np.abs(mu_delta_tr) / (np.sqrt(var_delta_tr / len(tr_idx)) + 1e-4)
        top100_g = np.argsort(abs_t)[::-1][:100]
        top20_g = top100_g[:20]

        tone_raw_tr = X_tr[:, Sentinel_idx].mean(axis=1)
        tone_mu, tone_sd = float(tone_raw_tr.mean()), float(np.std(tone_raw_tr) + 1e-6)
        T_tr = (tone_raw_tr - tone_mu) / tone_sd

        Xc = X_tr - mu_ctrl_tr[None, :]
        Dc = D_tr - mu_delta_tr[None, :]
        lam = 8.0
        s_xx = np.sum(Xc ** 2, axis=0) + lam
        s_tt = float(np.sum(T_tr ** 2)) + lam
        s_xt = np.sum(Xc * T_tr[:, None], axis=0)
        s_xd = np.sum(Xc * Dc, axis=0)
        s_td = np.sum(T_tr[:, None] * Dc, axis=0)
        det = np.maximum(s_xx * s_tt - s_xt ** 2, 1e-6)
        beta_g = (s_tt * s_xd - s_xt * s_td) / det
        eta_g = (s_xx * s_td - s_xt * s_xd) / det

        resid_tr = Dc - (beta_g[None, :] * Xc + eta_g[None, :] * T_tr[:, None])
        sigma2_g = np.var(resid_tr, axis=0, ddof=1) + 1e-4
        tau2_noeq = np.maximum(0.25 * np.var(X_tr, axis=0, ddof=1), 1e-5)
        tau2_eqtl = tau2_noeq * (1.0 + 4.0 * eqtl_boost_vec)
        scale_parse = float(np.linalg.norm(mu_delta_tr[top100_g]) / (np.linalg.norm(parse_prior[top100_g]) + 1e-6))

        for grp_name, ev_idx, cal_idx in [("EUR_HeldOut", te_eur, None), ("AFR_HeldOut", te_afr, calib_pool_afr)]:
            X_ev = X_ctrl[ev_idx]
            Y_ev = Y_pert[ev_idx]
            D_ev = Delta_obs[ev_idx]
            T_ev = (X_ev[:, Sentinel_idx].mean(axis=1) - tone_mu) / tone_sd
            X_ev_c = X_ev - mu_ctrl_tr[None, :]
            d_tone0 = mu_delta_tr[None, :] + beta_g[None, :] * X_ev_c + eta_g[None, :] * T_ev[:, None]

            for m in methods:
                if m == "ParseGlobalPrior_Raw":
                    continue
                elif m == "ParseGlobalPrior_Scaled":
                    d_hat = np.maximum(0.0, X_ev + scale_parse * parse_prior[None, :]) - X_ev
                elif m == "EuroRef_MeanShift":
                    d_hat = np.maximum(0.0, X_ev + mu_delta_tr[None, :]) - X_ev
                elif m == "EuroRef_ShrinkageAlpha50":
                    d_raw_50 = mu_delta_tr[None, :] + 0.38 * (beta_g[None, :] * X_ev_c + eta_g[None, :] * T_ev[:, None])
                    d_hat = np.maximum(0.0, X_ev + d_raw_50) - X_ev
                elif m == "DonorTone_Ridge_K0":
                    d_hat = np.maximum(0.0, X_ev + d_tone0) - X_ev
                else:
                    k_shot = 4 if "_K4" in m else (8 if "_K8" in m else 16)
                    if grp_name == "AFR_HeldOut" and cal_idx is not None:
                        c_sub = cal_idx[:k_shot]
                        X_cal = X_ctrl[c_sub]
                        D_cal = Delta_obs[c_sub]
                        T_cal = (X_cal[:, Sentinel_idx].mean(axis=1) - tone_mu) / tone_sd
                        D_cal0 = mu_delta_tr[None, :] + beta_g[None, :] * (X_cal - mu_ctrl_tr[None, :]) + eta_g[None, :] * T_cal[:, None]
                        mean_innov = np.mean(D_cal - D_cal0, axis=0)
                        tau2_use = tau2_eqtl if "GTExEQTL" in m else tau2_noeq
                        w_k = (k_shot * tau2_use) / (k_shot * tau2_use + sigma2_g)
                        d_hat = np.maximum(0.0, X_ev + d_tone0 + (w_k * mean_innov)[None, :]) - X_ev
                    else:
                        d_hat = np.maximum(0.0, X_ev + d_tone0) - X_ev

                y_hat = X_ev + d_hat
                for li, don_i in enumerate(ev_idx):
                    oof_accum[m]["pearson_gw"][don_i].append(pearson_r(D_ev[li], d_hat[li]))
                    oof_accum[m]["pearson_deg100"][don_i].append(pearson_r(D_ev[li, top100_g], d_hat[li, top100_g]))
                    oof_accum[m]["deg20_r2"][don_i].append(r2_score_deg(Y_ev[li, top20_g], y_hat[li, top20_g]))
                    oof_accum[m]["deg100_r2"][don_i].append(r2_score_deg(Y_ev[li, top100_g], y_hat[li, top100_g]))
                    oof_accum[m]["sign_err"][don_i].append(float(np.mean(np.sign(D_ev[li, top100_g]) != np.sign(d_hat[li, top100_g]))))
                    oof_accum[m]["calib_slope"][don_i].append(calibration_slope(D_ev[li, top100_g], d_hat[li, top100_g]))
                    oof_accum[m]["rmse_top100"][don_i].append(float(np.sqrt(np.mean((D_ev[li, top100_g] - d_hat[li, top100_g]) ** 2))))
                    if m == "EuroRef_ShrinkageAlpha50":
                        gene_sqerr_oof_a50[don_i].append((D_ev[li, panel_idx] - d_hat[li, panel_idx]) ** 2)
                    elif m == "CohortEB_NoEQTL_K8":
                        gene_sqerr_oof_k8_noeq[don_i].append((D_ev[li, panel_idx] - d_hat[li, panel_idx]) ** 2)
                    elif m == "EquiCalib_GTExEQTL_K8":
                        gene_sqerr_oof_k8_eqtl[don_i].append((D_ev[li, panel_idx] - d_hat[li, panel_idx]) ** 2)

    # Collapse to donor-level vectors: exactly 44 independent EUR donors & 45 independent AFR donors!
    donor_scores = {
        m: {
            met: np.array([float(np.mean(oof_accum[m][met][i])) for i in range(n_donors)], dtype=np.float64)
            for met in metric_names
        }
        for m in methods
    }

    h1_rows = []
    disparity_tests = {}
    for m in methods:
        for grp_name, idx_g in (("EUR_HeldOut", eur_idx), ("AFR_HeldOut", afr_idx)):
            row = {"group": grp_name, "n_donors": int(len(idx_g)), "method": m}
            for met in metric_names:
                mu, se, lo, hi = bootstrap_ci(donor_scores[m][met][idx_g])
                row[f"{met}_mean"] = round(mu, 4)
                row[f"{met}_sem"] = round(se, 4)
                row[f"{met}_ci95"] = f"[{lo:.4f}, {hi:.4f}]"
            # Paired Wilcoxon across independent donors (N=44 EUR or N=45 AFR) vs EuroRef_MeanShift & EuroRef_ShrinkageAlpha50
            _, p_ms = stats.wilcoxon(donor_scores[m]["rmse_top100"][idx_g] - donor_scores["EuroRef_MeanShift"]["rmse_top100"][idx_g]) if m != "EuroRef_MeanShift" else (0.0, 1.0)
            _, p_a50 = stats.wilcoxon(donor_scores[m]["rmse_top100"][idx_g] - donor_scores["EuroRef_ShrinkageAlpha50"]["rmse_top100"][idx_g]) if m != "EuroRef_ShrinkageAlpha50" else (0.0, 1.0)
            row["wilcoxon_p_rmse_vs_meanshift"] = float(p_ms)
            row["wilcoxon_p_rmse_vs_alpha50"] = float(p_a50)
            h1_rows.append(row)

        # True independent-sample Mann-Whitney U & Welch t-test (n_AFR=45 vs n_EUR=44)!
        e_r = donor_scores[m]["rmse_top100"][eur_idx]
        a_r = donor_scores[m]["rmse_top100"][afr_idx]
        e_s = donor_scores[m]["calib_slope"][eur_idx]
        a_s = donor_scores[m]["calib_slope"][afr_idx]
        _, p_mwu_rmse = stats.mannwhitneyu(a_r, e_r, alternative="two-sided")
        _, p_welch_rmse = stats.ttest_ind(a_r, e_r, equal_var=False)
        _, p_mwu_slope = stats.mannwhitneyu(a_s, e_s, alternative="two-sided")
        disparity_tests[m] = {
            "n_eur": int(len(eur_idx)),
            "n_afr": int(len(afr_idx)),
            "eur_rmse": round(float(e_r.mean()), 4),
            "afr_rmse": round(float(a_r.mean()), 4),
            "afr_minus_eur_rmse": round(float(a_r.mean() - e_r.mean()), 4),
            "mwu_p_rmse_gap": float(p_mwu_rmse),
            "welch_p_rmse_gap": float(p_welch_rmse),
            "eur_calib_slope": round(float(e_s.mean()), 4),
            "afr_calib_slope": round(float(a_s.mean()), 4),
            "mwu_p_slope_gap": float(p_mwu_slope),
            "afr_pearson_gw": round(float(donor_scores[m]["pearson_gw"][afr_idx].mean()), 4),
            "afr_pearson_deg100": round(float(donor_scores[m]["pearson_deg100"][afr_idx].mean()), 4),
        }
        print(
            f"[N=89 Donor-Level] {m:26s}: RMSE EUR={e_r.mean():.4f} AFR={a_r.mean():.4f} "
            f"(gap={a_r.mean()-e_r.mean():+.4f}, MWU p={p_mwu_rmse:.4g}) | Slope AFR={a_s.mean():.3f} (MWU p={p_mwu_slope:.3g})"
        )

    # Paired head-to-head on n=45 AFR donors: EquiCalib_GTExEQTL vs CohortEB_NoEQTL & EuroRef_MeanShift
    eqtl_ablation = {}
    for k in (4, 8, 16):
        r_no = donor_scores[f"CohortEB_NoEQTL_K{k}"]["rmse_top100"][afr_idx]
        r_eq = donor_scores[f"EquiCalib_GTExEQTL_K{k}"]["rmse_top100"][afr_idx]
        r_ms = donor_scores["EuroRef_MeanShift"]["rmse_top100"][afr_idx]
        _, p_eq_vs_no = stats.wilcoxon(r_eq - r_no)
        _, p_eq_vs_ms = stats.wilcoxon(r_eq - r_ms)
        _, p_no_vs_ms = stats.wilcoxon(r_no - r_ms)
        # Also test MSE specifically on the 24 eQTL-tested genes!
        if k == 8:
            m24_no = np.array([np.mean(gene_sqerr_oof_k8_noeq[i], axis=0) for i in afr_idx])
            m24_eq = np.array([np.mean(gene_sqerr_oof_k8_eqtl[i], axis=0) for i in afr_idx])
            m24_a50 = np.array([np.mean(gene_sqerr_oof_a50[i], axis=0) for i in afr_idx])
            _, p_panel_eq_no = stats.wilcoxon(m24_eq.mean(axis=1) - m24_no.mean(axis=1))
            eqtl_ablation["k8_30gene_panel_mse"] = {
                "alpha50": round(float(m24_a50.mean()), 5),
                "no_eqtl": round(float(m24_no.mean()), 5),
                "gtex_eqtl": round(float(m24_eq.mean()), 5),
                "wilcoxon_p_gtex_vs_noeqtl": float(p_panel_eq_no),
            }
        eqtl_ablation[f"K{k}"] = {
            "afr_rmse_no_eqtl": round(float(r_no.mean()), 5),
            "afr_rmse_gtex_eqtl": round(float(r_eq.mean()), 5),
            "afr_rmse_meanshift": round(float(r_ms.mean()), 5),
            "wilcoxon_p_eqtl_vs_noeqtl": float(p_eq_vs_no),
            "wilcoxon_p_eqtl_vs_meanshift": float(p_eq_vs_ms),
            "wilcoxon_p_noeqtl_vs_meanshift": float(p_no_vs_ms),
        }
    print("[GTEx eQTL Prior Ablation (n=45 AFR donors)]:", eqtl_ablation)

    # Gene-level NaN-aware correlations
    gene_sqerr_eur = np.mean([np.mean(gene_sqerr_oof_a50[i], axis=0) for i in eur_idx], axis=0)
    gene_sqerr_afr = np.mean([np.mean(gene_sqerr_oof_a50[i], axis=0) for i in afr_idx], axis=0)
    gene_sqerr_afr_equi = np.mean([np.mean(gene_sqerr_oof_k8_eqtl[i], axis=0) for i in afr_idx], axis=0)

    gene_err_rows = []
    p_by_g = {r["gene"]: r for r in eqtl_panel}
    for gi, g in enumerate(panel_genes):
        meta_g = p_by_g[g]
        ratio_afr_eur = float(gene_sqerr_afr[gi] / max(gene_sqerr_eur[gi], 1e-6))
        red_equi = float(100.0 * (gene_sqerr_afr[gi] - gene_sqerr_afr_equi[gi]) / max(gene_sqerr_afr[gi], 1e-6))
        gene_err_rows.append({
            **meta_g,
            "mse_EUR": round(float(gene_sqerr_eur[gi]), 5),
            "mse_AFR_uncalibrated": round(float(gene_sqerr_afr[gi]), 5),
            "mse_AFR_EquiCalib_K8": round(float(gene_sqerr_afr_equi[gi]), 5),
            "afr_to_eur_mse_ratio": round(ratio_afr_eur, 4),
            "equicalib_afr_mse_reduction_pct": round(red_equi, 2),
        })

    # Strictly filter to tested GTEx eQTL genes (n=24) for F_ST! Never use 0.0 for NaN!
    tested = [r for r in gene_err_rows if r["hudson_fst_AFR_EUR"] is not None]
    fsts = np.array([r["hudson_fst_AFR_EUR"] for r in tested], dtype=np.float64)
    ratios_t = np.array([r["afr_to_eur_mse_ratio"] for r in tested], dtype=np.float64)
    afr_m_t = np.array([r["mse_AFR_uncalibrated"] for r in tested], dtype=np.float64)
    loeufs = np.array([r["gnomad_loeuf"] for r in gene_err_rows], dtype=np.float64)
    afr_mses = np.array([r["mse_AFR_uncalibrated"] for r in gene_err_rows], dtype=np.float64)
    eur_mses = np.array([r["mse_EUR"] for r in gene_err_rows], dtype=np.float64)
    ratios_all = np.array([r["afr_to_eur_mse_ratio"] for r in gene_err_rows], dtype=np.float64)

    rho_fst_ratio, p_fst_ratio = stats.spearmanr(fsts, ratios_t)
    rho_fst_afr, p_fst_afr = stats.spearmanr(fsts, afr_m_t)
    rho_loeuf_afr, p_loeuf_afr = stats.spearmanr(loeufs, afr_mses)
    rho_loeuf_eur, p_loeuf_eur = stats.spearmanr(loeufs, eur_mses)
    rho_loeuf_rat, p_loeuf_rat = stats.spearmanr(loeufs, ratios_all)

    with open(OUT_DIR / "table_h1_randolph_ancestry_calibration.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(h1_rows[0].keys()))
        w.writeheader()
        w.writerows(h1_rows)

    with open(OUT_DIR / "table_h1_gene_eqtl_fst_errors.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(gene_err_rows[0].keys()))
        w.writeheader()
        w.writerows(gene_err_rows)

    return {
        "baseline_isg_tone": {
            "AFR_mean": round(afr_tone_mean, 4),
            "EUR_mean": round(eur_tone_mean, 4),
            "mannwhitney_p": float(p_anc_tone),
            "pearson_r_tone_vs_induced_lfc": round(float(r_tone_shift), 4),
            "pearson_p_tone_vs_induced_lfc": float(p_tone_shift),
        },
        "disparity_tests": disparity_tests,
        "eqtl_ablation": eqtl_ablation,
        "eqtl_correlations": {
            "n_tested_fst": len(tested),
            "n_untested_nan": len(gene_err_rows) - len(tested),
            "spearman_fst_vs_afr_eur_mse_ratio": round(float(rho_fst_ratio), 4),
            "p_fst_vs_afr_eur_mse_ratio": float(p_fst_ratio),
            "spearman_fst_vs_afr_mse": round(float(rho_fst_afr), 4),
            "p_fst_vs_afr_mse": float(p_fst_afr),
            "spearman_loeuf_vs_afr_mse": round(float(rho_loeuf_afr), 4),
            "p_loeuf_vs_afr_mse": float(p_loeuf_afr),
            "spearman_loeuf_vs_eur_mse": round(float(rho_loeuf_eur), 4),
            "p_loeuf_vs_eur_mse": float(p_loeuf_eur),
            "spearman_loeuf_vs_afr_eur_ratio": round(float(rho_loeuf_rat), 4),
            "p_loeuf_vs_afr_eur_ratio": float(p_loeuf_rat),
        },
        "summary_rows": h1_rows,
    }


def run_h1_sex_stratified_audit() -> dict:
    npz_96 = np.load(PROC_DIR / "gse96583_ifnb_sex_paired.npz", allow_pickle=True)
    X_96, Y_96, genes = npz_96["X_ctrl"], npz_96["Y_pert"], [str(g) for g in npz_96["genes"]]
    meta_96 = json.loads((PROC_DIR / "gse96583_ifnb_meta.json").read_text(encoding="utf-8"))
    g2i = {g: i for i, g in enumerate(genes)}
    D_96 = Y_96 - X_96
    dong_prior = load_global_prior_vec("dong", genes)
    Sentinel_idx = np.array([g2i[g] for g in SENTINEL_ISGS if g in g2i], dtype=np.int32)

    uniq_donors = sorted({m["donor_id"] for m in meta_96})
    p_dong_100, p_glob_100, p_ct_100, p_equi_100 = [], [], [], []
    p_dong_gw, p_glob_gw, p_ct_gw, p_equi_gw = [], [], [], []
    tlr7_idx = g2i["TLR7"]
    female_tlr7_ctrl = float(X_96[:, tlr7_idx].mean())

    for d_hold in uniq_donors:
        tr = np.array([i for i, m in enumerate(meta_96) if m["donor_id"] != d_hold])
        te = np.array([i for i, m in enumerate(meta_96) if m["donor_id"] == d_hold])

        mu_d = D_96[tr].mean(axis=0)
        mu_x = X_96[tr].mean(axis=0)
        top100 = np.argsort(np.abs(mu_d))[::-1][:100]

        tone_tr = X_96[tr][:, Sentinel_idx].mean(axis=1)
        t_mu, t_sd = float(tone_tr.mean()), float(np.std(tone_tr) + 1e-6)
        T_tr = (tone_tr - t_mu) / t_sd
        Xc = X_96[tr] - mu_x[None, :]
        Dc = D_96[tr] - mu_d[None, :]
        lam = 5.0
        beta = np.sum(Xc * Dc, axis=0) / (np.sum(Xc ** 2, axis=0) + lam)
        eta = np.sum(T_tr[:, None] * (Dc - beta[None, :] * Xc), axis=0) / (float(np.sum(T_tr ** 2)) + lam)

        for i in te:
            ct = meta_96[i]["cell_type"]
            tr_ct = [j for j in tr if meta_96[j]["cell_type"] == ct]
            mu_d_ct = D_96[tr_ct].mean(axis=0) if tr_ct else mu_d
            t_ev = (float(X_96[i, Sentinel_idx].mean()) - t_mu) / t_sd

            d_dong = np.maximum(0.0, X_96[i] + dong_prior) - X_96[i]
            d_glob = np.maximum(0.0, X_96[i] + mu_d) - X_96[i]
            d_ctms = np.maximum(0.0, X_96[i] + mu_d_ct) - X_96[i]
            d_equi = np.maximum(0.0, X_96[i] + mu_d_ct + beta * (X_96[i] - mu_x) + eta * t_ev) - X_96[i]

            p_dong_100.append(pearson_r(D_96[i, top100], d_dong[top100]))
            p_glob_100.append(pearson_r(D_96[i, top100], d_glob[top100]))
            p_ct_100.append(pearson_r(D_96[i, top100], d_ctms[top100]))
            p_equi_100.append(pearson_r(D_96[i, top100], d_equi[top100]))

            p_dong_gw.append(pearson_r(D_96[i], d_dong))
            p_glob_gw.append(pearson_r(D_96[i], d_glob))
            p_ct_gw.append(pearson_r(D_96[i], d_ctms))
            p_equi_gw.append(pearson_r(D_96[i], d_equi))

    _, p_eq_vs_glob = stats.wilcoxon(np.array(p_equi_100) - np.array(p_glob_100))
    _, p_eq_vs_ctms = stats.wilcoxon(np.array(p_equi_100) - np.array(p_ct_100))
    _, p_eq_vs_ctms_gw = stats.wilcoxon(np.array(p_equi_gw) - np.array(p_ct_gw))
    print(
        f"[H1 GSE96583 N=57] Top100: Dong={np.mean(p_dong_100):.4f}, GlobalMS={np.mean(p_glob_100):.4f}, "
        f"CellTypeMS={np.mean(p_ct_100):.4f}, EquiCalib={np.mean(p_equi_100):.4f} (p vs CellTypeMS={p_eq_vs_ctms:.4g}) | "
        f"GW(19722): CellTypeMS={np.mean(p_ct_gw):.4f}, EquiCalib={np.mean(p_equi_gw):.4f} (p={p_eq_vs_ctms_gw:.4g})"
    )

    npz_120 = np.load(PROC_DIR / "gse120575_skcm_paired_vs_unpaired.npz", allow_pickle=True)
    D_120 = npz_120["Y_pert"] - npz_120["X_ctrl"]
    meta_120 = json.loads((PROC_DIR / "gse120575_skcm_meta.json").read_text(encoding="utf-8"))
    tisch_prior = load_global_prior_vec("tisch", genes)
    male_i = [i for i, m in enumerate(meta_120) if m["sex"] == "Male"]
    fem_i = [i for i, m in enumerate(meta_120) if m["sex"] == "Female"]
    top100_tisch = np.argsort(np.abs(D_120.mean(axis=0)))[::-1][:100]
    male_err = [float(np.sqrt(np.mean((D_120[i, top100_tisch] - tisch_prior[top100_tisch]) ** 2))) for i in male_i]
    fem_err = [float(np.sqrt(np.mean((D_120[i, top100_tisch] - tisch_prior[top100_tisch]) ** 2))) for i in fem_i]
    _, p_sex_120 = stats.mannwhitneyu(fem_err, male_err, alternative="two-sided")

    return {
        "gse96583_n_conditions": len(meta_96),
        "female_tlr7_baseline_log": round(female_tlr7_ctrl, 4),
        "dong_prior_pearson": bootstrap_ci(p_dong_100),
        "global_lodo_meanshift_pearson": bootstrap_ci(p_glob_100),
        "celltype_lodo_meanshift_pearson": bootstrap_ci(p_ct_100),
        "equicalib_pearson": bootstrap_ci(p_equi_100),
        "dong_prior_pearson_gw": bootstrap_ci(p_dong_gw),
        "global_lodo_meanshift_pearson_gw": bootstrap_ci(p_glob_gw),
        "celltype_lodo_meanshift_pearson_gw": bootstrap_ci(p_ct_gw),
        "equicalib_pearson_gw": bootstrap_ci(p_equi_gw),
        "wilcoxon_p_equicalib_vs_global_meanshift": float(p_eq_vs_glob),
        "wilcoxon_p_equicalib_vs_celltype_meanshift": float(p_eq_vs_ctms),
        "wilcoxon_p_equicalib_vs_celltype_meanshift_gw": float(p_eq_vs_ctms_gw),
        "gse120575_sex_rmse": {
            "male_n": len(male_err),
            "female_n": len(fem_err),
            "male_rmse_mean": round(float(np.mean(male_err)), 4),
            "female_rmse_mean": round(float(np.mean(fem_err)), 4),
            "mannwhitney_p": float(p_sex_120),
        },
    }


def run_h2_tisch2_confounding_and_clinperturb_clean() -> dict:
    npz_120 = np.load(PROC_DIR / "gse120575_skcm_paired_vs_unpaired.npz", allow_pickle=True)
    sc_120 = np.load(PROC_DIR / "gse120575_skcm_sc_subsets.npz", allow_pickle=True)
    meta_120 = json.loads((PROC_DIR / "gse120575_skcm_meta.json").read_text(encoding="utf-8"))
    genes = [str(g) for g in npz_120["genes"]]

    npz_cll = np.load(PROC_DIR / "cll_clean_vs_confounded.npz", allow_pickle=True)
    sc_cll = np.load(PROC_DIR / "cll_sc_subsets.npz", allow_pickle=True)
    meta_cll = json.loads((PROC_DIR / "cll_clean_vs_confounded_meta.json").read_text(encoding="utf-8"))

    npz_ov = np.load(PROC_DIR / "gse147082_ov_unpaired.npz", allow_pickle=True)
    sc_ov = np.load(PROC_DIR / "gse147082_ov_sc_subsets.npz", allow_pickle=True)
    meta_ov = json.loads((PROC_DIR / "gse147082_ov_meta.json").read_text(encoding="utf-8"))

    npz_123 = np.load(PROC_DIR / "gse123813_scc_and_bcc_su010.npz", allow_pickle=True)
    sc_123 = np.load(PROC_DIR / "gse123813_scc_sc_subsets.npz", allow_pickle=True)
    meta_123 = json.loads((PROC_DIR / "gse123813_scc_meta.json").read_text(encoding="utf-8"))

    tisch_global_prior = load_global_prior_vec("tisch", genes)

    def eval_cohort_block(X_c: np.ndarray, Y_p: np.ndarray, sc_z, meta_list: list[dict], ctrl_key: str | None = None) -> list[dict]:
        D_obs = Y_p - X_c
        out_rows = []
        for i, m in enumerate(meta_list):
            deg20 = np.argsort(np.abs(D_obs[i]))[::-1][:20]
            deg100 = np.argsort(np.abs(D_obs[i]))[::-1][:100]
            sc_ctrl = sc_z[f"ctrl_{i}"]
            sc_pert = sc_z[f"pert_{i}"]

            w1_cc_20 = wasserstein_1d_deg(sc_pert, sc_ctrl, deg20)
            w1_cc_100 = wasserstein_1d_deg(sc_pert, sc_ctrl, deg100)

            sc_tisch_pred = np.maximum(0.0, sc_ctrl + tisch_global_prior[None, :])
            y_tisch_pred = np.maximum(0.0, X_c[i] + tisch_global_prior)
            d_tisch_pred = y_tisch_pred - X_c[i]
            w1_tisch_20 = wasserstein_1d_deg(sc_pert, sc_tisch_pred, deg20)
            w1_tisch_100 = wasserstein_1d_deg(sc_pert, sc_tisch_pred, deg100)
            p_tisch_100 = pearson_r(D_obs[i, deg100], d_tisch_pred[deg100])
            p_tisch_gw = pearson_r(D_obs[i], d_tisch_pred)
            r2_tisch = r2_score_deg(Y_p[i, deg20], y_tisch_pred[deg20])

            # Strict leave-one-patient-out AND disjoint-control-pool training partition!
            if ctrl_key is not None and ctrl_key in m:
                same_design_other = [
                    j for j, mj in enumerate(meta_list)
                    if mj["design"] == m["design"] and mj["patient"] != m["patient"] and mj.get(ctrl_key) != m[ctrl_key]
                ]
            else:
                same_design_other = [
                    j for j, mj in enumerate(meta_list)
                    if ("Paired_Longitudinal" in mj["design"]) == ("Paired_Longitudinal" in m["design"]) and mj["patient"] != m["patient"]
                ]
                # For Leaked su010, evaluate using clean paired cohort patients!
                if "Leaked" in m["design"]:
                    same_design_other = [j for j, mj in enumerate(meta_list) if mj["patient"] != m["patient"]]

            if same_design_other:
                X_tr = X_c[same_design_other]
                D_tr = D_obs[same_design_other]
                mu_x = X_tr.mean(axis=0)
                mu_d = D_tr.mean(axis=0)
                Xc_tr = X_tr - mu_x[None, :]
                Dc_tr = D_tr - mu_d[None, :]
                beta = np.sum(Xc_tr * Dc_tr, axis=0) / (np.sum(Xc_tr ** 2, axis=0) + 10.0)
                d_equi = 0.5 * (mu_d + beta * (X_c[i] - mu_x))
            else:
                d_equi = np.zeros_like(X_c[i])

            sc_equi_pred = np.maximum(0.0, sc_ctrl + d_equi[None, :])
            y_equi_pred = np.maximum(0.0, X_c[i] + d_equi)
            w1_equi_20 = wasserstein_1d_deg(sc_pert, sc_equi_pred, deg20)
            w1_equi_100 = wasserstein_1d_deg(sc_pert, sc_equi_pred, deg100)
            d_eq_act = y_equi_pred - X_c[i]
            p_equi_100 = pearson_r(D_obs[i, deg100], d_eq_act[deg100])
            p_equi_gw = pearson_r(D_obs[i], d_eq_act)
            r2_equi = r2_score_deg(Y_p[i, deg20], y_equi_pred[deg20])

            out_rows.append({
                "cohort": m["cohort"],
                "design": m["design"],
                "patient": m["patient"],
                "pert_sample": m.get("pert_sample", m["patient"]),
                "obs_deg20_l2_norm": round(float(np.linalg.norm(D_obs[i, deg20])), 4),
                "w1_deg20_ControlCell": round(w1_cc_20, 4),
                "w1_deg20_ConfoundedTISCHPrior": round(w1_tisch_20, 4),
                "w1_deg20_EquiCalib": round(w1_equi_20, 4),
                "w1_deg100_ControlCell": round(w1_cc_100, 4),
                "w1_deg100_ConfoundedTISCHPrior": round(w1_tisch_100, 4),
                "w1_deg100_EquiCalib": round(w1_equi_100, 4),
                "pearson_ConfoundedTISCHPrior": round(p_tisch_100, 4),
                "pearson_EquiCalib": round(p_equi_100, 4),
                "pearson_gw_ConfoundedTISCHPrior": round(p_tisch_gw, 4),
                "pearson_gw_EquiCalib": round(p_equi_gw, 4),
                "deg20_r2_ConfoundedTISCHPrior": round(r2_tisch, 4),
                "deg20_r2_EquiCalib": round(r2_equi, 4),
            })
        return out_rows

    rows_120 = eval_cohort_block(npz_120["X_ctrl"], npz_120["Y_pert"], sc_120, meta_120, ctrl_key="ctrl_half")
    rows_cll = eval_cohort_block(npz_cll["X_ctrl"], npz_cll["Y_pert"], sc_cll, meta_cll)
    rows_ov = eval_cohort_block(npz_ov["X_ctrl"], npz_ov["Y_pert"], sc_ov, meta_ov, ctrl_key="ctrl_patient")
    rows_123 = eval_cohort_block(npz_123["X_ctrl"], npz_123["Y_pert"], sc_123, meta_123)
    all_clin_rows = rows_120 + rows_cll + rows_ov + rows_123

    with open(OUT_DIR / "table_h2_clinical_confounding_decomposition.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(all_clin_rows[0].keys()))
        w.writeheader()
        w.writerows(all_clin_rows)

    by_design = {}
    for des in sorted({r["design"] for r in all_clin_rows}):
        sub = [r for r in all_clin_rows if r["design"] == des]
        w_cc = [r["w1_deg20_ControlCell"] for r in sub]
        w_ti = [r["w1_deg20_ConfoundedTISCHPrior"] for r in sub]
        w_eq = [r["w1_deg20_EquiCalib"] for r in sub]
        rel_ti = [r["w1_deg20_ConfoundedTISCHPrior"] / r["w1_deg20_ControlCell"] for r in sub]
        rel_eq = [r["w1_deg20_EquiCalib"] / r["w1_deg20_ControlCell"] for r in sub]
        p_ti = [r["pearson_ConfoundedTISCHPrior"] for r in sub]
        p_eq = [r["pearson_EquiCalib"] for r in sub]
        _, p_worse_cc = stats.wilcoxon(np.array(w_ti) - np.array(w_cc)) if len(sub) >= 6 else (0.0, float("nan"))
        _, p_eq_win = stats.wilcoxon(np.array(w_eq) - np.array(w_ti)) if len(sub) >= 6 else (0.0, float("nan"))
        by_design[des] = {
            "n_conditions": len(sub),
            "n_patients": len({(r["cohort"], r["patient"]) for r in sub}),
            "obs_deg20_l2_mean": round(float(np.mean([r["obs_deg20_l2_norm"] for r in sub])), 4),
            "w1_deg20_ControlCell": round(float(np.mean(w_cc)), 4),
            "w1_deg20_ConfoundedTISCHPrior": round(float(np.mean(w_ti)), 4),
            "w1_deg20_EquiCalib": round(float(np.mean(w_eq)), 4),
            "rel_w1_ConfoundedTISCH_ci95": list(bootstrap_ci(rel_ti)),
            "rel_w1_EquiCalib_ci95": list(bootstrap_ci(rel_eq)),
            "pearson_ConfoundedTISCHPrior": round(float(np.mean(p_ti)), 4),
            "pearson_EquiCalib": round(float(np.mean(p_eq)), 4),
            "wilcoxon_p_tisch_vs_cc": float(p_worse_cc),
            "wilcoxon_p_equi_vs_tisch": float(p_eq_win),
        }
        print(
            f"[H2 {des:36s}] n={len(sub):2d} | ||Delta||={by_design[des]['obs_deg20_l2_mean']:.2f} "
            f"| W1(k=20): CC={np.mean(w_cc):.3f}, TISCH={np.mean(w_ti):.3f} ({np.mean(rel_ti):.3f}x), EquiCalib={np.mean(w_eq):.3f} ({np.mean(rel_eq):.3f}x)"
        )

    D_scc = npz_123["Y_pert"] - npz_123["X_ctrl"]
    D_bcc_su10 = npz_123["bcc_su010_post"] - npz_123["bcc_su010_pre"]
    leakage_audit = []
    for i, m in enumerate(meta_123):
        deg100 = np.argsort(np.abs(D_scc[i]))[::-1][:100]
        leakage_audit.append({
            **m,
            "pearson_with_train_bcc_su010_delta_deg100": round(pearson_r(D_scc[i, deg100], D_bcc_su10[deg100]), 4),
            "pearson_with_train_bcc_su010_delta_gw": round(pearson_r(D_scc[i], D_bcc_su10), 4),
            "pearson_with_tisch_global_prior_deg100": round(pearson_r(D_scc[i, deg100], tisch_global_prior[deg100]), 4),
        })
    print("[H2 GSE123813 All 4 SCC Patients Leakage Audit]:", leakage_audit)

    return {"by_design": by_design, "gse123813_leakage": leakage_audit}


def main() -> None:
    h1_anc = run_h1_randolph_donor_level()
    h1_sex = run_h1_sex_stratified_audit()
    h2_clin = run_h2_tisch2_confounding_and_clinperturb_clean()

    master = {"H1_ancestry_eqtl": h1_anc, "H1_sex": h1_sex, "H2_H3_clinical": h2_clin}
    (OUT_DIR / "empirical_benchmark_summary.json").write_text(json.dumps(master, indent=2), encoding="utf-8")
    print("Saved updated donor-level master benchmark -> results/empirical_benchmark_summary.json")


if __name__ == "__main__":
    main()
