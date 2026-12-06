"""Deterministically compile manuscript/supplementary.md (Notes 1-3 + Tables S1-S8) from verified results."""

from __future__ import annotations

import json
from pathlib import Path
import numpy as np
import pandas as pd
from safetensors.torch import load_file

PAPER_DIR = Path(__file__).resolve().parents[1]
RESULTS_DIR = PAPER_DIR / "results"
MS_DIR = PAPER_DIR / "manuscript"
HF_DEC_DIR = PAPER_DIR.parents[1] / "shared" / "hf_assets" / "decoders"


def fmt_p(p: float) -> str:
    if pd.isna(p):
        return "N/A"
    if p == 0.0:
        return "< 1e-300"
    if p < 1e-4:
        return f"{p:.2e}"
    return f"{p:.4f}"


def fmt_anova(df_an: pd.DataFrame) -> str:
    """Format split-blocked Type II ANOVA table including % Total SS, % Within-Split Design SS, and Total row."""
    out = []
    for _, r in df_an.iterrows():
        term = str(r["term"])
        is_res = term in ("Residual", "Total")
        is_split = term == "split"
        pct_tot = f"{float(r['pct_total_ss']):.2f}%" if pd.notna(r.get("pct_total_ss")) else f"{100.0 * float(r['eta_sq_total']):.2f}%"
        pct_ws = "N/A" if (is_res or is_split or pd.isna(r.get("pct_within_split_ss"))) else f"{float(r['pct_within_split_ss']):.2f}%"
        if term == "Residual" and pd.notna(r.get("pct_within_split_ss")):
            pct_ws = f"{float(r['pct_within_split_ss']):.2f}%"
        out.append(
            {
                "Source of Variation": term,
                "df": int(r["df"]),
                "Type II Sum Sq": f"{float(r['sum_sq']):.3f}",
                "% Total SS": pct_tot,
                "% Within-Split SS": pct_ws,
                "Partial η²": "N/A" if is_res else f"{float(r['partial_eta_sq']):.3f}",
                "F-Statistic": "N/A" if is_res else f"{float(r['f_stat']):.2f}",
                "p-Value": "N/A" if is_res else fmt_p(float(r["p_value"])),
            }
        )
    return df_to_md(pd.DataFrame(out))


def df_to_md(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    header = "| " + " | ".join(cols) + " |"
    sep = "| " + " | ".join([":---" if i == 0 else "---:" for i in range(len(cols))]) + " |"
    rows = [header, sep]
    for _, row in df.iterrows():
        vals = [str(row[c]) for c in cols]
        rows.append("| " + " | ".join(vals) + " |")
    return "\n".join(rows)


def main() -> None:
    meta_pub = json.loads((RESULTS_DIR / "published_32settings_meta_summary.json").read_text(encoding="utf-8"))
    pub_m30 = pd.read_csv(RESULTS_DIR / "published_matched30_decomposition.csv")
    tbl1 = pd.read_csv(RESULTS_DIR / "table1_global_factorial_summary.csv")
    an_nr = pd.read_csv(RESULTS_DIR / "factorial_anova_within_split_design_variance.csv")
    an_r2 = pd.read_csv(RESULTS_DIR / "factorial_anova_within_split_degr2.csv")
    sh_loc = pd.read_csv(RESULTS_DIR / "shapley_gain_attribution.csv")
    priors13 = pd.read_csv(RESULTS_DIR / "pretrained_13decoders_prior_audit.csv")
    sum_path = RESULTS_DIR / "factorial_13splits_summary.csv"
    df_sum = pd.read_csv(sum_path if sum_path.exists() else (RESULTS_DIR / "factorial_12splits_summary.csv"))
    s2 = pd.read_csv(RESULTS_DIR / "stage2_decoder_alpha_sweep.csv")
    w_h1 = pd.read_csv(RESULTS_DIR / "h1_paired_wilcoxon_bh.csv")
    w_h2 = pd.read_csv(RESULTS_DIR / "h2_inert_fp_deg_wilcoxon.csv")
    h2h_sum = pd.read_csv(RESULTS_DIR / "cellgemma_4bit_head_to_head_summary.csv")
    h2h_panel = pd.read_csv(RESULTS_DIR / "cellgemma_4bit_unfiltered_panel.csv")

    # --- Dynamic ANOVA & Stage-2 scalars for Note 1 ---
    def _an_row(term_name: str) -> pd.Series:
        return an_nr[an_nr["term"] == term_name].iloc[0]

    r_obj = _an_row("objective")
    r_alp = _an_row("alpha_str")
    r_int = _an_row("objective:alpha_str")
    r_tot = _an_row("Total")
    n_models = int(r_tot["df"]) + 1
    n_splits = int(df_sum["split"].nunique())

    # --- Table S1a: Full 32-Setting Audit ---
    model_names_pretty = {
        "CellGemma": "CellGemma (Δ̄ Residual, α=50)",
        "CellGemma_a1": "CellGemma (Δ̄ Residual, α=1)",
        "MLP_Residual": "MLP + Δ̄ Residual (α=1)",
        "Rhaister": "Rhaister (13 seen settings)",
        "MS": "Mean-Shift Prior (Δ̄)",
        "TxPert": "TxPert (Direct, α=1)",
        "STATE_SE_600M": "STATE-SE 600M (Direct)",
        "Tx1_3B": "Tx1-3B (Direct)",
        "GEARS": "GEARS (Direct, α=1)",
        "MLP": "MLP Direct (α=1)",
        "C2S_Scale_27B": "C2S-Scale 27B (Direct)",
        "scGPT": "scGPT 53M (Direct)",
    }
    s1_rows = []
    for k, label in model_names_pretty.items():
        pd_d = meta_pub["pearson_delta"].get(k, {})
        r2_d = meta_pub["degr2_k20"].get(k, {})
        au_d = meta_pub["roc_auc"].get(k, {})
        s1_rows.append(
            {
                "Published Model / Ablation": label,
                "Applicable Splits": int(pd_d.get("n_applicable", 0)),
                "Pearson Δ Raw Mean": f"{pd_d['mean_raw_applicable']:.3f}" if pd_d else "N/A",
                "Pearson Δ 32-Split Score": f"{pd_d['benchmark_score_32']:.3f}" if pd_d else "N/A",
                "Pearson Δ Norm. Recovery": f"{pd_d['normalized_recovery']:.3f}" if pd_d else "N/A",
                "Top-20 DEG R² Norm. Recovery": f"{r2_d['normalized_recovery']:.3f}" if r2_d else "N/A",
                "ROC-AUC Norm. Recovery": f"{au_d['normalized_recovery']:.3f}" if au_d else "N/A",
            }
        )
    md_s1 = df_to_md(pd.DataFrame(s1_rows))

    s1b_rows = [
        {
            "Formulation Progression Step (Matched 30-Setting Intersection)": r["stage"],
            "Norm. Recovery": f"{float(r['norm_recovery']):.4f}",
            "Gain vs MLP Direct": f"{float(r['delta_vs_mlp_direct']):+.4f}",
            "Marginal Step Gain": f"{float(r['step_gain']):+.4f}",
            "Share of Total Gap (%)": f"{float(r['share_of_total_gap_pct']):.1f}%",
        }
        for _, r in pub_m30.iterrows()
    ]
    md_s1b = df_to_md(pd.DataFrame(s1b_rows))

    # --- Table S2: Global 13-Split Factorial Summary ---
    arch_pretty = {"GATv2": "GATv2-lite", "GEARS": "GEARS-lite"}
    s2_tbl_rows = []
    for _, r in tbl1.iterrows():
        s2_tbl_rows.append(
            {
                "Architecture": arch_pretty.get(str(r["architecture"]), str(r["architecture"])),
                "Objective": r["objective"],
                "α": f"{r['alpha']:.0f}",
                "Splits": int(r["n_splits"]),
                "Pearson Δ": f"{r['mean_pearson_delta']:.3f}",
                "Norm. Recovery": f"{r['mean_norm_recovery']:.3f}",
                "Top-20 DEG R²": f"{r['mean_degr2_k20']:.3f}",
                "Top-100 DEG R²": f"{r['mean_degr2_k100']:.3f}",
                "DE Spearman LFC": f"{r['mean_de_spearman']:.3f}",
                "ROC-AUC": f"{r['mean_roc_auc']:.3f}",
            }
        )
    md_s2 = df_to_md(pd.DataFrame(s2_tbl_rows))

    # --- Table S3a, S3b, S3c: ANOVA + Shapley ---
    md_s3a = fmt_anova(an_nr)
    md_s3b = fmt_anova(an_r2)

    sh_loc_rows = [
        {
            "Empirical 3-Player Coalition Factor": r["component"],
            "Best Non-LLM Graph/Bilinear": r["best_non_llm_arch"],
            "Signed Shapley φ (NormRec)": f"{float(r['shapley_norm_recovery']):+.4f}",
            "Share of Empirical Gain (%)": f"{float(r['pct_of_total_gain']):+.1f}%",
            "v(Empty: MLP Direct α=1)": f"{float(r['v_empty_mlp_direct_a1']):.4f}",
            "v(Full Non-LLM)": f"{float(r['v_full_nonllm']):.4f}",
        }
        for _, r in sh_loc.iterrows()
    ]
    md_s3c_loc = df_to_md(pd.DataFrame(sh_loc_rows))

    # --- Table S4: 13 Official Pretrained Decoders ---
    s4_rows = []
    for _, r in priors13.sort_values(["qc_status", "prior_l2_norm"], ascending=[True, False]).iterrows():
        dec = r["decoder"]
        rm = load_file(str(HF_DEC_DIR / dec / "model.safetensors"))["bn0.running_mean"].numpy()
        t_str = "/".join([f"{x:.2f}" for x in rm[4:12]])
        s4_rows.append(
            {
                "Decoder": dec.upper(),
                "Modality": r["modality"],
                "QC Regime": r["qc_detail"],
                "Corpus Retained": f"{100.0 * r['corpus_retention_frac']:.1f}%",
                "Genes (G)": int(r["n_genes_in_prior"]),
                "||Δ̄_global||₂": f"{r['prior_l2_norm']:.2f}",
                "99th Pct |Δ̄|": f"{r['prior_p99_abs']:.3f}",
                "Genes |Δ̄|>0.10": int(r["n_genes_abs_gt_010"]),
                "BN Task Weights (T0..T7)": f"`{t_str}`",
                "Mean x_ctrl": f"{rm[12]:.3f}",
            }
        )
    md_s4 = df_to_md(pd.DataFrame(s4_rows))

    # --- Table S5: Per-Split 13-Split Official Regime Matrix ---
    sub_off = df_sum[df_sum["official_a2_regime"]].copy()
    splits_ord = list(sub_off["split"].drop_duplicates())
    s5_rows = []
    for sp in splits_ord:
        sp_df = sub_off[sub_off["split"] == sp]

        def get_v(arch: str, obj: str, alp: float, col: str = "pearson_delta") -> str:
            v = sp_df[(sp_df["architecture"] == arch) & (sp_df["objective"] == obj) & (sp_df["alpha"] == alp)][col]
            return f"{float(v.iat[0]):.3f}" if len(v) else "N/A"

        ub = float(sp_df["ub_pearson_delta"].iat[0])
        s5_rows.append(
            {
                "Split (Official A.2 QC)": sp,
                "Upper Bound u_s": f"{ub:.3f}",
                "Mean Shift": get_v("MeanShift", "residual", 0.0),
                "Rhaister+ Dir(1)": get_v("Rhaister+", "direct", 1.0),
                "Rhaister+ Res(50)": get_v("Rhaister+", "residual", 50.0),
                "MLP Dir(1)": get_v("MLP", "direct", 1.0),
                "MLP Res(50)": get_v("MLP", "residual", 50.0),
                "GATv2-lite Dir(1)": get_v("GATv2", "direct", 1.0),
                "GATv2-lite Res(50)": get_v("GATv2", "residual", 50.0),
                "GEARS-lite Dir(1)": get_v("GEARS", "direct", 1.0),
                "GEARS-lite Res(50)": get_v("GEARS", "residual", 50.0),
            }
        )
    md_s5 = df_to_md(pd.DataFrame(s5_rows))

    # --- Table S6: Stage-2 Decoder Alpha Sweep ---
    s6_grp = (
        s2.groupby(["noise_regime", "passes_qc_filter", "alpha"], as_index=False)[
            ["pearson_delta", "degr2_k20", "roc_auc", "fp_deg_count_025", "amp_ratio"]
        ]
        .mean()
    )
    s6_rows = [
        {
            "Stage-1 Rank Regime": r["noise_regime"],
            "Stratum": "Active (W ≥ τ)" if r["passes_qc_filter"] else "Sub-Threshold (W < τ)",
            "α": f"{r['alpha']:.0f}",
            "Pearson Δ": f"{r['pearson_delta']:.3f}",
            "Top-20 DEG R²": f"{r['degr2_k20']:.3f}",
            "ROC-AUC": f"{r['roc_auc']:.3f}",
            "FP-DEGs (|δ̂|>0.25)": f"{r['fp_deg_count_025']:.2f}",
            "||δ̂||₂ / ||δ||₂": f"{r['amp_ratio']:.3f}",
        }
        for _, r in s6_grp.iterrows()
    ]
    md_s6 = df_to_md(pd.DataFrame(s6_rows))

    # --- Table S7a & S7b: Deduplicated Inert FP-DEG Wilcoxon & H1 Paired Wilcoxon ---
    s7a_rows = [
        {
            "Architecture (α=50 Res)": arch_pretty.get(str(r["architecture"]), str(r["architecture"])),
            "Unique Inert Conditions (n)": int(r["n_pairs"]),
            "Filtered Train FP-DEGs": f"{r['mean_a']:.2f}",
            "Unfiltered Train FP-DEGs": f"{r['mean_b']:.2f}",
            "Inflation Ratio": f"{r['mean_a'] / max(r['mean_b'], 1e-9):.2f}×",
            "Paired Δ [95% Bootstrap CI]": f"{r['mean_diff']:+.2f} [{r['ci95_low']:+.2f}, {r['ci95_high']:+.2f}]",
            "Wilcoxon W": f"{r['wilcoxon_stat']:.1f}",
            "BH-FDR q-Value": fmt_p(r["q_value_bh"]),
        }
        for _, r in w_h2.iterrows()
    ]
    md_s7a = df_to_md(pd.DataFrame(s7a_rows))

    s7b_rows = [
        {
            "Comparison": r["comparison"],
            "Split": r["split"],
            "n": int(r["n_pairs"]),
            "Mean A": f"{r['mean_a']:.3f}",
            "Mean B": f"{r['mean_b']:.3f}",
            "Paired Δ [95% CI]": f"{r['mean_diff']:+.3f} [{r['ci95_low']:+.3f}, {r['ci95_high']:+.3f}]",
            "BH-FDR q-Value": fmt_p(r["q_value_bh"]),
        }
        for _, r in w_h1[w_h1["comparison"].str.contains("vs Direct")].iterrows()
    ]
    md_s7b = df_to_md(pd.DataFrame(s7b_rows))

    # --- Table S8: Genuine 4-Bit NF4 CellGemma Head-to-Head Panel (Replogle K562, 24 Knockdowns) ---
    s8a_rows = [
        {
            "Model Variant (Exact 24-Condition Panel)": r["model_variant"],
            "n": int(r["n_conds"]),
            "Mean Pearson Δ": f"{r['mean_pearson_delta']:.3f}",
            "Norm. Recovery": f"{r['mean_norm_recovery']:.3f}",
            "Top-20 DEG R²": f"{r['mean_degr2_k20']:.3f}",
            "ROC-AUC": f"{r['mean_roc_auc']:.3f}",
            "Inert FP-DEGs (n=8)": f"{r['inert_fp_deg']:.2f}",
            "Inert Amp. Ratio": f"{r['inert_amp_ratio']:.2f}×",
            "Strong Pearson Δ (n=8)": f"{r['strong_pearson']:.3f}",
        }
        for _, r in h2h_sum.head(18).iterrows()
    ]
    md_s8a = df_to_md(pd.DataFrame(s8a_rows))

    s8b_grp = h2h_panel.groupby(["model_variant", "qc_stratum"], as_index=False)[
        ["pearson_delta", "norm_recovery_pearson", "degr2_k20", "roc_auc", "fp_deg_count_025", "amp_ratio", "n_generated_residual_genes"]
    ].mean()
    s8b_rows = [
        {
            "4-Bit CellGemma Prior": r["model_variant"],
            "Response Stratum": r["qc_stratum"],
            "Pearson Δ": f"{r['pearson_delta']:.3f}",
            "Norm. Recovery": f"{r['norm_recovery_pearson']:.3f}",
            "Top-20 R²": f"{r['degr2_k20']:.3f}",
            "ROC-AUC": f"{r['roc_auc']:.3f}",
            "FP-DEGs": f"{r['fp_deg_count_025']:.2f}",
            "Amp. Ratio": f"{r['amp_ratio']:.2f}×",
            "Mean Gen. Tokens": f"{r['n_generated_residual_genes']:.1f}",
        }
        for _, r in s8b_grp.iterrows()
    ]
    md_s8b = df_to_md(pd.DataFrame(s8b_rows))

    # Read exact dynamic scalars for Note 1 prose
    dir_r2_gears_1 = float(tbl1[(tbl1["architecture"] == "GEARS") & (tbl1["objective"] == "direct") & (tbl1["alpha"] == 1.0)]["mean_degr2_k20"].iat[0])
    dir_r2_gears_50 = float(tbl1[(tbl1["architecture"] == "GEARS") & (tbl1["objective"] == "direct") & (tbl1["alpha"] == 50.0)]["mean_degr2_k20"].iat[0])
    dir_r2_gat_1 = float(tbl1[(tbl1["architecture"] == "GATv2") & (tbl1["objective"] == "direct") & (tbl1["alpha"] == 1.0)]["mean_degr2_k20"].iat[0])
    dir_r2_gat_50 = float(tbl1[(tbl1["architecture"] == "GATv2") & (tbl1["objective"] == "direct") & (tbl1["alpha"] == 50.0)]["mean_degr2_k20"].iat[0])
    res_nr_1 = tbl1[(tbl1["objective"] == "residual") & (tbl1["alpha"] == 1.0)]["mean_norm_recovery"]
    res_nr_50 = tbl1[(tbl1["objective"] == "residual") & (tbl1["alpha"] == 50.0)]["mean_norm_recovery"]

    content = rf"""# Supplementary Information: Residual Priors and Asymmetric Shrinkage (Not Foundation Model Scale) Drive Apparent Gains in Transcriptional Perturbation Prediction, While Pre-Filtering Masks False-Positive Inflation on Inert Libraries

**Author:** João Rocha-Gomes, MD, MSc (`jngomes@med.up.pt`)  
**Affiliation:** RISE-Health, Faculty of Medicine, University of Porto, Alameda Prof. Hernâni Monteiro, 4200-319 Porto, Portugal

---

## Supplementary Note 1: Exact Bayesian Risk & Nonlinear Shrinkage Analysis of Residual Asymmetric MSE Loss

In Section M.2.3 (Equation M.10) of Wang, E., Mahmoudieh, P. et al. (ref. 4), predicted total transcriptional shifts $\hat{{\delta}}_g = \bar{{\Delta}}_g + \hat{{r}}_g$ are supervised against observed pseudobulk shifts $\delta_g = y_g - x_{{\mathrm{{ctrl}},g}} = \bar{{\Delta}}_g + r_g$ by applying the asymmetric mean-squared error specifically to the **residual deviation** $\hat{{r}}_g = \hat{{\delta}}_g - \bar{{\Delta}}_g$ relative to true residual $r_g = \delta_g - \bar{{\Delta}}_g$:

$$\mathcal{{L}}_{{\alpha}}(\hat{{r}}_g, r_g) = (\hat{{r}}_g - r_g)^2 \cdot \bigl[1 + (\alpha - 1)\,\mathbb{{I}}(|\hat{{r}}_g| > |r_g|)\bigr], \qquad \alpha = 50.$$

In direct prediction ($\bar{{\Delta}}_g = 0$), $\hat{{r}}_g = \hat{{\delta}}_g$ and $r_g = \delta_g$. Across $N = {n_models}$ unique trained models spanning {n_splits} splits (**Supplementary Table S3a**), this structure produces an exact statistical signature: a near-zero marginal main effect for $\alpha$ alone ($p = {fmt_p(float(r_alp['p_value']))}$, ${float(r_alp['pct_within_split_ss']):.2f}\%$ of within-split SS) alongside a highly significant `Objective` main effect ($F = {float(r_obj['f_stat']):.2f}$, $p = {fmt_p(float(r_obj['p_value']))}$, ${float(r_obj['pct_within_split_ss']):.2f}\%$ of within-split SS) and a strong **`Objective × α` interaction** ($F = {float(r_int['f_stat']):.2f}$, $p = {fmt_p(float(r_int['p_value']))}$, ${float(r_int['pct_within_split_ss']):.2f}\%$ of within-split SS).

### 1.1 Bayes-optimal residual estimator under Gaussian uncertainty

Suppose that conditioned on input perturbation features (or noisy stage-1 predicted gene ranks) and the split-level empirical prior $\bar{{\Delta}}_g$, the true residual follows a posterior predictive distribution $r_g \sim \mathcal{{N}}(m_g, \sigma_g^2)$, where $m_g$ is the posterior mean residual and $\sigma_g^2 > 0$ combines biological pseudobulk sampling variance and epistemic model uncertainty. Without loss of generality, consider $\hat{{r}}_g > 0$. Differentiating expected risk $R(\hat{{r}}_g) = \mathbb{{E}}_{{r_g}}[\mathcal{{L}}_{{\alpha}}(\hat{{r}}_g, r_g)]$ with respect to $\hat{{r}}_g$, noting by Leibniz's rule that the integrand $(\hat{{r}}_g - r_g)^2$ vanishes at the upper limit $r_g = \hat{{r}}_g$ and contributes $(2\hat{{r}}_g)^2 p(-\hat{{r}}_g)$ from differentiating the lower sign-flip limit $r_g = -\hat{{r}}_g$, yields the exact stationary condition:

$$(\hat{{r}}_g^* - m_g) + (\alpha - 1) \int_{{-\hat{{r}}_g^*}}^{{\hat{{r}}_g^*}} (\hat{{r}}_g^* - r)\, p(r)\, dr + 2(\alpha - 1)(\hat{{r}}_g^*)^2 p(-\hat{{r}}_g^*) = 0.$$

Defining the residual overprediction probability $P_{{\mathrm{{over}}}}(\hat{{r}}_g^*) = \mathbb{{P}}(|r_g| < |\hat{{r}}_g^*|)$ and truncated conditional expectation $\tilde{{m}}_g = \mathbb{{E}}[r_g \mid |r_g| < |\hat{{r}}_g^*|]$, the optimal residual satisfies the implicit shrinkage equation:

$$\hat{{r}}_g^* = \frac{{m_g + (\alpha - 1) P_{{\mathrm{{over}}}}(\hat{{r}}_g^*) \tilde{{m}}_g}}{{1 + (\alpha - 1) P_{{\mathrm{{over}}}}(\hat{{r}}_g^*) + 2(\alpha - 1)\hat{{r}}_g^* p(-\hat{{r}}_g^*)}}.$$

### 1.2 Exact large-$\alpha$ scaling and opposite Direct versus Residual behavior

1. **Asymptotic Large-$\alpha$ Shrinkage Scaling ($|m_g| \lesssim \sigma_g$):** For small $\hat{{r}}_g^* / \sigma_g$, expanding the Gaussian integrals gives $p(-\hat{{r}}_g^*) = (\sqrt{{2\pi}}\sigma_g)^{{-1}} \exp(-m_g^2 / (2\sigma_g^2)) + O(\hat{{r}}_g^* / \sigma_g^2)$, $P_{{\mathrm{{over}}}}(\hat{{r}}_g^*) = \sqrt{{2/\pi}}\,(\hat{{r}}_g^*/\sigma_g) \exp(-m_g^2 / (2\sigma_g^2)) + O((\hat{{r}}_g^*/\sigma_g)^2)$, and $\tilde{{m}}_g = O(m_g (\hat{{r}}_g^*/\sigma_g)^2)$. Retaining leading terms in the stationary equation balances the linear first-order pull $-m_g$ against the combined asymmetric integral and Leibniz boundary penalty:
   $$\hat{{r}}_g^* + \frac{{4(\alpha - 1)}}{{\sqrt{{2\pi}}\,\sigma_g}}\exp\!\left(-\frac{{m_g^2}}{{2\sigma_g^2}}\right)(\hat{{r}}_g^*)^2 \approx m_g \implies |\hat{{r}}_g^*(\alpha)| = \Theta\!\left(\sqrt{{\frac{{\sigma_g |m_g|}}{{\alpha}}}}\right) \quad \text{{as }} \alpha \to \infty.$$
   Thus, large $\alpha$ collapses low-SNR predictions at rate $O(\sqrt{{\sigma_g |m_g| / \alpha}})$ toward zero residual.
2. **Direct Regime ($\bar{{\Delta}}_g = 0$, so $\hat{{\delta}}_g^* = \hat{{r}}_g^*$):** Collapsing $\hat{{r}}_g^* \to 0$ forces the *entire* predicted shift $\hat{{\delta}}_g^*$ back onto unperturbed control $\mathbf{{x}}_{{\mathrm{{ctrl}}}}$, erasing shared baseline responses and collapsing `Top-20 DEG R²` into negative territory (`GEARS-lite Direct`: {dir_r2_gears_1:+.3f} $\to$ {dir_r2_gears_50:+.3f}; `GATv2-lite Direct`: {dir_r2_gat_1:+.3f} $\to$ {dir_r2_gat_50:+.3f}; **Supplementary Table S2**).
3. **Residual Regime ($\hat{{\delta}}_g = \bar{{\Delta}}_g + \hat{{r}}_g^*$):** Centering the asymmetric penalty on $\hat{{r}}_g$ preserves the anchor $\bar{{\Delta}}_g$ while damping noisy tail residuals $\hat{{r}}_g^* \to 0$ on non-responder genes, eliminating denominator variance $\mathrm{{Var}}(\hat{{\mathbf{{r}}}})$ in genome-wide Pearson correlation and lifting mean 13-split Normalized Recovery across residual architectures from `{float(res_nr_1.min()):.3f}`–`{float(res_nr_1.max()):.3f}` at $\alpha = 1$ to `{float(res_nr_50.min()):.3f}`–`{float(res_nr_50.max()):.3f}` at $\alpha = 50$. Simultaneously, our stage-2 sweep (**Supplementary Table S6**) shows that $\alpha = 50$ compresses true active amplitudes ($\|\hat{{\boldsymbol{{\delta}}}}\|_2 / \|\boldsymbol{{\delta}}\|_2 \approx 0.39$) and lowers ranking `ROC-AUC`.

---

## Supplementary Note 2: Forensic Weight & Prior Audit of Official Pretrained `ExpressionDecoder` Checkpoints

Each of the 13 dataset-specific stage-2 decoders distributed with `google/cellgemma-e4b` instantiates `ExpressionDecoder(input_dim=12, hidden_dims=[32, 32, 32])`, whose first layer is a 13-channel `BatchNorm1d` (`bn0`) operating on `[is_up_indicator, zero_based_rank, n_up_genes_listed, n_down_genes_listed, Task_0..Task_7, x_ctrl]`. Because `bn0.running_mean` records exact training batch statistics (**Supplementary Table S4**):
1. **Task Mixture Weights:** Ten of 13 checkpoints (`dong`, `hepg2`, `jurkat`, `k562`, `l1000`, `parse`, `rpe1`, `sciplex`, `tahoe`, `vcc`) were trained on an equal $25\% / 25\% / 25\% / 25\%$ mixture of Tasks `0`, `1`, `2`, and `7` ($\bar{{\Delta}}_{{\mathrm{{pert}}}}$, $\bar{{\Delta}}_{{\mathrm{{cell}}}}$, $\bar{{\Delta}}_{{\mathrm{{global}}}}$, and $\mathbf{{0}}$). Combinatorial `norman` (`0.068` on Task 6) and `emeraldbay` (`0.080` on Task 6) activate the additive prior $\bar{{\Delta}}_{{\mathrm{{additive}}}}$, while `tisch` allocates `0.201` to Task 3. Tasks `4` and `5` are unused (`0.000`) across all 13 checkpoints.
2. **Survivorship Inflation in `global` Shift Priors:** Pre-filtered perturbation screens (`rpe1` $\|\bar{{\Delta}}_{{\mathrm{{global}}}}\|_2 = 8.10$, `hepg2` $7.78$, `tisch` $5.43$, `parse` $3.65$, `dong` $3.64$, `k562` $3.62$, `jurkat` $3.61$, `tahoe` $1.18$, bulk `l1000` $42.94$) store $1.97\times$–$4.42\times$ larger unconditional shift vectors than unfiltered screens (`sciplex` $0.46$, `emeraldbay` $0.84$, `vcc` $1.83$).

---

## Supplementary Note 3: Per-Cell Inference FLOPs and Reference Normalization Architecture

Floating-point operations ($1\,\mathrm{{MAC}} = 2\,\mathrm{{FLOPs}}$) at $G = 12,000$ expressed genes compare directly against Wang, E., Mahmoudieh, P. et al. Table A.3:
- **`Rhaister+` (`1.4e5` FLOPs/cell):** Inductive SVD-ridge + Cholesky-IRLS predictor (extending Svensson, V., Khan, U., Heydari, H., Ubas, A. A., Thomas, N., Merico, D., Goodarzi, H., Yu, J., Alidoust, N. & Gandhi, S., *Back to basics: Observed statistics are sufficient to predict drug responses*, bioRxiv 2026) amortizes bilinear matrix solves at condition level and applies residual shift addition plus Eq. M.9 clamping per cell.
- **`MLP` (`1.87e7` FLOPs/cell):** 2-layer LayerNorm–ReLU network (hidden width `256`) matching Section A.3.2 of ref. 4.
- **`GATv2-lite` (`4.4e8` FLOPs full graph pass / `1.98e7` FLOPs/cell):** Compact 2-layer 2-head sparse `GATv2` over `STRING v12` + `GO` multiplex edges ($d = 48$).
- **`GEARS-lite` (`4.8e8` FLOPs/cell):** Compact dual-graph (`GO`-only spectral embeddings + train-control co-expression) `SGConv` predictor ($d = 48$).
- **Foundation Models:** `STATE-SE 600M` ($1.3 \times 10^{{12}}$), `CellGemma 4.5B` ($9.3 \times 10^{{12}}$), `Tx1-3B` ($1.0 \times 10^{{13}}$), `C2S-Scale 27B` ($5.5 \times 10^{{13}}$).

---

## Supplementary Tables

### Supplementary Table S1 | Published 32-Setting Audit & Matched 30-Setting Formulation Decomposition

#### S1a. All 32 Settings Across Metrics (Wang, E., Mahmoudieh, P. et al., Tables A.4–A.16)

{md_s1}

#### S1b. Exact Matched 30-Setting Intersectional Progression

{md_s1b}

---

### Supplementary Table S2 | Global {n_splits}-Split Official-Regime Factorial Summary (34 Rows)

{md_s2}

---

### Supplementary Table S3 | Non-Pseudoreplicated Split-Blocked Type II ANOVA ($N = {n_models}$ Unique Models) & Empirical 3-Player Shapley Attribution

#### S3a. Type II ANOVA on Pearson $\Delta$ Normalized Recovery

{md_s3a}

#### S3b. Type II ANOVA on Top-20 DEG Expression $R^2$

{md_s3b}

#### S3c. Exact 3-Player Empirical ({n_splits}-Split) Shapley Attribution

{md_s3c_loc}

---

### Supplementary Table S4 | Forensic Audit of All 13 Official Pretrained `ExpressionDecoder` Checkpoints

{md_s4}

---

### Supplementary Table S5 | Per-Split Held-Out Pearson $\Delta$ Across All {n_splits} Generalization Splits (Official Table A.2 Regimes)

{md_s5}

---

### Supplementary Table S6 | Stage-2 `ExpressionDecoder` Asymmetric Shrinkage Sweep Across $\alpha \in \{{1, 2, 5, 10, 20, 50, 100\}}$

{md_s6}

---

### Supplementary Table S7 | Condition-Paired Nonparametric Wilcoxon Signed-Rank Tests ($1,000\times$ Bootstrap 95% CIs, BH-FDR)

#### S7a. Hypothesis H2: Deduplicated Inert Perturbations ($W < 1.96$, $0$ True DEGs; $n = {int(w_h2['n_pairs'].iloc[0]):,}$ Unique Biological Conditions)

{md_s7a}

#### S7b. Hypothesis H1: Split-by-Split Paired Pearson $\Delta$ Contrasts (`Residual α=50` vs. `Direct α=1`)

{md_s7b}

---

### Supplementary Table S8 | Genuine 4-Bit NF4 `google/cellgemma-e4b` Head-to-Head Audit on 24 Stratified Replogle K562 Knockdowns

#### S8a. Unified 24-Condition Panel Comparison (`8 Inert`, `8 Moderate`, `8 Strong`; Disjoint Input & Evaluation Reference Controls)

{md_s8a}

#### S8b. 4-Bit `CellGemma` Response-Stratum Breakdown (Official Filtered vs. Same-Split Filtered vs. Unfiltered Empirical Prior)

{md_s8b}
"""
    out_path = MS_DIR / "supplementary.md"
    out_path.write_text(content, encoding="utf-8")
    print(f"[SUPPLEMENT] Wrote {out_path} ({len(content):,} bytes, {len(content.splitlines())} lines)", flush=True)


if __name__ == "__main__":
    main()
