# Supplementary Information: Residual Priors and Asymmetric Shrinkage Rather Than Foundation Model Scale Drive Apparent Gains in Transcriptional Perturbation Prediction, While Pre-Filtering Masks False-Positive Inflation on Inert Libraries

**Author:** João Rocha-Gomes, MD, MSc (`jngomes@med.up.pt`)  
**Affiliation:** RISE-Health, Faculty of Medicine, University of Porto, Alameda Prof. Hernâni Monteiro, 4200-319 Porto, Portugal

---

## Supplementary Note 1: Exact Bayesian Risk & Nonlinear Shrinkage Analysis of Residual Asymmetric MSE Loss

In Section M.2.3 (Equation M.10) of Wang, E., Mahmoudieh, P. et al. (ref. 4), predicted total transcriptional shifts $\hat{\delta}_g = \bar{\Delta}_g + \hat{r}_g$ are supervised against observed pseudobulk shifts $\delta_g = y_g - x_{\mathrm{ctrl},g} = \bar{\Delta}_g + r_g$ by applying the asymmetric mean-squared error specifically to the **residual deviation** $\hat{r}_g = \hat{\delta}_g - \bar{\Delta}_g$ relative to true residual $r_g = \delta_g - \bar{\Delta}_g$:

$$\mathcal{L}_{\alpha}(\hat{r}_g, r_g) = (\hat{r}_g - r_g)^2 \cdot \bigl[1 + (\alpha - 1)\,\mathbb{I}(|\hat{r}_g| > |r_g|)\bigr], \qquad \alpha = 50.$$

In direct prediction ($\bar{\Delta}_g = 0$), $\hat{r}_g = \hat{\delta}_g$ and $r_g = \delta_g$. Across $N = 416$ unique trained models spanning 13 splits (**Supplementary Table S3a**), this structure produces an exact statistical signature: a near-zero marginal main effect for $\alpha$ alone ($p = 0.1597$, $0.62\%$ of within-split SS) alongside a highly significant `Objective` main effect ($F = 295.41$, $p = 2.00e-49$, $35.42\%$ of within-split SS) and a strong **`Objective × α` interaction** ($F = 27.97$, $p = 2.29e-16$, $10.06\%$ of within-split SS).

### 1.1 Bayes-optimal residual estimator under Gaussian uncertainty

Suppose that conditioned on input perturbation features (or noisy stage-1 predicted gene ranks) and the split-level empirical prior $\bar{\Delta}_g$, the true residual follows a posterior predictive distribution $r_g \sim \mathcal{N}(m_g, \sigma_g^2)$, where $m_g$ is the posterior mean residual and $\sigma_g^2 > 0$ combines biological pseudobulk sampling variance and epistemic model uncertainty. Without loss of generality, consider $\hat{r}_g > 0$. Differentiating expected risk $R(\hat{r}_g) = \mathbb{E}_{r_g}[\mathcal{L}_{\alpha}(\hat{r}_g, r_g)]$ with respect to $\hat{r}_g$, noting by Leibniz's rule that the integrand $(\hat{r}_g - r_g)^2$ vanishes at the upper limit $r_g = \hat{r}_g$ and contributes $(2\hat{r}_g)^2 p(-\hat{r}_g)$ from differentiating the lower sign-flip limit $r_g = -\hat{r}_g$, yields the exact stationary condition:

$$(\hat{r}_g^* - m_g) + (\alpha - 1) \int_{-\hat{r}_g^*}^{\hat{r}_g^*} (\hat{r}_g^* - r)\, p(r)\, dr + 2(\alpha - 1)(\hat{r}_g^*)^2 p(-\hat{r}_g^*) = 0.$$

Defining the residual overprediction probability $P_{\mathrm{over}}(\hat{r}_g^*) = \mathbb{P}(|r_g| < |\hat{r}_g^*|)$ and truncated conditional expectation $\tilde{m}_g = \mathbb{E}[r_g \mid |r_g| < |\hat{r}_g^*|]$, the optimal residual satisfies the implicit shrinkage equation:

$$\hat{r}_g^* = \frac{m_g + (\alpha - 1) P_{\mathrm{over}}(\hat{r}_g^*) \tilde{m}_g}{1 + (\alpha - 1) P_{\mathrm{over}}(\hat{r}_g^*) + 2(\alpha - 1)\hat{r}_g^* p(-\hat{r}_g^*)}.$$

### 1.2 Exact large-$\alpha$ scaling and opposite Direct versus Residual behavior

1. **Asymptotic Large-$\alpha$ Shrinkage Scaling ($|m_g| \lesssim \sigma_g$):** For small $\hat{r}_g^* / \sigma_g$, expanding the Gaussian integrals gives $p(-\hat{r}_g^*) = (\sqrt{2\pi}\sigma_g)^{-1} \exp(-m_g^2 / (2\sigma_g^2)) + O(\hat{r}_g^* / \sigma_g^2)$, $P_{\mathrm{over}}(\hat{r}_g^*) = \sqrt{2/\pi}\,(\hat{r}_g^*/\sigma_g) \exp(-m_g^2 / (2\sigma_g^2)) + O((\hat{r}_g^*/\sigma_g)^2)$, and $\tilde{m}_g = O(m_g (\hat{r}_g^*/\sigma_g)^2)$. Retaining leading terms in the stationary equation balances the linear first-order pull $-m_g$ against the combined asymmetric integral and Leibniz boundary penalty:
   $$\hat{r}_g^* + \frac{4(\alpha - 1)}{\sqrt{2\pi}\,\sigma_g}\exp\!\left(-\frac{m_g^2}{2\sigma_g^2}\right)(\hat{r}_g^*)^2 \approx m_g \implies |\hat{r}_g^*(\alpha)| = \Theta\!\left(\sqrt{\frac{\sigma_g |m_g|}{\alpha}}\right) \quad \text{as } \alpha \to \infty.$$
   Thus, large $\alpha$ collapses low-SNR predictions at rate $O(\sqrt{\sigma_g |m_g| / \alpha})$ toward zero residual.
2. **Direct Regime ($\bar{\Delta}_g = 0$, so $\hat{\delta}_g^* = \hat{r}_g^*$):** Collapsing $\hat{r}_g^* \to 0$ forces the *entire* predicted shift $\hat{\delta}_g^*$ back onto unperturbed control $\mathbf{x}_{\mathrm{ctrl}}$, erasing shared baseline responses and collapsing `Top-20 DEG R²` into negative territory (`GEARS-lite Direct`: +0.431 $\to$ -0.063; `GATv2-lite Direct`: +0.343 $\to$ -0.118; **Supplementary Table S2**).
3. **Residual Regime ($\hat{\delta}_g = \bar{\Delta}_g + \hat{r}_g^*$):** Centering the asymmetric penalty on $\hat{r}_g$ preserves the anchor $\bar{\Delta}_g$ while damping noisy tail residuals $\hat{r}_g^* \to 0$ on non-responder genes, eliminating denominator variance $\mathrm{Var}(\hat{\mathbf{r}})$ in genome-wide Pearson correlation and lifting mean 13-split Normalized Recovery across residual architectures from `0.312`–`0.486` at $\alpha = 1$ to `0.433`–`0.513` at $\alpha = 50$. Simultaneously, our stage-2 sweep (**Supplementary Table S6**) shows that $\alpha = 50$ compresses true active amplitudes ($\|\hat{\boldsymbol{\delta}}\|_2 / \|\boldsymbol{\delta}\|_2 \approx 0.39$) and lowers ranking `ROC-AUC`.

---

## Supplementary Note 2: Forensic Weight & Prior Audit of Official Pretrained `ExpressionDecoder` Checkpoints

Each of the 13 dataset-specific stage-2 decoders distributed with `google/cellgemma-e4b` instantiates `ExpressionDecoder(input_dim=12, hidden_dims=[32, 32, 32])`, whose first layer is a 13-channel `BatchNorm1d` (`bn0`) operating on `[is_up_indicator, zero_based_rank, n_up_genes_listed, n_down_genes_listed, Task_0..Task_7, x_ctrl]`. Because `bn0.running_mean` records exact training batch statistics (**Supplementary Table S4**):
1. **Task Mixture Weights:** Ten of 13 checkpoints (`dong`, `hepg2`, `jurkat`, `k562`, `l1000`, `parse`, `rpe1`, `sciplex`, `tahoe`, `vcc`) were trained on an equal $25\% / 25\% / 25\% / 25\%$ mixture of Tasks `0`, `1`, `2`, and `7` ($\bar{\Delta}_{\mathrm{pert}}$, $\bar{\Delta}_{\mathrm{cell}}$, $\bar{\Delta}_{\mathrm{global}}$, and $\mathbf{0}$). Combinatorial `norman` (`0.068` on Task 6) and `emeraldbay` (`0.080` on Task 6) activate the additive prior $\bar{\Delta}_{\mathrm{additive}}$, while `tisch` allocates `0.201` to Task 3. Tasks `4` and `5` are unused (`0.000`) across all 13 checkpoints.
2. **Survivorship Inflation in `global` Shift Priors:** Pre-filtered perturbation screens (`rpe1` $\|\bar{\Delta}_{\mathrm{global}}\|_2 = 8.10$, `hepg2` $7.78$, `tisch` $5.43$, `parse` $3.65$, `dong` $3.64$, `k562` $3.62$, `jurkat` $3.61$, `tahoe` $1.18$, bulk `l1000` $42.94$) store $1.97\times$–$4.42\times$ larger unconditional shift vectors than unfiltered screens (`sciplex` $0.46$, `emeraldbay` $0.84$, `vcc` $1.83$).

---

## Supplementary Note 3: Per-Cell Inference FLOPs and Reference Normalization Architecture

Floating-point operations ($1\,\mathrm{MAC} = 2\,\mathrm{FLOPs}$) at $G = 12,000$ expressed genes compare directly against Wang, E., Mahmoudieh, P. et al. Table A.3:
- **`Rhaister+` (`1.4e5` FLOPs/cell):** Inductive SVD-ridge + Cholesky-IRLS predictor (extending Svensson, V., Khan, U., Heydari, H., Ubas, A. A., Thomas, N., Merico, D., Goodarzi, H., Yu, J., Alidoust, N. & Gandhi, S., *Back to basics: Observed statistics are sufficient to predict drug responses*, bioRxiv 2026) amortizes bilinear matrix solves at condition level and applies residual shift addition plus Eq. M.9 clamping per cell.
- **`MLP` (`1.87e7` FLOPs/cell):** 2-layer LayerNorm–ReLU network (hidden width `256`) matching Section A.3.2 of ref. 4.
- **`GATv2-lite` (`4.4e8` FLOPs full graph pass / `1.98e7` FLOPs/cell):** Compact 2-layer 2-head sparse `GATv2` over `STRING v12` + `GO` multiplex edges ($d = 48$).
- **`GEARS-lite` (`4.8e8` FLOPs/cell):** Compact dual-graph (`GO`-only spectral embeddings + train-control co-expression) `SGConv` predictor ($d = 48$).
- **Foundation Models:** `STATE-SE 600M` ($1.3 \times 10^{12}$), `CellGemma 4.5B` ($9.3 \times 10^{12}$), `Tx1-3B` ($1.0 \times 10^{13}$), `C2S-Scale 27B` ($5.5 \times 10^{13}$).

---

## Supplementary Tables

### Supplementary Table S1 | Published 32-Setting Audit & Matched 30-Setting Formulation Decomposition

#### S1a. All 32 Settings Across Metrics (Wang, E., Mahmoudieh, P. et al., Tables A.4–A.16)

| Published Model / Ablation | Applicable Splits | Pearson Δ Raw Mean | Pearson Δ 32-Split Score | Pearson Δ Norm. Recovery | Top-20 DEG R² Norm. Recovery | ROC-AUC Norm. Recovery |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| CellGemma (Δ̄ Residual, α=50) | 32 | 0.426 | 0.426 | 0.489 | 0.466 | 0.093 |
| CellGemma (Δ̄ Residual, α=1) | 32 | 0.406 | 0.406 | 0.467 | N/A | N/A |
| MLP + Δ̄ Residual (α=1) | 32 | 0.352 | 0.352 | 0.404 | 0.413 | N/A |
| Rhaister (13 seen settings) | 13 | 0.363 | 0.148 | 0.429 | 0.516 | 0.165 |
| Mean-Shift Prior (Δ̄) | 32 | 0.285 | 0.285 | 0.327 | 0.389 | 0.063 |
| TxPert (Direct, α=1) | 30 | 0.266 | 0.250 | 0.308 | -0.011 | -0.094 |
| STATE-SE 600M (Direct) | 11 | 0.239 | 0.082 | 0.270 | -0.034 | 0.374 |
| Tx1-3B (Direct) | 11 | 0.237 | 0.081 | 0.267 | -0.390 | 0.400 |
| GEARS (Direct, α=1) | 16 | 0.229 | 0.114 | 0.259 | 0.042 | -0.196 |
| MLP Direct (α=1) | 30 | 0.175 | 0.164 | 0.205 | -0.493 | 0.311 |
| C2S-Scale 27B (Direct) | 32 | 0.137 | 0.137 | 0.162 | -0.217 | 0.289 |
| scGPT 53M (Direct) | 16 | 0.108 | 0.054 | 0.128 | -7.894 | 0.408 |

#### S1b. Exact Matched 30-Setting Intersectional Progression

| Formulation Progression Step (Matched 30-Setting Intersection) | Norm. Recovery | Gain vs MLP Direct | Marginal Step Gain | Share of Total Gap (%) |
| :--- | ---: | ---: | ---: | ---: |
| MLP Direct (α=1) | 0.2052 | +0.0000 | +0.0000 | 0.0% |
| + Δ̄ Residual Prior (MLP Residual, α=1) | 0.4077 | +0.2025 | +0.2025 | 70.9% |
| + 4.5B Gemma Backbone + Graph Text (CellGemma, α=1) | 0.4666 | +0.2614 | +0.0589 | 20.6% |
| + α=50 Asymmetric Shrinkage (CellGemma, α=50) | 0.4909 | +0.2857 | +0.0243 | 8.5% |
| Combined Formulation (Δ̄ Prior + α=50 Shrinkage) | 0.4321 | +0.2269 | +0.2269 | 79.4% |

---

### Supplementary Table S2 | Global 13-Split Official-Regime Factorial Summary (34 Rows)

| Architecture | Objective | α | Splits | Pearson Δ | Norm. Recovery | Top-20 DEG R² | Top-100 DEG R² | DE Spearman LFC | ROC-AUC |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| MeanShift | residual | 0 | 13 | 0.349 | 0.513 | 0.577 | 0.780 | 0.520 | 0.863 |
| Rhaister+ | residual | 50 | 13 | 0.349 | 0.513 | 0.585 | 0.783 | 0.520 | 0.863 |
| Rhaister+ | residual | 20 | 13 | 0.349 | 0.511 | 0.587 | 0.784 | 0.520 | 0.864 |
| Rhaister+ | residual | 5 | 13 | 0.346 | 0.504 | 0.590 | 0.785 | 0.517 | 0.865 |
| Rhaister+ | residual | 1 | 13 | 0.338 | 0.486 | 0.591 | 0.784 | 0.507 | 0.866 |
| GEARS-lite | residual | 50 | 13 | 0.305 | 0.440 | 0.562 | 0.774 | 0.480 | 0.832 |
| GATv2-lite | residual | 50 | 13 | 0.304 | 0.439 | 0.563 | 0.774 | 0.479 | 0.833 |
| MLP | residual | 50 | 13 | 0.302 | 0.433 | 0.561 | 0.773 | 0.477 | 0.830 |
| GATv2-lite | residual | 20 | 13 | 0.294 | 0.421 | 0.561 | 0.772 | 0.469 | 0.836 |
| GEARS-lite | residual | 20 | 13 | 0.294 | 0.421 | 0.560 | 0.772 | 0.465 | 0.838 |
| MLP | residual | 20 | 13 | 0.293 | 0.417 | 0.563 | 0.773 | 0.465 | 0.834 |
| GATv2-lite | direct | 1 | 13 | 0.248 | 0.390 | 0.343 | 0.635 | 0.452 | 0.873 |
| GEARS-lite | residual | 5 | 13 | 0.268 | 0.377 | 0.564 | 0.769 | 0.437 | 0.843 |
| GATv2-lite | residual | 5 | 13 | 0.267 | 0.375 | 0.563 | 0.766 | 0.433 | 0.843 |
| MLP | residual | 5 | 13 | 0.266 | 0.372 | 0.568 | 0.768 | 0.436 | 0.839 |
| MLP | direct | 1 | 13 | 0.241 | 0.364 | 0.351 | 0.637 | 0.437 | 0.865 |
| GATv2-lite | residual | 1 | 13 | 0.232 | 0.322 | 0.536 | 0.740 | 0.398 | 0.838 |
| GEARS-lite | residual | 1 | 13 | 0.227 | 0.313 | 0.524 | 0.739 | 0.392 | 0.834 |
| MLP | residual | 1 | 13 | 0.227 | 0.312 | 0.526 | 0.738 | 0.393 | 0.836 |
| Rhaister+ | direct | 1 | 13 | 0.210 | 0.283 | 0.224 | 0.700 | 0.375 | 0.828 |
| Rhaister+ | direct | 5 | 13 | 0.209 | 0.280 | 0.120 | 0.673 | 0.374 | 0.829 |
| Rhaister+ | direct | 20 | 13 | 0.207 | 0.276 | 0.011 | 0.642 | 0.372 | 0.829 |
| Rhaister+ | direct | 50 | 13 | 0.207 | 0.275 | -0.055 | 0.623 | 0.370 | 0.829 |
| GEARS-lite | direct | 1 | 13 | 0.197 | 0.273 | 0.431 | 0.723 | 0.361 | 0.831 |
| GEARS-lite | direct | 5 | 13 | 0.188 | 0.257 | 0.300 | 0.708 | 0.345 | 0.804 |
| GATv2-lite | direct | 5 | 13 | 0.134 | 0.206 | 0.137 | 0.581 | 0.294 | 0.813 |
| GEARS-lite | direct | 20 | 13 | 0.155 | 0.204 | 0.081 | 0.648 | 0.296 | 0.757 |
| MLP | direct | 5 | 13 | 0.130 | 0.192 | 0.132 | 0.577 | 0.282 | 0.812 |
| GEARS-lite | direct | 50 | 13 | 0.120 | 0.154 | -0.063 | 0.604 | 0.247 | 0.714 |
| GATv2-lite | direct | 20 | 13 | 0.090 | 0.134 | -0.047 | 0.523 | 0.197 | 0.807 |
| MLP | direct | 20 | 13 | 0.089 | 0.131 | -0.039 | 0.523 | 0.194 | 0.802 |
| GATv2-lite | direct | 50 | 13 | 0.080 | 0.121 | -0.118 | 0.502 | 0.177 | 0.807 |
| MLP | direct | 50 | 13 | 0.077 | 0.113 | -0.116 | 0.499 | 0.167 | 0.798 |
| Control | direct | 0 | 13 | 0.000 | 0.000 | -0.389 | 0.521 | 0.000 | 0.500 |

---

### Supplementary Table S3 | Non-Pseudoreplicated Split-Blocked Type II ANOVA ($N = 416$ Unique Models) & Empirical 3-Player Shapley Attribution

#### S3a. Type II ANOVA on Pearson $\Delta$ Normalized Recovery

| Source of Variation | df | Type II Sum Sq | % Total SS | % Within-Split SS | Partial η² | F-Statistic | p-Value |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| split | 12 | 21.826 | 67.83% | N/A | 0.822 | 146.53 | 1.51e-134 |
| objective | 1 | 3.667 | 11.40% | 35.42% | 0.437 | 295.41 | 2.00e-49 |
| alpha_str | 3 | 0.065 | 0.20% | 0.62% | 0.013 | 1.73 | 0.1597 |
| architecture | 3 | 0.668 | 2.07% | 6.45% | 0.124 | 17.93 | 6.64e-11 |
| objective:alpha_str | 3 | 1.041 | 3.24% | 10.06% | 0.180 | 27.97 | 2.29e-16 |
| architecture:objective | 3 | 0.053 | 0.16% | 0.51% | 0.011 | 1.42 | 0.2353 |
| architecture:alpha_str | 9 | 0.130 | 0.41% | 1.26% | 0.027 | 1.17 | 0.3151 |
| Residual | 381 | 4.729 | 14.70% | 45.68% | N/A | N/A | N/A |
| Total | 415 | 32.178 | 100.00% | N/A | N/A | N/A | N/A |

#### S3b. Type II ANOVA on Top-20 DEG Expression $R^2$

| Source of Variation | df | Type II Sum Sq | % Total SS | % Within-Split SS | Partial η² | F-Statistic | p-Value |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| split | 12 | 39.887 | 37.30% | N/A | 0.505 | 32.34 | 5.89e-51 |
| objective | 1 | 21.724 | 20.31% | 32.40% | 0.357 | 211.35 | 2.10e-38 |
| alpha_str | 3 | 2.508 | 2.35% | 3.74% | 0.060 | 8.13 | 2.91e-05 |
| architecture | 3 | 0.188 | 0.18% | 0.28% | 0.005 | 0.61 | 0.6087 |
| objective:alpha_str | 3 | 3.050 | 2.85% | 4.55% | 0.072 | 9.89 | 2.71e-06 |
| architecture:objective | 3 | 0.319 | 0.30% | 0.48% | 0.008 | 1.03 | 0.3776 |
| architecture:alpha_str | 9 | 0.106 | 0.10% | 0.16% | 0.003 | 0.11 | 0.9993 |
| Residual | 381 | 39.161 | 36.62% | 58.40% | N/A | N/A | N/A |
| Total | 415 | 106.943 | 100.00% | N/A | N/A | N/A | N/A |

#### S3c. Exact 3-Player Empirical (13-Split) Shapley Attribution

| Empirical 3-Player Coalition Factor | Best Non-LLM Graph/Bilinear | Signed Shapley φ (NormRec) | Share of Empirical Gain (%) | v(Empty: MLP Direct α=1) | v(Full Non-LLM) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Residual_Prior | Rhaister+ | +0.1494 | +100.2% | 0.3637 | 0.5129 |
| Asymmetric_Alpha50 | Rhaister+ | -0.0559 | -37.5% | 0.3637 | 0.5129 |
| Domain_Graph_Arch | Rhaister+ | +0.0556 | +37.3% | 0.3637 | 0.5129 |

---

### Supplementary Table S4 | Forensic Audit of All 13 Official Pretrained `ExpressionDecoder` Checkpoints

| Decoder | Modality | QC Regime | Corpus Retained | Genes (G) | ||Δ̄_global||₂ | 99th Pct |Δ̄| | Genes |Δ̄|>0.10 | BN Task Weights (T0..T7) | Mean x_ctrl |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| L1000 | Chemical | Filtered (|LFC| >= 2.0) | 55.0% | 11923 | 42.94 | 1.086 | 9894 | `0.25/0.25/0.25/0.00/0.00/0.00/0.00/0.25` | 7.725 |
| RPE1 | Genetic | Filtered (W >= 3.7) | 2.7% | 18238 | 8.10 | 0.271 | 1190 | `0.25/0.25/0.25/0.00/0.00/0.00/0.00/0.25` | 0.805 |
| HEPG2 | Genetic | Filtered (W >= 3.7) | 3.7% | 18238 | 7.78 | 0.242 | 1192 | `0.25/0.25/0.25/0.00/0.00/0.00/0.00/0.25` | 0.848 |
| TISCH | Clinical | Filtered (W >= 4.2) | 49.9% | 18542 | 5.43 | 0.161 | 563 | `0.21/0.20/0.19/0.20/0.00/0.00/0.00/0.21` | 0.291 |
| PARSE | Cytokine | Filtered (W >= 3.7) | 22.7% | 18330 | 3.65 | 0.103 | 200 | `0.25/0.25/0.25/0.00/0.00/0.00/0.00/0.25` | 1.430 |
| DONG | Cytokine | Filtered (W >= 3.0) | 26.9% | 14985 | 3.64 | 0.125 | 203 | `0.25/0.25/0.25/0.00/0.00/0.00/0.00/0.25` | 0.470 |
| K562 | Genetic | Filtered (W >= 3.7) | 2.4% | 18238 | 3.62 | 0.114 | 253 | `0.25/0.25/0.25/0.00/0.00/0.00/0.00/0.24` | 0.773 |
| JURKAT | Genetic | Filtered (W >= 3.7) | 4.0% | 18238 | 3.61 | 0.111 | 263 | `0.25/0.25/0.25/0.00/0.00/0.00/0.00/0.25` | 0.868 |
| TAHOE | Chemical | Filtered (W >= 4.2) | 5.8% | 19720 | 1.18 | 0.034 | 14 | `0.25/0.25/0.25/0.00/0.00/0.00/0.00/0.25` | 0.220 |
| NORMAN | Genetic | Unfiltered (Table A.2) | 19.1% | 18149 | 2.95 | 0.096 | 153 | `0.24/0.23/0.23/0.00/0.00/0.00/0.07/0.23` | 0.894 |
| VCC | Genetic | Unfiltered (Table A.2) | 15.3% | 18080 | 1.83 | 0.049 | 10 | `0.25/0.25/0.25/0.00/0.00/0.00/0.00/0.25` | 1.382 |
| EMERALDBAY | Chemical | Unfiltered (Table A.2) | 35.1% | 19860 | 0.84 | 0.025 | 1 | `0.23/0.23/0.23/0.00/0.00/0.00/0.08/0.23` | 0.130 |
| SCIPLEX | Chemical | Unfiltered (Table A.2) | 17.9% | 18947 | 0.46 | 0.013 | 0 | `0.25/0.25/0.26/0.00/0.00/0.00/0.00/0.25` | 0.148 |

---

### Supplementary Table S5 | Per-Split Held-Out Pearson $\Delta$ Across All 13 Generalization Splits (Official Table A.2 Regimes)

| Split (Official A.2 QC) | Upper Bound u_s | Mean Shift | Rhaister+ Dir(1) | Rhaister+ Res(50) | MLP Dir(1) | MLP Res(50) | GATv2-lite Dir(1) | GATv2-lite Res(50) | GEARS-lite Dir(1) | GEARS-lite Res(50) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| dong_unseen_pert_cell | 0.726 | 0.557 | 0.363 | 0.558 | 0.303 | 0.504 | 0.291 | 0.502 | 0.300 | 0.500 |
| dong_unseen_pert | 0.726 | 0.499 | 0.240 | 0.498 | 0.298 | 0.458 | 0.280 | 0.454 | 0.321 | 0.460 |
| dong_unseen_cell_type | 0.726 | 0.465 | 0.244 | 0.465 | 0.172 | 0.381 | 0.164 | 0.384 | 0.227 | 0.382 |
| kang_unseen_donor | 0.841 | 0.756 | 0.740 | 0.764 | 0.551 | 0.749 | 0.545 | 0.750 | 0.672 | 0.749 |
| kang_unseen_cell_type | 0.816 | 0.631 | 0.618 | 0.631 | 0.454 | 0.635 | 0.453 | 0.633 | 0.546 | 0.634 |
| norman_both_seen | 0.674 | 0.545 | 0.224 | 0.550 | 0.410 | 0.492 | 0.429 | 0.496 | 0.177 | 0.503 |
| norman_one_seen | 0.699 | 0.458 | 0.185 | 0.466 | 0.377 | 0.340 | 0.389 | 0.345 | 0.128 | 0.346 |
| norman_both_unseen | 0.629 | 0.350 | 0.087 | 0.352 | 0.319 | 0.218 | 0.303 | 0.217 | 0.100 | 0.221 |
| replogle_k562_unseen_gene | 0.408 | 0.096 | -0.010 | 0.085 | 0.092 | 0.007 | 0.144 | 0.028 | 0.001 | 0.020 |
| sciplex_unseen_pert_cell | 0.263 | 0.041 | 0.033 | 0.042 | 0.068 | 0.041 | 0.118 | 0.041 | 0.074 | 0.043 |
| sciplex_unseen_drug | 0.279 | 0.065 | 0.018 | 0.065 | 0.056 | 0.057 | 0.070 | 0.058 | 0.019 | 0.058 |
| sciplex_unseen_moa | 0.315 | 0.027 | 0.003 | 0.027 | 0.043 | 0.023 | 0.038 | 0.023 | 0.001 | 0.024 |
| sciplex_unseen_cell | 0.245 | 0.043 | -0.010 | 0.039 | -0.006 | 0.025 | 0.000 | 0.026 | -0.011 | 0.026 |

---

### Supplementary Table S6 | Stage-2 `ExpressionDecoder` Asymmetric Shrinkage Sweep Across $\alpha \in \{1, 2, 5, 10, 20, 50, 100\}$

| Stage-1 Rank Regime | Stratum | α | Pearson Δ | Top-20 DEG R² | ROC-AUC | FP-DEGs (|δ̂|>0.25) | ||δ̂||₂ / ||δ||₂ |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| noisy_stage1_ranks | Sub-Threshold (W < τ) | 1 | 0.136 | 0.651 | 0.884 | 3.96 | 0.350 |
| noisy_stage1_ranks | Sub-Threshold (W < τ) | 2 | 0.128 | 0.642 | 0.884 | 2.65 | 0.324 |
| noisy_stage1_ranks | Sub-Threshold (W < τ) | 5 | 0.116 | 0.627 | 0.883 | 1.04 | 0.296 |
| noisy_stage1_ranks | Sub-Threshold (W < τ) | 10 | 0.104 | 0.611 | 0.881 | 0.77 | 0.279 |
| noisy_stage1_ranks | Sub-Threshold (W < τ) | 20 | 0.091 | 0.596 | 0.876 | 0.20 | 0.267 |
| noisy_stage1_ranks | Sub-Threshold (W < τ) | 50 | 0.078 | 0.583 | 0.864 | 0.21 | 0.260 |
| noisy_stage1_ranks | Sub-Threshold (W < τ) | 100 | 0.070 | 0.575 | 0.846 | 0.22 | 0.257 |
| noisy_stage1_ranks | Active (W ≥ τ) | 1 | 0.332 | 0.752 | 0.817 | 15.22 | 0.514 |
| noisy_stage1_ranks | Active (W ≥ τ) | 2 | 0.318 | 0.721 | 0.815 | 12.75 | 0.503 |
| noisy_stage1_ranks | Active (W ≥ τ) | 5 | 0.306 | 0.633 | 0.809 | 1.98 | 0.427 |
| noisy_stage1_ranks | Active (W ≥ τ) | 10 | 0.281 | 0.631 | 0.798 | 9.72 | 0.419 |
| noisy_stage1_ranks | Active (W ≥ τ) | 20 | 0.266 | 0.577 | 0.785 | 0.90 | 0.393 |
| noisy_stage1_ranks | Active (W ≥ τ) | 50 | 0.242 | 0.573 | 0.761 | 1.54 | 0.394 |
| noisy_stage1_ranks | Active (W ≥ τ) | 100 | 0.221 | 0.549 | 0.725 | 2.04 | 0.390 |
| official_prior | Sub-Threshold (W < τ) | 50 | 0.017 | 0.543 | 0.599 | 0.38 | 0.148 |
| official_prior | Active (W ≥ τ) | 50 | 0.246 | 0.480 | 0.699 | 1.79 | 0.392 |
| oracle_ranks | Sub-Threshold (W < τ) | 1 | 0.121 | -3.738 | 0.982 | 154.19 | 10.997 |
| oracle_ranks | Sub-Threshold (W < τ) | 2 | 0.056 | -0.418 | 0.980 | 84.26 | 1.479 |
| oracle_ranks | Sub-Threshold (W < τ) | 5 | 0.051 | -0.429 | 0.974 | 82.91 | 1.465 |
| oracle_ranks | Sub-Threshold (W < τ) | 10 | 0.103 | -3.816 | 0.959 | 152.05 | 11.343 |
| oracle_ranks | Sub-Threshold (W < τ) | 20 | 0.038 | -0.816 | 0.942 | 87.36 | 2.387 |
| oracle_ranks | Sub-Threshold (W < τ) | 50 | 0.089 | -3.837 | 0.919 | 151.55 | 11.320 |
| oracle_ranks | Sub-Threshold (W < τ) | 100 | 0.083 | -3.844 | 0.896 | 151.58 | 11.319 |
| oracle_ranks | Active (W ≥ τ) | 1 | 0.419 | 0.751 | 0.891 | 13.78 | 0.577 |
| oracle_ranks | Active (W ≥ τ) | 2 | 0.397 | 0.720 | 0.887 | 10.56 | 0.536 |
| oracle_ranks | Active (W ≥ τ) | 5 | 0.371 | 0.636 | 0.876 | 3.27 | 0.455 |
| oracle_ranks | Active (W ≥ τ) | 10 | 0.338 | 0.617 | 0.858 | 8.01 | 0.513 |
| oracle_ranks | Active (W ≥ τ) | 20 | 0.309 | 0.572 | 0.839 | 1.76 | 0.409 |
| oracle_ranks | Active (W ≥ τ) | 50 | 0.275 | 0.552 | 0.802 | 3.81 | 0.482 |
| oracle_ranks | Active (W ≥ τ) | 100 | 0.244 | 0.524 | 0.750 | 4.76 | 0.478 |

---

### Supplementary Table S7 | Condition-Paired Nonparametric Wilcoxon Signed-Rank Tests ($1,000\times$ Bootstrap 95% CIs, BH-FDR)

#### S7a. Hypothesis H2: Deduplicated Inert Perturbations ($W < 1.96$, $0$ True DEGs; $n = 1,151$ Unique Biological Conditions)

| Architecture (α=50 Res) | Unique Inert Conditions (n) | Filtered Train FP-DEGs | Unfiltered Train FP-DEGs | Inflation Ratio | Paired Δ [95% Bootstrap CI] | Wilcoxon W | BH-FDR q-Value |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| GATv2-lite | 1151 | 55.58 | 4.37 | 12.72× | +51.21 [+49.25, +53.21] | 999.0 | 1.31e-188 |
| GEARS-lite | 1151 | 55.61 | 4.47 | 12.43× | +51.13 [+49.17, +53.14] | 968.0 | 1.31e-188 |
| MLP | 1151 | 54.17 | 4.23 | 12.82× | +49.94 [+47.94, +52.00] | 157.5 | 4.08e-189 |
| Rhaister+ | 1151 | 50.74 | 0.96 | 52.66× | +49.78 [+48.02, +51.57] | 174.0 | 3.48e-185 |

#### S7b. Hypothesis H1: Split-by-Split Paired Pearson $\Delta$ Contrasts (`Residual α=50` vs. `Direct α=1`)

| Comparison | Split | n | Mean A | Mean B | Paired Δ [95% CI] | BH-FDR q-Value |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Rhaister+: Residual(α=50) vs Direct(α=1) | dong_unseen_pert_cell | 22 | 0.558 | 0.363 | +0.195 [+0.149, +0.243] | 6.89e-07 |
| Rhaister+: Residual(α=50) vs Direct(α=1) | dong_unseen_pert | 22 | 0.498 | 0.240 | +0.258 [+0.199, +0.314] | 6.20e-06 |
| Rhaister+: Residual(α=50) vs Direct(α=1) | dong_unseen_cell_type | 22 | 0.465 | 0.244 | +0.221 [+0.177, +0.266] | 6.89e-07 |
| Rhaister+: Residual(α=50) vs Direct(α=1) | kang_unseen_donor | 21 | 0.764 | 0.740 | +0.024 [+0.015, +0.033] | 0.0002 |
| Rhaister+: Residual(α=50) vs Direct(α=1) | kang_unseen_cell_type | 23 | 0.631 | 0.618 | +0.014 [+0.011, +0.016] | 4.43e-07 |
| Rhaister+: Residual(α=50) vs Direct(α=1) | norman_both_seen | 37 | 0.550 | 0.224 | +0.326 [+0.292, +0.361] | 3.78e-11 |
| Rhaister+: Residual(α=50) vs Direct(α=1) | norman_one_seen | 43 | 0.466 | 0.185 | +0.281 [+0.235, +0.322] | 3.78e-11 |
| Rhaister+: Residual(α=50) vs Direct(α=1) | norman_both_unseen | 36 | 0.352 | 0.087 | +0.265 [+0.203, +0.321] | 4.16e-07 |
| Rhaister+: Residual(α=50) vs Direct(α=1) | replogle_k562_unseen_gene | 112 | 0.085 | -0.010 | +0.096 [+0.076, +0.116] | 7.12e-14 |
| Rhaister+: Residual(α=50) vs Direct(α=1) | sciplex_unseen_pert_cell | 452 | 0.042 | 0.033 | +0.009 [+0.003, +0.016] | 0.1063 |
| Rhaister+: Residual(α=50) vs Direct(α=1) | sciplex_unseen_drug | 468 | 0.065 | 0.018 | +0.048 [+0.039, +0.057] | 7.45e-19 |
| Rhaister+: Residual(α=50) vs Direct(α=1) | sciplex_unseen_moa | 540 | 0.027 | 0.003 | +0.023 [+0.014, +0.033] | 5.00e-05 |
| Rhaister+: Residual(α=50) vs Direct(α=1) | sciplex_unseen_cell | 640 | 0.039 | -0.010 | +0.049 [+0.043, +0.054] | 5.58e-55 |
| MLP: Residual(α=50) vs Direct(α=1) | dong_unseen_pert_cell | 22 | 0.504 | 0.303 | +0.200 [+0.160, +0.243] | 1.55e-06 |
| MLP: Residual(α=50) vs Direct(α=1) | dong_unseen_pert | 22 | 0.458 | 0.298 | +0.160 [+0.108, +0.207] | 0.0002 |
| MLP: Residual(α=50) vs Direct(α=1) | dong_unseen_cell_type | 22 | 0.381 | 0.172 | +0.209 [+0.157, +0.261] | 1.03e-06 |
| MLP: Residual(α=50) vs Direct(α=1) | kang_unseen_donor | 21 | 0.749 | 0.551 | +0.197 [+0.176, +0.218] | 1.55e-06 |
| MLP: Residual(α=50) vs Direct(α=1) | kang_unseen_cell_type | 23 | 0.635 | 0.454 | +0.182 [+0.174, +0.189] | 6.20e-07 |
| MLP: Residual(α=50) vs Direct(α=1) | norman_both_seen | 37 | 0.492 | 0.410 | +0.082 [+0.039, +0.123] | 0.0010 |
| MLP: Residual(α=50) vs Direct(α=1) | norman_one_seen | 43 | 0.340 | 0.377 | -0.037 [-0.088, +0.016] | 0.0997 |
| MLP: Residual(α=50) vs Direct(α=1) | norman_both_unseen | 36 | 0.218 | 0.319 | -0.102 [-0.123, -0.078] | 5.43e-07 |
| MLP: Residual(α=50) vs Direct(α=1) | replogle_k562_unseen_gene | 112 | 0.007 | 0.092 | -0.086 [-0.105, -0.067] | 7.11e-13 |
| MLP: Residual(α=50) vs Direct(α=1) | sciplex_unseen_pert_cell | 452 | 0.041 | 0.068 | -0.027 [-0.035, -0.017] | 8.10e-06 |
| MLP: Residual(α=50) vs Direct(α=1) | sciplex_unseen_drug | 468 | 0.057 | 0.056 | +0.002 [-0.004, +0.006] | 2.11e-09 |
| MLP: Residual(α=50) vs Direct(α=1) | sciplex_unseen_moa | 540 | 0.023 | 0.043 | -0.020 [-0.026, -0.015] | 0.0872 |
| MLP: Residual(α=50) vs Direct(α=1) | sciplex_unseen_cell | 640 | 0.025 | -0.006 | +0.031 [+0.026, +0.036] | 1.32e-30 |
| GATv2: Residual(α=50) vs Direct(α=1) | dong_unseen_pert_cell | 22 | 0.502 | 0.291 | +0.211 [+0.169, +0.253] | 1.55e-06 |
| GATv2: Residual(α=50) vs Direct(α=1) | dong_unseen_pert | 22 | 0.454 | 0.280 | +0.174 [+0.118, +0.223] | 0.0002 |
| GATv2: Residual(α=50) vs Direct(α=1) | dong_unseen_cell_type | 22 | 0.384 | 0.164 | +0.220 [+0.167, +0.270] | 1.03e-06 |
| GATv2: Residual(α=50) vs Direct(α=1) | kang_unseen_donor | 21 | 0.750 | 0.545 | +0.204 [+0.183, +0.225] | 1.55e-06 |
| GATv2: Residual(α=50) vs Direct(α=1) | kang_unseen_cell_type | 23 | 0.633 | 0.453 | +0.180 [+0.173, +0.187] | 6.20e-07 |
| GATv2: Residual(α=50) vs Direct(α=1) | norman_both_seen | 37 | 0.496 | 0.429 | +0.067 [+0.025, +0.108] | 0.0051 |
| GATv2: Residual(α=50) vs Direct(α=1) | norman_one_seen | 43 | 0.345 | 0.389 | -0.044 [-0.094, +0.009] | 0.0837 |
| GATv2: Residual(α=50) vs Direct(α=1) | norman_both_unseen | 36 | 0.217 | 0.303 | -0.085 [-0.107, -0.063] | 3.04e-07 |
| GATv2: Residual(α=50) vs Direct(α=1) | replogle_k562_unseen_gene | 112 | 0.028 | 0.144 | -0.116 [-0.140, -0.093] | 2.92e-14 |
| GATv2: Residual(α=50) vs Direct(α=1) | sciplex_unseen_pert_cell | 452 | 0.041 | 0.118 | -0.077 [-0.088, -0.065] | 9.82e-26 |
| GATv2: Residual(α=50) vs Direct(α=1) | sciplex_unseen_drug | 468 | 0.058 | 0.070 | -0.012 [-0.020, -0.005] | 0.8163 |
| GATv2: Residual(α=50) vs Direct(α=1) | sciplex_unseen_moa | 540 | 0.023 | 0.038 | -0.015 [-0.023, -0.009] | 0.3970 |
| GATv2: Residual(α=50) vs Direct(α=1) | sciplex_unseen_cell | 640 | 0.026 | 0.000 | +0.025 [+0.021, +0.030] | 3.56e-32 |
| GEARS: Residual(α=50) vs Direct(α=1) | dong_unseen_pert_cell | 22 | 0.500 | 0.300 | +0.201 [+0.155, +0.250] | 6.89e-07 |
| GEARS: Residual(α=50) vs Direct(α=1) | dong_unseen_pert | 22 | 0.460 | 0.321 | +0.140 [+0.095, +0.178] | 0.0002 |
| GEARS: Residual(α=50) vs Direct(α=1) | dong_unseen_cell_type | 22 | 0.382 | 0.227 | +0.155 [+0.119, +0.190] | 1.69e-06 |
| GEARS: Residual(α=50) vs Direct(α=1) | kang_unseen_donor | 21 | 0.749 | 0.672 | +0.077 [+0.064, +0.090] | 1.24e-06 |
| GEARS: Residual(α=50) vs Direct(α=1) | kang_unseen_cell_type | 23 | 0.634 | 0.546 | +0.087 [+0.077, +0.096] | 3.87e-07 |
| GEARS: Residual(α=50) vs Direct(α=1) | norman_both_seen | 37 | 0.503 | 0.177 | +0.326 [+0.289, +0.366] | 4.73e-11 |
| GEARS: Residual(α=50) vs Direct(α=1) | norman_one_seen | 43 | 0.346 | 0.128 | +0.218 [+0.175, +0.259] | 1.81e-10 |
| GEARS: Residual(α=50) vs Direct(α=1) | norman_both_unseen | 36 | 0.221 | 0.100 | +0.121 [+0.100, +0.141] | 6.31e-10 |
| GEARS: Residual(α=50) vs Direct(α=1) | replogle_k562_unseen_gene | 112 | 0.020 | 0.001 | +0.019 [+0.013, +0.026] | 5.60e-06 |
| GEARS: Residual(α=50) vs Direct(α=1) | sciplex_unseen_pert_cell | 452 | 0.043 | 0.074 | -0.031 [-0.039, -0.025] | 9.82e-15 |
| GEARS: Residual(α=50) vs Direct(α=1) | sciplex_unseen_drug | 468 | 0.058 | 0.019 | +0.040 [+0.031, +0.049] | 8.42e-14 |
| GEARS: Residual(α=50) vs Direct(α=1) | sciplex_unseen_moa | 540 | 0.024 | 0.001 | +0.023 [+0.015, +0.032] | 2.71e-07 |
| GEARS: Residual(α=50) vs Direct(α=1) | sciplex_unseen_cell | 640 | 0.026 | -0.011 | +0.037 [+0.032, +0.042] | 2.34e-58 |

---

### Supplementary Table S8 | Genuine 4-Bit NF4 `google/cellgemma-e4b` Head-to-Head Audit on 24 Stratified Replogle K562 Knockdowns

#### S8a. Unified 24-Condition Panel Comparison (`8 Inert`, `8 Moderate`, `8 Strong`; Disjoint Input & Evaluation Reference Controls)

| Model Variant (Exact 24-Condition Panel) | n | Mean Pearson Δ | Norm. Recovery | Top-20 DEG R² | ROC-AUC | Inert FP-DEGs (n=8) | Inert Amp. Ratio | Strong Pearson Δ (n=8) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| PriorOnly_OfficialFilteredPrior | 24 | 0.138 | 0.402 | 0.869 | 0.658 | 3.00 | 0.55× | 0.235 |
| CellGemma_4bit_OfficialFilteredPrior | 24 | 0.137 | 0.387 | 0.880 | 0.672 | 50.38 | 0.69× | 0.246 |
| CellGemma_4bit_M1_OfficialFilteredPrior | 24 | 0.121 | 0.334 | 0.880 | 0.680 | 71.62 | 0.77× | 0.220 |
| GATv2_direct_a1_filtered | 24 | 0.096 | 0.276 | 0.861 | 0.526 | 6.62 | 0.77× | 0.160 |
| GATv2_direct_a1_unfiltered | 24 | 0.080 | 0.229 | 0.858 | 0.591 | 1.25 | 0.60× | 0.139 |
| CellGemma_4bit_SameSplitFilteredPrior | 24 | 0.082 | 0.213 | 0.871 | 0.681 | 29.00 | 0.60× | 0.162 |
| CellGemma_4bit_UnfilteredPrior | 24 | 0.073 | 0.190 | 0.871 | 0.666 | 30.62 | 0.59× | 0.148 |
| CellGemma_4bit_M1_SameSplitFilteredPrior | 24 | 0.071 | 0.177 | 0.870 | 0.620 | 62.50 | 0.71× | 0.144 |
| MeanShift_residual_a0_filtered | 24 | 0.065 | 0.176 | 0.857 | 0.551 | 0.00 | 0.48× | 0.127 |
| PriorOnly_SameSplitFilteredPrior | 24 | 0.065 | 0.176 | 0.857 | 0.551 | 0.00 | 0.48× | 0.127 |
| MLP_direct_a1_filtered | 24 | 0.066 | 0.173 | 0.857 | 0.507 | 0.00 | 0.52× | 0.122 |
| Rhaister+_residual_a50_filtered | 24 | 0.057 | 0.156 | 0.856 | 0.519 | 0.00 | 0.50× | 0.110 |
| MLP_direct_a1_unfiltered | 24 | 0.057 | 0.151 | 0.855 | 0.516 | 0.00 | 0.49× | 0.106 |
| CellGemma_4bit_M1_UnfilteredPrior | 24 | 0.058 | 0.145 | 0.868 | 0.620 | 60.75 | 0.69× | 0.121 |
| Rhaister+_residual_a20_filtered | 24 | 0.052 | 0.143 | 0.855 | 0.496 | 0.00 | 0.52× | 0.099 |
| MeanShift_residual_a0_unfiltered | 24 | 0.053 | 0.138 | 0.855 | 0.522 | 0.00 | 0.45× | 0.104 |
| PriorOnly_UnfilteredPrior | 24 | 0.053 | 0.138 | 0.855 | 0.522 | 0.00 | 0.45× | 0.104 |
| Rhaister+_residual_a5_filtered | 24 | 0.039 | 0.113 | 0.854 | 0.463 | 0.00 | 0.60× | 0.073 |

#### S8b. 4-Bit `CellGemma` Response-Stratum Breakdown (Official Filtered vs. Same-Split Filtered vs. Unfiltered Empirical Prior)

| 4-Bit CellGemma Prior | Response Stratum | Pearson Δ | Norm. Recovery | Top-20 R² | ROC-AUC | FP-DEGs | Amp. Ratio | Mean Gen. Tokens |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| CellGemma_4bit_M1_OfficialFilteredPrior | Inert (<1.96) | 0.032 | 0.197 | 0.904 | nan | 71.62 | 0.77× | 464.8 |
| CellGemma_4bit_M1_OfficialFilteredPrior | Moderate (1.96-3.7) | 0.111 | 0.416 | 0.875 | 0.684 | 74.12 | 0.70× | 512.0 |
| CellGemma_4bit_M1_OfficialFilteredPrior | Strong (>=3.7) | 0.220 | 0.388 | 0.859 | 0.676 | 53.00 | 0.69× | 512.0 |
| CellGemma_4bit_M1_SameSplitFilteredPrior | Inert (<1.96) | 0.009 | 0.069 | 0.898 | nan | 62.50 | 0.71× | 491.2 |
| CellGemma_4bit_M1_SameSplitFilteredPrior | Moderate (1.96-3.7) | 0.059 | 0.203 | 0.855 | 0.617 | 66.62 | 0.64× | 512.0 |
| CellGemma_4bit_M1_SameSplitFilteredPrior | Strong (>=3.7) | 0.144 | 0.260 | 0.856 | 0.624 | 49.00 | 0.63× | 484.6 |
| CellGemma_4bit_M1_UnfilteredPrior | Inert (<1.96) | 0.006 | 0.047 | 0.897 | nan | 60.75 | 0.69× | 512.0 |
| CellGemma_4bit_M1_UnfilteredPrior | Moderate (1.96-3.7) | 0.049 | 0.174 | 0.859 | 0.660 | 59.50 | 0.61× | 464.0 |
| CellGemma_4bit_M1_UnfilteredPrior | Strong (>=3.7) | 0.121 | 0.213 | 0.849 | 0.581 | 50.38 | 0.61× | 512.0 |
| CellGemma_4bit_OfficialFilteredPrior | Inert (<1.96) | 0.034 | 0.205 | 0.906 | nan | 50.38 | 0.69× | 487.7 |
| CellGemma_4bit_OfficialFilteredPrior | Moderate (1.96-3.7) | 0.132 | 0.510 | 0.877 | 0.655 | 43.00 | 0.61× | 499.9 |
| CellGemma_4bit_OfficialFilteredPrior | Strong (>=3.7) | 0.246 | 0.444 | 0.859 | 0.689 | 27.88 | 0.59× | 489.4 |
| CellGemma_4bit_SameSplitFilteredPrior | Inert (<1.96) | 0.010 | 0.072 | 0.898 | nan | 29.00 | 0.60× | 486.2 |
| CellGemma_4bit_SameSplitFilteredPrior | Moderate (1.96-3.7) | 0.073 | 0.275 | 0.866 | 0.692 | 26.62 | 0.53× | 495.1 |
| CellGemma_4bit_SameSplitFilteredPrior | Strong (>=3.7) | 0.162 | 0.292 | 0.850 | 0.669 | 21.12 | 0.53× | 494.1 |
| CellGemma_4bit_UnfilteredPrior | Inert (<1.96) | 0.007 | 0.055 | 0.897 | nan | 30.62 | 0.59× | 493.8 |
| CellGemma_4bit_UnfilteredPrior | Moderate (1.96-3.7) | 0.065 | 0.247 | 0.865 | 0.685 | 23.12 | 0.51× | 496.0 |
| CellGemma_4bit_UnfilteredPrior | Strong (>=3.7) | 0.148 | 0.268 | 0.851 | 0.646 | 18.12 | 0.51× | 494.9 |
| PriorOnly_OfficialFilteredPrior | Inert (<1.96) | 0.041 | 0.253 | 0.906 | nan | 3.00 | 0.55× | 0.0 |
| PriorOnly_OfficialFilteredPrior | Moderate (1.96-3.7) | 0.137 | 0.522 | 0.872 | 0.651 | 3.00 | 0.50× | 0.0 |
| PriorOnly_OfficialFilteredPrior | Strong (>=3.7) | 0.235 | 0.431 | 0.829 | 0.666 | 2.12 | 0.49× | 0.0 |
| PriorOnly_SameSplitFilteredPrior | Inert (<1.96) | 0.012 | 0.085 | 0.897 | nan | 0.00 | 0.48× | 0.0 |
| PriorOnly_SameSplitFilteredPrior | Moderate (1.96-3.7) | 0.058 | 0.209 | 0.859 | 0.573 | 0.00 | 0.42× | 0.0 |
| PriorOnly_SameSplitFilteredPrior | Strong (>=3.7) | 0.127 | 0.234 | 0.814 | 0.528 | 0.00 | 0.42× | 0.0 |
| PriorOnly_UnfilteredPrior | Inert (<1.96) | 0.008 | 0.061 | 0.897 | nan | 0.00 | 0.45× | 0.0 |
| PriorOnly_UnfilteredPrior | Moderate (1.96-3.7) | 0.046 | 0.160 | 0.857 | 0.542 | 0.00 | 0.40× | 0.0 |
| PriorOnly_UnfilteredPrior | Strong (>=3.7) | 0.104 | 0.192 | 0.810 | 0.501 | 0.00 | 0.40× | 0.0 |
