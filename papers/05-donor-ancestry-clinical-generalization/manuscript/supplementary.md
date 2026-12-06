# Supplementary Information: Donor, Ancestry, and Clinical Generalization Audit of CellGemma

**Author:** João Rocha-Gomes, MD, MSc (`jngomes@med.up.pt`; RISE-Health, Faculty of Medicine, University of Porto, Alameda Prof. Hernâni Monteiro, 4200-319 Porto, Portugal)  
**Companion to:** *Donor, Ancestry, and Clinical Generalization Audit of CellGemma: Resolving Control-Design Confounding and Demographic Disparities in Transcriptomic Perturbation Foundation Models* (`manuscript/main.md`)

---

## Contents

1. **Supplementary Note 1:** Mathematical Derivation of `EquiCalib` (`GTEx`/`gnomAD` cis-eQTL + Hudson $F_{\text{ST}}$ Hierarchical Shrinkage) and Stage-2 $\alpha=50$ Asymmetric Loss
2. **Supplementary Note 2:** De Novo Unfiltered `XIST` / Y-Chromosome Molecular Sex-Typing Protocol
3. **Supplementary Note 3:** Hardware-Polite 4-Bit NF4 `CellGemma` (`Gemma 4 E4B`) `FastCPUPLE` (`38.7x` Speedup) on 8 GB VRAM
4. **Supplementary Table S1:** Complete 3-Tier Cell-Line Census (`Verified SC N=61`, `Tahoe-100M N=50` Weighted, `SC U LINCS2020 N=195`) + 3 CAR-T Thyroid Lines
5. **Supplementary Table S2:** Complete Forensic Audit of All 20 `TISCH2` Clinical Oncology Cohorts (`GSE111014`–`GSE176021`)
6. **Supplementary Table S3:** 30-Gene `GTEx V10` cis-eQTL, EBV-LCL Tonic ISG Elevation, and `gnomAD v4` Hudson $F_{\text{ST}}$ & `LOEUF` Panel (`NaN` coded honestly for 6 untested genes)
7. **Supplementary Table S4:** Forensic Proof of Direct Human Patient Leakage (`su010`) Across All 4 Paired Patients (`su010, su011, su013, su014`) in `GSE123813` (`BCC` Train $\to$ `SCC` Test)
8. **Supplementary Table S5:** Full `N = 198`-Condition $\times$ `M = 5` Rollout (`990` Generations) 4-Bit `google/cellgemma-e4b` Audit Summary & Clinical Sample Table
9. **Supplementary Table S6:** Completed `TRIPOD+AI` and `STROBE-Equity` Reporting Checklist

---

## Supplementary Note 1: Mathematical Derivation of `EquiCalib` and Analysis of Stage-2 $\alpha=50$ Asymmetric Shrinkage

### S1.1 Why CellGemma's Stage-2 $\alpha=50$ Asymmetric Loss Collapses Inter-Individual Donor Variance
In CellGemma Section M.1.3 (and `models/losses`), the continuous `ExpressionDecoder` MLP is trained against true expression shift $\Delta = y - x_{\text{ctrl}}$ (or residual shift relative to `mean_delta_global`) under an asymmetric squared-error expectile penalty with $\alpha = 50$ whenever predicted magnitude exceeds observed magnitude ($|\hat{\Delta}| > |\Delta|$):

$$\mathcal{L}_{\alpha}(\hat{\Delta}, \Delta) = \bigl(1 + (\alpha - 1)\,\mathbb{I}[|\hat{\Delta}| > |\Delta|]\bigr)\,(\hat{\Delta} - \Delta)^2$$

Consider a responsive interferon-stimulated gene $g$ whose true perturbation shift across human donors follows $\Delta_{d,g} \sim \mathcal{N}(\mu_g, \tau_g^2)$ with $\mu_g > 0$. Under symmetric squared error ($\alpha = 1$), the Bayes-optimal point predictor given baseline state $z_d$ is the conditional expectation $\mathbb{E}[\Delta_{d,g} \mid z_d]$. Under $\alpha = 50$, however, overpredicting $|\Delta_{d,g}|$ incurs a $50\times$ steeper quadratic penalty than underpredicting it; solving the first-order expectile optimality condition $\frac{\partial}{\partial \hat{\Delta}} \mathbb{E}[\mathcal{L}_{50}(\hat{\Delta}, \Delta)] = 0$ shifts the Bayes-optimal prediction downward to the $\tau = \frac{1}{\alpha + 1} \approx 0.0196$ asymmetric expectile, effectively damping donor-specific residual excursions around the reference mean by $\approx 0.38\times$. When reference training is `86.1%` European (`Tahoe-100M`) or derived from a separate PBMC cohort (`parse` / `dong`), populations with stronger inducible antiviral amplitude, such as African-ancestry primary PBMCs in `GSE162632`: exhibit systematic underprediction (`OLS calibration slope > 1.07` under Euro-reference shrinkage; `Table 2 Part A`).

### S1.2 Closed-Form Donor-Tone Ridge Conditioning (`K = 0`, Zero Target Leakage)
Let $\mathcal{D}_{\text{tr}}$ denote the reference training donors (`|D_tr| = 30` in `GSE162632`, strictly disjoint from both the calibration pool $\mathcal{D}_{\text{cal}}$ and held-out test set $\mathcal{D}_{\text{te}}$). For each donor $d$, let $\mathcal{S}$ denote the 12-gene canonical interferon-stimulated sentinel module:

$$\mathcal{S} = \{\textit{OAS1}, \textit{OAS3}, \textit{MX1}, \textit{ISG15}, \textit{IFITM1}, \textit{IFI44L}, \textit{IFI6}, \textit{RSAD2}, \textit{IFIT3}, \textit{LY6E}, \textit{STAT1}, \textit{IRF7}\}$$

Donor $d$'s unperturbed baseline immune tone is computed strictly from $x_{d, \text{ctrl}}$:

$$T_d = \frac{\frac{1}{|\mathcal{S}|}\sum_{s \in \mathcal{S}} x_{d,s} - \mu_{\mathcal{S}}^{\text{tr}}}{\sigma_{\mathcal{S}}^{\text{tr}} + 10^{-6}}$$

Centering training control expression $\tilde{x}_{d,g} = x_{d,g} - \mu_{x,g}^{\text{tr}}$ and training shifts $\tilde{\Delta}_{d,g} = \Delta_{d,g} - \mu_{\Delta,g}^{\text{tr}}$, we solve the exact $2 \times 2$ ridge-regularized normal equations ($\lambda = 8.0$) simultaneously across all $G = 18,180$ genes in $O(N_{\text{tr}} G)$ vectorized operations:

$$S_{xx,g} = \sum_{d \in \mathcal{D}_{\text{tr}}} \tilde{x}_{d,g}^2 + \lambda, \quad S_{tt} = \sum_{d \in \mathcal{D}_{\text{tr}}} T_d^2 + \lambda, \quad S_{xt,g} = \sum_{d \in \mathcal{D}_{\text{tr}}} \tilde{x}_{d,g} T_d$$

$$\beta_g = \frac{S_{tt}\sum_{d}\tilde{x}_{d,g}\tilde{\Delta}_{d,g} - S_{xt,g}\sum_{d}T_d\tilde{\Delta}_{d,g}}{\max(S_{xx,g}S_{tt} - S_{xt,g}^2, 10^{-6})}, \qquad \eta_g = \frac{S_{xx,g}\sum_{d}T_d\tilde{\Delta}_{d,g} - S_{xt,g}\sum_{d}\tilde{x}_{d,g}\tilde{\Delta}_{d,g}}{\max(S_{xx,g}S_{tt} - S_{xt,g}^2, 10^{-6})}$$

Here $\beta_g < 0$ captures gene-intrinsic transcriptional ceiling saturation (donors already expressing high baseline $x_{d,g}$ exhibit smaller upward $\Delta_{d,g}$), while $\eta_g$ captures pathway-wide tonic interferon refractoriness or priming.

### S1.3 Few-Shot cis-eQTL Empirical Bayes Population/Cohort Innovation (`K >= 4`)
On $\mathcal{D}_{\text{tr}}$, we compute residual error variance $\sigma_g^2 = \text{Var}_{d \in \mathcal{D}_{\text{tr}}}\bigl(\tilde{\Delta}_{d,g} - \beta_g \tilde{x}_{d,g} - \eta_g T_d\bigr) + 10^{-4}$ and a baseline empirical prior variance $\tau_{0,g}^2 = \max\bigl(0.25\,\text{Var}_{d \in \mathcal{D}_{\text{tr}}}(x_{d,g}),\, 10^{-5}\bigr)$. For genes with empirical `GTEx V10` Whole-Blood/LCL lead cis-eQTL genetic variance $\sigma_{\text{eQTL},g}^2 = 2 p_{\text{eQTL}}(1 - p_{\text{eQTL}})\,\text{NES}_g^2$ and `gnomAD v4` continental differentiation $F_{\text{ST},g}^{\text{Hudson}}$, `EquiCalib_GTExEQTL` scales adaptability prior variance as $\tau_g^2 = \tau_{0,g}^2\bigl[1 + 4\,\sigma_{\text{eQTL},g}^2(1 + F_{\text{ST},g}^{\text{Hudson}})\bigr]$ (setting the boost to `0` on `NaN` untested genes), directly benchmarking against unweighted `CohortEB_NoEQTL` ($\tau_g^2 = \tau_{0,g}^2$). Given $K$ calibration donors $\mathcal{D}_{\text{cal}}$ from a new ancestry group or clinical site, let $\bar{\nu}_g^{(K)} = \frac{1}{K}\sum_{c \in \mathcal{D}_{\text{cal}}}\bigl(\Delta_{c,g} - [\mu_{\Delta,g}^{\text{tr}} + \beta_g(x_{c,g}-\mu_{x,g}^{\text{tr}}) + \eta_g T_c]\bigr)$. Under the conjugate Gaussian hierarchical model $\delta_{\text{pop}, g} \sim \mathcal{N}(0, \tau_g^2)$ and $\bar{\nu}_g^{(K)} \mid \delta_{\text{pop}, g} \sim \mathcal{N}(\delta_{\text{pop}, g}, \sigma_g^2 / K)$, the posterior mean shift is:

$$\hat{\delta}_{\text{pop}, g}^{(K)} = \frac{K\tau_g^2}{K\tau_g^2 + \sigma_g^2}\,\bar{\nu}_g^{(K)} = w_g(K)\,\bar{\nu}_g^{(K)}$$

---

## Supplementary Note 2: De Novo Unfiltered `XIST` / Y-Chromosome Molecular Sex-Typing Protocol

A critical pitfall in transcriptomic foundation-model pipelines (including CellGemma's protein-coding HGNC vocabulary filter) is that **`XIST` (`ENSG00000229807`) is a long non-coding RNA (lncRNA)** and is therefore stripped during protein-coding gene filtering. Naive sex-typing downstream of vocabulary filtering sees `XIST = 0.0` for all samples and misclassifies low-coverage Female immune cells as Male whenever `0.0 >= 0.0`.

In `src/exact_sex_typing.py`, we perform molecular sex determination directly on the **unfiltered raw count/TPM matrices** before protein-coding subsetting, computing normalized `XIST` expression versus the sum of five male-specific non-pseudoautosomal Y-chromosome genes (`RPS4Y1`, `DDX3Y`, `EIF1AY`, `KDM5D`, `USP9Y`):
- **`GSE96583` (`8` SLE donors `101, 107, 1015, 1016, 1039, 1244, 1256, 1488`):** Unfiltered `XIST` ranged from **`47.8` to `75.9` UMI per 1,000 cells** across all 8 donors whereas summed `chrY` expression was **`0.0` per 1,000 cells** across all 8 donors, confirming **`8/8` (`100%`, `57/57` conditions) Female** donors consistent with SLE epidemiology.
- **`CLL_GSE111014` & `CLL_GSE125881` (`8` CLL/NHL donors):** Unfiltered `XIST` versus `chrY` typing recovered exact sex for all 8 hematologic oncology donors: **`4` Female donors (`CLL1`, `CLL5`, `CLL-2`, `NHL-7`)** and **`4` Male donors (`CLL6`, `CLL8`, `CLL-1`, `NHL-6`)** (`11 Male, 9 Female` across the `20` CLL/NHL conditions).
- **`SKCM_GSE120575` (`32` melanoma ICI patients `P1`–`P35`):** Unfiltered Smart-seq2 TPM cleanly separated **`10` Female patients** (`P3, P6, P10, P11, P17, P20, P21, P28, P29, P31`; high `XIST`, near-zero `RPS4Y1`/`DDX3Y`) from **`22` Male patients** (high `RPS4Y1`/`DDX3Y`/`EIF1AY`/`KDM5D`, zero `XIST`).

---

## Supplementary Note 3: Hardware-Polite 4-Bit NF4 `CellGemma` (`Gemma 4 E4B`) `FastCPUPLE` (`38.7x` Speedup) on 8 GB VRAM

Although `google/cellgemma-e4b` is described as having `4.5B` effective parameters, inspection of `model.safetensors.index.json` (`8,453,065,728` total parameters, `15.46 GB` in `bfloat16`) reveals two bottlenecks on an 8 GB consumer GPU:
1. `model.embed_tokens.weight` (`282,240 × 2,560`, tied with `lm_head`) occupies **`1.45 GB`** in `bfloat16`.
2. `model.embed_tokens_per_layer.weight` (`282,240 × [42 × 256] = 3,034,644,480` parameters) (Gemma 4's Per-Layer Embedding (`PLE`) lookup table) is an `nn.Embedding` module not quantized by `bitsandbytes` NF4, occupying **`6.07 GB`** in `bfloat16`. Meanwhile, all 42 decoder layers compress under 4-bit NF4 double quantization to **`~2.35 GB`**.

Naively passing `device_map={"model.embed_tokens_per_layer": "cpu", ...}` leaves `embed_tokens_per_layer` wrapped in an `accelerate` `AlignDevicesHook` that transfers the entire `6.07 GB` PLE weight matrix to `cuda:0` on *every* autoregressive token step (`~180 s` per single rollout). By extracting the pinned CPU `bfloat16` weight tensor from `ple._hf_hook.weights_map["weight"]`, removing the hook via `accelerate.hooks.remove_hook_from_module`, and replacing `model.model.embed_tokens_per_layer` with `FastCPUPLE` (`cpu_w[input_ids.to("cpu")].to(device, non_blocking=True) * scalar_embed_scale` in `src/run_cellgemma_4bit_audit.py`), only the tiny selected token slice crosses PCIe each step, achieving a **`38.7x` wall-clock speedup** (`~19 s` for `M = 5` batched rollouts at `max_new_tokens = 128`, `temperature = 0.7`) at `~4.62 GB` GPU VRAM and enabling complete `N = 198`-condition $\times$ `M = 5` (`990` total generations) evaluation.

---

## Supplementary Table S1: Clean 3-Tier Stage-2 Cell-Line Census (`results/table_s1_235_cell_line_census.csv`)

Because Google DeepMind released the exact cell-line manifests for `Tahoe-100M` (`50` lines with non-zero single-cell counts = `100,648,790` cells), `EmeraldBay` (`52`), `SciPlex 3` (`3`), `Nadig/Replogle` (`4`), `Norman` (`1`), and `Virtual Cell Challenge` (`1` `WA01/H1`), whereas the exact subset of `LINCS L1000` cell lines inside Stage-2 training (`235` total reported lines) was not itemized in the technical report or Hugging Face repository, `results/table_s1_235_cell_line_census.csv` (`N = 195` rows) and `results/cell_line_census_summary.json` report three auditable tiers alongside `thyroid_validation` (`B-CPAP, IHH-4, TPC-1`):
1. **Tier A (`Verified_SingleCell_61`):** `61` unique single-cell lines (`58` cancer, `2` telomerase-immortalized `hTERT-HPNE`/`hTERT-RPE1`, `1` hESC `WA01/H1`), `95.1%` resolved.
2. **Tier B (`Tahoe-100M` Weighted, `N=50`):** `100,648,790` single cells (`54.2%` of Stage-2 SFT examples; `49` cancer + `1` `hTERT-HPNE` [`1.78%`]), yielding both discrete majority (`86.12% EUR, 7.94% EAS, 4.17% AFR, 0.00% AMR/SAS`) and continuous SNP admixture (`82.99% EUR, 9.75% EAS, 3.86% AFR, 0.66% AMR, 0.95% SAS`).
3. **Tier C (`Verified_Plus_LINCS2020_195`):** `195` unique lines incorporating all Cellosaurus-resolved public `LINCS2020` lines (`183` cancer, `4` telomerase, `3` transformed, `1` spontaneously immortalized `MCF-10A`, `3` finite fetal lung diploid fibroblasts [`IMR-90, WI-38, HFL1`], `1` hESC `H1`). Full summary metrics appear in `results/table1_strobe_corpus_demographic_census.md`.

---

## Supplementary Table S2: Complete Forensic Audit of All 20 `TISCH2` Clinical Oncology Cohorts

Full machine-readable table archived at `results/table_s2_tisch2_20_cohort_audit.csv` and `results/clinperturb_clean_manifest.json`.

| Cohort ID | GEO | Split | Cancer | Country (Enrollment) | Total Patients (Paired) | Approx. Cells | Control Taxonomy Class | True Biological Identity of "Baseline Control" | ClinPerturb-Clean Eligible? |
| :--- | :--- | :---: | :---: | :--- | :---: | :---: | :--- | :--- | :---: |
| `NSCLC_GSE176021_aPD1` | `GSE176021` | Train | NSCLC | USA | `16` (`0`) | `817,000` | **Class III** | Resected **normal adjacent lung parenchyma** (`0` pre-Rx tumor biopsies; `58.4%` of total TISCH2) | **No** |
| `BCC_GSE123813_aPD1` | `GSE123813` | Train | BCC | USA | `11` (`11`) | `53,030` | **Class I** | Patient-matched pre- vs post-anti-PD-1 BCC skin biopsies (`su001`–`su010, su012`; `su010 = 636` cells) | **Yes** (*quarantine leaked `su010`*) |
| `CRC_GSE136394` | `GSE136394` | Train | CRC | USA | `5` (`0`) | `67,000` | **Class III** | **Ex vivo expanded TIL infusion product** + 4 untreated TILs vs post-ACT peripheral blood | **No** |
| `MCC_GSE117988_aPD1aCTLA4` | `GSE117988` | Train | MCC | USA | `1` (`1`) | `10,000` | **Class I-Single** | Single discovery patient (`N=1`) serial PBMC + Day `+615` late-resistance tumor | **No** |
| `SKCM_GSE115978_aPD1` | `GSE115978` | Train | SKCM | USA | `31` (`1`) | `7,200` | **Class II** | `97%` unpaired cross-patient treatment-naive vs ICI-resistant tumors | **No** |
| `SKCM_GSE159251` | `GSE159251` | Train | SKCM | USA | `4` (`2`) | `15,000` | **Class III/I** | Naive LN/subcutaneous tumor + blood vs blood-only follow-up (`0` post-ICI tumor) | **No** |
| `SKCM_GSE166181_aPD1` | `GSE166181` | Train | SKCM | Italy | `20` (`20`) | `88,000` | **Class I** | `20` melanoma patients sorted peripheral `CD8+` T cells paired at `T0/T1/T2` | **Yes** |
| `MM_GSE117156` | `GSE117156` | Train | MM | Israel | `40` (`0`) | `35,000` | **Class II/III** | Unpaired myeloma patients mixed with `11` healthy hip-replacement bone marrow donors | **No** |
| `MM_GSE161801` | `GSE161801` | Train | MM | Germany | `20` (`18`) | `58,000` | **Class I** | Paired `T1/T2` bone marrow aspirates before/after RRMM therapy | **Yes** |
| `CLL_GSE111014` | `GSE111014` | Train | CLL | Austria | `4` (`4`) | `45,000` | **Class I** | `4` CLL patients paired at Day `0` vs Days `30/120/150/280` of ibrutinib | **Yes** |
| `CLL_GSE125881` | `GSE125881` | Train | CLL/NHL | USA | `4` (`0`) | `42,000` | **Class III** | **Ex vivo anti-CD3/CD28-activated CAR-T Infusion Product (`IP`)** vs Day `12–112` blood | **No** |
| `ALL_GSE153697` | `GSE153697` | Test | ALL | France | `1` (`1`) | `5,000` | **Class I-Single** | `N=1` B-ALL case before vs somatic CD19-negative relapse after CAR-T | **No** |
| `Glioma_GSE141383` | `GSE141383` | Test | GBM | USA | `8` (`1`) | `11,000` | **Class II** | `8` primary GBM resections vs `1` single recurrent specimen (`PW032` M/F discrepancy) | **No** |
| `AML_GSE147989` | `GSE147989` | Test | AML | Switzerland | `2` (`2`) | `5,000` | **Class I** | `2` AML patients (`C8, C10`) sorted `CD34+` blood progenitors at Day `-14` vs `C1D1` | **Yes** (*underpowered $N=2$*) |
| `OV_GSE147082` | `GSE147082` | Test | OV | USA | `6` (`0`) | `10,000` | **Class II** | `2` chemo-naive (`0%` Black, `51.0` yr) vs `4` treated (`50%` Black, `66.3` yr; `100%` unpaired) | **No** |
| `SCC_GSE123813_aPD1` | `GSE123813` | Test | cSCC | USA | `4` (`4`) | `26,016` | **Class I (Leaked)** | `4` cSCC patients (`su010, su011, su013, su014`); **shares GEO series & patient `su010` with Train!** | **Yes** (*deduplicate `su010` $\to N=3$*) |
| `SKCM_GSE120575_aPD1aCTLA4` | `GSE120575` | Test | SKCM | USA | `32` (`11`) | `16,300` | **Class II/I** | `48` biopsies (`21` unpaired + `11` longitudinally paired patients) | **Yes** (*`11` paired subset only*) |
| `MM_GSE143317` | `GSE143317` | Test | MM | Germany | `1` (`1`) | `12,000` | **Class I-Single** | `N=1` RRMM case of homozygous chr16p *TNFRSF17* (`BCMA`) deletion relapse | **No** |
| `MM_GSE164551` | `GSE164551` | Test | MM | USA | `1` (`1`) | `18,000` | **Class I-Single** | `N=1` RRMM case of biallelic `BCMA`-loss relapse across 8 bone marrow timepoints | **No** |
| `CLL_GSE152469` | `GSE152469` | Test | CLL | France | `1` (`1`) | `17,000` | **Class I-Single** | `N=1` CLL patient (`CPT1`) at `M0, M3, M27` ibrutinib escape | **No** |

---

## Supplementary Table S3: 30-Gene `GTEx V10` cis-eQTL & `gnomAD v4` Population Differentiation Panel

Full machine-readable table with `NaN` (`: `) preserved honestly on the 6 untested genes (`IFI44L, IFI6, RSAD2, CCL2, STAT3, IRF7`) archived at `results/table_s3_gtex_gnomad_eqtl_fst_panel.csv` and `results/table_h1_gene_eqtl_fst_errors.csv`, paired with 4-bit `CellGemma` (`M=5`, `N=89`) gene MSEs in `results/cellgemma_4bit_empirical_audit.json`.

<!-- AUTO_TABLE_S3_START -->
| Gene | Functional Group | GTEx WB TPM | EBV-LCL TPM (LCL/WB) | WB eQTLs | Lead eQTL rsID | LOEUF | AF_AFR / AF_EUR | Hudson $F_{\text{ST}}$ | 4-bit CG EUR MSE | 4-bit CG AFR MSE | EquiCalib AFR MSE |
| :--- | :--- | :---: | :---: | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `OAS1` | ISG_Antiviral | `9.07` | `75.4` (`8.3x`) | `23` | `rs10744785` (`WB`) | `0.88` | `0.466` / `0.784` | `0.194` | `6.029` | `6.901` | **`0.116`** |
| `OAS3` | ISG_Antiviral | `1.58` | `71.0` (`45x`) | `132` | `rs4767041` (`WB`) | `1.11` | `0.778` / `0.645` | `0.043` | `3.053` | `3.230` | **`0.175`** |
| `IFI44L` | ISG_Antiviral | `0.68` | `220.1` (`3.2e+02x`) | `0` | N/A | `1.33` | N/A | `NaN` | `4.679` | `5.102` | **`0.242`** |
| `MX1` | ISG_Antiviral | `9.25` | `255.7` (`28x`) | `146` | `rs464138` (`WB`) | `1.22` | `0.193` / `0.409` | `0.105` | `6.816` | `7.438` | **`0.498`** |
| `ISG15` | ISG_Antiviral | `36.62` | `776.5` (`21x`) | `223` | `rs4615788` (`WB`) | `2.57` | `0.741` / `0.959` | `0.170` | `0.235` | `0.361` | **`0.121`** |
| `IFITM1` | ISG_Antiviral | `874.99` | `706.6` (`0.81x`) | `55` | `rs6598043` (`WB`) | `1.18` | `0.172` / `0.690` | `0.430` | `5.271` | `6.155` | **`0.041`** |
| `IFI6` | ISG_Antiviral | `55.55` | `402.4` (`7.2x`) | `0` | N/A | `1.33` | N/A | `NaN` | `7.326` | `7.974` | **`0.112`** |
| `RSAD2` | ISG_Antiviral | `1.53` | `8.8` (`5.8x`) | `0` | N/A | `1.32` | N/A | `NaN` | `6.325` | `7.097` | **`0.449`** |
| `IFIT3` | ISG_Antiviral | `8.03` | `92.8` (`12x`) | `49` | `rs142124413` (`WB`) | `2.60` | `0.041` / `0.014` | `0.013` | `7.119` | `8.873` | **`0.209`** |
| `IFI44` | ISG_Antiviral | `4.19` | `236.5` (`56x`) | `8` | `rs1057920` (`WB`) | `1.21` | `0.539` / `0.604` | `0.009` | `5.903` | `6.914` | **`0.539`** |
| `LY6E` | ISG_Antiviral | `50.00` | `330.5` (`6.6x`) | `25` | `rs10283236` (`WB`) | `1.18` | `0.592` / `0.905` | `0.229` | `0.969` | `1.217` | **`0.382`** |
| `CXCL10` | ISG_Chemokine | `0.27` | `9.7` (`35x`) | `0` | `rs10518143` (`LCL`) | `1.09` | `0.111` / `0.242` | `0.057` | `11.678` | `13.527` | **`1.478`** |
| `APOL1` | Ancestry_Innate | `10.47` | `58.6` (`5.6x`) | `74` | `rs136150` (`WB`) | `1.71` | `0.888` / `0.786` | `0.037` | `1.414` | `1.442` | **`0.155`** |
| `BST2` | ISG_Antiviral | `110.78` | `715.2` (`6.5x`) | `0` | `rs7257715` (`LCL`) | `0.91` | `0.903` / `0.981` | `0.054` | `0.601` | `0.853` | **`0.125`** |
| `TLR7` | SexDimorphic_Sensor | `1.02` | `43.2` (`43x`) | `40` | `rs2897827` (`WB`) | `0.51` | `0.089` / `0.063` | `0.005` | `0.051` | `0.029` | **`0.024`** |
| `IL6` | Cytokine_Inflammatory | `0.17` | `0.2` (`1.4x`) | `0` | `rs6979397` (`LCL`) | `0.58` | `0.319` / `0.745` | `0.308` | `0.085` | `0.079` | **`0.029`** |
| `TNF` | Cytokine_Inflammatory | `5.18` | `138.1` (`27x`) | `18` | `rs3135042` (`WB`) | `0.60` | `0.736` / `0.601` | `0.040` | `0.004` | `0.001` | **`0.001`** |
| `IL1B` | Cytokine_Inflammatory | `29.49` | `2.4` (`0.082x`) | `0` | `rs369167965` (`LCL`) | `0.70` | `0.399` / `0.642` | `0.112` | `0.442` | `0.591` | **`0.382`** |
| `CCL2` | Cytokine_Inflammatory | `0.23` | `0.2` (`1.1x`) | `0` | N/A | `0.94` | N/A | `NaN` | `1.719` | `1.778` | **`0.118`** |
| `SOCS3` | Signaling_Core | `150.79` | `11.5` (`0.076x`) | `10` | `rs8080234` (`WB`) | `0.90` | `0.520` / `0.719` | `0.081` | `0.037` | `0.036` | **`0.023`** |
| `STAT1` | Signaling_Core | `25.04` | `374.6` (`15x`) | `0` | `rs3771311` (`LCL`) | `0.30` | `0.130` / `0.099` | `0.005` | `0.781` | `0.777` | **`0.279`** |
| `STAT3` | Signaling_Core | `101.59` | `102.4` (`1x`) | `0` | N/A | `0.12` | N/A | `NaN` | `0.173` | `0.290` | **`0.172`** |
| `IRF1` | Signaling_Core | `82.41` | `34.5` (`0.42x`) | `0` | `rs2549003` (`LCL`) | `0.47` | `0.466` / `0.667` | `0.079` | `0.916` | `1.046` | **`0.212`** |
| `IRF7` | Signaling_Core | `98.42` | `213.3` (`2.2x`) | `0` | N/A | `1.60` | N/A | `NaN` | `1.430` | `1.457` | **`0.377`** |
| `JAK1` | Signaling_Core | `40.42` | `30.0` (`0.74x`) | `145` | `rs6696692` (`WB`) | `0.18` | `0.538` / `0.761` | `0.103` | `0.088` | `0.055` | **`0.042`** |
| `NFKBIA` | Signaling_Core | `156.48` | `312.4` (`2x`) | `0` | `rs712311` (`LCL`) | `0.47` | `0.222` / `0.590` | `0.247` | `0.085` | `0.303` | **`0.336`** |
| `GNLY` | Clinical_Cytolytic | `193.20` | `0.5` (`0.0026x`) | `225` | `rs12151621` (`WB`) | `1.25` | `0.525` / `0.222` | `0.178` | `0.079` | `0.428` | **`0.477`** |
| `HLA-C` | Clinical_MHC | `5508.55` | `2090.4` (`0.38x`) | `5793` | `rs2245731` (`WB`) | `0.63` | `0.403` / `0.417` | `0.000` | `0.229` | `0.599` | **`0.543`** |
| `B2M` | Housekeeping_MHC | `4508.50` | `5849.2` (`1.3x`) | `37` | `rs4780` (`WB`) | `0.53` | `0.238` / `0.053` | `0.128` | `0.071` | `0.924` | **`1.038`** |
| `GAPDH` | Housekeeping_Glycolytic | `2789.47` | `8886.8` (`3.2x`) | `1` | `rs2234649` (`WB`) | `0.66` | `0.117` / `0.007` | `0.098` | `0.085` | `0.515` | **`0.441`** |
<!-- AUTO_TABLE_S3_END -->

---

## Supplementary Table S4: Direct Donor & SuperSeries Leakage in `GSE123813` (`BCC` Train $\to$ `SCC` Test)

From `results/empirical_benchmark_summary.json` (`H2_H3_clinical.gse123813_leakage`) and `data/processed/gse123813_scc_meta.json`:

| Held-Out Test Cohort | Patient ID | Molecular Sex | Present in Training Cohort BCC_GSE123813_aPD1? | Pre-anti-PD-1 Cells (SCC) | Post-anti-PD-1 Cells (SCC) | Correlation with BCC su010 Shift (Top-100 / GW) | Correlation with Shipped TISCH2 Prior (Top-100) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `SCC_GSE123813_aPD1` | **`su010`** | Male | **YES (`su010` BCC = `636` Train cells; `40.3%` of all `SCC` / `56.5%` post-Rx `SCC` cells!)** | `3,980` | `6,495` | `+0.0195` (`+0.0098`) | `+0.1262` |
| `SCC_GSE123813_aPD1` | `su011` | Male | No (same Stanford center/10x protocol) | `3,246` | `4,306` | `-0.1106` (`-0.0462`) | `-0.3230` |
| `SCC_GSE123813_aPD1` | `su013` | Male | No (same Stanford center/10x protocol) | `4,488` | `69` | `-0.4724` (`-0.0993`) | `+0.1502` |
| `SCC_GSE123813_aPD1` | `su014` | Male | No (same Stanford center/10x protocol) | `2,808` | `624` | `+0.2509` (`-0.0031`) | `-0.0052` |

Notice that leaked patient `su010` (`10,475` cells) accounts for **`40.3%` (`10,475 / 26,016`) of all `SCC_GSE123813` cells** and **`56.5%` (`6,495 / 11,494`) of all post-therapy `SCC` cells**, leaving `N = 3` clean longitudinal cSCC patients (`su011, su013, su014`) and `N = 10` clean BCC patients (`BCC_GSE123813`, where `su010` contributed `636` of `53,030` cells).

---

## Supplementary Table S5: Full `N = 198`-Condition $\times$ `M = 5` Rollout (`990` Generations) 4-Bit `google/cellgemma-e4b` Audit

Full per-condition CSV (`198` rows including both `Top-100 DEG` and `Genome-Wide 19,722-gene` `Pearson Δ`, `DEG20 R²`, `RMSE`, sign error, calibration slope, and $W_1$) archived at `results/table_h3_cellgemma_4bit_audit.csv`, with all raw `+GENE`/`-GENE` rollouts in `results/cellgemma_4bit_m5_generations.json`.

<!-- AUTO_TABLE_S5_START -->
### S5.1 Stratum-Level 4-Bit `CellGemma` (`M=5`, 95% Patient-Clustered Bootstrap CI) Across All 17 Experimental Strata (`N = 198`)

| Stratum (*n* conds, *N* pts) | MeanShift Top-100 (GW) | 4-bit CG Top-100 (GW) | EquiCalib Top-100 (GW) | 4-bit CG RMSE | EquiCalib RMSE | W1 (k=20) (CC / CG / EquiCalib) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `Female_B_cells` (`n=8`, `N=8`) | `+0.770` (`+0.576`) | `+0.717` (`+0.509`) | **`+0.957`** (`+0.824`) | `0.753` | **`0.194`** | N/A |
| `Female_CD14+_Monocytes` (`n=8`, `N=8`) | `+0.588` (`+0.579`) | `+0.648` (`+0.563`) | **`+0.987`** (`+0.965`) | `1.157` | **`0.185`** | N/A |
| `Female_CD4_T_cells` (`n=8`, `N=8`) | `+0.846` (`+0.648`) | `+0.794` (`+0.551`) | **`+0.980`** (`+0.893`) | `0.573` | **`0.116`** | N/A |
| `Female_CD8_T_cells` (`n=8`, `N=8`) | `+0.833` (`+0.493`) | `+0.789` (`+0.438`) | **`+0.943`** (`+0.663`) | `0.596` | **`0.211`** | N/A |
| `Female_Dendritic_cells` (`n=6`, `N=6`) | `+0.708` (`+0.564`) | `+0.700` (`+0.542`) | **`+0.963`** (`+0.848`) | `0.966` | **`0.231`** | N/A |
| `Female_FCGR3A+_Monocytes` (`n=8`, `N=8`) | `+0.618` (`+0.558`) | `+0.651` (`+0.524`) | **`+0.975`** (`+0.896`) | `0.978` | **`0.202`** | N/A |
| `Female_Megakaryocytes` (`n=3`, `N=3`) | `+0.611` (`+0.371`) | `+0.615` (`+0.356`) | **`+0.747`** (`+0.421`) | `0.641` | **`0.628`** | N/A |
| `Female_NK_cells` (`n=8`, `N=8`) | `+0.832` (`+0.540`) | `+0.776` (`+0.474`) | **`+0.951`** (`+0.739`) | `0.671` | **`0.208`** | N/A |
| `InfusionProduct_Artifact_Class_III` (`n=6`, `N=4`) | `+0.865` (`+0.632`) | `+0.884` (`+0.664`) | **`+0.884`** (`+0.664`) | `0.930` | **`0.930`** | `35.15` / `25.51` / **`25.51`** |
| `Leaked_Patient_su010` (`n=1`, `N=1`) | `+0.132` (`-0.003`) | `+0.236` (`+0.046`) | **`-0.568`** (`-0.283`) | `0.653` | **`0.738`** | `18.99` / `18.68` / **`19.97`** |
| `PBMC_AFR` (`n=45`, `N=45`) | `+0.950` (`+0.715`) | `+0.501` (`+0.235`) | **`+0.951`** (`+0.741`) | `1.613` | **`0.341`** | N/A |
| `PBMC_EUR` (`n=44`, `N=44`) | `+0.932` (`+0.661`) | `+0.526` (`+0.245`) | **`+0.936`** (`+0.694`) | `1.478` | **`0.384`** | N/A |
| `Paired_Longitudinal_Class_I_CLL` (`n=8`, `N=4`) | `+0.171` (`+0.142`) | `+0.370` (`+0.198`) | **`+0.445`** (`+0.202`) | `1.176` | **`1.150`** | `20.62` / `20.78` / **`20.91`** |
| `Paired_Longitudinal_Class_I_SCC` (`n=3`, `N=3`) | `-0.059` (`-0.044`) | `-0.015` (`-0.030`) | **`-0.114`** (`-0.078`) | `0.643` | **`0.659`** | `12.43` / `12.81` / **`12.75`** |
| `Paired_Longitudinal_Class_I_SKCM` (`n=18`, `N=11`) | `+0.004` (`-0.005`) | `+0.054` (`+0.009`) | **`+0.320`** (`+0.113`) | `0.704` | **`0.684`** | `15.11` / `15.13` / **`14.90`** |
| `Unpaired_CrossPatient_Class_II_SKCM` (`n=12`, `N=8`) | `-0.094` (`-0.044`) | `-0.074` (`-0.038`) | **`-0.304`** (`-0.104`) | `0.723` | **`0.746`** | `14.11` / `14.43` / **`14.67`** |
| `Unpaired_RaceAgeConfounded_Class_II_OV` (`n=4`, `N=4`) | `+0.061` (`+0.067`) | `+0.205` (`+0.093`) | **`+0.241`** (`+0.038`) | `1.591` | **`1.558`** | `25.75` / `25.48` / **`25.75`** |

### S5.2 Complete Sample-Level Clinical Biopsy Audit (`n = 52` TISCH2 Conditions, `M = 5` Rollouts Each)

| Panel | Stratum | Sample ID | Sex | MeanShift r100 | CG r100 (GW) | EquiCalib r100 (GW) | CG RMSE | EquiCalib RMSE | Sign Err (CG→Eq) | W1 (k=20) (CC/CG/Eq) |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `SKCM_GSE120575` | `Paired_Longitudinal_Class_I_SKCM` | `P1_Post_P1` | M | `+0.147` | `+0.206` (`-0.043`) | **`+0.293`** (`+0.218`) | `0.566` | **`0.562`** | `33%`->`30%` | `15.22` / `15.16` / **`14.73`** |
| `SKCM_GSE120575` | `Paired_Longitudinal_Class_I_SKCM` | `P1_Post_P1_2` | M | `+0.263` | `+0.405` (`+0.009`) | **`+0.545`** (`+0.319`) | `0.697` | **`0.708`** | `21%`->`11%` | `20.23` / `18.63` / **`19.17`** |
| `SKCM_GSE120575` | `Paired_Longitudinal_Class_I_SKCM` | `P12_Post_P12` | M | `+0.202` | `+0.304` (`+0.088`) | **`+0.748`** (`+0.333`) | `0.673` | **`0.634`** | `25%`->`10%` | `13.84` / `14.06` / **`13.31`** |
| `SKCM_GSE120575` | `Paired_Longitudinal_Class_I_SKCM` | `P15_Post_P15` | M | `-0.229` | `-0.229` (`-0.012`) | **`+0.032`** (`+0.074`) | `0.277` | **`0.260`** | `66%`->`52%` | `3.79` / `3.84` / **`4.04`** |
| `SKCM_GSE120575` | `Paired_Longitudinal_Class_I_SKCM` | `P2_Post_P2` | M | `-0.338` | `-0.365` (`+0.024`) | **`+0.591`** (`+0.200`) | `0.553` | **`0.467`** | `52%`->`25%` | `11.82` / `12.75` / **`11.69`** |
| `SKCM_GSE120575` | `Paired_Longitudinal_Class_I_SKCM` | `P2_Post_P2_T_enriched` | M | `-0.148` | `-0.083` (`+0.040`) | **`+0.258`** (`+0.079`) | `0.824` | **`0.798`** | `47%`->`37%` | `18.06` / `18.16` / **`17.91`** |
| `SKCM_GSE120575` | `Paired_Longitudinal_Class_I_SKCM` | `P20_Post_P20` | F | `+0.048` | `+0.034` (`+0.062`) | **`+0.487`** (`-0.004`) | `0.590` | **`0.568`** | `57%`->`54%` | `14.59` / `14.68` / **`14.51`** |
| `SKCM_GSE120575` | `Paired_Longitudinal_Class_I_SKCM` | `P28_Post_P28` | F | `-0.016` | `+0.011` (`-0.059`) | **`-0.695`** (`-0.234`) | `1.391` | **`1.435`** | `59%`->`92%` | `30.34` / `30.04` / **`31.00`** |
| `SKCM_GSE120575` | `Paired_Longitudinal_Class_I_SKCM` | `P28_Post_P28_2` | F | `+0.047` | `+0.250` (`-0.048`) | **`-0.012`** (`-0.086`) | `0.672` | **`0.717`** | `60%`->`85%` | `8.76` / `8.83` / **`8.71`** |
| `SKCM_GSE120575` | `Paired_Longitudinal_Class_I_SKCM` | `P3_Post_P3` | F | `-0.225` | `-0.194` (`-0.064`) | **`+0.404`** (`+0.170`) | `0.505` | **`0.457`** | `54%`->`34%` | `8.01` / `8.53` / **`8.00`** |
| `SKCM_GSE120575` | `Paired_Longitudinal_Class_I_SKCM` | `P3_Post_P3_2` | F | `-0.278` | `-0.301` (`-0.074`) | **`-0.014`** (`-0.085`) | `0.604` | **`0.555`** | `64%`->`58%` | `14.18` / `14.78` / **`14.43`** |
| `SKCM_GSE120575` | `Paired_Longitudinal_Class_I_SKCM` | `P4_Post_P4` | M | `-0.035` | `+0.045` (`+0.045`) | **`+0.196`** (`-0.079`) | `1.022` | **`1.008`** | `47%`->`45%` | `22.42` / `22.26` / **`22.38`** |
| `SKCM_GSE120575` | `Paired_Longitudinal_Class_I_SKCM` | `P4_Post_P4_T_enriched` | M | `+0.092` | `+0.120` (`+0.030`) | **`+0.481`** (`+0.088`) | `0.881` | **`0.837`** | `42%`->`13%` | `15.25` / `15.03` / **`14.65`** |
| `SKCM_GSE120575` | `Paired_Longitudinal_Class_I_SKCM` | `P6_Post_P6` | F | `+0.299` | `+0.315` (`+0.043`) | **`+0.202`** (`+0.257`) | `0.548` | **`0.562`** | `37%`->`50%` | `11.59` / `11.64` / **`11.77`** |
| `SKCM_GSE120575` | `Paired_Longitudinal_Class_I_SKCM` | `P6_Post_P6_T_enriched` | F | `+0.578` | `+0.569` (`+0.039`) | **`+0.453`** (`+0.350`) | `0.903` | **`0.919`** | `28%`->`27%` | `19.88` / `18.75` / **`19.16`** |
| `SKCM_GSE120575` | `Paired_Longitudinal_Class_I_SKCM` | `P7_Post_P7` | M | `-0.028` | `+0.116` (`+0.057`) | **`+0.203`** (`+0.078`) | `0.697` | **`0.684`** | `48%`->`40%` | `15.11` / `15.24` / **`14.56`** |
| `SKCM_GSE120575` | `Paired_Longitudinal_Class_I_SKCM` | `P8_Post_P8` | M | `-0.273` | `-0.241` (`-0.059`) | **`+0.611`** (`+0.048`) | `0.879` | **`0.827`** | `60%`->`43%` | `20.71` / `21.40` / **`20.52`** |
| `SKCM_GSE120575` | `Paired_Longitudinal_Class_I_SKCM` | `P8_Post_P8_T_enriched` | M | `-0.019` | `+0.001` (`-0.081`) | **`+0.780`** (`+0.288`) | `0.964` | **`0.912`** | `47%`->`13%` | `21.30` / `21.25` / **`20.75`** |
| `CLL_GSE111014` | `Paired_Longitudinal_Class_I_CLL` | `CLL1_d120` | F | `+0.167` | `+0.318` (`+0.178`) | **`+0.736`** (`+0.405`) | `1.116` | **`0.986`** | `40%`->`20%` | `16.70` / `17.66` / **`19.07`** |
| `CLL_GSE111014` | `Paired_Longitudinal_Class_I_CLL` | `CLL5_d150` | F | `+0.187` | `+0.364` (`+0.125`) | **`+0.185`** (`-0.017`) | `1.603` | **`1.641`** | `34%`->`38%` | `32.27` / `31.81` / **`31.85`** |
| `CLL_GSE111014` | `Paired_Longitudinal_Class_I_CLL` | `CLL5_d30` | F | `+0.247` | `+0.481` (`+0.201`) | **`+0.362`** (`+0.063`) | `1.047` | **`1.080`** | `24%`->`34%` | `19.29` / `20.01` / **`19.54`** |
| `CLL_GSE111014` | `Paired_Longitudinal_Class_I_CLL` | `CLL6_d120` | M | `+0.072` | `+0.301` (`+0.197`) | **`-0.058`** (`-0.236`) | `1.186` | **`1.313`** | `29%`->`58%` | `20.61` / `19.98` / **`20.23`** |
| `CLL_GSE111014` | `Paired_Longitudinal_Class_I_CLL` | `CLL6_d280` | M | `+0.258` | `+0.461` (`+0.246`) | **`-0.079`** (`-0.079`) | `1.097` | **`1.220`** | `30%`->`52%` | `19.37` / `18.54` / **`19.38`** |
| `CLL_GSE111014` | `Paired_Longitudinal_Class_I_CLL` | `CLL6_d30` | M | `+0.033` | `+0.472` (`+0.153`) | **`+0.057`** (`-0.232`) | `1.265` | **`1.364`** | `33%`->`60%` | `21.98` / `20.81` / **`19.43`** |
| `CLL_GSE111014` | `Paired_Longitudinal_Class_I_CLL` | `CLL8_d120` | M | `+0.239` | `+0.303` (`+0.211`) | **`+0.815`** (`+0.519`) | `1.159` | **`1.034`** | `30%`->`8%` | `20.98` / `22.04` / **`21.35`** |
| `CLL_GSE111014` | `Paired_Longitudinal_Class_I_CLL` | `CLL8_d30` | M | `+0.122` | `+0.351` (`+0.291`) | **`+0.776`** (`+0.603`) | `1.001` | **`0.875`** | `34%`->`13%` | `17.68` / `17.51` / **`17.07`** |
| `SCC_GSE123813` | `Leaked_Patient_su010` | `SCC_su010` | M | `+0.132` | `+0.236` (`+0.046`) | **`-0.568`** (`-0.283`) | `0.653` | **`0.738`** | `43%`->`73%` | `18.99` / `18.68` / **`19.97`** |
| `SCC_GSE123813` | `Paired_Longitudinal_Class_I_SCC` | `SCC_su011` | M | `-0.323` | `-0.305` (`-0.151`) | **`+0.045`** (`+0.006`) | `0.560` | **`0.522`** | `53%`->`49%` | `7.96` / `8.56` / **`7.99`** |
| `SCC_GSE123813` | `Paired_Longitudinal_Class_I_SCC` | `SCC_su013` | M | `+0.150` | `+0.167` (`+0.117`) | **`-0.054`** (`-0.119`) | `0.891` | **`0.918`** | `40%`->`50%` | `21.25` / `20.93` / **`21.64`** |
| `SCC_GSE123813` | `Paired_Longitudinal_Class_I_SCC` | `SCC_su014` | M | `-0.005` | `+0.093` (`-0.056`) | **`-0.333`** (`-0.122`) | `0.477` | **`0.538`** | `42%`->`60%` | `8.07` / `8.93` / **`8.63`** |
| `SKCM_GSE120575` | `Unpaired_CrossPatient_Class_II_SKCM` | `P10_Post_P10` | F | `+0.031` | `+0.047` (`-0.078`) | **`-0.356`** (`-0.082`) | `0.575` | **`0.628`** | `52%`->`64%` | `10.85` / `11.22` / **`11.29`** |
| `SKCM_GSE120575` | `Unpaired_CrossPatient_Class_II_SKCM` | `P10_Post_P10_T_enriched` | F | `+0.347` | `+0.350` (`+0.023`) | **`-0.659`** (`-0.283`) | `0.713` | **`0.848`** | `34%`->`84%` | `18.94` / `19.05` / **`19.42`** |
| `SKCM_GSE120575` | `Unpaired_CrossPatient_Class_II_SKCM` | `P21_Post_P21` | F | `-0.243` | `-0.211` (`-0.058`) | **`+0.457`** (`+0.203`) | `0.684` | **`0.613`** | `71%`->`26%` | `11.44` / `11.80` / **`11.95`** |
| `SKCM_GSE120575` | `Unpaired_CrossPatient_Class_II_SKCM` | `P13_Post_P13` | M | `+0.230` | `+0.230` (`+0.052`) | **`+0.066`** (`+0.036`) | `0.579` | **`0.571`** | `43%`->`35%` | `14.08` / `13.93` / **`14.71`** |
| `SKCM_GSE120575` | `Unpaired_CrossPatient_Class_II_SKCM` | `P13_Post_P13_T_enriched` | M | `+0.378` | `+0.365` (`+0.058`) | **`-0.709`** (`-0.328`) | `0.726` | **`0.885`** | `26%`->`89%` | `19.26` / `18.96` / **`19.66`** |
| `SKCM_GSE120575` | `Unpaired_CrossPatient_Class_II_SKCM` | `P16_Post_P16` | M | `+0.159` | `+0.153` (`-0.004`) | **`-0.296`** (`-0.068`) | `0.508` | **`0.542`** | `48%`->`59%` | `11.63` / `11.85` / **`12.15`** |
| `SKCM_GSE120575` | `Unpaired_CrossPatient_Class_II_SKCM` | `P11_Post_P11` | F | `-0.067` | `-0.014` (`-0.019`) | **`-0.030`** (`-0.047`) | `0.578` | **`0.568`** | `59%`->`61%` | `9.53` / `9.64` / **`9.87`** |
| `SKCM_GSE120575` | `Unpaired_CrossPatient_Class_II_SKCM` | `P17_Post_P17` | F | `-0.183` | `-0.171` (`+0.061`) | **`-0.148`** (`-0.092`) | `0.692` | **`0.690`** | `60%`->`54%` | `13.34` / `13.68` / **`13.98`** |
| `SKCM_GSE120575` | `Unpaired_CrossPatient_Class_II_SKCM` | `P17_Post_P17_myeloid_enriched` | F | `-0.251` | `-0.263` (`-0.067`) | **`-0.594`** (`-0.218`) | `1.407` | **`1.430`** | `65%`->`77%` | `30.05` / `31.23` / **`31.05`** |
| `SKCM_GSE120575` | `Unpaired_CrossPatient_Class_II_SKCM` | `P14_Post_P14` | M | `-0.454` | `-0.394` (`-0.174`) | **`-0.677`** (`-0.134`) | `0.769` | **`0.779`** | `67%`->`77%` | `10.59` / `10.96` / **`11.19`** |
| `SKCM_GSE120575` | `Unpaired_CrossPatient_Class_II_SKCM` | `P19_Post_P19` | M | `-0.544` | `-0.536` (`-0.079`) | **`-0.720`** (`-0.329`) | `0.657` | **`0.699`** | `76%`->`83%` | `10.91` / `11.40` / **`11.64`** |
| `SKCM_GSE120575` | `Unpaired_CrossPatient_Class_II_SKCM` | `P19_Post_P19_myeloid_enriched` | M | `-0.305` | `-0.275` (`-0.066`) | **`-0.658`** (`-0.274`) | `1.140` | **`1.180`** | `61%`->`83%` | `22.05` / `22.83` / **`22.64`** |
| `OV_GSE147082` | `Unpaired_RaceAgeConfounded_Class_II_OV` | `PT-5150` | F | `+0.212` | `+0.528` (`+0.257`) | **`+0.128`** (`+0.015`) | `1.746` | **`1.785`** | `35%`->`40%` | `30.72` / `30.30` / **`29.69`** |
| `OV_GSE147082` | `Unpaired_RaceAgeConfounded_Class_II_OV` | `PT-6885` | F | `-0.083` | `-0.083` (`-0.096`) | **`+0.256`** (`-0.000`) | `1.079` | **`1.013`** | `57%`->`36%` | `11.69` / `11.63` / **`13.28`** |
| `OV_GSE147082` | `Unpaired_RaceAgeConfounded_Class_II_OV` | `PT-4806` | F | `+0.193` | `+0.448` (`+0.259`) | **`+0.462`** (`+0.118`) | `1.941` | **`1.846`** | `49%`->`34%` | `43.29` / `42.66` / **`40.76`** |
| `OV_GSE147082` | `Unpaired_RaceAgeConfounded_Class_II_OV` | `PT-2834` | F | `-0.076` | `-0.071` (`-0.046`) | **`+0.117`** (`+0.018`) | `1.599` | **`1.585`** | `53%`->`37%` | `17.32` / `17.36` / **`19.25`** |
| `CLL_GSE125881` | `InfusionProduct_Artifact_Class_III` | `CLL-1_d112` | M | `+0.795` | `+0.780` (`+0.630`) | **`+0.780`** (`+0.630`) | `1.205` | **`1.205`** | `1%`->`1%` | `45.45` / `35.74` / **`35.74`** |
| `CLL_GSE125881` | `InfusionProduct_Artifact_Class_III` | `CLL-2_d12` | F | `+0.915` | `+0.918` (`+0.673`) | **`+0.918`** (`+0.673`) | `0.805` | **`0.805`** | `0%`->`0%` | `34.71` / `24.94` / **`24.94`** |
| `CLL_GSE125881` | `InfusionProduct_Artifact_Class_III` | `NHL-6_d102` | M | `+0.804` | `+0.816` (`+0.634`) | **`+0.816`** (`+0.634`) | `1.078` | **`1.078`** | `4%`->`4%` | `33.41` / `25.01` / **`25.01`** |
| `CLL_GSE125881` | `InfusionProduct_Artifact_Class_III` | `NHL-7_d12` | F | `+0.854` | `+0.916` (`+0.637`) | **`+0.916`** (`+0.637`) | `0.842` | **`0.842`** | `2%`->`2%` | `35.67` / `25.15` / **`25.15`** |
| `CLL_GSE125881` | `InfusionProduct_Artifact_Class_III` | `CLL-1_d21` | M | `+0.926` | `+0.946` (`+0.757`) | **`+0.946`** (`+0.757`) | `0.878` | **`0.878`** | `0%`->`0%` | `33.85` / `23.09` / **`23.09`** |
| `CLL_GSE125881` | `InfusionProduct_Artifact_Class_III` | `CLL-1_d38` | M | `+0.932` | `+0.933` (`+0.746`) | **`+0.933`** (`+0.746`) | `0.903` | **`0.903`** | `0%`->`0%` | `31.18` / `22.02` / **`22.02`** |
<!-- AUTO_TABLE_S5_END -->

---

## Supplementary Table S6: Completed `TRIPOD+AI` & `STROBE-Equity` Reporting Checklist

| Item | Guideline | Reporting Requirement | Manuscript / Repository Location |
| :--- | :--- | :--- | :--- |
| **1** | TRIPOD+AI 1 / STROBE 1 | Identify study as an external validation, fairness, and study-design audit of an AI prediction model | Title, Abstract, Section 1 (`manuscript/main.md`) |
| **2** | TRIPOD+AI 5a–5c | Specify all data sources, clinical settings, and inclusion/exclusion criteria | 3-tier stage-2 cell-line census (`results/table_s1_235_cell_line_census.csv`, `cell_line_census_summary.json`), `20` `TISCH2` GEO cohorts (`results/table_s2_tisch2_20_cohort_audit.csv`), `GSE162632` ($N=89$), `GSE96583` ($N=57$) |
| **3** | TRIPOD+AI 6 / Health Equity | Report participant genetic ancestry, sex, and age; quantify missingness explicitly | `95.1%–98.2%` discrete & continuous SNP ancestry across Tier A/B/C (`Tahoe-100M`: `82.99% EUR, 9.75% EAS, 3.86% AFR, 0.66% AMR, 0.95% SAS, 1.78% Unannotated`) vs `95.0%` (`19/20`) missingness in `TISCH2`; molecular `XIST`/`chrY` sex recovery (`Supplementary Note 2`) |
| **4** | STROBE 7 / Confounding | Define outcomes, predictors, and study-design confounders | Three-class `TISCH2` Control Taxonomy (`Class I–III`: `74.8%` Train / `66.1%` total Class III surrogates), `+GNLY/+IGLC1` vs `-GAPDH/-ENO1` dipole, disjoint Class II controls (`HalfA/B`, `PT-3232/3401`), and `GSE123813` `su010` leakage (`40.3%` total / `56.5%` post-Rx SCC; `Supplementary Table S4`) |
| **5** | TRIPOD+AI 9 / ML Hygiene | Enforce strict train/calibration/test isolation prior to DEG selection and regression fitting | True independent donor-level evaluation (`N=89`: `45 AFR, 44 EUR`) over cross-fitted out-of-fold predictions (`60` splits, `seed=20261202`), disjoint `HalfA/B` & `PT-3232/3401` control arms, and LOPO `mj["patient"] != cur_patient` |
| **6** | TRIPOD+AI 12a–12c | Report calibration (slope), magnitude (`Top-100` & `GW 19,722` `Pearson Δ`, `DEG R²`, `RMSE`, sign error), and distributional ($W_1$) metrics with uncertainty | `1,000x` patient/donor-clustered bootstrap 95% CIs, two-sided Mann–Whitney $U$ / paired Wilcoxon $p$-values (`Table 2`, `results/table_h1_randolph_ancestry_calibration.csv`, `results/table_h2_clinical_confounding_decomposition.csv`) |
| **7** | TRIPOD+AI 18 / Fairness Subgroup | Disaggregate performance across ancestry, sex, immune lineage, evolutionary constraint (`LOEUF`), and cis-eQTL $F_{\text{ST}}$ | Quantified honestly across `GTEx V10` (`n=24` tested, `6` `NaN`) and `gnomAD v4` (`Supplementary Table S3`, `Figures 3–5`) |
| **8** | TRIPOD+AI 22 / Open Science | Provide full reproducible scripts, de-confounded benchmark manifests (`ClinPerturb-Clean`), and 4-bit LLM generations | All code in `src/`, manifests in `results/clinperturb_clean_manifest.json`, and `M=5` 4-bit LLM generations in `results/cellgemma_4bit_m5_generations.json` |
