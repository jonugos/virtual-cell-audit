# Table 2: TRIPOD+AI Donor-Level Generalization, Disjoint-Control Clinical Decomposition, and 198-Condition x M=5 4-Bit CellGemma Audit

## Part A: Independent Donor-Level (`N=89`: `45 AFR` vs `44 EUR`) Calibration Benchmark (`GSE162632` H1N1) & `GSE96583` (`N=57` Female `IFNB1`)

| Cohort & Stratum | Regime / Estimator | Top-100 DEG RMSE (95% CI) | EUR vs AFR MWU *p* | Calib. Slope | Top-100 `Pearson Δ` (GW `19,722` `Pearson Δ`) |
| :--- | :--- | :---: | :---: | :---: | :---: |
| `GSE162632` EUR (`n=44`) | `ParseGlobalPrior_Raw` (Unscaled) | `1.5195` `[1.4044, 1.6206]` | Reference | `6.194` | `0.5176` (`0.2608`) |
| `GSE162632` AFR (`n=45`) | `ParseGlobalPrior_Raw` (Unscaled) | `1.6597` `[1.6039, 1.7198]` | `0.105` (*ns*) | `6.551` | `0.4998` (`0.2567`) |
| `GSE162632` EUR (`n=44`) / AFR (`n=45`) | `ParseGlobalPrior_Scaled` | `0.9081` vs `0.9387` | `0.679` (*ns*) | `0.472` / `0.498` | `0.4877` (`0.2609`) |
| `GSE162632` AFR (`n=45`) | `EuroRef_MeanShift` | `0.3510` `[0.2841, 0.4561]` | `0.400` (*ns*) | `1.081` | `0.9501` (`0.7150`) |
| `GSE162632` AFR (`n=45`) | `DonorTone_Ridge_K0` | `0.3455` `[0.2748, 0.4528]` | `0.284` (*ns*) | `1.074` | **`0.9523`** (`0.7473`) |
| `GSE162632` AFR (`n=45`) | `CohortEB_NoEQTL_K8` | `0.3424` `[0.2712, 0.4507]` | `0.180` (*ns*) | `1.050` | `0.9509` (`0.7416`) |
| `GSE162632` AFR (`n=45`) | **`EquiCalib_GTExEQTL_K8`** | `0.3423` `[0.2711, 0.4506]` | `0.0462` *(vs NoEQTL)* | `1.049` | `0.9509` (`0.7416`) |
| `GSE162632` AFR (`n=45`) | **`EquiCalib_GTExEQTL_K16`** | **`0.3352`** `[0.2637, 0.4449]` | `0.0173` *(vs MeanShift)* | **`1.040`** | `0.9518` (**`0.7481`**) |
| `GSE96583` Female `IFNB1` (`N=57`) | `Dong` $\to$ `GlobalMS` $\to$ `CellType_LODO_MS` $\to$ `EquiCalib` | N/A | `9.73e-10` *(vs GlobMS)* | N/A | `0.7365` $\to$ `0.8854` $\to$ **`0.9522`** / `0.9486` (`GW 0.8053`) |

## Part B: Resolution of the `TISCH2` Single-Cell 1-Wasserstein Paradox (`N=66` Disjoint-Control Clinical Conditions)

| Clinical Control Design Class | Cohorts (`n` conditions / `N` patients) | Observed Top-20 $\|\Delta\|_2$ | `W1(k=20)` Control Cell (`CC`) | `W1(k=20)` Confounded `tisch` Prior (`Rel. W1`) | `W1(k=20)` `ClinPerturb-Clean + EquiCalib` (`Rel. W1`) | Top-100 `Pearson Δ` (`tisch` $\to$ `EquiCalib`) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Class III: Ex Vivo IP Artifact** | `CLL_GSE125881` (`n=12`, `4` pts) | `8.05` | `33.707` | `27.127` (`0.804x`) | **`22.355`** (`0.659x`) | `+0.876` $\to$ **`+0.935`** |
| **Class I: Paired Longitudinal** | `SKCM_120575` + `CLL_111014` + `SCC` clean (`n=29`, `18` pts) | `5.40` | `16.941` | **`17.226`** (`1.023x`, `0.0044`) | **`16.878`** (`1.000x`) | `+0.043` $\to$ **`+0.253`** |
| **Class II: Disjoint Unpaired** | `SKCM_120575` `HalfA/B` (`n=20`, `13` pts) | `4.16` | `14.493` | **`14.782`** (`1.024x`, `0.0014`) | `15.090` (`1.043x`) | `-0.014` $\to$ `-0.364` |
| **Class II: Disjoint OV Race/Age** | `OV_GSE147082` `PT-3232/3401` (`n=4`, `4` pts) | `10.36` | `25.752` | `25.701` (`0.998x`) | `25.802` (`1.041x`) | `+0.061` $\to$ **`+0.228`** |

## Part C: Full `N=198`-Condition $\times$ `M=5` Rollout (`990` Total Generations) 4-Bit `google/cellgemma-e4b` Audit

*(Note: `MeanShift` denotes cross-fitted `EuroRef_MeanShift` on `GSE162632` and shipped zero-shot `dong` / `tisch` `mean_delta_global` priors on `GSE96583` / `TISCH2`, respectively.)*

| Panel / Cohort (`n` conds, `N` pts/donors) | Prior / MeanShift Top-100 (`GW 19,722`) | 4-bit `CellGemma` (`M=5`) Top-100 (`GW 19,722`) | `CellGemma + EquiCalib` Top-100 (`GW 19,722`) | 4-bit `CellGemma` RMSE (95% CI) | `CellGemma + EquiCalib` RMSE (95% CI) | `W1(k=20)`: `CC` / `CG` / `EquiCalib` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `GSE96583_Female_IFNB1_All57` (`n=57`, `N=8`) | `+0.737` (`+0.554`) | `+0.720` (`+0.504`) | **`+0.954`** (`+0.809`) | `0.798` `[0.761, 0.829]` | **`0.214`** `[0.184, 0.248]` | N/A |
| `GSE162632_EUR_All44` (`n=44`, `N=44`) | `+0.932` (`+0.661`) | `+0.526` (`+0.245`) | **`+0.936`** (`+0.694`) | `1.478` `[1.372, 1.575]` | **`0.384`** `[0.319, 0.460]` | N/A |
| `GSE162632_AFR_All45` (`n=45`, `N=45`) | `+0.950` (`+0.715`) | `+0.501` (`+0.235`) | **`+0.951`** (`+0.741`) | `1.613` `[1.555, 1.665]` | **`0.341`** `[0.271, 0.458]` | N/A |
| `ClinPerturb_Clean_Paired_All29` (`n=29`, `N=18`) | `+0.030` (`+0.021`) | `+0.113` (`+0.044`) | **`+0.275`** (`+0.101`) | `0.798` `[0.669, 0.932]` | **`0.784`** `[0.651, 0.923]` | `15.89` / `16.00` / **`15.88`** |
| `Clinical_Unpaired_Disjoint_All16` (`n=16`, `N=12`) | `-0.042` (`-0.007`) | `+0.019` (`+0.006`) | **`-0.123`** (`-0.057`) | `1.012` `[0.749, 1.309]` | **`1.016`** `[0.770, 1.297]` | `17.99` / `18.11` / **`18.36`** |
| `Clinical_Class_III_IP` (`n=6`, `N=4`) | `+0.865` (`+0.632`) | `+0.884` (`+0.664`) | **`+0.884`** (`+0.664`) | `0.930` `[0.824, 1.037]` | **`0.930`** `[0.824, 1.037]` | `35.15` / `25.51` / **`25.51`** |
