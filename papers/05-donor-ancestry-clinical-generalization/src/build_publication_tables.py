"""Generate formatted STROBE-Equity & TRIPOD+AI aligned Markdown summary tables in results/
from the remediated 3-tier census, exact TISCH2 denominators, donor-level (N=89) benchmarks,
and 198-condition x M=5 4-bit CellGemma empirical audit.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

PAPER_DIR = Path(__file__).resolve().parents[3] / "papers" / "05-donor-ancestry-clinical-generalization"
RES_DIR = PAPER_DIR / "results"


def _fmt_p(p: float) -> str:
    if p is None or p != p:
        return "N/A"
    if p < 1e-4:
        return f"`{p:.2e}`"
    return f"`{p:.4f}`" if p < 0.05 else f"`{p:.3f}` (*ns*)"


def main() -> None:
    cen = json.loads((RES_DIR / "cell_line_census_summary.json").read_text(encoding="utf-8"))
    t_a = cen["tier_a_verified_sc_61"]
    t_b = cen["tier_b_tahoe_100m_weighted"]
    t_c = cen["tier_c_verified_plus_lincs_195"]
    tisch = json.loads((RES_DIR / "clinperturb_clean_manifest.json").read_text(encoding="utf-8"))
    bench = json.loads((RES_DIR / "empirical_benchmark_summary.json").read_text(encoding="utf-8"))
    cg4 = json.loads((RES_DIR / "cellgemma_4bit_empirical_audit.json").read_text(encoding="utf-8"))

    tr_n = sum(1 for r in tisch if r["split"] == "Train")
    te_n = sum(1 for r in tisch if r["split"] == "Test")

    t1_md = f"""# Table 1: STROBE-Equity Demographic, Genetic Ancestry, Sex, Age, and Study-Design Census Across CellGemma

| Corpus Component | Verified Entity Scope | Genetic Ancestry (`Discrete Majority` / `Continuous SNP Admixture`) | Biological Sex Distribution | Donor Age Distribution | Immortalization / Control Design Audit |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Tier A: Verified Stage-2 Single-Cell Union** (`Tahoe-100M`, `EmeraldBay`, `SciPlex 3`, `Nadig/Replogle`, `Norman`, `VCC`) | **61 unique lines** (`100%` release-verified; `LINCS L1000` subset manifest unreleased) | `95.1%` (`58/61`) resolved: Discrete **EUR `81.97%`**, **EAS `8.20%`**, **AFR `4.92%`**, **AMR/SAS `0.00%`**, Unannot. `4.92%`; Continuous SNP (`n=57`): **EUR `82.77%`, EAS `10.70%`, AFR `4.52%`, AMR `1.10%`, SAS `0.91%`** | Male `{t_a['sex_counts']['Male']}` (`{t_a['sex_pct']['Male']:.1f}%`), Female `{t_a['sex_counts']['Female']}` (`{t_a['sex_pct']['Female']:.1f}%`), Unspec. `{t_a['sex_counts']['Sex unspecified']}` | `57/61` annotated; median **`{t_a['age_median']:.1f}` yr** (IQR `{t_a['age_iqr'][0]:.0f}–{t_a['age_iqr'][1]:.0f}`) | **`58` cancer + `2` telomerase-immortalized (`hTERT-HPNE`, `hTERT-RPE1`) + `1` hESC (`WA01/H1`)**; `0` adult primary parenchymal tissues |
| **Tier B: `Tahoe-100M` Single-Cell Volume Exposure** (`5.8M / 10.7M` emitted = `54.2%` of Stage-2 SFT) | **50 cell lines** (`100,648,790` profiled single cells) | Discrete: **EUR `{t_b['discrete_majority_pct']['EUR']:.2f}%`**, **EAS `{t_b['discrete_majority_pct']['EAS']:.2f}%`**, **AFR `{t_b['discrete_majority_pct']['AFR']:.2f}%`**, **AMR/SAS `0.00%`**, Unannot. `{t_b['discrete_majority_pct']['Unannotated']:.2f}%` (`hTERT-HPNE`); Continuous all-weighted: **EUR `{t_b['continuous_all_weighted_pct']['EUR']:.2f}%`, EAS `{t_b['continuous_all_weighted_pct']['EAS']:.2f}%`, AFR `{t_b['continuous_all_weighted_pct']['AFR']:.2f}%`, AMR `{t_b['continuous_all_weighted_pct']['AMR']:.2f}%`, SAS `{t_b['continuous_all_weighted_pct']['SAS']:.2f}%`** | Male `{t_b['sex_pct']['Male']:.1f}%`, Female `{t_b['sex_pct']['Female']:.1f}%`, Unspec. `{t_b['sex_pct']['Sex unspecified']:.1f}%` of cells | `47/50` lines annotated; median **`{t_b['age_median']:.1f}` yr** (IQR `{t_b['age_iqr'][0]:.0f}–{t_b['age_iqr'][1]:.0f}`) | **`49` cancer lines + `1` telomerase-immortalized `hTERT-HPNE`** (`1,791,578` cells = `{t_b['discrete_majority_pct']['Unannotated']:.2f}%`); plate-matched DMSO vehicle controls |
| **Tier C: Verified SC Union $\\cup$ Public `LINCS2020` CVCLs** (Sensitivity bound) | **195 unique lines** (`176` SNP-resolved; `189` total ancestry-resolved) | Discrete: **EUR `{t_c['discrete_majority_pct']['EUR']:.2f}%`**, **EAS `{t_c['discrete_majority_pct']['EAS']:.2f}%`**, **AFR `{t_c['discrete_majority_pct']['AFR']:.2f}%`**, **AMR/SAS `0.00%`**, Unannot. `{t_c['discrete_majority_pct']['Unannotated']:.2f}%`; Continuous SNP (`n=176`): **EUR `{t_c['continuous_snp_resolved_pct']['EUR']:.2f}%`, EAS `{t_c['continuous_snp_resolved_pct']['EAS']:.2f}%`, AFR `{t_c['continuous_snp_resolved_pct']['AFR']:.2f}%`, AMR `{t_c['continuous_snp_resolved_pct']['AMR']:.2f}%`, SAS `{t_c['continuous_snp_resolved_pct']['SAS']:.2f}%`** | Male `{t_c['sex_counts']['Male']}` (`{t_c['sex_pct']['Male']:.1f}%`), Female `{t_c['sex_counts']['Female']}` (`{t_c['sex_pct']['Female']:.1f}%`), Unspec./Unk `{t_c['sex_counts']['Sex unspecified']+t_c['sex_counts']['Unknown']}` | `171/195` annotated; median **`{t_c['age_median']:.1f}` yr** (IQR `{t_c['age_iqr'][0]:.0f}–{t_c['age_iqr'][1]:.0f}`) | `183` cancer, `4` telomerase, `3` transformed, `1` spont., **`3` finite fetal lung fibroblasts (`IMR-90`, `WI-38`, `HFL1`)**, `1` hESC (`H1`); `0` primary adult parenchyma |
| **`TISCH2` Clinical Training Split** (`Table A.1`, Within-Study) | **{tr_n} GEO cohorts** (`~1.24M` raw cells; `158` patients) | **`0/{tr_n}` (`0.0%`)** report race/ancestry in GEO; enrolled in USA (`7`), Western Europe (`3`), Israel (`1`) | **`0/{tr_n}` (`0.0%`)** report structured sex in GEO | **`0/{tr_n}` (`0.0%`)** report structured age in GEO | Only **`3/11` (`27.3%`)** clean multi-patient ($N \\ge 5$) paired cohorts; **`926k / 1.24M = 74.8%`** of Train cells (**`66.1%` of total `1.40M` `TISCH2`**) are pure Class III surrogates (`NSCLC 817k + CRC 67k + CLL_125881 42k`) |
| **`TISCH2` Clinical Held-Out Split** (`Table A.1`, Cross-Study) | **{te_n} GEO cohorts** (`120.3k` [`~120k`] raw cells; `56` patients) | **`1/{te_n}` (`11.1%`)** reports race (`OV_GSE147082`); enrolled in USA (`5`) or Western Europe (`4`) | **`1/{te_n}` (`11.1%`)** reports sex (`Glioma_GSE141383`) | **`1/{te_n}` (`11.1%`)** reports age (`OV_GSE147082`) | **`0/9` (`0.0%`)** clean out-of-fold multi-patient ($N \\ge 5$) paired studies (`4/9` $N=1$ relapse, `3/9` unpaired/mixed, `1/9` $N=2$, `SCC_GSE123813` leaks `su010` [`40.3%` total / `56.5%` post-Rx SCC cells]) |
| **Prospective Wet-Lab Validation (`GPNMB` CAR-T)** | **3 thyroid cancer lines** + **2 T-cell donors** (`ND578`, `ND675`) | `B-CPAP` (`94.7%` EUR), `IHH-4` (`94.5%` EAS), `TPC-1` (Japanese EAS); **`0` AFR/AMR/SAS**; T-cell donor ancestry unreported | Lines: `2` F, `1` M; T-cell donor sex unreported | `76` yr, `75` yr, Adult; T-cell donor age unreported | `TPC-1` (`2.08x` GPNMB) resisted CAR-T killing (`101.5–104.0%` surviving area); `0` healthy primary tissues tested |
| **External Cohort 1 (`GSE162632`, Randolph 2021)** | **89 paired PBMC donors** (`NI` vs `IAV H1N1`) | **`45 AFR` (`50.6%`)** vs **`44 EUR` (`49.4%`)** genome-wide ADMIXTURE verified | `100%` Male (by ancestry-isolation design) | `21–69` yr (`AFR` median `39.0`, `EUR` `45.0`) | True donor-matched unstimulated (`NI`) vs Influenza A H1N1 (`flu`) primary human PBMCs |
| **External Cohort 2 (`GSE96583`, Kang 2018)** | **8 donors $\\times$ 7 lineages** (`57` paired `IFNB1` profiles) | SLE clinical cohort (UCSF, USA) | **`100%` Female (`8/8`)** verified via unfiltered `XIST` (`47.8–75.9`/1k) vs `chrY=0.0` | Adult SLE donors | True donor- & lineage-matched control vs recombinant `IFNB1` primary human PBMCs |
"""
    (RES_DIR / "table1_strobe_corpus_demographic_census.md").write_text(t1_md, encoding="utf-8")

    # Table 2: Donor-level (N=89), Clinical De-confounding, and 198-condition x M=5 4-bit CellGemma Audit
    disp = bench["H1_ancestry_eqtl"]["disparity_tests"]
    srows = {(r["group"], r["method"]): r for r in bench["H1_ancestry_eqtl"]["summary_rows"]}
    eq_ab = bench["H1_ancestry_eqtl"]["eqtl_ablation"]
    h1_sex = bench["H1_sex"]
    by_des = bench["H2_H3_clinical"]["by_design"]
    p_sum = cg4["panel_summary"]

    t2_md = f"""# Table 2: TRIPOD+AI Donor-Level Generalization, Disjoint-Control Clinical Decomposition, and 198-Condition x M=5 4-Bit CellGemma Audit

## Part A: Independent Donor-Level (`N=89`: `45 AFR` vs `44 EUR`) Calibration Benchmark (`GSE162632` H1N1) & `GSE96583` (`N=57` Female `IFNB1`)

| Cohort & Stratum | Regime / Estimator | Top-100 DEG RMSE (95% CI) | EUR vs AFR MWU *p* | Calib. Slope | Top-100 `Pearson Δ` (GW `19,722` `Pearson Δ`) |
| :--- | :--- | :---: | :---: | :---: | :---: |
| `GSE162632` EUR (`n=44`) | `ParseGlobalPrior_Raw` (Unscaled) | `{disp['ParseGlobalPrior_Raw']['eur_rmse']:.4f}` `{srows[('EUR_HeldOut','ParseGlobalPrior_Raw')]['rmse_top100_ci95']}` | Reference | `{disp['ParseGlobalPrior_Raw']['eur_calib_slope']:.3f}` | `{srows[('EUR_HeldOut','ParseGlobalPrior_Raw')]['pearson_deg100_mean']:.4f}` (`{srows[('EUR_HeldOut','ParseGlobalPrior_Raw')]['pearson_gw_mean']:.4f}`) |
| `GSE162632` AFR (`n=45`) | `ParseGlobalPrior_Raw` (Unscaled) | `{disp['ParseGlobalPrior_Raw']['afr_rmse']:.4f}` `{srows[('AFR_HeldOut','ParseGlobalPrior_Raw')]['rmse_top100_ci95']}` | {_fmt_p(disp['ParseGlobalPrior_Raw']['mwu_p_rmse_gap'])} | `{disp['ParseGlobalPrior_Raw']['afr_calib_slope']:.3f}` | `{disp['ParseGlobalPrior_Raw']['afr_pearson_deg100']:.4f}` (`{disp['ParseGlobalPrior_Raw']['afr_pearson_gw']:.4f}`) |
| `GSE162632` EUR (`n=44`) / AFR (`n=45`) | `ParseGlobalPrior_Scaled` | `{disp['ParseGlobalPrior_Scaled']['eur_rmse']:.4f}` vs `{disp['ParseGlobalPrior_Scaled']['afr_rmse']:.4f}` | {_fmt_p(disp['ParseGlobalPrior_Scaled']['mwu_p_rmse_gap'])} | `{disp['ParseGlobalPrior_Scaled']['eur_calib_slope']:.3f}` / `{disp['ParseGlobalPrior_Scaled']['afr_calib_slope']:.3f}` | `{srows[('AFR_HeldOut','ParseGlobalPrior_Scaled')]['pearson_deg100_mean']:.4f}` (`{srows[('AFR_HeldOut','ParseGlobalPrior_Scaled')]['pearson_gw_mean']:.4f}`) |
| `GSE162632` AFR (`n=45`) | `EuroRef_MeanShift` | `{disp['EuroRef_MeanShift']['afr_rmse']:.4f}` `{srows[('AFR_HeldOut','EuroRef_MeanShift')]['rmse_top100_ci95']}` | {_fmt_p(disp['EuroRef_MeanShift']['mwu_p_rmse_gap'])} | `{disp['EuroRef_MeanShift']['afr_calib_slope']:.3f}` | `{disp['EuroRef_MeanShift']['afr_pearson_deg100']:.4f}` (`{disp['EuroRef_MeanShift']['afr_pearson_gw']:.4f}`) |
| `GSE162632` AFR (`n=45`) | `DonorTone_Ridge_K0` | `{disp['DonorTone_Ridge_K0']['afr_rmse']:.4f}` `{srows[('AFR_HeldOut','DonorTone_Ridge_K0')]['rmse_top100_ci95']}` | {_fmt_p(disp['DonorTone_Ridge_K0']['mwu_p_rmse_gap'])} | `{disp['DonorTone_Ridge_K0']['afr_calib_slope']:.3f}` | **`{disp['DonorTone_Ridge_K0']['afr_pearson_deg100']:.4f}`** (`{disp['DonorTone_Ridge_K0']['afr_pearson_gw']:.4f}`) |
| `GSE162632` AFR (`n=45`) | `CohortEB_NoEQTL_K8` | `{disp['CohortEB_NoEQTL_K8']['afr_rmse']:.4f}` `{srows[('AFR_HeldOut','CohortEB_NoEQTL_K8')]['rmse_top100_ci95']}` | {_fmt_p(disp['CohortEB_NoEQTL_K8']['mwu_p_rmse_gap'])} | `{disp['CohortEB_NoEQTL_K8']['afr_calib_slope']:.3f}` | `{disp['CohortEB_NoEQTL_K8']['afr_pearson_deg100']:.4f}` (`{disp['CohortEB_NoEQTL_K8']['afr_pearson_gw']:.4f}`) |
| `GSE162632` AFR (`n=45`) | **`EquiCalib_GTExEQTL_K8`** | `{disp['EquiCalib_GTExEQTL_K8']['afr_rmse']:.4f}` `{srows[('AFR_HeldOut','EquiCalib_GTExEQTL_K8')]['rmse_top100_ci95']}` | {_fmt_p(eq_ab['K8']['wilcoxon_p_eqtl_vs_noeqtl'])} *(vs NoEQTL)* | `{disp['EquiCalib_GTExEQTL_K8']['afr_calib_slope']:.3f}` | `{disp['EquiCalib_GTExEQTL_K8']['afr_pearson_deg100']:.4f}` (`{disp['EquiCalib_GTExEQTL_K8']['afr_pearson_gw']:.4f}`) |
| `GSE162632` AFR (`n=45`) | **`EquiCalib_GTExEQTL_K16`** | **`{disp['EquiCalib_GTExEQTL_K16']['afr_rmse']:.4f}`** `{srows[('AFR_HeldOut','EquiCalib_GTExEQTL_K16')]['rmse_top100_ci95']}` | {_fmt_p(eq_ab['K16']['wilcoxon_p_eqtl_vs_meanshift'])} *(vs MeanShift)* | **`{disp['EquiCalib_GTExEQTL_K16']['afr_calib_slope']:.3f}`** | `{disp['EquiCalib_GTExEQTL_K16']['afr_pearson_deg100']:.4f}` (**`{disp['EquiCalib_GTExEQTL_K16']['afr_pearson_gw']:.4f}`**) |
| `GSE96583` Female `IFNB1` (`N=57`) | `Dong` $\\to$ `GlobalMS` $\\to$ `CellType_LODO_MS` $\\to$ `EquiCalib` | N/A | {_fmt_p(h1_sex['wilcoxon_p_equicalib_vs_global_meanshift'])} *(vs GlobMS)* | N/A | `{h1_sex['dong_prior_pearson'][0]:.4f}` $\\to$ `{h1_sex['global_lodo_meanshift_pearson'][0]:.4f}` $\\to$ **`{h1_sex['celltype_lodo_meanshift_pearson'][0]:.4f}`** / `{h1_sex['equicalib_pearson'][0]:.4f}` (`GW {h1_sex['equicalib_pearson_gw'][0]:.4f}`) |

## Part B: Resolution of the `TISCH2` Single-Cell 1-Wasserstein Paradox (`N=66` Disjoint-Control Clinical Conditions)

| Clinical Control Design Class | Cohorts (`n` conditions / `N` patients) | Observed Top-20 $\\|\\Delta\\|_2$ | `W1(k=20)` Control Cell (`CC`) | `W1(k=20)` Confounded `tisch` Prior (`Rel. W1`) | `W1(k=20)` `ClinPerturb-Clean + EquiCalib` (`Rel. W1`) | Top-100 `Pearson Δ` (`tisch` $\\to$ `EquiCalib`) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Class III: Ex Vivo IP Artifact** | `CLL_GSE125881` (`n=12`, `4` pts) | `{by_des['InfusionProduct_Artifact_Class_III']['obs_deg20_l2_mean']:.2f}` | `{by_des['InfusionProduct_Artifact_Class_III']['w1_deg20_ControlCell']:.3f}` | `{by_des['InfusionProduct_Artifact_Class_III']['w1_deg20_ConfoundedTISCHPrior']:.3f}` (`{by_des['InfusionProduct_Artifact_Class_III']['rel_w1_ConfoundedTISCH_ci95'][0]:.3f}x`) | **`{by_des['InfusionProduct_Artifact_Class_III']['w1_deg20_EquiCalib']:.3f}`** (`{by_des['InfusionProduct_Artifact_Class_III']['rel_w1_EquiCalib_ci95'][0]:.3f}x`) | `{by_des['InfusionProduct_Artifact_Class_III']['pearson_ConfoundedTISCHPrior']:+.3f}` $\\to$ **`{by_des['InfusionProduct_Artifact_Class_III']['pearson_EquiCalib']:+.3f}`** |
| **Class I: Paired Longitudinal** | `SKCM_120575` + `CLL_111014` + `SCC` clean (`n=29`, `18` pts) | `{by_des['Paired_Longitudinal_Class_I']['obs_deg20_l2_mean']:.2f}` | `{by_des['Paired_Longitudinal_Class_I']['w1_deg20_ControlCell']:.3f}` | **`{by_des['Paired_Longitudinal_Class_I']['w1_deg20_ConfoundedTISCHPrior']:.3f}`** (`{by_des['Paired_Longitudinal_Class_I']['rel_w1_ConfoundedTISCH_ci95'][0]:.3f}x`, {_fmt_p(by_des['Paired_Longitudinal_Class_I']['wilcoxon_p_tisch_vs_cc'])}) | **`{by_des['Paired_Longitudinal_Class_I']['w1_deg20_EquiCalib']:.3f}`** (`{by_des['Paired_Longitudinal_Class_I']['rel_w1_EquiCalib_ci95'][0]:.3f}x`) | `{by_des['Paired_Longitudinal_Class_I']['pearson_ConfoundedTISCHPrior']:+.3f}` $\\to$ **`{by_des['Paired_Longitudinal_Class_I']['pearson_EquiCalib']:+.3f}`** |
| **Class II: Disjoint Unpaired** | `SKCM_120575` `HalfA/B` (`n=20`, `13` pts) | `{by_des['Unpaired_CrossPatient_Class_II']['obs_deg20_l2_mean']:.2f}` | `{by_des['Unpaired_CrossPatient_Class_II']['w1_deg20_ControlCell']:.3f}` | **`{by_des['Unpaired_CrossPatient_Class_II']['w1_deg20_ConfoundedTISCHPrior']:.3f}`** (`{by_des['Unpaired_CrossPatient_Class_II']['rel_w1_ConfoundedTISCH_ci95'][0]:.3f}x`, {_fmt_p(by_des['Unpaired_CrossPatient_Class_II']['wilcoxon_p_tisch_vs_cc'])}) | `{by_des['Unpaired_CrossPatient_Class_II']['w1_deg20_EquiCalib']:.3f}` (`{by_des['Unpaired_CrossPatient_Class_II']['rel_w1_EquiCalib_ci95'][0]:.3f}x`) | `{by_des['Unpaired_CrossPatient_Class_II']['pearson_ConfoundedTISCHPrior']:+.3f}` $\\to$ `{by_des['Unpaired_CrossPatient_Class_II']['pearson_EquiCalib']:+.3f}` |
| **Class II: Disjoint OV Race/Age** | `OV_GSE147082` `PT-3232/3401` (`n=4`, `4` pts) | `{by_des['Unpaired_RaceAgeConfounded_Class_II']['obs_deg20_l2_mean']:.2f}` | `{by_des['Unpaired_RaceAgeConfounded_Class_II']['w1_deg20_ControlCell']:.3f}` | `{by_des['Unpaired_RaceAgeConfounded_Class_II']['w1_deg20_ConfoundedTISCHPrior']:.3f}` (`{by_des['Unpaired_RaceAgeConfounded_Class_II']['rel_w1_ConfoundedTISCH_ci95'][0]:.3f}x`) | `{by_des['Unpaired_RaceAgeConfounded_Class_II']['w1_deg20_EquiCalib']:.3f}` (`{by_des['Unpaired_RaceAgeConfounded_Class_II']['rel_w1_EquiCalib_ci95'][0]:.3f}x`) | `{by_des['Unpaired_RaceAgeConfounded_Class_II']['pearson_ConfoundedTISCHPrior']:+.3f}` $\\to$ **`{by_des['Unpaired_RaceAgeConfounded_Class_II']['pearson_EquiCalib']:+.3f}`** |

## Part C: Full `N={cg4['n_total_evaluated']}`-Condition $\\times$ `M={cg4['m_rollouts']}` Rollout (`{cg4['total_generations']}` Total Generations) 4-Bit `google/cellgemma-e4b` Audit

*(Note: `MeanShift` denotes cross-fitted `EuroRef_MeanShift` on `GSE162632` and shipped zero-shot `dong` / `tisch` `mean_delta_global` priors on `GSE96583` / `TISCH2`, respectively.)*

| Panel / Cohort (`n` conds, `N` pts/donors) | Prior / MeanShift Top-100 (`GW 19,722`) | 4-bit `CellGemma` (`M=5`) Top-100 (`GW 19,722`) | `CellGemma + EquiCalib` Top-100 (`GW 19,722`) | 4-bit `CellGemma` RMSE (95% CI) | `CellGemma + EquiCalib` RMSE (95% CI) | `W1(k=20)`: `CC` / `CG` / `EquiCalib` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
"""
    for pk, pv in p_sum.items():
        w_str = (
            f"`{pv['w1_ControlCell'][0]:.2f}` / `{pv['w1_CellGemma4bit'][0]:.2f}` / **`{pv['w1_CellGemma_EquiCalib'][0]:.2f}`**"
            if pv["w1_ControlCell"] is not None
            else "N/A"
        )
        t2_md += (
            f"| `{pk}` (`n={pv['n_conditions']}`, `N={pv['n_patients']}`) | "
            f"`{pv['pearson_deg100_MeanShift'][0]:+.3f}` (`{pv['pearson_gw_MeanShift'][0]:+.3f}`) | "
            f"`{pv['pearson_deg100_CellGemma4bit'][0]:+.3f}` (`{pv['pearson_gw_CellGemma4bit'][0]:+.3f}`) | "
            f"**`{pv['pearson_deg100_CellGemma_EquiCalib'][0]:+.3f}`** (`{pv['pearson_gw_CellGemma_EquiCalib'][0]:+.3f}`) | "
            f"`{pv['rmse_CellGemma4bit'][0]:.3f}` `[{pv['rmse_CellGemma4bit'][2]:.3f}, {pv['rmse_CellGemma4bit'][3]:.3f}]` | "
            f"**`{pv['rmse_CellGemma_EquiCalib'][0]:.3f}`** `[{pv['rmse_CellGemma_EquiCalib'][2]:.3f}, {pv['rmse_CellGemma_EquiCalib'][3]:.3f}]` | {w_str} |\n"
        )

    (RES_DIR / "table2_tripod_ai_stratified_performance.md").write_text(t2_md, encoding="utf-8")

    # Dynamically update Supplementary Table S3 & Supplementary Table S5 inside manuscript/supplementary.md!
    supp_path = PAPER_DIR / "manuscript" / "supplementary.md"
    if supp_path.exists():
        import re
        supp_txt = supp_path.read_text(encoding="utf-8")

        eqtl_csv = list(csv.DictReader((RES_DIR / "table_s3_gtex_gnomad_eqtl_fst_panel.csv").open(encoding="utf-8")))
        cg_g = cg4["cg4bit_gene_eqtl_audit"]
        mse_by_g = {
            g: (cg_g["mse_EUR"][i], cg_g["mse_AFR"][i], cg_g["mse_AFR_EquiCalib"][i])
            for i, g in enumerate(cg_g["genes"])
        }
        s3_lines = [
            "| Gene | Functional Group | `GTEx` WB TPM | `EBV-LCL` TPM (`LCL/WB`) | WB eQTLs | Lead eQTL rsID | `LOEUF` | `AF_AFR` / `AF_EUR` | Hudson $F_{\\text{ST}}$ | 4-bit `CG` `EUR` MSE | 4-bit `CG` `AFR` MSE | `EquiCalib` `AFR` MSE |",
            "| :--- | :--- | :---: | :---: | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
        for r in eqtl_csv:
            g = r["gene"]
            wb = float(r["whole_blood_median_tpm"])
            lcl = float(r["ebv_lcl_median_tpm"])
            rat = lcl / max(wb, 1e-6)
            wb_n = r["n_whole_blood_cis_eqtls"]
            rs = f"`{r['lead_eqtl_rsid']}` (`{'WB' if r['eqtl_tissue']=='Whole_Blood' else 'LCL'}`)" if r["lead_eqtl_rsid"] else "N/A"
            lf = f"`{float(r['gnomad_loeuf']):.2f}`" if r["gnomad_loeuf"] else "N/A"
            afs = f"`{float(r['af_AFR']):.3f}` / `{float(r['af_EUR_nfe']):.3f}`" if r["af_AFR"] else "N/A"
            fst = f"`{float(r['hudson_fst_AFR_EUR']):.3f}`" if r["hudson_fst_AFR_EUR"] else "`NaN`"
            me, ma, mq = mse_by_g.get(g, (0.0, 0.0, 0.0))
            s3_lines.append(
                f"| `{g}` | {r['pathway_group']} | `{wb:.2f}` | `{lcl:.1f}` (`{rat:.2g}x`) | `{wb_n}` | {rs} | {lf} | {afs} | {fst} | `{me:.3f}` | `{ma:.3f}` | **`{mq:.3f}`** |"
            )
        s3_block = "<!-- AUTO_TABLE_S3_START -->\n" + "\n".join(s3_lines) + "\n<!-- AUTO_TABLE_S3_END -->"
        supp_txt = re.sub(r"<!-- AUTO_TABLE_S3_START -->.*?<!-- AUTO_TABLE_S3_END -->", lambda _: s3_block, supp_txt, flags=re.S)

        # Dynamically generate Supplementary Table S5: All Strata Summary (N=198 x M=5) + All 52 Clinical Samples
        s5_lines = [
            "### S5.1 Stratum-Level 4-Bit `CellGemma` (`M=5`, 95% Patient-Clustered Bootstrap CI) Across All 17 Experimental Strata (`N = 198`)",
            "",
            "| Stratum (`n` conds, `N` pts) | `MeanShift` Top-100 (`GW`) | 4-bit `CG` Top-100 (`GW`) | `EquiCalib` Top-100 (`GW`) | 4-bit `CG` RMSE | `EquiCalib` RMSE | `W1(k=20)` (`CC` / `CG` / `EquiCalib`) |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
        for sk, sv in sorted(cg4["strata_summary"].items()):
            w_s = f"`{sv['w1_ControlCell'][0]:.2f}` / `{sv['w1_CellGemma4bit'][0]:.2f}` / **`{sv['w1_CellGemma_EquiCalib'][0]:.2f}`**" if sv["w1_ControlCell"] else "N/A"
            s5_lines.append(
                f"| `{sk}` (`n={sv['n_conditions']}`, `N={sv['n_patients']}`) | "
                f"`{sv['pearson_deg100_MeanShift'][0]:+.3f}` (`{sv['pearson_gw_MeanShift'][0]:+.3f}`) | "
                f"`{sv['pearson_deg100_CellGemma4bit'][0]:+.3f}` (`{sv['pearson_gw_CellGemma4bit'][0]:+.3f}`) | "
                f"**`{sv['pearson_deg100_CellGemma_EquiCalib'][0]:+.3f}`** (`{sv['pearson_gw_CellGemma_EquiCalib'][0]:+.3f}`) | "
                f"`{sv['rmse_CellGemma4bit'][0]:.3f}` | **`{sv['rmse_CellGemma_EquiCalib'][0]:.3f}`** | {w_s} |"
            )

        all_4bit = list(csv.DictReader((RES_DIR / "table_h3_cellgemma_4bit_audit.csv").open(encoding="utf-8")))
        clin_rows = [r for r in all_4bit if r["panel"].startswith("TISCH2_")]
        s5_lines.extend([
            "",
            f"### S5.2 Complete Sample-Level Clinical Biopsy Audit (`n = {len(clin_rows)}` TISCH2 Conditions, `M = 5` Rollouts Each)",
            "",
            "| Panel | Stratum | Sample ID | Sex | `MeanShift` r100 | `CG` r100 (`GW`) | `EquiCalib` r100 (`GW`) | `CG` RMSE | `EquiCalib` RMSE | Sign Err (`CG`->`Eq`) | `W1(k=20)` (`CC`/`CG`/`Eq`) |",
            "| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        ])
        for r in clin_rows:
            w_s = f"`{float(r['w1_deg20_ControlCell']):.2f}` / `{float(r['w1_deg20_CellGemma4bit']):.2f}` / **`{float(r['w1_deg20_CellGemma_EquiCalib']):.2f}`**" if r["w1_deg20_ControlCell"] else "N/A"
            s5_lines.append(
                f"| `{r['panel'].replace('TISCH2_', '')}` | `{r['stratum']}` | `{r['sample_id']}` | {r['sex'][0]} | "
                f"`{float(r['pearson_deg100_MeanShift']):+.3f}` | `{float(r['pearson_deg100_CellGemma4bit']):+.3f}` (`{float(r['pearson_gw_CellGemma4bit']):+.3f}`) | "
                f"**`{float(r['pearson_deg100_CellGemma_EquiCalib']):+.3f}`** (`{float(r['pearson_gw_CellGemma_EquiCalib']):+.3f}`) | "
                f"`{float(r['rmse_CellGemma4bit']):.3f}` | **`{float(r['rmse_CellGemma_EquiCalib']):.3f}`** | "
                f"`{100*float(r['sign_err_CellGemma4bit']):.0f}%`->`{100*float(r['sign_err_CellGemma_EquiCalib']):.0f}%` | {w_s} |"
            )

        s5_block = "<!-- AUTO_TABLE_S5_START -->\n" + "\n".join(s5_lines) + "\n<!-- AUTO_TABLE_S5_END -->"
        supp_txt = re.sub(r"<!-- AUTO_TABLE_S5_START -->.*?<!-- AUTO_TABLE_S5_END -->", lambda _: s5_block, supp_txt, flags=re.S)
        supp_path.write_text(supp_txt, encoding="utf-8")

    print("Generated remediated STROBE-Equity & TRIPOD+AI tables + synced supplementary.md!")


if __name__ == "__main__":
    main()
