# Supplementary Information: Benchmark Shortcuts, Literature Bias, and Clinical Confounding in Virtual-Cell Foundation Models

<div class="author-header">
<div class="author-name">João Rocha-Gomes, MD, MSc<sup>1,*</sup></div>
<div class="affil-line"><sup>1</sup> RISE-Health, Faculty of Medicine, University of Porto, Alameda Prof. Hernâni Monteiro, 4200-319 Porto, Portugal</div>
<div class="corresp-line"><sup>*</sup> Correspondence: <a href="mailto:jngomes@med.up.pt">jngomes@med.up.pt</a> · ORCID: <a href="https://orcid.org/0000-0002-8306-4952">0000-0002-8306-4952</a></div>
</div>

---

## Supplementary Table S1 | Complete Registry of Canonical Flagship Claims (flagship_master_claims.csv)

Every headline quantitative claim in Sections 2.1–2.4 and Figures 1–6 of the main manuscript (*Benchmark Shortcuts, Literature Bias, and Clinical Confounding in Virtual-Cell Foundation Models*, `https://github.com/jonugos/virtual-cell-audit`, Zenodo Concept DOI `https://doi.org/10.5281/zenodo.24902487`; v1.0.0 `https://doi.org/10.5281/zenodo.24902488`; companion inference preprint `FlashCellGemma` at `https://github.com/jonugos/flash-cellgemma`, Zenodo Concept DOI `https://doi.org/10.5281/zenodo.24902490`; v1.0.0 `https://doi.org/10.5281/zenodo.24902491`; related CRISPR screen-ontology benchmark at `https://github.com/jonugos/crispr-screen-hygiene-case-study`) traces verbatim to a machine-readable output generated inside Tracks 01 (P1), 03 (P3), 04 (P4), and 05 (P5):

| Source Track | Metric Key | Verified Value | Unit | Underlying Result File |
| :--- | :--- | ---: | :--- | :--- |
| P1 | `matched30_combined_formulation_share_pct` | 79.39 | % | `published_matched30_decomposition.csv` |
| P1 | `matched30_llm_kg_step_share_pct` | 20.61 | % | `published_matched30_decomposition.csv` |
| P1 | `anova_within_split_objective_pct_ss` | 35.42 | % | `factorial_anova_within_split_design_variance.csv` |
| P1 | `anova_within_split_architecture_pct_ss` | 6.45 | % | `factorial_anova_within_split_design_variance.csv` |
| P1 | `qc_rhaister_filtered_inert_fp_deg` | 50.74 | FP-DEGs | `table2_qc_survivorship_matrix.csv` |
| P1 | `qc_rhaister_unfiltered_inert_fp_deg` | 0.96 | FP-DEGs | `table2_qc_survivorship_matrix.csv` |
| P1 | `k562_4bit_cg_official_prior_norm_rec` | 0.3868 | NormRec | `cellgemma_4bit_head_to_head_summary.csv` |
| P1 | `k562_prior_only_official_norm_rec` | 0.4021 | NormRec | `cellgemma_4bit_head_to_head_summary.csv` |
| P1 | `k562_4bit_cg_official_inert_fp` | 50.38 | FP-DEGs | `cellgemma_4bit_head_to_head_summary.csv` |
| P1 | `k562_4bit_cg_unfiltered_inert_fp` | 30.62 | FP-DEGs | `cellgemma_4bit_head_to_head_summary.csv` |
| P4 | `kg_has_textmining_pct` | 93.39 | % | `h1_kg_audit_summary.json` |
| P4 | `kg_zero_physical_subnetwork_pct` | 49.0 | % | `h1_kg_audit_summary.json` |
| P4 | `kg_rescued_by_textmining_pct` | 54.63 | % | `h1_kg_audit_summary.json` |
| P4 | `kg_pure_textmining_only_pct` | 11.08 | % | `h1_kg_audit_summary.json` |
| P4 | `k562_dark_genome_cliff_fold` | 2.57 | fold | `h1_perturbseq_benchmark_summary.json` |
| P4 | `exp5a_hub_d9_10_orig_kg_r` | 0.2179 | Pearson | `exp5_live_cellgemma_summary.json` |
| P4 | `exp5a_understudied_d1_4_orig_kg_r` | 0.1406 | Pearson | `exp5_live_cellgemma_summary.json` |
| P4 | `polypharm_24drugs_mean_targets_0p05uM` | 9.58 | targets | `h2_polypharmacology_summary.json` |
| P4 | `polypharm_24drugs_mean_targets_10uM` | 55.67 | targets | `h2_polypharmacology_summary.json` |
| P4 | `chromatin_open_vs_closed_fold` | 6.99 | fold | `h3_chromatin_gate_summary.json` |
| P4 | `chromatin_polychrom_fp_reduction_matched_pct` | 88.48 | % | `h3_chromatin_gate_summary.json` |
| P4 | `chromatin_alphagenome_dnase_roc_auc` | 0.8992 | AUC | `h3_chromatin_gate_summary.json` |
| P4 | `exp5c_live_closed_calls_stage1_and_stage2` | 0 | calls | `exp5_live_cellgemma_summary.json` |
| P5 | `census_tier_a_eur_discrete_pct` | 81.97 | % | `cell_line_census_summary.json` |
| P5 | `census_tier_b_tahoe_eur_discrete_pct` | 86.12 | % | `cell_line_census_summary.json` |
| P5 | `randolph_parseprior_eur_calib_slope` | 6.194 | slope | `empirical_benchmark_summary.json` |
| P5 | `randolph_equicalib_k8_afr_rmse` | 0.3423 | RMSE | `empirical_benchmark_summary.json` |
| P5 | `tisch2_class1_paired_controlcell_w1_deg20` | 16.941 | W1 | `empirical_benchmark_summary.json` |
| P5 | `tisch2_class1_paired_prior_w1_deg20` | 17.226 | W1 | `empirical_benchmark_summary.json` |
| P5 | `tisch2_class2_unpaired_controlcell_w1_deg20` | 14.493 | W1 | `empirical_benchmark_summary.json` |
| P5 | `tisch2_class2_unpaired_prior_w1_deg20` | 14.782 | W1 | `empirical_benchmark_summary.json` |
| P5 | `tisch2_class3_infusion_control_w1` | 33.707 | W1 | `empirical_benchmark_summary.json` |
| P5 | `tisch2_class3_infusion_prior_w1` | 27.127 | W1 | `empirical_benchmark_summary.json` |
| P5 | `tisch2_su010_bcc_to_scc_leak_r` | 0.0195 | Pearson | `empirical_benchmark_summary.json` |
| P3 | `upenn_tpc1_pvr_tpm` | 116.8 | TPM | `gse346114_hpa_verified_module.json` |
| P3 | `upenn_tpc1_bcl2l1_tpm` | 95.3 | TPM | `gse346114_hpa_verified_module.json` |
| P3 | `upenn_tpc1_adam10_tpm` | 75.4 | TPM | `gse346114_hpa_verified_module.json` |
| P3 | `upenn_tpc1_timp3_tpm` | 0.0 | TPM | `gse346114_hpa_verified_module.json` |
| P3 | `hpa_gpnmb_max_vital_hazard` | 2.072 | hazard | `gse346114_hpa_verified_module.json` |

---

## Supplementary Note 1 | Provenance of Retired Standalone Immunotherapy Sub-Project (Track 03)

Standalone Track 03 (`papers/03-therapeutic-window-immunotherapy/STATUS_SUPERSEDED.md`) was retired as an independent clinical combination paper because pure *in silico* drug-combination nominations lack prospective wet-lab flow-cytometry and CAR-T cytolysis validation. All verified primary data extracted during Track 03 (specifically UPenn GSE346114 replicate-level thyroid carcinoma RNA-seq for TPC-1, B-CPAP, IHH-4, and FTC-133 at *n* = 3 replicates per line, and Human Protein Atlas v24 healthy single-cell consensus nCPM profiles across alveolar lung, cardiomyocytes, hepatocytes, renal tubular/podocyte epithelium, CNS, and mucosal/barrier myeloid cells) are summarized in **Supplementary Table S2** and integrated as Section 2.4 (Figure 6) of the main manuscript under Research Use Only scoping.

---

## Supplementary Table S2 | UPenn GSE346114 Escape Axis & HPA v24 Vital-Organ Comparison

| Cell Line (Thyroid) | CAR-T Rem. Area (Ref. 5) | *GPNMB* (TPM) | *TIMP3* (TPM) | *ADAM10* (TPM) | *TIMP3*/*ADAM10* | *BCL2L1* (TPM) | *PVR* (TPM) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **TPC-1** | 101.5–104.0% (Resistant) | 0.00 ± 0.00 | 0.00 ± 0.00 | 75.44 ± 3.08 | 0.0000 | 95.32 ± 1.27 | 116.83 ± 7.40 |
| **B-CPAP** | 8.8% (Sensitive) | 12.91 ± 0.76 | 0.24 ± 0.08 | 73.97 ± 14.49 | 0.0033 | 102.10 ± 4.31 | 45.01 ± 2.42 |
| **IHH-4** | 62.0% (Intermediate) | 0.51 ± 0.33 | 0.00 ± 0.00 | 22.91 ± 5.30 | 0.0000 | 33.70 ± 2.24 | 40.00 ± 4.72 |
| **FTC-133** | Not tested in Table A.21 | 373.64 ± 3.53 | 180.73 ± 8.50 | 101.50 ± 20.05 | 1.7806 | 60.81 ± 1.65 | 89.80 ± 5.97 |

Across HPA v24 healthy single-cell consensus (`rna_single_cell_type.tsv.zip`), *GPNMB* registers 411.5 nCPM in mucosal/barrier myeloid cells, 62.6 nCPM in cardiomyocytes, 28.8 nCPM in podocytes, 4.1 nCPM in hepatocytes, 3.5 nCPM in alveolar lung, 2.5 nCPM in renal cells, and 1.0 nCPM in CNS (vital-organ hazard index = 2.072), while lacking protein-level IHC validation (`ihc_assayed = False`). Extended tables and statistical scripts for each pillar (corresponding to Sections 2.1, 2.2, and 2.3 of the main manuscript) reside in `../01-residual-vs-capacity/`, `../04-polypharmacology-chromatin-priors/`, and `../05-donor-ancestry-clinical-generalization/`.
