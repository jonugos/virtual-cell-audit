"""Compile verified flagship metrics CSV/JSON and generate all 6 DeepMind-styled DM Sans figures."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.font_manager as fm
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from playwright.sync_api import sync_playwright
from pypdf import PageObject, PdfReader, PdfWriter, Transformation
import pypdfium2 as pdfium

ROOT = Path(__file__).resolve().parents[3]
PAPERS = ROOT / "papers"
P1_RES = PAPERS / "01-residual-vs-capacity" / "results"
P3_RES = PAPERS / "03-therapeutic-window-immunotherapy" / "results"
P4_RES = PAPERS / "04-polypharmacology-chromatin-priors" / "results"
P5_RES = PAPERS / "05-donor-ancestry-clinical-generalization" / "results"

OUT_DIR = PAPERS / "flagship-cellgemma-audit"
RESULTS_DIR = OUT_DIR / "results"
FIG_DIR = OUT_DIR / "figures"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
FIG_DIR.mkdir(parents=True, exist_ok=True)

FONTS_DIR = ROOT / "shared" / "assets" / "fonts"


def _launch_headless_browser(p):
    for kwargs in ({"headless": True}, {"channel": "msedge", "headless": True}, {"channel": "chrome", "headless": True}):
        try:
            return p.chromium.launch(**kwargs)
        except Exception:
            continue
    raise RuntimeError("Could not launch headless Chromium/Edge via Playwright.")

DM = {
    "blue": "#1A73E8",
    "navy": "#174EA6",
    "teal": "#00897B",
    "crimson": "#D93025",
    "amber": "#F29900",
    "purple": "#8430CE",
    "slate": "#5F6368",
    "dark": "#202124",
    "border": "#DADCE0",
    "tint_blue": "#E8F0FE",
    "tint_teal": "#E0F2F1",
    "tint_red": "#FCE8E6",
    "tint_gray": "#F1F3F4",
}


def _configure_rc() -> None:
    for tf in FONTS_DIR.glob("DMSans-*.ttf"):
        fm.fontManager.addfont(str(tf))
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["DM Sans", "DejaVu Sans"],
        "font.size": 8.0,
        "axes.titlesize": 8.8,
        "axes.titleweight": "bold",
        "axes.titlecolor": DM["dark"],
        "axes.labelsize": 8.0,
        "axes.labelcolor": DM["dark"],
        "xtick.labelsize": 7.0,
        "ytick.labelsize": 7.0,
        "xtick.color": DM["dark"],
        "ytick.color": DM["dark"],
        "legend.fontsize": 6.6,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": DM["border"],
        "axes.linewidth": 0.8,
        "mathtext.default": "regular",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })


def _render_pdf_to_png(pdf_path: Path, png_path: Path, dpi: int = 300) -> None:
    doc = pdfium.PdfDocument(str(pdf_path))
    page = doc[0]
    bitmap = page.render(scale=dpi / 72.0)
    bitmap.to_pil().save(str(png_path), dpi=(dpi, dpi))
    doc.close()


def _save(fig: plt.Figure, stem: str) -> None:
    pdf_path = FIG_DIR / f"{stem}.pdf"
    png_path = FIG_DIR / f"{stem}.png"
    fig.savefig(pdf_path, bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)
    _render_pdf_to_png(pdf_path, png_path, dpi=300)
    print(f"Saved {pdf_path} (+ 300 DPI .png)")


def load_all_verified_inputs() -> dict[str, Any]:
    """Load exact saved outputs from Papers 1, 3, 4, and 5."""
    data: dict[str, Any] = {}
    data["p1_matched30"] = pd.read_csv(P1_RES / "published_matched30_decomposition.csv")
    data["p1_anova"] = pd.read_csv(P1_RES / "factorial_anova_within_split_design_variance.csv")
    data["p1_global"] = pd.read_csv(P1_RES / "table1_global_factorial_summary.csv")
    data["p1_qc"] = pd.read_csv(P1_RES / "table2_qc_survivorship_matrix.csv")
    data["p1_4bit"] = pd.read_csv(P1_RES / "cellgemma_4bit_head_to_head_summary.csv")
    data["p1_meta"] = json.loads((P1_RES / "published_32settings_meta_summary.json").read_text(encoding="utf-8"))

    data["p4_h1_kg"] = json.loads((P4_RES / "h1_kg_audit_summary.json").read_text(encoding="utf-8"))
    data["p4_h1_decile"] = pd.read_csv(P4_RES / "table_h1_pubmed_decile_summary.csv")
    data["p4_h1_pseq"] = json.loads((P4_RES / "h1_perturbseq_benchmark_summary.json").read_text(encoding="utf-8"))
    data["p4_h2_poly"] = json.loads((P4_RES / "h2_polypharmacology_summary.json").read_text(encoding="utf-8"))
    data["p4_a21"] = pd.read_csv(P4_RES / "table_h2_a21_polypharmacology_reaudit.csv")
    data["p4_h3_chr"] = json.loads((P4_RES / "h3_chromatin_gate_summary.json").read_text(encoding="utf-8"))
    data["p4_exp5"] = json.loads((P4_RES / "exp5_live_cellgemma_summary.json").read_text(encoding="utf-8"))

    data["p5_census"] = json.loads((P5_RES / "cell_line_census_summary.json").read_text(encoding="utf-8"))
    data["p5_bench"] = json.loads((P5_RES / "empirical_benchmark_summary.json").read_text(encoding="utf-8"))
    data["p5_4bit"] = json.loads((P5_RES / "cellgemma_4bit_empirical_audit.json").read_text(encoding="utf-8"))

    data["p3_upenn"] = json.loads((P3_RES / "upenn_thyroid_empirical_summary.json").read_text(encoding="utf-8"))
    data["p3_hpa"] = json.loads((P3_RES / "gse346114_hpa_verified_module.json").read_text(encoding="utf-8"))
    return data


def export_master_claims(d: dict[str, Any]) -> None:
    """Write canonical machine-readable claims table (results/flagship_master_claims.csv) and JSON summary."""
    p1_m30 = {r["stage"]: r for _, r in d["p1_matched30"].iterrows()}
    p1_anv = {r["term"]: r for _, r in d["p1_anova"].iterrows()}
    p1_4b = {r["model_variant"]: r for _, r in d["p1_4bit"].iterrows()}
    p1_qc = {(r["architecture"], r["train_qc"], r["eval_qc"]): r for _, r in d["p1_qc"].iterrows()}

    h1_ef = d["p4_h1_kg"]["edge_channel_fractions_of_matched"]
    h1_cs = d["p4_h1_pseq"]["Replogle_K562_CRISPRi"]["citation_stratification"]
    h2_dp = d["p4_h2_poly"]["benchmark_24_drugs_dose_promiscuity"]
    h3_gt = d["p4_h3_chr"]["tahoe_chromatin_gate_validation"]["empirical_inducibility_ground_truth"]
    h3_tm = d["p4_h3_chr"]["tahoe_chromatin_gate_validation"]["heldout_test_metrics"]
    e5a = d["p4_exp5"]["exp5a_live_kg_ablation"]
    e5c = d["p4_exp5"]["exp5c_live_chromatin_gate"]

    c_t_a = d["p5_census"]["tier_a_verified_sc_61"]
    c_t_b = d["p5_census"]["tier_b_tahoe_100m_weighted"]
    p5_ds = d["p5_bench"]["H1_ancestry_eqtl"]["disparity_tests"]
    p5_cl = d["p5_bench"]["H2_H3_clinical"]["by_design"]
    p5_leak = d["p5_bench"]["H2_H3_clinical"]["gse123813_leakage"][0]
    p3_tpms = d["p3_hpa"]["gse346114_key_genes_mean_tpm"]
    p3_ihc = d["p3_hpa"]["hpa_ihc_assayed_status"]

    claims = [
        ("P1", "matched30_combined_formulation_share_pct", round(float(p1_m30["Combined Formulation (Δ̄ Prior + α=50 Shrinkage)"]["share_of_total_gap_pct"]), 2), "%", "published_matched30_decomposition.csv"),
        ("P1", "matched30_llm_kg_step_share_pct", round(float(p1_m30["+ 4.5B Gemma Backbone + Graph Text (CellGemma, α=1)"]["share_of_total_gap_pct"]), 2), "%", "published_matched30_decomposition.csv"),
        ("P1", "anova_within_split_objective_pct_ss", round(float(p1_anv["objective"]["pct_within_split_ss"]), 2), "%", "factorial_anova_within_split_design_variance.csv"),
        ("P1", "anova_within_split_architecture_pct_ss", round(float(p1_anv["architecture"]["pct_within_split_ss"]), 2), "%", "factorial_anova_within_split_design_variance.csv"),
        ("P1", "qc_rhaister_filtered_inert_fp_deg", round(float(p1_qc[("Rhaister+", "filtered", "filtered")]["fp_deg_inert"]), 2), "FP-DEGs", "table2_qc_survivorship_matrix.csv"),
        ("P1", "qc_rhaister_unfiltered_inert_fp_deg", round(float(p1_qc[("Rhaister+", "unfiltered", "unfiltered")]["fp_deg_inert"]), 2), "FP-DEGs", "table2_qc_survivorship_matrix.csv"),
        ("P1", "k562_4bit_cg_official_prior_norm_rec", round(float(p1_4b["CellGemma_4bit_OfficialFilteredPrior"]["mean_norm_recovery"]), 4), "NormRec", "cellgemma_4bit_head_to_head_summary.csv"),
        ("P1", "k562_prior_only_official_norm_rec", round(float(p1_4b["PriorOnly_OfficialFilteredPrior"]["mean_norm_recovery"]), 4), "NormRec", "cellgemma_4bit_head_to_head_summary.csv"),
        ("P1", "k562_4bit_cg_official_inert_fp", round(float(p1_4b["CellGemma_4bit_OfficialFilteredPrior"]["inert_fp_deg"]), 2), "FP-DEGs", "cellgemma_4bit_head_to_head_summary.csv"),
        ("P1", "k562_4bit_cg_unfiltered_inert_fp", round(float(p1_4b["CellGemma_4bit_UnfilteredPrior"]["inert_fp_deg"]), 2), "FP-DEGs", "cellgemma_4bit_head_to_head_summary.csv"),
        ("P4", "kg_has_textmining_pct", round(100.0 * h1_ef["has_textmining"], 2), "%", "h1_kg_audit_summary.json"),
        ("P4", "kg_zero_physical_subnetwork_pct", round(100.0 * h1_ef["zero_physical_subnetwork"], 2), "%", "h1_kg_audit_summary.json"),
        ("P4", "kg_rescued_by_textmining_pct", round(100.0 * h1_ef["rescued_over_threshold_by_textmining"], 2), "%", "h1_kg_audit_summary.json"),
        ("P4", "kg_pure_textmining_only_pct", round(100.0 * h1_ef["pure_textmining_only"], 2), "%", "h1_kg_audit_summary.json"),
        ("P4", "k562_dark_genome_cliff_fold", float(h1_cs["fold_cliff_d9_10_vs_d1_4"]), "fold", "h1_perturbseq_benchmark_summary.json"),
        ("P4", "exp5a_hub_d9_10_orig_kg_r", float(e5a["hub_d9_10_mean_res_pearson"]["orig_kg"]), "Pearson", "exp5_live_cellgemma_summary.json"),
        ("P4", "exp5a_understudied_d1_4_orig_kg_r", float(e5a["understudied_d1_4_mean_res_pearson"]["orig_kg"]), "Pearson", "exp5_live_cellgemma_summary.json"),
        ("P4", "polypharm_24drugs_mean_targets_0p05uM", float(h2_dp["mean_targets_occ50_at_0p05uM"]), "targets", "h2_polypharmacology_summary.json"),
        ("P4", "polypharm_24drugs_mean_targets_10uM", float(h2_dp["mean_targets_occ50_at_10p0uM"]), "targets", "h2_polypharmacology_summary.json"),
        ("P4", "chromatin_open_vs_closed_fold", float(h3_gt["open_vs_closed_inducibility_fold_ratio"]), "fold", "h3_chromatin_gate_summary.json"),
        ("P4", "chromatin_polychrom_fp_reduction_matched_pct", float(h3_tm["closed_chromatin_fp_reduction_matched_topM_pct"]), "%", "h3_chromatin_gate_summary.json"),
        ("P4", "chromatin_alphagenome_dnase_roc_auc", float(d["p4_h3_chr"]["alphagenome_vs_encode_dnase_concordance"]["roc_auc_open_vs_closed_dnase_atac_ge_1p64"]), "AUC", "h3_chromatin_gate_summary.json"),
        ("P4", "exp5c_live_closed_calls_stage1_and_stage2", int(e5c["total_silent_closed_up_calls"] + e5c["stage2_decoded_top100_closed_calls"]), "calls", "exp5_live_cellgemma_summary.json"),
        ("P5", "census_tier_a_eur_discrete_pct", float(c_t_a["discrete_majority_pct"]["EUR"]), "%", "cell_line_census_summary.json"),
        ("P5", "census_tier_b_tahoe_eur_discrete_pct", float(c_t_b["discrete_majority_pct"]["EUR"]), "%", "cell_line_census_summary.json"),
        ("P5", "randolph_parseprior_eur_calib_slope", float(p5_ds["ParseGlobalPrior_Raw"]["eur_calib_slope"]), "slope", "empirical_benchmark_summary.json"),
        ("P5", "randolph_equicalib_k8_afr_rmse", float(p5_ds["EquiCalib_GTExEQTL_K8"]["afr_rmse"]), "RMSE", "empirical_benchmark_summary.json"),
        ("P5", "tisch2_class1_paired_controlcell_w1_deg20", round(float(p5_cl["Paired_Longitudinal_Class_I"]["w1_deg20_ControlCell"]), 3), "W1", "empirical_benchmark_summary.json"),
        ("P5", "tisch2_class1_paired_prior_w1_deg20", round(float(p5_cl["Paired_Longitudinal_Class_I"]["w1_deg20_ConfoundedTISCHPrior"]), 3), "W1", "empirical_benchmark_summary.json"),
        ("P5", "tisch2_class2_unpaired_controlcell_w1_deg20", round(float(p5_cl["Unpaired_CrossPatient_Class_II"]["w1_deg20_ControlCell"]), 3), "W1", "empirical_benchmark_summary.json"),
        ("P5", "tisch2_class2_unpaired_prior_w1_deg20", round(float(p5_cl["Unpaired_CrossPatient_Class_II"]["w1_deg20_ConfoundedTISCHPrior"]), 3), "W1", "empirical_benchmark_summary.json"),
        ("P5", "tisch2_class3_infusion_control_w1", round(float(p5_cl["InfusionProduct_Artifact_Class_III"]["w1_deg20_ControlCell"]), 3), "W1", "empirical_benchmark_summary.json"),
        ("P5", "tisch2_class3_infusion_prior_w1", round(float(p5_cl["InfusionProduct_Artifact_Class_III"]["w1_deg20_ConfoundedTISCHPrior"]), 3), "W1", "empirical_benchmark_summary.json"),
        ("P5", "tisch2_su010_bcc_to_scc_leak_r", round(float(p5_leak["pearson_with_train_bcc_su010_delta_deg100"]), 4), "Pearson", "empirical_benchmark_summary.json"),
        ("P3", "upenn_tpc1_pvr_tpm", round(float(p3_tpms["PVR"]["TPC1"]), 1), "TPM", "gse346114_hpa_verified_module.json"),
        ("P3", "upenn_tpc1_bcl2l1_tpm", round(float(p3_tpms["BCL2L1"]["TPC1"]), 1), "TPM", "gse346114_hpa_verified_module.json"),
        ("P3", "upenn_tpc1_adam10_tpm", round(float(p3_tpms["ADAM10"]["TPC1"]), 1), "TPM", "gse346114_hpa_verified_module.json"),
        ("P3", "upenn_tpc1_timp3_tpm", round(float(p3_tpms["TIMP3"]["TPC1"]), 1), "TPM", "gse346114_hpa_verified_module.json"),
        ("P3", "hpa_gpnmb_max_vital_hazard", round(float(p3_ihc["GPNMB"]["max_vital_basal_hazard"]), 3), "hazard", "gse346114_hpa_verified_module.json"),
    ]

    csv_path = RESULTS_DIR / "flagship_master_claims.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["source_track", "metric_key", "value", "unit", "source_file"])
        w.writerows(claims)

    summary_obj = {k: {"track": t, "value": v, "unit": u, "source_file": s} for (t, k, v, u, s) in claims}
    (RESULTS_DIR / "flagship_verified_summary.json").write_text(json.dumps(summary_obj, indent=2), encoding="utf-8")
    print(f"Exported {len(claims)} canonical flagship claims -> {csv_path}")


def make_fig1(d: dict[str, Any]) -> None:
    """Fig 1: Formulation vs. Scale (Matched-30 Ladder + Within-Split Type-II ANOVA SS)."""
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.25), gridspec_kw={"width_ratios": [1.05, 1.0]})
    fig.subplots_adjust(wspace=0.48, top=0.86, bottom=0.22, left=0.08, right=0.98)

    # Panel a: Matched-30 additive decomposition
    ax = axes[0]
    m30 = d["p1_matched30"]
    stages = [
        "MLP Direct\n" + r"($\alpha = 1$)",
        "+ Split Prior\n" + r"(MLP, $\alpha = 1$)",
        "+ 4.5B Gemma\n" + r"+ KG ($\alpha = 1$)",
        r"+ $\alpha = 50$" + "\nShrinkage",
    ]
    vals = [
        float(m30.iloc[0]["norm_recovery"]),
        float(m30.iloc[1]["norm_recovery"]),
        float(m30.iloc[2]["norm_recovery"]),
        float(m30.iloc[3]["norm_recovery"]),
    ]
    colors = [DM["slate"], DM["teal"], DM["purple"], DM["blue"]]
    xs = np.arange(len(stages))
    bw = 0.56
    bars = ax.bar(xs, vals, width=bw, color=colors, edgecolor="none", zorder=3)
    for i in range(len(vals) - 1):
        ax.plot([xs[i] + bw / 2, xs[i + 1] - bw / 2], [vals[i], vals[i]], ls="--", lw=0.8, color=DM["slate"], alpha=0.55, zorder=2)
    for xi, v, bar in zip(xs, vals, bars):
        ax.text(xi, v + 0.015, f"{v:.3f}", ha="center", va="bottom", fontsize=6.8, fontweight="bold", color=DM["dark"])
    # Annotate deltas
    gains = [
        (1, f"+{vals[1]-vals[0]:.3f}\n({m30.iloc[1]['share_of_total_gap_pct']:.1f}%)"),
        (2, f"+{vals[2]-vals[1]:.3f}\n({m30.iloc[2]['share_of_total_gap_pct']:.1f}%)"),
        (3, f"+{vals[3]-vals[2]:.3f}\n({m30.iloc[3]['share_of_total_gap_pct']:.1f}%)"),
    ]
    for xi, txt in gains:
        ax.text(xi, vals[xi] * 0.50, txt, ha="center", va="center", fontsize=6.2, color="white", fontweight="bold")
    ax.set_xticks(xs)
    ax.set_xticklabels(stages, fontsize=6.5)
    ax.set_ylim(0.0, 0.59)
    ax.set_ylabel("Matched-30 Normalized Recovery")
    ax.set_title(r"a  79.4% of CellGemma Gain Is Prior + $\alpha = 50$", loc="left", pad=6)
    ax.grid(True, axis="y", ls=":", alpha=0.35)

    # Panel b: Within-split ANOVA SS across 416 factorial runs
    ax1 = axes[1]
    anv = {r["term"]: float(r["pct_within_split_ss"]) for _, r in d["p1_anova"].iterrows() if pd.notna(r["pct_within_split_ss"])}
    terms = [
        ("Residual Prior Objective", anv["objective"], DM["blue"]),
        (r"Objective $\times$ $\alpha$", anv["objective:alpha_str"], DM["teal"]),
        ("Architecture Class", anv["architecture"], DM["purple"]),
        (r"Arch. Interactions + $\alpha$", anv["architecture:alpha_str"] + anv["architecture:objective"] + anv["alpha_str"], DM["amber"]),
        ("Unexplained Residual", anv["Residual"], DM["slate"]),
    ]
    y = np.arange(len(terms))
    labels = [t[0] for t in terms][::-1]
    pcts = [t[1] for t in terms][::-1]
    cols = [t[2] for t in terms][::-1]
    ax1.barh(y, pcts, height=0.58, color=cols, zorder=3)
    for yi, p in zip(y, pcts):
        ax1.text(p + 0.9, yi, f"{p:.1f}%", va="center", ha="left", fontsize=6.8, fontweight="bold", color=DM["dark"])
    ax1.set_yticks(y)
    ax1.set_yticklabels(labels, fontsize=6.6)
    ax1.set_xlim(0, 56)
    ax1.set_xlabel("% of Within-Split Variance Explained (n = 416 runs)")
    ax1.set_title("b  Factorial ANOVA (13 Splits × 32 Configs)", loc="left", pad=6)
    ax1.grid(True, axis="x", ls=":", alpha=0.35)

    _save(fig, "Fig1_formulation_vs_scale")


def make_fig2(d: dict[str, Any]) -> None:
    """Fig 2: QC Survivorship Bias & 4-Bit CellGemma K562 Prior-Matching vs Inert FP-DEGs."""
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.25), gridspec_kw={"width_ratios": [1.0, 1.08]})
    fig.subplots_adjust(wspace=0.34, top=0.85, bottom=0.25, left=0.08, right=0.98)

    # Panel a: H2 QC survivorship (Filtered vs Unfiltered Eval & Inert FP-DEGs)
    ax = axes[0]
    qc = d["p1_qc"]
    archs = ["Rhaister+", "GEARS", "GATv2", "MLP"]
    arch_disp = ["Rhaister+", "GEARS-lite", "GATv2-lite", "MLP"]
    xs = np.arange(len(archs))
    fp_filt = [float(qc[(qc["architecture"] == a) & (qc["train_qc"] == "filtered") & (qc["eval_qc"] == "filtered")]["fp_deg_inert"].iloc[0]) for a in archs]
    fp_unfilt = [float(qc[(qc["architecture"] == a) & (qc["train_qc"] == "unfiltered") & (qc["eval_qc"] == "unfiltered")]["fp_deg_inert"].iloc[0]) for a in archs]

    w = 0.34
    ax.bar(xs - w / 2, fp_filt, width=w, color=DM["crimson"], label="QC-Filtered Train Prior (W ≥ 3.7)")
    ax.bar(xs + w / 2, fp_unfilt, width=w, color=DM["teal"], label="Unfiltered Train Prior")
    for xi, v1, v2 in zip(xs, fp_filt, fp_unfilt):
        ax.text(xi - w / 2, v1 + 1.3, f"{v1:.1f}", ha="center", va="bottom", fontsize=6.3, color=DM["crimson"], fontweight="bold")
        ax.text(xi + w / 2, v2 + 1.3, f"{v2:.1f}", ha="center", va="bottom", fontsize=6.3, color=DM["teal"], fontweight="bold")
    ax.set_xticks(xs)
    ax.set_xticklabels(arch_disp, fontsize=7.0)
    ax.set_ylim(0, 88)
    ax.set_ylabel("Mean False-Positive DEGs (Inert)")
    ax.set_title("a  QC-Filtered Priors Inflate Inert FP-DEGs (n = 1,151)", loc="left", pad=6, fontsize=8.2)
    ax.legend(loc="upper right", frameon=True, edgecolor=DM["border"], framealpha=0.95, fontsize=6.1)
    ax.grid(True, axis="y", ls=":", alpha=0.35)

    # Panel b: 24-knockdown 4-bit CellGemma vs Zero-LLM PriorOnly
    ax1 = axes[1]
    p4b = {r["model_variant"]: r for _, r in d["p1_4bit"].iterrows()}
    priors = [
        ("Official\nFiltered", "OfficialFilteredPrior"),
        ("Same-Split\nFiltered", "SameSplitFilteredPrior"),
        ("Same-Split\nUnfiltered", "UnfilteredPrior"),
    ]
    xb = np.arange(len(priors))
    cg_nr = [float(p4b[f"CellGemma_4bit_{k}"]["mean_norm_recovery"]) for _, k in priors]
    po_nr = [float(p4b[f"PriorOnly_{k}"]["mean_norm_recovery"]) for _, k in priors]
    cg_fp = [float(p4b[f"CellGemma_4bit_{k}"]["inert_fp_deg"]) for _, k in priors]
    po_fp = [float(p4b[f"PriorOnly_{k}"]["inert_fp_deg"]) for _, k in priors]

    ax1.bar(xb - w / 2, cg_nr, width=w, color=DM["blue"], label="CellGemma 4-bit (NF4, M=10)")
    ax1.bar(xb + w / 2, po_nr, width=w, color=DM["slate"], alpha=0.82, label="Zero-LLM Prior Only")
    for xi, vc, vp, fp_c, fp_p in zip(xb, cg_nr, po_nr, cg_fp, po_fp):
        ax1.text(xi - w / 2, vc + 0.015, f"{vc:.3f}\n({fp_c:.0f} FP)", ha="center", va="bottom", fontsize=5.7, fontweight="bold", color=DM["blue"])
        ax1.text(xi + w / 2, vp + 0.015, f"{vp:.3f}\n({fp_p:.0f} FP)", ha="center", va="bottom", fontsize=5.7, fontweight="bold", color=DM["slate"])
    ax1.set_xticks(xb)
    ax1.set_xticklabels([lbl for lbl, _ in priors], fontsize=6.8)
    ax1.set_ylim(0, max(cg_nr + po_nr) * 1.44 + 0.03)
    ax1.set_ylabel("Mean Normalized Recovery (24 K562 KDs)")
    ax1.set_title("b  Live 4-Bit CellGemma Tracks Supplied Prior", loc="left", pad=6, fontsize=8.2)
    ax1.legend(loc="upper right", frameon=True, edgecolor=DM["border"], framealpha=0.95, fontsize=6.1)
    ax1.grid(True, axis="y", ls=":", alpha=0.35)

    _save(fig, "Fig2_qc_survivorship_and_4bit")


def make_fig3(d: dict[str, Any]) -> None:
    """Fig 3: KG PubMed Text-Mining Channels & Dark-Genome Cliff."""
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.2), gridspec_kw={"width_ratios": [1.0, 1.08]})
    fig.subplots_adjust(wspace=0.36, top=0.86, bottom=0.21, left=0.08, right=0.98)

    # Panel a: 293,630 matched edges channel audit
    ax = axes[0]
    ef = d["p4_h1_kg"]["edge_channel_fractions_of_matched"]
    items = [
        ("Contains Text-Mining Channel", 100.0 * ef["has_textmining"], DM["crimson"]),
        ("STRING ≥ 0.40 Only via Coexpr/TM", 100.0 * ef["rescued_over_threshold_by_tm_or_coexpr"], DM["amber"]),
        ("STRING ≥ 0.40 Only via Text-Mining", 100.0 * ef["rescued_over_threshold_by_textmining"], DM["purple"]),
        ("Zero Physical PPI Score", 100.0 * ef["zero_physical_subnetwork"], DM["blue"]),
        ("Pure Text-Mining Only", 100.0 * ef["pure_textmining_only"], DM["teal"]),
    ][::-1]
    y = np.arange(len(items))
    ax.barh(y, [x[1] for x in items], height=0.56, color=[x[2] for x in items], zorder=3)
    for yi, (_, val, _) in zip(y, items):
        ax.text(val + 1.5, yi, f"{val:.1f}%", va="center", ha="left", fontsize=6.8, fontweight="bold", color=DM["dark"])
    ax.set_yticks(y)
    ax.set_yticklabels([x[0] for x in items], fontsize=6.7)
    ax.set_xlim(0, 110)
    ax.set_xlabel("% of 293,630 Matched Prompt KG Edges")
    ax.set_title("a  93.4% of CellGemma KG Edges Use Text-Mining", loc="left", pad=6, fontsize=8.2)
    ax.grid(True, axis="x", ls=":", alpha=0.35)

    # Panel b: PubMed Deciles (starved physical network vs K562 dark-genome cliff)
    ax1 = axes[1]
    dec = d["p4_h1_decile"]
    decs = dec["pubmed_decile"].to_numpy()
    zero_phys = 100.0 * dec["isolated_zero_partners_phys_only"].to_numpy()
    starved = 100.0 * dec["starved_lt3_partners_phys_only"].to_numpy()

    ax1.plot(decs, starved, marker="o", lw=1.8, markersize=4.5, color=DM["crimson"], label="Physical <3 Partners (%)", zorder=3)
    ax1.plot(decs, zero_phys, marker="s", lw=1.6, ls="--", markersize=4.2, color=DM["navy"], label="Zero Physical Partners (%)", zorder=3)
    ax1.axvspan(0.7, 4.3, color=DM["tint_red"], alpha=0.55, zorder=0)
    ax1.axvspan(8.7, 10.3, color=DM["tint_blue"], alpha=0.55, zorder=0)
    cs = d["p4_h1_pseq"]["Replogle_K562_CRISPRi"]["citation_stratification"]
    ax1.text(
        2.0, 14,
        "Dark Genome (D1–4)\n" + rf"Residual $r$ = {cs['deciles_1_to_4_res_pearson_orig']:.3f}",
        ha="center", va="center", fontsize=6.0, fontweight="bold", color="#A50E0E",
        bbox=dict(boxstyle="round,pad=0.28", fc="#FFF8F7", ec="#F6AEA9", lw=0.65),
        zorder=4,
    )
    ax1.annotate(
        "Hubs (D9–10)\n" + rf"Residual $r$ = {cs['deciles_9_to_10_res_pearson_orig']:.3f}" + f"\n({cs['fold_cliff_d9_10_vs_d1_4']:.2f}× cliff)",
        xy=(9.5, 11.5), xytext=(7.6, 36.0),
        ha="center", va="center", fontsize=6.0, fontweight="bold", color=DM["navy"],
        bbox=dict(boxstyle="round,pad=0.28", fc="#F4F8FE", ec="#AECBFA", lw=0.65),
        arrowprops=dict(arrowstyle="->", color=DM["navy"], lw=0.85, shrinkA=2, shrinkB=3),
        zorder=4,
    )
    ax1.set_xticks(decs)
    ax1.set_xlabel("Gene PubMed Citation Decile (1 = Least Studied)")
    ax1.set_ylabel("% of Genes Physically Starved")
    ax1.set_ylim(-3, 98)
    ax1.set_title("b  Physical Sparsity Drives 2.57× Dark-Genome Cliff", loc="left", pad=6, fontsize=8.2)
    ax1.legend(loc="upper right", frameon=True, edgecolor=DM["border"], framealpha=0.95, fontsize=6.1)
    ax1.grid(True, ls=":", alpha=0.35)

    _save(fig, "Fig3_kg_textmining_dark_genome")


def make_fig4(d: dict[str, Any]) -> None:
    """Fig 4: Polypharmacology Agonist/Sheddase Audit & Chromatin Inducibility Gate."""
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.25), gridspec_kw={"width_ratios": [1.05, 1.0]})
    fig.subplots_adjust(wspace=0.35, top=0.85, bottom=0.22, left=0.08, right=0.98)

    # Panel a: 24 benchmark drugs target promiscuity + Table A.21 mechanistic failure categories
    ax = axes[0]
    dp = d["p4_h2_poly"]["benchmark_24_drugs_dose_promiscuity"]
    doses = ["0.05 µM", "0.5 µM", "5.0 µM", "10.0 µM"]
    means = [
        dp["mean_targets_occ50_at_0p05uM"],
        dp["mean_targets_occ50_at_0p5uM"],
        dp["mean_targets_occ50_at_5p0uM"],
        dp["mean_targets_occ50_at_10p0uM"],
    ]
    cis = [
        dp["mean_targets_occ50_at_0p05uM_ci95"],
        dp["mean_targets_occ50_at_0p5uM_ci95"],
        dp["mean_targets_occ50_at_5p0uM_ci95"],
        dp["mean_targets_occ50_at_10p0uM_ci95"],
    ]
    yerr = np.array([[m - c[0], c[1] - m] for m, c in zip(means, cis)]).T
    xd = np.arange(len(doses))
    dose_ramp = ["#8AB4F8", "#4285F4", "#1A73E8", "#174EA6"]
    ax.bar(xd, means, width=0.52, color=dose_ramp, zorder=3)
    ax.errorbar(xd, means, yerr=yerr, fmt="none", ecolor=DM["dark"], capsize=3, lw=1.1, zorder=4)
    for xi, m in zip(xd, means):
        ax.text(xi, m + yerr[1, xi] + 2.4, f"{m:.1f}", ha="center", va="bottom", fontsize=6.6, fontweight="bold", color=DM["dark"])
    ax.set_xticks(xd)
    ax.set_xticklabels(doses, fontsize=7.0)
    ax.set_ylim(0, 114)
    ax.set_ylabel("ChEMBL Engaged Targets (≥50% Occ.)")
    ax.set_title("a  Dose-Escalating Off-Target Promiscuity (n = 24)", loc="left", pad=6, fontsize=8.2)
    ax.text(
        0.03, 0.96,
        "Table A.21 Post-Mortem:\n• 3/10 Agonists (Tesaglitazar,\n  Prednisone, Tazarotene)\n• Marimastat (20 µM): 17 MMPs\n  & ADAM17 ≥50% occ.",
        transform=ax.transAxes, fontsize=5.6, va="top",
        bbox=dict(boxstyle="round,pad=0.28", fc=DM["tint_gray"], ec=DM["border"], lw=0.7),
    )
    ax.grid(True, axis="y", ls=":", alpha=0.35)

    # Panel b: ENCODE cCRE open vs closed + PolyChrom-Gate FP drop
    ax1 = axes[1]
    gt = d["p4_h3_chr"]["tahoe_chromatin_gate_validation"]["empirical_inducibility_ground_truth"]
    tm = d["p4_h3_chr"]["tahoe_chromatin_gate_validation"]["heldout_test_metrics"]
    cats = ["Open\ncCRE Rate", "Closed\ncCRE Rate", "mRNA-Only\nClosed FPR", "PolyChrom\nClosed FPR"]
    vals = [
        100.0 * gt["open_chromatin_up_rate"],
        100.0 * gt["closed_chromatin_non_epigenetic_drug_up_rate"],
        100.0 * tm["closed_chromatin_fpr_matched_topM_mrna"],
        100.0 * tm["closed_chromatin_fpr_matched_topM_polychrom"],
    ]
    cols = [DM["blue"], DM["slate"], DM["crimson"], DM["teal"]]
    xb = np.arange(len(cats))
    ax1.bar(xb, vals, width=0.54, color=cols, zorder=3)
    ax1.axvline(1.5, ls="--", lw=0.9, color=DM["slate"], alpha=0.65, zorder=2)
    ax1.text(0.5, 3.60, "Empirical Inducibility", ha="center", va="bottom", fontsize=6.4, fontweight="bold", color=DM["navy"])
    ax1.text(2.5, 3.60, "Model Closed-Locus FPR", ha="center", va="bottom", fontsize=6.4, fontweight="bold", color=DM["dark"])
    for xi, v in zip(xb, vals):
        ax1.text(xi, v + 0.08, f"{v:.3f}%" if v < 0.1 else f"{v:.2f}%", ha="center", va="bottom", fontsize=6.4, fontweight="bold", color=DM["dark"])
    ax1.text(
        2.5, 2.50,
        f"6.99× Open/Closed\nMatched Top-M:\n{tm['closed_chromatin_fp_count_matched_topM_mrna']} → {tm['closed_chromatin_fp_count_matched_topM_polychrom']} FPs\n(-{tm['closed_chromatin_fp_reduction_matched_topM_pct']:.1f}%)",
        ha="center", va="center", fontsize=6.0,
        bbox=dict(boxstyle="round,pad=0.3", fc=DM["tint_teal"], ec=DM["teal"], lw=0.7),
    )
    ax1.set_xticks(xb)
    ax1.set_xticklabels(cats, fontsize=6.7)
    ax1.set_ylim(0, 3.92)
    ax1.set_ylabel("Rate / False-Positive Rate (%)")
    ax1.set_title("b  Chromatin Accessibility Gate (n = 2.84M Tests)", loc="left", pad=6, fontsize=8.2)
    ax1.grid(True, axis="y", ls=":", alpha=0.35)

    _save(fig, "Fig4_polypharmacology_chromatin_gate")


def make_fig5(d: dict[str, Any]) -> None:
    """Fig 5: Training Ancestry Bias, Randolph Calibration Slopes & TISCH2 Clinical Confounding."""
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.25), gridspec_kw={"width_ratios": [1.0, 1.08]})
    fig.subplots_adjust(wspace=0.36, top=0.85, bottom=0.24, left=0.08, right=0.98)

    # Panel a: Ancestry Census (Tier A 61, Tier B Tahoe-100M, Tier C 195)
    ax = axes[0]
    cen = d["p5_census"]
    tiers = [
        ("scRNA Tier A\n(n = 61)", cen["tier_a_verified_sc_61"]["discrete_majority_pct"]),
        ("Tahoe-100M\n(100.6M cells)", cen["tier_b_tahoe_100m_weighted"]["discrete_majority_pct"]),
        ("Full Corpus\n(n = 195)", cen["tier_c_verified_plus_lincs_195"]["discrete_majority_pct"]),
    ]
    xt = np.arange(len(tiers))
    eur = [t[1]["EUR"] for t in tiers]
    eas = [t[1]["EAS"] for t in tiers]
    afr = [t[1]["AFR"] for t in tiers]
    unann = [t[1]["Unannotated"] for t in tiers]

    ax.bar(xt, eur, width=0.52, color=DM["blue"], edgecolor="white", linewidth=0.6, label="EUR")
    ax.bar(xt, eas, width=0.52, bottom=eur, color=DM["teal"], edgecolor="white", linewidth=0.6, label="EAS")
    bot2 = [e + s for e, s in zip(eur, eas)]
    ax.bar(xt, afr, width=0.52, bottom=bot2, color=DM["amber"], edgecolor="white", linewidth=0.6, label="AFR")
    bot3 = [b + a for b, a in zip(bot2, afr)]
    ax.bar(xt, unann, width=0.52, bottom=bot3, color=DM["slate"], edgecolor="white", linewidth=0.6, label="Unannotated (0% AMR/SAS)")
    for xi, e_v in zip(xt, eur):
        ax.text(xi, e_v * 0.5, f"{e_v:.1f}%\nEUR", ha="center", va="center", color="white", fontsize=6.8, fontweight="bold")
    ax.set_xticks(xt)
    ax.set_xticklabels([t[0] for t in tiers], fontsize=6.8)
    ax.set_ylim(0, 108)
    ax.set_ylabel("Training Corpus Representation (%)")
    ax.set_title("a  82–86% EUR Dominance & 0% AMR/SAS", loc="left", pad=6, fontsize=8.2)
    ax.legend(loc="upper center", bbox_to_anchor=(0.48, -0.20), ncol=2, frameon=True, edgecolor=DM["border"], fontsize=5.8)
    ax.grid(True, axis="y", ls=":", alpha=0.35)

    # Panel b: TISCH2 Relative W1 (Confounded Prior vs EquiCalib relative to Control Cell = 1.0)
    ax1 = axes[1]
    cl = d["p5_bench"]["H2_H3_clinical"]["by_design"]
    designs = [
        ("Paired Longit.\nClass I (n=29)", "Paired_Longitudinal_Class_I"),
        ("Unpaired Tumor\nClass II (n=20)", "Unpaired_CrossPatient_Class_II"),
        ("Race/Age Unp.\nClass II (n=4)", "Unpaired_RaceAgeConfounded_Class_II"),
        ("Infusion Bag\nClass III (n=12)", "InfusionProduct_Artifact_Class_III"),
    ]
    xd = np.arange(len(designs))
    w = 0.34
    prior_rel = [cl[k]["w1_deg20_ConfoundedTISCHPrior"] / cl[k]["w1_deg20_ControlCell"] for _, k in designs]
    eq_rel = [cl[k]["w1_deg20_EquiCalib"] / cl[k]["w1_deg20_ControlCell"] for _, k in designs]

    ax1.axhline(1.0, ls="--", color=DM["dark"], lw=1.0, zorder=2, label="Control Cell Parity (1.00)")
    ax1.bar(xd - w / 2, prior_rel, width=w, color=DM["crimson"], zorder=3, label="Shipped TISCH2 Prior")
    ax1.bar(xd + w / 2, eq_rel, width=w, color=DM["teal"], zorder=3, label="EquiCalib")
    for xi, vp, ve in zip(xd, prior_rel, eq_rel):
        y_vp = max(vp + 0.015, 1.022 if abs(vp - 1.0) < 0.04 else vp + 0.015)
        ax1.text(xi - w / 2, y_vp, f"{vp:.2f}×", ha="center", va="bottom", fontsize=6.0, fontweight="bold", color=DM["crimson"], zorder=4)
        ax1.text(xi + w / 2, ve + 0.015, f"{ve:.2f}×", ha="center", va="bottom", fontsize=6.0, fontweight="bold", color=DM["teal"], zorder=4)
    ax1.set_xticks(xd)
    ax1.set_xticklabels([lbl for lbl, _ in designs], fontsize=6.4)
    ax1.set_ylim(0.45, 1.18)
    ax1.set_ylabel(r"Relative Top-20 DEG $W_1$ (Control = 1.00)")
    ax1.set_title("b  TISCH2 Benchmarks Confound Prior Losses", loc="left", pad=6, fontsize=8.2)
    ax1.legend(loc="upper center", bbox_to_anchor=(0.48, -0.20), ncol=2, frameon=True, edgecolor=DM["border"], fontsize=5.8)
    ax1.grid(True, axis="y", ls=":", alpha=0.35)

    _save(fig, "Fig5_tisch2_ancestry_audit")


def build_fig6a_playwright() -> Path:
    """Render Fig 6a vector synthesis schematic via Playwright Chromium/Edge + embedded DM Sans."""
    reg_uri = (FONTS_DIR / "DMSans-Regular.ttf").resolve().as_uri()
    med_uri = (FONTS_DIR / "DMSans-Medium.ttf").resolve().as_uri()
    bold_uri = (FONTS_DIR / "DMSans-Bold.ttf").resolve().as_uri()
    ital_uri = (FONTS_DIR / "DMSans-Italic.ttf").resolve().as_uri()
    b_ital_uri = (FONTS_DIR / "DMSans-BoldItalic.ttf").resolve().as_uri()

    html = f"""<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8"/>
<style>
@font-face {{ font-family: 'DM Sans'; src: url('{reg_uri}') format('truetype'); font-weight: 400; font-style: normal; }}
@font-face {{ font-family: 'DM Sans'; src: url('{med_uri}') format('truetype'); font-weight: 500; font-style: normal; }}
@font-face {{ font-family: 'DM Sans'; src: url('{bold_uri}') format('truetype'); font-weight: 700; font-style: normal; }}
@font-face {{ font-family: 'DM Sans'; src: url('{ital_uri}') format('truetype'); font-weight: 400; font-style: italic; }}
@font-face {{ font-family: 'DM Sans'; src: url('{b_ital_uri}') format('truetype'); font-weight: 700; font-style: italic; }}
@page {{ size: 7.2in 2.05in; margin: 0; }}
* {{ box-sizing: border-box; margin: 0; padding: 0; font-family: 'DM Sans', 'Segoe UI', Arial, sans-serif; }}
body {{ width: 7.2in; height: 2.05in; background: #FFFFFF; color: #202124; padding: 6px 8px; display:flex; flex-direction:column; justify-content:space-between; }}
.hdr {{ font-size: 9.2pt; font-weight: 700; color: #202124; margin-bottom: 4px; }}
.row {{ display: grid; grid-template-columns: repeat(4, 1fr); gap: 7px; height: 1.66in; }}
.card {{ border: 1px solid #DADCE0; border-radius: 6px; padding: 6px; background: #F8F9FA; display:flex; flex-direction:column; justify-content:space-between; }}
.t {{ font-size: 7.1pt; font-weight: 700; color: #174EA6; }}
.bad {{ background: #FCE8E6; border: 0.7px solid #D93025; border-radius: 4px; padding: 3px 4px; font-size: 5.9pt; color: #A50E0E; }}
.good {{ background: #E0F2F1; border: 0.7px solid #00897B; border-radius: 4px; padding: 3px 4px; font-size: 5.9pt; color: #00695C; }}
.sub {{ font-size: 5.7pt; color: #5F6368; line-height: 1.24; }}
</style>
</head>
<body>
  <div class="hdr">a &nbsp;End-to-End Forensic Audit of Virtual Cell Perturbation Modeling &amp; Mechanistic Controls</div>
  <div class="row">
    <div class="card">
      <div class="t">01 Formulations &amp; QC</div>
      <div class="bad"><b>Audit:</b> 79.4% of gain from split prior + 50:1 shrinkage; QC W &ge; 3.7 inflates inert FP-DEGs up to 55.6 vs. 4.4.</div>
      <div class="good"><b>Fix:</b> Matched-split ablations + unfiltered inert FP auditing across all baselines.</div>
    </div>
    <div class="card">
      <div class="t">02 KG &amp; Chromatin Gate</div>
      <div class="bad"><b>Audit:</b> 93.4% edges text-mined; 2.57× dark-genome cliff; 3/10 A.21 hits are agonists; 6.99× closed chromatin barrier.</div>
      <div class="good"><b>Fix:</b> Physical-PPI stratification + signed ChEMBL occupancy + ENCODE/AlphaGenome cCRE gate.</div>
    </div>
    <div class="card">
      <div class="t">03 Ancestry &amp; Clinical</div>
      <div class="bad"><b>Audit:</b> 86.1% EUR / 0% AMR-SAS; 74.8% TISCH2 Train Class III surrogates &amp; su010 leak (40.3% SCC).</div>
      <div class="good"><b>Fix:</b> Donor-matched counterfactual controls + cohort-level variance calibration (EquiCalib).</div>
    </div>
    <div class="card">
      <div class="t">04 Translational Gate</div>
      <div class="bad"><b>Audit:</b> CellGemma flags TPC-1 <i>GPNMB</i>, ignoring <i>PVR</i> (116.8), <i>BCL2L1</i> (95.3), <i>ADAM10</i> (75.4), <i>TIMP3</i> (0), &amp; HPA hazard (2.07).</div>
      <div class="good"><b>Fix:</b> Require receptor retention, apoptosis resistance &amp; HPA vital-organ safety gates.</div>
    </div>
  </div>
</body>
</html>"""

    out_pdf = FIG_DIR / "_tmp_fig6a.pdf"
    with sync_playwright() as p:
        browser = _launch_headless_browser(p)
        page = browser.new_page()
        page.set_content(html, wait_until="load")
        page.pdf(path=str(out_pdf), width="7.2in", height="2.05in", print_background=True, prefer_css_page_size=True)
        browser.close()
    return out_pdf


def make_fig6(d: dict[str, Any]) -> None:
    """Fig 6: Composite Vector Audit Overview (Playwright 6a) + UPenn GSE346114 & HPA v24 Safety Gate."""
    fig6a_pdf = build_fig6a_playwright()
    tpms = d["p3_hpa"]["gse346114_key_genes_mean_tpm"]
    vital = d["p3_hpa"]["hpa_v24_single_cell_vital_ncpm"]
    podo = d["p3_hpa"]["hpa_v24_podocytes_ncpm"]

    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.05), gridspec_kw={"width_ratios": [1.1, 1.0]})
    fig.subplots_adjust(wspace=0.38, top=0.86, bottom=0.22, left=0.08, right=0.98)

    # Panel b: UPenn GSE346114 Thyroid Cancer Line Expression (TPM)
    ax = axes[0]
    genes_b = ["GPNMB", "TIMP3", "ADAM10", "BCL2L1", "PVR"]
    lines_b = ["TPC1", "BCPAP", "IHH4", "FTC133"]
    line_disp = {"TPC1": "TPC-1", "BCPAP": "B-CPAP", "IHH4": "IHH-4", "FTC133": "FTC-133"}
    line_cols = {"TPC1": DM["crimson"], "BCPAP": DM["blue"], "IHH4": DM["teal"], "FTC133": DM["slate"]}
    xb = np.arange(len(genes_b))
    w = 0.19
    for idx_l, ln in enumerate(lines_b):
        vals = [float(tpms[g][ln]) for g in genes_b]
        ax.bar(xb + (idx_l - 1.5) * w, vals, width=w, color=line_cols[ln], label=line_disp[ln])
    ax.set_xticks(xb)
    ax.set_xticklabels(genes_b, fontsize=7.0, fontstyle="italic")
    ax.set_yscale("symlog", linthresh=5.0)
    ax.set_ylim(0, 2800)
    ax.set_ylabel("Mean Expression (TPM, symlog)")
    ax.set_title("b  UPenn GSE346114 TPC-1 Escape Axis", loc="left", pad=6, fontsize=8.3)
    ax.legend(loc="upper center", ncol=4, frameon=True, edgecolor=DM["border"], framealpha=0.95, fontsize=5.8)
    ax.grid(True, axis="y", ls=":", alpha=0.35)

    # Panel c: HPA v24 Healthy Vital Organ Single-Cell Consensus (nCPM)
    ax1 = axes[1]
    hpa_genes = ["GPNMB", "MSLN", "ERBB2", "TACSTD2", "CD276", "EGFR"]
    organs = ["lung_alveolar", "heart_cardiomyocyte", "kidney_renal", "brain_cns", "mucosal_barrier_myeloid"]
    org_lbls = ["Lung", "Heart", "Kidney", "Brain", "Myeloid", "Podocyte"]
    mat = np.zeros((len(hpa_genes), len(org_lbls)), dtype=np.float64)
    for i, g in enumerate(hpa_genes):
        for j, o in enumerate(organs):
            mat[i, j] = float(vital[g][o])
        mat[i, -1] = float(podo[g])

    im = ax1.imshow(np.log1p(mat), cmap="YlOrRd", aspect="auto")
    ax1.set_xticks(np.arange(-0.5, len(org_lbls), 1), minor=True)
    ax1.set_yticks(np.arange(-0.5, len(hpa_genes), 1), minor=True)
    ax1.grid(which="minor", color="white", linestyle="-", linewidth=1.0)
    ax1.tick_params(which="minor", bottom=False, left=False)
    for spine in ax1.spines.values():
        spine.set_visible(False)
    ax1.set_xticks(np.arange(len(org_lbls)))
    ax1.set_xticklabels(org_lbls, rotation=28, ha="right", fontsize=6.6)
    ax1.set_yticks(np.arange(len(hpa_genes)))
    ax1.set_yticklabels(hpa_genes, fontsize=6.9, fontstyle="italic")
    for i in range(len(hpa_genes)):
        for j in range(len(org_lbls)):
            v = mat[i, j]
            tc = "white" if np.log1p(v) > 4.2 else DM["dark"]
            ax1.text(j, i, f"{v:.0f}" if v >= 10 else f"{v:.1f}", ha="center", va="center", fontsize=5.8, color=tc, fontweight="bold" if i == 0 else "normal")
    ax1.set_title("c  HPA v24 Vital-Organ Safety (nCPM)", loc="left", pad=6, fontsize=8.3)
    cb = fig.colorbar(im, ax=ax1, fraction=0.045, pad=0.03)
    cb.set_label("log(1 + nCPM)", fontsize=6.6)
    cb.ax.tick_params(labelsize=6.0)

    fig6bc_pdf = FIG_DIR / "_tmp_fig6bc.pdf"
    fig.savefig(fig6bc_pdf, bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)

    r_top = PdfReader(str(fig6a_pdf)).pages[0]
    r_bot = PdfReader(str(fig6bc_pdf)).pages[0]
    w_pt = 7.2 * 72.0
    h_top = float(r_top.mediabox.height)
    scale_bot = w_pt / float(r_bot.mediabox.width)
    h_bot_scaled = float(r_bot.mediabox.height) * scale_bot

    merged = PageObject.create_blank_page(width=w_pt, height=h_top + h_bot_scaled)
    merged.merge_transformed_page(r_top, Transformation().translate(0.0, h_bot_scaled))
    merged.merge_transformed_page(r_bot, Transformation().scale(scale_bot, scale_bot))

    out_pdf = FIG_DIR / "Fig6_translational_safety_and_synthesis.pdf"
    writer = PdfWriter()
    writer.add_page(merged)
    with open(out_pdf, "wb") as f:
        writer.write(f)
    fig6a_pdf.unlink(missing_ok=True)
    fig6bc_pdf.unlink(missing_ok=True)
    _render_pdf_to_png(out_pdf, FIG_DIR / "Fig6_translational_safety_and_synthesis.png", dpi=300)
    print(f"Saved merged {out_pdf} (+ 300 DPI .png)")


def audit_pdf_fonts() -> None:
    for pdf in sorted(FIG_DIR.glob("Fig[1-6]_*.pdf")):
        r = PdfReader(str(pdf))
        fonts = []
        for p in r.pages:
            res = p.get("/Resources")
            if res and "/Font" in res:
                for _, fobj in res["/Font"].items():
                    fd = fobj.get_object()
                    fonts.append((str(fd.get("/Subtype")), str(fd.get("/BaseFont"))))
        t3 = [f for f in fonts if "Type3" in f[0]]
        pg = [f for f in fonts if "PGothic" in f[1] or "Gothic" in f[1]]
        assert not t3, f"Type3 font found in {pdf.name}: {t3}"
        assert not pg, f"Gothic fallback found in {pdf.name}: {pg}"
        print(f"Font audit OK ({pdf.name}): Type3=0, PGothic=0, fonts={len(fonts)}")


def main() -> None:
    _configure_rc()
    d = load_all_verified_inputs()
    export_master_claims(d)
    make_fig1(d)
    make_fig2(d)
    make_fig3(d)
    make_fig4(d)
    make_fig5(d)
    make_fig6(d)
    audit_pdf_fonts()
    print("Flagship CellGemma Audit compilation & 6 figures COMPLETE!")


if __name__ == "__main__":
    main()
