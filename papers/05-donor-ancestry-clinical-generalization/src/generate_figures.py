"""DeepMind-UI publication figure suite (vector PDF + 300 DPI PNG, exact 7.2 in width) for Paper 5:
  - fig1_corpus_ancestry_clinical_audit.{pdf,png}
  - fig2_tisch2_confounding_clinperturb_clean.{pdf,png}
  - fig3_ancestry_sex_eqtl_disparities.{pdf,png}
  - fig4_donor_tone_calibration_curves.{pdf,png}
  - fig5_equitable_calibration_framework.{pdf,png} (Playwright HTML5+SVG+DMSans -> PDFium PDF -> 300 DPI PNG)
Uses official DM Sans static fonts, adjustText non-overlapping annotations, donor/patient-level
95% bootstrap CIs, NaN-aware open markers for untested GTEx genes, and DeepMind regime shading.
"""
from __future__ import annotations

import base64
import csv
import html
import json
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
import numpy as np
from adjustText import adjust_text

ROOT = Path(__file__).resolve().parents[3]
HF_ASSETS = ROOT / "shared" / "hf_assets"
PAPER_DIR = ROOT / "papers" / "05-donor-ancestry-clinical-generalization"
RES_DIR = PAPER_DIR / "results"
FIG_DIR = PAPER_DIR / "figures"
FONT_DIR = FIG_DIR / "fonts"
FIG_DIR.mkdir(parents=True, exist_ok=True)

# Register official DM Sans TrueType fonts
for ttf_name in ("DMSans-Regular.ttf", "DMSans-Medium.ttf", "DMSans-Bold.ttf", "DMSans-Italic.ttf"):
    ttf_p = FONT_DIR / ttf_name
    if ttf_p.exists():
        fm.fontManager.addfont(str(ttf_p))

# DeepMind CellGemma palette paired with high-contrast colorblind-safe accents
DM = {
    "blue": "#2563EB",
    "sky": "#38BDF8",
    "emerald": "#059669",
    "coral": "#E11D48",
    "amber": "#D97706",
    "violet": "#7C3AED",
    "slate": "#64748B",
    "ink": "#0F172A",
    "grid": "#E2E8F0",
    "emerald_bg": "#ECFDF5",
    "coral_bg": "#FFF1F2",
}

plt.rcParams.update({
    "font.family": "DM Sans",
    "font.size": 8.0,
    "axes.titlesize": 9.0,
    "axes.titleweight": "bold",
    "axes.titlecolor": DM["ink"],
    "axes.labelsize": 8.0,
    "axes.labelcolor": DM["ink"],
    "xtick.labelsize": 7.0,
    "ytick.labelsize": 7.0,
    "xtick.color": DM["ink"],
    "ytick.color": DM["ink"],
    "legend.fontsize": 6.9,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.edgecolor": "#CBD5E1",
    "axes.linewidth": 0.8,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})


def style_ax(ax: plt.Axes, grid_axis: str = "y") -> None:
    if grid_axis in ("x", "y", "both"):
        ax.grid(axis=grid_axis, color=DM["grid"], linewidth=0.6, alpha=0.8, zorder=0)
        ax.set_axisbelow(True)


def save_both(fig: plt.Figure, stem: str) -> None:
    fig.savefig(FIG_DIR / f"{stem}.pdf", bbox_inches="tight", pad_inches=0.06)
    fig.savefig(FIG_DIR / f"{stem}.png", dpi=300, bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)
    print(f"Saved {stem}.pdf & .png")


def _fmt_p_txt(p: float) -> str:
    if p is None or p != p:
        return "p = NA"
    if p < 1e-4:
        return f"p = {p:.2e}"
    if p < 0.05:
        return f"p = {p:.4f}"
    return f"p = {p:.3f} (ns)"


def make_fig1() -> None:
    cen = json.loads((RES_DIR / "cell_line_census_summary.json").read_text(encoding="utf-8"))
    tisch = json.loads((RES_DIR / "clinperturb_clean_manifest.json").read_text(encoding="utf-8"))
    t_a = cen["tier_a_verified_sc_61"]
    t_b = cen["tier_b_tahoe_100m_weighted"]
    t_c = cen["tier_c_verified_plus_lincs_195"]
    fig_a2 = cen["fig_a2_reported_lineages_n235"]
    rows_195 = cen["rows_195"]

    fig, axes = plt.subplots(2, 2, figsize=(7.2, 6.35), constrained_layout=True)

    # Panel A: 3-Tier Genetic Ancestry Audit (Discrete + Continuous SNP)
    ax = axes[0, 0]
    style_ax(ax, "y")
    pops = ["EUR", "EAS", "AFR", "SAS", "AMR", "Unannot."]
    pop_keys = ["EUR", "EAS", "AFR", "SAS", "AMR", "Unannotated"]
    global_pct = [15.5, 24.5, 18.5, 25.5, 16.0, 0.0]
    tier_a_disc = [t_a["discrete_majority_pct"][k] for k in pop_keys]
    tier_b_disc = [t_b["discrete_majority_pct"][k] for k in pop_keys]
    tier_b_cont = [t_b["continuous_all_weighted_pct"][k] for k in pop_keys]
    tier_c_disc = [t_c["discrete_majority_pct"][k] for k in pop_keys]

    x = np.arange(len(pops))
    w = 0.16
    ax.bar(x - 2 * w, global_pct, width=w, color=DM["slate"], alpha=0.65, edgecolor="none", label="Global Pop. Ref.")
    ax.bar(x - w, tier_a_disc, width=w, color=DM["blue"], edgecolor="none", label="Tier A: Verified SC (N=61)")
    b_tb = ax.bar(x, tier_b_disc, width=w, color=DM["coral"], edgecolor="none", label="Tier B: Tahoe Vol. Discrete")
    b_tbc = ax.bar(x + w, tier_b_cont, width=w, color=DM["amber"], edgecolor="none", label="Tier B: Tahoe SNP Admixture")
    ax.bar(x + 2 * w, tier_c_disc, width=w, color=DM["violet"], alpha=0.85, edgecolor="none", label="Tier C: SC+LINCS (N=195)")

    texts = []
    # Explicit staggered coordinates + adjustText to guarantee zero overlaps on narrow bar clusters
    ax.text(x[0], tier_b_disc[0] + 1.5, f"{tier_b_disc[0]:.1f}%", ha="center", va="bottom", fontsize=6.1, fontweight="bold", color=DM["coral"])
    ax.text(x[1], tier_b_disc[1] + 2.2, f"{tier_b_disc[1]:.1f}%", ha="center", va="bottom", fontsize=6.0, fontweight="bold", color=DM["coral"])
    texts.append(ax.text(x[2] - w, tier_a_disc[2] + 6.5, f"{tier_a_disc[2]:.1f}%", ha="center", va="bottom", fontsize=5.8, fontweight="bold", color=DM["blue"]))
    texts.append(ax.text(x[2] + 0.12, tier_b_disc[2] + 11.5, f"{tier_b_disc[2]:.1f}%", ha="center", va="bottom", fontsize=5.8, fontweight="bold", color=DM["coral"]))
    texts.append(ax.text(x[3] + w, 28.0, "0.95%\nSNP", ha="center", va="bottom", fontsize=5.6, fontweight="bold", color=DM["amber"]))
    texts.append(ax.text(x[4] + w, 22.0, "0.66%\nSNP", ha="center", va="bottom", fontsize=5.6, fontweight="bold", color=DM["amber"]))
    texts.append(ax.text(x[5] - w, tier_a_disc[5] + 6.5, f"{tier_a_disc[5]:.1f}%", ha="center", va="bottom", fontsize=5.8, fontweight="bold", color=DM["blue"]))
    texts.append(ax.text(x[5] + 0.08, tier_b_disc[5] + 12.0, f"{tier_b_disc[5]:.1f}%", ha="center", va="bottom", fontsize=5.8, fontweight="bold", color=DM["coral"]))

    adjust_text(texts, ax=ax, arrowprops=dict(arrowstyle="-", color="#94A3B8", lw=0.6), only_move={"points": "y", "text": "xy"}, force_text=(0.4, 0.8))

    ax.set_xticks(x)
    ax.set_xticklabels(pops, fontweight="bold")
    ax.set_ylim(0, 102)
    ax.set_ylabel("Representation (%)")
    ax.set_title("a  3-Tier Genetic Ancestry Skew (Discrete & SNP)", loc="left")
    ax.legend(frameon=False, loc="upper right", fontsize=5.8, ncol=1)

    # Panel B: Reported Fig. A.2 Lineages (N=235) vs Verified SC Union (N=61) & Tier C (N=195)
    ax = axes[0, 1]
    style_ax(ax, "x")
    sc_lin = Counter(r["lineage_fig_a2"] for r in rows_195 if r["tier"] == "Verified_SingleCell_61")
    c_lin = Counter(r["lineage_fig_a2"] for r in rows_195)
    ordered_lins = sorted(fig_a2.keys(), key=lambda k: fig_a2[k])
    y_pos = np.arange(len(ordered_lins))
    h_b = 0.27
    ax.barh(y_pos + h_b, [fig_a2[l] for l in ordered_lins], height=h_b, color=DM["slate"], alpha=0.65, edgecolor="none", label="Report Fig. A.2 (N=235)")
    ax.barh(y_pos, [c_lin.get(l, 0) for l in ordered_lins], height=h_b, color=DM["violet"], alpha=0.85, edgecolor="none", label="Tier C SC+LINCS (N=195)")
    ax.barh(y_pos - h_b, [sc_lin.get(l, 0) for l in ordered_lins], height=h_b, color=DM["blue"], edgecolor="none", label="Tier A Verified SC (N=61)")
    for yi, l in enumerate(ordered_lins):
        ax.text(fig_a2[l] + 0.6, yi + h_b, str(fig_a2[l]), va="center", fontsize=6.1, color=DM["ink"], fontweight="bold")
    ax.set_yticks(y_pos)
    ax.set_yticklabels(ordered_lins, fontsize=6.6)
    ax.set_xlim(0, 54)
    ax.set_xlabel("Cell Lines (0 Adult Primary Parenchyma; 3 Finite Fetal Lung)")
    ax.set_title("b  Cell-Line Lineages: Fig. A.2 vs Verified Release", loc="left")
    ax.legend(frameon=False, loc="lower right", fontsize=5.9)

    # Panel C: TISCH2 Enrollment Geography (N = 20)
    ax = axes[1, 0]
    style_ax(ax, "x")
    regions = [
        "United States (12)",
        "Western Europe (7)",
        "Middle East (Israel, 1)",
        "Africa / LatAm / Asia (0)",
    ]
    reg_counts = [12, 7, 1, 0]
    cols_c = [DM["blue"], DM["sky"], DM["emerald"], DM["coral"]]
    y_r = np.arange(len(regions))[::-1]
    bars_c = ax.barh(y_r, reg_counts, color=cols_c, height=0.54, edgecolor="none")
    for bar, val in zip(bars_c, reg_counts):
        ax.text(val + 0.3, bar.get_y() + bar.get_height() / 2, f"{val}/20 ({100*val/20:.0f}%)", va="center", fontweight="bold", fontsize=6.9)
    ax.set_yticks(y_r)
    ax.set_yticklabels(regions, fontsize=7.0)
    ax.set_xlim(0, 16.5)
    ax.set_xlabel("TISCH2 Clinical Oncology Cohorts (N = 20)")
    ax.set_title("c  Clinical Enrollment Geography Across TISCH2", loc="left")

    # Panel D: GEO Metadata Missingness & Audit Criteria (Exact Denominators)
    ax = axes[1, 1]
    style_ax(ax, "x")
    audit_dims = [
        "Ancestry / Race in GEO",
        "Biological Sex in GEO",
        "Patient Age in GEO",
        "Multi-Patient (N >= 5)",
        "Clean Paired N >= 5 (Train)",
        "Unconfounded Paired N >= 5 (Test)",
    ]
    audit_pcts = [5.0, 5.0, 5.0, 50.0, 27.3, 0.0]
    audit_lbls = ["1/20 (5%)", "1/20 (5%)", "1/20 (5%)", "10/20 (50%)", "3/11 (27%)", "0/9 (0%)"]
    cols_d = [DM["coral"] if p < 28 else DM["amber"] for p in audit_pcts]
    y_a = np.arange(len(audit_dims))[::-1]
    bars_d = ax.barh(y_a, audit_pcts, color=cols_d, height=0.56, edgecolor="none")
    for bar, lbl, p in zip(bars_d, audit_lbls, audit_pcts):
        ax.text(p + 1.5, bar.get_y() + bar.get_height() / 2, lbl, va="center", fontweight="bold", fontsize=6.8)
    ax.set_yticks(y_a)
    ax.set_yticklabels(audit_dims, fontsize=6.8)
    ax.set_xlim(0, 68)
    ax.set_xlabel("Cohorts Meeting Criterion (%)")
    ax.set_title("d  GEO Metadata Vacuum & Clean Study Deficit", loc="left")

    save_both(fig, "fig1_corpus_ancestry_clinical_audit")


def make_fig2() -> None:
    bench = json.loads((RES_DIR / "empirical_benchmark_summary.json").read_text(encoding="utf-8"))
    cg4 = json.loads((RES_DIR / "cellgemma_4bit_empirical_audit.json").read_text(encoding="utf-8"))
    md_tisch = json.loads((HF_ASSETS / "decoders" / "tisch" / "mean_delta_global.json").read_text(encoding="utf-8"))

    fig, axes = plt.subplots(2, 2, figsize=(7.2, 6.45), constrained_layout=True)

    # Panel A: Exact TISCH2 Cell Volume Breakdown
    ax = axes[0, 0]
    style_ax(ax, "x")
    classes = [
        "Class III: Surrogate Tissue /\nInfusion Product (926k)",
        "Class II / Mixed: Unpaired\n(94.5k Train+Test)",
        "Class I-Single: N=1 Relapse\nCases (62k)",
        "Class I Train-Leaked\n(BCC+SCC GSE123813, 79k)",
        "ClinPerturb-Clean:\nMulti-Pt Paired (196k)",
    ]
    # Pure Class III: NSCLC (817k) + CRC (67k) + CLL_125881 (42k) = 926k (all in Train! 74.8% Train / 66.1% Total)
    train_cells = [926.0, 42.2 + 15.0, 10.0, 53.0, 191.0]
    test_cells = [0.0, 11.0 + 10.0 + 16.3, 52.0, 26.0, 5.0]
    y_c = np.arange(len(classes))[::-1]
    ax.barh(y_c + 0.17, train_cells, height=0.32, color=DM["blue"], edgecolor="none", label="Train Split (1.24M raw)")
    ax.barh(y_c - 0.17, test_cells, height=0.32, color=DM["amber"], edgecolor="none", label="Test Split (120.3k raw)")
    for yi, (tr_v, te_v) in enumerate(zip(train_cells, test_cells)):
        if tr_v > 0:
            ax.text(tr_v + 12, y_c[yi] + 0.17, f"{tr_v:.0f}k", va="center", fontsize=6.4, color=DM["blue"], fontweight="bold")
        if te_v > 0:
            ax.text(te_v + 12, y_c[yi] - 0.17, f"{te_v:.0f}k", va="center", fontsize=6.4, color=DM["amber"], fontweight="bold")
    ax.set_yticks(y_c)
    ax.set_yticklabels(classes, fontsize=6.5)
    ax.set_xlim(0, 1120)
    ax.set_xlabel("Raw Cells (Thousands; Class III = 74.8% Train / 66.1% Total)")
    ax.set_title("a  TISCH2 Volume Dominated by Class III", loc="left")
    ax.legend(frameon=False, loc="lower right", fontsize=6.3)

    # Panel B: Forensic Compartment Dipole in shipped decoders/tisch/mean_delta_global.json
    ax = axes[0, 1]
    style_ax(ax, "x")
    top_pos = sorted(md_tisch.items(), key=lambda kv: kv[1], reverse=True)[:7]
    top_neg = sorted(md_tisch.items(), key=lambda kv: kv[1])[:7]
    dipole = top_neg + top_pos[::-1]
    g_names = [k for k, _ in dipole]
    g_vals = [v for _, v in dipole]
    cols_b = [DM["coral"] if v < 0 else DM["blue"] for v in g_vals]
    y_g = np.arange(len(g_names))
    ax.barh(y_g, g_vals, color=cols_b, height=0.66, edgecolor="none")
    ax.axvline(0, color=DM["ink"], lw=0.8)
    for yi, v in enumerate(g_vals):
        ha = "left" if v > 0 else "right"
        dx = 0.02 if v > 0 else -0.02
        ax.text(v + dx, yi, f"{v:+.2f}", va="center", ha=ha, fontsize=6.1, fontweight="bold")
    ax.set_yticks(y_g)
    ax.set_yticklabels(g_names, fontsize=6.7, fontweight="bold")
    ax.set_xlim(-0.88, 0.90)
    ax.set_xlabel("Global Shift Weight (mean_delta_global.json)")
    ax.set_title("b  Shipped TISCH Prior Encodes Compartment Dipole", loc="left")

    # Panel C: DeepMind Regime-Shaded Gauntlet Plot (Relative W1 vs Control Cell = 1.00x)
    ax = axes[1, 0]
    style_ax(ax, "y")
    ax.axhspan(0.54, 1.00, color=DM["emerald_bg"], alpha=0.85, zorder=0)
    ax.axhspan(1.00, 1.21, color=DM["coral_bg"], alpha=0.85, zorder=0)
    ax.axhline(1.00, color=DM["ink"], ls="--", lw=1.0, zorder=1)
    ax.text(0.02, 0.965, "DEGRADATION (>1.00x: Worse than Control Cell)", transform=ax.transAxes, fontsize=5.8, fontweight="bold", color=DM["coral"], va="top")
    ax.text(-0.44, 0.975, "RECOVERY\n(<1.00x)", fontsize=5.6, fontweight="bold", color=DM["emerald"], ha="left", va="top")

    by_des = bench["H2_H3_clinical"]["by_design"]
    des_keys = [
        ("InfusionProduct_Artifact_Class_III", "Class III\nIP (n=12)"),
        ("Paired_Longitudinal_Class_I", "Class I\nClean (n=29)"),
        ("Unpaired_CrossPatient_Class_II", "Class II\nSKCM (n=20)"),
        ("Unpaired_RaceAgeConfounded_Class_II", "Class II\nOV (n=4)"),
    ]
    x_d = np.arange(len(des_keys) + 1)
    w_bar = 0.31
    ti_ci = [by_des[k]["rel_w1_ConfoundedTISCH_ci95"] for k, _ in des_keys]
    eq_ci = [by_des[k]["rel_w1_EquiCalib_ci95"] for k, _ in des_keys]
    # Add CellGemma Paper Table A.19 Cross-Study (8.665 / 8.429 = 1.028x)
    ti_m = [v[0] for v in ti_ci] + [8.665 / 8.429]
    ti_lo = [max(0.0, v[0] - v[2]) for v in ti_ci] + [0.0]
    ti_hi = [max(0.0, v[3] - v[0]) for v in ti_ci] + [0.0]

    eq_m = [v[0] for v in eq_ci] + [None]
    eq_lo = [max(0.0, v[0] - v[2]) for v in eq_ci]
    eq_hi = [max(0.0, v[3] - v[0]) for v in eq_ci]

    b_ti = ax.bar(x_d - w_bar / 2, ti_m, yerr=[ti_lo, ti_hi], capsize=2.2, width=w_bar, color=DM["coral"], edgecolor="none", label="Confounded tisch Prior", zorder=3)
    b_eq = ax.bar(x_d[:4] + w_bar / 2, eq_m[:4], yerr=[eq_lo, eq_hi], capsize=2.2, width=w_bar, color=DM["emerald"], edgecolor="none", label="ClinPerturb-Clean + EquiCalib", zorder=3)
    for idx_b, (bar, err_u) in enumerate(zip(b_ti, ti_hi)):
        h = bar.get_height()
        dx = -0.05 if idx_b in (2, 3) else 0.0
        ax.text(bar.get_x() + bar.get_width() / 2 + dx, h + err_u + 0.009, f"{h:.3f}x", ha="center", va="bottom", fontsize=5.4, fontweight="bold", color=DM["coral"])
    for idx_b, (bar, err_u) in enumerate(zip(b_eq, eq_hi)):
        h = bar.get_height()
        dx = 0.05 if idx_b in (2, 3) else 0.0
        ax.text(bar.get_x() + bar.get_width() / 2 + dx, h + err_u + 0.009, f"{h:.3f}x", ha="center", va="bottom", fontsize=5.4, fontweight="bold", color=DM["emerald"])
    ax.text(4, 1.072, "Table A.19:\n8.665 vs 8.429", ha="center", va="bottom", fontsize=5.5, color=DM["coral"])
    ax.set_xticks(x_d)
    ax.set_xticklabels([lbl for _, lbl in des_keys] + ["Report\nTbl A.19"], fontsize=6.0)
    ax.set_ylim(0.54, 1.21)
    ax.set_ylabel("Relative W1(k=20) vs Control Cell")
    ax.set_title("c  Gauntlet Plot: Confounded W1 Failure", loc="left")
    ax.legend(frameon=True, facecolor="white", edgecolor="none", framealpha=0.88, loc="lower right", bbox_to_anchor=(0.99, 0.02), fontsize=5.6)

    # Panel D: M=5 4-Bit CellGemma Clinical Accuracy Across Cleaned vs Confounded Strata (Patient-Clustered 95% CIs)
    ax = axes[1, 1]
    style_ax(ax, "y")
    p_sum = cg4["panel_summary"]
    clin_specs = [
        ("Clinical_Class_III_IP", f"Class III IP\n(n={p_sum['Clinical_Class_III_IP']['n_conditions']})"),
        ("ClinPerturb_Clean_Paired_All29", f"Clean Paired\n(n={p_sum['ClinPerturb_Clean_Paired_All29']['n_conditions']})"),
        ("Clinical_Unpaired_Disjoint_All16", f"Class II Disjoint\n(n={p_sum['Clinical_Unpaired_Disjoint_All16']['n_conditions']})"),
    ]
    x_s = np.arange(len(clin_specs))
    w3 = 0.27
    ms_c = [p_sum[k]["pearson_deg100_MeanShift"] for k, _ in clin_specs]
    cg_c = [p_sum[k]["pearson_deg100_CellGemma4bit"] for k, _ in clin_specs]
    eq_c = [p_sum[k]["pearson_deg100_CellGemma_EquiCalib"] for k, _ in clin_specs]

    def _yerr(ci_list):
        return ([max(0.0, c[0] - c[2]) for c in ci_list], [max(0.0, c[3] - c[0]) for c in ci_list])

    ax.bar(x_s - w3, [c[0] for c in ms_c], yerr=_yerr(ms_c), capsize=2.2, width=w3, color=DM["slate"], alpha=0.65, edgecolor="none", label="TISCH MeanShift")
    b_cg = ax.bar(x_s, [c[0] for c in cg_c], yerr=_yerr(cg_c), capsize=2.2, width=w3, color=DM["amber"], edgecolor="none", label="4-bit CellGemma (M=5)")
    b_ce = ax.bar(x_s + w3, [c[0] for c in eq_c], yerr=_yerr(eq_c), capsize=2.2, width=w3, color=DM["blue"], edgecolor="none", label="CellGemma + EquiCalib")
    ax.axhline(0, color=DM["ink"], lw=0.7)
    for is_eq, bars, ci_l in ((False, b_cg, cg_c), (True, b_ce, eq_c)):
        for idx_c, (bar, ci) in enumerate(zip(bars, ci_l)):
            h = ci[0]
            eu = max(0.0, ci[3] - h)
            el = max(0.0, h - ci[2])
            dx = (-0.03 if not is_eq else 0.03) if idx_c == 0 else 0.0
            if h >= 0:
                ax.text(bar.get_x() + bar.get_width() / 2 + dx, h + eu + 0.02, f"{h:+.2f}", ha="center", va="bottom", fontsize=5.6, fontweight="bold")
            else:
                ax.text(bar.get_x() + bar.get_width() / 2 + dx, h - el - 0.02, f"{h:+.2f}", ha="center", va="top", fontsize=5.6, fontweight="bold")
    ax.set_xticks(x_s)
    ax.set_xticklabels([lbl for _, lbl in clin_specs], fontsize=6.4)
    ax.set_ylim(-0.45, 1.14)
    ax.set_ylabel("Top-100 DEG Pearson Delta (95% CI)")
    ax.set_title("d  4-Bit CellGemma Clinical Audit (M=5)", loc="left")
    ax.legend(frameon=False, loc="upper right", fontsize=6.0)

    save_both(fig, "fig2_tisch2_confounding_clinperturb_clean")


def make_fig3() -> None:
    bench = json.loads((RES_DIR / "empirical_benchmark_summary.json").read_text(encoding="utf-8"))
    cg4 = json.loads((RES_DIR / "cellgemma_4bit_empirical_audit.json").read_text(encoding="utf-8"))
    eqtl_rows = list(csv.DictReader((RES_DIR / "table_h1_gene_eqtl_fst_errors.csv").open(encoding="utf-8")))
    cg4_rows = list(csv.DictReader((RES_DIR / "table_h3_cellgemma_4bit_audit.csv").open(encoding="utf-8")))

    fig, axes = plt.subplots(2, 2, figsize=(7.2, 6.6), constrained_layout=True)

    # Panel A: True Donor-Level (N=89: 45 AFR vs 44 EUR) RMSE + 95% CIs (including honest ns on ParseGlobalPrior_Scaled)
    ax = axes[0, 0]
    style_ax(ax, "y")
    srows = {(r["group"], r["method"]): r for r in bench["H1_ancestry_eqtl"]["summary_rows"]}
    disp = bench["H1_ancestry_eqtl"]["disparity_tests"]
    p_sum = cg4["panel_summary"]
    n89_tests = cg4["randolph_n89_4bit_tests"]

    def _ci_bounds(ci_str: str, mu: float) -> tuple[float, float]:
        lo, hi = [float(x) for x in ci_str.strip("[]").split(",")]
        return max(0.0, mu - lo), max(0.0, hi - mu)

    cats = ["ParseGlobal\nScaled", "4-bit CG\n(M=5, N=89)", "EuroRef\nMeanShift", "CG + EquiCalib\n(K=8, N=89)"]
    eur_m = [
        disp["ParseGlobalPrior_Scaled"]["eur_rmse"],
        p_sum["GSE162632_EUR_All44"]["rmse_CellGemma4bit"][0],
        disp["EuroRef_MeanShift"]["eur_rmse"],
        p_sum["GSE162632_EUR_All44"]["rmse_CellGemma_EquiCalib"][0],
    ]
    afr_m = [
        disp["ParseGlobalPrior_Scaled"]["afr_rmse"],
        p_sum["GSE162632_AFR_All45"]["rmse_CellGemma4bit"][0],
        disp["EuroRef_MeanShift"]["afr_rmse"],
        p_sum["GSE162632_AFR_All45"]["rmse_CellGemma_EquiCalib"][0],
    ]
    e_err = [
        _ci_bounds(srows[("EUR_HeldOut", "ParseGlobalPrior_Scaled")]["rmse_top100_ci95"], eur_m[0]),
        (max(0.0, eur_m[1] - p_sum["GSE162632_EUR_All44"]["rmse_CellGemma4bit"][2]), max(0.0, p_sum["GSE162632_EUR_All44"]["rmse_CellGemma4bit"][3] - eur_m[1])),
        _ci_bounds(srows[("EUR_HeldOut", "EuroRef_MeanShift")]["rmse_top100_ci95"], eur_m[2]),
        (max(0.0, eur_m[3] - p_sum["GSE162632_EUR_All44"]["rmse_CellGemma_EquiCalib"][2]), max(0.0, p_sum["GSE162632_EUR_All44"]["rmse_CellGemma_EquiCalib"][3] - eur_m[3])),
    ]
    a_err = [
        _ci_bounds(srows[("AFR_HeldOut", "ParseGlobalPrior_Scaled")]["rmse_top100_ci95"], afr_m[0]),
        (max(0.0, afr_m[1] - p_sum["GSE162632_AFR_All45"]["rmse_CellGemma4bit"][2]), max(0.0, p_sum["GSE162632_AFR_All45"]["rmse_CellGemma4bit"][3] - afr_m[1])),
        _ci_bounds(srows[("AFR_HeldOut", "EuroRef_MeanShift")]["rmse_top100_ci95"], afr_m[2]),
        (max(0.0, afr_m[3] - p_sum["GSE162632_AFR_All45"]["rmse_CellGemma_EquiCalib"][2]), max(0.0, p_sum["GSE162632_AFR_All45"]["rmse_CellGemma_EquiCalib"][3] - afr_m[3])),
    ]
    x_a = np.arange(len(cats))
    w_a = 0.36
    b_e = ax.bar(x_a - w_a / 2, eur_m, yerr=[[e[0] for e in e_err], [e[1] for e in e_err]], capsize=2.5, width=w_a, color=DM["blue"], edgecolor="none", label="EUR Donors (n=44)")
    b_f = ax.bar(x_a + w_a / 2, afr_m, yerr=[[a[0] for a in a_err], [a[1] for a in a_err]], capsize=2.5, width=w_a, color=DM["coral"], edgecolor="none", label="AFR Donors (n=45)")
    for is_afr, bars, errs in ((False, b_e, e_err), (True, b_f, a_err)):
        for bar, err in zip(bars, errs):
            h = bar.get_height()
            dx = (-0.03 if not is_afr else 0.03) if h < 0.5 else 0.0
            ax.text(bar.get_x() + bar.get_width() / 2 + dx, h + err[1] + 0.025, f"{h:.3f}", ha="center", va="bottom", fontsize=5.3, fontweight="bold")

    ax.text(0.0, max(eur_m[0] + e_err[0][1], afr_m[0] + a_err[0][1]) + 0.14, _fmt_p_txt(disp["ParseGlobalPrior_Scaled"]["mwu_p_rmse_gap"]), ha="center", fontsize=6.0, fontweight="bold", color=DM["ink"])
    ax.text(1.0, max(eur_m[1] + e_err[1][1], afr_m[1] + a_err[1][1]) + 0.14, _fmt_p_txt(n89_tests["mwu_p_cg_rmse_afr_vs_eur"]), ha="center", fontsize=6.0, fontweight="bold", color=DM["ink"])
    ax.set_xticks(x_a)
    ax.set_xticklabels(cats, fontsize=6.0)
    ax.set_ylim(0, max(max(afr_m) + 0.45, 2.05))
    ax.set_ylabel("Top-100 DEG RMSE (95% CI)")
    ax.set_title("a  Donor-Level H1N1 Error Across N=89 Independent Donors", loc="left")
    ax.legend(frameon=False, loc="upper right", fontsize=6.2)

    # Panel B: gnomAD v4 Hudson F_ST Landscape (Strictly Tested n=24 GTEx Genes)
    ax = axes[0, 1]
    style_ax(ax, "x")
    tested_eq = [r for r in eqtl_rows if r["hudson_fst_AFR_EUR"] not in ("", None)]
    sorted_eq = sorted(tested_eq, key=lambda r: float(r["hudson_fst_AFR_EUR"]), reverse=True)[:13][::-1]
    g_lbls = [f"{r['gene']} (LOEUF {float(r['gnomad_loeuf']):.2f})" if r["gnomad_loeuf"] else r["gene"] for r in sorted_eq]
    fst_vals = [float(r["hudson_fst_AFR_EUR"]) for r in sorted_eq]
    cols_fst = [DM["coral"] if v >= 0.15 else (DM["amber"] if v >= 0.08 else DM["sky"]) for v in fst_vals]
    y_f = np.arange(len(g_lbls))
    ax.barh(y_f, fst_vals, color=cols_fst, height=0.64, edgecolor="none")
    ax.axvline(0.15, color=DM["coral"], ls="--", lw=0.85, zorder=1, label="High F_ST >= 0.15")
    for yi, v in enumerate(fst_vals):
        ax.text(v + 0.012, yi, f"{v:.3f}", va="center", fontsize=6.0, fontweight="bold",
                bbox=dict(boxstyle="square,pad=0.05", facecolor="white", edgecolor="none", alpha=0.85), zorder=3)
    ax.set_yticks(y_f)
    ax.set_yticklabels(g_lbls, fontsize=6.2)
    ax.set_xlim(0, 0.52)
    ax.set_xlabel(f"gnomAD v4 Hudson F_ST (AFR vs EUR; n={len(tested_eq)} tested, 6 NaN)")
    ax.set_title("b  Population-Differentiated cis-eQTLs in Effectors", loc="left")
    ax.legend(frameon=False, loc="lower right", fontsize=6.1)

    # Panel C: LOEUF vs 4-bit CellGemma AFR MSE with Open Markers for NaN Untested GTEx Genes
    ax = axes[1, 0]
    style_ax(ax, "both")
    cg_gene = cg4["cg4bit_gene_eqtl_audit"]
    g_map_eq = {r["gene"]: r for r in eqtl_rows}

    tx, ty, tc, tnames = [], [], [], []
    ux, uy, unames = [], [], []
    for g, m_afr in zip(cg_gene["genes"], cg_gene["mse_AFR"]):
        r = g_map_eq[g]
        lv = float(r["gnomad_loeuf"]) if r["gnomad_loeuf"] else 1.0
        fst_raw = r["hudson_fst_AFR_EUR"]
        if fst_raw not in ("", None):
            tx.append(lv)
            ty.append(float(m_afr))
            tc.append(float(fst_raw))
            tnames.append(g)
        else:
            ux.append(lv)
            uy.append(float(m_afr))
            unames.append(g)

    sc = ax.scatter(tx, ty, c=tc, cmap="viridis", s=46, edgecolors=DM["ink"], linewidths=0.5, zorder=3, label=f"Tested GTEx eQTL (n={len(tx)})")
    ax.scatter(ux, uy, facecolors="none", edgecolors=DM["coral"], linewidths=1.3, s=52, marker="o", zorder=4, label=f"Untested / F_ST=NaN (n={len(ux)})")
    cb = fig.colorbar(sc, ax=ax, pad=0.02)
    cb.set_label("Lead cis-eQTL F_ST", fontsize=6.6)
    cb.ax.tick_params(labelsize=6.0)

    # Highlight top extreme + hub genes cleanly via adjustText
    all_pts = list(zip(tx + ux, ty + uy, tnames + unames))
    top_mse_names = {nm for _, _, nm in sorted(all_pts, key=lambda t: t[1], reverse=True)[:8]} | {"STAT3", "JAK1", "IFITM1", "APOL1", "IFI44L", "STAT1"}
    lbls_c = []
    for x0, y0, nm in all_pts:
        if nm in top_mse_names:
            lbls_c.append(ax.text(x0, y0, nm, fontsize=6.1, fontweight="bold", color=DM["ink"]))
    adjust_text(lbls_c, ax=ax, arrowprops=dict(arrowstyle="-", color="#94A3B8", lw=0.6), expand=(1.15, 1.25), force_text=(0.35, 0.45))

    rho_la = cg_gene["spearman_loeuf_vs_afr_mse"]
    p_la = cg_gene["p_loeuf_vs_afr_mse"]
    rho_le = cg_gene["spearman_loeuf_vs_eur_mse"]
    rho_lr = cg_gene["spearman_loeuf_vs_afr_eur_ratio"]
    p_lr = cg_gene["p_loeuf_vs_afr_eur_ratio"]
    ax.text(
        0.98, 0.97,
        f"LOEUF vs AFR MSE: r_s={rho_la:.2f} ({_fmt_p_txt(p_la)})\nLOEUF vs EUR MSE: r_s={rho_le:.2f} | Ratio: r_s={rho_lr:.2f} ({_fmt_p_txt(p_lr)})",
        transform=ax.transAxes, ha="right", va="top", fontsize=5.5, color=DM["ink"],
        bbox=dict(boxstyle="round,pad=0.22", facecolor="white", edgecolor="none", alpha=0.88),
    )
    ax.set_xlim(0.0, 2.85)
    ax.set_ylim(-0.8, 17.5)
    ax.set_xlabel("gnomAD v4 LOEUF (Lower = More Constrained)")
    ax.set_ylabel("4-bit CellGemma AFR Gene MSE")
    ax.set_title("c  LOEUF Drives Variance in Both Ancestries (n=30)", loc="left")
    ax.legend(frameon=True, facecolor="white", edgecolor="none", framealpha=0.90, loc="upper right", bbox_to_anchor=(0.99, 0.72), fontsize=5.4)

    # Panel D: All N=57 Female IFNB1 Conditions Across All 7 Lineages (GSE96583, M=5 4-bit CellGemma + LODO + 95% CIs)
    ax = axes[1, 1]
    style_ax(ax, "x")
    meta_96 = json.loads((PAPER_DIR / "data" / "processed" / "gse96583_ifnb_meta.json").read_text(encoding="utf-8"))
    npz_96 = np.load(PAPER_DIR / "data" / "processed" / "gse96583_ifnb_sex_paired.npz", allow_pickle=True)
    D_96 = npz_96["Y_pert"] - npz_96["X_ctrl"]
    ctypes = sorted({m["cell_type"] for m in meta_96})
    st_sum = cg4["strata_summary"]

    y_ct = np.arange(len(ctypes))
    ms_ct, cg_ct, lodo_ct, eq_ct = [], [], [], []
    cg_err, eq_err = [], []
    for ct in ctypes:
        st_k = f"Female_{ct.replace(' ', '_')}"
        st_v = st_sum[st_k]
        ms_ct.append(st_v["pearson_deg100_MeanShift"][0])
        cg_ct.append(st_v["pearson_deg100_CellGemma4bit"][0])
        eq_ct.append(st_v["pearson_deg100_CellGemma_EquiCalib"][0])
        cg_err.append((max(0.0, st_v["pearson_deg100_CellGemma4bit"][0] - st_v["pearson_deg100_CellGemma4bit"][2]), max(0.0, st_v["pearson_deg100_CellGemma4bit"][3] - st_v["pearson_deg100_CellGemma4bit"][0])))
        eq_err.append((max(0.0, st_v["pearson_deg100_CellGemma_EquiCalib"][0] - st_v["pearson_deg100_CellGemma_EquiCalib"][2]), max(0.0, st_v["pearson_deg100_CellGemma_EquiCalib"][3] - st_v["pearson_deg100_CellGemma_EquiCalib"][0])))
        # Also Cell-Type LODO MeanShift directly
        idxs = [i for i, m in enumerate(meta_96) if m["cell_type"] == ct]
        r_lc = []
        for i in idxs:
            don_i = meta_96[i]["donor_id"]
            tr_all = [j for j, mj in enumerate(meta_96) if mj["donor_id"] != don_i]
            top100 = np.argsort(np.abs(D_96[tr_all].mean(axis=0)))[::-1][:100]
            oth_ct = [j for j in tr_all if meta_96[j]["cell_type"] == ct]
            r_lc.append(float(np.corrcoef(D_96[i, top100], D_96[oth_ct].mean(axis=0)[top100])[0, 1]))
        lodo_ct.append(float(np.mean(r_lc)))

    h_ct = 0.25
    ax.barh(y_ct - h_ct, ms_ct, height=h_ct, color=DM["amber"], edgecolor="none", label="Dong Global Prior")
    ax.barh(y_ct, cg_ct, xerr=[[e[0] for e in cg_err], [e[1] for e in cg_err]], capsize=2, height=h_ct, color=DM["violet"], alpha=0.8, edgecolor="none", label="4-bit CellGemma (M=5)")
    ax.barh(y_ct + h_ct, eq_ct, xerr=[[e[0] for e in eq_err], [e[1] for e in eq_err]], capsize=2, height=h_ct, color=DM["emerald"], edgecolor="none", label="CellGemma + EquiCalib")
    ax.plot(lodo_ct, y_ct + h_ct, "D", color=DM["ink"], ms=3.5, zorder=5, label="Cell-Type LODO MS")
    for yi, (ve, err) in enumerate(zip(eq_ct, eq_err)):
        ax.text(ve + err[1] + 0.012, yi + h_ct, f"{ve:.2f}", va="center", fontsize=5.8, fontweight="bold", color=DM["emerald"])
    ax.set_yticks(y_ct)
    ax.set_yticklabels([f"{ct}\n(n={sum(1 for m in meta_96 if m['cell_type']==ct)})" for ct in ctypes], fontsize=6.2)
    ax.set_xlim(0.35, 1.15)
    ax.set_ylim(-0.6, 9.15)
    ax.set_xlabel("Top-100 DEG Pearson Delta (Female IFNB1, N=57, 95% CI)")
    ax.set_title("d  Female Myeloid-Lymphoid Divergence (All N=57)", loc="left")
    ax.legend(frameon=False, loc="upper left", ncol=2, fontsize=5.4)

    save_both(fig, "fig3_ancestry_sex_eqtl_disparities")


def make_fig4() -> None:
    h1_rows = list(csv.DictReader((RES_DIR / "table_h1_randolph_ancestry_calibration.csv").open(encoding="utf-8")))
    bench = json.loads((RES_DIR / "empirical_benchmark_summary.json").read_text(encoding="utf-8"))
    cg4 = json.loads((RES_DIR / "cellgemma_4bit_empirical_audit.json").read_text(encoding="utf-8"))

    fig, axes = plt.subplots(2, 2, figsize=(7.2, 6.35), constrained_layout=True)

    afr_map = {r["method"]: r for r in h1_rows if r["group"] == "AFR_HeldOut"}
    eur_map = {r["method"]: r for r in h1_rows if r["group"] == "EUR_HeldOut"}
    eq_ab = bench["H1_ancestry_eqtl"]["eqtl_ablation"]

    def _ci_tuple(r: dict, col: str) -> tuple[float, float, float]:
        mu = float(r[f"{col}_mean"])
        lo, hi = [float(x) for x in r[f"{col}_ci95"].strip("[]").split(",")]
        return mu, max(0.0, mu - lo), max(0.0, hi - mu)

    # Panel A: Few-Shot Sample Efficiency (n=45 AFR donors) CohortEB_NoEQTL vs EquiCalib_GTExEQTL
    ax = axes[0, 0]
    style_ax(ax, "y")
    ks = [0, 4, 8, 16]
    noeq_keys = ["DonorTone_Ridge_K0", "CohortEB_NoEQTL_K4", "CohortEB_NoEQTL_K8", "CohortEB_NoEQTL_K16"]
    eqtl_keys = ["DonorTone_Ridge_K0", "EquiCalib_GTExEQTL_K4", "EquiCalib_GTExEQTL_K8", "EquiCalib_GTExEQTL_K16"]

    y_no, lo_no, hi_no = zip(*[_ci_tuple(afr_map[k], "rmse_top100") for k in noeq_keys])
    y_eq, lo_eq, hi_eq = zip(*[_ci_tuple(afr_map[k], "rmse_top100") for k in eqtl_keys])

    ax.axhline(float(afr_map["EuroRef_MeanShift"]["rmse_top100_mean"]), color=DM["slate"], ls="--", lw=1.0, label="EuroRef MeanShift (0.3510)")
    ax.axhline(float(afr_map["EuroRef_ShrinkageAlpha50"]["rmse_top100_mean"]), color=DM["amber"], ls=":", lw=1.2, label="Alpha=50 Shrinkage (0.3472)")
    ax.errorbar(np.array(ks) - 0.18, y_no, yerr=[lo_no, hi_no], fmt="--s", color=DM["sky"], lw=1.4, ms=4.5, capsize=2.5, label="CohortEB (No eQTL)")
    ax.errorbar(np.array(ks) + 0.18, y_eq, yerr=[lo_eq, hi_eq], fmt="-o", color=DM["emerald"], lw=1.8, ms=5.0, capsize=3.0, label="EquiCalib (GTEx eQTL + F_ST)")

    for kv, yv in zip(ks, y_eq):
        ax.annotate(f"{yv:.4f}", (kv + 0.18, yv), xytext=(5, -10), textcoords="offset points", fontsize=6.0, fontweight="bold", color=DM["emerald"])
    ax.text(0.97, 0.06, f"K=16 vs MeanShift: {_fmt_p_txt(eq_ab['K16']['wilcoxon_p_eqtl_vs_meanshift'])}\nK=8 eQTL vs NoEQTL: {_fmt_p_txt(eq_ab['K8']['wilcoxon_p_eqtl_vs_noeqtl'])}", transform=ax.transAxes, ha="right", va="bottom", fontsize=5.7, color=DM["ink"])
    ax.set_xticks(ks)
    ax.set_xticklabels(["K=0\nTone", "K=4\nDonors", "K=8\nDonors", "K=16\nDonors"], fontsize=6.6)
    ax.set_xlim(-1.5, 19.5)
    ax.set_ylim(0.24, 0.505)
    ax.set_ylabel("Held-Out AFR Top-100 DEG RMSE (95% CI)")
    ax.set_title("a  Few-Shot AFR Calibration Curve (n=45 Donors)", loc="left")
    ax.legend(frameon=True, facecolor="white", edgecolor="none", framealpha=0.92, loc="upper left", ncol=2, fontsize=5.5)

    # Panel B: OLS Calibration Slope Alignment (with 95% CIs)
    ax = axes[0, 1]
    style_ax(ax, "x")
    m_order = [
        ("ParseGlobalPrior_Scaled", "ParseGlobal Scaled"),
        ("EuroRef_MeanShift", "EuroRef MeanShift"),
        ("EuroRef_ShrinkageAlpha50", "Alpha=50 Shrinkage"),
        ("DonorTone_Ridge_K0", "EquiCalib K=0 Tone"),
        ("EquiCalib_GTExEQTL_K8", "EquiCalib K=8 eQTL"),
        ("EquiCalib_GTExEQTL_K16", "EquiCalib K=16 eQTL"),
    ]
    y_m = np.arange(len(m_order))[::-1]
    ax.axvline(1.0, color=DM["ink"], ls="--", lw=1.0, label="Ideal = 1.00")
    s_e, elo_e, ehi_e = zip(*[_ci_tuple(eur_map[k], "calib_slope") for k, _ in m_order])
    s_a, elo_a, ehi_a = zip(*[_ci_tuple(afr_map[k], "calib_slope") for k, _ in m_order])
    ax.errorbar(s_e, y_m + 0.13, xerr=[elo_e, ehi_e], fmt="s", color=DM["blue"], ms=4.8, capsize=2.2, label="EUR (n=44)")
    ax.errorbar(s_a, y_m - 0.13, xerr=[elo_a, ehi_a], fmt="o", color=DM["coral"], ms=4.8, capsize=2.2, label="AFR (n=45)")
    for yi, va in enumerate(s_a):
        ax.text(va + ehi_a[yi] + 0.015, y_m[yi] - 0.13, f"{va:.3f}", va="center", fontsize=6.0, fontweight="bold", color=DM["coral"])
    ax.set_yticks(y_m)
    ax.set_yticklabels([lbl for _, lbl in m_order], fontsize=6.5)
    ax.set_xlim(0.38, 1.24)
    ax.set_xlabel("OLS Calibration Slope (Observed / Predicted; 95% CI)")
    ax.set_title("b  Calibration Slope Alignment Across N=89 Donors", loc="left")
    ax.legend(frameon=False, loc="lower left", fontsize=6.0)

    # Panel C: Both Genome-Wide (19,722) & Top-100 DEG Pearson Delta Across N=198 M=5 4-Bit Audit
    ax = axes[1, 0]
    style_ax(ax, "y")
    p_sum = cg4["panel_summary"]
    pan_keys = [
        ("GSE162632_AFR_All45", "H1N1 AFR\n(N=45)"),
        ("GSE162632_EUR_All44", "H1N1 EUR\n(N=44)"),
        ("GSE96583_Female_IFNB1_All57", "Female IFNB1\n(N=57)"),
        ("ClinPerturb_Clean_Paired_All29", "Clean Paired\n(n=29)"),
        ("Clinical_Unpaired_Disjoint_All16", f"Disjoint Class II\n(n={p_sum['Clinical_Unpaired_Disjoint_All16']['n_conditions']})"),
    ]
    x_st = np.arange(len(pan_keys))
    w4 = 0.19
    cg100 = [p_sum[k]["pearson_deg100_CellGemma4bit"] for k, _ in pan_keys]
    eq100 = [p_sum[k]["pearson_deg100_CellGemma_EquiCalib"] for k, _ in pan_keys]
    cggw = [p_sum[k]["pearson_gw_CellGemma4bit"] for k, _ in pan_keys]
    eqgw = [p_sum[k]["pearson_gw_CellGemma_EquiCalib"] for k, _ in pan_keys]

    def _ye(lst):
        return ([max(0.0, c[0] - c[2]) for c in lst], [max(0.0, c[3] - c[0]) for c in lst])

    ax.bar(x_st - 1.5 * w4, [c[0] for c in cg100], yerr=_ye(cg100), capsize=1.8, width=w4, color=DM["amber"], edgecolor="none", label="CG 4-bit (Top-100)")
    b_e1 = ax.bar(x_st - 0.5 * w4, [c[0] for c in eq100], yerr=_ye(eq100), capsize=1.8, width=w4, color=DM["blue"], edgecolor="none", label="+EquiCalib (Top-100)")
    ax.bar(x_st + 0.5 * w4, [c[0] for c in cggw], yerr=_ye(cggw), capsize=1.8, width=w4, color=DM["coral"], alpha=0.75, edgecolor="none", label="CG 4-bit (GW 19.7k)")
    ax.bar(x_st + 1.5 * w4, [c[0] for c in eqgw], yerr=_ye(eqgw), capsize=1.8, width=w4, color=DM["emerald"], edgecolor="none", label="+EquiCalib (GW 19.7k)")
    ax.axhline(0, color=DM["ink"], lw=0.7)
    for bar, ci in zip(b_e1, eq100):
        ax.text(bar.get_x() + bar.get_width() / 2, max(0.0, ci[0]) + max(0.0, ci[3] - ci[0]) + 0.02, f"{ci[0]:.2f}", ha="center", va="bottom", fontsize=5.6, fontweight="bold", color=DM["blue"])
    ax.set_xticks(x_st)
    ax.set_xticklabels([lbl for _, lbl in pan_keys], fontsize=5.6)
    ax.set_ylim(-0.18, 1.30)
    ax.set_ylabel("Pearson Delta (95% CI)")
    ax.set_title(f"c  Top-100 & Genome-Wide Pearson (N={cg4['n_total_evaluated']}, M=5)", loc="left")
    ax.legend(frameon=False, loc="upper right", fontsize=5.3, ncol=2)

    # Panel D: Directional Sign Error Reduction with 95% CIs
    ax = axes[1, 1]
    style_ax(ax, "y")
    s_cg = [p_sum[k]["sign_err_CellGemma4bit"] for k, _ in pan_keys]
    s_eq = [p_sum[k]["sign_err_CellGemma_EquiCalib"] for k, _ in pan_keys]
    w2 = 0.36
    b1 = ax.bar(x_st - w2 / 2, [100 * c[0] for c in s_cg], yerr=[[100 * max(0.0, c[0] - c[2]) for c in s_cg], [100 * max(0.0, c[3] - c[0]) for c in s_cg]], capsize=2.2, width=w2, color=DM["coral"], edgecolor="none", label="4-bit CellGemma (M=5)")
    b2 = ax.bar(x_st + w2 / 2, [100 * c[0] for c in s_eq], yerr=[[100 * max(0.0, c[0] - c[2]) for c in s_eq], [100 * max(0.0, c[3] - c[0]) for c in s_eq]], capsize=2.2, width=w2, color=DM["emerald"], edgecolor="none", label="CellGemma + EquiCalib")
    for is_eq, bars, ci_l in ((False, b1, s_cg), (True, b2, s_eq)):
        for bar, ci in zip(bars, ci_l):
            h = 100 * ci[0]
            eu = 100 * max(0.0, ci[3] - ci[0])
            dx = (-0.04 if not is_eq else 0.04) if h >= 35.0 else 0.0
            ax.text(bar.get_x() + bar.get_width() / 2 + dx, h + eu + 1.0, f"{h:.1f}%", ha="center", va="bottom", fontsize=5.4, fontweight="bold")
    ax.set_xticks(x_st)
    ax.set_xticklabels([lbl for _, lbl in pan_keys], fontsize=5.6)
    ax.set_ylim(0, 70)
    ax.set_ylabel("Directional LFC Sign Error (%, 95% CI)")
    ax.set_title("d  Reduction in False-Direction LFC Predictions", loc="left")
    ax.legend(frameon=False, loc="upper left", fontsize=6.0)

    save_both(fig, "fig4_donor_tone_calibration_curves")


def _b64_font(ttf_name: str) -> str:
    p = FONT_DIR / ttf_name
    return base64.b64encode(p.read_bytes()).decode("ascii") if p.exists() else ""


def make_fig5_playwright() -> None:
    """Render Figure 5 via Playwright HTML5 + CSS Grid + inline SVG + DM Sans @font-face -> PDFium PDF + 300 DPI PNG."""
    import pypdfium2 as pdfium
    from playwright.sync_api import sync_playwright

    bench = json.loads((RES_DIR / "empirical_benchmark_summary.json").read_text(encoding="utf-8"))
    cg4 = json.loads((RES_DIR / "cellgemma_4bit_empirical_audit.json").read_text(encoding="utf-8"))
    cen = json.loads((RES_DIR / "cell_line_census_summary.json").read_text(encoding="utf-8"))

    p_sum = cg4["panel_summary"]
    cg_g = cg4["cg4bit_gene_eqtl_audit"]
    by_des = bench["H2_H3_clinical"]["by_design"]
    t_b = cen["tier_b_tahoe_100m_weighted"]

    # Top 8 high-variance genes by EquiCalib AFR MSE reduction (purely empirical!)
    diffs = []
    for g, m_raw, m_eq in zip(cg_g["genes"], cg_g["mse_AFR"], cg_g["mse_AFR_EquiCalib"]):
        if m_raw >= 0.50:
            pct = 100.0 * (m_raw - m_eq) / max(m_raw, 1e-6)
            diffs.append((g, pct, m_raw, m_eq))
    top_diffs = sorted(diffs, key=lambda t: t[2], reverse=True)[:7]

    # Empirical ablation summary metrics (Panel b)
    afr_cg_r = p_sum["GSE162632_AFR_All45"]["pearson_deg100_CellGemma4bit"][0]
    afr_eq_r = p_sum["GSE162632_AFR_All45"]["pearson_deg100_CellGemma_EquiCalib"][0]
    afr_cg_gw = p_sum["GSE162632_AFR_All45"]["pearson_gw_CellGemma4bit"][0]
    afr_eq_gw = p_sum["GSE162632_AFR_All45"]["pearson_gw_CellGemma_EquiCalib"][0]
    afr_cg_rmse = p_sum["GSE162632_AFR_All45"]["rmse_CellGemma4bit"][0]
    afr_eq_rmse = p_sum["GSE162632_AFR_All45"]["rmse_CellGemma_EquiCalib"][0]
    afr_rmse_drop_pct = 100.0 * (afr_cg_rmse - afr_eq_rmse) / max(afr_cg_rmse, 1e-6)

    ifnb_cg_r = p_sum["GSE96583_Female_IFNB1_All57"]["pearson_deg100_CellGemma4bit"][0]
    ifnb_eq_r = p_sum["GSE96583_Female_IFNB1_All57"]["pearson_deg100_CellGemma_EquiCalib"][0]
    clin_cg_r = p_sum["ClinPerturb_Clean_Paired_All29"]["pearson_deg100_CellGemma4bit"][0]
    clin_eq_r = p_sum["ClinPerturb_Clean_Paired_All29"]["pearson_deg100_CellGemma_EquiCalib"][0]

    w1_c1_ti = by_des["Paired_Longitudinal_Class_I"]["rel_w1_ConfoundedTISCH_ci95"][0]
    w1_c1_eq = by_des["Paired_Longitudinal_Class_I"]["rel_w1_EquiCalib_ci95"][0]
    w1_c3_ti = by_des["InfusionProduct_Artifact_Class_III"]["rel_w1_ConfoundedTISCH_ci95"][0]

    font_reg = _b64_font("DMSans-Regular.ttf")
    font_med = _b64_font("DMSans-Medium.ttf")
    font_bold = _b64_font("DMSans-Bold.ttf")

    gene_bars_html = ""
    max_mse = max(d[2] for d in top_diffs) if top_diffs else 1.0
    for g, pct, mr, me in top_diffs:
        w_raw = 100.0 * mr / max_mse
        w_eq = 100.0 * me / max_mse
        gene_bars_html += f"""
        <div class="gbar-row">
          <div class="gbar-name">{html.escape(g)}</div>
          <div class="gbar-tracks">
            <div class="gbar-raw" style="width:{w_raw:.1f}%"></div>
            <div class="gbar-eq" style="width:{w_eq:.1f}%"></div>
          </div>
          <div class="gbar-val">{mr:.2f} &rarr; <b>{me:.2f}</b> <span class="pct-pill">-{pct:.1f}%</span></div>
        </div>"""

    ablation_rows = [
        ("H1N1 AFR Top-100 r (N=45)", f"{afr_cg_r:+.3f}", f"{afr_eq_r:+.3f}", max(0.0, afr_cg_r), max(0.0, afr_eq_r), "#2563EB"),
        ("H1N1 AFR GW-19.7k r (N=45)", f"{afr_cg_gw:+.3f}", f"{afr_eq_gw:+.3f}", max(0.0, afr_cg_gw), max(0.0, afr_eq_gw), "#059669"),
        ("Female IFNB1 Top-100 r (N=57)", f"{ifnb_cg_r:+.3f}", f"{ifnb_eq_r:+.3f}", max(0.0, ifnb_cg_r), max(0.0, ifnb_eq_r), "#7C3AED"),
        ("ClinPerturb-Clean Paired r (n=29)", f"{clin_cg_r:+.3f}", f"{clin_eq_r:+.3f}", max(0.0, clin_cg_r), max(0.0, clin_eq_r), "#2563EB"),
    ]
    abl_html = ""
    for lbl, v0, v1, p0, p1, col in ablation_rows:
        abl_html += f"""
        <div class="abl-row">
          <div class="abl-meta"><span>{html.escape(lbl)}</span><span class="abl-nums">{v0} &rarr; <b style="color:{col}">{v1}</b></span></div>
          <div class="abl-track">
            <div class="abl-fill-0" style="width:{min(100, p0*100):.1f}%"></div>
            <div class="abl-fill-1" style="width:{min(100, p1*100):.1f}%; background:{col}"></div>
          </div>
        </div>"""

    html_str = f"""<!doctype html>
<html>
<head>
<meta charset="utf-8">
<style>
  @page {{ size: 7.2in 6.1in; margin: 0; }}
  @font-face {{ font-family: 'DM Sans'; font-weight: 400; src: url(data:font/ttf;base64,{font_reg}) format('truetype'); }}
  @font-face {{ font-family: 'DM Sans'; font-weight: 500; src: url(data:font/ttf;base64,{font_med}) format('truetype'); }}
  @font-face {{ font-family: 'DM Sans'; font-weight: 700; src: url(data:font/ttf;base64,{font_bold}) format('truetype'); }}
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  body {{
    width: 7.2in; height: 6.1in;
    font-family: 'DM Sans', sans-serif;
    color: #0F172A; background: #FFFFFF;
    padding: 12px 14px;
    display: flex; flex-direction: column; gap: 10px;
  }}
  .panel-title {{
    font-size: 8.6pt; font-weight: 700; color: #0F172A;
    letter-spacing: -0.01em; margin-bottom: 5px;
    display: flex; align-items: center; gap: 5px; white-space: nowrap;
  }}
  .panel-tag {{ font-size: 8.5pt; font-weight: 700; color: #2563EB; }}
  .flow-wrap {{
    display: grid; grid-template-columns: 1fr 16px 1fr 16px 1fr 16px 1fr;
    align-items: stretch;
  }}
  .stage-card {{
    border-radius: 7px; padding: 8px 9px; border: 1px solid #E2E8F0;
    display: flex; flex-direction: column; gap: 4px;
  }}
  .s1 {{ background: #EFF6FF; border-color: #BFDBFE; }}
  .s2 {{ background: #FFFBEB; border-color: #FDE68A; }}
  .s3 {{ background: #ECFDF5; border-color: #A7F3D0; }}
  .s4 {{ background: #F5F3FF; border-color: #DDD6FE; }}
  .st-head {{ font-size: 7.6pt; font-weight: 700; line-height: 1.2; }}
  .st-sub {{ font-size: 6.4pt; font-weight: 700; text-transform: uppercase; letter-spacing: 0.04em; opacity: 0.85; }}
  .st-list {{ font-size: 6.4pt; line-height: 1.35; color: #1E293B; padding-left: 10px; }}
  .st-list li {{ margin-bottom: 2px; }}
  .arrow-col {{ display: flex; align-items: center; justify-content: center; }}
  .bottom-grid {{
    display: grid; grid-template-columns: 1.03fr 0.97fr; gap: 12px; flex: 1; min-height: 0;
  }}
  .sub-panel {{
    border: 1px solid #E2E8F0; border-radius: 8px; padding: 9px 10px; background: #FAFBFD;
    display: flex; flex-direction: column; justify-content: space-between;
  }}
  .kpi-strip {{
    display: grid; grid-template-columns: repeat(3, 1fr); gap: 6px; margin-bottom: 6px;
  }}
  .kpi-box {{
    background: #FFFFFF; border: 1px solid #E2E8F0; border-radius: 6px; padding: 5px 6px;
  }}
  .kpi-lbl {{ font-size: 5.9pt; color: #475569; font-weight: 500; }}
  .kpi-num {{ font-size: 9.8pt; font-weight: 700; color: #0F172A; margin-top: 1px; }}
  .kpi-note {{ font-size: 5.6pt; color: #059669; font-weight: 700; }}
  .abl-list {{ display: flex; flex-direction: column; gap: 6px; }}
  .abl-row {{ display: flex; flex-direction: column; gap: 2.5px; }}
  .abl-meta {{ display: flex; justify-content: space-between; font-size: 6.4pt; font-weight: 500; color: #1E293B; }}
  .abl-track {{ position: relative; height: 9px; background: #E2E8F0; border-radius: 4px; overflow: hidden; }}
  .abl-fill-0 {{ position: absolute; top: 0; left: 0; height: 100%; background: #94A3B8; opacity: 0.7; z-index: 2; border-right: 1.5px solid #0F172A; }}
  .abl-fill-1 {{ position: absolute; top: 0; left: 0; height: 100%; opacity: 0.92; z-index: 1; }}
  .gbar-list {{ display: flex; flex-direction: column; gap: 5px; margin-top: 2px; }}
  .gbar-row {{ display: grid; grid-template-columns: 44px 1fr 84px; align-items: center; gap: 5px; font-size: 6.2pt; }}
  .gbar-name {{ font-weight: 700; color: #0F172A; text-align: right; }}
  .gbar-tracks {{ position: relative; height: 10px; background: #E2E8F0; border-radius: 3px; overflow: hidden; }}
  .gbar-raw {{ position: absolute; top: 0; left: 0; height: 5px; background: #E11D48; border-radius: 2px; }}
  .gbar-eq {{ position: absolute; bottom: 0; left: 0; height: 5px; min-width: 3px; background: #059669; border-radius: 2px; }}
  .gbar-val {{ font-size: 5.9pt; color: #334155; white-space: nowrap; }}
  .pct-pill {{ background: #DCFCE7; color: #166534; font-weight: 700; padding: 0 3px; border-radius: 3px; font-size: 5.5pt; }}
  .legend-row {{ display: flex; gap: 10px; font-size: 5.8pt; color: #475569; margin-top: 3px; align-items: center; }}
  .dot {{ display: inline-block; width: 7px; height: 7px; border-radius: 2px; margin-right: 3px; }}
  .foot-note {{ font-size: 5.7pt; color: #64748B; border-top: 1px solid #E2E8F0; padding-top: 4px; margin-top: 4px; }}
</style>
</head>
<body>
  <div>
    <div class="panel-title"><span class="panel-tag">a</span><span>ClinPerturb-Clean &amp; EquiCalib Equitable Precision Deployment Architecture (Zero LLM Retraining)</span></div>
    <div class="flow-wrap">
      <div class="stage-card s1">
        <div class="st-sub" style="color:#1D4ED8">Stage 1 &middot; Audit Gate</div>
        <div class="st-head">ClinPerturb-Clean Cohort Quarantine</div>
        <ul class="st-list">
          <li>Exclude Class III surrogates (<b>74.8%</b> Train cells: NL lung, CAR-T IP)</li>
          <li>Deduplicate leaked donors across GEO (<code>su010</code>: <b>40.3%</b> SCC)</li>
          <li>Unfiltered <code>XIST/chrY</code> sex &amp; 3-tier SNP ancestry</li>
        </ul>
      </div>
      <div class="arrow-col"><svg width="14" height="14" viewBox="0 0 14 14"><path d="M1 7h10M8 3l4 4-4 4" stroke="#475569" stroke-width="1.6" fill="none" stroke-linecap="round" stroke-linejoin="round"/></svg></div>
      <div class="stage-card s2">
        <div class="st-sub" style="color:#B45309">Stage 2 &middot; Baseline-Only Prior</div>
        <div class="st-head">Donor Baseline Tone Conditioning (K=0)</div>
        <ul class="st-list">
          <li>Extract 12-gene sentinel ISG tone <i>T<sub>d</sub></i> from unperturbed <i>x</i><sub>ctrl</sub></li>
          <li>Fit ceiling saturation &beta;<sub>g</sub> &amp; tone &eta;<sub>g</sub> via ridge (&lambda;=8)</li>
          <li>Counteracts Stage-2 &alpha;=50 over-shrinkage</li>
        </ul>
      </div>
      <div class="arrow-col"><svg width="14" height="14" viewBox="0 0 14 14"><path d="M1 7h10M8 3l4 4-4 4" stroke="#475569" stroke-width="1.6" fill="none" stroke-linecap="round" stroke-linejoin="round"/></svg></div>
      <div class="stage-card s3">
        <div class="st-sub" style="color:#047857">Stage 3 &middot; Genetics EB</div>
        <div class="st-head">GTEx V10 + gnomAD F<sub>ST</sub> Shrinkage (K&ge;4)</div>
        <ul class="st-list">
          <li>Posterior weight <i>w<sub>g</sub></i>(<i>K</i>) = <i>K</i>&tau;<sub>g</sub><sup>2</sup> / (<i>K</i>&tau;<sub>g</sub><sup>2</sup>+&sigma;<sub>g</sub><sup>2</sup>)</li>
          <li>Modulates &tau;<sub>g</sub><sup>2</sup> by GTEx cis-eQTL &sigma;<sub>eqtl</sub><sup>2</sup>(1+F<sub>ST</sub>)</li>
          <li>Keeps constrained hubs anchored (LOEUF&lt;0.5)</li>
        </ul>
      </div>
      <div class="arrow-col"><svg width="14" height="14" viewBox="0 0 14 14"><path d="M1 7h10M8 3l4 4-4 4" stroke="#475569" stroke-width="1.6" fill="none" stroke-linecap="round" stroke-linejoin="round"/></svg></div>
      <div class="stage-card s4">
        <div class="st-sub" style="color:#6D28D9">Stage 4 &middot; Calibrated Output</div>
        <div class="st-head">4-Bit CellGemma + EquiCalib Residual</div>
        <ul class="st-list">
          <li>Blend calibrated baseline + damped M=5 LLM residual (&gamma;&isin;[0.2,0.25])</li>
          <li>AFR H1N1 RMSE cut <b>-{afr_rmse_drop_pct:.1f}%</b> ({afr_cg_rmse:.2f}&rarr;{afr_eq_rmse:.2f})</li>
          <li>Restores Class I paired <i>W</i><sub>1</sub> to <b>{w1_c1_eq:.3f}x</b> CC</li>
        </ul>
      </div>
    </div>
  </div>

  <div class="bottom-grid">
    <div class="sub-panel">
      <div>
        <div class="panel-title"><span class="panel-tag">b</span><span>Empirical Ablation Across M=5 4-Bit Audit (N={cg4['n_total_evaluated']})</span></div>
        <div class="kpi-strip">
          <div class="kpi-box">
            <div class="kpi-lbl">Tahoe EUR Vol.</div>
            <div class="kpi-num">{t_b['discrete_majority_pct']['EUR']:.1f}%</div>
            <div class="kpi-note" style="color:#E11D48">{t_b['continuous_all_weighted_pct']['AMR']:.2f}% AMR &middot; {t_b['continuous_all_weighted_pct']['SAS']:.2f}% SAS</div>
          </div>
          <div class="kpi-box">
            <div class="kpi-lbl">AFR H1N1 RMSE</div>
            <div class="kpi-num">-{afr_rmse_drop_pct:.1f}%</div>
            <div class="kpi-note">{afr_cg_rmse:.3f} &rarr; {afr_eq_rmse:.3f}</div>
          </div>
          <div class="kpi-box">
            <div class="kpi-lbl">Class I Rel. W<sub>1</sub></div>
            <div class="kpi-num">{w1_c1_ti:.3f}x &rarr; {w1_c1_eq:.3f}x</div>
            <div class="kpi-note">vs {w1_c3_ti:.3f}x Class III IP</div>
          </div>
        </div>
        <div class="abl-list">{abl_html}</div>
      </div>
      <div class="foot-note">Gray vertical marker = zero-shot 4-bit CellGemma (M=5 rollouts); colored bar = CellGemma + EquiCalib.</div>
    </div>

    <div class="sub-panel">
      <div>
        <div class="panel-title"><span class="panel-tag">c</span><span>AFR Gene-Level MSE Drop (4-Bit H1N1, n=45)</span></div>
        <div class="gbar-list">{gene_bars_html}</div>
      </div>
      <div>
        <div class="legend-row">
          <span><span class="dot" style="background:#E11D48"></span>4-bit CellGemma AFR MSE</span>
          <span><span class="dot" style="background:#059669"></span>+ EquiCalib (K=8 Out-of-Fold AFR MSE)</span>
        </div>
        <div class="foot-note">Top 7 panel effectors by baseline 4-bit CellGemma AFR MSE across all N=45 independent African-ancestry donors.</div>
      </div>
    </div>
  </div>
</body>
</html>
"""
    html_path = FIG_DIR / "fig5_render.html"
    html_path.write_text(html_str, encoding="utf-8")

    pdf_path = FIG_DIR / "fig5_equitable_calibration_framework.pdf"
    png_path = FIG_DIR / "fig5_equitable_calibration_framework.png"
    with sync_playwright() as p:
        browser = None
        for kwargs in ({"headless": True}, {"channel": "msedge", "headless": True}, {"channel": "chrome", "headless": True}):
            try:
                browser = p.chromium.launch(**kwargs)
                break
            except Exception:
                continue
        if browser is None:
            raise RuntimeError("Could not launch headless Chromium/Edge via Playwright.")
        page = browser.new_page()
        page.goto(html_path.resolve().as_uri(), wait_until="load")
        page.evaluate("document.fonts.ready")
        page.pdf(path=str(pdf_path), print_background=True, prefer_css_page_size=True)
        browser.close()

    doc = pdfium.PdfDocument(str(pdf_path))
    pil_img = doc[0].render(scale=300.0 / 72.0).to_pil()
    pil_img.save(png_path, dpi=(300, 300))
    doc.close()
    print("Saved fig5_equitable_calibration_framework.pdf & .png via Playwright+PDFium!")


def main() -> None:
    make_fig1()
    make_fig2()
    make_fig3()
    make_fig4()
    make_fig5_playwright()
    print("ALL 5 DEEPMIND-UI FIGURES GENERATED SUCCESSFULLY!")


if __name__ == "__main__":
    main()
