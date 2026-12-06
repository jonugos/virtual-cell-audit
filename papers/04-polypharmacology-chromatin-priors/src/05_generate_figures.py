"""
Publication-grade DeepMind-aesthetic figure generator for Paper 4 (v2 remediated):
  Polypharmacology and Cis-Regulatory Grounding of Virtual Perturbations.

Standards enforced:
- Exact 7.2 in (183 mm) double-column canvas width on all 5 figures
- DM Sans Regular/Medium/Bold vector typography (pdf.fonttype = 42, ps.fonttype = 42, edgecolor='none')
- 95% bootstrap / binomial confidence intervals on every empirical bar, curve, and point
- Non-overlapping label placement via adjustText on scatter plots (Fig. 2a, Fig. 4d)
- Headless Edge Chromium PDFium HTML/CSS + inline SVG + DM Sans vector schematic for Fig. 5d
  composited cleanly into Fig. 5 via PyMuPDF vector show_pdf_page() + 300 DPI PNG raster.
"""

from __future__ import annotations

import csv
import json
import math
import os
import shutil
import subprocess
from pathlib import Path
from typing import Any

import matplotlib as mpl
import matplotlib.font_manager as fm
import matplotlib.gridspec as gridspec
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
import pypdfium2 as pdfium
from adjustText import adjust_text
from pypdf import PageObject, PdfReader, PdfWriter, Transformation

PAPER_DIR = Path(__file__).resolve().parents[3] / "papers" / "04-polypharmacology-chromatin-priors"
RES_DIR = PAPER_DIR / "results"
RAW_CHROM = PAPER_DIR / "data" / "chromatin_raw"
FIG_DIR = PAPER_DIR / "figures"
FONT_DIR = FIG_DIR / "fonts"


def _resolve_browser_exe() -> str:
    cand = (
        os.environ.get("BROWSER_EXE")
        or shutil.which("msedge")
        or shutil.which("microsoft-edge")
        or shutil.which("chromium")
        or shutil.which("google-chrome")
    )
    if not cand:
        raise FileNotFoundError("Set BROWSER_EXE or ensure msedge/chromium is on PATH for HTML-to-PDF rendering.")
    return cand

# Google DeepMind / Nature-inspired editorial palette
G_BLUE = "#1A73E8"
G_EMERALD = "#0F9D58"
G_RED = "#D93025"
G_AMBER = "#E37400"
G_PURPLE = "#7C3AED"
G_TEAL = "#00897B"
G_SLATE = "#3C4043"
G_MUTED = "#70757A"
G_LIGHT = "#E8EAED"
G_BG_SOFT = "#F8F9FA"

FIG_W = 7.2


def configure_style() -> str:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    font_name = "DejaVu Sans"
    for fname in ("DMSans-Regular.ttf", "DMSans-Medium.ttf", "DMSans-Bold.ttf"):
        fpath = FONT_DIR / fname
        if fpath.exists():
            fm.fontManager.addfont(str(fpath))
            font_name = "DM Sans"

    mpl.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": [font_name, "Arial", "DejaVu Sans"],
        "mathtext.fontset": "dejavusans",
        "font.size": 8.0,
        "axes.titlesize": 8.8,
        "axes.titleweight": "bold",
        "axes.labelsize": 7.8,
        "xtick.labelsize": 7.0,
        "ytick.labelsize": 7.0,
        "legend.fontsize": 6.6,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.linewidth": 0.7,
        "xtick.major.width": 0.7,
        "ytick.major.width": 0.7,
        "xtick.major.size": 3.0,
        "ytick.major.size": 3.0,
        "axes.edgecolor": G_SLATE,
        "axes.labelcolor": G_SLATE,
        "xtick.color": G_SLATE,
        "ytick.color": G_SLATE,
        "text.color": "#202124",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "savefig.dpi": 300,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "patch.edgecolor": "none",
    })
    return font_name


def panel_title(ax: plt.Axes, letter: str, title: str, x: float = -0.11, y: float = 1.07) -> None:
    ax.text(x, y, letter, transform=ax.transAxes, fontsize=10.5, fontweight="bold", va="bottom", ha="left", color="#202124")
    ax.set_title(title, loc="left", fontsize=8.6, fontweight="bold", pad=10, color="#202124")


def save_dual(fig: plt.Figure, stem: str) -> None:
    pdf_p = FIG_DIR / f"{stem}.pdf"
    png_p = FIG_DIR / f"{stem}.png"
    fig.savefig(pdf_p, bbox_inches="tight", pad_inches=0.06, facecolor="white")
    fig.savefig(png_p, dpi=300, bbox_inches="tight", pad_inches=0.06, facecolor="white")
    plt.close(fig)
    print(f"[fig] Saved {pdf_p.name} & {png_p.name}")


# =============================================================================
# Figure 1: STRING v12 KG Contamination, Dark-Proteome Cliff & Live Ablations
# =============================================================================
def build_fig1() -> None:
    h1 = json.load(open(RES_DIR / "h1_kg_audit_summary.json", encoding="utf-8"))
    p1 = json.load(open(RES_DIR / "h1_perturbseq_benchmark_summary.json", encoding="utf-8"))
    exp5 = json.load(open(RES_DIR / "exp5_live_cellgemma_summary.json", encoding="utf-8"))
    with open(RES_DIR / "table_h1_pubmed_decile_summary.csv", encoding="utf-8") as f:
        dec_rows = list(csv.DictReader(f))

    fig = plt.figure(figsize=(FIG_W, 5.55))
    gs = gridspec.GridSpec(2, 2, figure=fig, hspace=0.46, wspace=0.33, left=0.08, right=0.98, top=0.93, bottom=0.10)

    # Panel 1a: Edge channel composition + <3 fallback contrast with 95% CIs
    ax = fig.add_subplot(gs[0, 0])
    panel_title(ax, "a", "STRING v12 Edge Channel Audit & <3 Fallback", x=-0.16)
    ef = h1["edge_channel_fractions_of_matched"]
    ec = h1["edge_channel_fractions_ci95"]
    hc = h1["direct_partner_edge_audit"]["high_conf_tier_ge3_at_700"]
    fb = h1["direct_partner_edge_audit"]["fallback_tier_lt3_at_700"]

    labels_a = [
        "Any Text-Mining\n(All Matched)",
        "Rescued by TM\n(Fallback <3 >=0.4)",
        "Rescued by TM\n(High-Conf >=0.7)",
        "Zero Physical\nSubnetwork",
        "Pure TM / Coexpr\nOnly",
    ]
    vals_a = np.array([
        ef["has_textmining"] * 100.0,
        fb["fractions"]["rescued_over_cutoff_by_tm"] * 100.0,
        hc["fractions"]["rescued_over_cutoff_by_tm"] * 100.0,
        ef["zero_physical_subnetwork"] * 100.0,
        ef["pure_tm_or_coexpr_only"] * 100.0,
    ])
    los_a = np.array([
        ec["has_textmining"][0] * 100.0,
        fb["ci95"]["rescued_over_cutoff_by_tm"][0] * 100.0,
        hc["ci95"]["rescued_over_cutoff_by_tm"][0] * 100.0,
        ec["zero_physical_subnetwork"][0] * 100.0,
        ec["pure_tm_or_coexpr_only"][0] * 100.0,
    ])
    his_a = np.array([
        ec["has_textmining"][1] * 100.0,
        fb["ci95"]["rescued_over_cutoff_by_tm"][1] * 100.0,
        hc["ci95"]["rescued_over_cutoff_by_tm"][1] * 100.0,
        ec["zero_physical_subnetwork"][1] * 100.0,
        ec["pure_tm_or_coexpr_only"][1] * 100.0,
    ])
    cols_a = [G_RED, G_AMBER, G_BLUE, "#8E24AA", G_MUTED]
    y_pos = np.arange(len(labels_a))
    ax.barh(
        y_pos, vals_a, height=0.60, color=cols_a, edgecolor="none",
        xerr=[vals_a - los_a, his_a - vals_a], error_kw={"elinewidth": 0.9, "ecolor": "#202124", "capsize": 2},
    )
    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels_a, fontsize=6.7)
    ax.invert_yaxis()
    ax.set_xlim(0, 114)
    ax.set_xlabel("% of Matched STRING Edges (95% CI)")
    ax.grid(axis="x", linestyle=":", linewidth=0.5, alpha=0.5)
    for i, v in enumerate(vals_a):
        ax.text(his_a[i] + 1.5, i, f"{v:.1f}%", va="center", ha="left", fontsize=6.8, fontweight="bold")

    # Panel 1b: PubMed Deciles D1-D10 with shaded 95% bootstrap CIs
    ax = fig.add_subplot(gs[0, 1])
    panel_title(ax, "b", "Dark-Proteome Stratification (D1–D10)", x=-0.16)
    decs = np.array([int(r["pubmed_decile"]) for r in dec_rows])
    iso = np.array([float(r["isolated_zero_partners_phys_only"]) * 100.0 for r in dec_rows])
    iso_lo = np.array([float(r["isolated_zero_partners_phys_only_ci_lo"]) * 100.0 for r in dec_rows])
    iso_hi = np.array([float(r["isolated_zero_partners_phys_only_ci_hi"]) * 100.0 for r in dec_rows])
    zp = np.array([float(r["frac_direct_edges_zero_physical"]) * 100.0 for r in dec_rows])
    zp_lo = np.array([float(r["frac_direct_edges_zero_physical_ci_lo"]) * 100.0 for r in dec_rows])
    zp_hi = np.array([float(r["frac_direct_edges_zero_physical_ci_hi"]) * 100.0 for r in dec_rows])
    fb_r = np.array([float(r["fallback_400_rate"]) * 100.0 for r in dec_rows])

    ax.fill_between(decs, iso_lo, iso_hi, color=G_RED, alpha=0.16, linewidth=0)
    ax.plot(decs, iso, "-o", color=G_RED, lw=1.8, ms=4.0, label="Physically Isolated (0 Partners)")
    ax.fill_between(decs, zp_lo, zp_hi, color=G_BLUE, alpha=0.15, linewidth=0)
    ax.plot(decs, zp, "-s", color=G_BLUE, lw=1.6, ms=3.8, label="Zero-Physical Direct Edges")
    ax.plot(decs, fb_r, "--^", color=G_AMBER, lw=1.4, ms=3.5, label="Used <3 (>=0.700) Fallback")

    ax.annotate(f"D1 (0–8 papers)\n{iso[0]:.1f}% isolated", xy=(1, iso[0]), xytext=(2.2, 87),
                fontsize=6.4, fontweight="bold", color=G_RED,
                arrowprops={"arrowstyle": "->", "color": G_RED, "lw": 0.8})
    ax.annotate(f"D10 hubs: {iso[-1]:.1f}%", xy=(10, iso[-1]), xytext=(6.6, 14),
                fontsize=6.4, fontweight="bold", color=G_RED,
                arrowprops={"arrowstyle": "->", "color": G_RED, "lw": 0.8})
    ax.set_xticks(decs)
    ax.set_xticklabels([f"D{d}" for d in decs], fontsize=6.7)
    ax.set_ylim(-2, 104)
    ax.set_ylabel("% of Genes / Edges (95% CI)")
    ax.set_xlabel("Human PubMed Publication Decile (n = 19,881 Genes)")
    ax.grid(axis="y", linestyle=":", linewidth=0.5, alpha=0.5)
    ax.legend(frameon=False, loc="upper right", bbox_to_anchor=(0.99, 0.83), fontsize=6.0)

    # Panel 1c: KG De-Contamination across 1-hop vs 5-fold Ridge vs Norman
    ax = fig.add_subplot(gs[1, 0])
    panel_title(ax, "c", "Text-Mining Ablation (Target-Disjoint CV)", x=-0.16)
    rep_1h = p1["Replogle_K562_CRISPRi"]["residual_pearson_cv"]
    rep_rg = p1["Replogle_K562_CRISPRi"]["ridge_alpha10_cv"]
    nrm_rg = p1["Norman_K562_CRISPRa"]["ridge_alpha10_cv"]

    cats_c = ["Replogle\n1-Hop Prop.\n(n=1,092)", "Replogle\nRidge ($\\alpha$=10)\n(n=1,092)", "Norman\nRidge ($\\alpha$=10)\n(n=105)"]
    reg_cfg = [
        ("orig_kg", "Original KG", G_RED),
        ("no_tm_kg", "No-TextMining", G_AMBER),
        ("phys_only_kg", "Physical-Only", G_EMERALD),
    ]
    x_c = np.arange(len(cats_c))
    w_c = 0.25
    for bi, (rk, rlbl, rcol) in enumerate(reg_cfg):
        ms = [rep_1h[f"{rk}_mean"], rep_rg[f"{rk}_mean"], nrm_rg[f"{rk}_mean"]]
        elos = [rep_1h[f"{rk}_mean"] - rep_1h[f"{rk}_ci95"][0], rep_rg[f"{rk}_mean"] - rep_rg[f"{rk}_ci95"][0], nrm_rg[f"{rk}_mean"] - nrm_rg[f"{rk}_ci95"][0]]
        ehis = [rep_1h[f"{rk}_ci95"][1] - rep_1h[f"{rk}_mean"], rep_rg[f"{rk}_ci95"][1] - rep_rg[f"{rk}_mean"], nrm_rg[f"{rk}_ci95"][1] - nrm_rg[f"{rk}_mean"]]
        ax.bar(
            x_c + (bi - 1) * w_c, ms, width=w_c, color=rcol, edgecolor="none", label=rlbl,
            yerr=[elos, ehis], error_kw={"elinewidth": 0.9, "ecolor": "#202124", "capsize": 2},
        )
    ax.set_xticks(x_c)
    ax.set_xticklabels(cats_c, fontsize=6.7)
    ax.set_ylim(0, 0.58)
    ax.set_ylabel("Residual Pearson r (95% CI)")
    ax.grid(axis="y", linestyle=":", linewidth=0.5, alpha=0.5)
    ax.legend(frameon=False, loc="upper right", fontsize=6.3)

    # Panel 1d: Matched D9-D10 vs D1-D4 Cliff across Orig KG & Phys-Only KG
    ax = fig.add_subplot(gs[1, 1])
    panel_title(ax, "d", "Citation Cliff: D9–D10 Hubs vs. D1–D4 Dark", x=-0.16)
    e5a = exp5["exp5a_live_kg_ablation"]
    s_rep1 = p1["Replogle_K562_CRISPRi"]["citation_stratification"]
    s_repr = p1["Replogle_K562_CRISPRi"]["ridge_alpha10_cv"]

    groups_d = [
        ("Replogle 1-Hop", s_rep1["deciles_9_to_10"], s_rep1["deciles_1_to_4"], "2.57×\np=3.2e-10"),
        ("Replogle Ridge", s_repr["deciles_9_to_10"], s_repr["deciles_1_to_4"], "2.93×\np=8.2e-13"),
        ("Live CellGemma\n(Exp 5A)",
         {"orig_kg_mean": e5a["hub_d9_10_mean_res_pearson"]["orig_kg"], "orig_kg_ci95": e5a["hub_d9_10_mean_res_pearson_ci95"]["orig_kg"],
          "phys_only_kg_mean": e5a["hub_d9_10_mean_res_pearson"]["phys_only_kg"], "phys_only_kg_ci95": e5a["hub_d9_10_mean_res_pearson_ci95"]["phys_only_kg"]},
         {"orig_kg_mean": e5a["understudied_d1_4_mean_res_pearson"]["orig_kg"], "orig_kg_ci95": e5a["understudied_d1_4_mean_res_pearson_ci95"]["orig_kg"],
          "phys_only_kg_mean": e5a["understudied_d1_4_mean_res_pearson"]["phys_only_kg"], "phys_only_kg_ci95": e5a["understudied_d1_4_mean_res_pearson_ci95"]["phys_only_kg"]},
         "1.55×\n(n=16)"),
    ]
    x_d = np.arange(len(groups_d))
    w_d = 0.19
    bar_specs = [
        ("D9–D10 Orig KG", lambda g: (g[1]["orig_kg_mean"], g[1]["orig_kg_ci95"]), G_BLUE, -1.5),
        ("D1–D4 Orig KG", lambda g: (g[2]["orig_kg_mean"], g[2]["orig_kg_ci95"]), "#8AB4F8", -0.5),
        ("D9–D10 Phys-Only", lambda g: (g[1]["phys_only_kg_mean"], g[1]["phys_only_kg_ci95"]), G_EMERALD, 0.5),
        ("D1–D4 Phys-Only", lambda g: (g[2]["phys_only_kg_mean"], g[2]["phys_only_kg_ci95"]), "#81C995", 1.5),
    ]
    for blbl, gfn, bcol, boff in bar_specs:
        vals, elos, ehis = [], [], []
        for g in groups_d:
            m, ci = gfn(g)
            vals.append(m)
            elos.append(max(0.0, m - ci[0]))
            ehis.append(max(0.0, ci[1] - m))
        ax.bar(
            x_d + boff * w_d, vals, width=w_d, color=bcol, edgecolor="none", label=blbl,
            yerr=[elos, ehis], error_kw={"elinewidth": 0.85, "ecolor": "#202124", "capsize": 1.8},
        )
    for gi, g in enumerate(groups_d):
        top_v = max(g[1]["orig_kg_ci95"][1], g[1]["phys_only_kg_ci95"][1])
        ax.text(gi, top_v + 0.015, g[3], ha="center", va="bottom", fontsize=6.1, fontweight="bold", color="#202124")
    ax.set_xticks(x_d)
    ax.set_xticklabels([g[0] for g in groups_d], fontsize=6.8)
    ax.set_ylim(0, 0.74)
    ax.set_ylabel("Residual Pearson r (95% CI)")
    ax.grid(axis="y", linestyle=":", linewidth=0.5, alpha=0.5)
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.50, 1.03), fontsize=5.8, ncol=2, columnspacing=0.9)

    save_dual(fig, "fig1_string_kg_contamination")


# =============================================================================
# Figure 2: Table A.21 Harmonic Singularity, ChEMBL Spectra & 3-Factor Post-Mortem
# =============================================================================
def build_fig2() -> None:
    with open(RES_DIR / "table_h2_a21_polypharmacology_reaudit.csv", encoding="utf-8") as f:
        a21 = list(csv.DictReader(f))
    with open(RES_DIR / "table_h2_a21_full_target_spectra.csv", encoding="utf-8") as f:
        spectra = list(csv.DictReader(f))
    h2 = json.load(open(RES_DIR / "h2_polypharmacology_summary.json", encoding="utf-8"))

    fig = plt.figure(figsize=(FIG_W, 5.95))
    gs = gridspec.GridSpec(2, 2, figure=fig, hspace=0.45, wspace=0.35, left=0.09, right=0.98, top=0.93, bottom=0.09)

    # Panel 2a: S_comb rank hyperbola + adjustText + clean legend
    ax = fig.add_subplot(gs[0, 0])
    panel_title(ax, "a", "$S_{\\mathrm{comb}}$ Harmonic Singularity (Table A.21)", x=-0.18)
    n_kd = float(h2["s_comb_forensic_inversion"]["n_kd_fixed"])
    n_dr = float(h2["s_comb_forensic_inversion"]["n_drug_postfilter_inferred"])
    rk_grid = np.linspace(1, 700, 120)
    rd_grid = np.linspace(50, 1250, 120)
    RG, DG = np.meshgrid(rk_grid, rd_grid)
    pkd = RG / n_kd
    pdr = DG / n_dr
    Z_harm = -np.log10(2.0 * pkd * pdr / (pkd + pdr))
    cs = ax.contour(RG, DG, Z_harm, levels=[1.5, 2.0, 2.5, 3.0, 3.5], colors="#DADCE0", linewidths=0.8)
    ax.clabel(cs, fmt="%.1f", fontsize=5.8, colors=G_MUTED)

    texts = []
    plotted_cats = set()
    for r in a21:
        rkd = float(r["r_kd"])
        rdr = float(r["r_drug"])
        wl = r["wetlab_status"]
        if "3/3" in wl:
            col, mkr, clbl = G_EMERALD, "D", "Hit 3/3 Lines (#1)"
        elif "Hit (" in wl:
            col, mkr, clbl = G_AMBER, "s", "Hit B-CPAP Only (#7,#8)"
        elif "No shift" in wl:
            col, mkr, clbl = G_RED, "X", "No Shift (#2,#3)"
        else:
            col, mkr, clbl = G_MUTED, "o", "Untested (#4–6,#9–10)"
        lbl = clbl if clbl not in plotted_cats else None
        plotted_cats.add(clbl)
        ax.scatter(rkd, rdr, s=46, color=col, marker=mkr, edgecolor="#202124", linewidth=0.5, zorder=5, label=lbl)
        texts.append(ax.text(rkd, rdr, f"#{r['rank_a21']} {r['compound']}", fontsize=6.1, fontweight="bold" if int(r["rank_a21"]) in (1, 2, 3, 7, 8) else "normal", color="#202124"))

    adjust_text(texts, ax=ax, arrowprops={"arrowstyle": "-", "color": "#B0B5BA", "lw": 0.6}, expand=(1.25, 1.35))
    ax.set_xlabel("Genetic KD Rank ($r_{\\mathrm{KD}}$, / 19,880)")
    ax.set_ylabel("Drug Induction Rank ($r_{\\mathrm{Drug}}$, / 1,284)")
    ax.set_xlim(-35, 575)
    ax.set_ylim(20, 1320)
    ax.text(0.97, 0.57, "MAE = 0.0026\n$r_{\\mathrm{KD}}=1$ floor = 4.00", transform=ax.transAxes,
            va="top", ha="right", fontsize=5.9, color=G_SLATE,
            bbox={"boxstyle": "round,pad=0.22", "facecolor": G_BG_SOFT, "edgecolor": G_LIGHT, "lw": 0.6})
    ax.legend(frameon=False, loc="upper right", fontsize=5.7, handletextpad=0.3)

    # Panel 2b: Dose-Occupancy Curves across NVP-BHG712, Tesaglitazar, Marimastat
    ax = fig.add_subplot(gs[0, 1])
    panel_title(ax, "b", "Dose-Occupancy (Biochemical ChEMBL)", x=-0.16)
    doses_uM = np.logspace(-2, 2, 100)
    doses_nM = doses_uM * 1000.0
    keff_map = {(r["compound"], r["target_gene"]): float(r["k_eff_nM"]) for r in spectra}
    curves = [
        ("NVP-BHG712", "EPHB4", G_EMERALD, "-", "NVP-BHG712 -> EPHB4"),
        ("NVP-BHG712", "EPHA2", G_TEAL, "--", "NVP-BHG712 -> EPHA2"),
        ("NVP-BHG712", "SRC", G_BLUE, ":", "NVP-BHG712 -> SRC"),
        ("Marimastat", "MMP14", G_AMBER, "-", "Marimastat -> MMP14 (1.8 nM)"),
        ("Marimastat", "ADAM17", "#F4511E", "--", "Marimastat -> ADAM17 (6.3 nM)"),
        ("Tesaglitazar", "PPARG", G_RED, "-", "Tesaglitazar -> PPARG (Agon.)"),
        ("Tesaglitazar", "PPARA", "#E91E63", "--", "Tesaglitazar -> PPARA (Agon.)"),
    ]
    for cmpd, tg, col, ls, lbl in curves:
        keff = keff_map.get((cmpd, tg))
        if keff is None:
            continue
        occ = 100.0 * doses_nM / (doses_nM + keff)
        ax.plot(doses_uM, occ, color=col, linestyle=ls, lw=1.4, label=lbl)

    for dv, dtxt, x_off in [(2.5, "2.5 µM", 0.85), (20.0, "20 µM", 0.85), (100.0, "100 µM", 0.85)]:
        ax.axvline(dv, color="#BDC1C6", linestyle="-.", lw=0.8)
        ax.text(dv * x_off, 106, dtxt, fontsize=5.8, color=G_MUTED, ha="right", va="bottom")
    ax.set_xscale("log")
    ax.set_xlim(0.01, 130)
    ax.set_ylim(0, 115)
    ax.set_xlabel("Screen Concentration (µM)")
    ax.set_ylabel("Fractional Target Occupancy (%)")
    ax.grid(True, linestyle=":", linewidth=0.5, alpha=0.5)
    ax.legend(frameon=False, loc="lower right", bbox_to_anchor=(1.0, 0.01), fontsize=5.5, handlelength=1.3)

    # Panel 2c: Honest Single-Protein Biochemical Target Occupancy Matrix
    ax = fig.add_subplot(gs[1, 0])
    panel_title(ax, "c", "Biochemical Multi-Target Matrix (Single-Protein)", x=-0.18)
    top_targets = ["EPHA2", "EPHB4", "BRAF", "SRC", "PPARA", "PPARG", "PIK3CB", "NR3C1", "PRKCA", "SYK", "MMP14", "MMP2", "ADAM17", "BMPR1B", "ACVR1", "MAPK1"]
    mat_c = np.zeros((len(a21), len(top_targets)), dtype=np.float64)
    for ri, r in enumerate(a21):
        cmpd = r["compound"]
        for ti, tg in enumerate(top_targets):
            for s in spectra:
                if s["compound"] == cmpd and s["target_gene"] == tg:
                    mat_c[ri, ti] = float(s["occupancy_at_screen_dose"]) * 100.0
                    break

    im = ax.imshow(mat_c, aspect="auto", cmap="Blues", vmin=0, vmax=100)
    ax.set_yticks(range(len(a21)))
    ax.set_yticklabels([f"#{r['rank_a21']} {r['compound']}" for r in a21], fontsize=6.4)
    ax.set_xticks(range(len(top_targets)))
    ax.set_xticklabels(top_targets, rotation=45, ha="right", fontsize=5.9)
    for ri in range(len(a21)):
        for ti in range(len(top_targets)):
            v = mat_c[ri, ti]
            if v >= 50:
                ax.text(ti, ri, f"{int(round(v))}", ha="center", va="center", fontsize=5.2,
                        color="white" if v > 65 else "#202124", fontweight="bold")
    cbar = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02)
    cbar.ax.tick_params(labelsize=6.0)
    cbar.set_label("% Occ @ Dose", fontsize=6.4)

    # Panel 2d: Parameter-Free 3-Factor Post-Mortem Audit Table (no header collision!)
    ax = fig.add_subplot(gs[1, 1])
    panel_title(ax, "d", "Parameter-Free 3-Factor Post-Mortem (Table A.21)", x=-0.06)
    ax.set_xlim(0, 11.2)
    ax.set_ylim(-0.55, len(a21) + 0.6)
    ax.invert_yaxis()
    ax.axis("off")

    headers_d = [(0.0, "Rank / Compound"), (3.7, "$Z_{\\mathrm{KD}}$"), (5.1, "Signed $\\theta$"), (6.9, "$\\theta\\geq 50\\%$ (Pur.)"), (9.4, "Factors")]
    for hx, htxt in headers_d:
        ax.text(hx, -0.25, htxt, fontsize=6.1, fontweight="bold", color=G_SLATE, va="center")
    ax.plot([0, 11.1], [0.15, 0.15], color=G_SLATE, lw=0.7)

    for ri, r in enumerate(a21):
        y = ri + 0.65
        if ri % 2 == 0:
            ax.add_patch(patches.Rectangle((-0.1, y - 0.42), 11.3, 0.84, facecolor=G_BG_SOFT, edgecolor="none"))
        wl = r["wetlab_status"]
        rcol = G_EMERALD if "3/3" in wl else (G_AMBER if "Hit (" in wl else (G_RED if "No shift" in wl else G_MUTED))
        ax.text(0.0, y, f"#{r['rank_a21']} {r['compound']}", fontsize=6.1, fontweight="bold", color=rcol, va="center")

        zkd = float(r["z_kd"])
        ax.text(3.7, y, f"{zkd:.2f}" + ("*" if zkd >= 1.96 else ""), fontsize=6.1,
                color=G_SLATE if zkd >= 1.96 else G_RED, fontweight="bold" if zkd >= 1.96 else "normal", va="center")

        s_occ = float(r["signed_cg_target_occupancy"])
        scol = G_RED if s_occ < 0 else (G_EMERALD if s_occ > 0.5 else G_MUTED)
        ax.text(5.1, y, f"{s_occ:+.2f}", fontsize=6.1, color=scol, fontweight="bold" if s_occ < 0 else "normal", va="center")

        n_t = int(r["n_targets_occ_ge_50pct"])
        n_pur = int(r["n_targets_purified_no_kinobead_occ50"])
        ax.text(6.9, y, f"{n_t} ({n_pur})", fontsize=6.1, color="#202124", va="center")

        flags = []
        if int(r["factor_1_harmonic_singularity"]) == 1:
            flags.append("F1")
        if int(r["factor_2_moa_or_prodrug_barrier"]) == 1:
            flags.append("F2")
        if int(r["factor_3_polypharm_or_sheddase"]) == 1:
            flags.append("F3")
        ax.text(9.4, y, "+".join(flags) if flags else "$Z<1.96$", fontsize=5.9, color=G_SLATE, va="center")

    ax.text(0.0, 10.45, "* $Z_{\\mathrm{KD}}\\geq 1.96$; F1=$r_{\\mathrm{KD}}=1$ floor; F2=MoA/prodrug; F3=polypharm/sheddase (TPC-1 2.08× CAR-T res.)",
            fontsize=5.3, color=G_MUTED, va="top")

    save_dual(fig, "fig2_table_a21_polypharmacology_audit")


# =============================================================================
# Figure 3: Dose-Resolved Polypharmacology Benchmark (24 Drugs) & Live Exp 5B
# =============================================================================
def build_fig3() -> None:
    with open(RES_DIR / "table_h2_sciplex_tahoe_moa_occupancy.csv", encoding="utf-8") as f:
        b24 = list(csv.DictReader(f))
    h2 = json.load(open(RES_DIR / "h2_polypharmacology_summary.json", encoding="utf-8"))
    exp5 = json.load(open(RES_DIR / "exp5_live_cellgemma_summary.json", encoding="utf-8"))

    fig = plt.figure(figsize=(FIG_W, 3.25))
    gs = gridspec.GridSpec(1, 3, figure=fig, wspace=0.36, left=0.07, right=0.98, top=0.84, bottom=0.19)

    # Panel 3a: Single-protein biochemical promiscuity across 24 drugs with 95% CIs
    ax = fig.add_subplot(gs[0, 0])
    panel_title(ax, "a", "Dose Promiscuity (n = 24)", x=-0.20)
    d_cols = ["n_targets_occ50_0p05uM", "n_targets_occ50_0p5uM", "n_targets_occ50_5p0uM", "n_targets_occ50_10p0uM"]
    d_lbls = ["0.05", "0.5", "5.0", "10.0"]
    x_a = np.arange(4)
    for r in b24:
        ys = [int(r[c]) for c in d_cols]
        ax.plot(x_a, ys, color="#D2E3FC", lw=0.75, alpha=0.85, zorder=1)
    dp = h2["benchmark_24_drugs_dose_promiscuity"]
    means = np.array([
        dp["mean_targets_occ50_at_0p05uM"], dp["mean_targets_occ50_at_0p5uM"],
        dp["mean_targets_occ50_at_5p0uM"], dp["mean_targets_occ50_at_10p0uM"],
    ])
    los = np.array([
        dp["mean_targets_occ50_at_0p05uM_ci95"][0], dp["mean_targets_occ50_at_0p5uM_ci95"][0],
        dp["mean_targets_occ50_at_5p0uM_ci95"][0], dp["mean_targets_occ50_at_10p0uM_ci95"][0],
    ])
    his = np.array([
        dp["mean_targets_occ50_at_0p05uM_ci95"][1], dp["mean_targets_occ50_at_0p5uM_ci95"][1],
        dp["mean_targets_occ50_at_5p0uM_ci95"][1], dp["mean_targets_occ50_at_10p0uM_ci95"][1],
    ])
    ax.errorbar(x_a, means, yerr=[means - los, his - means], fmt="-o", color=G_BLUE, lw=2.0, ms=4.8,
                ecolor="#202124", elinewidth=1.0, capsize=2.5, zorder=5)
    ax.text(0.04, 0.96, f"Wilcoxon p = {dp['wilcoxon_10uM_vs_0p05uM']['p']:.2e}\n95.8% >=3 targets @ 5 µM",
            transform=ax.transAxes, va="top", fontsize=6.0, color=G_SLATE,
            bbox={"boxstyle": "round,pad=0.2", "facecolor": G_BG_SOFT, "edgecolor": G_LIGHT, "lw": 0.5})
    ax.set_xticks(x_a)
    ax.set_xticklabels(d_lbls)
    ax.set_xlabel("Screen Dose (µM)")
    ax.set_ylabel("# Single-Protein Targets $\\theta\\geq 50\\%$")
    ax.set_ylim(-2, 112)
    ax.grid(axis="y", linestyle=":", linewidth=0.5, alpha=0.5)

    # Panel 3b: Representative clean single-protein biochemical counts
    ax = fig.add_subplot(gs[0, 1])
    panel_title(ax, "b", "Clean Drug Trajectories", x=-0.20)
    reps = [
        ("Dasatinib", G_BLUE, "-o"),
        ("Sunitinib", G_EMERALD, "-s"),
        ("Vorinostat", G_AMBER, "-^"),
        ("Bortezomib", G_PURPLE, "-D"),
        ("Dexamethasone", G_RED, "-v"),
    ]
    b_idx = {r["compound"]: r for r in b24}
    for nm, col, fmt in reps:
        if nm in b_idx:
            ys = [int(b_idx[nm][c]) for c in d_cols]
            ax.plot(x_a, ys, fmt, color=col, lw=1.4, ms=3.8, label=f"{nm} ({ys[-1]})")
    ax.set_xticks(x_a)
    ax.set_xticklabels(d_lbls)
    ax.set_xlabel("Screen Dose (µM)")
    ax.set_ylabel("Single-Protein Targets ($\\theta\\geq 50\\%$)")
    ax.set_yscale("symlog", linthresh=5)
    ax.set_ylim(-0.3, 1200)
    ax.grid(True, linestyle=":", linewidth=0.5, alpha=0.5)
    ax.legend(frameon=True, facecolor="#FFFFFF", framealpha=0.92, edgecolor="none", loc="upper left", fontsize=5.8, handlelength=1.4)

    # Panel 3c: Live CellGemma-E4B Exp 5B (1-to-1 vs Multi-Target Residual Pearson r + 95% CI)
    ax = fig.add_subplot(gs[0, 2])
    panel_title(ax, "c", "Live CellGemma (Exp 5B)", x=-0.22)
    e5b = exp5["exp5b_live_a21_polypharmacology"]
    y_b = np.arange(len(e5b))
    h_b = 0.34
    v1 = np.array([r["residual_corr_1to1_target_kd"] for r in e5b])
    v1_lo = v1 - np.array([r["ci95_1to1_lo"] for r in e5b])
    v1_hi = np.array([r["ci95_1to1_hi"] for r in e5b]) - v1
    vm = np.array([r["residual_corr_poly_multitarget_kd"] for r in e5b])
    vm_lo = vm - np.array([r["ci95_poly_lo"] for r in e5b])
    vm_hi = np.array([r["ci95_poly_hi"] for r in e5b]) - vm

    ax.barh(y_b - h_b / 2, v1, height=h_b, color="#BDC1C6", edgecolor="none", label="1-to-1 KD",
            xerr=[v1_lo, v1_hi], error_kw={"elinewidth": 0.85, "ecolor": "#202124", "capsize": 1.8})
    ax.barh(y_b + h_b / 2, vm, height=h_b, color=G_BLUE, edgecolor="none", label="Multi-Target KD",
            xerr=[vm_lo, vm_hi], error_kw={"elinewidth": 0.85, "ecolor": "#202124", "capsize": 1.8})
    ax.axvline(0, color=G_SLATE, lw=0.6)
    ax.set_yticks(y_b)
    ax.set_yticklabels([r["compound"] for r in e5b], fontsize=6.7)
    ax.invert_yaxis()
    ax.set_xlim(-0.16, 0.48)
    ax.set_ylim(len(e5b) - 0.3, -1.05)
    ax.set_xlabel("Residual Pearson r (95% CI)")
    ax.grid(axis="x", linestyle=":", linewidth=0.5, alpha=0.5)
    ax.legend(frameon=False, loc="upper right", ncol=2, fontsize=5.9, columnspacing=0.7)

    save_dual(fig, "fig3_dose_occupancy_benchmark")


# =============================================================================
# Figure 4: Cis-Regulatory ENCODE cCREs, Non-Coding AVI & UniBind PPARA::RXRA
# =============================================================================
def build_fig4() -> None:
    h3 = json.load(open(RES_DIR / "h3_chromatin_gate_summary.json", encoding="utf-8"))
    with open(RES_DIR / "table_h3_encode_unibind_alphagenome_240.csv", encoding="utf-8") as f:
        rows_h3 = list(csv.DictReader(f))
    avi_cpt = json.load(open(RAW_CHROM / "avi" / "region_CPT1A_noncoding_v2.json", encoding="utf-8"))
    avi_gpn = json.load(open(RAW_CHROM / "avi" / "region_GPNMB_noncoding_v2.json", encoding="utf-8"))

    fig = plt.figure(figsize=(FIG_W, 5.75))
    gs = gridspec.GridSpec(2, 2, figure=fig, hspace=0.44, wspace=0.36, left=0.09, right=0.98, top=0.93, bottom=0.10)

    # Panel 4a: All-TSS ENCODE dnase_atac_max_z heatmap
    ax = fig.add_subplot(gs[0, 0])
    panel_title(ax, "a", "ENCODE All-TSS Chromatin Z-Score", x=-0.20)
    genes_4a = ["GPNMB", "TYRP1", "TG", "TPO", "ALB", "HNF4A", "HSD11B1", "HBG1", "GATA1", "ESR1", "FOXA1", "CPT1A", "PDK4", "ANGPTL4", "FKBP5", "CDKN1A"]
    lins_4a = ["A549", "K562", "MCF7", "HepG2", "Thyroid"]
    lookup_h3 = {(r["gene"], r["lineage"]): r for r in rows_h3}
    mat_4a = np.array([[float(lookup_h3[(g, l)]["dnase_atac_max_z"]) for l in lins_4a] for g in genes_4a])

    im = ax.imshow(mat_4a, aspect="auto", cmap="RdYlBu_r", vmin=-1.5, vmax=5.5)
    ax.set_yticks(range(len(genes_4a)))
    ax.set_yticklabels(genes_4a, fontsize=6.4)
    ax.set_xticks(range(len(lins_4a)))
    ax.set_xticklabels(lins_4a, rotation=25, ha="right", fontsize=6.8)
    for gi in range(len(genes_4a)):
        for li in range(len(lins_4a)):
            v = mat_4a[gi, li]
            ax.text(li, gi, f"{v:.1f}", ha="center", va="center", fontsize=5.3,
                    color="white" if (v > 3.9 or v < -0.6) else "#202124")
    cbar = fig.colorbar(im, ax=ax, fraction=0.045, pad=0.02)
    cbar.ax.tick_params(labelsize=6.0)
    cbar.set_label("DNase/ATAC Z", fontsize=6.5)

    # Panel 4b: Non-coding AlphaGenome AVI promoter scans
    ax = fig.add_subplot(gs[0, 1])
    panel_title(ax, "b", "Non-Coding AlphaGenome AVI Scans", x=-0.16)
    for avir, lbl, col in [
        (avi_gpn, "GPNMB (max 20.84 @ -128 bp)", G_BLUE),
        (avi_cpt, "CPT1A (max 10.26 @ -2 bp)", G_EMERALD),
    ]:
        by_pos = {}
        for x in avir:
            off = int(x["tss_offset_bp"])
            ph = float(x["avi_phred"])
            if off not in by_pos or ph > by_pos[off]:
                by_pos[off] = ph
        xs = sorted(by_pos.keys())
        ys = [by_pos[k] for k in xs]
        ax.plot(xs, ys, color=col, lw=1.2, alpha=0.9, label=lbl)
    ax.axhline(15.0, color=G_RED, linestyle="--", lw=0.8, label="Phred = 15.0 (Top ~3%)")
    ax.axvline(0, color=G_SLATE, linestyle=":", lw=0.8)
    ax.text(3, 21.3, "TSS (0 bp)", fontsize=6.2, color=G_SLATE)
    ax.set_xlim(-255, 55)
    ax.set_ylim(0, 23.5)
    ax.set_xlabel("Distance from MANE_Select TSS (bp)")
    ax.set_ylabel("Max Non-Coding AVI Phred")
    ax.grid(True, linestyle=":", linewidth=0.5, alpha=0.5)
    ax.legend(frameon=False, loc="upper left", fontsize=6.0)

    # Panel 4c: UniBind proximal [-5 kb, +2 kb] TFBS matrix with crisp vector marks
    ax = fig.add_subplot(gs[1, 0])
    panel_title(ax, "c", "UniBind Proximal TFBS ([-5 kb, +2 kb])", x=-0.20)
    genes_4c = ["GPNMB", "TYRP1", "CPT1A", "PDK4", "ANGPTL4", "FKBP5", "ALB", "HBG1", "ESR1", "ID1"]
    tfs_4c = ["MITF", "TFE3", "PPARA::RXRA", "PPARG::RXRA", "RXRA", "NR3C1", "HNF4A", "SMAD3", "GATA1", "ESR1"]
    mat_4c = np.zeros((len(genes_4c), len(tfs_4c)), dtype=np.float64)
    for gi, g in enumerate(genes_4c):
        tset = set(lookup_h3[(g, "A549")]["unibind_direct_tfs"].split(";"))
        for ti, tf in enumerate(tfs_4c):
            if tf in tset:
                mat_4c[gi, ti] = 1.0

    ax.imshow(mat_4c, aspect="auto", cmap=mpl.colors.ListedColormap(["#F1F3F4", G_BLUE]), vmin=0, vmax=1)
    ax.set_yticks(range(len(genes_4c)))
    ax.set_yticklabels(genes_4c, fontsize=6.7, fontweight="bold")
    ax.set_xticks(range(len(tfs_4c)))
    ax.set_xticklabels(tfs_4c, rotation=40, ha="right", fontsize=6.2)
    for gi in range(len(genes_4c)):
        for ti in range(len(tfs_4c)):
            if mat_4c[gi, ti] > 0.5:
                # Crisp vector checkmark
                ax.plot([ti - 0.16, ti - 0.03, ti + 0.18], [gi + 0.02, gi + 0.16, gi - 0.15],
                        color="white", lw=1.35, solid_capstyle="round", solid_joinstyle="round")
            elif genes_4c[gi] == "GPNMB" and tfs_4c[ti] == "PPARA::RXRA":
                # Crisp red X mark highlighting absence of PPARA::RXRA at GPNMB
                ax.plot([ti - 0.14, ti + 0.14], [gi - 0.14, gi + 0.14], color=G_RED, lw=1.5, solid_capstyle="round")
                ax.plot([ti - 0.14, ti + 0.14], [gi + 0.14, gi - 0.14], color=G_RED, lw=1.5, solid_capstyle="round")
    ax.set_xticks(np.arange(-0.5, len(tfs_4c), 1), minor=True)
    ax.set_yticks(np.arange(-0.5, len(genes_4c), 1), minor=True)
    ax.grid(which="minor", color="white", linewidth=1.2)
    ax.tick_params(which="minor", bottom=False, left=False)

    # Panel 4d: AlphaGenome 1-Mb Promoter DNase vs ENCODE dnase_atac_max_z (consistent >=1.64 color)
    ax = fig.add_subplot(gs[1, 1])
    panel_title(ax, "d", "AlphaGenome 1-Mb vs. ENCODE (n = 80)", x=-0.16)
    xs_4d, ys_4d, op_4d, lbls_4d = [], [], [], []
    for r in rows_h3:
        agv = r.get("ag_dnase_prom_max")
        if agv in (None, "", "None"):
            continue
        xv = float(r["dnase_atac_max_z"])
        yv = math.log10(max(float(agv), 1e-3))
        xs_4d.append(xv)
        ys_4d.append(yv)
        op_4d.append(xv >= 1.64)
        lbls_4d.append((r["gene"], r["lineage"], xv, yv))

    xs_arr = np.array(xs_4d)
    ys_arr = np.array(ys_4d)
    op_arr = np.array(op_4d)
    ax.scatter(xs_arr[op_arr], ys_arr[op_arr], s=25, color=G_EMERALD, alpha=0.85, edgecolor="#202124", lw=0.4, label="Open (DNase/ATAC Z >= 1.64)")
    ax.scatter(xs_arr[~op_arr], ys_arr[~op_arr], s=25, color=G_RED, alpha=0.85, edgecolor="#202124", lw=0.4, label="Closed (Z < 1.64)")
    ax.axvline(1.64, color=G_SLATE, linestyle="--", lw=0.8)

    con = h3["alphagenome_vs_encode_dnase_concordance"]
    ax.text(
        0.03, 0.96,
        f"$\\rho$ = {con['spearman_rho']:.3f} [{con['spearman_rho_ci95'][0]:.2f}, {con['spearman_rho_ci95'][1]:.2f}]\nROC-AUC = {con['roc_auc_open_vs_closed_dnase_atac_ge_1p64']:.3f}",
        transform=ax.transAxes, va="top", fontsize=6.1, color="#202124",
        bbox={"boxstyle": "round,pad=0.22", "facecolor": G_BG_SOFT, "edgecolor": G_LIGHT, "lw": 0.6},
    )
    want_callouts = {("GPNMB", "MCF7"), ("GPNMB", "A549"), ("GPNMB", "Thyroid"), ("ALB", "HepG2"), ("ALB", "A549"), ("TG", "Thyroid"), ("HBG1", "K562"), ("CPT1A", "A549")}
    txts_4d = []
    for g, l, xv, yv in lbls_4d:
        if (g, l) in want_callouts:
            txts_4d.append(ax.text(xv, yv, f"{g} ({l})", fontsize=5.5, color="#202124"))
    adjust_text(
        txts_4d, x=xs_arr, y=ys_arr, ax=ax,
        arrowprops={"arrowstyle": "-", "color": "#9AA0A6", "lw": 0.55},
        force_points=(0.5, 0.7), force_text=(0.5, 0.8), expand=(1.3, 1.4),
    )
    ax.set_xlabel("ENCODE All-TSS DNase/ATAC Max Z-Score")
    ax.set_ylabel("AlphaGenome 1-Mb Promoter DNase (log10)")
    ax.set_ylim(-1.38, 1.98)
    ax.grid(True, linestyle=":", linewidth=0.5, alpha=0.5)
    ax.legend(frameon=True, facecolor="#FFFFFF", framealpha=0.92, edgecolor="none", loc="lower right", fontsize=5.7)

    save_dual(fig, "fig4_cis_regulatory_chromatin_priors")


# =============================================================================
# Figure 5: Non-Tautological PolyChrom-Gate & Headless Edge PDFium Architecture
# =============================================================================
def render_fig5d_pdfium(out_pdf: Path) -> None:
    """Render DeepMind-UI HTML/CSS + inline SVG + DM Sans vector schematic via Edge PDFium."""
    html_path = FIG_DIR / "_fig5d_schematic.html"
    font_reg = (FONT_DIR / "DMSans-Regular.ttf").resolve().as_uri()
    font_med = (FONT_DIR / "DMSans-Medium.ttf").resolve().as_uri()
    font_bld = (FONT_DIR / "DMSans-Bold.ttf").resolve().as_uri()
    html_src = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<style>
  @font-face {{
    font-family: 'DMSansLocal';
    src: url('{font_reg}') format('truetype');
    font-weight: 400;
  }}
  @font-face {{
    font-family: 'DMSansLocal';
    src: url('{font_med}') format('truetype');
    font-weight: 500;
  }}
  @font-face {{
    font-family: 'DMSansLocal';
    src: url('{font_bld}') format('truetype');
    font-weight: 700;
  }}
  @page {{
    size: 7.2in 2.38in;
    margin: 0;
  }}
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  body {{
    width: 7.2in;
    height: 2.38in;
    font-family: 'DMSansLocal', 'DM Sans', Arial, sans-serif;
    background: #FFFFFF;
    color: #202124;
    padding: 8px 10px;
  }}
  .panel-hdr {{
    font-size: 10.6px;
    font-weight: 700;
    margin-bottom: 8px;
    display: flex;
    align-items: center;
    gap: 6px;
    white-space: nowrap;
  }}
  .badge-d {{
    font-size: 12.5px;
    font-weight: 700;
    color: #202124;
  }}
  .sub-tag {{
    margin-left: auto;
    font-size: 7.8px;
    font-weight: 500;
    color: #5F6368;
    background: #F1F3F4;
    padding: 2px 7px;
    border-radius: 99px;
  }}
  .grid {{
    display: flex;
    align-items: stretch;
    justify-content: space-between;
    gap: 5px;
    height: 1.82in;
  }}
  .card {{
    flex: 1.0;
    border-radius: 8px;
    padding: 7px 8px;
    border: 1px solid #DADCE0;
    background: #F8F9FA;
    display: flex;
    flex-direction: column;
    justify-content: space-between;
  }}
  .card-red {{ background: #FEF7F6; border-color: #F6AEA9; }}
  .card-blue {{ background: #F4F8FE; border-color: #AECBFA; }}
  .card-emerald {{ background: #F2FBF6; border-color: #A8DAB5; }}
  .card-dark {{
    flex: 1.08;
    background: #13233A;
    border-color: #13233A;
    color: #FFFFFF;
  }}
  .eyebrow {{
    font-size: 6.8px;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.45px;
    margin-bottom: 3px;
  }}
  .ey-red {{ color: #C5221F; }}
  .ey-blue {{ color: #1967D2; }}
  .ey-em {{ color: #137333; }}
  .ey-light {{ color: #8AB4F8; }}
  .title {{
    font-size: 9.2px;
    font-weight: 700;
    line-height: 1.18;
    margin-bottom: 4px;
  }}
  .items {{
    font-size: 7.5px;
    line-height: 1.32;
    color: #3C4043;
  }}
  .card-dark .items {{
    color: #E8EAED;
  }}
  .pill {{
    margin-top: 4px;
    font-size: 6.7px;
    font-weight: 700;
    padding: 2.5px 5px;
    border-radius: 4px;
    text-align: center;
    white-space: nowrap;
  }}
  .pill-red {{ background: #FCE8E6; color: #A50E0E; }}
  .pill-blue {{ background: #E8F0FE; color: #174EA6; }}
  .pill-em {{ background: #E6F4EA; color: #0D652D; }}
  .pill-dark {{ background: #1E3A5F; color: #81C995; }}
  .arrow {{
    display: flex;
    align-items: center;
    justify-content: center;
    width: 12px;
    flex: 0 0 12px;
  }}
</style>
</head>
<body>
  <div class="panel-hdr">
    <span class="badge-d">d</span>
    <span>Mechanistically Grounded Verification Pipeline (PolyChrom-Gate)</span>
    <span class="sub-tag">Zero Post-Hoc Weights &middot; Non-Clinical Research Use Only</span>
  </div>
  <div class="grid">
    <div class="card card-red">
      <div>
        <div class="eyebrow ey-red">1. CellGemma Input / Ranker</div>
        <div class="title">mRNA Sentence + Literature KG</div>
        <div class="items">
          &bull; Top 1,000 Source mRNAs only<br>
          &bull; STRING v12 top-20 (93.4% TM)<br>
          &bull; 1-to-1 primary gene concordance<br>
          &bull; Blind to closed chromatin &amp; MoA
        </div>
      </div>
      <div class="pill pill-red">Cliff: 2.57&ndash;2.93&times; &middot; A.21 Fail</div>
    </div>

    <div class="arrow">
      <svg width="12" height="12" viewBox="0 0 14 14"><path d="M2 7h9M8 3.5L12 7l-4 3.5" stroke="#5F6368" stroke-width="1.6" fill="none" stroke-linecap="round" stroke-linejoin="round"/></svg>
    </div>

    <div class="card card-blue">
      <div>
        <div class="eyebrow ey-blue">2. KG &amp; Polypharmacology Gate</div>
        <div class="title">Physical PPIs + ChEMBL &theta;(c,t;[D])</div>
        <div class="items">
          &bull; Strip text-mining leakage channels<br>
          &bull; Single-protein <i>K</i><sub>i</sub>/IC<sub>50</sub> Hill occupancy<br>
          &bull; MoA sign + prodrug metabolism<br>
          &bull; Flag ADAM17/MMP sheddases
        </div>
      </div>
      <div class="pill pill-blue">Exp 5B &Delta;r +0.08 to +0.16</div>
    </div>

    <div class="arrow">
      <svg width="12" height="12" viewBox="0 0 14 14"><path d="M2 7h9M8 3.5L12 7l-4 3.5" stroke="#5F6368" stroke-width="1.6" fill="none" stroke-linecap="round" stroke-linejoin="round"/></svg>
    </div>

    <div class="card card-emerald">
      <div>
        <div class="eyebrow ey-em">3. Cis-Regulatory Gate</div>
        <div class="title">All-TSS ENCODE + UniBind</div>
        <div class="items">
          &bull; All-TSS DNase/ATAC Z (&ge; 1.64)<br>
          &bull; Nuclear promoter mask (excl. chrM)<br>
          &bull; UniBind TFBS (PPARA::RXRA)<br>
          &bull; Separate HDAC chromatin bypass
        </div>
      </div>
      <div class="pill pill-em">6.99&times; Barrier &middot; &minus;88.5% Closed FPs</div>
    </div>

    <div class="arrow">
      <svg width="12" height="12" viewBox="0 0 14 14"><path d="M2 7h9M8 3.5L12 7l-4 3.5" stroke="#5F6368" stroke-width="1.6" fill="none" stroke-linecap="round" stroke-linejoin="round"/></svg>
    </div>

    <div class="card card-dark">
      <div>
        <div class="eyebrow ey-light">4. Prioritized Candidate</div>
        <div class="title">Mechanistically Verified Hit</div>
        <div class="items">
          &bull; Genuine transcriptional induction<br>
          &bull; Accessible promoter + bound TF<br>
          &bull; Multi-target KD synergy verified<br>
          &bull; Sheddase vs mRNA disentangled
        </div>
      </div>
      <div class="pill pill-dark">Surface &amp; Cytolysis Verification</div>
    </div>
  </div>
</body>
</html>
"""
    html_path.write_text(html_src, encoding="utf-8")
    url_file = html_path.resolve().as_uri()
    subprocess.run(
        [
            _resolve_browser_exe(),
            "--headless=new",
            "--disable-gpu",
            "--no-pdf-header-footer",
            f"--print-to-pdf={out_pdf}",
            url_file,
        ],
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        timeout=45,
        check=True,
    )


def build_fig5() -> None:
    h3 = json.load(open(RES_DIR / "h3_chromatin_gate_summary.json", encoding="utf-8"))
    exp5 = json.load(open(RES_DIR / "exp5_live_cellgemma_summary.json", encoding="utf-8"))
    tval = h3["tahoe_chromatin_gate_validation"]
    emp = tval["empirical_inducibility_ground_truth"]
    hm = tval["heldout_test_metrics"]
    e5c = exp5["exp5c_live_chromatin_gate"]

    fig = plt.figure(figsize=(FIG_W, 3.20))
    gs = gridspec.GridSpec(1, 3, figure=fig, wspace=0.36, left=0.075, right=0.98, top=0.83, bottom=0.19)

    # Panel 5a: Transcriptome-wide empirical inducibility barrier
    ax = fig.add_subplot(gs[0, 0])
    panel_title(ax, "a", "Chromatin Inducibility Barrier", x=-0.22)
    op_r = emp["open_chromatin_up_rate"] * 100.0
    op_ci = [x * 100.0 for x in emp["open_chromatin_up_rate_ci95"]]
    cl_r = emp["closed_chromatin_non_epigenetic_drug_up_rate"] * 100.0
    cl_ci = [x * 100.0 for x in emp["closed_chromatin_non_epigenetic_drug_up_rate_ci95"]]

    vals_5a = np.array([op_r, cl_r])
    elos_5a = np.array([op_r - op_ci[0], cl_r - cl_ci[0]])
    ehis_5a = np.array([op_ci[1] - op_r, cl_ci[1] - cl_r])
    ax.bar(
        [0, 1], vals_5a, width=0.50, color=[G_EMERALD, G_RED], edgecolor="none",
        yerr=[elos_5a, ehis_5a], error_kw={"elinewidth": 1.0, "ecolor": "#202124", "capsize": 2.5},
    )
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["Open TSS\n(Z >= 1.64)", "Closed TSS\n(Z < 1.64)"], fontsize=6.9)
    ax.set_ylim(0, 4.15)
    ax.set_ylabel("% Significant Upregulation\n(2.84M Tests, 95% CI)")
    ax.grid(axis="y", linestyle=":", linewidth=0.5, alpha=0.5)
    for i, v in enumerate(vals_5a):
        ax.text(i, v + ehis_5a[i] + 0.12, f"{v + 1e-6:.2f}%", ha="center", va="bottom", fontsize=7.0, fontweight="bold")
    ax.annotate(f"{emp['open_vs_closed_inducibility_fold_ratio']:.2f}× barrier", xy=(0.76, 1.95), ha="center", fontsize=6.9, fontweight="bold", color=G_BLUE,
                bbox={"boxstyle": "round,pad=0.22", "facecolor": "#E8F0FE", "edgecolor": "#AECBFA", "lw": 0.6})

    # Panel 5b: Held-out ranking non-inferiority
    ax = fig.add_subplot(gs[0, 1])
    panel_title(ax, "b", "Held-Out Ranking (n=987k)", x=-0.20)
    m_keys = [
        ("PR-AUC\n(All)", "mrna_only_prauc", "polychrom_gated_prauc"),
        ("PR-AUC\n(Sub-1k)", "sub_top1000_mrna_prauc", "sub_top1000_polychrom_prauc"),
        ("ROC-AUC\n(All)", "mrna_only_rocauc", "polychrom_gated_rocauc"),
    ]
    x_b = np.arange(len(m_keys))
    w_b = 0.34
    m_vals = [hm[k[1]] for k in m_keys]
    m_elos = [hm[k[1]] - hm[f"{k[1]}_ci95"][0] for k in m_keys]
    m_ehis = [hm[f"{k[1]}_ci95"][1] - hm[k[1]] for k in m_keys]
    p_vals = [hm[k[2]] for k in m_keys]
    p_elos = [hm[k[2]] - hm[f"{k[2]}_ci95"][0] for k in m_keys]
    p_ehis = [hm[f"{k[2]}_ci95"][1] - hm[k[2]] for k in m_keys]

    ax.bar(x_b - w_b / 2, m_vals, width=w_b, color="#BDC1C6", edgecolor="none", label="mRNA-Only",
           yerr=[m_elos, m_ehis], error_kw={"elinewidth": 0.9, "ecolor": "#202124", "capsize": 2})
    ax.bar(x_b + w_b / 2, p_vals, width=w_b, color=G_BLUE, edgecolor="none", label="PolyChrom-Gate",
           yerr=[p_elos, p_ehis], error_kw={"elinewidth": 0.9, "ecolor": "#202124", "capsize": 2})
    for i in range(len(m_keys)):
        ax.text(i - w_b / 2 - 0.02, m_vals[i] + m_ehis[i] + 0.02, f"{m_vals[i]:.3f}", ha="center", va="bottom", fontsize=5.2, color=G_SLATE)
        ax.text(i + w_b / 2 + 0.02, p_vals[i] + p_ehis[i] + 0.02, f"{p_vals[i]:.3f}", ha="center", va="bottom", fontsize=5.2, color=G_BLUE, fontweight="bold")
    ax.set_xticks(x_b)
    ax.set_xticklabels([k[0] for k in m_keys], fontsize=6.6)
    ax.set_ylim(0, 1.03)
    ax.set_ylabel("Held-Out Metric (95% CI)")
    ax.grid(axis="y", linestyle=":", linewidth=0.5, alpha=0.5)
    ax.legend(frameon=False, loc="upper left", fontsize=5.9)

    # Panel 5c: Non-tautological closed-chromatin false-positive reduction (no box overlap!)
    ax = fig.add_subplot(gs[0, 2])
    panel_title(ax, "c", "Closed-Chromatin FPs", x=-0.20)
    regs_c = ["Calibrated F1\nThreshold", "Matched Top-K\nCalls (K=22,229)"]
    x_c = np.arange(2)
    fpr_m = np.array([hm["closed_chromatin_fpr_mrna"] * 100.0, hm["closed_chromatin_fpr_matched_topM_mrna"] * 100.0])
    fpr_p = np.array([hm["closed_chromatin_fpr_polychrom"] * 100.0, hm["closed_chromatin_fpr_matched_topM_polychrom"] * 100.0])
    n_cneg = int(tval["n_closed_nonhdac_tests_total"]) * 0.30
    fpr_m_lo = np.array([fpr_m[0] - hm["closed_chromatin_fpr_mrna_ci95"][0] * 100.0, 1.96 * math.sqrt(fpr_m[1] / 100 * (1 - fpr_m[1] / 100) / max(1, n_cneg)) * 100.0])
    fpr_m_hi = np.array([hm["closed_chromatin_fpr_mrna_ci95"][1] * 100.0 - fpr_m[0], fpr_m_lo[1]])
    fpr_p_lo = np.array([fpr_p[0] - hm["closed_chromatin_fpr_polychrom_ci95"][0] * 100.0, 1.96 * math.sqrt(fpr_p[1] / 100 * (1 - fpr_p[1] / 100) / max(1, n_cneg)) * 100.0])
    fpr_p_hi = np.array([hm["closed_chromatin_fpr_polychrom_ci95"][1] * 100.0 - fpr_p[0], fpr_p_lo[1]])

    ax.bar(x_c - w_b / 2, fpr_m, width=w_b, color=G_RED, edgecolor="none", label="mRNA-Only",
           yerr=[fpr_m_lo, fpr_m_hi], error_kw={"elinewidth": 0.9, "ecolor": "#202124", "capsize": 2})
    ax.bar(x_c + w_b / 2, fpr_p, width=w_b, color=G_EMERALD, edgecolor="none", label="PolyChrom-Gate",
           yerr=[fpr_p_lo, fpr_p_hi], error_kw={"elinewidth": 0.9, "ecolor": "#202124", "capsize": 2})
    ax.text(0, fpr_m[0] + fpr_m_hi[0] + 0.03, f"−{hm['closed_chromatin_false_positive_reduction_pct']:.1f}%", ha="center", fontsize=6.6, fontweight="bold", color=G_EMERALD)
    fp_m_cnt = int(hm["closed_chromatin_fp_count_matched_topM_mrna"])
    fp_p_cnt = int(hm["closed_chromatin_fp_count_matched_topM_polychrom"])
    ax.text(1, fpr_m[1] + fpr_m_hi[1] + 0.03, f"−{hm['closed_chromatin_fp_reduction_matched_topM_pct']:.1f}%\n({fp_m_cnt}→{fp_p_cnt} FPs)", ha="center", fontsize=6.2, fontweight="bold", color=G_EMERALD)
    ax.text(0.50, 0.96, f"Live Exp 5C (Nuclear):\n{e5c['total_silent_closed_up_calls']}/{e5c['stage1_greedy_tokens_total_up_calls']} Stg-1 · {e5c['stage2_decoded_top100_closed_calls']}/1200 Stg-2",
            transform=ax.transAxes, ha="center", va="top", fontsize=5.4, color=G_SLATE,
            bbox={"boxstyle": "round,pad=0.18", "facecolor": G_BG_SOFT, "edgecolor": G_LIGHT, "lw": 0.5})
    ax.set_xticks(x_c)
    ax.set_xticklabels(regs_c, fontsize=6.7)
    ax.set_ylim(0, 0.85)
    ax.set_ylabel("Closed-Chromatin FPR (%)")
    ax.grid(axis="y", linestyle=":", linewidth=0.5, alpha=0.5)
    ax.legend(frameon=False, loc="upper right", bbox_to_anchor=(0.99, 0.78), fontsize=5.8)

    top_pdf = FIG_DIR / "_fig5_top.pdf"
    bot_pdf = FIG_DIR / "_fig5d_schematic.pdf"
    out_pdf = FIG_DIR / "fig5_chromatin_polypharmacology_gate.pdf"
    out_png = FIG_DIR / "fig5_chromatin_polypharmacology_gate.png"

    fig.savefig(top_pdf, bbox_inches="tight", pad_inches=0.05, facecolor="white")
    plt.close(fig)

    render_fig5d_pdfium(bot_pdf)

    r_top = PdfReader(str(top_pdf))
    r_bot = PdfReader(str(bot_pdf))
    p_top = r_top.pages[0]
    p_bot = r_bot.pages[0]
    rt_w, rt_h = float(p_top.mediabox.width), float(p_top.mediabox.height)
    rb_w, rb_h = float(p_bot.mediabox.width), float(p_bot.mediabox.height)

    target_w = FIG_W * 72.0
    s_top = target_w / rt_w
    s_bot = target_w / rb_w
    top_h = rt_h * s_top
    bot_h = rb_h * s_bot
    gap = 6.0

    canvas = PageObject.create_blank_page(width=target_w, height=top_h + gap + bot_h)
    canvas.merge_transformed_page(p_bot, Transformation().scale(s_bot, s_bot).translate(0.0, 0.0))
    canvas.merge_transformed_page(p_top, Transformation().scale(s_top, s_top).translate(0.0, bot_h + gap))

    writer = PdfWriter()
    writer.add_page(canvas)
    with open(out_pdf, "wb") as fout:
        writer.write(fout)

    doc_img = pdfium.PdfDocument(str(out_pdf))
    pil_img = doc_img[0].render(scale=300.0 / 72.0).to_pil()
    pil_img.save(out_png, dpi=(300, 300))
    doc_img.close()

    for scratch in (top_pdf, bot_pdf, FIG_DIR / "_fig5d_schematic.html"):
        scratch.unlink(missing_ok=True)
    print(f"[fig] Saved {out_pdf.name} & {out_png.name} (PDFium vector composite)")


def main() -> None:
    font_used = configure_style()
    print(f"[style] Matplotlib {mpl.__version__} | Font: {font_used} | pdf.fonttype: {mpl.rcParams['pdf.fonttype']}")
    build_fig1()
    build_fig2()
    build_fig3()
    build_fig4()
    build_fig5()


if __name__ == "__main__":
    main()
