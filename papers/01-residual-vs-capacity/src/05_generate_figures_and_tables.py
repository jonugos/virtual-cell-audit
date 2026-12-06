"""Generate all 5 DeepMind CellGemma-style multi-panel figures (7.2 in, DM Sans, Type 42 PDF + 300 DPI PNG) & tables."""

from __future__ import annotations

import json
from pathlib import Path
from adjustText import adjust_text
import matplotlib
matplotlib.use("Agg")
from matplotlib.colors import LinearSegmentedColormap
from matplotlib import font_manager
from matplotlib.patches import Patch, Rectangle
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

PAPER_DIR = Path(__file__).resolve().parents[1]
RESULTS_DIR = PAPER_DIR / "results"
FIG_DIR = PAPER_DIR / "figures"
DATA_DIR = PAPER_DIR / "data"
FONT_DIR = FIG_DIR / "fonts"
FIG_DIR.mkdir(parents=True, exist_ok=True)

# DeepMind CellGemma Editorial Palette
DM_PAL = {
    "cobalt": "#0B57D0",
    "blue": "#1A73E8",
    "teal": "#007B83",
    "cyan": "#12B5CB",
    "coral": "#D93025",
    "amber": "#E37400",
    "purple": "#7C3AED",
    "slate": "#475569",
    "muted": "#94A3B8",
    "track": "#E2E8F0",
    "ink": "#0F172A",
    "band_ctrl": "#F1F5F9",
    "band_ms": "#F8FAFC",
    "band_win": "#EBF5FF",
}

ARCH_COLORS = {
    "Rhaister+": DM_PAL["teal"],
    "MLP": DM_PAL["amber"],
    "GATv2": DM_PAL["blue"],
    "GEARS": DM_PAL["purple"],
    "CellGemma": DM_PAL["coral"],
    "MeanShift": DM_PAL["slate"],
}

ARCH_LABELS = {
    "Rhaister+": "Rhaister+",
    "MLP": "MLP",
    "GATv2": "GATv2-lite",
    "GEARS": "GEARS-lite",
}

FLOPS_PER_CELL = {
    "Rhaister+": 1.4e5,
    "GATv2": 1.98e7,
    "MLP": 1.87e7,
    "GEARS": 4.8e8,
    "CellGemma (4.5B)": 9.3e12,
}


def setup_deepmind_style() -> None:
    """Register Google Fonts DM Sans static TTFs and apply clean DeepMind typography & Type 42 PDF embedding."""
    for ttf_name in ("DMSans-Regular.ttf", "DMSans-Medium.ttf", "DMSans-Bold.ttf"):
        fp = FONT_DIR / ttf_name
        if fp.exists():
            font_manager.fontManager.addfont(str(fp))

    plt.rcParams.update(
        {
            "font.family": "DM Sans",
            "font.sans-serif": ["DM Sans", "Arial", "DejaVu Sans"],
            "mathtext.fontset": "stixsans",
            "font.size": 7.8,
            "axes.titlesize": 8.8,
            "axes.titleweight": "bold",
            "axes.labelsize": 7.8,
            "axes.labelcolor": DM_PAL["ink"],
            "axes.titlecolor": DM_PAL["ink"],
            "text.color": DM_PAL["ink"],
            "xtick.labelsize": 7.0,
            "ytick.labelsize": 7.0,
            "xtick.color": DM_PAL["slate"],
            "ytick.color": DM_PAL["ink"],
            "legend.fontsize": 6.8,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.edgecolor": "#CBD5E1",
            "axes.linewidth": 0.7,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "savefig.facecolor": "#FFFFFF",
            "figure.facecolor": "#FFFFFF",
        }
    )


def panel_tag(ax: plt.Axes, letter: str, x: float = -0.14, y: float = 1.10) -> None:
    ax.text(x, y, letter, transform=ax.transAxes, fontsize=10.5, fontweight="bold", color=DM_PAL["ink"], va="top", ha="left")


def clean_horizontal_axes(ax: plt.Axes) -> None:
    """Remove top/right/left spines and y-tick marks for crisp DeepMind horizontal layout."""
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0, pad=4)


def draw_gauntlet_bands(ax: plt.Axes, ctrl_x: float, ms_x: float, xmin: float, xmax: float) -> None:
    """CellGemma Fig. 3a-style 3-regime vertical background bands."""
    ax.axvspan(xmin, ctrl_x, color=DM_PAL["band_ctrl"], zorder=0)
    ax.axvspan(ctrl_x, ms_x, color=DM_PAL["band_ms"], zorder=0)
    ax.axvspan(ms_x, xmax, color=DM_PAL["band_win"], zorder=0)
    ax.axvline(ctrl_x, color="#94A3B8", linestyle=":", linewidth=0.8, zorder=1)
    ax.axvline(ms_x, color=DM_PAL["slate"], linestyle="--", linewidth=1.0, zorder=1)


def save_fig(fig: plt.Figure, stem: str) -> None:
    from matplotlib.transforms import Bbox

    fig.canvas.draw()
    tb = fig.get_tightbbox(fig.canvas.get_renderer())
    w_tb = tb.x1 - tb.x0
    if w_tb < 7.20:
        pad_x = 0.5 * (7.20 - w_tb)
        box = Bbox.from_extents(tb.x0 - pad_x, tb.y0 - 0.05, tb.x1 + pad_x, tb.y1 + 0.05)
    else:
        box = Bbox.from_extents(tb.x0 - 0.04, tb.y0 - 0.05, tb.x1 + 0.04, tb.y1 + 0.05)
    fig.savefig(FIG_DIR / f"{stem}.pdf", bbox_inches=box, dpi=300)
    fig.savefig(FIG_DIR / f"{stem}.png", dpi=300, bbox_inches=box)
    plt.close(fig)
    print(f"[FIGURE] Saved {stem}.pdf and {stem}.png ({box.width:.2f} in DeepMind UI)", flush=True)


# ---------------------------------------------------------------------------
# Figure 1: Formulation vs Capacity (Matched 30-Setting Gauntlet, 13-Split Factorial, Non-Pseudoreplicated ANOVA & Shapley)
# ---------------------------------------------------------------------------
def make_fig1(df_sum: pd.DataFrame) -> None:
    meta = json.loads((RESULTS_DIR / "published_32settings_meta_summary.json").read_text(encoding="utf-8"))
    decomp30 = pd.read_csv(RESULTS_DIR / "published_matched30_decomposition.csv")
    df_anova = pd.read_csv(RESULTS_DIR / "factorial_anova_within_split_design_variance.csv")
    df_shap = pd.read_csv(RESULTS_DIR / "shapley_gain_attribution.csv")

    fig = plt.figure(figsize=(7.2, 6.45))
    gs = fig.add_gridspec(2, 2, hspace=0.44, wspace=0.42)

    # Panel a: Matched 30-Setting Published Regime-Shaded Gauntlet Dot Plot
    ax_a = fig.add_subplot(gs[0, 0])
    m30 = meta["matched_30settings"]["pearson_delta"]
    items_a = [
        ("C2S_Scale_27B", "C2S-Scale 27B (Direct)", DM_PAL["muted"]),
        ("MLP", r"MLP Direct ($\alpha$=1)", DM_PAL["amber"]),
        ("TxPert", r"TxPert Direct ($\alpha$=1)", DM_PAL["teal"]),
        ("MS", r"Mean-Shift Prior ($\bar{\Delta}$)", DM_PAL["slate"]),
        ("MLP_Residual", r"MLP + $\bar{\Delta}$ Residual ($\alpha$=1)", DM_PAL["blue"]),
        ("CellGemma_a1", r"CellGemma ($\bar{\Delta}$, $\alpha$=1)", DM_PAL["cyan"]),
        ("CellGemma", r"CellGemma ($\bar{\Delta}$, $\alpha$=50)", DM_PAL["coral"]),
    ]
    y_a = np.arange(len(items_a))
    vals_a = [m30[k]["normalized_recovery"] for k, _, _ in items_a]
    cols_a = [c for _, _, c in items_a]
    ms_v = m30["MS"]["normalized_recovery"]

    draw_gauntlet_bands(ax_a, 0.0, ms_v, 0.0, 0.62)
    for yi, val, col in zip(y_a, vals_a, cols_a):
        ax_a.plot([0.0, val], [yi, yi], color=col, linewidth=1.8, alpha=0.55, zorder=2)
        ax_a.scatter([val], [yi], color=col, s=46, zorder=4)
        ax_a.text(
            val + 0.013, yi, f"{val:.3f}", va="center", ha="left", fontsize=6.7, fontweight="medium", color=DM_PAL["ink"],
            bbox={"boxstyle": "square,pad=0.04", "facecolor": "#FFFFFF", "edgecolor": "none", "alpha": 0.72}, zorder=5,
        )

    ax_a.set_yticks(y_a)
    ax_a.set_yticklabels([lbl for _, lbl, _ in items_a], fontsize=6.7)
    ax_a.set_xlim(0.0, 0.62)
    ax_a.set_ylim(-0.75, len(items_a) - 0.15)
    clean_horizontal_axes(ax_a)
    ax_a.set_xlabel("Normalized Recovery (Matched N = 30 Settings)")
    ax_a.set_title("Published 30-Setting Formulation Gauntlet", pad=8)

    comb_pct = float(decomp30.iloc[-1]["share_of_total_gap_pct"])
    ax_a.text(
        0.605, -0.58,
        f"Formulation = {comb_pct:.1f}% of gap\n"
        + r"($\bar{\Delta}$ Prior 70.9% + $\alpha$=50 8.5%)",
        ha="right", va="bottom", fontsize=6.0, fontweight="bold", color=DM_PAL["cobalt"],
        bbox={"boxstyle": "round,pad=0.24", "facecolor": "#FFFFFF", "edgecolor": DM_PAL["cobalt"], "lw": 0.6}, zorder=6,
    )
    panel_tag(ax_a, "a", x=-0.38, y=1.11)

    # Panel b: Controlled 13-Split Official Table A.2 Factorial Benchmark (Flat bars, no black edge)
    ax_b = fig.add_subplot(gs[0, 1])
    sub_off = df_sum[df_sum["official_a2_regime"]].copy()
    archs = ["Rhaister+", "MLP", "GATv2", "GEARS"]
    regimes_4 = [
        ("direct", 1.0, r"Direct ($\alpha$=1)", "#CBD5E1"),
        ("direct", 50.0, r"Direct ($\alpha$=50)", "#94A3B8"),
        ("residual", 1.0, r"$\bar{\Delta}$ Res ($\alpha$=1)", DM_PAL["blue"]),
        ("residual", 50.0, r"$\bar{\Delta}$ Res ($\alpha$=50)", DM_PAL["coral"]),
    ]
    ms_loc = float(sub_off[sub_off["architecture"] == "MeanShift"]["norm_recovery_pearson"].mean())
    ax_b.axhspan(ms_loc, 0.92, color=DM_PAL["band_win"], zorder=0)
    ax_b.axhspan(0.0, ms_loc, color=DM_PAL["band_ms"], zorder=0)
    ax_b.axhline(ms_loc, color=DM_PAL["slate"], linestyle="--", linewidth=0.95, label=f"Mean Shift ({ms_loc:.3f})", zorder=1)
    ax_b.axhline(0.0, color="#94A3B8", linestyle=":", linewidth=0.8, zorder=1)

    x_b = np.arange(len(archs))
    w_b = 0.19
    for idx_r, (obj, alp, lbl, col) in enumerate(regimes_4):
        means, errs = [], []
        for a in archs:
            s = sub_off[(sub_off["architecture"] == a) & (sub_off["objective"] == obj) & (sub_off["alpha"] == alp)]["norm_recovery_pearson"]
            means.append(float(s.mean()))
            errs.append(float(s.std(ddof=1) / max(1.0, np.sqrt(len(s)))))
        ax_b.bar(
            x_b + (idx_r - 1.5) * w_b,
            means,
            width=w_b,
            yerr=errs,
            capsize=1.8,
            color=col,
            edgecolor="none",
            label=lbl,
            error_kw={"lw": 0.7, "ecolor": DM_PAL["ink"]},
            zorder=3,
        )
    ax_b.set_ylim(0.0, 0.92)
    ax_b.set_xticks(x_b)
    ax_b.set_xticklabels([ARCH_LABELS[a] for a in archs], fontweight="medium", fontsize=7.0)
    ax_b.set_ylabel("Normalized Recovery (n = 13 splits)")
    ax_b.set_title("Controlled 4 × 2 × 2 Benchmark", pad=8)
    ax_b.legend(frameon=False, ncol=2, loc="upper left", fontsize=6.0, columnspacing=0.8, handlelength=1.2)
    panel_tag(ax_b, "b", x=-0.20, y=1.11)

    # Panel c: Non-Pseudoreplicated Split-Blocked Factorial ANOVA (Within-Split Variance + Residual Error!)
    ax_c = fig.add_subplot(gs[1, 0])
    an_plot = df_anova[~df_anova["term"].isin(["split", "Total"])].copy()
    term_map = {
        "objective": r"Residual Prior ($\bar{\Delta}$ vs Direct)",
        "objective:alpha_str": r"Prior $\times\;\alpha$ Interaction",
        "architecture:objective": r"Architecture $\times$ Prior",
        "architecture": "Model Architecture",
        "architecture:alpha_str": r"Architecture $\times\;\alpha$",
        "alpha_str": r"Asymmetric Loss ($\alpha$)",
        "Residual": "Residual Error (Unexplained)",
    }
    an_plot["label"] = an_plot["term"].map(lambda t: term_map.get(t, t))
    an_plot = an_plot.sort_values("pct_within_split_ss", ascending=True)
    cols_c = [
        "#CBD5E1" if t == "Residual" else (DM_PAL["coral"] if ("objective" in t and "architecture" not in t) else DM_PAL["cobalt"])
        for t in an_plot["term"]
    ]
    bars_c = ax_c.barh(an_plot["label"], an_plot["pct_within_split_ss"], color=cols_c, edgecolor="none", height=0.62)
    for b, v, pv in zip(bars_c, an_plot["pct_within_split_ss"], an_plot["p_value"]):
        sig = "" if pd.isna(pv) else ("***" if pv < 1e-3 else ("**" if pv < 1e-2 else ("*" if pv < 0.05 else "")))
        ax_c.text(v + 0.9, b.get_y() + b.get_height() / 2, f"{v:.1f}%{sig}", va="center", fontsize=6.6, color=DM_PAL["ink"])
    ax_c.set_xlim(0, max(an_plot["pct_within_split_ss"].max() * 1.24, 58))
    clean_horizontal_axes(ax_c)
    ax_c.set_xlabel("% of Within-Split Variance (n = 416 Models)")
    ax_c.set_title("Split-Blocked Type II ANOVA Attribution", pad=8)
    panel_tag(ax_c, "c", x=-0.38, y=1.11)

    # Panel d: Magic-Free 3-Player Empirical Shapley Attribution (13 Splits)
    ax_d = fig.add_subplot(gs[1, 1])
    shap_labels = {
        "Residual_Prior": "Split-Dependent\n" + r"$\bar{\Delta}$ Prior",
        "Asymmetric_Alpha50": "Asymmetric\n" + r"$\alpha$=50 Loss",
        "Domain_Graph_Arch": "Graph / Kernel\nArchitecture",
    }
    df_s = df_shap.copy()
    df_s["pretty"] = df_s["component"].map(lambda c: shap_labels.get(c, c))
    cols_d = [DM_PAL["coral"], DM_PAL["amber"], DM_PAL["teal"]]
    ax_d.axhline(0.0, color=DM_PAL["slate"], linewidth=0.8, zorder=1)
    bars_d = ax_d.bar(df_s["pretty"], df_s["pct_of_total_gain"], color=cols_d, edgecolor="none", width=0.50, zorder=3)
    for b, pct, raw_v in zip(bars_d, df_s["pct_of_total_gain"], df_s["shapley_norm_recovery"]):
        if pct >= 0:
            ax_d.text(b.get_x() + b.get_width() / 2, pct + 2.0, f"{pct:.1f}%\n({raw_v:+.3f})", ha="center", va="bottom", fontsize=6.4, fontweight="bold")
        else:
            ax_d.text(b.get_x() + b.get_width() / 2, pct - 2.2, f"{pct:.1f}%\n({raw_v:+.3f})", ha="center", va="top", fontsize=6.4, fontweight="bold")
    form_pct = float(df_s[df_s["component"].isin(["Residual_Prior", "Asymmetric_Alpha50"])]["pct_of_total_gain"].sum())
    ax_d.set_ylim(min(-58.0, float(df_s["pct_of_total_gain"].min()) - 22.0), max(float(df_s["pct_of_total_gain"].max()) * 1.28, 128.0))
    ax_d.set_ylabel("Exact 3-Player Shapley Share (%)")
    ax_d.set_title(f"Empirical Shapley (Formulation = {form_pct:.1f}%)", pad=8)
    ax_d.tick_params(axis="x", labelsize=6.6)
    panel_tag(ax_d, "d", x=-0.20, y=1.11)

    save_fig(fig, "fig1_factorial_decomposition")


# ---------------------------------------------------------------------------
# Figure 2: DeepMind Fig 1b-Style White-Gutter Waffle Matrix + Paired Forest + Same-Panel Pareto
# ---------------------------------------------------------------------------
def make_fig2(df_sum: pd.DataFrame) -> None:
    df_wilcox = pd.read_csv(RESULTS_DIR / "h1_paired_wilcoxon_bh.csv")

    fig = plt.figure(figsize=(7.2, 8.10))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.45, 1.0], hspace=0.40, wspace=0.38)

    # Panel a: White-Gutter Waffle Matrix (10 model rows x 13 splits) + 2 right-hand track-and-fill columns
    ax_a = fig.add_subplot(gs[0, :])
    sub_off = df_sum[df_sum["official_a2_regime"]].copy()
    row_specs = [
        ("GEARS", "residual", 50.0, r"GEARS-lite Res ($\alpha$=50)"),
        ("MLP", "residual", 50.0, r"MLP $\bar{\Delta}$ Res ($\alpha$=50)"),
        ("GATv2", "residual", 50.0, r"GATv2-lite Res ($\alpha$=50)"),
        ("Rhaister+", "residual", 50.0, r"Rhaister+ Res ($\alpha$=50)"),
        ("MeanShift", "residual", 0.0, r"Mean Shift Prior ($\bar{\Delta}$)"),
        ("GATv2", "direct", 1.0, r"GATv2-lite Direct ($\alpha$=1)"),
        ("GEARS", "direct", 1.0, r"GEARS-lite Direct ($\alpha$=1)"),
        ("Rhaister+", "direct", 1.0, r"Rhaister+ Direct ($\alpha$=1)"),
        ("MLP", "direct", 1.0, r"MLP Direct ($\alpha$=1)"),
        ("Control", "direct", 0.0, "Control Baseline"),
    ]
    split_cols = [
        ("sciplex_unseen_pert_cell", "SciPlex Pert×Cell", "DRUG (SciPlex 3)"),
        ("sciplex_unseen_drug", "SciPlex Scaffold", "DRUG (SciPlex 3)"),
        ("sciplex_unseen_moa", "SciPlex MoA", "DRUG (SciPlex 3)"),
        ("sciplex_unseen_cell", "SciPlex Cell Line", "DRUG (SciPlex 3)"),
        ("norman_both_seen", "Norman Both Seen", "GENETIC (Norman / Replogle)"),
        ("norman_one_seen", "Norman One Seen", "GENETIC (Norman / Replogle)"),
        ("norman_both_unseen", "Norman 2 Unseen", "GENETIC (Norman / Replogle)"),
        ("replogle_k562_unseen_gene", "K562 Gene KD", "GENETIC (Norman / Replogle)"),
        ("dong_unseen_pert_cell", "Dong Pert×Cell", "CYTOKINE (Dong / Kang)"),
        ("dong_unseen_pert", "Dong Cytokine", "CYTOKINE (Dong / Kang)"),
        ("dong_unseen_cell_type", "Dong Lineage", "CYTOKINE (Dong / Kang)"),
        ("kang_unseen_donor", "Kang Donor", "CYTOKINE (Dong / Kang)"),
        ("kang_unseen_cell_type", "Kang Cell Type", "CYTOKINE (Dong / Kang)"),
    ]
    n_rows, n_cols = len(row_specs), len(split_cols)
    mat_p = np.zeros((n_rows, n_cols))
    mean_nr = np.zeros(n_rows)
    for i, (ar, ob, al, _) in enumerate(row_specs):
        sub_r = sub_off[(sub_off["architecture"] == ar) & (sub_off["objective"] == ob) & (sub_off["alpha"] == al)]
        mean_nr[i] = float(sub_r["norm_recovery_pearson"].mean())
        for j, (sp_n, _, _) in enumerate(split_cols):
            v = sub_r[sub_r["split"] == sp_n]["pearson_delta"]
            mat_p[i, j] = float(v.iat[0]) if len(v) else np.nan
    mean_p = np.nanmean(mat_p, axis=1)

    cmap_dm = LinearSegmentedColormap.from_list("dm_cobalt", ["#F1F5F9", "#BFDBFE", "#3B82F6", "#0B57D0", "#08306B"])
    ax_a.set_xlim(-0.1, n_cols + 4.85)
    ax_a.set_ylim(-0.2, n_rows + 2.65)

    # Render Waffle Cells with crisp 1.5pt white gutters
    for i in range(n_rows):
        y_row = n_rows - 1 - i
        for j in range(n_cols):
            val = mat_p[i, j]
            norm_v = np.clip(val / 0.85, 0.0, 1.0)
            rgba = cmap_dm(norm_v)
            rect = Rectangle((j + 0.05, y_row + 0.06), 0.90, 0.88, facecolor=rgba, edgecolor="#FFFFFF", linewidth=1.3)
            ax_a.add_patch(rect)
            txt_col = "#FFFFFF" if norm_v > 0.52 else DM_PAL["ink"]
            txt = f"{val:.2f}".replace("0.", ".").replace("-0.", "-.")
            ax_a.text(j + 0.50, y_row + 0.50, txt, ha="center", va="center", fontsize=5.9, color=txt_col, fontweight="medium")

        # Summary Track-and-Fill Bars (Mean Pearson Δ and Normalized Recovery)
        for col_off, s_val, col_fill in [(n_cols + 0.35, mean_p[i], DM_PAL["cobalt"]), (n_cols + 2.60, mean_nr[i], DM_PAL["teal"])]:
            track = Rectangle((col_off, y_row + 0.22), 1.25, 0.56, facecolor=DM_PAL["track"], edgecolor="none")
            ax_a.add_patch(track)
            fill_w = 1.25 * np.clip(s_val, 0.0, 1.0)
            if fill_w > 0:
                fill = Rectangle((col_off, y_row + 0.22), fill_w, 0.56, facecolor=col_fill, edgecolor="none")
                ax_a.add_patch(fill)
            ax_a.text(col_off + 1.35, y_row + 0.50, f"{s_val:.3f}", ha="left", va="center", fontsize=6.0, fontweight="bold", color=DM_PAL["ink"])

    # Modality Group Headers & Separator Lines cleanly above rotated split names
    group_spans = [("DRUG (SciPlex 3)", 0, 4), ("GENETIC (Norman / Replogle)", 4, 8), ("CYTOKINE (Dong / Kang)", 8, 13)]
    for glbl, s0, s1 in group_spans:
        ax_a.plot([s0 + 0.08, s1 - 0.08], [n_rows + 1.98, n_rows + 1.98], color=DM_PAL["ink"], linewidth=1.1)
        ax_a.text(0.5 * (s0 + s1), n_rows + 2.12, glbl, ha="center", va="bottom", fontsize=6.6, fontweight="bold", color=DM_PAL["ink"])

    for j, (_, xl, _) in enumerate(split_cols):
        ax_a.text(j + 0.35, n_rows + 0.14, xl, ha="left", va="bottom", rotation=32, fontsize=5.9, color=DM_PAL["slate"])

    ax_a.text(n_cols + 1.15, n_rows + 0.25, "MEAN\n" + r"PEARSON $\Delta$", ha="center", va="bottom", fontsize=5.8, fontweight="bold", color=DM_PAL["cobalt"])
    ax_a.text(n_cols + 3.40, n_rows + 0.25, "NORMALIZED\nRECOVERY", ha="center", va="bottom", fontsize=5.8, fontweight="bold", color=DM_PAL["teal"])

    ax_a.set_yticks([n_rows - 1 - i + 0.5 for i in range(n_rows)])
    ax_a.set_yticklabels([r[3] for r in row_specs], fontsize=6.7, fontweight="medium")
    ax_a.set_xticks([])
    for sp_k in ("top", "right", "bottom", "left"):
        ax_a.spines[sp_k].set_visible(False)
    ax_a.tick_params(axis="y", length=0, pad=2)
    ax_a.set_title(r"Per-Split Held-Out Pearson $\Delta$ Across 13 Control-Disjoint Settings", pad=12, loc="left")
    panel_tag(ax_a, "a", x=-0.19, y=1.06)

    # Panel b: Condition-Paired Formulation Lift Forest Plot (Residual α=50 - Direct α=1)
    ax_b = fig.add_subplot(gs[1, 0])
    w_res_dir = df_wilcox[df_wilcox["comparison"].str.contains("vs Direct")].copy()
    w_agg = (
        w_res_dir.groupby("split", sort=False)
        .agg(mean_diff=("mean_diff", "mean"), ci_lo=("ci95_low", "mean"), ci_hi=("ci95_high", "mean"), min_q=("q_value_bh", "min"))
        .reset_index()
    )
    y_i = np.arange(len(w_agg))
    ax_b.axvline(0.0, color=DM_PAL["slate"], linestyle="--", linewidth=0.9)
    ax_b.errorbar(
        w_agg["mean_diff"], y_i,
        xerr=[w_agg["mean_diff"] - w_agg["ci_lo"], w_agg["ci_hi"] - w_agg["mean_diff"]],
        fmt="o", color=DM_PAL["coral"], ecolor=DM_PAL["ink"], elinewidth=1.0, capsize=2.0, markersize=4.0,
    )
    ax_b.set_yticks(y_i)
    ax_b.set_yticklabels([dict((s, l) for s, l, _ in split_cols).get(sp, sp) for sp in w_agg["split"]], fontsize=6.4)
    for yi, md, hi, qv in zip(y_i, w_agg["mean_diff"], w_agg["ci_hi"], w_agg["min_q"]):
        stars = "***" if qv < 1e-3 else ("**" if qv < 1e-2 else ("*" if qv < 0.05 else ""))
        ax_b.text(max(hi, 0.0) + 0.012, yi, f"{md:+.2f}{stars}", va="center", fontsize=6.1, color=DM_PAL["ink"])
    ax_b.set_xlim(min(-0.18, float(w_agg["ci_lo"].min()) - 0.04), float(w_agg["ci_hi"].max()) + 0.14)
    clean_horizontal_axes(ax_b)
    ax_b.set_xlabel(r"Paired $\Delta$ Pearson $\Delta$ [Res($\alpha$=50) $-$ Dir($\alpha$=1)]")
    ax_b.set_title("Condition-Paired Lift (95% CI, BH-FDR)", pad=8)
    panel_tag(ax_b, "b", x=-0.34, y=1.10)

    # Panel c: Strictly Apples-to-Apples Compute-Fidelity Pareto on Matched 24-Condition Replogle K562 Panel
    ax_c = fig.add_subplot(gs[1, 1])
    h2h_path = RESULTS_DIR / "cellgemma_4bit_head_to_head_summary.csv"
    df_h2h = pd.read_csv(h2h_path) if h2h_path.exists() else pd.DataFrame()
    if len(df_h2h) > 0:
        ms_panel = df_h2h[df_h2h["model_variant"] == "MeanShift_residual_a0_filtered"]["mean_norm_recovery"]
        if len(ms_panel):
            ax_c.axhline(float(ms_panel.iat[0]), color=DM_PAL["slate"], linestyle="--", linewidth=0.9, label=f"Panel Mean Shift ({float(ms_panel.iat[0]):.2f})", zorder=1)

        explicit_pos = {
            "Rhaister+": (2.8e5, 0.34, "left"),
            "MLP": (1.8e6, -0.04, "center"),
            "GATv2": (1.8e8, 0.49, "center"),
            "GEARS": (1.5e10, 0.11, "center"),
        }
        for arch in ["Rhaister+", "GATv2", "MLP", "GEARS"]:
            fl = FLOPS_PER_CELL[arch]
            r_dir = df_h2h[df_h2h["model_variant"] == f"{arch}_direct_a1_filtered"]["mean_norm_recovery"]
            r_res = df_h2h[df_h2h["model_variant"] == f"{arch}_residual_a50_filtered"]["mean_norm_recovery"]
            if len(r_dir) and len(r_res):
                vd, vr = float(r_dir.iat[0]), float(r_res.iat[0])
                ax_c.scatter([fl], [vd], marker="o", s=34, facecolors="#FFFFFF", edgecolors=ARCH_COLORS[arch], linewidths=1.3, zorder=4)
                ax_c.scatter([fl], [vr], marker="*", s=88, color=ARCH_COLORS[arch], edgecolors=DM_PAL["ink"], linewidths=0.4, zorder=5)
                ax_c.annotate("", xy=(fl, vr), xytext=(fl, vd), arrowprops={"arrowstyle": "->", "color": ARCH_COLORS[arch], "lw": 1.0})
                tx, ty, ha_s = explicit_pos[arch]
                ax_c.annotate(
                    f"{ARCH_LABELS[arch]}\nRes($\\alpha$=50)",
                    xy=(fl, vr), xytext=(tx, ty), ha=ha_s, va="center",
                    fontsize=5.7, fontweight="bold", color=ARCH_COLORS[arch],
                    arrowprops={"arrowstyle": "-", "color": "#CBD5E1", "lw": 0.6},
                )

        cg_off = df_h2h[df_h2h["model_variant"] == "CellGemma_4bit_OfficialFilteredPrior"]["mean_norm_recovery"]
        cg_ss = df_h2h[df_h2h["model_variant"] == "CellGemma_4bit_SameSplitFilteredPrior"]["mean_norm_recovery"]
        cg_unfilt = df_h2h[df_h2h["model_variant"] == "CellGemma_4bit_UnfilteredPrior"]["mean_norm_recovery"]
        fl_cg = FLOPS_PER_CELL["CellGemma (4.5B)"]
        if len(cg_off):
            v_cgf = float(cg_off.iat[0])
            ax_c.scatter([fl_cg], [v_cgf], marker="D", s=46, color=DM_PAL["coral"], edgecolors=DM_PAL["ink"], linewidths=0.5, zorder=5)
            ax_c.annotate(
                "CellGemma 4-bit\n(Official Filt.)",
                xy=(fl_cg, v_cgf), xytext=(fl_cg * 0.04, v_cgf + 0.14), ha="center", va="bottom",
                fontsize=5.6, fontweight="bold", color=DM_PAL["coral"],
                arrowprops={"arrowstyle": "-", "color": DM_PAL["coral"], "lw": 0.6, "alpha": 0.6},
            )
        if len(cg_ss):
            v_cgss = float(cg_ss.iat[0])
            ax_c.scatter([fl_cg * 0.72], [v_cgss], marker="^", s=44, color=DM_PAL["purple"], edgecolors=DM_PAL["ink"], linewidths=0.5, zorder=5)
            ax_c.annotate(
                "CellGemma 4-bit\n(Split Filt.)",
                xy=(fl_cg * 0.72, v_cgss), xytext=(fl_cg * 0.015, v_cgss + 0.05), ha="center", va="center",
                fontsize=5.5, fontweight="bold", color=DM_PAL["purple"],
                arrowprops={"arrowstyle": "-", "color": DM_PAL["purple"], "lw": 0.6, "alpha": 0.6},
            )
        if len(cg_unfilt):
            v_cgu = float(cg_unfilt.iat[0])
            ax_c.scatter([fl_cg * 1.25], [v_cgu], marker="s", s=42, color=DM_PAL["teal"], edgecolors=DM_PAL["ink"], linewidths=0.5, zorder=5)
            ax_c.annotate(
                "CellGemma 4-bit\n(Unfilt. Prior)",
                xy=(fl_cg * 1.25, v_cgu), xytext=(fl_cg * 0.06, min(-0.04, v_cgu - 0.08)), ha="center", va="top",
                fontsize=5.6, fontweight="bold", color=DM_PAL["teal"],
                arrowprops={"arrowstyle": "-", "color": DM_PAL["teal"], "lw": 0.6, "alpha": 0.6},
            )

    ax_c.set_xscale("log")
    ax_c.set_xlim(2.5e4, 6e13)
    ax_c.set_ylim(-0.14, 0.72)
    ax_c.set_xlabel("Inference Compute (FLOPs / Cell, Log Scale)")
    ax_c.set_ylabel("Norm. Recovery (Matched 24-Gene Panel)")
    ax_c.set_title("Matched-Panel Compute–Fidelity Pareto", pad=8)
    ax_c.legend(frameon=False, loc="upper left", fontsize=6.0)
    panel_tag(ax_c, "c", x=-0.24, y=1.10)

    save_fig(fig, "fig2_architecture_by_modality_heatmap")


# ---------------------------------------------------------------------------
# Figure 3: Asymmetric Shrinkage Mechanics (Residual vs Direct Divergence + Stage-2 Sweep + Calibrated HF Decoders)
# ---------------------------------------------------------------------------
def make_fig3(df_sum: pd.DataFrame) -> None:
    df_s2 = pd.read_csv(RESULTS_DIR / "stage2_decoder_alpha_sweep.csv")
    df_curves = pd.read_csv(RESULTS_DIR / "pretrained_13decoders_rank_curves.csv")

    fig = plt.figure(figsize=(7.2, 2.85))
    gs = fig.add_gridspec(1, 3, wspace=0.92)

    # Panel a: α-sweep on Official 13 Splits (Residual solid rising vs Direct dashed collapsing)
    ax_a = fig.add_subplot(gs[0, 0])
    sub_off = df_sum[df_sum["official_a2_regime"] & df_sum["architecture"].isin(["Rhaister+", "MLP", "GATv2", "GEARS"])]
    for arch in ["Rhaister+", "MLP", "GATv2", "GEARS"]:
        sa_res = sub_off[(sub_off["architecture"] == arch) & (sub_off["objective"] == "residual")].groupby("alpha")["norm_recovery_pearson"].mean()
        sa_dir = sub_off[(sub_off["architecture"] == arch) & (sub_off["objective"] == "direct")].groupby("alpha")["norm_recovery_pearson"].mean()
        ax_a.plot(sa_res.index, sa_res.values, marker="o", markersize=3.5, linewidth=1.6, color=ARCH_COLORS[arch], label=ARCH_LABELS[arch])
        ax_a.plot(sa_dir.index, sa_dir.values, marker="s", markersize=2.8, linewidth=1.0, linestyle="--", alpha=0.65, color=ARCH_COLORS[arch])
    ax_a.set_xscale("log")
    ax_a.set_xticks([1, 5, 20, 50])
    ax_a.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax_a.set_ylim(0.08, 0.64)
    ax_a.set_xlabel(r"Asymmetric Penalty $\alpha$ (Eq. M.10)")
    ax_a.set_ylabel("Normalized Recovery")
    ax_a.set_title(r"Prior $\times\;\alpha$ Divergence:" + "\nRes (Solid) vs Dir (Dashed)")
    ax_a.legend(frameon=False, loc="upper left", ncol=2, fontsize=5.3, columnspacing=0.6, handlelength=1.2)
    panel_tag(ax_a, "a", x=-0.30, y=1.14)

    # Panel b: Stage-2 ExpressionDecoder Sweep
    ax_b = fig.add_subplot(gs[0, 1])
    s2_noisy = df_s2[(df_s2["noise_regime"] == "noisy_stage1_ranks") & df_s2["passes_qc_filter"]].groupby("alpha").agg(
        pearson=("pearson_delta", "mean"), roc=("roc_auc", "mean"), amp=("amp_ratio", "mean"),
    )
    ax_b.plot(s2_noisy.index, s2_noisy["pearson"], marker="s", markersize=3.5, color=DM_PAL["cobalt"], linewidth=1.6, label=r"Pearson $\Delta$")
    ax_b.plot(s2_noisy.index, s2_noisy["roc"], marker="^", markersize=3.5, color=DM_PAL["coral"], linewidth=1.5, linestyle="--", label="ROC-AUC")
    ax_b2 = ax_b.twinx()
    ax_b2.spines["top"].set_visible(False)
    ax_b2.plot(s2_noisy.index, s2_noisy["amp"], marker="d", markersize=3.2, color=DM_PAL["teal"], linewidth=1.4, linestyle=":", label=r"$\|\hat{\delta}\|_2/\|\delta\|_2$")
    ax_b2.set_ylabel("Amp. Norm Ratio", color=DM_PAL["teal"], fontsize=6.4, labelpad=2)
    ax_b2.tick_params(axis="y", labelsize=6.0, colors=DM_PAL["teal"], pad=2)
    ax_b.set_xscale("log")
    ax_b.set_xticks([1, 2, 5, 10, 20, 50, 100])
    ax_b.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax_b.tick_params(axis="x", labelsize=6.0)
    ax_b.set_xlabel(r"Decoder Penalty $\alpha$")
    ax_b.set_ylabel(r"Pearson $\Delta$ / ROC-AUC")
    ax_b.set_ylim(0.02, 0.94)
    ax_b2.set_ylim(0.22, 0.72)
    ax_b.set_title("Stage-2 Amplitude\nvs Ranking Trade-Off")
    l1, lb1 = ax_b.get_legend_handles_labels()
    l2, lb2 = ax_b2.get_legend_handles_labels()
    ax_b.legend(l1 + l2, lb1 + lb2, frameon=False, loc="lower left", fontsize=5.3)
    panel_tag(ax_b, "b", x=-0.28, y=1.14)

    # Panel c: Calibrated Pretrained HF Decoders strictly within 1 <= rank < N_up
    ax_c = fig.add_subplot(gs[0, 2])
    up_c = df_curves[(df_curves["direction"] == "up") & (df_curves["decoder"].isin(["tahoe", "sciplex", "k562", "vcc", "norman", "dong"]))]
    pal_dec = {
        "tahoe": DM_PAL["coral"],
        "k562": DM_PAL["amber"],
        "dong": DM_PAL["purple"],
        "norman": DM_PAL["blue"],
        "sciplex": DM_PAL["teal"],
        "vcc": DM_PAL["cyan"],
    }
    for dec_nm, grp in up_c.groupby("decoder"):
        raw_qc = str(grp["qc_status"].iat[0])
        qc_tag = "Filt." if raw_qc.startswith("Filt") else "Unfilt."
        ls = "-" if qc_tag == "Filt." else "--"
        ax_c.plot(grp["rank"], grp["predicted_residual_delta"], marker="o", markersize=2.8, linestyle=ls, linewidth=1.3, color=pal_dec[dec_nm], label=f"{dec_nm} ({qc_tag})")
    ax_c.axhline(0.0, color=DM_PAL["slate"], linewidth=0.8, linestyle=":")
    ax_c.set_xscale("log")
    ax_c.set_xlabel(r"Gene Rank ($1 \leq r < N_{\mathrm{up}}$)")
    ax_c.set_ylabel(r"Decoded $\hat{\delta}_{\mathrm{res}}$")
    ax_c.set_title("Pretrained Decoders:\nCalibrated Tail Decay")
    ax_c.legend(frameon=False, fontsize=5.5, ncol=1, loc="upper right")
    panel_tag(ax_c, "c", x=-0.24, y=1.14)

    save_fig(fig, "fig3_asymmetric_shrinkage_mechanics")


# ---------------------------------------------------------------------------
# Figure 4: QC Pre-Filtering Survivorship Bias + Released Global Priors + 4-Bit CellGemma Audit
# ---------------------------------------------------------------------------
def make_fig4(df_sum: pd.DataFrame) -> None:
    df_priors = pd.read_csv(RESULTS_DIR / "pretrained_13decoders_prior_audit.csv")
    h2h_path = RESULTS_DIR / "cellgemma_4bit_head_to_head_summary.csv"
    df_panel_path = RESULTS_DIR / "cellgemma_4bit_unfiltered_panel.csv"

    fig = plt.figure(figsize=(7.2, 5.9))
    gs = fig.add_gridspec(2, 2, hspace=0.45, wspace=0.38)

    # Panel a: Wilcoxon Response Score W_c = max_g Z_FDR Across 5 Separate Datasets
    ax_a = fig.add_subplot(gs[0, 0])
    ds_specs = [
        ("sciplex3", r"SciPlex 3 (Chem., $\tau$=3.7)", 3.7, DM_PAL["blue"]),
        ("replogle_k562", r"Replogle K562 (CRISPRi, $\tau$=3.7)", 3.7, DM_PAL["coral"]),
        ("dong_pbmc", r"Dong PBMC (Cytok., $\tau$=3.0)", 3.0, DM_PAL["purple"]),
        ("kang_pbmc", r"Kang PBMC (IFNB1, $\tau$=3.0)", 3.0, DM_PAL["amber"]),
        ("norman_crispra", r"Norman K562 (CRISPRa, $\tau$=4.2)", 4.2, DM_PAL["teal"]),
    ]
    ax_a.axvspan(0.0, 1.96, color="#FEF2F2", zorder=0)
    ax_a.axvline(1.96, color=DM_PAL["coral"], linestyle=":", linewidth=0.9, label="Inert Cutoff W=1.96 (0 DEGs)")
    for ds_key, lbl, tau, col in ds_specs:
        c_df = pd.read_csv(DATA_DIR / f"{ds_key}_conditions.csv")
        w = np.clip(c_df["wilcoxon_score"].to_numpy(), 0.2, 10.0)
        pct_inert = 100.0 * np.mean(c_df["wilcoxon_score"] < 1.96)
        sns.kdeplot(w, ax=ax_a, color=col, linewidth=1.4, fill=True, alpha=0.09, label=f"{lbl} ({pct_inert:.0f}% inert)")
    ax_a.axvline(3.7, color=DM_PAL["slate"], linestyle="--", linewidth=0.9)
    ax_a.set_xlim(0.2, 10.2)
    ax_a.set_xlabel(r"Response Score $W_c = \max_g Z_{\mathrm{FDR}}$ (Capped at 10)")
    ax_a.set_ylabel("Density")
    ax_a.set_title("5-Dataset Screening Response Spectra", pad=8)
    ax_a.legend(frameon=False, fontsize=5.3, loc="upper right")
    panel_tag(ax_a, "a", x=-0.22, y=1.12)

    # Panel b: Forensic Audit of 12 scRNA-seq Global Priors (DeepMind flat bars, no outline)
    ax_b = fig.add_subplot(gs[0, 1])
    sc_priors = df_priors[df_priors["decoder"] != "l1000"].sort_values("prior_l2_norm", ascending=True)
    cols_b = [DM_PAL["coral"] if q == "Filtered" else DM_PAL["cobalt"] for q in sc_priors["qc_status"]]
    bars_b = ax_b.barh(sc_priors["decoder"].str.upper(), sc_priors["prior_l2_norm"], color=cols_b, edgecolor="none", height=0.66)
    for b, v, ng in zip(bars_b, sc_priors["prior_l2_norm"], sc_priors["n_genes_abs_gt_010"]):
        ax_b.text(v + 0.14, b.get_y() + b.get_height() / 2, f"{v:.2f} ({ng})", va="center", fontsize=5.9, color=DM_PAL["ink"])
    ax_b.legend(
        handles=[
            Patch(facecolor=DM_PAL["coral"], label="Filtered (Table A.2)"),
            Patch(facecolor=DM_PAL["cobalt"], label="Unfiltered (Table A.2)"),
        ],
        frameon=False, loc="lower right", fontsize=5.9,
    )
    ax_b.text(
        0.98, 0.25,
        "L1000 Bulk (Filtered):\n" + r"$\|\bar{\Delta}_{\mathrm{global}}\|_2 = 42.94$",
        transform=ax_b.transAxes, ha="right", va="bottom", fontsize=5.8, color=DM_PAL["coral"],
        bbox={"boxstyle": "round,pad=0.22", "facecolor": "#FFF8F6", "edgecolor": DM_PAL["coral"], "lw": 0.5},
    )
    ax_b.set_xlim(0, float(sc_priors["prior_l2_norm"].max()) * 1.42)
    clean_horizontal_axes(ax_b)
    ax_b.set_xlabel(r"Global Prior Norm $\|\bar{\Delta}_{\mathrm{global}}\|_2$")
    ax_b.set_title("Survivorship Inflation in HF Priors", pad=8)
    panel_tag(ax_b, "b", x=-0.26, y=1.12)

    # Panel c: 2x2 Train/Eval QC Matrix across Replogle K562, Dong PBMC, and SciPlex 3
    ax_c = fig.add_subplot(gs[1, 0])
    sub_h2 = df_sum[
        df_sum["dataset"].isin(["replogle_k562", "dong_pbmc", "sciplex3"])
        & (df_sum["objective"] == "residual")
        & (df_sum["alpha"] == 50.0)
        & df_sum["architecture"].isin(["Rhaister+", "MLP", "GATv2", "GEARS"])
    ].copy()
    sub_h2["qc_regime"] = sub_h2["train_qc"].map({"filtered": "Filt.", "unfiltered": "Unfilt."}) + " Train\n→ " + sub_h2["eval_qc"].map({"filtered": "Filt.", "unfiltered": "Unfilt."}) + " Test"
    order_qc = [
        "Filt. Train\n→ Filt. Test",
        "Filt. Train\n→ Unfilt. Test",
        "Unfilt. Train\n→ Unfilt. Test",
        "Unfilt. Train\n→ Filt. Test",
    ]
    sns.barplot(
        data=sub_h2, x="qc_regime", y="pearson_delta", hue="architecture",
        order=order_qc, hue_order=["Rhaister+", "MLP", "GATv2", "GEARS"],
        palette=ARCH_COLORS, ax=ax_c, errorbar="se", edgecolor="none",
    )
    ax_c.set_xlabel("")
    ax_c.set_ylabel(r"Held-Out Pearson $\Delta$")
    ax_c.set_ylim(0, float(sub_h2.groupby(["qc_regime", "architecture"])["pearson_delta"].mean().max()) * 1.28)
    ax_c.tick_params(axis="x", labelsize=6.0)
    ax_c.set_title("Apparent vs Realistic Generalization", pad=8)
    h_c, l_c = ax_c.get_legend_handles_labels()
    ax_c.legend(h_c, [ARCH_LABELS.get(x, x) for x in l_c], frameon=False, ncol=2, fontsize=5.7, loc="upper right")
    panel_tag(ax_c, "c", x=-0.22, y=1.12)

    # Panel d: Genuine 4-Bit CellGemma vs Compact Models on Matched 24-Condition K562 Inert vs Active Panel
    ax_d = fig.add_subplot(gs[1, 1])
    if df_panel_path.exists() and h2h_path.exists():
        df_llm = pd.read_csv(df_panel_path)
        df_all_c = pd.read_csv(RESULTS_DIR / "factorial_condition_level_metrics.csv")
        panel_ids = sorted(df_llm["cond_idx"].unique().tolist())
        loc_sub = df_all_c[
            (df_all_c["dataset"] == "replogle_k562")
            & (df_all_c["cond_idx"].isin(panel_ids))
            & (df_all_c["objective"] == "residual")
            & (df_all_c["alpha"] == 50.0)
            & (df_all_c["architecture"].isin(["GEARS", "MLP"]))
        ].copy()
        loc_sub["Model"] = loc_sub["architecture"].map(ARCH_LABELS) + " (" + loc_sub["train_qc"].str.capitalize() + ")"
        df_llm = df_llm[df_llm["model_variant"].str.startswith("CellGemma_4bit_")].copy()
        df_llm["Model"] = df_llm["model_variant"].map({
            "CellGemma_4bit_OfficialFilteredPrior": "CG 4-bit (Official Filt.)",
            "CellGemma_4bit_SameSplitFilteredPrior": "CG 4-bit (Split Filt.)",
            "CellGemma_4bit_UnfilteredPrior": "CG 4-bit (Unfilt.)",
        })
        comb_d = pd.concat([
            df_llm[["Model", "wilcoxon_score", "fp_deg_count_025"]],
            loc_sub[["Model", "wilcoxon_score", "fp_deg_count_025"]],
        ], ignore_index=True)
        comb_d["Stratum"] = np.where(comb_d["wilcoxon_score"] < 1.96, "Inert\n(W<1.96)", np.where(comb_d["wilcoxon_score"] >= 3.7, "Strong\n(W≥3.7)", "Moderate"))
        mod_order = ["CG 4-bit (Official Filt.)", "CG 4-bit (Split Filt.)", "CG 4-bit (Unfilt.)", "GEARS-lite (Filtered)", "GEARS-lite (Unfiltered)"]
        mod_pal = {
            "CG 4-bit (Official Filt.)": DM_PAL["coral"],
            "CG 4-bit (Split Filt.)": DM_PAL["purple"],
            "CG 4-bit (Unfilt.)": DM_PAL["cyan"],
            "GEARS-lite (Filtered)": DM_PAL["amber"],
            "GEARS-lite (Unfiltered)": DM_PAL["cobalt"],
        }
        sub_d = comb_d[comb_d["Model"].isin(mod_order)]
        sns.barplot(
            data=sub_d,
            x="Stratum", y="fp_deg_count_025", hue="Model",
            order=["Inert\n(W<1.96)", "Moderate", "Strong\n(W≥3.7)"],
            hue_order=mod_order, palette=mod_pal, ax=ax_d, errorbar="se", edgecolor="none",
        )
        ax_d.set_xlabel("")
        ax_d.set_ylabel("False-Positive DEGs / Gene KD")
        ax_d.set_ylim(0, float(sub_d.groupby(["Stratum", "Model"])["fp_deg_count_025"].mean().max()) * 1.38)
        ax_d.set_title("4-Bit CellGemma vs GEARS-lite (K562)", pad=8)
        ax_d.legend(frameon=False, fontsize=5.3, loc="upper left", ncol=2)
    panel_tag(ax_d, "d", x=-0.22, y=1.12)

    save_fig(fig, "fig4_qc_survivorship_bias")


# ---------------------------------------------------------------------------
# Figure 5: Deduplicated Inert Specificity, Amplitude Calibration & Pareto Frontier
# ---------------------------------------------------------------------------
def make_fig5(df_cond: pd.DataFrame) -> None:
    fig = plt.figure(figsize=(7.2, 2.85))
    gs = fig.add_gridspec(1, 3, wspace=0.42)

    sub_h2 = df_cond[
        df_cond["dataset"].isin(["replogle_k562", "dong_pbmc", "sciplex3"])
        & (df_cond["objective"] == "residual")
        & (df_cond["alpha"] == 50.0)
        & df_cond["architecture"].isin(["Rhaister+", "MLP", "GATv2", "GEARS"])
    ].copy()
    # Deduplicate by unique biological (dataset, cond_idx, architecture, train_qc)
    dedup = sub_h2.groupby(["dataset", "cond_idx", "architecture", "train_qc"], as_index=False).agg(
        wilcoxon_score=("wilcoxon_score", "first"),
        passes_qc_filter=("passes_qc_filter", "first"),
        n_true_sig_degs=("n_true_sig_degs", "first"),
        fp_deg_count_025=("fp_deg_count_025", "mean"),
        fp_deg_rate_025=("fp_deg_rate_025", "mean"),
        l2_real=("l2_real", "mean"),
        l2_pred=("l2_pred", "mean"),
    )
    dedup["Stratum"] = np.where(
        (dedup["wilcoxon_score"] < 1.96) & (dedup["n_true_sig_degs"] == 0),
        "Inert\n(W<1.96)",
        np.where(dedup["passes_qc_filter"], "Strong\n" + r"($W\geq\tau$)", "Moderate"),
    )

    # Panel a: Deduplicated False-Positive DEGs across Response Strata (Flat bars)
    ax_a = fig.add_subplot(gs[0, 0])
    sns.barplot(
        data=dedup, x="Stratum", y="fp_deg_count_025", hue="train_qc",
        order=["Inert\n(W<1.96)", "Moderate", "Strong\n" + r"($W\geq\tau$)"],
        hue_order=["filtered", "unfiltered"],
        palette={"filtered": DM_PAL["coral"], "unfiltered": DM_PAL["cobalt"]},
        ax=ax_a, errorbar=("ci", 95), edgecolor="none",
    )
    ax_a.set_xlabel("")
    ax_a.set_ylabel("FP-DEGs per Condition")
    ax_a.set_ylim(0, float(dedup.groupby(["Stratum", "train_qc"])["fp_deg_count_025"].mean().max()) * 1.28)
    ax_a.set_title("Deduplicated FP-DEGs\nAcross Response Strata")
    handles, _ = ax_a.get_legend_handles_labels()
    ax_a.legend(handles[:2], ["Filtered Train", "Unfiltered Train"], frameon=False, loc="upper left", fontsize=5.8)
    ax_a.tick_params(axis="x", labelsize=6.3)
    panel_tag(ax_a, "a", x=-0.24, y=1.14)

    # Panel b: Amplitude Calibration Curve (Filtered survivorship floor vs Unfiltered y=x)
    ax_b = fig.add_subplot(gs[0, 1])
    cal_df = dedup.groupby(["dataset", "cond_idx", "train_qc"], as_index=False)[["l2_real", "l2_pred"]].mean()
    for tqc, col, lbl in [
        ("filtered", DM_PAL["coral"], "Filtered Train (Floor)"),
        ("unfiltered", DM_PAL["cobalt"], "Unfiltered Train (Calib.)"),
    ]:
        sc = cal_df[cal_df["train_qc"] == tqc]
        ax_b.scatter(sc["l2_real"], sc["l2_pred"], s=8, alpha=0.25, color=col, edgecolors="none")
        bins = np.quantile(sc["l2_real"], np.linspace(0, 1, 7))
        bins[0] -= 1e-5
        sc_b = sc.assign(b=pd.cut(sc["l2_real"], bins=np.unique(bins)))
        tr_line = sc_b.groupby("b", observed=True)[["l2_real", "l2_pred"]].mean()
        ax_b.plot(tr_line["l2_real"], tr_line["l2_pred"], marker="o", markersize=3.5, linewidth=1.7, color=col, label=lbl)

    max_xy = float(max(cal_df["l2_real"].quantile(0.95), cal_df["l2_pred"].quantile(0.95)))
    ax_b.plot([0, max_xy], [0, max_xy], color=DM_PAL["slate"], linestyle="--", linewidth=0.9, label="Ideal (y = x)")
    ax_b.set_xlim(0, max_xy * 1.05)
    ax_b.set_ylim(0, max_xy * 1.15)
    ax_b.set_xlabel(r"Observed Shift Norm $\|\delta_{\mathrm{real}}\|_2$")
    ax_b.set_ylabel(r"Predicted Shift Norm $\|\hat{\delta}\|_2$")
    ax_b.set_title("Amplitude Calibration\n(Survivorship Floor)")
    ax_b.legend(frameon=False, fontsize=5.5, loc="upper left")
    panel_tag(ax_b, "b", x=-0.24, y=1.14)

    # Panel c: Sensitivity vs Inert Specificity Pareto Frontier
    ax_c = fig.add_subplot(gs[0, 2])
    h2_all = df_cond[df_cond["dataset"].isin(["replogle_k562", "dong_pbmc", "sciplex3"]) & df_cond["architecture"].isin(["Rhaister+", "MLP", "GATv2", "GEARS"])]
    strong_p = h2_all[h2_all["passes_qc_filter"]].groupby(["architecture", "objective", "alpha", "train_qc"], as_index=False)["pearson_delta"].mean().rename(columns={"pearson_delta": "strong_pearson"})
    inert_fp = h2_all[(h2_all["wilcoxon_score"] < 1.96) & (h2_all["n_true_sig_degs"] == 0)].groupby(["dataset", "cond_idx", "architecture", "objective", "alpha", "train_qc"], as_index=False)["fp_deg_rate_025"].mean()
    inert_fp_agg = inert_fp.groupby(["architecture", "objective", "alpha", "train_qc"], as_index=False)["fp_deg_rate_025"].mean()
    frontier = strong_p.merge(inert_fp_agg, on=["architecture", "objective", "alpha", "train_qc"])
    frontier["inert_specificity"] = 1.0 - frontier["fp_deg_rate_025"]

    for tqc, obj, mk, sz, col, lbl in [
        ("filtered", "direct", "^", 28, DM_PAL["muted"], "Direct (Filtered)"),
        ("filtered", "residual", "s", 34, DM_PAL["coral"], r"$\bar{\Delta}$ Res (Filtered)"),
        ("unfiltered", "residual", "*", 75, DM_PAL["cobalt"], r"$\bar{\Delta}$ Res (Unfiltered)"),
    ]:
        grp = frontier[(frontier["train_qc"] == tqc) & (frontier["objective"] == obj)]
        if len(grp) > 0:
            ax_c.scatter(grp["inert_specificity"], grp["strong_pearson"], marker=mk, s=sz, color=col, alpha=0.88, edgecolors="none", label=lbl)

    opt_pts = frontier[(frontier["train_qc"] == "unfiltered") & (frontier["objective"] == "residual") & (frontier["alpha"] == 50.0)]
    if len(opt_pts) > 0:
        best_r = opt_pts.sort_values("strong_pearson", ascending=False).iloc[0]
        ax_c.annotate(
            f"Pareto Optimal:\n{ARCH_LABELS[best_r['architecture']]}\n" + r"(Unfilt. + $\bar{\Delta}$ + $\alpha$=50)",
            xy=(best_r["inert_specificity"], best_r["strong_pearson"]),
            xytext=(0.9865, 0.285),
            ha="center", va="bottom",
            fontsize=5.5, fontweight="bold", color=DM_PAL["cobalt"],
            arrowprops={"arrowstyle": "->", "color": DM_PAL["cobalt"], "lw": 0.9, "connectionstyle": "arc3,rad=-0.15"},
            bbox={"boxstyle": "round,pad=0.22", "facecolor": "#FFFFFF", "edgecolor": DM_PAL["cobalt"], "lw": 0.5, "alpha": 0.94},
        )
    ax_c.set_xlim(float(frontier["inert_specificity"].min()) - 0.005, 1.003)
    ax_c.set_ylim(float(frontier["strong_pearson"].min()) - 0.03, float(frontier["strong_pearson"].max()) + 0.05)
    ax_c.set_xlabel("Inert Specificity (1 − FP-DEG Rate)")
    ax_c.set_ylabel(r"Active Sensitivity (Strong Pearson $\Delta$)")
    ax_c.set_title("Sensitivity–Specificity\nPareto Frontier")
    ax_c.legend(frameon=False, loc="lower left", fontsize=5.5)
    panel_tag(ax_c, "c", x=-0.24, y=1.14)

    save_fig(fig, "fig5_unfiltered_specificity_tradeoff")


def export_manuscript_tables(df_cond: pd.DataFrame, df_sum: pd.DataFrame) -> None:
    """Export formatted summary CSV tables directly synchronized with manuscript Tables 1 and 2."""
    sub_off = df_sum[df_sum["official_a2_regime"]].copy()
    tbl1 = (
        sub_off.groupby(["architecture", "objective", "alpha"], as_index=False)
        .agg(
            n_splits=("split", "nunique"),
            mean_pearson_delta=("pearson_delta", "mean"),
            mean_norm_recovery=("norm_recovery_pearson", "mean"),
            mean_degr2_k20=("degr2_k20", "mean"),
            mean_degr2_k100=("degr2_k100", "mean"),
            mean_de_spearman=("de_spearman_lfc", "mean"),
            mean_roc_auc=("roc_auc", "mean"),
        )
        .sort_values("mean_norm_recovery", ascending=False)
    )
    tbl1.to_csv(RESULTS_DIR / "table1_global_factorial_summary.csv", index=False)

    # Table 2: QC survivorship across all 3 H2 screens + deduplicated inert metrics
    sub_h2_sum = df_sum[
        df_sum["dataset"].isin(["replogle_k562", "dong_pbmc", "sciplex3"])
        & (df_sum["objective"] == "residual")
        & (df_sum["alpha"] == 50.0)
        & df_sum["architecture"].isin(["Rhaister+", "MLP", "GATv2", "GEARS"])
    ]
    tbl2_a = sub_h2_sum.groupby(["architecture", "train_qc", "eval_qc"], as_index=False).agg(
        pearson_delta=("pearson_delta", "mean"),
        degr2_k20=("degr2_k20", "mean"),
    )

    inert_dedup = (
        df_cond[
            df_cond["dataset"].isin(["replogle_k562", "dong_pbmc", "sciplex3"])
            & (df_cond["wilcoxon_score"] < 1.96)
            & (df_cond["n_true_sig_degs"] == 0)
            & (df_cond["objective"] == "residual")
            & (df_cond["alpha"] == 50.0)
            & df_cond["architecture"].isin(["Rhaister+", "MLP", "GATv2", "GEARS"])
        ]
        .groupby(["dataset", "cond_idx", "architecture", "train_qc"], as_index=False)[["fp_deg_count_025", "amp_ratio"]]
        .mean()
        .groupby(["architecture", "train_qc"], as_index=False)
        .agg(fp_deg_inert=("fp_deg_count_025", "mean"), amp_ratio_inert=("amp_ratio", "mean"))
    )
    tbl2 = tbl2_a.merge(inert_dedup, on=["architecture", "train_qc"], how="left")
    tbl2.to_csv(RESULTS_DIR / "table2_qc_survivorship_matrix.csv", index=False)
    print("[TABLES] Exported table1_global_factorial_summary.csv and table2_qc_survivorship_matrix.csv", flush=True)


def main() -> None:
    setup_deepmind_style()
    df_cond = pd.read_csv(RESULTS_DIR / "factorial_condition_level_metrics.csv")
    df_sum_path = RESULTS_DIR / "factorial_13splits_summary.csv"
    df_sum = pd.read_csv(df_sum_path if df_sum_path.exists() else (RESULTS_DIR / "factorial_12splits_summary.csv"))

    make_fig1(df_sum)
    make_fig2(df_sum)
    make_fig3(df_sum)
    make_fig4(df_sum)
    make_fig5(df_cond)
    export_manuscript_tables(df_cond, df_sum)


if __name__ == "__main__":
    main()
