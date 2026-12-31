#!/usr/bin/env python3
"""Publication-Grade KDD 2027 Figure 4 — Tri-Organ Endothelial Barrier Identity,
Four-Axis Glycemic Tipping (G*) Collapse, Spatial Risk Fields, and Counterfactual
Target Dissociation (Exp 98-100.1).

Strictly modeled on R ggplot2::theme_bw(), Communications Biology 2026, and iScience 2026
Fusion-pM (Fig. 4/5/6 white-grid zero-centered diverging heatmap + clean spatial small multiples):
  - Pure #FFFFFF canvas, closed 4-sided #222222 (0.75 pt) theme_bw frames, subtle solid #EBEBEB
    gridlines, outward 3 pt ticks, sharp #D9D9D9 black-bordered facet strips, uppercase bold 11 pt
    Arial panel letters (A, B, C, D).
  - Locked unified NPG palette: Red (#E64B35 / #ED8172), Cyan (#4DBBD5 / #82CFE2),
    Teal (#00A087 / #4DBDAB), Navy (#3C5488 / #7787AC), plus zero-centered diverging
    Coral (#E6614F) <-> Pure White (#FFFFFF, vcenter=0) <-> Deep Ocean Blue (#2C7FB8 / #3C5488).
  - 100% human non-cancer, zero-AKI read-only data.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from matplotlib.gridspec import GridSpec, GridSpecFromSubplotSpec
from matplotlib.patches import Circle, Rectangle
import numpy as np
import pandas as pd
from scipy import stats

SCRIPT_PATH = Path(__file__).resolve()
ROOT = SCRIPT_PATH.parents[2]
if str(SCRIPT_PATH.parent) not in sys.path:
    sys.path.insert(0, str(SCRIPT_PATH.parent))

from kdd_publication_style import (  # noqa: E402
    ANNOT_PT,
    AXIS_LABEL_PT,
    CMAP_SPATIAL_BW,
    DOUBLE_COL_MM,
    NPG,
    THEME_BW,
    TICK_PT,
    add_facet_strip,
    add_panel_letter_upper,
    apply_ggplot2_rcparams,
    style_theme_bw_axes,
    verify_and_export,
)

# Exact lighter Fusion-pM diverging ramp matching uploaded reference colorbar (zero heavy dark navy!)
CMAP_RESCUE_DIV = LinearSegmentedColormap.from_list(
    "fusion_rescue_div_light",
    [
        (0.00, "#E6523C"),
        (0.25, "#F4A99B"),
        (0.50, "#FFFFFF"),
        (0.75, "#9FD8E8"),
        (1.00, "#4CB7D1"),
    ],
    N=256,
)

NPG_SOFT = {
    "red": "#ED8172",
    "cyan": "#82CFE2",
    "teal": "#4DBDAB",
    "navy": "#7787AC",
}


def _draw_scalebar(ax: mpl.axes.Axes, x_right: float, y_bot: float, length_um: float, label: str) -> None:
    """Draw a crisp minimal physical scalebar with clean label above it."""
    ax.plot([x_right - length_um, x_right], [y_bot, y_bot], color=THEME_BW["border"], linewidth=1.35, solid_capstyle="butt", zorder=6)
    ax.text(
        x_right - 0.5 * length_um, y_bot, label,
        ha="center", va="bottom", fontsize=5.8, fontweight="bold", color=THEME_BW["text"],
        bbox=dict(facecolor="#FFFFFF", edgecolor="none", alpha=0.82, pad=0.4),
        zorder=7,
    )


def main() -> None:
    apply_ggplot2_rcparams()

    fig_width_mm = DOUBLE_COL_MM  # 180.0 mm
    fig_height_mm = 144.0         # Balanced double-column height
    fig = plt.figure(figsize=(fig_width_mm / 25.4, fig_height_mm / 25.4))

    # Top row: Panel A (Organotypic Barrier Identity) + Panel B (Glycemic Tipping G* Collapse)
    # Bottom row: Panel C (Tri-Organ Spatial Risk Fields 1x3) + Panel D (4x9 Counterfactual Heatmap 1x3)
    gs_top = GridSpec(
        1, 2,
        figure=fig,
        left=0.075,
        right=0.985,
        bottom=0.560,
        top=0.900,
        wspace=0.18,
        width_ratios=[0.90, 1.15],
    )
    gs_bot = GridSpec(
        1, 2,
        figure=fig,
        left=0.040,
        right=0.985,
        bottom=0.125,
        top=0.382,
        wspace=0.20,
        width_ratios=[1.12, 0.96],
    )

    ax_a = fig.add_subplot(gs_top[0, 0])
    ax_b = fig.add_subplot(gs_top[0, 1])

    gs_c = GridSpecFromSubplotSpec(1, 3, subplot_spec=gs_bot[0, 0], wspace=0.08)
    axes_c = [fig.add_subplot(gs_c[0, k]) for k in range(3)]

    ax_d = fig.add_subplot(gs_bot[0, 1])

    # =========================================================================
    # Load Strictly Read-Only Data Sources (Exp 99 & Exp 100.1)
    # =========================================================================
    df_bed = pd.read_csv(ROOT / "data/source_data/discovery2_triorgan/exp100_donor_ec_bed_identity.csv")
    m100 = json.loads((ROOT / "data/source_data/discovery2_triorgan/exp100_tri_organ_metrics.json").read_text(encoding="utf-8"))
    m99 = json.loads((ROOT / "data/source_data/discovery2_triorgan/exp99_niche_metrics.json").read_text(encoding="utf-8"))

    df_ren = pd.read_csv(ROOT / "data/source_data/discovery2_triorgan/renal_hk2844_sandbox.csv")
    df_car = pd.read_csv(ROOT / "data/source_data/discovery2_triorgan/cardiac_kuppe_iz_p10_sandbox.csv")
    df_ret = pd.read_csv(ROOT / "data/source_data/discovery2_triorgan/retinal_pdr_brb_sandbox.csv")

    src_rows: list[dict] = []

    # =========================================================================
    # Panel A: Organotypic Endothelial Barrier Identity (N = 118 Healthy + 5 PDR)
    # =========================================================================
    df_bed["R_TJ_Fen"] = np.maximum(
        (df_bed["CLDN5"] + df_bed["OCLN"] + df_bed["TJP1"] + df_bed["MFSD2A"] + 0.05) / (df_bed["PLVAP"] + 0.25),
        0.05,
    )
    grp_specs = [
        ("healthy_baseline", "renal", "Renal\n(n = 18)", NPG_SOFT["teal"], NPG["teal_dark"], "o", 0.0),
        ("healthy_baseline", "cardiac", "Cardiac\n(n = 18)", NPG_SOFT["cyan"], NPG["cyan_dark"], "s", 1.0),
        ("healthy_baseline", "retinal", "Retinal\n(n = 82)", NPG_SOFT["navy"], NPG["navy_dark"], "^", 2.0),
        ("diseased_comparator", "retinal_pdr", "PDR\n(n = 5)", NPG_SOFT["red"], NPG["red_dark"], "D", 3.25),
    ]

    style_theme_bw_axes(ax_a, grid_axis="y")
    rng = np.random.default_rng(42)
    grp_arrays: dict[str, np.ndarray] = {}

    for role, bed, lbl, box_col, dot_col, mk, xpos in grp_specs:
        arr = df_bed[(df_bed["subset_role"] == role) & (df_bed["organ_bed"] == bed)]["R_TJ_Fen"].to_numpy(dtype=float)
        grp_arrays[bed] = arr

        # Unified soft borderless violin computed in log10 space + subtle grey dots + slim inner boxplot
        log_arr = np.log10(np.maximum(arr, 1e-4))
        kde = stats.gaussian_kde(log_arr)
        yg_log = np.linspace(float(log_arr.min()) - 0.08, float(log_arr.max()) + 0.08, 160)
        dens = kde(yg_log)
        dens_norm = dens / max(float(dens.max()), 1e-12) * 0.36
        yg = 10.0 ** yg_log
        ax_a.fill_betweenx(
            yg, xpos - dens_norm, xpos + dens_norm,
            facecolor=box_col, edgecolor="none", alpha=0.68, zorder=2,
        )
        # Subtle faint grey jittered sample dots (exact reference look, zero heavy black outlines!)
        jit_w = 0.14 if len(arr) >= 18 else 0.08
        jit = rng.uniform(-jit_w, jit_w, size=len(arr))
        dot_s = 6.5 if len(arr) >= 18 else 9.0
        dot_alpha = 0.28 if len(arr) >= 18 else 0.48
        ax_a.scatter(
            np.full(len(arr), xpos) + jit, arr,
            s=dot_s, marker="o", facecolor="#555555", edgecolor="none",
            alpha=dot_alpha, zorder=3,
        )
        # Crisp slim inner boxplot (exact reference look)
        ax_a.boxplot(
            [arr], positions=[xpos], widths=0.14, patch_artist=True, showfliers=False,
            medianprops=dict(color=THEME_BW["border"], linewidth=1.0),
            boxprops=dict(facecolor="none", edgecolor=THEME_BW["border"], linewidth=0.70),
            whiskerprops=dict(color=THEME_BW["border"], linewidth=0.68),
            capprops=dict(color=THEME_BW["border"], linewidth=0.0),
            zorder=4,
        )
        for v in arr:
            src_rows.append({"panel": "A_Barrier", "group": bed, "value_1": float(v)})

    # Subtle vertical dashed divider between Healthy (n=118) and PDR (n=5), capped strictly below top bracket!
    ax_a.plot([2.62, 2.62], [0.22, 26.0], color="#888888", linestyle="--", linewidth=0.65, zorder=1)

    # Significance step brackets (strictly inside open log space above dots, zero overlap with gridlines!)
    p_rc = float(stats.mannwhitneyu(grp_arrays["renal"], grp_arrays["cardiac"]).pvalue)
    p_cr = float(stats.mannwhitneyu(grp_arrays["cardiac"], grp_arrays["retinal"]).pvalue)
    p_rp = float(stats.mannwhitneyu(grp_arrays["retinal"], grp_arrays["retinal_pdr"]).pvalue)
    assert p_rc < 1e-4 and p_cr < 1e-4 and p_rp < 1e-4

    # Renal vs Cardiac bracket (cleanly inside (2, 10) below y=10 gridline!)
    ax_a.plot([0.0, 0.0, 1.0, 1.0], [5.9, 6.6, 6.6, 5.9], color=THEME_BW["border"], linewidth=0.65, zorder=5)
    ax_a.text(0.5, 6.75, "***", ha="center", va="bottom", fontsize=6.5, fontweight="bold", color=THEME_BW["text"], zorder=6)

    # Cardiac vs Retinal BRB bracket (cleanly inside (10, 100) with zero gridlines crossed!)
    ax_a.plot([1.0, 1.0, 1.92, 1.92], [32.0, 38.0, 38.0, 32.0], color=THEME_BW["border"], linewidth=0.65, zorder=5)
    ax_a.text(1.46, 40.0, "***", ha="center", va="bottom", fontsize=6.5, fontweight="bold", color=THEME_BW["text"], zorder=6)

    # Retinal BRB vs Retinal PDR bracket (cleanly inside (10, 100) with zero gridlines crossed!)
    ax_a.plot([2.08, 2.08, 3.25, 3.25], [32.0, 38.0, 38.0, 32.0], color=THEME_BW["border"], linewidth=0.65, zorder=5)
    ax_a.text(2.665, 41.0, "−80%***", ha="center", va="bottom", fontsize=6.2, fontweight="bold", color=NPG["red_dark"], zorder=6)

    ax_a.set_yscale("log")
    ax_a.set_xlim(-0.55, 3.80)
    ax_a.set_ylim(0.24, 118.0)
    ax_a.set_yticks([0.5, 2, 10, 100])
    ax_a.set_yticklabels(["0.5", "2", "10", "100"])
    ax_a.yaxis.set_minor_formatter(mpl.ticker.NullFormatter())
    ax_a.tick_params(axis="y", which="minor", length=0)
    ax_a.set_xticks([g[6] for g in grp_specs])
    ax_a.set_xticklabels([g[2] for g in grp_specs], fontsize=6.3)
    ax_a.set_ylabel("Barrier Ratio (TJ / PLVAP)", fontsize=AXIS_LABEL_PT)
    add_facet_strip(ax_a, "Organotypic Barrier Identity", position="top", size_frac=0.115, fontsize=6.9)

    # =========================================================================
    # Panel B: 0.2 mM Glycemic Tipping G* Collapse Under Four-Axis Coupling
    # =========================================================================
    grid_mM = np.asarray(m99["grid_mM"], dtype=float)
    mask_g = grid_mM <= 10.55
    g_plot = grid_mM[mask_g]
    hk_conds = m99["slides"]["HK2844_DKD"]["conditions"]

    curve_specs = [
        ("CondA_HG_Only", "Preserved_z0", "HG only (G* = 7.03)", NPG["teal"], "-", 1.35),
        ("CondB_HG_Hypoxia", "Preserved_z0", "+ Hypoxia (6.46)", NPG["cyan"], "--", 1.30),
        ("CondC_HG_Cytokines", "Preserved_z0", "+ Cytokines (6.19)", NPG["navy"], "-.", 1.30),
        ("CondD_4Axis_Coupled", "Preserved_z0", "4-Axis stress (5.91)", NPG["red"], "-", 1.65),
        ("CondA_HG_Only", "Lesion_z2", "Fibrotic core (5.75)", "#444444", ":", 1.35),
    ]

    style_theme_bw_axes(ax_b, grid_axis="y")
    # Threshold line Λ_crit = 1.25
    ax_b.axhline(1.25, color="#666666", linestyle="--", linewidth=0.75, zorder=1)
    ax_b.text(10.42, 1.28, "Λ = 1.25", ha="right", va="bottom", fontsize=6.0, color="#555555", zorder=4)

    for ck, grp, clbl, ccol, ls, lw in curve_specs:
        tg = hk_conds[ck]["tipping_groups"][grp]
        lam = np.asarray(tg["Lambda_curve"], dtype=float)[mask_g]
        g_star = float(tg["G_star_mM"])
        ax_b.plot(g_plot, lam, color=ccol, linestyle=ls, linewidth=lw, label=clbl, zorder=3)
        ax_b.scatter(
            [g_star], [1.25], s=22.0, facecolor=ccol,
            edgecolor=THEME_BW["border"], linewidths=0.55, zorder=5,
        )
        for gv, lv in zip(g_plot, lam):
            src_rows.append({"panel": "B_Tipping", "group": clbl, "value_1": float(gv), "value_2": float(lv)})

    # Tile-paired collapse annotation strictly inside open bottom-right cell below Λ=1.25 and above y=1.0 gridline!
    d_gstar = float(m99["slides"]["HK2844_DKD"]["gate99_2_synergy_stats"]["delta_tile_Gstar_D_minus_A"])
    ax_b.text(
        10.42, 1.115, f"Mean tile ΔG* = −{abs(d_gstar):.2f} mM",
        ha="right", va="center", fontsize=6.6, color=NPG["red_dark"], zorder=6,
    )

    ax_b.set_xlim(5.42, 10.60)
    ax_b.set_ylim(0.92, 3.68)
    ax_b.set_xticks([5.5, 6.5, 7.5, 8.5, 9.5, 10.5])
    ax_b.set_yticks([1.0, 1.5, 2.0, 2.5, 3.0])
    ax_b.set_xlabel("Glucose G (mM)", fontsize=AXIS_LABEL_PT)
    ax_b.set_ylabel("Amplification Λ(G)", fontsize=AXIS_LABEL_PT)
    # Clean 2-column legend nestled strictly above y=3.0 gridline and above all 5 curves!
    ax_b.legend(
        loc="upper center", bbox_to_anchor=(0.50, 0.995),
        ncol=2, fontsize=5.9, handlelength=1.45, handletextpad=0.35, columnspacing=0.75, labelspacing=0.22, frameon=False,
    )
    add_facet_strip(ax_b, "Glycemic Tipping G* Collapse", position="top", size_frac=0.115, fontsize=6.9)

    # =========================================================================
    # Panel C: Tri-Organ Spatial Risk Fields (Hexbin Renal + Cardiac + Retinal PDR†)
    # =========================================================================
    spatial_specs = [
        (df_ren, "risk_fibrosis", "Renal DKD", "Fibrosis", "hexbin", 2000.0, "2 mm"),
        (df_car, "risk_recruitment", "Cardiac MI", "Recruitment", "spots", 1000.0, "1 mm"),
        (df_ret, "risk_leakage", "Retinal PDR† (Synth.)", "Leakage (scRNA)", "retinal", 400.0, "400 μm"),
    ]

    for ci, (sdf, rcol, strip_t, sub_lbl, mode, sb_len, sb_txt) in enumerate(spatial_specs):
        ax_ci = axes_c[ci]
        style_theme_bw_axes(ax_ci, grid_axis=None)
        xv = sdf["x_um"].to_numpy(dtype=float)
        yv = sdf["y_um"].to_numpy(dtype=float)
        rv = sdf[rcol].to_numpy(dtype=float)
        p97 = float(np.percentile(rv, 97.0))
        r_norm = np.clip(rv / max(p97, 1e-8), 0.0, 1.0)

        if mode == "hexbin":
            ax_ci.hexbin(
                xv, yv, C=r_norm, gridsize=42, reduce_C_function=np.mean,
                cmap=CMAP_SPATIAL_BW, vmin=0.0, vmax=1.0, mincnt=1,
                edgecolors="none", linewidths=0.0, rasterized=True, zorder=2,
            )
        elif mode == "spots":
            ax_ci.scatter(
                xv, yv, c=r_norm, cmap=CMAP_SPATIAL_BW, vmin=0.0, vmax=1.0,
                s=1.8, edgecolors="none", rasterized=True, zorder=2,
            )
        else:
            ax_ci.scatter(
                xv, yv, c=r_norm, cmap=CMAP_SPATIAL_BW, vmin=0.0, vmax=1.0,
                s=4.2, edgecolors="none", rasterized=True, zorder=2,
            )
            cx = 0.5 * (float(np.min(xv)) + float(np.max(xv)))
            cy = 0.5 * (float(np.min(yv)) + float(np.max(yv)))
            faz = Circle((cx, cy), radius=240.0, fill=False, edgecolor=NPG["navy"], linestyle="--", linewidth=0.80, zorder=5)
            ax_ci.add_patch(faz)

        # Preserve 100% true isotropic physical um geometry inside the aligned rectangular axes box!
        pos_ci = ax_ci.get_position()
        phys_aspect = (pos_ci.height * fig_height_mm) / (pos_ci.width * fig_width_mm)
        x_lo, x_hi = float(np.min(xv)), float(np.max(xv))
        y_lo, y_hi = float(np.min(yv)), float(np.max(yv))
        x_data = x_hi - x_lo
        y_data = y_hi - y_lo
        x_span = max(x_data * 1.12, (y_data * 1.24) / phys_aspect)
        y_span = x_span * phys_aspect
        x_mid = 0.5 * (x_lo + x_hi)
        y_mid = 0.5 * (y_lo + y_hi) - 0.045 * y_span
        ax_ci.set_xlim(x_mid - 0.5 * x_span, x_mid + 0.5 * x_span)
        ax_ci.set_ylim(y_mid - 0.5 * y_span, y_mid + 0.5 * y_span)
        ax_ci.set_xticks([])
        ax_ci.set_yticks([])
        ax_ci.set_xlabel(sub_lbl, fontsize=7.0, fontweight="bold", labelpad=3.0)
        add_facet_strip(ax_ci, strip_t, position="top", size_frac=0.145, fontsize=6.5)

        # Crisp scalebar strictly in lower-right open margin below tissue
        _draw_scalebar(ax_ci, x_mid + 0.45 * x_span, y_mid - 0.44 * y_span, sb_len, sb_txt)

    # Compact horizontal colorbar placed directly beneath Panel C (aligned 1:1 with Panel C span)
    pos_c0 = axes_c[0].get_position()
    pos_c2 = axes_c[2].get_position()
    sm_c = mpl.cm.ScalarMappable(norm=mpl.colors.Normalize(vmin=0.0, vmax=1.0), cmap=CMAP_SPATIAL_BW)
    sm_c.set_array([])
    cax_c = fig.add_axes([pos_c0.x0 + 0.04, 0.048, (pos_c2.x1 - pos_c0.x0) - 0.08, 0.013])
    cb_c = fig.colorbar(sm_c, cax=cax_c, orientation="horizontal", extend="max")
    cb_c.outline.set_edgecolor(THEME_BW["border"])
    cb_c.outline.set_linewidth(0.60)
    cb_c.ax.tick_params(
        direction="out", length=2.2, width=0.55,
        labelsize=6.1, colors=THEME_BW["border"], labelcolor=THEME_BW["tick_text"], pad=1.2,
    )
    cb_c.set_ticks([0.0, 0.5, 1.0])
    cb_c.set_ticklabels(["0", "0.5", "p97"])
    cb_c.ax.set_xlabel("Normalized Risk Intensity", fontsize=6.4, fontweight="bold", color=THEME_BW["text"], labelpad=1.5)

    # =========================================================================
    # Panel D: Unified 4x9 Counterfactual Target Dissociation Heatmap (Grey Cell Gridlines)
    # =========================================================================
    interventions = [
        ("anti_vegfa", "anti-VEGFA"),
        ("anti_tnfa", "anti-TNFα"),
        ("anti_ccl2", "anti-CCL2"),
        ("baricitinib_1uM", "Baricitinib"),
    ]
    channels = [
        ("pct_suppression_ec_leakage", "Leakage"),
        ("pct_suppression_recruitment", "Recruitment"),
        ("pct_suppression_fibrosis", "Fibrosis"),
    ]
    organs = [("renal", "Ren"), ("cardiac", "Car"), ("retinal", "Ret†")]

    norm_d = TwoSlopeNorm(vmin=-20.0, vcenter=0.0, vmax=70.0)
    yd = np.arange(len(interventions))[::-1]
    style_theme_bw_axes(ax_d, grid_axis=None)
    # Crisp light-grey outer frame matching reference cell grid
    for side in ("top", "right", "bottom", "left"):
        ax_d.spines[side].set_color("#BDBDBD")
        ax_d.spines[side].set_linewidth(0.75)

    x_labels_9 = []
    for ch_i, (ch_key, ch_title) in enumerate(channels):
        for oi, (ob_k, ob_lbl) in enumerate(organs):
            col_i = ch_i * 3 + oi
            x_labels_9.append(ob_lbl)
            for ri, (iv_k, iv_lbl) in enumerate(interventions):
                yv = float(yd[ri])
                val = float(m100["organ_bed_summaries"][ob_k]["diseased_summary"]["rescue_means"][iv_k][ch_key])
                rgba = CMAP_RESCUE_DIV(norm_d(np.clip(val, -20.0, 70.0)))
                ax_d.add_patch(
                    Rectangle(
                        (col_i - 0.5, yv - 0.5), 1.0, 1.0,
                        facecolor=rgba, edgecolor="#CCCCCC", linewidth=0.70, zorder=2,
                    )
                )
                txt_col = THEME_BW["text"]
                val_int = int(round(val))
                val_str = f"−{abs(val_int)}" if val_int < 0 else f"{val_int}"
                ax_d.text(
                    col_i, yv, val_str,
                    ha="center", va="center", fontsize=6.1,
                    fontweight="bold" if (abs(val_int) >= 24 or val_int <= -10) else "normal",
                    color=txt_col, zorder=4,
                )
                src_rows.append({
                    "panel": "D_Counterfactual",
                    "group": f"{iv_lbl}|{ch_title}|{ob_lbl}",
                    "value_1": val,
                })

        # Clean grey facet header tab spanning each 3-column block, flush with the unified grid
        x0_frac = (ch_i * 3) / 9.0
        rect_hdr = Rectangle(
            (x0_frac, 1.0), 1.0 / 3.0, 0.145,
            transform=ax_d.transAxes,
            facecolor=THEME_BW["strip_fill"],
            edgecolor="#BDBDBD",
            linewidth=0.75,
            clip_on=False,
            zorder=4,
        )
        ax_d.add_patch(rect_hdr)
        ax_d.text(
            x0_frac + 1.0 / 6.0, 1.0725, ch_title,
            transform=ax_d.transAxes,
            ha="center", va="center", fontsize=6.6, color=THEME_BW["text"],
            clip_on=False, zorder=5,
        )

    ax_d.set_xlim(-0.5, 8.5)
    ax_d.set_ylim(-0.5, len(interventions) - 0.5)
    ax_d.set_xticks(np.arange(9))
    ax_d.set_xticklabels(x_labels_9, fontsize=6.0)
    ax_d.set_yticks(yd)
    ax_d.set_yticklabels([iv[1] for iv in interventions], fontsize=6.4)
    ax_d.tick_params(axis="x", colors="#666666", length=2.5, width=0.55)
    ax_d.tick_params(axis="y", colors="#666666", length=2.5, width=0.55)

    # Horizontal diverging colorbar directly beneath Panel D (strictly aligned with Panel C's colorbar!)
    pos_d = ax_d.get_position()
    sm_d = mpl.cm.ScalarMappable(norm=norm_d, cmap=CMAP_RESCUE_DIV)
    sm_d.set_array([])
    cax_d = fig.add_axes([pos_d.x0 + 0.03, 0.048, pos_d.width - 0.06, 0.013])
    cb_d = fig.colorbar(sm_d, cax=cax_d, orientation="horizontal")
    cb_d.outline.set_edgecolor(THEME_BW["border"])
    cb_d.outline.set_linewidth(0.60)
    cb_d.ax.tick_params(
        direction="out", length=2.2, width=0.55,
        labelsize=6.1, colors=THEME_BW["border"], labelcolor=THEME_BW["tick_text"], pad=1.2,
    )
    cb_d.set_ticks([-20, 0, 35, 70])
    cb_d.set_ticklabels(["−20", "0", "+35", "+70"])
    cb_d.ax.set_xlabel("In-Silico Target Suppression (% Δ)", fontsize=6.4, fontweight="bold", color=THEME_BW["text"], labelpad=1.5)

    # =========================================================================
    # Uppercase Bold 11 pt Panel Letters (A, B, C, D) Strictly Aligned
    # =========================================================================
    letters = {
        "A": add_panel_letter_upper(fig, ax_a, "A", dx_pt=-18.0, dy_pt=21.0),
        "B": add_panel_letter_upper(fig, ax_b, "B", dx_pt=-22.0, dy_pt=21.0),
        "C": add_panel_letter_upper(fig, axes_c[0], "C", dx_pt=-4.0, dy_pt=21.0),
        "D": add_panel_letter_upper(fig, ax_d, "D", dx_pt=-26.0, dy_pt=21.0),
    }

    source_df = pd.DataFrame(src_rows)

    verify_and_export(
        fig,
        "fig5_ai4science_triorgan_tipping",
        SCRIPT_PATH,
        axes=[ax_a, ax_b, axes_c[0], ax_d],
        panel_ids={ax_a: "A", ax_b: "B", axes_c[0]: "C", ax_d: "D"},
        panel_letters=letters,
        row_groups=[["A", "B"], ["C", "D"]],
        column_groups=[],
        exclude_axes=[*axes_c[1:], cax_c, cax_d],
        exemptions=[
            {"panels": ["A", "B"], "checks": ["panel-width", "horizontal-gutter"], "reason": "Panel A 4-group barrier distribution pairs with wider Panel B 0.2 mM continuous tipping curves."},
            {"panels": ["C", "D"], "checks": ["panel-width", "horizontal-gutter"], "reason": "Panel C 3-organ spatial small-multiples row pairs with Panel D unified 4x9 diverging heatmap."},
        ],
        source_data=source_df,
        source_csv_name="source_data_fig5_triorgan.csv",
        dpi=600,
    )


if __name__ == "__main__":
    main()
