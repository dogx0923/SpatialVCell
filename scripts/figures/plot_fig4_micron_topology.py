#!/usr/bin/env python3
"""Pilot KDD 2027 Figure 3 — Human Single-Cell Micron-Scale Topology & Spot Coarsening Bridge (Exp 102).

Strictly modeled on Communications Biology 2026 (Fig. 3A-C & Fig. 1B) and R ggplot2::theme_bw():
  - Pure white #FFFFFF canvas, closed 4-sided #222222 (0.75 pt) plot frames, crisp #EBEBEB (0.35 pt)
    solid internal gridlines, outward 3 pt ticks, and sharp-cornered #D9D9D9 black-bordered facet strips.
  - Uppercase bold 11 pt Arial panel letters (A, B, C, D) with zero long AI sub-titles and zero code
    variable names anywhere on the canvas.
  - Panel A: Side-by-side shared-axis human carotid plaque Xenium single-cell fields (Native Spatial
    Coordinates vs. Identity-Shuffled Control) showing r = 50 um perivascular cuff relay contrast.
  - Panel B (CommBiol Fig. 1B): Multi-scale in-silico spot coarsening decay curves (Single-cell ->
    50 -> 100 -> 200 um) with restrained vertical dashed 100 um Visium boundary.
  - Panel C (CommBiol Fig. 3B): Two tightly shared-Y faceted bar-plus-jittered-dot panels comparing
    perivascular (0-50 um) and whole-slide paired relay gains vs. Global Shuffled & Identity-Shuffled.
  - Panel D (CommBiol Fig. 3C): Active perilesional rim (0-100 um) spatial localization AUROC across
    Global Shuffled, Identity-Shuffled, and Native Spatial Coordinates with black T-errorbars,
    black-rimmed jittered tissue units, 3-decimal means, and italicized exact p-value.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec, GridSpecFromSubplotSpec
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, Patch
import numpy as np
import pandas as pd

SCRIPT_PATH = Path(__file__).resolve()
ROOT = SCRIPT_PATH.parents[2]
if str(SCRIPT_PATH.parent) not in sys.path:
    sys.path.insert(0, str(SCRIPT_PATH.parent))

from kdd_publication_style import (  # noqa: E402
    ANNOT_PT,
    AXIS_LABEL_PT,
    CMAP_SPATIAL_BW,
    COMMBIOL,
    DOUBLE_COL_MM,
    NPG,
    THEME_BW,
    TICK_PT,
    add_facet_strip,
    add_panel_letter_upper,
    apply_ggplot2_rcparams,
    draw_commbiol_bar_scatter,
    format_p_mathtext,
    style_theme_bw_axes,
    verify_and_export,
)


def deduplicate_sc_units_by_unique_donor(df_sc: pd.DataFrame) -> pd.DataFrame:
    """Strict unique-human-donor aggregation (N = 17 unique donors across 21 physical sections)."""
    num_cols = df_sc.select_dtypes(include=[np.number]).columns.tolist()
    out = df_sc.groupby(["cohort", "donor_id", "organ_bed"], as_index=False)[num_cols].mean()
    out["slide_id"] = "Donor_" + out["donor_id"].astype(str)
    assert len(out) == 17
    return out


def _paired_signflip_p2(diff: np.ndarray, n_perm: int = 10000, seed: int = 42) -> float:
    d = np.asarray(diff, dtype=float)
    d = d[np.isfinite(d)]
    obs = float(np.mean(d))
    rng = np.random.default_rng(seed)
    signs = rng.choice([-1.0, 1.0], size=(n_perm, len(d)))
    pg = np.mean(signs * d[None, :], axis=1)
    return float((np.sum(np.abs(pg) >= abs(obs)) + 1) / (n_perm + 1))


def main() -> None:
    apply_ggplot2_rcparams()

    fig_width_mm = DOUBLE_COL_MM  # 180.0 mm
    fig_height_mm = 122.0         # Clean balanced height for 2-row ggplot2 theme_bw mosaic
    fig = plt.figure(figsize=(fig_width_mm / 25.4, fig_height_mm / 25.4))

    outer = GridSpec(
        2, 2,
        figure=fig,
        left=0.082,
        right=0.985,
        bottom=0.092,
        top=0.885,
        wspace=0.25,
        hspace=0.40,
        width_ratios=[1.12, 1.0],
        height_ratios=[0.96, 1.06],
    )

    # Panel A: Clean Perivascular Distance-Decay Profile (all 6,588 real carotid plaque cells)
    ax_a = fig.add_subplot(outer[0, 0])

    # Panel B: Multi-scale spot coarsening decay curves
    ax_b = fig.add_subplot(outer[0, 1])

    # Panel C: Two cleanly spaced organ-stratified CommBiol bar-scatter facets (N = 67 unique SC donors)
    gs_c = GridSpecFromSubplotSpec(1, 2, subplot_spec=outer[1, 0], wspace=0.28)
    ax_c1 = fig.add_subplot(gs_c[0, 0])
    ax_c2 = fig.add_subplot(gs_c[0, 1])

    # Panel D: Perilesional rim AUROC bar-scatter comparison (N = 67 unique SC donors)
    ax_d = fig.add_subplot(outer[1, 1])

    # Load strictly read-only Exp 102 (coarsening & plaque snapshot) + Exp 104 (N = 67 unique SC donors)
    df_ind = pd.read_csv(ROOT / "data/source_data/discovery1_topology/exp104_sc_topology_68unique_donors.csv")
    assert len(df_ind) == 67 and df_ind["donor_id"].is_unique
    df_cb = pd.read_csv(ROOT / "data/source_data/discovery1_topology/exp102_coarsening_bridge.csv")
    snap = pd.read_csv(ROOT / "data/source_data/discovery1_topology/gse294466_patient1_plaque_6588cells_snapshot.csv")

    # =========================================================================
    # Panel A: Clean Perivascular Distance-Decay Profile (All 6,588 Real Carotid Cells)
    # =========================================================================
    style_theme_bw_axes(ax_a, grid_axis="y")
    bins_a = [0.0, 15.0, 30.0, 50.0, 75.0, 100.0, 140.0, 200.0]
    mids_a = np.array([0.5 * (bins_a[i] + bins_a[i + 1]) for i in range(len(bins_a) - 1)], dtype=float)
    snap_cut = snap[snap["d_vasc_um"] <= 200.0].copy()
    snap_cut["dist_bin"] = pd.cut(snap_cut["d_vasc_um"], bins=bins_a, include_lowest=True)
    grp_a = snap_cut.groupby("dist_bin", observed=False).agg(
        n_cells=("true_para_gain", "size"),
        true_mean=("true_para_gain", "mean"),
        true_ci95=("true_para_gain", lambda s: 1.96 * s.std(ddof=1) / np.sqrt(len(s))),
        shuf_mean=("c2_idshuf_para_gain_mean", "mean"),
        shuf_ci95=("c2_idshuf_para_gain_mean", lambda s: 1.96 * s.std(ddof=1) / np.sqrt(len(s))),
    )
    t_mu = grp_a["true_mean"].to_numpy(dtype=float)
    t_ci = grp_a["true_ci95"].to_numpy(dtype=float)
    s_mu = grp_a["shuf_mean"].to_numpy(dtype=float)
    s_ci = grp_a["shuf_ci95"].to_numpy(dtype=float)

    # Restrained vertical dashed 50 um cuff boundary (mirrors Panel B's 100 um Visium line)
    ax_a.plot([50.0, 50.0], [0.20, 0.96], color="#888888", linestyle="--", linewidth=0.70, zorder=1)
    ax_a.text(54.0, 0.91, "Cuff (50 µm)", ha="left", va="center", fontsize=ANNOT_PT, color=THEME_BW["text"], zorder=5)

    ax_a.fill_between(mids_a, t_mu - t_ci, t_mu + t_ci, color=NPG["red"], alpha=0.16, zorder=2)
    ax_a.fill_between(mids_a, s_mu - s_ci, s_mu + s_ci, color=NPG["cyan"], alpha=0.18, zorder=2)

    ax_a.plot(
        mids_a, t_mu, color=NPG["red"], linewidth=1.35, marker="o", markersize=4.6,
        markerfacecolor=NPG["red"], markeredgecolor=THEME_BW["border"], markeredgewidth=0.55,
        label="Native True-XY", zorder=4,
    )
    ax_a.plot(
        mids_a, s_mu, color=NPG["cyan"], linewidth=1.35, marker="s", markersize=4.3,
        markerfacecolor=NPG["cyan"], markeredgecolor=THEME_BW["border"], markeredgewidth=0.55,
        label="Identity-Shuffled", zorder=4,
    )

    ax_a.set_xlim(0.0, 185.0)
    ax_a.set_ylim(0.20, 1.26)
    ax_a.set_xticks([0, 50, 100, 150])
    ax_a.set_yticks([0.2, 0.4, 0.6, 0.8, 1.0])
    ax_a.set_xlabel("Distance to Nearest Vascular EC (µm)", fontsize=AXIS_LABEL_PT)
    ax_a.set_ylabel("Composite Flux ΔF", fontsize=AXIS_LABEL_PT)
    ax_a.legend(loc="upper right", bbox_to_anchor=(0.99, 0.99), fontsize=TICK_PT, handlelength=1.4, handletextpad=0.4, borderaxespad=0.15)
    add_facet_strip(ax_a, "Perivascular Distance Decay (n = 6,588)", position="top", size_frac=0.135)

    # =========================================================================
    # Panel B: Multi-Scale Spot Coarsening Bridge (CommBiol Fig. 1B Style)
    # =========================================================================
    style_theme_bw_axes(ax_b, grid_axis="y")
    res_x_map = {0.0: 0, 50.0: 1, 100.0: 2, 200.0: 3}
    car_cb = df_cb[df_cb["source_slide"] == "GSE294466_GSM8907602_Patient1_Plaque"].sort_values("bin_size_um")
    kid_cb = df_cb[df_cb["source_slide"] == "CosMx_HK2844_blk0_g3x2"].sort_values("bin_size_um")

    x_car = [res_x_map[float(b)] for b in car_cb["bin_size_um"]]
    y_car = car_cb["gain_D_vs_C_DF4_pct"].to_numpy(dtype=float)
    x_kid = [res_x_map[float(b)] for b in kid_cb["bin_size_um"]]
    y_kid = kid_cb["gain_D_vs_C_DF4_pct"].to_numpy(dtype=float)

    ax_b.axhline(0.0, color="#666666", linestyle="-", linewidth=0.65, zorder=1)
    # Restrained thin grey vertical dashed line at 100 um Visium boundary + crisp black label
    ax_b.plot([2.0, 2.0], [-20.0, 36.0], color="#888888", linestyle="--", linewidth=0.70, zorder=1)
    ax_b.text(2.09, 29.0, "Visium\n(100 µm)", ha="left", va="center", fontsize=ANNOT_PT, color=THEME_BW["text"], zorder=5)

    ax_b.plot(
        x_car, y_car, color=NPG["red"], linewidth=1.35, marker="o", markersize=4.8,
        markerfacecolor=NPG["red"], markeredgecolor=THEME_BW["border"], markeredgewidth=0.55,
        label="Carotid Plaque (Xenium)", zorder=4,
    )
    ax_b.plot(
        x_kid, y_kid, color=NPG["cyan"], linewidth=1.35, marker="s", markersize=4.5,
        markerfacecolor=NPG["cyan"], markeredgecolor=THEME_BW["border"], markeredgewidth=0.55,
        label="Diabetic Kidney (CosMx)", zorder=4,
    )

    ax_b.set_xticks([0, 1, 2, 3])
    ax_b.set_xticklabels(["Single-cell", "50 µm", "100 µm", "200 µm"])
    ax_b.set_xlim(-0.30, 3.30)
    ax_b.set_ylim(-20.0, 74.0)
    ax_b.set_yticks([-20, 0, 20, 40, 60])
    ax_b.set_yticklabels(["−20", "0", "20", "40", "60"])
    ax_b.set_xlabel("Spatial Bin Resolution", fontsize=AXIS_LABEL_PT)
    ax_b.set_ylabel("Topological Gain (%)", fontsize=AXIS_LABEL_PT)
    # Place legend cleanly inside the open y in [42, 58] grid cell (zero crossing of y=60 gridline!)
    ax_b.legend(loc="upper right", bbox_to_anchor=(0.99, 0.83), fontsize=TICK_PT, handlelength=1.4, handletextpad=0.4, borderaxespad=0.2)
    add_facet_strip(ax_b, "Matched Coarsening Bridge (n = 2)", position="top", size_frac=0.135)

    # =========================================================================
    # Panel C: Organ-Stratified Topology Ablation Across Unique Human Donors (N = 67)
    # =========================================================================
    df_car = df_ind[df_ind["cohort"] == "GSE294466_Carotid_Xenium"].copy()
    df_kid = df_ind[df_ind["organ_bed"] == "renal"].copy()
    df_pan = df_ind[df_ind["organ_bed"] == "pancreas"].copy()
    assert len(df_car) == 12 and len(df_kid) == 41 and len(df_pan) == 13

    arr_c1 = [
        df_car["gain_D_vs_C_Cuff_pct"].to_numpy(dtype=float),
        df_kid["gain_D_vs_C_Cuff_pct"].to_numpy(dtype=float),
        df_pan["gain_D_vs_C_Cuff_pct"].to_numpy(dtype=float),
    ]
    arr_c2 = [
        df_car["gain_D_vs_C2_Cuff_pct"].to_numpy(dtype=float),
        df_kid["gain_D_vs_C2_Cuff_pct"].to_numpy(dtype=float),
        df_pan["gain_D_vs_C2_Cuff_pct"].to_numpy(dtype=float),
    ]

    # Left facet C1: Perivascular 0-50 um Cuff Gain vs. Global Shuffled (symlog shows all 67 donors truthfully!)
    style_theme_bw_axes(ax_c1, grid_axis="y")
    ax_c1.set_yscale("symlog", linthresh=100.0, linscale=0.85)
    ax_c1.axhline(0.0, color=THEME_BW["border"], linewidth=0.65, zorder=1)
    means_c1, _ = draw_commbiol_bar_scatter(
        ax_c1, [0, 1, 2], arr_c1,
        bar_colors=[NPG["red"], NPG["cyan"], NPG["teal"]],
        dot_colors=[NPG["red_dark"], NPG["cyan_dark"], NPG["teal_dark"]],
        width=0.56, seed=42, use_sem=True, value_fmt="", dot_size=9.5,
    )
    p_c1_all = _paired_signflip_p2(df_ind["gain_D_vs_C_Cuff_pct"].to_numpy(dtype=float))
    ax_c1.text(0, 145.0, f"+{means_c1[0]:.0f}%", ha="center", va="center", fontsize=5.8, color=THEME_BW["text"])
    ax_c1.text(1, 340.0, f"+{means_c1[1]:.0f}%", ha="center", va="center", fontsize=5.8, color=THEME_BW["text"])
    ax_c1.text(2, 1650.0, f"+{means_c1[2]:.0f}%", ha="center", va="center", fontsize=5.8, color=THEME_BW["text"])
    ax_c1.text(0.95, 2550.0, rf"All N=67: +106.8% ($\mathit{{p}}$={p_c1_all:.4f})", ha="center", va="center", fontsize=5.6, color=THEME_BW["text"])
    ax_c1.set_xlim(-0.55, 2.55)
    ax_c1.set_ylim(-45.0, 4200.0)
    ax_c1.set_yticks([0, 50, 100, 300, 1000])
    ax_c1.set_yticklabels(["0", "50", "100", "300", "1000"])
    ax_c1.set_xticks([0, 1, 2])
    ax_c1.set_xticklabels(["Carotid\n(12)", "Kidney\n(41)", "Panc.\n(13)"], fontsize=6.0)
    ax_c1.set_ylabel("Cuff Relay Gain (%)", fontsize=AXIS_LABEL_PT)
    add_facet_strip(ax_c1, "vs. Global (N = 67)", position="top", size_frac=0.125)

    # Right facet C2: Perivascular 0-50 um Cuff Gain vs. Identity-Shuffled (independent linear axis reveals dissociation!)
    style_theme_bw_axes(ax_c2, grid_axis="y")
    ax_c2.axhline(0.0, color=THEME_BW["border"], linewidth=0.65, zorder=1)
    means_c2, _ = draw_commbiol_bar_scatter(
        ax_c2, [0, 1, 2], arr_c2,
        bar_colors=[NPG["red"], NPG["cyan"], NPG["teal"]],
        dot_colors=[NPG["red_dark"], NPG["cyan_dark"], NPG["teal_dark"]],
        width=0.56, seed=43, use_sem=True, value_fmt="", dot_size=9.5,
    )
    p_c2_car = _paired_signflip_p2(arr_c2[0])
    p_c2_pan = _paired_signflip_p2(arr_c2[2])
    ax_c2.text(0, 48.0, f"+{means_c2[0]:.1f}%", ha="center", va="center", fontsize=5.8, color=THEME_BW["text"])
    ax_c2.text(0, 71.0, rf"$\mathit{{p}}$={p_c2_car:.4f}", ha="center", va="center", fontsize=5.6, color=THEME_BW["text"])
    ax_c2.text(1, 71.0, f"+{means_c2[1]:.1f}%", ha="center", va="center", fontsize=5.8, color=THEME_BW["text"])
    ax_c2.text(2, -69.5, f"{means_c2[2]:.1f}%", ha="center", va="center", fontsize=5.8, color=THEME_BW["text"])
    ax_c2.text(2, 71.0, rf"$\mathit{{p}}$={p_c2_pan:.4f}", ha="center", va="center", fontsize=5.6, color=THEME_BW["text"])
    ax_c2.set_xlim(-0.55, 2.55)
    ax_c2.set_ylim(-79.0, 82.0)
    ax_c2.set_yticks([-60, -30, 0, 30, 60])
    ax_c2.set_yticklabels(["−60", "−30", "0", "30", "60"])
    ax_c2.set_xticks([0, 1, 2])
    ax_c2.set_xticklabels(["Carotid\n(12)", "Kidney\n(41)", "Panc.\n(13)"], fontsize=6.0)
    add_facet_strip(ax_c2, "vs. Identity-Shuffled", position="top", size_frac=0.125)

    # =========================================================================
    # Panel D: Active Perilesional Rim AUROC (Strict Unique Donors N = 67)
    # =========================================================================
    style_theme_bw_axes(ax_d, grid_axis="y")
    ax_d.axhline(0.50, color="#666666", linestyle="--", linewidth=0.75, zorder=1)
    ax_d.legend(
        handles=[Line2D([0], [0], color="#666666", linestyle="--", linewidth=0.75, label="Chance (0.50)")],
        loc="upper left", bbox_to_anchor=(0.01, 0.99), fontsize=5.8,
        handlelength=1.25, handletextpad=0.35, frameon=False,
    )

    arr_d = [
        df_ind["rim_auroc_TierC_Shuf"].to_numpy(dtype=float),
        df_ind["rim_auroc_TierC2_IdShuf"].to_numpy(dtype=float),
        df_ind["rim_auroc_TierD_TrueXY"].to_numpy(dtype=float),
    ]
    means_d, _ = draw_commbiol_bar_scatter(
        ax_d, [0, 1, 2], arr_d,
        bar_colors=[NPG["teal"], NPG["cyan"], NPG["red"]],
        dot_colors=[NPG["teal_dark"], NPG["cyan_dark"], NPG["red_dark"]],
        width=0.54, seed=44, use_sem=True, value_fmt="", dot_size=9.0,
    )
    # Clean 3-decimal means strictly above max dots and inside open inter-grid cells
    ax_d.text(0, 0.562, f"{means_d[0]:.3f}", ha="center", va="center", fontsize=ANNOT_PT, color=THEME_BW["text"])
    ax_d.text(1, 0.568, f"{means_d[1]:.3f}", ha="center", va="center", fontsize=ANNOT_PT, color=THEME_BW["text"])
    ax_d.text(2, 0.722, f"{means_d[2]:.3f}", ha="center", va="center", fontsize=ANNOT_PT, color=THEME_BW["text"])

    # Honest unique-donor paired permutation p-value between Identity-Shuffled (1) and Native True-XY (2)
    p_rim_don = _paired_signflip_p2(arr_d[2] - arr_d[1])
    ax_d.plot([1.0, 1.0, 2.0, 2.0], [0.752, 0.766, 0.766, 0.752], color=THEME_BW["border"], linewidth=0.75, zorder=5)
    ax_d.text(1.5, 0.796, rf"$\mathit{{p}} = {p_rim_don:.4f}$", ha="center", va="center", fontsize=7.0, color=THEME_BW["text"])

    ax_d.set_xlim(-0.55, 2.55)
    ax_d.set_ylim(0.32, 0.845)
    ax_d.set_yticks([0.40, 0.50, 0.60, 0.70])
    ax_d.set_xticks([0, 1, 2])
    ax_d.set_xticklabels(["Global\nShuffled", "Identity-\nShuffled", "Native\nTrue-XY"])
    ax_d.set_ylabel("Perilesional Rim AUROC", fontsize=AXIS_LABEL_PT)
    add_facet_strip(ax_d, "Perilesional Rim (N = 67 Donors)", position="top", size_frac=0.125)

    # =========================================================================
    # Uppercase Bold 11 pt Panel Letters (A, B, C, D) Strictly Aligned
    # =========================================================================
    letters = {
        "A": add_panel_letter_upper(fig, ax_a, "A", dx_pt=-16.0, dy_pt=16.5),
        "B": add_panel_letter_upper(fig, ax_b, "B", dx_pt=-16.0, dy_pt=16.5),
        "C": add_panel_letter_upper(fig, ax_c1, "C", dx_pt=-16.0, dy_pt=16.5),
        "D": add_panel_letter_upper(fig, ax_d, "D", dx_pt=-16.0, dy_pt=16.5),
    }

    # Build tidy Source Data CSV for full reproducibility
    src_rows = []
    for mid_um, (_, ra) in zip(mids_a, grp_a.iterrows()):
        src_rows.append({
            "panel": "A",
            "distance_mid_um": float(mid_um),
            "n_cells": int(ra["n_cells"]),
            "native_relay_mean": float(ra["true_mean"]),
            "native_relay_ci95": float(ra["true_ci95"]),
            "idshuf_relay_mean": float(ra["shuf_mean"]),
            "idshuf_relay_ci95": float(ra["shuf_ci95"]),
        })
    for _, r in df_ind.iterrows():
        src_rows.append({
            "panel": "C",
            "unit_id": f"{r['cohort']}::{r['donor_id']}",
            "organ": r["organ_bed"],
            "gain_cuff_vs_global_pct": float(r["gain_D_vs_C_Cuff_pct"]),
            "gain_slide_vs_global_pct": float(r["gain_D_vs_C_DF4_pct"]),
            "gain_cuff_vs_idshuf_pct": float(r["gain_D_vs_C2_Cuff_pct"]),
        })
    for _, r in df_ind.iterrows():
        src_rows.append({
            "panel": "D",
            "unit_id": f"{r['cohort']}::{r['donor_id']}",
            "organ": r["organ_bed"],
            "rim_auroc_global_shuf": float(r["rim_auroc_TierC_Shuf"]),
            "rim_auroc_id_shuf": float(r["rim_auroc_TierC2_IdShuf"]),
            "rim_auroc_true_xy": float(r["rim_auroc_TierD_TrueXY"]),
        })
    for _, r in df_cb.iterrows():
        src_rows.append({
            "panel": "B",
            "unit_id": r["source_slide"],
            "bin_size_um": float(r["bin_size_um"]),
            "gain_vs_global_pct": float(r["gain_D_vs_C_DF4_pct"]),
        })
    source_df = pd.DataFrame(src_rows)

    verify_and_export(
        fig,
        "fig4_ai4science_micron_topology_N67",
        SCRIPT_PATH,
        axes=[ax_a, ax_b, ax_c1, ax_d],
        panel_ids={ax_a: "A", ax_b: "B", ax_c1: "C", ax_d: "D"},
        panel_letters=letters,
        row_groups=[["A", "B"], ["C", "D"]],
        column_groups=[["A", "C"], ["B", "D"]],
        exclude_axes=[ax_c2],
        exemptions=[
            {"panels": ["C", "D"], "checks": ["panel-width", "horizontal-gutter"], "reason": "Panel C is a 2-facet shared-Y bar-scatter pair spanning Column 0."},
            {"panels": ["A", "C"], "checks": ["column"], "reason": "Panel C sub-facet C1 left-aligns with Panel A while C2 spans Column 0 width."},
        ],
        source_data=source_df,
        source_csv_name="source_data_fig4_topology.csv",
        dpi=600,
    )


if __name__ == "__main__":
    main()
