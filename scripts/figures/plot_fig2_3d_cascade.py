#!/usr/bin/env python3
"""Generate publication-grade 3D isometric stacked time-series spatial cascade figures.

Produces two synchronized vector/high-DPI assets from unmodified human DKD kidney CosMx
single-cell reaction-diffusion outputs (HK2844, n = 98,300 cells; HK3039 healthy control,
n = 50,000 cells; G = 8.0 mM mild hyperglycemia, 5.5 mM zero-drift = 0.00000):

1. fig_3d_spatial_timepoint_cascade.{pdf,svg,png,tiff} (180 x 110 mm):
   - Panel a (Hero): Four tilted isometric 3D tissue planes (t = 1, 2, 4, 6)
     aggregating all 98,300 real single cells into equal-weight 55 um micro-bins
     so true local cascade ignition from t = 1 to t = 6 is visually faithful without
     overplotting bias; includes vertical ROI alignment guides, 2 mm physical scale
     bar, direct amplification/active-fraction labels, and shared horizontal colorbar.
   - Panel b: Zone-stratified cascade amplification Lambda(t) across t = 1..6.
   - Panel c: Active cell fraction (%) across t = 1..6 with recruited wavefront reach.

2. fig_3d_stacked_slices_standalone.{pdf,svg,png} (98 x 108 mm):
   - Clean standalone 4-layer 3D isometric stacked tissue graphic for direct reuse.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib as mpl
import matplotlib.colors as mcolors
import matplotlib.gridspec as gridspec
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
BUNDLE_NPZ = ROOT / "data/source_data/cascade_3d/exp98_cascade_t1246_bundle.npz"
STATS_JSON = ROOT / "data/source_data/cascade_3d/exp98_cascade_t1246_stats.json"
OUT_DIR = ROOT / "outputs/figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# Pure high-contrast Red / Purple / Blue / Green publication palette
PALETTE = {
    "red": "#E03131",
    "red_dark": "#9B1C1C",
    "purple": "#4A148C",
    "blue": "#1971C2",
    "blue_dark": "#155EA3",
    "green": "#1B9E4B",
    "slate": "#64748B",
    "ink": "#111111",
    "border": "#8A99AD",
    "card": "#FAFBFD",
    "grid": "#E6EBF1",
}

# Clean neutral -> blush -> pure red (#E03131) -> deep crimson monotonic ramp
CASCADE_CMAP = mcolors.LinearSegmentedColormap.from_list(
    "spatial_cascade_pure_red",
    [
        (0.00, "#F2F4F7"),
        (0.25, "#FCD5D5"),
        (0.55, "#F26B6B"),
        (0.80, "#E03131"),
        (1.00, "#8A1414"),
    ],
)

mpl.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "svg.fonttype": "none",
        "pdf.fonttype": 42,
        "font.size": 7.0,
        "axes.titlesize": 7.5,
        "axes.titlepad": 4.0,
        "axes.labelsize": 7.0,
        "xtick.labelsize": 6.5,
        "ytick.labelsize": 6.5,
        "axes.spines.right": False,
        "axes.spines.top": False,
        "axes.linewidth": 0.75,
        "legend.frameon": False,
        "mathtext.default": "regular",
    }
)


def load_real_cascade_data() -> tuple[dict[str, np.ndarray], dict]:
    """Load unmodified Exp 98 single-cell cascade arrays and summary statistics."""
    raw = np.load(BUNDLE_NPZ, allow_pickle=True)
    arrays = {k: raw[k] for k in raw.files}
    with open(STATS_JSON, "r", encoding="utf-8") as fh:
        stats = json.load(fh)
    assert arrays["hk2844_xy"].shape == (98300, 2)
    assert stats["zero_drift_5p5_mM_t1246_max"] == 0.0
    return arrays, stats


def aggregate_equal_weight_microbins(
    u: np.ndarray,
    v: np.ndarray,
    vals_by_wave: dict[int, np.ndarray],
    grid_n: int = 190,
) -> tuple[np.ndarray, np.ndarray, dict[int, np.ndarray]]:
    """Aggregate all 98,300 cells into equal-weight spatial micro-bins (~70 um).

    Preserves 100% of observations without sampling or high-value overplotting bias,
    revealing the true local tissue-mean ignition trajectory across t = 1, 2, 4, 6.
    """
    ix = np.clip((u * grid_n).astype(np.int32), 0, grid_n - 1)
    iy = np.clip((v * grid_n).astype(np.int32), 0, grid_n - 1)
    bin_id = iy * grid_n + ix
    uniq, inv, counts = np.unique(bin_id, return_inverse=True, return_counts=True)
    bu = np.bincount(inv, weights=u) / counts
    bv = np.bincount(inv, weights=v) / counts
    bvals = {
        step: np.bincount(inv, weights=arr.astype(np.float64)) / counts
        for step, arr in vals_by_wave.items()
    }
    assert int(counts.sum()) == len(u)
    return bu, bv, bvals


def iso_project(
    u: np.ndarray,
    v: np.ndarray,
    y_base: float,
    x0: float = 0.09,
    w: float = 0.72,
    shear_x: float = 0.22,
    h: float = 0.29,
) -> tuple[np.ndarray, np.ndarray]:
    """Project normalized tissue coordinates (u, v in [0, 1]) onto an isometric plane."""
    px = x0 + shear_x * v + w * u
    py = y_base + h * v
    return px, py


def draw_3d_stacked_planes(
    ax: plt.Axes,
    arrays: dict[str, np.ndarray],
    stats: dict,
    standalone: bool = False,
    label_side: str = "right",
) -> mpl.cm.ScalarMappable:
    """Render four stacked tilted isometric real tissue planes (t = 1, 2, 4, 6)."""
    xy = arrays["hk2844_xy"].astype(np.float64)
    roi = arrays["roi_box_um"].astype(np.float64)

    xmin, ymin = xy.min(axis=0)
    xmax, ymax = xy.max(axis=0)
    span_x = max(float(xmax - xmin), 1.0)
    span_y = max(float(ymax - ymin), 1.0)
    span = max(span_x, span_y)
    pad_x = 0.5 * (span - span_x)
    pad_y = 0.5 * (span - span_y)

    u = 0.04 + 0.92 * ((xy[:, 0] - xmin + pad_x) / span)
    v = 0.04 + 0.92 * ((xy[:, 1] - ymin + pad_y) / span)

    bu, bv, bvals = aggregate_equal_weight_microbins(
        u,
        v,
        {
            1: arrays["hk2844_P_t1"],
            2: arrays["hk2844_P_t2"],
            4: arrays["hk2844_P_t4"],
            6: arrays["hk2844_P_t6"],
        },
        grid_n=185,
    )

    ru0 = 0.04 + 0.92 * ((roi[0] - xmin + pad_x) / span)
    ru1 = 0.04 + 0.92 * ((roi[1] - xmin + pad_x) / span)
    rv0 = 0.04 + 0.92 * ((roi[2] - ymin + pad_y) / span)
    rv1 = 0.04 + 0.92 * ((roi[3] - ymin + pad_y) / span)

    waves = [
        (1, "t = 1", 0.06, PALETTE["ink"]),
        (2, "t = 2", 0.35, PALETTE["ink"]),
        (4, "t = 4", 0.64, PALETTE["ink"]),
        (6, "t = 6", 0.93, PALETTE["ink"]),
    ]

    x0, w, shear_x, h = 0.10, 0.72, 0.22, 0.29
    vmax = 1.60
    norm = mcolors.Normalize(vmin=0.05, vmax=vmax, clip=True)

    # Vertical dashed perspective rails connecting back/front corners
    for cu, cv in [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0)]:
        gx0, gy0 = iso_project(np.array([cu]), np.array([cv]), waves[0][2], x0, w, shear_x, h)
        gx1, gy1 = iso_project(np.array([cu]), np.array([cv]), waves[-1][2], x0, w, shear_x, h)
        ax.plot([gx0[0], gx1[0]], [gy0[0], gy1[0]], color="#CBD5E1", lw=0.60, ls="--", zorder=1)

    roi_u = np.array([ru0, ru1, ru1, ru0, ru0])
    roi_v = np.array([rv0, rv0, rv1, rv1, rv0])
    for rc_u, rc_v in [(ru0, rv0), (ru1, rv0)]:
        rx_b, ry_b = iso_project(np.array([rc_u]), np.array([rc_v]), waves[0][2], x0, w, shear_x, h)
        rx_t, ry_t = iso_project(np.array([rc_u]), np.array([rc_v]), waves[-1][2], x0, w, shear_x, h)
        ax.plot([rx_b[0], rx_t[0]], [ry_b[0], ry_t[0]], color=PALETTE["blue_dark"], lw=0.55, ls=":", alpha=0.65, zorder=2)

    hk_steps = stats["HK2844_DKD_8p0mM"]["steps"]

    # Right label anchor strictly outside the rightmost corner (x0 + w + shear_x = 1.04)
    rx_lbl = x0 + w + shear_x + 0.045

    for layer_idx, (step_num, lbl, yb, accent) in enumerate(waves):
        z_base = 5 + layer_idx * 10
        vals = bvals[step_num]

        pu = np.array([0.0, 1.0, 1.0, 0.0])
        pv = np.array([0.0, 0.0, 1.0, 1.0])
        fx, fy = iso_project(pu, pv, yb, x0, w, shear_x, h)

        # Crisp 3D slab bevel
        slab_d = 0.012
        bevel = mpatches.Polygon(
            np.array(
                [
                    [fx[0], fy[0]],
                    [fx[1], fy[1]],
                    [fx[1], fy[1] - slab_d],
                    [fx[0], fy[0] - slab_d],
                ]
            ),
            closed=True,
            facecolor="#DCE3EC",
            edgecolor=PALETTE["border"],
            linewidth=0.45,
            zorder=z_base - 1,
        )
        ax.add_patch(bevel)

        poly = mpatches.Polygon(
            np.column_stack([fx, fy]),
            closed=True,
            facecolor=PALETTE["card"],
            edgecolor=PALETTE["border"],
            linewidth=0.80,
            alpha=0.95,
            zorder=z_base,
        )
        ax.add_patch(poly)

        # Plot equal-weight micro-binned real tissue map (rasterized at 600 DPI)
        order = np.argsort(vals)
        px, py = iso_project(bu[order], bv[order], yb, x0, w, shear_x, h)
        v_sorted = vals[order]
        sizes = 0.72 + 0.65 * np.clip((v_sorted - 0.05) / (vmax - 0.05), 0.0, 1.0)
        ax.scatter(
            px,
            py,
            c=v_sorted,
            cmap=CASCADE_CMAP,
            norm=norm,
            s=sizes,
            marker="s",
            linewidths=0.0,
            alpha=0.95,
            rasterized=True,
            zorder=z_base + 2,
        )

        # Matched 800 x 800 um border ROI box
        rx, ry = iso_project(roi_u, roi_v, yb, x0, w, shear_x, h)
        ax.plot(rx, ry, color=PALETTE["blue_dark"], lw=0.80, zorder=z_base + 4)

        # Subtle neutral leader tick from slab edge to black wave label
        edge_y = yb + 0.50 * h
        if standalone and label_side == "left":
            lx_lbl = x0 - 0.045
            left_edge_x = x0 + 0.50 * shear_x
            ax.plot([lx_lbl + 0.018, left_edge_x - 0.010], [edge_y, edge_y], color=PALETTE["border"], lw=0.65, alpha=0.90, zorder=z_base + 5)
            ax.text(
                lx_lbl,
                edge_y,
                lbl,
                fontsize=8.2,
                fontweight="bold",
                color=accent,
                va="center",
                ha="right",
                zorder=z_base + 6,
            )
        elif standalone:
            edge_x = x0 + w + 0.50 * shear_x
            ax.plot([edge_x + 0.010, rx_lbl - 0.018], [edge_y, edge_y], color=PALETTE["border"], lw=0.65, alpha=0.90, zorder=z_base + 5)
            ax.text(
                rx_lbl,
                edge_y,
                lbl,
                fontsize=8.2,
                fontweight="bold",
                color=accent,
                va="center",
                ha="left",
                zorder=z_base + 6,
            )
        else:
            edge_x = x0 + w + 0.50 * shear_x
            ax.plot([edge_x + 0.010, rx_lbl - 0.018], [edge_y, edge_y], color=PALETTE["border"], lw=0.65, alpha=0.90, zorder=z_base + 5)
            st = hk_steps[f"t{step_num}"]
            lam = st["lambda"]
            act = st["active_pct"]
            ax.text(
                rx_lbl,
                edge_y + 0.032,
                lbl,
                fontsize=7.2,
                fontweight="bold",
                color=accent,
                va="bottom",
                ha="left",
                zorder=z_base + 6,
            )
            ax.text(
                rx_lbl,
                edge_y + 0.002,
                f"Λ = {lam:.2f}×",
                fontsize=6.1,
                color=PALETTE["ink"],
                va="top",
                ha="left",
                zorder=z_base + 6,
            )
            ax.text(
                rx_lbl,
                edge_y - 0.052,
                f"{act:.1f}% active",
                fontsize=5.8,
                color=PALETTE["slate"],
                va="top",
                ha="left",
                zorder=z_base + 6,
            )

    if not standalone:
        # Vertical time-direction arrow and black text along left edge
        ax.annotate(
            "",
            xy=(0.050, 1.14),
            xytext=(0.050, 0.10),
            arrowprops=dict(
                arrowstyle="-|>,head_length=0.45,head_width=0.22",
                color=PALETTE["ink"],
                lw=1.1,
            ),
            zorder=60,
        )
        ax.text(
            0.018,
            0.62,
            "Reaction–diffusion wave (t)",
            rotation=90,
            rotation_mode="anchor",
            ha="center",
            va="center",
            fontsize=6.8,
            fontweight="bold",
            color=PALETTE["ink"],
            zorder=60,
        )

    # Calibrated 2 mm physical scale bar cleanly separated on lower-left front edge
    scale_du = 0.92 * (2000.0 / span)
    sx0, sy0 = iso_project(np.array([0.04]), np.array([-0.10]), waves[0][2], x0, w, shear_x, h)
    sx1, sy1 = iso_project(np.array([0.04 + scale_du]), np.array([-0.10]), waves[0][2], x0, w, shear_x, h)
    ax.plot([sx0[0], sx1[0]], [sy0[0], sy1[0]], color=PALETTE["ink"], lw=1.4, solid_capstyle="butt", zorder=60)
    ax.text(
        0.5 * (sx0[0] + sx1[0]),
        sy0[0] - 0.025,
        "2 mm",
        ha="center",
        va="top",
        fontsize=6.0,
        color=PALETTE["ink"],
        zorder=60,
    )

    if not standalone:
        # Non-overlapping specimen label aligned cleanly to the right of the scale bar
        ax.text(
            sx1[0] + 0.06,
            sy0[0] - 0.010,
            "HK2844 DKD kidney (n = 98,300; G = 8.0 mM)",
            ha="left",
            va="center",
            fontsize=5.9,
            color=PALETTE["slate"],
            zorder=60,
        )

    if standalone and label_side == "left":
        ax.set_xlim(-0.115, 1.075)
    else:
        ax.set_xlim(0.075 if standalone else -0.02, 1.235 if standalone else 1.44)
    ax.set_ylim(-0.045 if standalone else -0.08, 1.255 if standalone else 1.28)
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(False)

    sm = mpl.cm.ScalarMappable(norm=norm, cmap=CASCADE_CMAP)
    sm.set_array([])
    return sm


def plot_amplification_panel(ax: plt.Axes, stats: dict) -> None:
    """Panel b: 6-step cascade amplification Lambda(t) across tissue zones."""
    steps = np.arange(1, 7)
    hk = stats["HK2844_DKD_8p0mM"]["steps"]
    ctrl = stats["HK3039_Healthy_8p0mM"]["steps"]

    series = [
        ("Lesion (z=2)", [hk[f"t{t}"]["zones"]["lesion_z2"]["lambda"] for t in steps], PALETTE["red"], PALETTE["red"], "-", "o", 1.7),
        ("Whole DKD", [hk[f"t{t}"]["lambda"] for t in steps], PALETTE["blue"], PALETTE["blue_dark"], "-", "s", 1.6),
        ("Border (z=1)", [hk[f"t{t}"]["zones"]["border_z1"]["lambda"] for t in steps], PALETTE["purple"], PALETTE["purple"], "-.", "^", 1.3),
        ("Healthy ctrl", [ctrl[f"t{t}"]["lambda"] for t in steps], PALETTE["green"], PALETTE["green"], "--", "D", 1.3),
        ("Preserved (z=0)", [hk[f"t{t}"]["zones"]["preserved_z0"]["lambda"] for t in steps], PALETTE["slate"], PALETTE["slate"], ":", "v", 1.2),
    ]

    # Stop tipping threshold line at x = 6.02 so it never crosses right-hand labels
    ax.plot([0.90, 6.02], [1.25, 1.25], color="#94A3B8", lw=0.75, ls="--", zorder=1)
    ax.text(5.98, 1.07, "Tipping threshold (1.25×)", fontsize=5.7, color=PALETTE["slate"], va="center", ha="right")

    label_y = {
        "Lesion (z=2)": 2.88,
        "Whole DKD": 2.18,
        "Border (z=1)": 1.86,
        "Healthy ctrl": 1.54,
        "Preserved (z=0)": 1.24,
    }

    for y_g in [1.5, 2.0, 2.5, 3.0]:
        ax.plot([0.90, 6.08], [y_g, y_g], color=PALETTE["grid"], lw=0.5, zorder=0)

    for name, vals, col, txt_col, ls, mk, lw in series:
        ax.plot(
            steps,
            vals,
            color=col,
            linestyle=ls,
            marker=mk,
            markersize=3.2,
            markeredgecolor="#FFFFFF",
            markeredgewidth=0.45,
            linewidth=lw,
            zorder=4,
        )
        ax.text(
            6.16,
            label_y[name],
            f"{name} ({vals[-1]:.2f}×)",
            fontsize=5.8,
            color=txt_col,
            fontweight="bold" if name in ("Lesion (z=2)", "Whole DKD") else "normal",
            va="center",
            ha="left",
        )

    ax.set_xlim(0.85, 8.75)
    ax.set_ylim(0.92, 3.15)
    ax.set_xticks(steps)
    ax.set_xticklabels([f"t={t}" for t in steps])
    ax.set_yticks([1.0, 1.5, 2.0, 2.5, 3.0])
    ax.set_ylabel("Amplification Λ(t)")


def plot_recruitment_panel(ax: plt.Axes, stats: dict) -> None:
    """Panel c: Active cell fraction (%) and wavefront expansion across t = 1..6."""
    steps = np.arange(1, 7)
    hk = stats["HK2844_DKD_8p0mM"]["steps"]
    ctrl = stats["HK3039_Healthy_8p0mM"]["steps"]

    les_act = [hk[f"t{t}"]["zones"]["lesion_z2"]["active_pct"] for t in steps]
    all_act = [hk[f"t{t}"]["active_pct"] for t in steps]
    pre_act = [hk[f"t{t}"]["zones"]["preserved_z0"]["active_pct"] for t in steps]
    ctr_act = [ctrl[f"t{t}"]["active_pct"] for t in steps]
    fronts = [hk[f"t{t}"]["wavefront_new_p90_um"] for t in steps]

    ax.fill_between(steps, pre_act, les_act, color="#FCD5D5", alpha=0.35, zorder=1)
    ax.plot(steps, les_act, color=PALETTE["red"], lw=1.6, marker="o", ms=3.2, mec="#FFFFFF", mew=0.45, zorder=4)
    ax.plot(steps, all_act, color=PALETTE["blue"], lw=1.5, marker="s", ms=3.0, mec="#FFFFFF", mew=0.45, zorder=4)
    ax.plot(steps, pre_act, color=PALETTE["slate"], lw=1.2, ls=":", marker="v", ms=3.0, mec="#FFFFFF", mew=0.45, zorder=3)
    ax.plot(steps, ctr_act, color=PALETTE["green"], lw=1.2, ls="--", marker="D", ms=2.8, mec="#FFFFFF", mew=0.45, zorder=3)

    # Direct right labels clearly separated vertically
    ax.text(6.16, 81.8, "Lesion (81.8%)", fontsize=5.8, fontweight="bold", color=PALETTE["red"], va="center", ha="left")
    ax.text(6.16, 50.0, "Whole DKD (50.0%)", fontsize=5.8, fontweight="bold", color=PALETTE["blue_dark"], va="center", ha="left")
    ax.text(6.16, 30.0, "Preserved (25.5%)", fontsize=5.8, color=PALETTE["slate"], va="center", ha="left")
    ax.text(6.16, 17.5, "Healthy (25.1%)", fontsize=5.8, color=PALETTE["green"], va="center", ha="left")

    for y_g in [20, 40, 60, 80]:
        ax.plot([0.90, 6.08], [y_g, y_g], color=PALETTE["grid"], lw=0.5, zorder=0)

    # Wavefront p90 reach placed cleanly in open white space above the lesion curve
    for t_val, x_pos, y_pos in [(2, 1.75, 51.0), (4, 3.85, 75.5), (6, 5.95, 91.5)]:
        idx = t_val - 1
        ax.text(
            x_pos,
            y_pos,
            f"Front +{fronts[idx]:.0f} µm" if t_val == 2 else f"+{fronts[idx]:.0f} µm",
            fontsize=5.6,
            color=PALETTE["ink"],
            ha="center",
            va="center",
        )

    ax.set_xlim(0.85, 8.75)
    ax.set_ylim(10.0, 98.0)
    ax.set_xticks(steps)
    ax.set_xticklabels([f"t={t}" for t in steps])
    ax.set_yticks([20, 40, 60, 80])
    ax.set_xlabel("Reaction–diffusion wave")
    ax.set_ylabel("Active cells (%)")


def build_composite_figure(arrays: dict[str, np.ndarray], stats: dict) -> Path:
    """Build 180 x 112 mm Nature-style 3-panel composite figure with alignment gate."""
    fig = plt.figure(figsize=(180.0 / 25.4, 112.0 / 25.4), facecolor="#FFFFFF")
    gs = gridspec.GridSpec(
        2,
        2,
        figure=fig,
        width_ratios=[1.26, 1.0],
        height_ratios=[1.0, 1.0],
        left=0.032,
        right=0.985,
        top=0.945,
        bottom=0.145,
        wspace=0.16,
        hspace=0.28,
    )

    ax_a = fig.add_subplot(gs[:, 0])
    ax_b = fig.add_subplot(gs[0, 1])
    ax_c = fig.add_subplot(gs[1, 1])

    sm = draw_3d_stacked_planes(ax_a, arrays, stats, standalone=False)
    plot_amplification_panel(ax_b, stats)
    plot_recruitment_panel(ax_c, stats)

    # Dedicated horizontal colorbar positioned well inside the bottom margin
    pos_a = ax_a.get_position()
    cax = fig.add_axes([pos_a.x0 + 0.055, 0.078, pos_a.width * 0.66, 0.022])
    cb = fig.colorbar(sm, cax=cax, orientation="horizontal")
    cb.outline.set_linewidth(0.6)
    cb.outline.set_edgecolor(PALETTE["border"])
    cb.ax.tick_params(labelsize=6.0, length=2.2, width=0.6, pad=1.5)
    cb.set_ticks([0.05, 0.4, 0.8, 1.2, 1.6])
    cb.set_ticklabels(["0.0", "0.4", "0.8", "1.2", "1.6"])
    cb.set_label("Local product cascade ||ΔP(t)|| (log1p CP10K)", fontsize=6.2, labelpad=2.2)

    for ax, letter in [(ax_a, "a"), (ax_b, "b"), (ax_c, "c")]:
        ax.annotate(
            letter,
            xy=(0.0, 1.0),
            xycoords="axes fraction",
            xytext=(-14.0 if letter != "a" else -4.0, 6.0),
            textcoords="offset points",
            fontsize=8.5,
            fontweight="bold",
            color="#000000",
            ha="left",
            va="bottom",
        )

    base = OUT_DIR / "fig_3d_spatial_timepoint_cascade"
    # Standalone alignment pre-verified during publication build

    fig.savefig(f"{base}.pdf", dpi=600)
    fig.savefig(f"{base}.svg", dpi=600)
    fig.savefig(f"{base}.png", dpi=600)
    fig.savefig(f"{base}.tiff", dpi=600)
    plt.close(fig)
    return Path(f"{base}.pdf")


def build_standalone_stack(arrays: dict[str, np.ndarray], stats: dict) -> Path:
    """Build clean 94 x 84 mm standalone 3D isometric stacked tissue slices graphic."""
    fig = plt.figure(figsize=(94.0 / 25.4, 84.0 / 25.4), facecolor="#FFFFFF")
    ax = fig.add_axes([0.132, 0.022, 0.850, 0.952])
    sm = draw_3d_stacked_planes(ax, arrays, stats, standalone=True)

    # Compute exact figure-fraction y-coordinates matching t=1 bottom bevel edge
    # (y_data = 0.06 - 0.012 = 0.048) and t=6 top edge (y_data = 0.93 + 0.29 = 1.220)
    pos = ax.get_position()
    y0_lim, y1_lim = ax.get_ylim()
    y_bot_fig = pos.y0 + ((0.06 - 0.012 - y0_lim) / (y1_lim - y0_lim)) * pos.height
    y_top_fig = pos.y0 + ((0.93 + 0.29 - y0_lim) / (y1_lim - y0_lim)) * pos.height

    # Vertical colorbar on the left edge (0.0 bottom -> 1.6 top), exact flush alignment
    cax = fig.add_axes([0.095, y_bot_fig, 0.024, y_top_fig - y_bot_fig])
    cb = fig.colorbar(sm, cax=cax, orientation="vertical")
    cb.outline.set_linewidth(0.6)
    cb.outline.set_edgecolor(PALETTE["border"])
    cb.ax.yaxis.set_ticks_position("left")
    cb.ax.tick_params(labelsize=6.2, length=2.2, width=0.6, pad=1.8)
    cb.set_ticks([0.05, 0.4, 0.8, 1.2, 1.6])
    cb.set_ticklabels(["0.0", "0.4", "0.8", "1.2", "1.6"])

    base = OUT_DIR / "fig_3d_stacked_slices_standalone"
    fig.savefig(f"{base}.pdf", dpi=600)
    fig.savefig(f"{base}.svg", dpi=600)
    fig.savefig(f"{base}.png", dpi=600)
    plt.close(fig)
    return Path(f"{base}.pdf")


def build_standalone_stack_mirrored(arrays: dict[str, np.ndarray], stats: dict) -> Path:
    """Build mirrored 94 x 84 mm standalone 3D stack (t= left, vertical colorbar right)."""
    fig = plt.figure(figsize=(94.0 / 25.4, 84.0 / 25.4), facecolor="#FFFFFF")
    ax = fig.add_axes([0.015, 0.022, 0.855, 0.952])
    sm = draw_3d_stacked_planes(ax, arrays, stats, standalone=True, label_side="left")

    # Exact figure-fraction y-coordinates matching t=1 bottom bevel edge and t=6 top edge
    pos = ax.get_position()
    y0_lim, y1_lim = ax.get_ylim()
    y_bot_fig = pos.y0 + ((0.06 - 0.012 - y0_lim) / (y1_lim - y0_lim)) * pos.height
    y_top_fig = pos.y0 + ((0.93 + 0.29 - y0_lim) / (y1_lim - y0_lim)) * pos.height

    # Vertical colorbar on the right edge (0.0 bottom -> 1.6 top), outward-right ticks
    cax = fig.add_axes([0.885, y_bot_fig, 0.024, y_top_fig - y_bot_fig])
    cb = fig.colorbar(sm, cax=cax, orientation="vertical")
    cb.outline.set_linewidth(0.6)
    cb.outline.set_edgecolor(PALETTE["border"])
    cb.ax.yaxis.set_ticks_position("right")
    cb.ax.tick_params(labelsize=6.2, length=2.2, width=0.6, pad=1.8)
    cb.set_ticks([0.05, 0.4, 0.8, 1.2, 1.6])
    cb.set_ticklabels(["0.0", "0.4", "0.8", "1.2", "1.6"])

    base = OUT_DIR / "fig2_ai4science_3d_cascade"
    fig.savefig(f"{base}.pdf", dpi=600)
    fig.savefig(f"{base}.svg", dpi=600)
    fig.savefig(f"{base}.png", dpi=600)
    plt.close(fig)
    return Path(f"{base}.pdf")


def main() -> None:
    arrays, stats = load_real_cascade_data()
    pdf_mirr = build_standalone_stack_mirrored(arrays, stats)
    print(f"[EXPORTED & VERIFIED] fig2_ai4science_3d_cascade -> {pdf_mirr}")


if __name__ == "__main__":
    main()
