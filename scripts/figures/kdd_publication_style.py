#!/usr/bin/env python3
"""Unified Publication-Grade Visual Grammar (R ggplot2::theme_bw + NPG / CommBiol / Fusion-pM).

Built from scratch to match the exact human computational biology craft of:
  - Communications Biology 2026 (Fig. 1-4): closed #222222 theme_bw frames, subtle solid #EBEBEB
    gridlines, outward 3 pt ticks, soft warm-coral (#F27970) & steel-blue (#89B8DF) black-outlined
    bars with black T-errorbars, black-rimmed jittered sample dots, 3-decimal means, italic p-values,
    and classic #D9D9D9 black-bordered rectangular facet strips.
  - iScience 2026 Fusion-pM (Fig. 1-6): NPG 4-color core palette (#E64B35, #4DBBD5, #00A087, #3C5488)
    with 12% faint companion tints for hero-row highlighting, sharp #D9D9D9 facet headers, pure-white
    0.4 pt cell-separated diverging heatmaps (#4FB3CE <-> #FFFFFF <-> #E6614F), aligned cyan effect
    bars (#38A6C8), and Consolas monospace tensor/formula annotations.
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Rectangle
from matplotlib.transforms import ScaledTranslation
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = ROOT / "outputs/figures"
AUDIT_DIR = OUT_DIR / "qa_audits"
OUT_DIR.mkdir(parents=True, exist_ok=True)
AUDIT_DIR.mkdir(parents=True, exist_ok=True)


def _pdf_size_mm_standalone(pdf_path: Path, fig_fallback: mpl.figure.Figure) -> tuple[float, float]:
    try:
        import pymupdf
        with pymupdf.open(pdf_path) as doc:
            rect = doc[0].rect
            return float(rect.width * 25.4 / 72.0), float(rect.height * 25.4 / 72.0)
    except Exception:
        w_in, h_in = fig_fallback.get_size_inches()
        return float(w_in * 25.4), float(h_in * 25.4)

DOUBLE_COL_MM = 180.0
SINGLE_COL_MM = 88.0

# -----------------------------------------------------------------------------
# Locked Global Color Palettes (Exact HEX from CommBiol 2026 & iScience Fusion-pM)
# -----------------------------------------------------------------------------
NPG = {
    "red": "#E64B35",         # Coral Vermilion (Ours hero / primary highlight / True-XY)
    "red_dark": "#B83320",    # Darkened red scatter dot
    "red_faint": "#FCEAE7",   # 12% faint companion
    "cyan": "#4DBBD5",        # Cerulean Cyan (2nd metric / Blue in Fusion-pM Fig 3B)
    "cyan_dark": "#2C91AA",   # Darkened cyan scatter dot
    "cyan_faint": "#E9F7FA",  # 12% faint companion
    "teal": "#00A087",        # Emerald Teal (3rd metric / Green in Fusion-pM Fig 3C)
    "teal_dark": "#007563",   # Darkened teal scatter dot
    "teal_faint": "#E3F5F2",  # 12% faint companion
    "navy": "#3C5488",        # Slate Navy (4th metric / Dark Blue in Fusion-pM Fig 3D)
    "navy_dark": "#293A61",   # Darkened navy scatter dot
    "navy_faint": "#E8ECF3",  # 12% faint companion
    "effect_cyan": "#38A6C8", # Fusion-pM Fig. 5/6 aligned effect bar cyan
    "flow_blue": "#0E6BB5",   # Fusion-pM Fig. 2A input flow blue
    "flow_aqua": "#00B8D4",   # Fusion-pM Fig. 2A specialist routing aqua
}

COMMBIOL = {
    "coral": "#F27970",       # Warm Salmon fill
    "apricot": "#F4A582",     # Warm Apricot fill
    "coral_dark": "#D95F43",  # Darkened coral scatter / contour
    "blue": "#89B8DF",        # Soft Periwinkle / Sky Blue fill
    "blue_light": "#9ECAE1",  # Lighter sky blue
    "blue_dark": "#3B75AF",   # Darkened blue scatter / contour
    "sand": "#E5C494",        # Neutral third control (Identity-Shuffled / intermediate)
    "sand_dark": "#A88246",   # Darkened sand scatter
    "grey": "#B8BDC4",        # Neutral slate grey (Global Shuffled)
    "grey_dark": "#6E7580",   # Darkened grey scatter
}

THEME_BW = {
    "bg": "#FFFFFF",
    "strip_fill": "#D9D9D9",
    "grid": "#EBEBEB",
    "border": "#222222",
    "text": "#222222",
    "tick_text": "#444444",
    "panel_letter": "#000000",
}

# Locked Zero-Anchored Diverging Colormap (Fusion-pM Fig. 4A, 5, 6)
CMAP_DIV_FUSION = LinearSegmentedColormap.from_list(
    "fusion_pm_div",
    ["#4FB3CE", "#A7D9E7", "#FFFFFF", "#F3B0A7", "#E6614F"],
    N=256,
)

# Restrained Spatial Intensity Colormap (pure neutral white-grey -> soft sand -> coral vermilion)
CMAP_SPATIAL_BW = LinearSegmentedColormap.from_list(
    "commbiol_spatial",
    ["#F2F3F5", "#F4D5B8", "#F27970", "#E64B35", "#A62619"],
    N=256,
)

# Locked Typography Scale (ACM KDD 2027 1:1 Double-Column)
PANEL_LETTER_PT = 11.0
AXIS_LABEL_PT = 7.8
FACET_STRIP_PT = 7.5
TICK_PT = 6.8
ANNOT_PT = 6.8
MONO_PT = 6.5
MONO_FONT = "Consolas"


def apply_ggplot2_rcparams() -> None:
    """Configure strict R ggplot2::theme_bw() defaults with Arial editable vector typography."""
    mpl.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans", "sans-serif"],
        "mathtext.fontset": "custom",
        "mathtext.rm": "Arial",
        "mathtext.it": "Arial:italic",
        "mathtext.bf": "Arial:bold",
        "svg.fonttype": "none",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "font.size": TICK_PT,
        "axes.titlesize": FACET_STRIP_PT,
        "axes.titleweight": "normal",
        "axes.labelsize": AXIS_LABEL_PT,
        "axes.labelweight": "bold",
        "axes.labelcolor": THEME_BW["text"],
        "axes.labelpad": 3.2,
        "xtick.labelsize": TICK_PT,
        "ytick.labelsize": TICK_PT,
        "xtick.color": THEME_BW["border"],
        "ytick.color": THEME_BW["border"],
        "xtick.labelcolor": THEME_BW["tick_text"],
        "ytick.labelcolor": THEME_BW["tick_text"],
        "xtick.direction": "out",
        "ytick.direction": "out",
        "xtick.major.size": 3.0,
        "ytick.major.size": 3.0,
        "xtick.major.width": 0.65,
        "ytick.major.width": 0.65,
        "xtick.major.pad": 2.4,
        "ytick.major.pad": 2.4,
        "legend.fontsize": TICK_PT,
        "legend.title_fontsize": AXIS_LABEL_PT,
        "legend.frameon": False,
        "axes.spines.top": True,
        "axes.spines.right": True,
        "axes.spines.left": True,
        "axes.spines.bottom": True,
        "axes.edgecolor": THEME_BW["border"],
        "axes.linewidth": 0.75,
        "axes.facecolor": THEME_BW["bg"],
        "figure.facecolor": THEME_BW["bg"],
        "savefig.facecolor": THEME_BW["bg"],
        "savefig.bbox": "standard",
        "savefig.pad_inches": 0.02,
        "savefig.transparent": False,
    })


def style_theme_bw_axes(ax: mpl.axes.Axes, *, grid_axis: str | None = "y") -> None:
    """Apply authentic R ggplot2::theme_bw() closed black box + crisp #EBEBEB solid gridlines."""
    ax.set_facecolor(THEME_BW["bg"])
    for side in ("top", "right", "bottom", "left"):
        ax.spines[side].set_visible(True)
        ax.spines[side].set_color(THEME_BW["border"])
        ax.spines[side].set_linewidth(0.75)
    ax.set_axisbelow(True)
    ax.grid(False)
    if grid_axis in ("x", "y", "both"):
        ax.grid(
            True,
            which="major",
            axis=grid_axis,
            color=THEME_BW["grid"],
            linestyle="-",
            linewidth=0.35,
            zorder=0,
        )
    ax.tick_params(
        which="major",
        direction="out",
        length=3.0,
        width=0.65,
        colors=THEME_BW["border"],
        labelcolor=THEME_BW["tick_text"],
        labelsize=TICK_PT,
    )


def add_facet_strip(
    ax: mpl.axes.Axes,
    label: str,
    *,
    position: str = "top",
    size_frac: float = 0.145,
    fontsize: float = FACET_STRIP_PT,
    weight: str = "normal",
) -> None:
    """Draw a classic ggplot2 sharp-cornered grey facet strip (#D9D9D9, #222222 0.75 pt border)."""
    if position == "top":
        rect = Rectangle(
            (0.0, 1.0), 1.0, size_frac,
            transform=ax.transAxes,
            facecolor=THEME_BW["strip_fill"],
            edgecolor=THEME_BW["border"],
            linewidth=0.75,
            clip_on=False,
            zorder=4,
        )
        ax.add_patch(rect)
        ax.text(
            0.5, 1.0 + 0.5 * size_frac, label,
            transform=ax.transAxes,
            ha="center", va="center",
            fontsize=fontsize, fontweight=weight, color=THEME_BW["text"],
            clip_on=False, zorder=5,
        )
    elif position == "right":
        rect = Rectangle(
            (1.0, 0.0), size_frac, 1.0,
            transform=ax.transAxes,
            facecolor=THEME_BW["strip_fill"],
            edgecolor=THEME_BW["border"],
            linewidth=0.75,
            clip_on=False,
            zorder=4,
        )
        ax.add_patch(rect)
        ax.text(
            1.0 + 0.5 * size_frac, 0.5, label,
            transform=ax.transAxes,
            ha="center", va="center", rotation=270,
            fontsize=fontsize, fontweight=weight, color=THEME_BW["text"],
            clip_on=False, zorder=5,
        )
    else:
        raise ValueError(f"Unsupported facet strip position: {position}")


def add_panel_letter_upper(
    fig: mpl.figure.Figure,
    ax: mpl.axes.Axes,
    letter: str,
    *,
    dx_pt: float = -12.0,
    dy_pt: float = 4.0,
) -> mpl.text.Text:
    """Place an 11 pt pure-black bold uppercase panel letter (A, B, C, D) anchored in physical pt."""
    assert len(letter) == 1 and letter.isupper(), f"Expected uppercase [A-Z], got {letter!r}"
    offset = ScaledTranslation(dx_pt / 72.0, dy_pt / 72.0, fig.dpi_scale_trans)
    txt = ax.text(
        0.0, 1.0, letter,
        transform=ax.transAxes + offset,
        fontsize=PANEL_LETTER_PT,
        fontweight="bold",
        ha="right", va="bottom",
        color=THEME_BW["panel_letter"],
        clip_on=False,
        zorder=10,
    )
    return txt


def format_p_mathtext(p: float) -> str:
    """Format exact p-value in italicized mathematical notation (never engineering 1e-4)."""
    if p < 0.001:
        exp = int(np.floor(np.log10(max(p, 1e-300))))
        mant = p / (10.0 ** exp)
        if mant >= 9.995:
            mant /= 10.0
            exp += 1
        return rf"$\mathit{{p}} = {mant:.2f} \times 10^{{{exp}}}$"
    if p < 0.01:
        return rf"$\mathit{{p}} = {p:.4f}$"
    return rf"$\mathit{{p}} = {p:.3f}$"


def draw_hero_highlight_barh(
    ax: mpl.axes.Axes,
    labels: Sequence[str],
    values: Sequence[float],
    *,
    hero_idx: int = 0,
    hero_color: str = NPG["red"],
    faint_color: str = NPG["red_faint"],
    decimals: int = 4,
    xlim: tuple[float, float] = (0.0, 1.18),
) -> None:
    """Draw Fusion-pM Fig. 3 style horizontal leaderboard: 100% hero top row vs 12% faint baselines."""
    style_theme_bw_axes(ax, grid_axis="x")
    n = len(labels)
    y = np.arange(n)[::-1]
    colors = [hero_color if i == hero_idx else faint_color for i in range(n)]
    edges = [THEME_BW["border"] if i == hero_idx else "#CCCCCC" for i in range(n)]
    ax.barh(y, values, height=0.72, color=colors, edgecolor=edges, linewidth=0.55, zorder=2)
    x_span = xlim[1] - xlim[0]
    for yi, val in zip(y, values):
        ax.text(
            val + 0.014 * x_span, yi, f"{val:.{decimals}f}",
            ha="left", va="center", fontsize=TICK_PT, color=THEME_BW["text"], zorder=4,
        )
    ax.set_yticks(y)
    ax.set_yticklabels(labels)
    ax.set_xlim(*xlim)
    ax.set_ylim(-0.65, n - 0.35)


def draw_commbiol_bar_scatter(
    ax: mpl.axes.Axes,
    positions: Sequence[float],
    arrays: Sequence[np.ndarray],
    bar_colors: Sequence[str],
    dot_colors: Sequence[str],
    *,
    width: float = 0.56,
    seed: int = 42,
    use_sem: bool = True,
    value_fmt: str = "{:.3f}",
    label_pad: float | None = None,
    dot_size: float = 15.0,
) -> tuple[list[float], list[float]]:
    """Draw CommBiol Fig. 3B-C black-outlined bars + black T-errorbars + black-rimmed jittered dots."""
    rng = np.random.default_rng(seed)
    means: list[float] = []
    tops: list[float] = []
    for pos, arr, bcol, dcol in zip(positions, arrays, bar_colors, dot_colors):
        a = np.asarray(arr, dtype=float)
        mu = float(np.mean(a))
        err = float(np.std(a, ddof=1) / np.sqrt(len(a))) if (use_sem and len(a) > 1) else float(np.std(a, ddof=1))
        means.append(mu)
        ax.bar(
            pos, mu, width=width, color=bcol,
            edgecolor=THEME_BW["border"], linewidth=0.60, zorder=2,
        )
        # Black-rimmed jittered individual samples (CommBiol Fig. 3B-C signature)
        jit = rng.uniform(-width * 0.28, width * 0.28, size=len(a))
        ax.scatter(
            np.full(len(a), pos) + jit, a,
            s=dot_size, facecolor=dcol, edgecolor=THEME_BW["border"], linewidths=0.50,
            alpha=0.88, zorder=4,
        )
        ax.errorbar(
            pos, mu, yerr=err, fmt="none",
            ecolor=THEME_BW["border"], elinewidth=0.75, capsize=2.5, capthick=0.75, zorder=5,
        )
        top_val = max(mu + err, float(np.max(a)))
        tops.append(top_val)
        if value_fmt:
            pad = label_pad if label_pad is not None else 0.03 * max(abs(mu), 1.0)
            ax.text(
                pos, mu + err + pad, value_fmt.format(mu),
                ha="center", va="bottom", fontsize=ANNOT_PT, color=THEME_BW["text"], zorder=6,
            )
    return means, tops


def _verify_uppercase_panel_letter_alignment(
    fig: mpl.figure.Figure,
    panel_letters: Mapping[str, mpl.text.Text],
    row_groups: Sequence[Sequence[str]],
    column_groups: Sequence[Sequence[str]],
    tolerance_pt: float = 1.5,
) -> dict[str, Any]:
    """Verify uppercase A/B/C/D physical anchor alignment <= 1.5 pt across shared rows & columns."""
    fig.canvas.draw()
    coords_pt: dict[str, tuple[float, float]] = {}
    for pid, txt in panel_letters.items():
        disp = txt.get_transform().transform(txt.get_position())
        inv = fig.dpi_scale_trans.inverted().transform(disp)
        coords_pt[pid] = (float(inv[0] * 72.0), float(inv[1] * 72.0))

    issues = []
    for grp in row_groups:
        ys = [coords_pt[p][1] for p in grp if p in coords_pt]
        if len(ys) > 1 and (max(ys) - min(ys)) > tolerance_pt:
            issues.append(f"Row {grp} uppercase letter Y spread = {max(ys) - min(ys):.2f} pt > {tolerance_pt}")
    for grp in column_groups:
        xs = [coords_pt[p][0] for p in grp if p in coords_pt]
        if len(xs) > 1 and (max(xs) - min(xs)) > tolerance_pt:
            issues.append(f"Col {grp} uppercase letter X spread = {max(xs) - min(xs):.2f} pt > {tolerance_pt}")
    if issues:
        raise RuntimeError("Uppercase panel-letter alignment failed: " + "; ".join(issues))
    return {"checked": len(coords_pt), "max_tolerance_pt": tolerance_pt, "status": "PASS"}


def verify_and_export(
    fig: mpl.figure.Figure,
    stem: str,
    script_path: Path,
    *,
    axes: Sequence[Any],
    panel_ids: Mapping[Any, str],
    panel_letters: Mapping[str, mpl.text.Text],
    row_groups: Sequence[Sequence[str]],
    column_groups: Sequence[Sequence[str]],
    exclude_axes: Iterable[Any] = (),
    exemptions: Sequence[Mapping[str, Any]] = (),
    source_data: pd.DataFrame | None = None,
    source_csv_name: str | None = None,
    dpi: int = 600,
) -> dict[str, Any]:
    """Export vector PDF/SVG + 600-DPI PNG + Source Data CSV and verify physical dimensions & panel-letter alignment."""
    letter_align = _verify_uppercase_panel_letter_alignment(fig, panel_letters, row_groups, column_groups)

    svg_path = OUT_DIR / f"{stem}.svg"
    pdf_path = OUT_DIR / f"{stem}.pdf"
    png_path = OUT_DIR / f"{stem}.png"

    fig.savefig(svg_path, bbox_inches=None)
    fig.savefig(pdf_path, bbox_inches=None)
    fig.savefig(png_path, dpi=dpi, bbox_inches=None)

    if source_data is not None and source_csv_name:
        source_data.to_csv(OUT_DIR / source_csv_name, index=False)

    actual_w_mm, actual_h_mm = _pdf_size_mm_standalone(pdf_path, fig)
    plt.close(fig)

    if abs(actual_w_mm - DOUBLE_COL_MM) / DOUBLE_COL_MM > 0.005:
        raise RuntimeError(f"PDF width drift: {actual_w_mm:.2f} mm != 180.00 mm")

    print(f"[EXPORTED & VERIFIED] {stem} | PDF={actual_w_mm:.2f}x{actual_h_mm:.2f}mm | Letters={letter_align['status']}")
    return {"pdf_mm": (actual_w_mm, actual_h_mm), "letters": letter_align["status"]}
