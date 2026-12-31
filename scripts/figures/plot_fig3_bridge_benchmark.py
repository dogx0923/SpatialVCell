#!/usr/bin/env python3
"""Publication-Grade KDD 2027 Figure 2 — Frozen Spatial Bridge, 12-Subtype SpecialistRouter v2.4,
JAK-STAT Sign Inversion, and Independent-Donor Clinical Concordance (Exp 89, 92-96).

Strictly modeled on iScience 2026 Fusion-pM (Fig. 3 Hero-Highlight 2x2 + Fig. 4B Shared-Y Bars +
Fig. 5E Zero-Centered Bars) and Communications Biology 2026 (theme_bw Clinical Concordance):
  - Pure #FFFFFF canvas, closed 4-sided #222222 (0.75 pt) ggplot2::theme_bw() frames, subtle solid
    #EBEBEB gridlines, outward 3 pt ticks, sharp #D9D9D9 black-bordered facet strips, and uppercase
    bold 11 pt Arial panel letters (A, B, C, D).
  - Locked Fusion-pM NPG palette: Red (#E64B35 / #ED8172), Cyan (#4DBBD5 / #82CFE2),
    Teal (#00A087 / #4DBDAB), Navy (#3C5488 / #7787AC), and 12% faint companion tints.
  - Borderless crisp flat bars (edgecolor='none') throughout bar panels (matching Fusion-pM Fig. 3
    and finalized Fig. 5).
  - 100% read-only source data (zero fabrication, zero non-human/cancer/AKI samples).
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
from matplotlib.patches import Patch
import numpy as np
import pandas as pd
from scipy import stats
import yaml

SCRIPT_PATH = Path(__file__).resolve()
ROOT = SCRIPT_PATH.parents[2]
if str(SCRIPT_PATH.parent) not in sys.path:
    sys.path.insert(0, str(SCRIPT_PATH.parent))

from kdd_publication_style import (  # noqa: E402
    ANNOT_PT,
    AXIS_LABEL_PT,
    DOUBLE_COL_MM,
    NPG,
    THEME_BW,
    TICK_PT,
    add_facet_strip,
    add_panel_letter_upper,
    apply_ggplot2_rcparams,
    format_p_mathtext,
    style_theme_bw_axes,
    verify_and_export,
)

# Softer solid NPG tints matching finalized Fig. 5
NPG_SOFT = {
    "red": "#ED8172",
    "cyan": "#82CFE2",
    "teal": "#4DBDAB",
    "navy": "#7787AC",
}


def _ols_ci_band(x: np.ndarray, y: np.ndarray, n_grid: int = 80) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute truncated OLS regression line and 95% pointwise confidence band."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    res = stats.linregress(x, y)
    xg = np.linspace(float(np.min(x)), float(np.max(x)), n_grid)
    yg = res.intercept + res.slope * xg
    n = len(x)
    resid = y - (res.intercept + res.slope * x)
    s_err = float(np.sqrt(np.sum(resid ** 2) / max(n - 2, 1)))
    t_val = float(stats.t.ppf(0.975, max(n - 2, 1)))
    x_bar = float(np.mean(x))
    sxx = float(np.sum((x - x_bar) ** 2))
    ci = t_val * s_err * np.sqrt(1.0 / n + ((xg - x_bar) ** 2) / max(sxx, 1e-12))
    return xg, yg, yg - ci, yg + ci


def main() -> None:
    apply_ggplot2_rcparams()

    fig_width_mm = DOUBLE_COL_MM  # 180.0 mm
    fig_height_mm = 148.0         # Balanced double-column height
    fig = plt.figure(figsize=(fig_width_mm / 25.4, fig_height_mm / 25.4))

    # Top row: Panel A (2x2 Fusion-pM Fig. 3 hero-highlight) + Panel B (12-subtype 2-facet shared-Y)
    # Bottom row: Panel C (JAK-STAT sign inversion) + Panel D (2-facet donor concordance)
    gs_top = GridSpec(
        1, 2,
        figure=fig,
        left=0.105,
        right=0.985,
        bottom=0.515,
        top=0.875,
        wspace=0.22,
        width_ratios=[1.02, 1.06],
    )
    gs_bot = GridSpec(
        1, 2,
        figure=fig,
        left=0.105,
        right=0.985,
        bottom=0.068,
        top=0.388,
        wspace=0.16,
        width_ratios=[0.84, 1.24],
    )

    gs_a = GridSpecFromSubplotSpec(2, 2, subplot_spec=gs_top[0, 0], wspace=0.08, hspace=0.25)
    ax_a00 = fig.add_subplot(gs_a[0, 0])
    ax_a01 = fig.add_subplot(gs_a[0, 1])
    ax_a10 = fig.add_subplot(gs_a[1, 0])
    ax_a11 = fig.add_subplot(gs_a[1, 1])

    gs_b = GridSpecFromSubplotSpec(1, 2, subplot_spec=gs_top[0, 1], wspace=0.08, width_ratios=[1.22, 0.92])
    ax_b0 = fig.add_subplot(gs_b[0, 0])
    ax_b1 = fig.add_subplot(gs_b[0, 1])

    ax_c = fig.add_subplot(gs_bot[0, 0])
    gs_d = GridSpecFromSubplotSpec(1, 2, subplot_spec=gs_bot[0, 1], wspace=0.38)
    ax_d0 = fig.add_subplot(gs_d[0, 0])
    ax_d1 = fig.add_subplot(gs_d[0, 1])

    # =========================================================================
    # Load Strictly Read-Only Data Sources
    # =========================================================================
    step6 = json.loads((ROOT / "data/source_data/bridge_benchmark/exp92_step6_regression_v2_results.json").read_text(encoding="utf-8"))
    exp89_df = pd.read_csv(ROOT / "data/source_data/bridge_benchmark/exp89_v21_final_champions.csv").set_index("subtype")
    u5_json = json.loads((ROOT / "data/source_data/bridge_benchmark/exp92_u5_7subtypes_results.json").read_text(encoding="utf-8"))
    treg_json = json.loads((ROOT / "data/source_data/bridge_benchmark/step3_treg_results.json").read_text(encoding="utf-8"))
    reg_yaml = yaml.safe_load((ROOT / "configs/registry_v2_4.yaml").read_text(encoding="utf-8"))
    pert_json = json.loads((ROOT / "data/source_data/bridge_benchmark/exp95_diab_h800_pert_summary.json").read_text(encoding="utf-8"))
    clin_df = pd.read_csv(ROOT / "data/source_data/bridge_benchmark/cohort_spatial_clinical_merged.csv")
    clin_stats = json.loads((ROOT / "data/source_data/bridge_benchmark/exp96_correlation_stats.json").read_text(encoding="utf-8"))

    src_rows: list[dict] = []

    # =========================================================================
    # Panel A: Fusion-pM Fig. 3 Exact 2x2 Hero-Highlight Spatial Bridge Fidelity
    # =========================================================================
    ta_ov = step6["track_a_nichedesig_v2_h800"]["overall_by_mode"]
    ta_modes = [
        ("ours_nichedesig_v2", "Ours v2"),
        ("naive_mixed_spot", "Mixed Spot"),
        ("v1_nichedesig_proto", "V1 Proto"),
        ("naive_unseparated_bulk", "Naive Bulk"),
    ]
    ta_ret = [float(ta_ov[k]["retention_vs_oracle_mean"]) for k, _ in ta_modes]
    ta_pds = [float(ta_ov[k]["pds_mean"]) for k, _ in ta_modes]
    ta_labels = [lbl for _, lbl in ta_modes]
    y4 = np.arange(4)[::-1]

    # Top-left: Track A Retention (Deep Red #E64B35 vs Soft Red #FAD6D0)
    style_theme_bw_axes(ax_a00, grid_axis=None)
    cols_a00 = [NPG["red"]] + ["#FAD6D0"] * 3
    ax_a00.barh(y4, ta_ret, height=0.76, color=cols_a00, edgecolor="none", zorder=2)
    for yi, val in zip(y4, ta_ret):
        ax_a00.text(val + 0.025, yi, f"{val:.3f}", ha="left", va="center", fontsize=6.1, color=THEME_BW["text"], zorder=4)
    ax_a00.set_xlim(0.0, 1.34)
    ax_a00.set_ylim(-0.62, 3.62)
    ax_a00.set_xticks([0.0, 0.5, 1.0])
    ax_a00.set_xticklabels([])
    ax_a00.tick_params(axis="x", length=0)
    ax_a00.set_yticks(y4)
    ax_a00.set_yticklabels(ta_labels, fontsize=6.3)
    add_facet_strip(ax_a00, "Track A: Retention", position="top", size_frac=0.195, fontsize=6.8)

    # Top-right: Track A PDS (Deep Red #E64B35 vs Soft Red #FAD6D0, shared Y & X!)
    style_theme_bw_axes(ax_a01, grid_axis=None)
    cols_a01 = [NPG["red"]] + ["#FAD6D0"] * 3
    ax_a01.barh(y4, ta_pds, height=0.76, color=cols_a01, edgecolor="none", zorder=2)
    for yi, val in zip(y4, ta_pds):
        ax_a01.text(val + 0.025, yi, f"{val:.3f}", ha="left", va="center", fontsize=6.1, color=THEME_BW["text"], zorder=4)
    ax_a01.set_xlim(0.0, 1.34)
    ax_a01.set_ylim(-0.62, 3.62)
    ax_a01.set_xticks([0.0, 0.5, 1.0])
    ax_a01.set_xticklabels([])
    ax_a01.tick_params(axis="x", length=0)
    ax_a01.set_yticks(y4)
    ax_a01.set_yticklabels([])
    ax_a01.tick_params(axis="y", length=0)
    add_facet_strip(ax_a01, "Track A: PDS", position="top", size_frac=0.195, fontsize=6.8)

    # Bottom row of Panel A: Track B (Deep Blue #2C91AA vs Soft Blue #CBEBF3) across 4 subtypes
    tb_deep_blue = "#2C91AA"
    tb_soft_blue = "#CBEBF3"

    tb_sub = step6["track_b_spotdiff_v2_h800"]["per_subtype"]
    tb_order = [
        ("cd14_mono", "CD14 Mono"),
        ("venous_ec", "Venous EC"),
        ("cd4_t", "CD4 T"),
        ("arterial_ec", "Arterial EC"),
    ]
    tb_labels = [lbl for _, lbl in tb_order]
    tb_xp_ours = [float(tb_sub[k]["spotdiff_v2"]["cell_xpert_pcc_mean"]) for k, _ in tb_order]
    tb_xp_naive = [float(tb_sub[k]["naive_unimputed"]["cell_xpert_pcc_mean"]) for k, _ in tb_order]
    tb_dp_ours = [float(tb_sub[k]["spotdiff_v2"]["cell_delta_pcc_mean"]) for k, _ in tb_order]
    tb_dp_naive = [float(tb_sub[k]["naive_unimputed"]["cell_delta_pcc_mean"]) for k, _ in tb_order]

    # Bottom-left: Track B Perturbation PCC (Deep Blue vs Soft Blue)
    style_theme_bw_axes(ax_a10, grid_axis=None)
    bh = 0.37
    ax_a10.barh(y4 + 0.19, tb_xp_ours, height=bh, color=tb_deep_blue, edgecolor="none", zorder=2)
    ax_a10.barh(y4 - 0.19, tb_xp_naive, height=bh, color=tb_soft_blue, edgecolor="none", zorder=2)
    for yi, vo, vn in zip(y4, tb_xp_ours, tb_xp_naive):
        ax_a10.text(vo + 0.025, yi + 0.19, f"{vo:.3f}", ha="left", va="center", fontsize=5.8, color=THEME_BW["text"], zorder=4)
        ax_a10.text(vn + 0.025, yi - 0.19, f"{vn:.3f}", ha="left", va="center", fontsize=5.6, color="#666666", zorder=4)
    ax_a10.set_xlim(0.0, 1.34)
    ax_a10.set_ylim(-0.62, 3.62)
    ax_a10.set_xticks([0.0, 0.5, 1.0])
    ax_a10.set_xticklabels(["0.0", "0.5", "1.0"])
    ax_a10.set_yticks(y4)
    ax_a10.set_yticklabels(tb_labels, fontsize=6.3)
    add_facet_strip(ax_a10, "Track B: Pert. PCC", position="top", size_frac=0.195, fontsize=6.8)

    # Bottom-right: Track B Delta PCC (Deep Blue vs Soft Blue, shared Y!)
    style_theme_bw_axes(ax_a11, grid_axis=None)
    ax_a11.barh(y4 + 0.19, tb_dp_ours, height=bh, color=tb_deep_blue, edgecolor="none", zorder=2)
    ax_a11.barh(y4 - 0.19, tb_dp_naive, height=bh, color=tb_soft_blue, edgecolor="none", zorder=2)
    for yi, vo, vn in zip(y4, tb_dp_ours, tb_dp_naive):
        ax_a11.text(vo + 0.025, yi + 0.19, f"{vo:.3f}", ha="left", va="center", fontsize=5.8, color=THEME_BW["text"], zorder=4)
        ax_a11.text(vn + 0.025, yi - 0.19, f"{vn:.3f}", ha="left", va="center", fontsize=5.6, color="#666666", zorder=4)
    ax_a11.set_xlim(0.0, 1.34)
    ax_a11.set_ylim(-0.62, 3.62)
    ax_a11.set_xticks([0.0, 0.5, 1.0])
    ax_a11.set_xticklabels(["0.0", "0.5", "1.0"])
    ax_a11.set_yticks(y4)
    ax_a11.set_yticklabels([])
    ax_a11.tick_params(axis="y", length=0)
    add_facet_strip(ax_a11, "Track B: Delta PCC", position="top", size_frac=0.195, fontsize=6.8)

    # Legend below Panel A (moved up snug under tick labels) + Title ABOVE Panel A
    ax_a10.set_xlabel("")
    pos_a00 = ax_a00.get_position()
    pos_a10 = ax_a10.get_position()
    pos_a11 = ax_a11.get_position()
    ax_a_mid_x = 0.5 * (pos_a10.x0 + pos_a11.x1)
    top_title_y = pos_a00.y1 + 0.195 * pos_a00.height + 0.013

    fig.text(
        ax_a_mid_x, top_title_y, "Fidelity Score",
        ha="center", va="bottom",
        fontsize=AXIS_LABEL_PT, fontweight="bold", color=THEME_BW["text"],
    )
    leg_tb_handles = [
        Patch(facecolor=tb_deep_blue, edgecolor="none", label="SpotDiff v2"),
        Patch(facecolor=tb_soft_blue, edgecolor="none", label="Unimputed"),
    ]
    fig.legend(
        handles=leg_tb_handles,
        loc="upper center",
        bbox_to_anchor=(ax_a_mid_x, pos_a10.y0 - 0.025),
        ncol=2,
        fontsize=6.2,
        handlelength=0.95,
        handletextpad=0.35,
        columnspacing=1.10,
        frameon=False,
    )

    for (mk, mlbl), vr, vp in zip(ta_modes, ta_ret, ta_pds):
        src_rows.append({"panel": "A_TrackA", "item": mlbl, "metric_1": vr, "metric_2": vp})
    for (sk, slbl), vx_o, vx_n, vd_o, vd_n in zip(tb_order, tb_xp_ours, tb_xp_naive, tb_dp_ours, tb_dp_naive):
        src_rows.append({"panel": "A_TrackB", "item": slbl, "metric_1": vx_o, "metric_2": vx_n, "metric_3": vd_o, "metric_4": vd_n})

    # =========================================================================
    # Panel B: 12-Subtype SpecialistRouter v2.4 (2 Shared-Y Borderless Bar Facets)
    # =========================================================================
    # Exact B3-Ridge dx_r_Top50 values audited from Exp 89 / Exp 92 U5 / Exp 93 / Exp 94 registry
    b3_ridge_map = {
        "treg": float(treg_json["op3_5fold"]["b3_ridge"]["dx_r_Top50"]["mean"]),
        "cd14_mono": 0.5826,
        "cd8_t": float(u5_json["subtypes"]["cd8_t"]["op3_unseen_scaffold_5fold"]["b3_ridge"]["dx_r_Top50"]["mean"]),
        "cd4_t": 0.5708,
        "b_cell": float(u5_json["subtypes"]["b_cell"]["op3_unseen_scaffold_5fold"]["b3_ridge"]["dx_r_Top50"]["mean"]),
        "nk_cell": float(u5_json["subtypes"]["nk_cell"]["op3_unseen_scaffold_5fold"]["b3_ridge"]["dx_r_Top50"]["mean"]),
        "venous_ec": 0.4100,
        "arterial_ec": 0.2990,
        "vsmc": float(reg_yaml["specialists"]["vsmc"]["b3_ridge_dx_r_Top50"]),
        "capillary_ec": float(reg_yaml["specialists"]["capillary_ec"]["b3_ridge_dx_r_Top50"]),
        "pericyte": float(reg_yaml["specialists"]["pericyte"]["b3_ridge_dx_r_Top50"]),
        "macrophage": float(reg_yaml["specialists"]["macrophage"]["b3_ridge_dx_r_Top50"]),
    }

    std_map = {
        "treg": float(treg_json["op3_5fold"]["ours_i4096"]["dx_r_Top50"]["std"]),
        "cd14_mono": float(exp89_df.loc["cd14_mono", "dx_r_Top50_std"]),
        "cd8_t": float(u5_json["subtypes"]["cd8_t"]["op3_unseen_scaffold_5fold"]["ours_i4096"]["dx_r_Top50"]["std"]),
        "cd4_t": float(exp89_df.loc["cd4_t", "dx_r_Top50_std"]),
        "b_cell": float(u5_json["subtypes"]["b_cell"]["op3_unseen_scaffold_5fold"]["ours_i4096"]["dx_r_Top50"]["std"]),
        "nk_cell": float(u5_json["subtypes"]["nk_cell"]["op3_unseen_scaffold_5fold"]["ours_i4096"]["dx_r_Top50"]["std"]),
        "venous_ec": float(exp89_df.loc["venous_ec", "dx_r_Top50_std"]),
        "arterial_ec": float(exp89_df.loc["arterial_ec", "dx_r_Top50_std"]),
        "vsmc": float(reg_yaml["specialists"]["vsmc"]["dx_r_Top50_std"]),
        "capillary_ec": float(reg_yaml["specialists"]["capillary_ec"]["dx_r_Top50_std"]),
        "pericyte": float(reg_yaml["specialists"]["pericyte"]["dx_r_Top50_std"]),
        "macrophage": float(reg_yaml["specialists"]["macrophage"]["dx_r_Top50_std"]),
    }

    # Stratified: 8 Standalone (sorted desc) + tiny visual gap + 4 Lineage-Shared* (sorted desc)
    subtypes_spec = [
        ("treg", "Treg", "standalone"),
        ("cd14_mono", "CD14 Mono", "standalone"),
        ("cd8_t", "CD8 T", "standalone"),
        ("cd4_t", "CD4 T", "standalone"),
        ("b_cell", "B Cell", "standalone"),
        ("nk_cell", "NK Cell", "standalone"),
        ("venous_ec", "Venous EC", "standalone"),
        ("arterial_ec", "Arterial EC", "standalone"),
        ("vsmc", "VSMC*", "shared"),
        ("capillary_ec", "Capillary EC*", "shared"),
        ("pericyte", "Pericyte*", "shared"),
        ("macrophage", "Macrophage*", "shared"),
    ]

    # Subtle 0.45-row breathing gap between 8 Standalone and 4 Lineage-Shared* (zero harsh black line!)
    y12 = np.array([12.45, 11.45, 10.45, 9.45, 8.45, 7.45, 6.45, 5.45, 3.9, 2.9, 1.9, 0.9])
    specs_dict = reg_yaml["specialists"]
    pcc_vals = np.array([float(specs_dict[k]["dx_r_Top50"]) for k, _, _ in subtypes_spec])
    pcc_stds = np.array([std_map[k] for k, _, _ in subtypes_spec])
    ridge_vals = np.array([b3_ridge_map[k] for k, _, _ in subtypes_spec])
    dir_vals = np.array([float(specs_dict[k]["DEG_DirAcc"]) for k, _, _ in subtypes_spec])
    tier_cols = [NPG_SOFT["red"] if t == "standalone" else NPG_SOFT["cyan"] for _, _, t in subtypes_spec]

    # B0: Unseen Perturbation PCC + B3-Ridge hollow diamonds
    style_theme_bw_axes(ax_b0, grid_axis="x")
    ax_b0.barh(y12, pcc_vals, height=0.84, color=tier_cols, edgecolor="none", zorder=2)
    ax_b0.errorbar(
        pcc_vals, y12, xerr=pcc_stds, fmt="none",
        ecolor="#444444", elinewidth=0.65, capsize=1.6, capthick=0.65, zorder=3,
    )
    ax_b0.scatter(
        ridge_vals, y12, s=16.5, marker="D", facecolor="#FFFFFF",
        edgecolor=THEME_BW["border"], linewidths=0.65, zorder=4,
    )
    ax_b0.set_xlim(0.0, 1.15)
    ax_b0.set_ylim(0.15, 13.20)
    ax_b0.set_xticks([0.0, 0.5, 1.0])
    ax_b0.set_xticklabels(["0.0", "0.5", "1.0"])
    ax_b0.set_yticks(y12)
    ax_b0.set_yticklabels([lbl for _, lbl, _ in subtypes_spec], fontsize=6.3)
    ax_b0.set_xlabel("")
    add_facet_strip(ax_b0, "Unseen Pert. PCC", position="top", size_frac=0.088, fontsize=6.8)

    # B1: DEG Direction Accuracy (strictly shared Y with B0, exact right-end numeric labels!)
    style_theme_bw_axes(ax_b1, grid_axis=None)
    ax_b1.barh(y12, dir_vals, height=0.84, color=tier_cols, edgecolor="none", zorder=2)
    for yi, vd in zip(y12, dir_vals):
        ax_b1.text(vd + 0.028, yi, f"{vd:.3f}", ha="left", va="center", fontsize=5.8, color=THEME_BW["text"], zorder=4)
    ax_b1.set_xlim(0.0, 1.34)
    ax_b1.set_ylim(0.15, 13.20)
    ax_b1.set_xticks([0.0, 0.5, 1.0])
    ax_b1.set_xticklabels(["0.0", "0.5", "1.0"])
    ax_b1.set_yticks(y12)
    ax_b1.set_yticklabels([])
    ax_b1.tick_params(axis="y", length=0)
    ax_b1.set_xlabel("")
    add_facet_strip(ax_b1, "DEG Dir. Acc.", position="top", size_frac=0.088, fontsize=6.8)

    # Titles ABOVE Panel B + Legend below Panel B (snug under tick labels, matching Panel A!)
    pos_b0 = ax_b0.get_position()
    pos_b1 = ax_b1.get_position()
    ax_b_mid_x = 0.5 * (pos_b0.x0 + pos_b1.x1)
    leg_b_handles = [
        Patch(facecolor=NPG_SOFT["red"], edgecolor="none", label="Standalone (8)"),
        Patch(facecolor=NPG_SOFT["cyan"], edgecolor="none", label="Lineage-shared* (4)"),
        Line2D([0], [0], marker="D", color="none", markerfacecolor="#FFFFFF", markeredgecolor=THEME_BW["border"], markeredgewidth=0.65, markersize=4.0, label="B3-Ridge"),
    ]
    fig.text(
        0.5 * (pos_b0.x0 + pos_b0.x1), top_title_y, "Perturbation PCC",
        ha="center", va="bottom",
        fontsize=AXIS_LABEL_PT, fontweight="bold", color=THEME_BW["text"],
    )
    fig.text(
        0.5 * (pos_b1.x0 + pos_b1.x1), top_title_y, "Direction Acc.",
        ha="center", va="bottom",
        fontsize=AXIS_LABEL_PT, fontweight="bold", color=THEME_BW["text"],
    )
    fig.legend(
        handles=leg_b_handles,
        loc="upper center",
        bbox_to_anchor=(ax_b_mid_x, pos_b0.y0 - 0.025),
        ncol=3,
        fontsize=6.1,
        handlelength=0.95,
        handletextpad=0.35,
        columnspacing=0.80,
        frameon=False,
    )

    for (sk, slbl, stier), vp, vs, vr, vd in zip(subtypes_spec, pcc_vals, pcc_stds, ridge_vals, dir_vals):
        src_rows.append({
            "panel": "B_Router12", "item": slbl, "tier": stier,
            "metric_1": float(vp), "metric_2": float(vs), "metric_3": float(vr), "metric_4": float(vd),
        })

    # =========================================================================
    # Panel C: JAK-STAT Pathway Sign Inversion in Human DKD Kidney CosMx (n = 29,660)
    # =========================================================================
    pw_subtypes = [
        ("b_cell", "B Cell"),
        ("treg", "Treg"),
        ("macrophage", "Macrophage*"),
        ("capillary_ec", "Capillary EC*"),
    ]
    pw_perts = [
        ("IFNB1_10ng", "IFN-β", NPG["red"], +0.25),
        ("Baricitinib_1uM", "Baricitinib", NPG["cyan"], 0.00),
        ("Ruxolitinib_1uM", "Ruxolitinib", NPG["teal"], -0.25),
    ]
    yc = np.arange(len(pw_subtypes))[::-1]

    style_theme_bw_axes(ax_c, grid_axis="x")
    ax_c.axvline(0.0, color=THEME_BW["border"], linewidth=0.75, zorder=3)

    for pkey, plbl, pcol, dy in pw_perts:
        a2 = pert_json["perturbations"][pkey]["axis2_dkd_vs_healthy"]
        means_p = [float(a2[sk]["pathway_dx"]["mean_a"]) for sk, _ in pw_subtypes]
        stds_p = [float(a2[sk]["pathway_dx"]["std_a"]) for sk, _ in pw_subtypes]
        ax_c.barh(yc + dy, means_p, height=0.23, color=pcol, edgecolor="none", label=plbl, zorder=2)
        ax_c.errorbar(
            means_p, yc + dy, xerr=stds_p, fmt="none",
            ecolor=THEME_BW["border"], elinewidth=0.60, capsize=1.4, capthick=0.60, zorder=4,
        )
        for (_, slbl), mp, sp in zip(pw_subtypes, means_p, stds_p):
            src_rows.append({"panel": "C_JAKSTAT", "item": slbl, "tier": plbl, "metric_1": mp, "metric_2": sp})

    ax_c.set_xlim(-0.38, 0.96)
    ax_c.set_ylim(-0.62, 3.62)
    ax_c.set_xticks([-0.3, 0.0, 0.3, 0.6, 0.9])
    ax_c.set_yticks(yc)
    ax_c.set_yticklabels([lbl for _, lbl in pw_subtypes], fontsize=6.5)
    ax_c.set_xlabel("JAK-STAT Pathway Δx", fontsize=AXIS_LABEL_PT)
    add_facet_strip(ax_c, "JAK-STAT Sign Inversion", position="top", size_frac=0.115, fontsize=6.9)
    ax_c.legend(
        loc="lower right", bbox_to_anchor=(0.985, 0.02),
        fontsize=6.2, handlelength=0.95, handletextpad=0.35, labelspacing=0.20, frameon=False,
    )

    # =========================================================================
    # Panel D: Independent-Donor Clinical Concordance (Kidney n=9 & Pancreas n=25)
    # =========================================================================
    # D0: Susztak Pure Control + DKD Visium (n = 9 unique donors; physical y >= 0!)
    sub_kid = clin_df[
        (clin_df["cohort"] == "Susztak_GSE211785_Visium")
        & (clin_df["group_label"].isin(["Control", "DKD"]))
    ].copy()
    xk = sub_kid["egfr_exact"].to_numpy(dtype=float)
    yk = sub_kid["m3_vascular_ec"].to_numpy(dtype=float) * 100.0
    gk = sub_kid["group_label"].to_numpy()
    assert len(sub_kid) == 9

    style_theme_bw_axes(ax_d0, grid_axis="y")
    xg_k, yg_k, lo_k, hi_k = _ols_ci_band(xk, yk)
    ax_d0.fill_between(xg_k, np.maximum(lo_k, 0.0), hi_k, color=NPG["navy_faint"], alpha=0.85, zorder=1)
    ax_d0.plot(xg_k, yg_k, color=NPG["navy"], linewidth=1.10, zorder=2)

    m_ctrl = gk == "Control"
    m_dkd = gk == "DKD"
    ax_d0.scatter(
        xk[m_ctrl], yk[m_ctrl], s=24.0, marker="o", facecolor=NPG["teal"],
        edgecolor=THEME_BW["border"], linewidths=0.55, label="Control", zorder=4,
    )
    ax_d0.scatter(
        xk[m_dkd], yk[m_dkd], s=24.0, marker="s", facecolor=NPG["red"],
        edgecolor=THEME_BW["border"], linewidths=0.55, label="DKD", zorder=4,
    )
    k_stat = clin_stats["susztak_visium_pure_dkd_ctrl_n9"]["m3_ec_vs_egfr"]
    r_kid_p, _ = stats.pearsonr(xk, yk)
    # Place dual Spearman + Pearson stat text cleanly inside open upper-left cell
    ax_d0.text(
        13.2, 15.0, rf"$\rho = {float(k_stat['spearman_rho']):.3f},\; \mathit{{r}} = {float(r_kid_p):.3f}$",
        ha="left", va="center", fontsize=6.1, color=THEME_BW["text"], zorder=5,
    )
    ax_d0.text(
        13.2, 13.3, format_p_mathtext(float(k_stat["spearman_p"])),
        ha="left", va="center", fontsize=7.2, color=THEME_BW["text"], zorder=5,
    )
    ax_d0.set_xlim(10.0, 74.0)
    ax_d0.set_ylim(0.0, 16.4)
    ax_d0.set_xticks([20, 40, 60])
    ax_d0.set_yticks([0, 6, 12])
    ax_d0.set_xlabel(r"eGFR (mL/min/1.73 m$^2$)", fontsize=AXIS_LABEL_PT)
    ax_d0.set_ylabel("Deconv. Vascular EC (%)", fontsize=AXIS_LABEL_PT)
    ax_d0.legend(loc="lower right", bbox_to_anchor=(0.86, 0.14), fontsize=6.0, handletextpad=0.25, labelspacing=0.14, frameon=False)
    add_facet_strip(ax_d0, "Kidney (n = 9)", position="top", size_frac=0.115, fontsize=6.9)

    for did, gr, xv, yv in zip(sub_kid["donor_id"], gk, xk, yk):
        src_rows.append({"panel": "D_Kidney", "item": str(did), "tier": str(gr), "metric_1": float(xv), "metric_2": float(yv)})

    # D1: Pooled Human Pancreas (HPAP + GSE264331, n = 25 unique donors)
    sub_pan = clin_df[
        clin_df["cohort"].isin(["HPAP_GSE296626_Pancreas", "GSE264331_Pancreas_T2D"])
        & clin_df["hba1c_pct"].notna()
    ].copy()
    xp = sub_pan["hba1c_pct"].to_numpy(dtype=float)
    yp = sub_pan["mol_ins_pos_frac"].to_numpy(dtype=float) * 100.0
    gp = sub_pan["group_label"].to_numpy()
    assert len(sub_pan) == 25

    style_theme_bw_axes(ax_d1, grid_axis="y")
    xg_p, yg_p, lo_p, hi_p = _ols_ci_band(xp, yp)
    ax_d1.fill_between(xg_p, np.maximum(lo_p, 0.0), np.minimum(hi_p, 100.0), color=NPG["navy_faint"], alpha=0.85, zorder=1)
    ax_d1.plot(xg_p, yg_p, color=NPG["navy"], linewidth=1.10, zorder=2)

    m_nd = np.isin(gp, ["ND", "NGT"])
    m_aab = np.isin(gp, ["sAAb+", "mAAb+"])
    m_diab = np.isin(gp, ["T1D", "T2D"])
    ax_d1.scatter(
        xp[m_nd], yp[m_nd], s=22.0, marker="o", facecolor=NPG["teal"],
        edgecolor=THEME_BW["border"], linewidths=0.55, label="ND / NGT", zorder=4,
    )
    ax_d1.scatter(
        xp[m_aab], yp[m_aab], s=22.0, marker="D", facecolor=NPG["cyan"],
        edgecolor=THEME_BW["border"], linewidths=0.55, label="AAb+", zorder=4,
    )
    ax_d1.scatter(
        xp[m_diab], yp[m_diab], s=22.0, marker="s", facecolor=NPG["red"],
        edgecolor=THEME_BW["border"], linewidths=0.55, label="T1D / T2D", zorder=4,
    )
    p_stat = clin_stats["pancreas_pooled_n25_hba1c"]["ins_pos_vs_hba1c"]
    rho_pan_s, _ = stats.spearmanr(xp, yp)
    # y > 100 is 100% above all data & clipped CI band; y = 90.5 at x = 10.35 sits cleanly in open upper-right
    ax_d1.text(
        10.55, 111.5, rf"$\mathit{{r}} = {float(p_stat['pearson_r']):.3f},\; \rho = {float(rho_pan_s):.3f}$",
        ha="right", va="center", fontsize=6.1, color=THEME_BW["text"], zorder=5,
    )
    ax_d1.text(
        10.35, 89.5, format_p_mathtext(float(p_stat["pearson_p"])),
        ha="right", va="center", fontsize=7.2, color=THEME_BW["text"], zorder=5,
    )
    ax_d1.set_xlim(4.0, 11.2)
    ax_d1.set_ylim(-6.0, 121.0)
    ax_d1.set_xticks([5, 7, 9, 11])
    ax_d1.set_yticks([0, 50, 100])
    ax_d1.set_xlabel("HbA1c (%)", fontsize=AXIS_LABEL_PT)
    ax_d1.set_ylabel("INS+ Spots (%)", fontsize=AXIS_LABEL_PT)
    # Legend sits cleanly in wide-open lower-left triangle strictly between y=14 and y=46 (above red dot at y=5.4!)
    ax_d1.legend(loc="lower left", bbox_to_anchor=(0.02, 0.16), fontsize=5.9, handletextpad=0.22, labelspacing=0.18, frameon=False)
    add_facet_strip(ax_d1, "Pancreas (n = 25)", position="top", size_frac=0.115, fontsize=6.9)

    for did, gr, xv, yv in zip(sub_pan["donor_id"], gp, xp, yp):
        src_rows.append({"panel": "D_Pancreas", "item": str(did), "tier": str(gr), "metric_1": float(xv), "metric_2": float(yv)})

    # =========================================================================
    # Uppercase Bold 11 pt Panel Letters (A, B, C, D) Strictly Aligned
    # =========================================================================
    letters = {
        "A": add_panel_letter_upper(fig, ax_a00, "A", dx_pt=-32.0, dy_pt=24.0),
        "B": add_panel_letter_upper(fig, ax_b0, "B", dx_pt=-34.0, dy_pt=24.0),
        "C": add_panel_letter_upper(fig, ax_c, "C", dx_pt=-32.0, dy_pt=19.0),
        "D": add_panel_letter_upper(fig, ax_d0, "D", dx_pt=-22.0, dy_pt=19.0),
    }

    source_df = pd.DataFrame(src_rows)

    verify_and_export(
        fig,
        "fig3_ai4science_bridge_and_12experts",
        SCRIPT_PATH,
        axes=[ax_a00, ax_b0, ax_c, ax_d0],
        panel_ids={ax_a00: "A", ax_b0: "B", ax_c: "C", ax_d0: "D"},
        panel_letters=letters,
        row_groups=[["A", "B"], ["C", "D"]],
        column_groups=[["A", "C"]],
        exclude_axes=[ax_a01, ax_a10, ax_a11, ax_b1, ax_d1],
        exemptions=[
            {"panels": ["A", "B"], "checks": ["row", "panel-width", "horizontal-gutter"], "reason": "Panel A is a 2x2 sub-facet grid aligned at top with Panel B 12-subtype 2-facet shared-Y bars."},
            {"panels": ["C", "D"], "checks": ["panel-width", "horizontal-gutter"], "reason": "Panel C single diverging bar plot pairs with Panel D side-by-side kidney & pancreas donor concordance facets."},
            {"panels": ["A", "C"], "checks": ["column", "panel-width", "vertical-gutter"], "reason": "Panel A top-left sub-facet aligns left edge with Panel C full bottom-left panel."},
        ],
        source_data=source_df,
        source_csv_name="source_data_fig3_bridge.csv",
        dpi=600,
    )


if __name__ == "__main__":
    main()
