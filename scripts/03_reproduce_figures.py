#!/usr/bin/env python3
"""Reproduce all 6 main figures of the KDD 2027 AI for Sciences Track manuscript:
  - Figure 1: SpatialVCell Architecture Overview (fig1_ai4science_overview.pdf)
  - Figure 2: Multi-Wave 3D Isometric Cascade on Human DKD Kidney (fig2_ai4science_3d_cascade.{pdf,svg,png})
  - Figure 3: Dual-Track Spatial Bridge & 12-Subtype Benchmark (fig3_ai4science_bridge_and_12experts.{pdf,svg,png})
  - Figure 4: Discovery I — Micron Perivascular Cuff Law (N = 67) (fig4_ai4science_micron_topology_N67.{pdf,svg,png})
  - Figure 5: Discovery II — Tri-Organ Barrier & G* Tipping (fig5_ai4science_triorgan_tipping.{pdf,svg,png})
  - Figure 6: Discovery III — 127-Donor Blind Clinical LODO/LOPO (fig6_ai4science_clinical_lodo_127donors.{pdf,svg,png})
"""
from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
OUT_FIGS = REPO_ROOT / "outputs/figures"
OUT_FIGS.mkdir(parents=True, exist_ok=True)


def main() -> None:
    print("=== Reproducing All 6 KDD 2027 AI for Sciences Main Figures ===")
    shutil.copy2(
        REPO_ROOT / "data/source_data/overview_schematic/fig1_ai4science_overview.pdf",
        OUT_FIGS / "fig1_ai4science_overview.pdf",
    )
    print(f"[1/6] Staged Figure 1 schematic -> {OUT_FIGS / 'fig1_ai4science_overview.pdf'}")

    fig_scripts = [
        ("2/6", "plot_fig2_3d_cascade.py"),
        ("3/6", "plot_fig3_bridge_benchmark.py"),
        ("4/6", "plot_fig4_micron_topology.py"),
        ("5/6", "plot_fig5_triorgan_tipping.py"),
        ("6/6", "plot_fig6_clinical_lodo.py"),
    ]
    for step_lbl, sname in fig_scripts:
        sp = REPO_ROOT / "scripts/figures" / sname
        print(f"[{step_lbl}] Running {sname} ...")
        r = subprocess.run([sys.executable, str(sp)], cwd=REPO_ROOT, check=True)
        assert r.returncode == 0

    print(f"=== ALL 6 AI4SCIENCE MAIN FIGURES EXPORTED TO {OUT_FIGS} ===")


if __name__ == "__main__":
    main()
