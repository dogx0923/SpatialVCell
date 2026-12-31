#!/usr/bin/env python3
"""Standard CLI entry point for running 6-wave virtual tissue reaction-diffusion and
42-operator symbolic motif compilation on either the bundled mini human vascular niche
(CPU smoke mode) or a full AnnData (.h5ad) spatial biopsy section (GPU mode).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from spatialvcell.audits.invariant_audits import simulate_mini_tissue_waves  # noqa: E402
from spatialvcell.spatial_sim.symbolic_motif_agent import extract_symbolic_motifs  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description="Run SpatialVCell 6-wave reaction-diffusion & 42-motif extraction.")
    ap.add_argument("--input", default=str(REPO_ROOT / "data/demo_mini_tissue/mini_vascular_niche_120cells.npz"), help="Path to .npz mini-slice or reconstructed .h5ad slide")
    ap.add_argument("--glucose-mM", type=float, default=8.0, help="Extracellular glucose concentration in mM (5.5 = resting zero-drift baseline)")
    ap.add_argument("--hypoxia", type=float, default=0.55, help="Normalized hypoxic load in [0, 1]")
    ap.add_argument("--tnfa", type=float, default=0.35, help="Normalized TNF-alpha load in [0, 1]")
    ap.add_argument("--ifng", type=float, default=0.35, help="Normalized IFN-gamma load in [0, 1]")
    ap.add_argument("--intervention", choices=["none", "baricitinib", "anti_vegfa", "anti_ccl2", "anti_tnfa"], default="none")
    ap.add_argument("--output-json", default=str(REPO_ROOT / "outputs/demo_simulation_output.json"))
    args = ap.parse_args()

    inp = Path(args.input)
    if inp.suffix == ".npz":
        sim = simulate_mini_tissue_waves(
            inp,
            glucose_mM=args.glucose_mM,
            hypoxia_load=args.hypoxia,
            tnfa_load=args.tnfa,
            ifng_load=args.ifng,
            intervention=args.intervention,
        )
        bari = simulate_mini_tissue_waves(
            inp,
            glucose_mM=args.glucose_mM,
            hypoxia_load=args.hypoxia,
            tnfa_load=args.tnfa,
            ifng_load=args.ifng,
            intervention="baricitinib",
        )
        motifs = extract_symbolic_motifs(sim["T_tensor"], T_bari=bari["T_tensor"], front_stats=sim["front_stats"])
        out_p = Path(args.output_json)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "input": inp.name,
            "glucose_mM": args.glucose_mM,
            "intervention": args.intervention,
            "max_abs_dx": round(sim["max_abs_dx"], 6),
            "T_tensor_wave1": sim["T_tensor"][0].round(5).tolist(),
            "T_tensor_wave6": sim["T_tensor"][-1].round(5).tolist(),
            "motifs_42": {k: round(v, 5) for k, v in motifs.items()},
        }
        out_p.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(f"[DONE] Simulated 6 reaction-diffusion waves on {inp.name} | max|dx|={sim['max_abs_dx']:.5f} | compiled 42 motifs -> {out_p}")
    else:
        print("For raw .h5ad whole-slide GPU inference, ensure frozen release_v2_2 checkpoints are downloaded via:")
        print("  python scripts/04_download_checkpoints.py --archive-url <WEIGHTS_TAR_URL>")
        print("and invoke spatialvcell.spatial_sim.run_vascular_tissue_sandbox with SandboxRuntimeContext.")


if __name__ == "__main__":
    main()
