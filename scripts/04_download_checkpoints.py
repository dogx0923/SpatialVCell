#!/usr/bin/env python3
"""Download or verify the 15 frozen upstream/router checkpoints (release_v2_2_manifest.md5)
and print official public human cohort accession links (100% non-cancer, zero-AKI).
"""
from __future__ import annotations

import argparse
import os
import sys
import tarfile
import urllib.request
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from spatialvcell.audits import verify_checkpoint_md5_manifest  # noqa: E402

PUBLIC_COHORT_ACCESSIONS = [
    ("GSE211785", "Human Kidney DKD/Ctrl Visium + CosMx (Abedini et al., Nat. Genet. 2024)", "https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE211785"),
    ("GSE183456", "KPMP Human Kidney Reference & DKD Visium (Lake et al., Nature 2023)", "https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE183456"),
    ("GSE325587", "Calgary Human DKD Class I-IV Single-Cell CosMx (Meadows et al., Inflamm. Res. 2026)", "https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE325587"),
    ("GSE286184", "KORNERSTONE Human Glomerular Disease Xenium (Park et al., Kidney Int. Rep. 2026)", "https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE286184"),
    ("GSE296626", "HPAP Human T1D Progression Pancreas Visium (Medina-Serpas et al., Cell Rep. 2025)", "https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE296626"),
    ("GSE264331", "Human T2D vs. NGT Pancreatic Islets Visium (Erdos et al., GEO 2024)", "https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE264331"),
    ("GSE333737", "Human Healthy & T2D Pancreas Single-Cell MERFISH (Meneses et al., bioRxiv 2026)", "https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE333737"),
    ("Zenodo-6578047", "Human Myocardial Infarction 28-Slide Spatial Map (Kuppe et al., Nature 2022)", "https://zenodo.org/records/6578047"),
    ("GSE294466", "Human Carotid Atherosclerotic Plaque Single-Cell Xenium (Slenders et al., GEO 2025)", "https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE294466"),
    ("GSE165784", "Human Surgical PDR Fibrovascular Membrane scRNA-seq (Hu et al., Diabetes 2022)", "https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE165784"),
]


def main() -> None:
    ap = argparse.ArgumentParser(description="Verify or download frozen SpatialVCell release_v2_2 checkpoints.")
    ap.add_argument("--checkpoint-dir", default=str(REPO_ROOT / "checkpoints/release_v2_2"), help="Target directory for release_v2_2 files")
    ap.add_argument("--archive-url", default=os.environ.get("SPATIALVCELL_WEIGHTS_URL", ""), help="Optional tar.gz URL for automated download")
    ap.add_argument("--list-cohorts", action="store_true", help="Print all 10 public human non-cancer cohort accessions")
    args = ap.parse_args()

    if args.list_cohorts:
        print("=== Public Human Non-Cancer, Zero-AKI Cohort Accessions ===")
        for acc, desc, url in PUBLIC_COHORT_ACCESSIONS:
            print(f"  {acc:15s} | {desc}")
            print(f"                    {url}")

    ckpt_dir = Path(args.checkpoint_dir)
    if args.archive_url:
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        tmp_tar = ckpt_dir / "release_v2_2_bundle.tar.gz"
        print(f"Downloading frozen checkpoint archive from {args.archive_url} ...")
        urllib.request.urlretrieve(args.archive_url, tmp_tar)
        with tarfile.open(tmp_tar, "r:gz") as tf:
            tf.extractall(ckpt_dir)
        tmp_tar.unlink(missing_ok=True)

    res = verify_checkpoint_md5_manifest(REPO_ROOT / "configs/release_v2_2_checkpoints_md5.json", ckpt_dir)
    print("Checkpoint MD5 Verification:", res)
    if res["weights_present"] and not res["pass"]:
        sys.exit(1)


if __name__ == "__main__":
    main()
