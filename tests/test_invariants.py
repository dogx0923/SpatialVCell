"""Automated pytest suite verifying SpatialVCell invariants and key AI4Science results."""
from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd

from spatialvcell import MOTIF_CATALOG, MOTIF_NAMES
from spatialvcell.audits import (
    run_ast_zero_constant_audit,
    run_zero_drift_mini_tissue_audit,
    run_zero_leakage_gate102b_audit,
)
from spatialvcell.spatial_sim.symbolic_motif_agent import FoldNestedMotifAgent

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_ast_zero_handcrafted_gene_constants() -> None:
    res = run_ast_zero_constant_audit(REPO_ROOT / "spatialvcell/spatial_sim")
    assert res["pass"] is True
    assert res["n_handcrafted_gene_constants"] == 0


def test_normoglycemic_5p5mM_bit_exact_zero_drift() -> None:
    res = run_zero_drift_mini_tissue_audit(REPO_ROOT / "data/demo_mini_tissue/mini_vascular_niche_120cells.npz")
    assert res["pass"] is True
    assert res["resting_5p5mM_max_abs_dx"] == 0.0
    assert res["resting_5p5mM_max_abs_T"] == 0.0
    assert res["n_compiled_symbolic_motifs"] == 42
    assert res["all_motifs_finite"] is True


def test_42_operator_biophysical_grammar_completeness() -> None:
    assert len(MOTIF_NAMES) == 42
    assert len(MOTIF_CATALOG) == 42
    families = {m.family for m in MOTIF_CATALOG}
    assert families == {"M_Relay", "M_Curv", "M_Front", "M_Dominance", "M_Elasticity"}


def test_gate102b_zero_clinical_label_leakage() -> None:
    df_kid = pd.read_csv(REPO_ROOT / "data/source_data/discovery3_clinical_lodo/exp104_kidney_70unique_donors.csv")
    motif_cols = sorted([c for c in df_kid.columns if c.startswith("M_")])
    static_cols = ["U_static_vascular_ec", "U_static_macrophage", "U_static_fibrosis_score", "U_static_ec_mac_coloc"]
    res = run_zero_leakage_gate102b_audit(df_kid, "pan_renal_severity_ord", motif_cols, static_cols, (0, 15, 40))
    assert res["pass"] is True
    assert res["max_coef_diff"] == 0.0
    assert res["max_pred_diff"] == 0.0


def test_organotypic_barrier_hierarchy_118_healthy_donors() -> None:
    df_bed = pd.read_csv(REPO_ROOT / "data/source_data/discovery2_triorgan/exp100_donor_ec_bed_identity.csv")
    norm = df_bed[df_bed["subset_role"] == "healthy_baseline"].copy()
    assert len(norm) == 118 and norm["donor_id"].is_unique
    norm["rtj"] = (norm["CLDN5"] + norm["OCLN"] + norm["TJP1"] + norm["MFSD2A"] + 0.05) / (norm["PLVAP"] + 0.25)
    means = norm.groupby("organ_bed")["rtj"].mean()
    assert means["retinal"] > means["cardiac"] > means["renal"]


def test_external_calgary_cosmx_dkd_lodo_reproduction() -> None:
    df_kid = pd.read_csv(REPO_ROOT / "data/source_data/discovery3_clinical_lodo/exp104_kidney_70unique_donors.csv")
    motif_cols = sorted([c for c in df_kid.columns if c.startswith("M_")])
    u_kid_s = ["U_static_vascular_ec", "U_static_macrophage", "U_static_fibrosis_score", "U_static_ec_mac_coloc"]
    dyn6 = [c for c in ["D_DF1_ec_gain", "D_DF2_leak_peak", "D_DF3_front_invasion", "D_DF4_ec_to_tissue_relay", "D_DF5_bari_rescue", "D_DF6_tipping_gstar"] if c in df_kid.columns]
    traj16 = sorted([c for c in df_kid.columns if c.startswith("_D_traj_")])
    df_cal = df_kid[df_kid["cohort"] == "Calgary_GSE325587_DKD_CosMx"].copy()
    df_cal["dkd_rps_class_ord"] = df_cal["pan_renal_severity_ord"].map({0.0: 0.0, 1.0: 1.0, 2.0: 2.0, 2.5: 3.0, 3.0: 4.0})
    df_cal14 = df_cal[df_cal["dkd_rps_class_ord"] >= 1.0].reset_index(drop=True)
    res = FoldNestedMotifAgent().evaluate_4way_lodo(df_cal14, "dkd_rps_class_ord", u_kid_s, dyn6, motif_cols, traj_cols=traj16, n_perm=2000)
    assert len(df_cal14) == 14
    assert np.isclose(res["model4_static_plus_agent"]["lodo_mae"], 0.5186, atol=1e-3)
    assert res["model4_static_plus_agent"]["lodo_spearman_rho"] > 0.85
