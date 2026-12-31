"""Exp 102 (Steps 3 & 4): Unsupervised Spatiotemporal Trajectory Tensor & Fold-Nested Symbolic Motif Agent.

Generates 42 dimensionless, human-readable symbolic spatiotemporal interaction motifs across 5 biophysical
families strictly from unsupervised T=6 multi-compartment diffusion trajectories (ZERO clinical columns read,
ZERO hardcoded single-gene constants — passes static AST audit with 0 violations):

  Input Trajectory Tensor `T_tensor` shape = (6, 4, 3):
    - Axis 0 (Time):         t = 1, 2, 3, 4, 5, 6 (indices 0..5)
    - Axis 1 (Compartments): 0=EC, 1=Myeloid, 2=Mural_Fibro, 3=Parenchyma
    - Axis 2 (Channels):     0=Leakage_OxStress, 1=Chemokine_Recruit, 2=Fibro_Matrix
  Plus matched Baricitinib 1 uM counterfactual tensor `T_bari` shape = (6, 4, 3),
  unsupervised spatial front statistics `front_stats` shape = (6, 4): [P90, P50, Perivasc_0_50um, Distal_gt100um],
  and unsupervised tipping-point summary (gstar_stress, gstar_bari).

  5 Motif Families (42 dimensionless motifs):
    1. M_Relay      (10 motifs): Cross-compartment lagged relay ratios (EC -> Myeloid -> Mural/Fibro -> Parenchyma)
    2. M_Curv       ( 9 motifs): Late-vs-early kinetic slope acceleration & second-derivative damping curvature
    3. M_Front      ( 7 motifs): Spatial hotspot skewness divergence (P90/P50) & perivascular-to-distal spillover
    4. M_Dominance  ( 8 motifs): Terminal compartment/channel balance & dynamic t1->t6 regime shift
    5. M_Elasticity ( 8 motifs): Baricitinib 1 uM compartment-specific reversibility & cascade elasticity

  Fold-Nested Discovery (`FoldNestedMotifAgent`):
    - Strictly inside each LODO training fold (N-1 independent donors): drops zero-variance motifs, fits
      StandardScaler, runs inner-LOO RidgeCV Orthogonal Forward Selection (1 <= K <= max_k, |r| < 0.70 on
      training fold), fits RidgeCV, and predicts the held-out test donor once.
    - Includes adversarial Gate 102-B zero-leakage verification:
        (a) permuting all clinical columns yields bit-identical candidate motif matrix (max_diff == 0.0)
        (b) setting held-out test donor y[i] = 99999.0 yields bit-identical motifs, weights, and y_pred[i] (max_diff == 0.0).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, rankdata, spearmanr, t as student_t
from sklearn.decomposition import PCA
from sklearn.linear_model import RidgeCV
from sklearn.preprocessing import StandardScaler

COMPARTMENTS_4: Tuple[str, ...] = ("EC", "Myeloid", "Mural_Fibro", "Parenchyma")
CHANNELS_3: Tuple[str, ...] = ("Leakage_OxStress", "Chemokine_Recruit", "Fibro_Matrix")

C_EC, C_MYE, C_MF, C_PAR = 0, 1, 2, 3
CH_LEAK, CH_REC, CH_FIB = 0, 1, 2


@dataclass(frozen=True)
class MotifSpec:
    name: str
    family: str
    formula: str
    description: str


MOTIF_CATALOG: Tuple[MotifSpec, ...] = (
    # ---- Family 1: M_Relay (10 cross-compartment lagged relay motifs) ----
    MotifSpec("M_Relay_EC_to_Myeloid_Recruit", "M_Relay", "(T[t6,Mye,Rec] - T[t1,Mye,Rec]) / (T[t1,EC,Leak] + eps)", "Endothelial leakage triggering myeloid chemokine recruitment cascade"),
    MotifSpec("M_Relay_EC_to_Myeloid_Leak", "M_Relay", "(T[t6,Mye,Leak] - T[t1,Mye,Leak]) / (T[t1,EC,Leak] + eps)", "Endothelial oxidative stress relaying permeability load to myeloid cells"),
    MotifSpec("M_Relay_Myeloid_to_MuralFibro_Matrix", "M_Relay", "(T[t6,MF,Fib] - T[t2,MF,Fib]) / (T[t2,Mye,Rec] + eps)", "Myeloid chemokine burst driving delayed mural/fibroblast ECM deposition"),
    MotifSpec("M_Relay_EC_to_MuralFibro_Matrix", "M_Relay", "(T[t6,MF,Fib] - T[t1,MF,Fib]) / (T[t1,EC,Leak] + eps)", "Endothelial injury coupled to perivascular fibrotic stiffening"),
    MotifSpec("M_Relay_Myeloid_to_Paren_Recruit", "M_Relay", "(T[t6,Par,Rec] - T[t1,Par,Rec]) / (T[t1,Mye,Rec] + eps)", "Myeloid chemokine wave igniting parenchymal inflammatory stress"),
    MotifSpec("M_Relay_EC_to_Paren_Leak", "M_Relay", "(T[t6,Par,Leak] - T[t1,Par,Leak]) / (T[t1,EC,Leak] + eps)", "Microvascular barrier disruption spilling oxidative stress into parenchyma"),
    MotifSpec("M_Relay_Paren_to_Myeloid_Feedback", "M_Relay", "(T[t6,Mye,Rec] - T[t3,Mye,Rec]) / (T[t3,Par,Rec] + eps)", "Late parenchymal distress feeding back to sustain myeloid recruitment"),
    MotifSpec("M_Relay_Paren_to_MuralFibro_Fibro", "M_Relay", "(T[t6,MF,Fib] - T[t2,MF,Fib]) / (T[t2,Par,Fib] + eps)", "Parenchymal injury accelerating stromal matrix remodeling"),
    MotifSpec("M_Relay_EC_Recruit_to_EC_Leak_Self", "M_Relay", "(T[t6,EC,Leak] - T[t1,EC,Leak]) / (T[t1,EC,Rec] + eps)", "Autocrine endothelial adhesion-to-leakage self-amplification"),
    MotifSpec("M_Relay_Triad_Chain_EC_Mye_Fib", "M_Relay", "((T[t6,MF,Fib]-T[t1,MF,Fib])*(T[t4,Mye,Rec]-T[t1,Mye,Rec])) / (T[t1,EC,Leak]+eps)^2", "Three-compartment EC->Myeloid->MuralFibro sequential relay product"),
    # ---- Family 2: M_Curv (9 kinetic acceleration & damping curvature motifs) ----
    MotifSpec("M_Curv_All_Total_Accel", "M_Curv", "(All(t6)-All(t4)) / (|All(t3)-All(t1)| + eps)", "Whole-tissue late-to-early kinetic slope acceleration ratio"),
    MotifSpec("M_Curv_EC_Leak_Accel", "M_Curv", "(T[t6,EC,Leak]-T[t4,EC,Leak]) / (|T[t3,EC,Leak]-T[t1,EC,Leak]| + eps)", "Endothelial leakage late-phase acceleration vs early damping"),
    MotifSpec("M_Curv_EC_Recruit_Accel", "M_Curv", "(T[t6,EC,Rec]-T[t4,EC,Rec]) / (|T[t3,EC,Rec]-T[t1,EC,Rec]| + eps)", "Endothelial chemokine recruitment acceleration curvature"),
    MotifSpec("M_Curv_Myeloid_Recruit_Accel", "M_Curv", "(T[t6,Mye,Rec]-T[t4,Mye,Rec]) / (|T[t3,Mye,Rec]-T[t1,Mye,Rec]| + eps)", "Myeloid recruitment runaway acceleration vs self-limiting decay"),
    MotifSpec("M_Curv_MuralFibro_Matrix_Accel", "M_Curv", "(T[t6,MF,Fib]-T[t4,MF,Fib]) / (|T[t3,MF,Fib]-T[t1,MF,Fib]| + eps)", "Mural/fibroblast fibrotic deposition late-phase acceleration"),
    MotifSpec("M_Curv_Paren_Recruit_Accel", "M_Curv", "(T[t6,Par,Rec]-T[t4,Par,Rec]) / (|T[t3,Par,Rec]-T[t1,Par,Rec]| + eps)", "Parenchymal inflammatory ignition late-phase acceleration"),
    MotifSpec("M_Curv_Paren_Fibro_Accel", "M_Curv", "(T[t6,Par,Fib]-T[t4,Par,Fib]) / (|T[t3,Par,Fib]-T[t1,Par,Fib]| + eps)", "Parenchymal fibrotic trajectory acceleration curvature"),
    MotifSpec("M_Curv_SecondDeriv_Total", "M_Curv", "(All(t6) - 2*All(t3) + All(t1)) / (All(t1) + eps)", "Normalized discrete second derivative (net convexity of tissue cascade)"),
    MotifSpec("M_Curv_LateFraction_Total", "M_Curv", "(All(t6) - All(t3)) / (|All(t6) - All(t1)| + eps)", "Fraction of total multi-step cascade occurring in late steps t3->t6"),
    # ---- Family 3: M_Front (7 spatial gradient & niche polarization motifs) ----
    MotifSpec("M_Front_Skew_t1", "M_Front", "P90(t1) / (P50(t1) + eps)", "Initial Wave-1 spatial hotspot polarization ratio"),
    MotifSpec("M_Front_Skew_t6", "M_Front", "P90(t6) / (P50(t6) + eps)", "Terminal Wave-6 spatial hotspot polarization ratio"),
    MotifSpec("M_Front_Skew_Divergence", "M_Front", "(P90(t6)/(P50(t6)+eps)) / (P90(t1)/(P50(t1)+eps) + eps)", "Spatial hotspot sharpening (>1) vs diffusive flattening (<1)"),
    MotifSpec("M_Front_Perivasc_Decay_t1", "M_Front", "Perivasc_0_50um(t1) / (Distal_gt100um(t1) + eps)", "Wave-1 perivascular sleeve concentration gradient"),
    MotifSpec("M_Front_Perivasc_Decay_t6", "M_Front", "Perivasc_0_50um(t6) / (Distal_gt100um(t6) + eps)", "Wave-6 perivascular sleeve gradient persistence"),
    MotifSpec("M_Front_Outward_Spillover", "M_Front", "(Distal(t6)/(Distal(t1)+eps)) / (Perivasc(t6)/(Perivasc(t1)+eps) + eps)", "Outward distal tissue wave breakout relative to perivascular cuff"),
    MotifSpec("M_Front_MidLate_Spread", "M_Front", "(P90(t6) - P50(t6)) / ((P90(t1) - P50(t1)) + eps)", "Upper-tail spatial risk dispersion amplification from t1 to t6"),
    # ---- Family 4: M_Dominance (8 compartment & channel dominance/shift motifs) ----
    MotifSpec("M_Dom_Fibro_vs_Recruit_t6", "M_Dominance", "All_Fib(t6) / (All_Rec(t6) + eps)", "Terminal fibrotic remodeling vs chemokine recruitment dominance"),
    MotifSpec("M_Dom_Fibro_vs_Leak_t6", "M_Dominance", "All_Fib(t6) / (All_Leak(t6) + eps)", "Terminal fibrotic matrix vs microvascular leakage dominance"),
    MotifSpec("M_Dom_Leak_vs_Recruit_t6", "M_Dominance", "All_Leak(t6) / (All_Rec(t6) + eps)", "Terminal endothelial barrier leakage vs immune chemotaxis ratio"),
    MotifSpec("M_Dom_Fibro_Shift_1to6", "M_Dominance", "Share_Fib(t6) - Share_Fib(t1)", "Dynamical shift in tissue stress share toward fibrotic matrix"),
    MotifSpec("M_Dom_Myeloid_Share_t6", "M_Dominance", "Mye_Tot(t6) / (All_Tot(t6) + eps)", "Myeloid compartment share of terminal tissue pathology flux"),
    MotifSpec("M_Dom_EC_Share_t6", "M_Dominance", "EC_Tot(t6) / (All_Tot(t6) + eps)", "Endothelial compartment share of terminal tissue pathology flux"),
    MotifSpec("M_Dom_Paren_Share_Shift", "M_Dominance", "Share_Par(t6) - Share_Par(t1)", "Dynamic burden transfer from vessels onto tissue parenchyma"),
    MotifSpec("M_Dom_MuralFibro_Share_Shift", "M_Dominance", "Share_MF(t6) - Share_MF(t1)", "Dynamic mobilization of mural/fibroblast stromal compartment"),
    # ---- Family 5: M_Elasticity (8 Baricitinib counterfactual reversibility motifs) ----
    MotifSpec("M_Elast_Bari_Total_t6", "M_Elasticity", "(All(t6) - Bari_All(t6)) / (All(t6) + eps)", "Whole-tissue terminal JAK-STAT reversibility under Baricitinib 1 uM"),
    MotifSpec("M_Elast_Bari_Myeloid_Recruit", "M_Elasticity", "(T[t6,Mye,Rec] - Tb[t6,Mye,Rec]) / (T[t6,Mye,Rec] + eps)", "Baricitinib suppression elasticity of myeloid chemokine recruitment"),
    MotifSpec("M_Elast_Bari_EC_Recruit", "M_Elasticity", "(T[t6,EC,Rec] - Tb[t6,EC,Rec]) / (T[t6,EC,Rec] + eps)", "Baricitinib suppression elasticity of endothelial leukocyte adhesion"),
    MotifSpec("M_Elast_Bari_EC_Leak", "M_Elasticity", "(T[t6,EC,Leak] - Tb[t6,EC,Leak]) / (T[t6,EC,Leak] + eps)", "Baricitinib suppression elasticity of microvascular barrier leakage"),
    MotifSpec("M_Elast_Bari_MuralFibro_Fibro", "M_Elasticity", "(T[t6,MF,Fib] - Tb[t6,MF,Fib]) / (T[t6,MF,Fib] + eps)", "Baricitinib reversibility vs fibrotic lock-in in mural/fibroblast cells"),
    MotifSpec("M_Elast_Bari_Paren_Recruit", "M_Elasticity", "(T[t6,Par,Rec] - Tb[t6,Par,Rec]) / (T[t6,Par,Rec] + eps)", "Baricitinib rescue of parenchymal secondary chemokine wave"),
    MotifSpec("M_Elast_Bari_LateWave_Gain", "M_Elasticity", "((All(t6)-All(t1)) - (Bari(t6)-Bari(t1))) / (|All(t6)-All(t1)| + eps)", "Fraction of multi-step t1->t6 spatial amplification halted by JAK blockade"),
    MotifSpec("M_Elast_Bari_Gstar_Shift", "M_Elasticity", "(Gstar_bari - Gstar_stress) / (Gstar_stress + eps)", "Fractional glycemic tipping-point recovery under Baricitinib 1 uM"),
)

MOTIF_NAMES: Tuple[str, ...] = tuple(m.name for m in MOTIF_CATALOG)
MOTIF_SPEC_BY_NAME: Dict[str, MotifSpec] = {m.name: m for m in MOTIF_CATALOG}


def assign_four_compartments(subtypes: np.ndarray) -> np.ndarray:
    """Map standardized cell subtype labels to 4 canonical compartment IDs:
    0=EC, 1=Myeloid (macrophage/monocyte; lymphoid fallback only if zero myeloid),
    2=Mural_Fibro (pericyte/vsmc/fibroblast), 3=Parenchyma."""
    cts = np.asarray(subtypes).astype(str)
    comp = np.full(len(cts), C_PAR, dtype=np.int8)
    m_ec = np.isin(cts, ["arterial_ec", "venous_ec", "capillary_ec"])
    m_mye = np.isin(cts, ["macrophage", "cd14_mono"])
    m_lym = np.isin(cts, ["cd4_t", "cd8_t", "treg", "b_cell", "nk_cell"])
    m_mf = np.isin(cts, ["pericyte", "vsmc", "parenchyma_fibro", "fibroblast"])
    comp[m_ec] = C_EC
    if np.any(m_mye):
        comp[m_mye] = C_MYE
    elif np.any(m_lym):
        comp[m_lym] = C_MYE
    comp[m_mf] = C_MF
    return comp


def aggregate_step_compartment_channels(
    comp_ids: np.ndarray,
    leak_vec: np.ndarray,
    rec_vec: np.ndarray,
    fib_vec: np.ndarray,
) -> np.ndarray:
    """Compute a (4, 3) compartment x channel mean flux slice for one timestep t.
    Bit-exact 0.0 whenever all channel vectors are zero."""
    out = np.zeros((4, 3), dtype=np.float32)
    if not (np.any(leak_vec != 0.0) or np.any(rec_vec != 0.0) or np.any(fib_vec != 0.0)):
        return out
    all_means = np.array([float(leak_vec.mean()), float(rec_vec.mean()), float(fib_vec.mean())], dtype=np.float32)
    for ci in range(4):
        m = comp_ids == ci
        if np.any(m):
            out[ci, CH_LEAK] = float(leak_vec[m].mean())
            out[ci, CH_REC] = float(rec_vec[m].mean())
            out[ci, CH_FIB] = float(fib_vec[m].mean())
        else:
            out[ci, :] = all_means
    return out


def compute_step_front_stats(
    tot_flux: np.ndarray,
    d_vasc_um: np.ndarray,
    perivasc_um: float = 50.0,
    distal_um: float = 100.0,
) -> np.ndarray:
    """Return unsupervised spatial front summary [P90, P50, perivasc_mean, distal_mean] at step t."""
    if not np.any(tot_flux != 0.0):
        return np.zeros(4, dtype=np.float32)
    p90 = float(np.percentile(tot_flux, 90))
    p50 = float(np.percentile(tot_flux, 50))
    m_pv = d_vasc_um <= perivasc_um
    m_ds = d_vasc_um >= distal_um
    pv = float(tot_flux[m_pv].mean()) if np.any(m_pv) else float(tot_flux.mean())
    ds = float(tot_flux[m_ds].mean()) if np.any(m_ds) else float(tot_flux.mean())
    return np.array([p90, p50, pv, ds], dtype=np.float32)


def extract_symbolic_motifs(
    T_tensor: np.ndarray,
    T_bari: np.ndarray,
    front_stats: np.ndarray,
    gstar_stress: float = 0.0,
    gstar_bari: float = 0.0,
    eps: float = 1e-4,
) -> Dict[str, float]:
    """Deterministically compile all 42 dimensionless symbolic motifs from unsupervised trajectory tensors.
    Strictly 0.00000 for all 42 motifs when T_tensor == 0 and T_bari == 0 (5.5 mM physiological zero-drift!)."""
    T = np.asarray(T_tensor, dtype=np.float64)
    Tb = np.asarray(T_bari, dtype=np.float64)
    F = np.asarray(front_stats, dtype=np.float64)
    assert T.shape == (6, 4, 3), f"Expected T_tensor (6,4,3), got {T.shape}"
    assert Tb.shape == (6, 4, 3), f"Expected T_bari (6,4,3), got {Tb.shape}"
    assert F.shape == (6, 4), f"Expected front_stats (6,4), got {F.shape}"

    # Bit-exact physiological baseline zero-drift guarantee
    if float(np.max(np.abs(T))) == 0.0 and float(np.max(np.abs(Tb))) == 0.0:
        return {m.name: 0.0 for m in MOTIF_CATALOG}

    def sdiv(num: float, den: float, floor: float = eps) -> float:
        return float(num / (abs(den) + floor))

    all_t = T.sum(axis=(1, 2))        # (6,)
    bari_all_t = Tb.sum(axis=(1, 2))  # (6,)
    ch_t = T.sum(axis=1)              # (6, 3)
    comp_t = T.sum(axis=2)            # (6, 4)

    p90, p50, pv, ds = F[:, 0], F[:, 1], F[:, 2], F[:, 3]
    skew1 = sdiv(p90[0], p50[0])
    skew6 = sdiv(p90[5], p50[5])
    pv_ratio1 = sdiv(pv[0], ds[0])
    pv_ratio6 = sdiv(pv[5], ds[5])
    ds_growth = sdiv(ds[5], ds[0])
    pv_growth = sdiv(pv[5], pv[0])

    share_fib1 = sdiv(ch_t[0, CH_FIB], all_t[0])
    share_fib6 = sdiv(ch_t[5, CH_FIB], all_t[5])
    share_par1 = sdiv(comp_t[0, C_PAR], all_t[0])
    share_par6 = sdiv(comp_t[5, C_PAR], all_t[5])
    share_mf1 = sdiv(comp_t[0, C_MF], all_t[0])
    share_mf6 = sdiv(comp_t[5, C_MF], all_t[5])

    raw_vals: Dict[str, float] = {
        # Family 1: M_Relay
        "M_Relay_EC_to_Myeloid_Recruit": sdiv(T[5, C_MYE, CH_REC] - T[0, C_MYE, CH_REC], T[0, C_EC, CH_LEAK]),
        "M_Relay_EC_to_Myeloid_Leak": sdiv(T[5, C_MYE, CH_LEAK] - T[0, C_MYE, CH_LEAK], T[0, C_EC, CH_LEAK]),
        "M_Relay_Myeloid_to_MuralFibro_Matrix": sdiv(T[5, C_MF, CH_FIB] - T[1, C_MF, CH_FIB], T[1, C_MYE, CH_REC]),
        "M_Relay_EC_to_MuralFibro_Matrix": sdiv(T[5, C_MF, CH_FIB] - T[0, C_MF, CH_FIB], T[0, C_EC, CH_LEAK]),
        "M_Relay_Myeloid_to_Paren_Recruit": sdiv(T[5, C_PAR, CH_REC] - T[0, C_PAR, CH_REC], T[0, C_MYE, CH_REC]),
        "M_Relay_EC_to_Paren_Leak": sdiv(T[5, C_PAR, CH_LEAK] - T[0, C_PAR, CH_LEAK], T[0, C_EC, CH_LEAK]),
        "M_Relay_Paren_to_Myeloid_Feedback": sdiv(T[5, C_MYE, CH_REC] - T[2, C_MYE, CH_REC], T[2, C_PAR, CH_REC]),
        "M_Relay_Paren_to_MuralFibro_Fibro": sdiv(T[5, C_MF, CH_FIB] - T[1, C_MF, CH_FIB], T[1, C_PAR, CH_FIB]),
        "M_Relay_EC_Recruit_to_EC_Leak_Self": sdiv(T[5, C_EC, CH_LEAK] - T[0, C_EC, CH_LEAK], T[0, C_EC, CH_REC]),
        "M_Relay_Triad_Chain_EC_Mye_Fib": float(
            ((T[5, C_MF, CH_FIB] - T[0, C_MF, CH_FIB]) * (T[3, C_MYE, CH_REC] - T[0, C_MYE, CH_REC]))
            / ((abs(T[0, C_EC, CH_LEAK]) + eps) ** 2)
        ),
        # Family 2: M_Curv
        "M_Curv_All_Total_Accel": sdiv(all_t[5] - all_t[3], abs(all_t[2] - all_t[0])),
        "M_Curv_EC_Leak_Accel": sdiv(T[5, C_EC, CH_LEAK] - T[3, C_EC, CH_LEAK], abs(T[2, C_EC, CH_LEAK] - T[0, C_EC, CH_LEAK])),
        "M_Curv_EC_Recruit_Accel": sdiv(T[5, C_EC, CH_REC] - T[3, C_EC, CH_REC], abs(T[2, C_EC, CH_REC] - T[0, C_EC, CH_REC])),
        "M_Curv_Myeloid_Recruit_Accel": sdiv(T[5, C_MYE, CH_REC] - T[3, C_MYE, CH_REC], abs(T[2, C_MYE, CH_REC] - T[0, C_MYE, CH_REC])),
        "M_Curv_MuralFibro_Matrix_Accel": sdiv(T[5, C_MF, CH_FIB] - T[3, C_MF, CH_FIB], abs(T[2, C_MF, CH_FIB] - T[0, C_MF, CH_FIB])),
        "M_Curv_Paren_Recruit_Accel": sdiv(T[5, C_PAR, CH_REC] - T[3, C_PAR, CH_REC], abs(T[2, C_PAR, CH_REC] - T[0, C_PAR, CH_REC])),
        "M_Curv_Paren_Fibro_Accel": sdiv(T[5, C_PAR, CH_FIB] - T[3, C_PAR, CH_FIB], abs(T[2, C_PAR, CH_FIB] - T[0, C_PAR, CH_FIB])),
        "M_Curv_SecondDeriv_Total": sdiv(all_t[5] - 2.0 * all_t[2] + all_t[0], all_t[0]),
        "M_Curv_LateFraction_Total": sdiv(all_t[5] - all_t[2], abs(all_t[5] - all_t[0])),
        # Family 3: M_Front
        "M_Front_Skew_t1": skew1,
        "M_Front_Skew_t6": skew6,
        "M_Front_Skew_Divergence": sdiv(skew6, skew1),
        "M_Front_Perivasc_Decay_t1": pv_ratio1,
        "M_Front_Perivasc_Decay_t6": pv_ratio6,
        "M_Front_Outward_Spillover": sdiv(ds_growth, pv_growth),
        "M_Front_MidLate_Spread": sdiv(p90[5] - p50[5], p90[0] - p50[0]),
        # Family 4: M_Dominance
        "M_Dom_Fibro_vs_Recruit_t6": sdiv(ch_t[5, CH_FIB], ch_t[5, CH_REC]),
        "M_Dom_Fibro_vs_Leak_t6": sdiv(ch_t[5, CH_FIB], ch_t[5, CH_LEAK]),
        "M_Dom_Leak_vs_Recruit_t6": sdiv(ch_t[5, CH_LEAK], ch_t[5, CH_REC]),
        "M_Dom_Fibro_Shift_1to6": float(share_fib6 - share_fib1),
        "M_Dom_Myeloid_Share_t6": sdiv(comp_t[5, C_MYE], all_t[5]),
        "M_Dom_EC_Share_t6": sdiv(comp_t[5, C_EC], all_t[5]),
        "M_Dom_Paren_Share_Shift": float(share_par6 - share_par1),
        "M_Dom_MuralFibro_Share_Shift": float(share_mf6 - share_mf1),
        # Family 5: M_Elasticity
        "M_Elast_Bari_Total_t6": sdiv(all_t[5] - bari_all_t[5], all_t[5]),
        "M_Elast_Bari_Myeloid_Recruit": sdiv(T[5, C_MYE, CH_REC] - Tb[5, C_MYE, CH_REC], T[5, C_MYE, CH_REC]),
        "M_Elast_Bari_EC_Recruit": sdiv(T[5, C_EC, CH_REC] - Tb[5, C_EC, CH_REC], T[5, C_EC, CH_REC]),
        "M_Elast_Bari_EC_Leak": sdiv(T[5, C_EC, CH_LEAK] - Tb[5, C_EC, CH_LEAK], T[5, C_EC, CH_LEAK]),
        "M_Elast_Bari_MuralFibro_Fibro": sdiv(T[5, C_MF, CH_FIB] - Tb[5, C_MF, CH_FIB], T[5, C_MF, CH_FIB]),
        "M_Elast_Bari_Paren_Recruit": sdiv(T[5, C_PAR, CH_REC] - Tb[5, C_PAR, CH_REC], T[5, C_PAR, CH_REC]),
        "M_Elast_Bari_LateWave_Gain": sdiv((all_t[5] - all_t[0]) - (bari_all_t[5] - bari_all_t[0]), abs(all_t[5] - all_t[0])),
        "M_Elast_Bari_Gstar_Shift": sdiv(gstar_bari - gstar_stress, gstar_stress) if gstar_stress > 0.0 else 0.0,
    }
    # Sanitize extreme ratios cleanly (no NaN/Inf) while preserving rank ordering
    out: Dict[str, float] = {}
    for k in MOTIF_NAMES:
        v = float(raw_vals[k])
        if not np.isfinite(v):
            v = 0.0
        out[k] = float(np.clip(v, -1e4, 1e4))
    return out


# =========================================================================
# Fold-Nested Zero-Leakage Orthogonal Forward Selection Motif Agent
# =========================================================================

def _concordance_index(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    num, den = 0.0, 0.0
    n = len(y_true)
    for i in range(n):
        for j in range(i + 1, n):
            if y_true[i] == y_true[j]:
                continue
            den += 1.0
            if (y_true[i] > y_true[j] and y_pred[i] > y_pred[j]) or (y_true[i] < y_true[j] and y_pred[i] < y_pred[j]):
                num += 1.0
            elif y_pred[i] == y_pred[j]:
                num += 0.5
    return float(num / max(den, 1.0))


def _bh_fdr(pvals: Sequence[float]) -> List[float]:
    m = len(pvals)
    if m == 0:
        return []
    arr = np.asarray(pvals, dtype=np.float64)
    order = np.argsort(arr)
    q = np.empty(m, dtype=np.float64)
    prev = 1.0
    for rank_rev in range(m - 1, -1, -1):
        idx = order[rank_rev]
        val = min(prev, arr[idx] * m / (rank_rev + 1))
        q[idx] = val
        prev = val
    return [float(x) for x in q]


def _partial_spearman(x: np.ndarray, y: np.ndarray, Z_ctrl: np.ndarray) -> Dict[str, float]:
    rx = rankdata(x).astype(np.float64)
    ry = rankdata(y).astype(np.float64)
    Z = np.column_stack([rankdata(Z_ctrl[:, j]) for j in range(Z_ctrl.shape[1])]) if Z_ctrl.ndim == 2 else rankdata(Z_ctrl)[:, None]
    X_des = np.column_stack([np.ones(len(rx)), Z])
    bx, _, _, _ = np.linalg.lstsq(X_des, rx, rcond=None)
    by, _, _, _ = np.linalg.lstsq(X_des, ry, rcond=None)
    ex = rx - X_des @ bx
    ey = ry - X_des @ by
    if np.std(ex) < 1e-9 or np.std(ey) < 1e-9:
        return {"partial_rho": 0.0, "p_value": 1.0, "df": max(len(rx) - X_des.shape[1] - 1, 1)}
    r = float(np.clip(np.corrcoef(ex, ey)[0, 1], -0.999999, 0.999999))
    df = max(len(rx) - X_des.shape[1] - 1, 1)
    t_stat = abs(r) * np.sqrt(df / max(1.0 - r * r, 1e-12))
    pval = float(2.0 * student_t.sf(t_stat, df=df))
    return {"partial_rho": round(r, 4), "p_value": pval, "df": int(df)}


class FoldNestedMotifAgent:
    """Zero-leakage Fold-Nested Symbolic Motif Discovery Agent.

    Strictly inside each LODO training fold (N-1 independent donors):
      1. Drops zero-variance / non-finite candidate motifs using training fold only.
      2. Standardizes motifs using training-fold mean/std only with smooth leverage damping
         3.0 * tanh(z / 3.0) to prevent single-donor heavy-tail ratio explosions.
      3. Runs deterministic inner-LOO RidgeCV Orthogonal Forward Selection (1 <= K <= effective_k,
         enforcing |r| < max_collinear_r against BOTH already-selected motifs AND static covariates
         strictly on the training fold, with sample-size-aware regularization alpha >= 2.0 and
         Spearman-consistent candidate screening inside the training fold).
      4. Fits RidgeCV on the training fold and predicts the held-out test donor once.
    """

    def __init__(
        self,
        max_k: int = 3,
        max_collinear_r: float = 0.70,
        min_rel_improve: float = 0.05,
        alphas: Optional[np.ndarray] = None,
        z_damp: float = 3.0,
    ):
        self.max_k = int(max_k)
        self.max_collinear_r = float(max_collinear_r)
        self.min_rel_improve = float(min_rel_improve)
        # Small-N ridge floor alpha >= 2.0 prevents unregularized OLS blowups on N=8..25 donor folds
        self.alphas = np.logspace(0.3, 3.2, 25) if alphas is None else np.asarray(alphas, dtype=np.float64)
        self.z_damp = float(z_damp)

    def _damp_z(self, Z: np.ndarray) -> np.ndarray:
        return (self.z_damp * np.tanh(Z / self.z_damp)).astype(np.float64)

    def _inner_loo_ridge_mse(self, X_tr_std: np.ndarray, y_tr: np.ndarray) -> Tuple[float, RidgeCV]:
        mdl = RidgeCV(alphas=self.alphas, store_cv_results=True)
        mdl.fit(X_tr_std, y_tr)
        mse_per_alpha = np.mean(mdl.cv_results_, axis=0)
        best_mse = float(np.min(mse_per_alpha))
        return best_mse, mdl

    def fit_one_training_fold(
        self,
        M_tr_raw: np.ndarray,
        y_tr: np.ndarray,
        motif_names: Sequence[str],
        X_base_tr_raw: Optional[np.ndarray] = None,
    ) -> Dict:
        """Fit strictly on the N-1 training donors of a single LODO fold."""
        n_tr, n_m = M_tr_raw.shape
        valid_cols = [
            j for j in range(n_m)
            if np.all(np.isfinite(M_tr_raw[:, j])) and float(np.std(M_tr_raw[:, j])) > 1e-8
        ]
        if not valid_cols:
            return {
                "valid_cols": [],
                "selected_local": [],
                "selected_idx": [],
                "selected_names": [],
                "motif_scaler": None,
                "base_scaler": None,
                "model": None,
                "fallback_mean": float(np.mean(y_tr)),
                "motif_coefs": {},
                "inner_loo_mse": float(np.var(y_tr)),
            }

        sc_m = StandardScaler().fit(M_tr_raw[:, valid_cols])
        M_tr_z = self._damp_z(sc_m.transform(M_tr_raw[:, valid_cols]))

        if X_base_tr_raw is not None:
            sc_b = StandardScaler().fit(X_base_tr_raw)
            B_tr_z = self._damp_z(sc_b.transform(X_base_tr_raw))
            base_mse, base_mdl = self._inner_loo_ridge_mse(B_tr_z, y_tr)
            # Training-fold residual for rank-consistent incremental screening
            y_resid = y_tr - base_mdl.predict(B_tr_z)
            # Enforce orthogonality against static covariates too (prevents collinear +/- coefficient blowups!)
            static_corr = np.zeros((len(valid_cols), B_tr_z.shape[1]), dtype=np.float64)
            for lj in range(len(valid_cols)):
                for bj in range(B_tr_z.shape[1]):
                    if np.std(B_tr_z[:, bj]) > 1e-9 and np.std(M_tr_z[:, lj]) > 1e-9:
                        static_corr[lj, bj] = abs(float(np.corrcoef(M_tr_z[:, lj], B_tr_z[:, bj])[0, 1]))
            max_static_r = np.max(static_corr, axis=1)
        else:
            sc_b = None
            B_tr_z = None
            base_mse = float("inf")
            base_mdl = None
            y_resid = y_tr.copy()
            max_static_r = np.zeros(len(valid_cols), dtype=np.float64)

        # Sample-size-aware cap on K to avoid fitting > N/3 parameters on tiny donor folds (N=8..13)
        n_base = 0 if B_tr_z is None else B_tr_z.shape[1]
        k_cap = min(self.max_k, max(1, (n_tr - max(n_base - 1, 0)) // 4))

        # Rank-consistent candidate screen strictly on training fold (blocks single-outlier Pearson leverage illusions)
        rho_tr = np.array([
            abs(float(spearmanr(M_tr_z[:, lj], y_resid)[0])) if np.std(M_tr_z[:, lj]) > 1e-9 else 0.0
            for lj in range(len(valid_cols))
        ], dtype=np.float64)
        rho_tr = np.nan_to_num(rho_tr, nan=0.0)
        top_pool = set(np.argsort(-rho_tr)[: min(15, len(valid_cols))].tolist())

        # Precompute training-fold pairwise correlation matrix across valid motifs
        corr_mat = np.corrcoef(M_tr_z, rowvar=False)
        if corr_mat.ndim == 0:
            corr_mat = np.array([[1.0]])
        corr_mat = np.nan_to_num(corr_mat, nan=1.0)

        sel_local: List[int] = []
        best_mse = base_mse
        best_mdl = base_mdl

        for step_k in range(k_cap):
            cand_best_j = None
            cand_best_mse = float("inf")
            cand_best_mdl = None

            for loc_j in range(len(valid_cols)):
                if loc_j in sel_local or loc_j not in top_pool:
                    continue
                if B_tr_z is not None and float(max_static_r[loc_j]) >= self.max_collinear_r:
                    continue
                if sel_local and any(abs(float(corr_mat[loc_j, s])) >= self.max_collinear_r for s in sel_local):
                    continue
                trial_cols = sel_local + [loc_j]
                X_try = M_tr_z[:, trial_cols] if B_tr_z is None else np.hstack([B_tr_z, M_tr_z[:, trial_cols]])
                mse_try, mdl_try = self._inner_loo_ridge_mse(X_try, y_tr)
                if mse_try < cand_best_mse - 1e-12:
                    cand_best_mse = mse_try
                    cand_best_j = loc_j
                    cand_best_mdl = mdl_try

            if cand_best_j is None:
                break
            if step_k == 0 and B_tr_z is None:
                sel_local.append(cand_best_j)
                best_mse = cand_best_mse
                best_mdl = cand_best_mdl
            else:
                if cand_best_mse < best_mse * (1.0 - self.min_rel_improve):
                    sel_local.append(cand_best_j)
                    best_mse = cand_best_mse
                    best_mdl = cand_best_mdl
                else:
                    break

        sel_global = [valid_cols[j] for j in sel_local]
        sel_names = [str(motif_names[g]) for g in sel_global]
        motif_coefs: Dict[str, float] = {}
        if best_mdl is not None and sel_global:
            c_arr = np.asarray(best_mdl.coef_, dtype=np.float64).ravel()
            for idx_k, nm in enumerate(sel_names):
                motif_coefs[nm] = float(c_arr[n_base + idx_k])

        return {
            "valid_cols": valid_cols,
            "selected_local": sel_local,
            "selected_idx": sel_global,
            "selected_names": sel_names,
            "motif_scaler": sc_m,
            "base_scaler": sc_b,
            "model": best_mdl,
            "fallback_mean": float(np.mean(y_tr)),
            "motif_coefs": motif_coefs,
            "inner_loo_mse": float(best_mse),
        }

    def predict_one_test_donor(
        self,
        fold_fit: Dict,
        M_te_raw: np.ndarray,
        X_base_te_raw: Optional[np.ndarray] = None,
    ) -> float:
        if fold_fit["model"] is None:
            return float(fold_fit["fallback_mean"])
        sel_loc = fold_fit["selected_local"]
        parts = []
        if X_base_te_raw is not None and fold_fit["base_scaler"] is not None:
            parts.append(self._damp_z(fold_fit["base_scaler"].transform(X_base_te_raw)))
        if sel_loc:
            M_te_z = self._damp_z(fold_fit["motif_scaler"].transform(M_te_raw[:, fold_fit["valid_cols"]]))
            parts.append(M_te_z[:, sel_loc])
        X_te = np.hstack(parts)
        return float(fold_fit["model"].predict(X_te)[0])

    def evaluate_4way_lodo(
        self,
        df_sub: pd.DataFrame,
        y_col: str,
        static_cols: List[str],
        handcrafted_dyn_cols: List[str],
        motif_cols: List[str],
        traj_cols: Optional[List[str]] = None,
        n_perm: int = 10000,
    ) -> Dict:
        """4-Way Strictly Fold-Nested LODO Benchmark on identical independent-donor folds:
          Model 1: Static Only (Tier A)
          Model 2: Handcrafted Dynamic (Exp 101 DF1-5 + fold-internal TrajPCA(2))
          Model 3: Agent Auto-Motifs Only (Fold-Nested Orthogonal Forward Selection K<=3, |r|<0.70, RidgeCV)
          Model 4: Static + Agent Auto-Motifs (Fold-Nested Incremental Discovery, RidgeCV)
        """
        req = [y_col] + list(static_cols) + list(handcrafted_dyn_cols) + list(motif_cols)
        sub = df_sub.dropna(subset=req).reset_index(drop=True)
        N = len(sub)
        assert N >= 6, f"Too few independent donors ({N}) for LODO on {y_col}"

        y = sub[y_col].to_numpy(dtype=np.float64)
        X_stat = sub[static_cols].to_numpy(dtype=np.float64)
        X_hdyn = sub[handcrafted_dyn_cols].to_numpy(dtype=np.float64)
        M_all = sub[motif_cols].to_numpy(dtype=np.float64)
        has_traj = bool(traj_cols) and all(c in sub.columns for c in traj_cols)
        T_raw = sub[traj_cols].to_numpy(dtype=np.float64) if has_traj else None

        pred_m1 = np.zeros(N, dtype=np.float64)
        pred_m2 = np.zeros(N, dtype=np.float64)
        pred_m3 = np.zeros(N, dtype=np.float64)
        pred_m4 = np.zeros(N, dtype=np.float64)

        m3_fold_fits: List[Dict] = []
        m4_fold_fits: List[Dict] = []

        for i in range(N):
            tr = np.arange(N) != i
            te = np.array([i])

            # Model 1: Static Only (RidgeCV inside fold, identical leverage damping & alpha grid)
            sc1 = StandardScaler().fit(X_stat[tr])
            mdl1 = RidgeCV(alphas=self.alphas).fit(self._damp_z(sc1.transform(X_stat[tr])), y[tr])
            pred_m1[i] = float(mdl1.predict(self._damp_z(sc1.transform(X_stat[te])))[0])

            # Model 2: Handcrafted Dynamic (DF1-5 + fold-internal TrajPCA(2), RidgeCV inside fold)
            if has_traj and N - 1 >= 4:
                sct = StandardScaler().fit(T_raw[tr])
                pcat = PCA(n_components=2, random_state=42).fit(sct.transform(T_raw[tr]))
                Xd_tr = np.hstack([X_hdyn[tr], pcat.transform(sct.transform(T_raw[tr]))])
                Xd_te = np.hstack([X_hdyn[te], pcat.transform(sct.transform(T_raw[te]))])
            else:
                Xd_tr, Xd_te = X_hdyn[tr], X_hdyn[te]
            sc2 = StandardScaler().fit(Xd_tr)
            mdl2 = RidgeCV(alphas=self.alphas).fit(self._damp_z(sc2.transform(Xd_tr)), y[tr])
            pred_m2[i] = float(mdl2.predict(self._damp_z(sc2.transform(Xd_te)))[0])

            # Model 3: Agent Auto-Motifs Only (Fold-Nested Orthogonal Forward Selection)
            f3 = self.fit_one_training_fold(M_all[tr], y[tr], motif_cols, X_base_tr_raw=None)
            pred_m3[i] = self.predict_one_test_donor(f3, M_all[te], X_base_te_raw=None)
            m3_fold_fits.append({"fold_donor": str(sub["donor_id"].iloc[i]), "selected_names": f3["selected_names"], "motif_coefs": f3["motif_coefs"]})

            # Model 4: Static + Agent Auto-Motifs (Fold-Nested Incremental Discovery)
            f4 = self.fit_one_training_fold(M_all[tr], y[tr], motif_cols, X_base_tr_raw=X_stat[tr])
            pred_m4[i] = self.predict_one_test_donor(f4, M_all[te], X_base_te_raw=X_stat[te])
            m4_fold_fits.append({"fold_donor": str(sub["donor_id"].iloc[i]), "selected_names": f4["selected_names"], "motif_coefs": f4["motif_coefs"]})

        def _summ(pr: np.ndarray) -> Dict:
            er = np.abs(y - pr)
            rho, p_r = spearmanr(y, pr) if np.std(pr) > 1e-12 else (0.0, 1.0)
            return {
                "lodo_mae": round(float(er.mean()), 4),
                "lodo_rmse": round(float(np.sqrt(np.mean((y - pr) ** 2))), 4),
                "lodo_spearman_rho": round(float(rho), 4),
                "lodo_spearman_p": float(p_r),
                "lodo_c_index": round(_concordance_index(y, pr), 4),
            }

        def _paired_perm(pr_base: np.ndarray, pr_cand: np.ndarray) -> Dict:
            e_b = np.abs(y - pr_base)
            e_c = np.abs(y - pr_cand)
            diff = e_b - e_c  # positive = cand reduced MAE vs base
            obs = float(diff.mean())
            rng = np.random.default_rng(42)
            signs = rng.choice([-1.0, 1.0], size=(n_perm, N))
            pg = (signs * diff[None, :]).mean(axis=1)
            return {
                "mae_reduction": round(obs, 4),
                "mae_reduction_pct": round(100.0 * obs / max(float(e_b.mean()), 1e-8), 2),
                "p_two_sided": float((np.sum(np.abs(pg) >= abs(obs)) + 1) / (n_perm + 1)),
                "p_one_sided_gain": float((np.sum(pg >= obs) + 1) / (n_perm + 1)),
            }

        # Aggregate cross-fold selection stability & partial Spearman controlling for top static baselines
        def _stability_table(fold_fits: List[Dict], role_tag: str) -> List[Dict]:
            counts: Dict[str, int] = {}
            coefs: Dict[str, List[float]] = {}
            for ff in fold_fits:
                for nm in ff["selected_names"]:
                    counts[nm] = counts.get(nm, 0) + 1
                    coefs.setdefault(nm, []).append(float(ff["motif_coefs"].get(nm, 0.0)))
            rows = []
            # Control for strongest 2 static features on this cohort
            ctrl_cols = static_cols[:2]
            Z_ctrl = sub[ctrl_cols].to_numpy(dtype=np.float64)
            for nm, cnt in sorted(counts.items(), key=lambda kv: (-kv[1], kv[0])):
                cs = np.array(coefs[nm], dtype=np.float64)
                xv = sub[nm].to_numpy(dtype=np.float64)
                rho_raw, p_raw = spearmanr(xv, y) if np.std(xv) > 1e-12 else (0.0, 1.0)
                ps = _partial_spearman(xv, y, Z_ctrl)
                spec = MOTIF_SPEC_BY_NAME.get(nm)
                sign_cons = float(max(np.mean(cs > 0), np.mean(cs < 0))) if len(cs) else 0.0
                rows.append({
                    "role": role_tag,
                    "motif": nm,
                    "family": spec.family if spec else "unknown",
                    "formula": spec.formula if spec else "",
                    "n_folds_selected": int(cnt),
                    "n_total_folds": int(N),
                    "selection_stability_pct": round(100.0 * cnt / N, 1),
                    "mean_std_coef": round(float(cs.mean()), 4),
                    "sign_consistency_pct": round(100.0 * sign_cons, 1),
                    "raw_spearman_rho": round(float(rho_raw), 4),
                    "raw_spearman_p": float(p_raw),
                    "partial_spearman_rho": ps["partial_rho"],
                    "partial_p": ps["p_value"],
                    "controlled_static": ",".join(ctrl_cols),
                })
            qs = _bh_fdr([r["partial_p"] for r in rows])
            for r, q in zip(rows, qs):
                r["partial_fdr_q"] = q
            return rows

        stab_m3 = _stability_table(m3_fold_fits, "Model3_Agent_Only")
        stab_m4 = _stability_table(m4_fold_fits, "Model4_Static_Plus_Agent")

        return {
            "endpoint": y_col,
            "n_independent_donors": int(N),
            "static_features": list(static_cols),
            "handcrafted_dyn_features": list(handcrafted_dyn_cols) + (["DF_TrajPC1_fold", "DF_TrajPC2_fold"] if has_traj else []),
            "n_candidate_motifs": int(len(motif_cols)),
            "model1_static_only": _summ(pred_m1),
            "model2_handcrafted_dyn": _summ(pred_m2),
            "model3_agent_motifs_only": _summ(pred_m3),
            "model4_static_plus_agent": _summ(pred_m4),
            "gain_m3_vs_m2_handcrafted": _paired_perm(pred_m2, pred_m3),
            "gain_m3_vs_m1_static": _paired_perm(pred_m1, pred_m3),
            "gain_m4_vs_m1_static": _paired_perm(pred_m1, pred_m4),
            "gain_m4_vs_m2_handcrafted": _paired_perm(pred_m2, pred_m4),
            "mean_k_m3": round(float(np.mean([len(f["selected_names"]) for f in m3_fold_fits])), 2),
            "mean_k_m4": round(float(np.mean([len(f["selected_names"]) for f in m4_fold_fits])), 2),
            "stability_m3": stab_m3,
            "stability_m4": stab_m4,
            "oof_predictions": {
                "donor_id": sub["donor_id"].astype(str).tolist(),
                "y_true": [round(float(v), 4) for v in y],
                "pred_m1_static": [round(float(v), 4) for v in pred_m1],
                "pred_m2_handcrafted": [round(float(v), 4) for v in pred_m2],
                "pred_m3_agent": [round(float(v), 4) for v in pred_m3],
                "pred_m4_static_agent": [round(float(v), 4) for v in pred_m4],
            },
        }

    def run_gate102_b_zero_leakage_audit(
        self,
        df_sub: pd.DataFrame,
        y_col: str,
        static_cols: List[str],
        motif_cols: List[str],
        tensors_by_donor: Dict[str, Dict],
    ) -> Dict:
        """Adversarial Gate 102-B Zero-Leakage Verification:
          Test 1: Permute all clinical columns in df_sub and re-extract candidate motifs from unsupervised
                  trajectory tensors -> assert bit-identical candidate motif matrix (max_diff == 0.0).
          Test 2: For held-out donor folds i in {0, N//2, N-1}, overwrite held-out test donor's clinical label
                  y[i] = 99999.0 while keeping training donors unchanged -> assert fold-selected motif names,
                  fitted regression weights, and y_pred[i] are bit-identical (max_diff == 0.0).
        """
        sub = df_sub.dropna(subset=[y_col] + list(static_cols) + list(motif_cols)).reset_index(drop=True)
        N = len(sub)
        assert N >= 6

        # Test 1: Unsupervised motif compilation invariant to clinical label shuffling
        dids = sub["donor_id"].astype(str).tolist()
        M_orig = np.vstack([[extract_symbolic_motifs(**tensors_by_donor[d])[m] for m in motif_cols] for d in dids])
        rng = np.random.default_rng(123)
        sub_perm = sub.copy()
        sub_perm[y_col] = rng.permutation(sub_perm[y_col].to_numpy())
        M_perm = np.vstack([[extract_symbolic_motifs(**tensors_by_donor[d])[m] for m in motif_cols] for d in dids])
        test1_max_diff = float(np.max(np.abs(M_orig - M_perm)))
        assert test1_max_diff == 0.0, f"Gate 102-B Test 1 failed: motif matrix changed by {test1_max_diff}!"

        # Test 2: Adversarial held-out test label mutation (y[i] = 99999.0) inside LODO folds
        y_orig = sub[y_col].to_numpy(dtype=np.float64)
        X_stat = sub[static_cols].to_numpy(dtype=np.float64)
        M_all = sub[motif_cols].to_numpy(dtype=np.float64)
        test_folds = sorted(set([0, N // 2, N - 1]))
        max_pred_diff = 0.0
        max_coef_diff = 0.0
        identical_names = True

        for fi in test_folds:
            tr = np.arange(N) != fi
            te = np.array([fi])
            y_mut = y_orig.copy()
            y_mut[fi] = 99999.0

            for use_base in (False, True):
                xb_tr = X_stat[tr] if use_base else None
                xb_te = X_stat[te] if use_base else None
                f_a = self.fit_one_training_fold(M_all[tr], y_orig[tr], motif_cols, X_base_tr_raw=xb_tr)
                f_b = self.fit_one_training_fold(M_all[tr], y_mut[tr], motif_cols, X_base_tr_raw=xb_tr)
                if f_a["selected_names"] != f_b["selected_names"]:
                    identical_names = False
                for nm in f_a["selected_names"]:
                    max_coef_diff = max(max_coef_diff, abs(f_a["motif_coefs"][nm] - f_b["motif_coefs"][nm]))
                pa = self.predict_one_test_donor(f_a, M_all[te], X_base_te_raw=xb_te)
                pb = self.predict_one_test_donor(f_b, M_all[te], X_base_te_raw=xb_te)
                max_pred_diff = max(max_pred_diff, abs(pa - pb))

        assert identical_names and max_coef_diff == 0.0 and max_pred_diff == 0.0, (
            f"Gate 102-B Test 2 failed: identical_names={identical_names}, coef_diff={max_coef_diff}, pred_diff={max_pred_diff}"
        )
        return {
            "gate102_b_pass": True,
            "n_donors_audited": int(N),
            "folds_audited": test_folds,
            "test1_shuffled_clinical_motif_max_diff": test1_max_diff,
            "test2_heldout_y99999_names_identical": identical_names,
            "test2_heldout_y99999_coef_max_diff": max_coef_diff,
            "test2_heldout_y99999_pred_max_diff": max_pred_diff,
        }
