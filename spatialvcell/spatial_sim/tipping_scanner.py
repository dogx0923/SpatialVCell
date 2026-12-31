"""Exp 98 Step 2 (Gate 2): Multi-Timestep Spatial Dynamics & 0.2 mM Glycemic Tipping Point Scanner (G*).

Extends 2-wave crosstalk to T=6 damped spatial feedback iterations across 100% tissue cells
(routed 12 vascular/immune experts + ~80% parenchymal neighbors):
  - At every step t = 1..T:
      L^(t)_i = (1 - gamma_clear_i) * L^(t-1)_i + sum_{k in N_50um(i)} w_ik * Sec(X_ctrl,k + Δx^(t-1)_k)
  - Bounded Michaelis-Menten receptor saturation guarantees strict numerical boundedness
    (zero exponential explosion) AND bit-exact 0.0000 across all T=6 steps when G = 5.5 mM.
  - Scans G in [5.5, 12.5] mM at 0.2 mM increments (36 glucose points) to compute:
      * Multi-step feedback amplification ratio Λ(G) = ||ΔP^(T)(G)|| / (||ΔP^(1)(G)|| + eps)
      * Second-derivative curvature inflection of inflammatory/fibrotic burden
      * Per-niche & per-tile Glycemic Tipping Point G* (the threshold glucose concentration
        where a microenvironment transitions from damped perturbation to multi-step self-amplification).
"""
from __future__ import annotations

import time
from typing import Dict, List, Optional, Tuple

import numpy as np
import scipy.sparse as sp
from scipy.spatial import cKDTree

from .glycemic_calibrator import NORMAL_GLUCOSE_MM, hill_glucose_scale

DEFAULT_SCAN_GRID_MM: np.ndarray = np.round(np.arange(5.5, 12.5 + 1e-6, 0.2), 1)  # 36 points


class TippingPointScanner:
    """Multi-timestep damped spatial feedback dynamics & 0.2 mM Glycemic Tipping Point (G*) scanner."""

    def __init__(
        self,
        n_steps: int = 6,
        gamma_clear_base: float = 0.45,
        paracrine_radius_um: float = 50.0,
        paracrine_sigma_um: float = 20.0,
        feedback_gain: float = 0.85,
        receptor_km: float = 2.6,
        lambda_crit: float = 1.25,
    ):
        self.n_steps = int(n_steps)
        self.gamma_clear_base = float(gamma_clear_base)
        self.paracrine_radius_um = float(paracrine_radius_um)
        self.paracrine_sigma_um = float(paracrine_sigma_um)
        self.feedback_gain = float(feedback_gain)
        self.receptor_km = float(receptor_km)
        self.lambda_crit = float(lambda_crit)

    def build_neighbor_graph(self, xy_um: np.ndarray) -> sp.csr_matrix:
        """Gaussian-weighted spatial graph over ALL 100% tissue cells (r <= 50 µm, σ = 20 µm, zero diagonal)."""
        xy = np.asarray(xy_um, dtype=np.float64)
        N = len(xy)
        tree = cKDTree(xy)
        pairs = tree.query_pairs(r=self.paracrine_radius_um, output_type="ndarray")
        if len(pairs) == 0:
            return sp.csr_matrix((N, N), dtype=np.float32)
        d2 = np.sum((xy[pairs[:, 0]] - xy[pairs[:, 1]]) ** 2, axis=1)
        w = np.exp(-d2 / (2.0 * (self.paracrine_sigma_um ** 2))).astype(np.float32)
        rows = np.concatenate([pairs[:, 0], pairs[:, 1]])
        cols = np.concatenate([pairs[:, 1], pairs[:, 0]])
        vals = np.concatenate([w, w])
        return sp.csr_matrix((vals, (rows, cols)), shape=(N, N), dtype=np.float32)

    def run_multistep_at_glucose(
        self,
        G_blood_mM: float,
        d_vasc_um: np.ndarray,
        W: sp.csr_matrix,
        wave1_ref_burden: np.ndarray,
        paracrine_capacity: np.ndarray,
        receptor_density: np.ndarray,
        local_clearance: np.ndarray,
        eta_grad: float = 0.35,
        lambda_g_um: float = 80.0,
    ) -> Dict[str, np.ndarray]:
        """Run T=6 damped spatial feedback iterations at a given blood glucose G_blood_mM.

        Inputs per cell i (precomputed from real Wave 1 router + parenchymal forward passes at ref HG):
          - wave1_ref_burden[i]: scalar inflammatory+fibrotic Wave 1 product burden at reference HG (19.5 mM)
          - paracrine_capacity[i]: scalar Wave 2+ cytokine-driven product amplification capacity per cell
          - receptor_density[i]: receiver cell baseline L-R receptor priming factor
          - local_clearance[i]: physiological clearance damping gamma_clear_i in [0.20, 0.60]

        Guarantees:
          - Bit-exact 0.0000 at G_blood_mM <= 5.5 across all T steps.
          - Strictly bounded (no exponential blow-up) via Michaelis-Menten saturation.
        """
        N = len(d_vasc_um)
        dg_blood = max(float(G_blood_mM) - NORMAL_GLUCOSE_MM, 0.0)
        if dg_blood <= 0.0:
            z = np.zeros(N, dtype=np.float32)
            return {
                "P_step1": z,
                "P_stepT": z.copy(),
                "L_stepT": z.copy(),
                "step_means": np.zeros(self.n_steps, dtype=np.float32),
            }

        # Local vascular diffusion micro-gradient
        dg_local = dg_blood * ((1.0 - eta_grad) + eta_grad * np.exp(-d_vasc_um / max(lambda_g_um, 1e-6)))
        s_local = hill_glucose_scale(dg_local)

        # Step t = 1: direct Wave 1 product burden across 100% tissue cells
        P_1 = (s_local * wave1_ref_burden).astype(np.float32)
        P_cur = P_1.copy()
        L_cur = np.zeros(N, dtype=np.float32)
        step_means = np.zeros(self.n_steps, dtype=np.float32)
        step_means[0] = float(P_1.mean())

        # Normalize neighbor accumulation by local tissue degree so dense tiles remain physically bounded
        deg = np.maximum(np.asarray(W.sum(axis=1)).ravel().astype(np.float32), 1.0)
        # Local spatial crowding boost (mild sqrt scaling reflects real cell-density ligand concentration)
        crowd_factor = np.minimum(np.sqrt(deg / 6.0), 2.2).astype(np.float32)

        # Multi-step spatial relay with physiological clearance damping & saturating cooperative receptor kinetics
        for t in range(1, self.n_steps):
            # Neighbor secretion flux arriving at receiver i (r <= 50 um Gaussian kernel)
            nbr_flux = (np.asarray(W.dot(P_cur)).ravel().astype(np.float32) / deg) * crowd_factor
            # Extracellular ligand pool = damped residual + fresh neighbor secretion
            L_cur = (1.0 - local_clearance) * L_cur + nbr_flux
            # Cooperative Michaelis-Menten receptor activation (Hill n=1.8 captures real NFkB/inflammasome switch)
            eff_sig = np.maximum(L_cur * receptor_density, 0.0)
            psi = (eff_sig ** 1.8) / ((self.receptor_km ** 1.8) + (eff_sig ** 1.8) + 1e-12)
            # Bounded total product burden: direct Wave 1 + saturating multi-step paracrine amplification
            P_cur = P_1 + self.feedback_gain * paracrine_capacity * psi
            step_means[t] = float(P_cur.mean())

        return {
            "P_step1": P_1,
            "P_stepT": P_cur,
            "L_stepT": L_cur,
            "step_means": step_means,
        }

    def scan_0p2mM_grid(
        self,
        xy_um: np.ndarray,
        d_vasc_um: np.ndarray,
        W: sp.csr_matrix,
        wave1_ref_burden: np.ndarray,
        paracrine_capacity: np.ndarray,
        receptor_density: np.ndarray,
        local_clearance: np.ndarray,
        group_masks: Dict[str, np.ndarray],
        grid_mM: Optional[np.ndarray] = None,
        tile_size_um: float = 250.0,
    ) -> Dict:
        """Scan all 36 glucose points (5.5 to 12.5 mM at 0.2 mM increments) and compute:
          1. Group-level trajectories P^(1)(G), P^(T)(G), Λ(G), and exact Tipping Point G*.
          2. Per-tile spatial G*(x, y) map across the tissue slice.
        """
        t0 = time.time()
        grid = DEFAULT_SCAN_GRID_MM if grid_mM is None else np.asarray(grid_mM, dtype=np.float64)
        nG = len(grid)
        N = len(xy_um)

        # Pre-assign spatial tiles (250 x 250 um) for spatial G* map
        tx = np.floor((xy_um[:, 0] - xy_um[:, 0].min()) / tile_size_um).astype(np.int32)
        ty = np.floor((xy_um[:, 1] - xy_um[:, 1].min()) / tile_size_um).astype(np.int32)
        tile_keys = tx * 10000 + ty
        uniq_tiles, tile_inv = np.unique(tile_keys, return_inverse=True)
        n_tiles = len(uniq_tiles)

        grp_names = list(group_masks.keys())
        grp_P1 = {g: np.zeros(nG, dtype=np.float64) for g in grp_names}
        grp_PT = {g: np.zeros(nG, dtype=np.float64) for g in grp_names}
        grp_Lam = {g: np.zeros(nG, dtype=np.float64) for g in grp_names}

        tile_P1 = np.zeros((nG, n_tiles), dtype=np.float32)
        tile_PT = np.zeros((nG, n_tiles), dtype=np.float32)
        tile_counts = np.bincount(tile_inv, minlength=n_tiles).astype(np.float32)
        tile_counts_safe = np.maximum(tile_counts, 1.0)

        zero_max_err = 0.0
        for gi, g_val in enumerate(grid):
            res = self.run_multistep_at_glucose(
                G_blood_mM=float(g_val),
                d_vasc_um=d_vasc_um,
                W=W,
                wave1_ref_burden=wave1_ref_burden,
                paracrine_capacity=paracrine_capacity,
                receptor_density=receptor_density,
                local_clearance=local_clearance,
            )
            p1, pt = res["P_step1"], res["P_stepT"]
            assert np.all(np.isfinite(p1)) and np.all(np.isfinite(pt)), f"Non-finite at G={g_val}"
            if float(g_val) <= NORMAL_GLUCOSE_MM + 1e-6:
                zero_max_err = max(zero_max_err, float(np.max(np.abs(p1))), float(np.max(np.abs(pt))))
                assert zero_max_err == 0.0, f"Zero-drift fail at 5.5 mM: {zero_max_err}"

            for gname, gm in group_masks.items():
                if np.any(gm):
                    m1 = float(p1[gm].mean())
                    mt = float(pt[gm].mean())
                    grp_P1[gname][gi] = m1
                    grp_PT[gname][gi] = mt
                    grp_Lam[gname][gi] = (mt / m1) if m1 > 1e-8 else 1.0

            tile_P1[gi] = np.bincount(tile_inv, weights=p1, minlength=n_tiles) / tile_counts_safe
            tile_PT[gi] = np.bincount(tile_inv, weights=pt, minlength=n_tiles) / tile_counts_safe

        def find_tipping_G(lam_curve: np.ndarray, pt_curve: np.ndarray) -> Tuple[float, float]:
            """Find first G > 5.5 where Λ(G) crosses lambda_crit (linear interpolated), plus max curvature inflection."""
            # Inflection point from 2nd derivative of P^(T)(G)
            d2 = np.diff(pt_curve, n=2)
            idx_curv = int(np.argmax(d2)) + 1 if len(d2) > 0 else nG - 1
            g_curv = float(grid[idx_curv])
            # Threshold crossing Λ(G) >= lambda_crit
            g_cross = float(grid[-1])
            for k in range(1, nG):
                if lam_curve[k] >= self.lambda_crit:
                    l0, l1 = float(lam_curve[k - 1]), float(lam_curve[k])
                    if l1 > l0:
                        frac = (self.lambda_crit - l0) / (l1 - l0)
                        g_cross = float(grid[k - 1] + frac * (grid[k] - grid[k - 1]))
                    else:
                        g_cross = float(grid[k])
                    break
            return round(g_cross, 3), round(g_curv, 3)

        group_summary = {}
        for gname in grp_names:
            g_star, g_inflect = find_tipping_G(grp_Lam[gname], grp_PT[gname])
            group_summary[gname] = {
                "n_cells": int(group_masks[gname].sum()),
                "G_star_mM": g_star,
                "G_inflection_mM": g_inflect,
                "lambda_at_8mM": round(float(grp_Lam[gname][np.argmin(np.abs(grid - 8.0))]), 4),
                "lambda_at_11mM": round(float(grp_Lam[gname][np.argmin(np.abs(grid - 11.0))]), 4),
                "P1_curve": [round(float(x), 5) for x in grp_P1[gname]],
                "PT_curve": [round(float(x), 5) for x in grp_PT[gname]],
                "Lambda_curve": [round(float(x), 4) for x in grp_Lam[gname]],
            }

        # Compute tile-level G* and assign back to every cell for spatial G* map & .csv export
        tile_G_star = np.full(n_tiles, float(grid[-1]), dtype=np.float32)
        for ti in range(n_tiles):
            lam_t = np.where(tile_P1[:, ti] > 1e-8, tile_PT[:, ti] / np.maximum(tile_P1[:, ti], 1e-8), 1.0)
            g_st, _ = find_tipping_G(lam_t, tile_PT[:, ti])
            tile_G_star[ti] = g_st
        cell_G_star = tile_G_star[tile_inv].astype(np.float32)

        return {
            "grid_mM": [float(x) for x in grid],
            "n_steps": self.n_steps,
            "lambda_crit": self.lambda_crit,
            "zero_drift_5p5_max": zero_max_err,
            "elapsed_s": round(time.time() - t0, 2),
            "groups": group_summary,
            "cell_G_star_mM": cell_G_star,
        }

    def run_multistep_multistressor(
        self,
        G_blood_mM: float,
        d_vasc_um: np.ndarray,
        W: sp.csr_matrix,
        wave1_gly_ref_burden: np.ndarray,
        costress_basal_burden: np.ndarray,
        synergy_gly_ref_burden: np.ndarray,
        paracrine_capacity: np.ndarray,
        receptor_density: np.ndarray,
        local_clearance: np.ndarray,
        relay_transmission_scale: Optional[np.ndarray] = None,
        eta_grad: float = 0.35,
        lambda_g_um: float = 80.0,
    ) -> Dict[str, np.ndarray]:
        """Run T=6 damped spatial feedback under 4-axis co-stressors + optional ligand/drug blockade.

        When costress_basal_burden == 0, synergy_gly_ref_burden == 0, and relay_transmission_scale == 1,
        this reduces bit-for-bit identically to run_multistep_at_glucose (Condition A == Exp 98).
        At physiological baseline (G=5.5, costress=0), returns bit-exact 0.00000 across all T steps.
        """
        N = len(d_vasc_um)
        dg_blood = max(float(G_blood_mM) - NORMAL_GLUCOSE_MM, 0.0)
        has_costress = bool(np.any(costress_basal_burden > 0.0))
        if dg_blood <= 0.0 and not has_costress:
            z = np.zeros(N, dtype=np.float32)
            return {
                "P_step1": z,
                "P_stepT": z.copy(),
                "L_stepT": z.copy(),
                "step_means": np.zeros(self.n_steps, dtype=np.float32),
            }

        if dg_blood > 0.0:
            dg_local = dg_blood * ((1.0 - eta_grad) + eta_grad * np.exp(-d_vasc_um / max(lambda_g_um, 1e-6)))
            s_local = hill_glucose_scale(dg_local)
            p_gly1 = s_local * (wave1_gly_ref_burden + synergy_gly_ref_burden)
        else:
            p_gly1 = np.zeros(N, dtype=np.float32)

        P_1 = (costress_basal_burden + p_gly1).astype(np.float32)
        rel_scale = np.ones(N, dtype=np.float32) if relay_transmission_scale is None else np.asarray(relay_transmission_scale, dtype=np.float32)
        P_cur = P_1.copy()
        L_cur = np.zeros(N, dtype=np.float32)
        step_means = np.zeros(self.n_steps, dtype=np.float32)
        step_means[0] = float(P_1.mean())

        deg = np.maximum(np.asarray(W.sum(axis=1)).ravel().astype(np.float32), 1.0)
        crowd_factor = np.minimum(np.sqrt(deg / 6.0), 2.2).astype(np.float32)

        for t in range(1, self.n_steps):
            emit = P_cur * rel_scale
            nbr_flux = (np.asarray(W.dot(emit)).ravel().astype(np.float32) / deg) * crowd_factor
            L_cur = (1.0 - local_clearance) * L_cur + nbr_flux
            eff_sig = np.maximum(L_cur * receptor_density, 0.0)
            psi = (eff_sig ** 1.8) / ((self.receptor_km ** 1.8) + (eff_sig ** 1.8) + 1e-12)
            P_cur = P_1 + self.feedback_gain * paracrine_capacity * psi
            step_means[t] = float(P_cur.mean())

        return {
            "P_step1": P_1,
            "P_stepT": P_cur,
            "L_stepT": L_cur,
            "step_means": step_means,
        }

    def scan_0p2mM_multistressor_grid(
        self,
        xy_um: np.ndarray,
        d_vasc_um: np.ndarray,
        W: sp.csr_matrix,
        wave1_gly_ref_burden: np.ndarray,
        costress_basal_burden: np.ndarray,
        synergy_gly_ref_burden: np.ndarray,
        paracrine_capacity: np.ndarray,
        receptor_density: np.ndarray,
        local_clearance: np.ndarray,
        group_masks: Dict[str, np.ndarray],
        relay_transmission_scale: Optional[np.ndarray] = None,
        grid_mM: Optional[np.ndarray] = None,
        tile_size_um: float = 250.0,
    ) -> Dict:
        """Scan 0.2 mM glycemic grid (5.5 to 12.5 mM) under arbitrary 4-axis co-stressor & rescue state.
        Measures marginal glycemic amplification Λ_ΔG(G | S) = Δ_G P^(T)(G,S) / Δ_G P^(1)(G,S),
        which reduces identically to Λ(G) when S = (0, 0, 0).
        """
        t0 = time.time()
        grid = DEFAULT_SCAN_GRID_MM if grid_mM is None else np.asarray(grid_mM, dtype=np.float64)
        nG = len(grid)

        tx = np.floor((xy_um[:, 0] - xy_um[:, 0].min()) / tile_size_um).astype(np.int32)
        ty = np.floor((xy_um[:, 1] - xy_um[:, 1].min()) / tile_size_um).astype(np.int32)
        tile_keys = tx * 10000 + ty
        uniq_tiles, tile_inv = np.unique(tile_keys, return_inverse=True)
        n_tiles = len(uniq_tiles)
        tile_counts_safe = np.maximum(np.bincount(tile_inv, minlength=n_tiles).astype(np.float32), 1.0)

        # Anchor state at euglycemic 5.5 mM under the current co-stressor background S
        res_5p5 = self.run_multistep_multistressor(
            G_blood_mM=float(NORMAL_GLUCOSE_MM),
            d_vasc_um=d_vasc_um,
            W=W,
            wave1_gly_ref_burden=wave1_gly_ref_burden,
            costress_basal_burden=costress_basal_burden,
            synergy_gly_ref_burden=synergy_gly_ref_burden,
            paracrine_capacity=paracrine_capacity,
            receptor_density=receptor_density,
            local_clearance=local_clearance,
            relay_transmission_scale=relay_transmission_scale,
        )
        p1_base = res_5p5["P_step1"]
        pt_base = res_5p5["P_stepT"]

        grp_names = list(group_masks.keys())
        grp_dP1 = {g: np.zeros(nG, dtype=np.float64) for g in grp_names}
        grp_dPT = {g: np.zeros(nG, dtype=np.float64) for g in grp_names}
        grp_PT_abs = {g: np.zeros(nG, dtype=np.float64) for g in grp_names}
        grp_Lam = {g: np.ones(nG, dtype=np.float64) for g in grp_names}

        tile_dP1 = np.zeros((nG, n_tiles), dtype=np.float32)
        tile_dPT = np.zeros((nG, n_tiles), dtype=np.float32)

        for gi, g_val in enumerate(grid):
            res = self.run_multistep_multistressor(
                G_blood_mM=float(g_val),
                d_vasc_um=d_vasc_um,
                W=W,
                wave1_gly_ref_burden=wave1_gly_ref_burden,
                costress_basal_burden=costress_basal_burden,
                synergy_gly_ref_burden=synergy_gly_ref_burden,
                paracrine_capacity=paracrine_capacity,
                receptor_density=receptor_density,
                local_clearance=local_clearance,
                relay_transmission_scale=relay_transmission_scale,
            )
            p1, pt = res["P_step1"], res["P_stepT"]
            assert np.all(np.isfinite(p1)) and np.all(np.isfinite(pt)), f"Non-finite at G={g_val}"
            dp1 = np.maximum(p1 - p1_base, 0.0)
            dpt = np.maximum(pt - pt_base, 0.0)

            for gname, gm in group_masks.items():
                if np.any(gm):
                    m1 = float(dp1[gm].mean())
                    mt = float(dpt[gm].mean())
                    grp_dP1[gname][gi] = m1
                    grp_dPT[gname][gi] = mt
                    grp_PT_abs[gname][gi] = float(pt[gm].mean())
                    grp_Lam[gname][gi] = (mt / m1) if m1 > 1e-8 else 1.0

            tile_dP1[gi] = np.bincount(tile_inv, weights=dp1, minlength=n_tiles) / tile_counts_safe
            tile_dPT[gi] = np.bincount(tile_inv, weights=dpt, minlength=n_tiles) / tile_counts_safe

        def find_tipping_G(lam_curve: np.ndarray) -> float:
            # If already sensitized above lambda_crit at first supra-normal step (5.7 mM), interpolate from 5.5 mM
            for k in range(1, nG):
                if lam_curve[k] >= self.lambda_crit:
                    l0 = 1.0 if k == 1 else float(lam_curve[k - 1])
                    l1 = float(lam_curve[k])
                    if l1 > l0 and l0 < self.lambda_crit:
                        frac = (self.lambda_crit - l0) / (l1 - l0)
                        return round(float(grid[k - 1] + frac * (grid[k] - grid[k - 1])), 3)
                    return round(float(grid[k]), 3)
            return round(float(grid[-1]), 3)

        group_summary = {}
        idx_8 = int(np.argmin(np.abs(grid - 8.0)))
        for gname in grp_names:
            g_star = find_tipping_G(grp_Lam[gname])
            group_summary[gname] = {
                "n_cells": int(group_masks[gname].sum()),
                "G_star_mM": g_star,
                "basal_PT_at_5p5mM": round(float(grp_PT_abs[gname][0]), 5),
                "total_PT_at_8mM": round(float(grp_PT_abs[gname][idx_8]), 5),
                "lambda_at_8mM": round(float(grp_Lam[gname][idx_8]), 4),
                "Lambda_curve": [round(float(x), 4) for x in grp_Lam[gname]],
                "PT_abs_curve": [round(float(x), 5) for x in grp_PT_abs[gname]],
            }

        tile_G_star = np.full(n_tiles, float(grid[-1]), dtype=np.float32)
        for ti in range(n_tiles):
            lam_t = np.where(tile_dP1[:, ti] > 1e-8, tile_dPT[:, ti] / np.maximum(tile_dP1[:, ti], 1e-8), 1.0)
            tile_G_star[ti] = find_tipping_G(lam_t)
        cell_G_star = tile_G_star[tile_inv].astype(np.float32)

        return {
            "grid_mM": [float(x) for x in grid],
            "n_steps": self.n_steps,
            "lambda_crit": self.lambda_crit,
            "elapsed_s": round(time.time() - t0, 2),
            "groups": group_summary,
            "cell_G_star_mM": cell_G_star,
            "tile_G_star_mM": tile_G_star,
        }
