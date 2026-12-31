"""Exp 98 Step 3 (Gate 3): Three Continuous Tissue-Level Pathology Risk Fields (PathologyFieldBuilder).

Integrates 100% whole-tissue single-cell two-tier product changes via a 2D Gaussian spatial
diffusion kernel (σ = 35 µm) into 3 clinically intuitive, zero-baseline (strictly 0.0000 at 5.5 mM)
pathology warning fields:
  1. Microvascular_Leakage_Risk:
       Perivascular ΔVEGFA + ΔANGPT2 + ΔEDN1 + endothelial (-ΔNO_Bioavailability) + podocyte/pericyte barrier loss.
  2. Immune_Recruitment_Field (Φ_recruit + chemotactic vector field pointing toward attracting hotspots):
       Chemokine diffusion potential (ΔCCL2 + ΔCXCL8 + ΔCXCL10 + ΔCCL5) coupled with local endothelial
       adhesion handles (ΔVCAM1 + ΔICAM1), plus finite-difference chemotactic arrows (u_x, u_y).
  3. Fibrosis_Expansion_Front:
       Local net pro-fibrotic ECM deposition rate (ΔCOL1A1 + ΔCOL1A2 + ΔCOL3A1 + ΔFN1 + ΔTGFB1 + ΔTIMP1),
       highlighting unscarred-yet-accelerating frontier regions (zone=0/1) & running spatial enrichment
       testing at the 0–100 µm outer ring around real fibrotic lesions (zone=2) vs distant background.
"""
from __future__ import annotations

from typing import Dict, Optional, Tuple

import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.spatial import cKDTree
from scipy.stats import mannwhitneyu


class PathologyFieldBuilder:
    """2D Gaussian-diffused tissue-level pathology warning field integrator (strict 0.0000 at 5.5 mM)."""

    def __init__(self, grid_step_um: float = 25.0, sigma_um: float = 35.0):
        self.grid_step_um = float(grid_step_um)
        self.sigma_um = float(sigma_um)
        self.sigma_px = self.sigma_um / self.grid_step_um

    def compute_cell_risk_scores(
        self,
        cell_types: np.ndarray,
        t1_cp10k: Dict[str, np.ndarray],
        t2_flux: Dict[str, np.ndarray],
        X_ctrl_barrier: Optional[np.ndarray] = None,
        dx_barrier: Optional[np.ndarray] = None,
    ) -> Dict[str, np.ndarray]:
        """Compute per-cell raw contributions to each of the 3 pathology warning fields.
        Bit-exact 0.0000 whenever all ΔProducts == 0.0."""
        N = len(cell_types)
        cts = np.asarray(cell_types).astype(str)

        def pos_log(arr: Optional[np.ndarray]) -> np.ndarray:
            if arr is None:
                return np.zeros(N, dtype=np.float32)
            a = np.maximum(np.asarray(arr, dtype=np.float32), 0.0)
            return np.where(a > 0.0, np.log1p(a), 0.0).astype(np.float32)

        def neg_mag(arr: Optional[np.ndarray]) -> np.ndarray:
            if arr is None:
                return np.zeros(N, dtype=np.float32)
            a = np.maximum(-np.asarray(arr, dtype=np.float32), 0.0)
            return a.astype(np.float32)

        # 1. Microvascular Leakage Risk
        is_vasc_bar = np.isin(cts, ["capillary_ec", "arterial_ec", "venous_ec", "pericyte", "vsmc", "parenchyma_podocyte"])
        leak_perm = pos_log(t1_cp10k.get("VEGFA")) + pos_log(t1_cp10k.get("ANGPT2")) + pos_log(t1_cp10k.get("EDN1"))
        no_loss = 1.5 * neg_mag(t2_flux.get("NO_Bioavailability"))
        barrier_loss = np.zeros(N, dtype=np.float32)
        if dx_barrier is not None:
            barrier_loss = np.where(cts == "parenchyma_podocyte", 2.0 * neg_mag(dx_barrier), 0.0).astype(np.float32)
        cell_leak = np.where(is_vasc_bar, leak_perm + no_loss + barrier_loss, 0.35 * leak_perm).astype(np.float32)

        # 2. Immune Recruitment Potential (chemokines + endothelial adhesion handles)
        chemo = (
            pos_log(t1_cp10k.get("CCL2"))
            + pos_log(t1_cp10k.get("CXCL8"))
            + pos_log(t1_cp10k.get("CXCL10"))
            + pos_log(t1_cp10k.get("CCL5"))
        )
        adhesion = pos_log(t1_cp10k.get("VCAM1")) + pos_log(t1_cp10k.get("ICAM1"))
        is_ec = np.isin(cts, ["capillary_ec", "arterial_ec", "venous_ec"])
        cell_recruit = (chemo + np.where(is_ec, 1.5 * adhesion, 0.5 * adhesion)).astype(np.float32)

        # 3. Fibrosis Expansion Front (pro-fibrotic ECM net deposition rate)
        cell_fibro = (
            pos_log(t1_cp10k.get("COL1A1"))
            + pos_log(t1_cp10k.get("COL1A2"))
            + pos_log(t1_cp10k.get("COL3A1"))
            + pos_log(t1_cp10k.get("FN1"))
            + pos_log(t1_cp10k.get("TGFB1"))
            + pos_log(t1_cp10k.get("TIMP1"))
        ).astype(np.float32)

        return {
            "cell_leakage_risk": cell_leak,
            "cell_recruitment_score": cell_recruit,
            "cell_fibrosis_rate": cell_fibro,
        }

    def build_2d_fields(
        self,
        xy_um: np.ndarray,
        cell_scores: Dict[str, np.ndarray],
        niche_zones: Optional[np.ndarray] = None,
    ) -> Dict:
        """Project single-cell scores onto a 25 µm 2D grid, smooth with Gaussian kernel σ = 35 µm,
        compute chemotactic gradient vectors (u_x, u_y), and evaluate Gate 3 spatial enrichment."""
        xy = np.asarray(xy_um, dtype=np.float64)
        xmin, ymin = float(xy[:, 0].min()) - self.grid_step_um, float(xy[:, 1].min()) - self.grid_step_um
        xmax, ymax = float(xy[:, 0].max()) + self.grid_step_um, float(xy[:, 1].max()) + self.grid_step_um
        nx = int(np.ceil((xmax - xmin) / self.grid_step_um)) + 1
        ny = int(np.ceil((ymax - ymin) / self.grid_step_um)) + 1

        ix = np.clip(((xy[:, 0] - xmin) / self.grid_step_um).astype(np.int32), 0, nx - 1)
        iy = np.clip(((xy[:, 1] - ymin) / self.grid_step_um).astype(np.int32), 0, ny - 1)

        # Tissue density mask (Gaussian-smoothed cell count per grid pixel)
        cnt_grid = np.zeros((ny, nx), dtype=np.float64)
        np.add.at(cnt_grid, (iy, ix), 1.0)
        dens = gaussian_filter(cnt_grid, sigma=self.sigma_px, mode="constant", cval=0.0)
        tissue_mask = dens > 0.03

        def diffuse(vals: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
            v = np.asarray(vals, dtype=np.float64)
            if not np.any(v != 0.0):
                z_grid = np.zeros((ny, nx), dtype=np.float32)
                return z_grid, np.zeros(len(v), dtype=np.float32)
            acc = np.zeros((ny, nx), dtype=np.float64)
            np.add.at(acc, (iy, ix), v)
            # True 2D Gaussian-diffused spatial flux field (preserves real cellular density & paracrine spillover)
            sm = gaussian_filter(acc, sigma=self.sigma_px, mode="constant", cval=0.0)
            fld = np.where(tissue_mask, sm, 0.0).astype(np.float32)
            sampled = fld[iy, ix].astype(np.float32)
            return fld, sampled

        leak_grid, cell_leak_fld = diffuse(cell_scores["cell_leakage_risk"])
        rec_grid, cell_rec_fld = diffuse(cell_scores["cell_recruitment_score"])
        fib_grid, cell_fib_fld = diffuse(cell_scores["cell_fibrosis_rate"])

        # Chemotactic recruitment gradient vectors pointing UP recruitment concentration (+∇Φ_recruit)
        # (equivalently down energy potential -∇(-Φ_recruit))
        gy, gx = np.gradient(rec_grid.astype(np.float64), self.grid_step_um)
        gx = np.where(tissue_mask, gx, 0.0).astype(np.float32)
        gy = np.where(tissue_mask, gy, 0.0).astype(np.float32)

        # Gate 3 Spatial Enrichment Check on Fibrosis_Expansion_Front:
        # Compare 0-100 um outer ring around real fibrotic lesions (zone==2) vs distant background (>200 um)
        enrichment_audit = {"tested": False}
        is_frontier_cell = np.zeros(len(xy), dtype=bool)
        if niche_zones is not None:
            z = np.asarray(niche_zones)
            lesion_m = z == 2
            non_lesion_m = z != 2
            if lesion_m.sum() >= 20 and non_lesion_m.sum() >= 20:
                tree_les = cKDTree(xy[lesion_m])
                d_les, _ = tree_les.query(xy, k=1)
                ring_0_100 = non_lesion_m & (d_les > 0.0) & (d_les <= 100.0)
                far_bg = non_lesion_m & (d_les > 200.0)
                if ring_0_100.sum() >= 10 and far_bg.sum() >= 10:
                    r_vals = cell_fib_fld[ring_0_100]
                    f_vals = cell_fib_fld[far_bg]
                    p_mwu = float(mannwhitneyu(r_vals, f_vals, alternative="two-sided").pvalue)
                    enrichment_audit = {
                        "tested": True,
                        "n_ring_0_100um": int(ring_0_100.sum()),
                        "n_far_gt200um": int(far_bg.sum()),
                        "mean_ring_0_100um": round(float(r_vals.mean()), 5),
                        "mean_far_gt200um": round(float(f_vals.mean()), 5),
                        "fold_enrichment": round(float(r_vals.mean() / max(float(f_vals.mean()), 1e-8)), 4),
                        "mwu_p": p_mwu,
                        "gate3_pass_p_lt_0p001": bool(p_mwu < 0.001 and r_vals.mean() > f_vals.mean()),
                    }
                # Mark unscarred-yet-accelerating frontier cells (non-lesion cells above 75th percentile of fibrosis rate)
                thr75 = float(np.percentile(cell_fib_fld[non_lesion_m], 75)) if np.any(cell_fib_fld[non_lesion_m] > 0) else 0.0
                is_frontier_cell = non_lesion_m & (cell_fib_fld > thr75) & (thr75 > 0.0)

        return {
            "extent_um": [xmin, xmax, ymin, ymax],
            "grid_step_um": self.grid_step_um,
            "sigma_um": self.sigma_um,
            "tissue_mask": tissue_mask,
            "leakage_grid": leak_grid,
            "recruitment_grid": rec_grid,
            "recruitment_grad_x": gx,
            "recruitment_grad_y": gy,
            "fibrosis_grid": fib_grid,
            "cell_leakage_field": cell_leak_fld,
            "cell_recruitment_field": cell_rec_fld,
            "cell_fibrosis_field": cell_fib_fld,
            "is_fibrosis_frontier_cell": is_frontier_cell,
            "gate3_fibrosis_enrichment": enrichment_audit,
        }
