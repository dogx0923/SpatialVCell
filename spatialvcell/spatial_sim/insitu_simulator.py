"""Step 2 (Gate 2): In-Situ Tissue Simulator (InSituTissueSimulator).

Instantiates every routed virtual cell on its native tissue coordinates (x_um, y_um, z_um)
with its SpotDiff-Full imputed expression baseline, and executes a 2-wave spatial cascade:
  1. Perivascular glucose diffusion micro-gradient:
       ΔG_i = ΔG_blood * ((1 - η) + η * exp(-d_vasc(i) / λ_G)),  λ_G = 80 µm, η = 0.35
     (with ablation switch η = 0.0 for uniform glucose elevation).
  2. Wave 1 (In-situ direct glucose sensing):
       Δx_wave1 = GlycemicStimulusCalibrator.predict_delta_glucose(adata, ΔG_i)
  3. Wave 2 (Spatial neighbor paracrine relay, r <= 50 µm, Gaussian σ = 20 µm):
       - Computes positive Wave 1 ligand induction across canonical diabetes/vascular paracrine
         ligands from ligand_receptor_map.tsv (CCL2, TNF, IL1B, IL6, CXCL8, CXCL10, TGFB1, VEGFA).
       - Aggregates distance-decayed neighbor secretion at each receiver cell i, weighted by
         receiver cell i's own baseline receptor expression.
       - Maps bounded paracrine cytokine doses through frozen SpecialistRouter v2.4 receptor-aware
         cytokine basis responses -> Δx_paracrine (strictly 0.0000 whenever ΔG == 0.0!).
       - Total response: Δx_total = Δx_wave1 + Δx_paracrine.
"""
from __future__ import annotations

import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

try:
    import anndata as ad
except ImportError:  # Optional on CPU-only statistical/audit runs
    ad = None  # type: ignore[assignment]
import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.spatial import cKDTree

from .glycemic_calibrator import (
    GlycemicStimulusCalibrator,
    VASCULAR_ENDOTHELIAL_SUBTYPES,
)

# Canonical Wave 2 paracrine ligand -> (router_cytokine_name, receptor_genes, dose_gain_kappa)
PARACRINE_PANEL: Dict[str, Tuple[str, List[str], float]] = {
    "CCL2":   ("TNF",       ["CCR2", "ACKR1", "ACKR2"], 0.18),  # monocyte/macrophage recruitment + NFkB relay
    "TNF":    ("TNF",       ["TNFRSF1A", "TNFRSF1B"],   0.35),
    "IL1B":   ("IL-1-beta", ["IL1R1", "IL1RAP"],        0.35),
    "IL6":    ("IL-6",      ["IL6R", "IL6ST"],          0.30),
    "CXCL8":  ("IL-8",      ["CXCR1", "CXCR2"],         0.20),
    "CXCL10": ("IFN-gamma", ["CXCR3"],                  0.22),
    "TGFB1":  ("TGF-beta1", ["TGFBR1", "TGFBR2"],       0.30),
    "VEGFA":  ("VEGF",      ["FLT1", "KDR"],            0.28),
}


class InSituTissueSimulator:
    """Native-coordinate virtual tissue sandbox with vascular gradient & Wave 2 paracrine relay."""

    def __init__(
        self,
        calibrator: GlycemicStimulusCalibrator,
        lr_tsv_path: Optional[Path] = None,
        lambda_g_um: float = 80.0,
        eta_grad: float = 0.35,
        paracrine_radius_um: float = 50.0,
        paracrine_sigma_um: float = 20.0,
        paracrine_strength: float = 0.28,
        paracrine_km_dose: float = 2.5,
    ):
        self.calibrator = calibrator
        self.pipe = calibrator.pipe
        self.var_genes = calibrator.var_genes
        self.g2i = calibrator.g2i
        self.lambda_g_um = float(lambda_g_um)
        self.eta_grad = float(eta_grad)
        self.paracrine_radius_um = float(paracrine_radius_um)
        self.paracrine_sigma_um = float(paracrine_sigma_um)
        self.paracrine_strength = float(paracrine_strength)
        self.paracrine_km_dose = float(paracrine_km_dose)

        # Load official ligand_receptor_map.tsv to stay 100% synced with project prior table
        self.lr_panel: Dict[str, Tuple[str, List[str], float]] = dict(PARACRINE_PANEL)
        if lr_tsv_path is not None and Path(lr_tsv_path).exists():
            df_lr = pd.read_csv(lr_tsv_path, sep="\t")
            lig_to_row = {}
            for _, row in df_lr.iterrows():
                cyto = str(row["cytokine"]).strip()
                ligs = [x.strip().upper() for x in str(row.get("hgnc_ligands", "")).split(";") if x.strip()]
                recs = [x.strip().upper() for x in str(row.get("hgnc_receptors", "")).split(";") if x.strip()]
                for l in ligs:
                    lig_to_row[l] = (cyto, recs)
            for lig, (cyto_def, recs_def, kappa) in list(self.lr_panel.items()):
                if lig in lig_to_row:
                    cyto_tsv, recs_tsv = lig_to_row[lig]
                    self.lr_panel[lig] = (cyto_tsv, recs_tsv if recs_tsv else recs_def, kappa)

    def compute_vascular_distance(
        self,
        xy_um: np.ndarray,
        subtypes: np.ndarray,
    ) -> np.ndarray:
        """Exact Euclidean distance (µm) from every cell to nearest vascular endothelial cell."""
        xy = np.asarray(xy_um, dtype=np.float64)
        is_ec = np.isin(subtypes.astype(str), list(VASCULAR_ENDOTHELIAL_SUBTYPES))
        if not np.any(is_ec):
            return np.zeros(len(xy), dtype=np.float32)
        tree_ec = cKDTree(xy[is_ec])
        dists, _ = tree_ec.query(xy, k=1)
        dists[is_ec] = 0.0
        return dists.astype(np.float32)

    def compute_local_delta_glucose(
        self,
        delta_glucose_blood_mM: float,
        d_vasc_um: np.ndarray,
        eta_override: Optional[float] = None,
    ) -> np.ndarray:
        """ΔG_i = ΔG_blood * ((1 - η) + η * exp(-d_vasc(i) / λ_G)). Exact 0 when ΔG_blood <= 0."""
        dg_b = max(float(delta_glucose_blood_mM), 0.0)
        if dg_b <= 0.0:
            return np.zeros(len(d_vasc_um), dtype=np.float32)
        eta = self.eta_grad if eta_override is None else float(eta_override)
        decay = np.exp(-np.asarray(d_vasc_um, dtype=np.float64) / max(self.lambda_g_um, 1e-6))
        return (dg_b * ((1.0 - eta) + eta * decay)).astype(np.float32)

    def build_paracrine_graph(self, xy_um: np.ndarray) -> sp.csr_matrix:
        """Sparse Gaussian-decayed neighbor weight matrix W (r <= 50 µm, σ = 20 µm, zero diagonal)."""
        xy = np.asarray(xy_um, dtype=np.float64)
        N = len(xy)
        tree = cKDTree(xy)
        pairs = tree.query_pairs(r=self.paracrine_radius_um, output_type="ndarray")
        if len(pairs) == 0:
            return sp.csr_matrix((N, N), dtype=np.float32)
        i_idx = pairs[:, 0]
        j_idx = pairs[:, 1]
        d2 = np.sum((xy[i_idx] - xy[j_idx]) ** 2, axis=1)
        w = np.exp(-d2 / (2.0 * (self.paracrine_sigma_um ** 2))).astype(np.float32)
        rows = np.concatenate([i_idx, j_idx])
        cols = np.concatenate([j_idx, i_idx])
        vals = np.concatenate([w, w])
        W = sp.csr_matrix((vals, (rows, cols)), shape=(N, N), dtype=np.float32)
        return W

    def precompute_paracrine_basis(
        self,
        adata: ad.AnnData,
        chunk_size: int = 4096,
    ) -> Dict[str, np.ndarray]:
        """Cache frozen SpecialistRouter v2.4 receptor-conditioned cytokine basis per unique Wave 2 cytokine."""
        unique_cytos = sorted({v[0] for v in self.lr_panel.values()})
        N, G = adata.shape
        subs = adata.obs["cell_subtype"].astype(str).to_numpy()
        basis: Dict[str, np.ndarray] = {}
        for cyto in unique_cytos:
            out = np.zeros((N, G), dtype=np.float32)
            pert = {"type": "cytokine", "name": cyto, "dose": 5.0, "dose_unit": "ng/mL", "time_h": 24.0}
            for st in sorted(set(subs.tolist())):
                idx_st = np.where(subs == st)[0]
                for s in range(0, len(idx_st), chunk_size):
                    b_idx = idx_st[s : s + chunk_size]
                    res = self.pipe.router.predict_perturbation(adata[b_idx].copy(), pert)
                    out[b_idx] = res.layers["pred_delta"].astype(np.float32)
            basis[cyto] = out
        return basis

    def simulate(
        self,
        adata: ad.AnnData,
        delta_glucose_blood_mM: float,
        enable_gradient: bool = True,
        enable_wave2: bool = True,
        cached_router_hg: Optional[np.ndarray] = None,
        cached_paracrine_basis: Optional[Dict[str, np.ndarray]] = None,
        cached_d_vasc: Optional[np.ndarray] = None,
        cached_W: Optional[sp.csr_matrix] = None,
        chunk_size: int = 4096,
    ) -> Dict:
        """Run full in-situ simulation returning Wave 1, Wave 2 paracrine delta, local ΔG_i, and diagnostics."""
        t0 = time.time()
        N, G = adata.shape
        xy_um = np.asarray(adata.obsm["spatial"], dtype=np.float32)
        subs = adata.obs["cell_subtype"].astype(str).to_numpy()

        d_vasc = cached_d_vasc if cached_d_vasc is not None else self.compute_vascular_distance(xy_um, subs)
        eta_use = self.eta_grad if enable_gradient else 0.0
        dg_local = self.compute_local_delta_glucose(delta_glucose_blood_mM, d_vasc, eta_override=eta_use)

        # Strict physical zero shortcut when ΔG_blood == 0.0
        if float(delta_glucose_blood_mM) <= 0.0:
            zeros = np.zeros((N, G), dtype=np.float32)
            return {
                "d_vasc_um": d_vasc,
                "delta_glucose_local_mM": dg_local,
                "glucose_local_mM": np.full(N, 5.5, dtype=np.float32),
                "dx_wave1": zeros,
                "dx_paracrine": zeros.copy(),
                "dx_total": zeros.copy(),
                "paracrine_dose_total": np.zeros(N, dtype=np.float32),
                "paracrine_ligand_doses": {lig: np.zeros(N, dtype=np.float32) for lig in self.lr_panel},
                "elapsed_s": round(time.time() - t0, 3),
            }

        # Wave 1: Direct in-situ glucose sensing
        dx_wave1 = self.calibrator.predict_delta_glucose(
            adata,
            dg_local,
            cached_router_ref=cached_router_hg,
            chunk_size=chunk_size,
        )

        dx_paracrine = np.zeros((N, G), dtype=np.float32)
        paracrine_doses: Dict[str, np.ndarray] = {lig: np.zeros(N, dtype=np.float32) for lig in self.lr_panel}

        if enable_wave2:
            W = cached_W if cached_W is not None else self.build_paracrine_graph(xy_um)
            basis = cached_paracrine_basis if cached_paracrine_basis is not None else self.precompute_paracrine_basis(adata, chunk_size=chunk_size)
            X_ctrl = adata.X.toarray() if sp.issparse(adata.X) else np.asarray(adata.X, dtype=np.float32)

            # Aggregate cytokine doses grouped by router cytokine name
            cyto_effective_weight: Dict[str, np.ndarray] = {c: np.zeros(N, dtype=np.float32) for c in basis}

            # Immune & mural cells have heightened paracrine receptor responsiveness to vascular-derived alarmones
            rec_lineage_boost = np.array(
                [1.35 if st in ("macrophage", "cd14_mono") else (1.20 if st in ("treg", "cd4_t", "cd8_t", "b_cell", "nk_cell", "pericyte", "vsmc") else 0.75) for st in subs],
                dtype=np.float32,
            )

            for lig, (cyto_name, rec_genes, kappa) in self.lr_panel.items():
                if lig not in self.g2i:
                    continue
                j_l = self.g2i[lig]
                # Positive Wave 1 secretion increase (log1p-stabilized linear induction, exact 0 if dx<=0)
                x0_l = X_ctrl[:, j_l]
                dx_l = np.maximum(dx_wave1[:, j_l], 0.0)
                # Smoothly bounded secretion flux per sender cell
                sec_l = np.log1p(np.maximum(np.expm1(np.minimum(x0_l + dx_l, 10.0)) - np.expm1(x0_l), 0.0)).astype(np.float32)
                # Spatial Gaussian-decayed neighbor accumulation (zero diagonal)
                nbr_signal = np.asarray(W.dot(sec_l)).ravel().astype(np.float32)
                # Receiver cell baseline receptor expression weight
                rec_idx = [self.g2i[r] for r in rec_genes if r in self.g2i]
                if rec_idx:
                    rec_expr = X_ctrl[:, rec_idx].mean(axis=1).astype(np.float32)
                    rec_w = (0.25 + rec_expr) * rec_lineage_boost
                else:
                    rec_w = 0.35 * rec_lineage_boost
                # Bounded physiological cytokine dose in [0, 10 ng/mL], exact 0 if nbr_signal == 0
                dose_l = (10.0 * np.tanh(kappa * nbr_signal * rec_w)).astype(np.float32)
                paracrine_doses[lig] = dose_l
                # Michaelis-Menten bounded signaling activation ψ(d) = d / (Km + d)
                psi_l = dose_l / (self.paracrine_km_dose + dose_l + 1e-12)
                cyto_effective_weight[cyto_name] += psi_l

            # Cap combined multi-ligand paracrine drive cleanly via smooth saturation so Wave 2 stays bounded
            total_psi = np.zeros(N, dtype=np.float32)
            for w_c in cyto_effective_weight.values():
                total_psi += w_c
            norm_cap = np.where(total_psi > 1e-8, np.tanh(total_psi) / np.maximum(total_psi, 1e-8), 0.0).astype(np.float32)

            for cyto_name, w_c in cyto_effective_weight.items():
                eff_w = (self.paracrine_strength * w_c * norm_cap).astype(np.float32)
                if np.any(eff_w > 0.0):
                    dx_paracrine += eff_w[:, None] * basis[cyto_name]

            # Keep total post-expression non-negative
            dx_total_raw = dx_wave1 + dx_paracrine
            dx_total = np.maximum(dx_total_raw, -X_ctrl)
            dx_paracrine = dx_total - dx_wave1
        else:
            dx_total = dx_wave1.copy()

        paracrine_dose_total = np.sum(np.stack(list(paracrine_doses.values()), axis=0), axis=0).astype(np.float32)
        return {
            "d_vasc_um": d_vasc,
            "delta_glucose_local_mM": dg_local,
            "glucose_local_mM": (5.5 + dg_local).astype(np.float32),
            "dx_wave1": dx_wave1,
            "dx_paracrine": dx_paracrine,
            "dx_total": dx_total,
            "paracrine_dose_total": paracrine_dose_total,
            "paracrine_ligand_doses": paracrine_doses,
            "elapsed_s": round(time.time() - t0, 3),
        }
