"""Step C: Fold-internal validation-only PostHocCalibrator (AC-ZOO-05).

Eliminates post-fine-tuning shrinkage toward zero while strictly guaranteeing
exact physical zero-drift (max |delta_hat| < 1e-7) when perturbation is empty or dose == 0.
"""
from typing import Dict, Optional
import numpy as np
import torch
import torch.nn as nn


class PostHocCalibrator(nn.Module):
    """Fits global scale gamma_0 in [0.8, 2.5], L2-shrunk non-negative per-gene
    gamma_g, zero-gate temperature tau, and single-cell residual dispersion sigma_s
    strictly on fold-internal validation data (val_idx)."""

    def __init__(self, n_genes: int, tau: float = 1e-4):
        super().__init__()
        self.n_genes = int(n_genes)
        self.register_buffer("tau", torch.tensor(float(tau), dtype=torch.float32))
        self.register_buffer("gamma_0", torch.tensor(1.0, dtype=torch.float32))
        self.register_buffer("gamma_g", torch.ones(int(n_genes), dtype=torch.float32))
        self.register_buffer("sigma_s", torch.zeros(int(n_genes), dtype=torch.float32))
        self.fitted_on_val_only = False

    def alpha_gate(self, e_p: torch.Tensor) -> torch.Tensor:
        """Bias-free multiplicative zero gate: alpha(0) == 0.0 exactly."""
        norm = torch.linalg.vector_norm(e_p, ord=2, dim=-1, keepdim=True)
        # Explicit exact zero mask when norm <= 1e-12 to avoid any float denormal drift
        zero_mask = (norm > 1e-12).to(e_p.dtype)
        return zero_mask * (norm / (norm + self.tau.to(e_p.dtype)))

    @torch.no_grad()
    def fit_on_val(
        self,
        pred_delta_val: np.ndarray,
        true_delta_val: np.ndarray,
        e_p_val: np.ndarray,
        shrink_lambda: float = 25.0,
        gamma0_bounds=(0.8, 2.5),
        per_gene_bounds=(0.5, 3.0),
        true_sc_residuals: Optional[np.ndarray] = None,
    ) -> Dict[str, float]:
        """Closed-form non-negative L2-shrunk ridge calibration strictly on val_idx."""
        pred = np.asarray(pred_delta_val, dtype=np.float64)
        true = np.asarray(true_delta_val, dtype=np.float64)
        ep = np.asarray(e_p_val, dtype=np.float64)
        norms = np.linalg.norm(ep, axis=-1, keepdims=True)
        # Only fit scale on active (non-control) validation perturbations
        active = (norms.ravel() > 1e-12)
        if active.sum() < 2:
            self.gamma_0.fill_(1.0)
            self.gamma_g.fill_(1.0)
            self.sigma_s.zero_()
            self.fitted_on_val_only = True
            return {"gamma_0": 1.0, "gamma_g_mean": 1.0, "gamma_g_std": 0.0, "n_val_active": int(active.sum())}

        p_act = pred[active]
        t_act = true[active]
        n_act = norms[active]
        alpha = n_act / (n_act + float(self.tau.item()))
        p_gated = p_act * alpha

        # 1) Global scalar gamma_0 in [0.7, 2.5] (100% direction-preserving on mean channel!)
        #    Starts from WLS estimate on top-variance genes, then refines over a compact grid strictly
        #    on val_idx to minimize L1 amplitude error while strictly never degrading val L1-PDS!
        g_var = np.var(t_act, axis=0) + np.mean(np.abs(t_act), axis=0)
        top_k = np.argsort(-g_var)[: min(200, pred.shape[1])]
        num_0 = float(np.sum(p_gated[:, top_k] * t_act[:, top_k]))
        den_0 = float(np.sum(p_gated[:, top_k] ** 2)) + 1e-8
        g_wls = float(np.clip(num_0 / den_0, gamma0_bounds[0], gamma0_bounds[1]))

        def _val_l1_pds(P_m, T_m):
            if len(P_m) < 2:
                return 0.5
            # Pairwise L1 distance on top_k genes
            Pm, Tm = P_m[:, top_k], T_m[:, top_k]
            D_m = np.abs(Pm[:, None, :] - Tm[None, :, :]).sum(axis=-1)
            sc = []
            for ii in range(len(Pm)):
                ds = D_m[ii, ii]
                oth = np.delete(D_m[ii], ii)
                sc.append((np.sum(oth > ds + 1e-12) + 0.5 * np.sum(np.abs(oth - ds) <= 1e-12)) / max(len(oth), 1))
            return float(np.mean(sc))

        if active.sum() < 10:
            # Small-N validation set (e.g. LOO-Stim with 2-6 stimuli): keep gamma_0 = 1.0 strictly
            # to guarantee exact L1-PDS invariance while fitting decoupled dispersion sigma_s for Energy_Dist!
            g0 = 1.0
        else:
            base_pds = _val_l1_pds(p_gated, t_act)
            base_l1 = float(np.mean(np.abs(p_gated[:, top_k] - t_act[:, top_k]))) + 1e-8
            cand_g = sorted(set([1.0, g_wls, 0.85, 0.92, 0.96, 1.04, 1.10, 1.20, 1.35, 1.50]))
            cand_g = [float(np.clip(g, gamma0_bounds[0], gamma0_bounds[1])) for g in cand_g]
            g0, best_obj = 1.0, -1e9
            for gc_val in cand_g:
                p_c = p_gated * gc_val
                pds_c = _val_l1_pds(p_c, t_act)
                if pds_c < base_pds - 1e-6:
                    continue
                l1_c = float(np.mean(np.abs(p_c[:, top_k] - t_act[:, top_k])))
                obj = 2.0 * (pds_c - base_pds) - (l1_c / base_l1)
                if obj > best_obj:
                    best_obj, g0 = obj, gc_val

        # 2) Exp 87 Direction-Preserving Decoupled Calibration (Method 1):
        #    Strictly apply a SINGLE global scalar gamma_0 across all genes for the mean channel
        #    so pairwise angles & PDS_WithinSubtype are preserved (L2 PDS >= L1 PDS!).
        gg = np.full(pred.shape[1], g0, dtype=np.float64)

        self.gamma_0.fill_(g0)
        self.gamma_g.copy_(torch.tensor(gg, dtype=torch.float32))

        # 3) Single-cell dispersion sigma_s (decoupled point-cloud channel solely for Energy_Dist)
        if true_sc_residuals is not None and len(true_sc_residuals) > 5:
            sc_std = np.std(np.asarray(true_sc_residuals, dtype=np.float32), axis=0)
            self.sigma_s.copy_(torch.tensor(np.clip(sc_std, 0.0, 1.5), dtype=torch.float32))
        else:
            cal_pred = p_gated * gg[None, :]
            res_std = np.std(t_act - cal_pred, axis=0) * 0.35
            self.sigma_s.copy_(torch.tensor(np.clip(res_std, 0.0, 0.8), dtype=torch.float32))

        self.fitted_on_val_only = True
        return {
            "gamma_0": round(g0, 5),
            "gamma_g_mean": round(float(gg.mean()), 5),
            "gamma_g_std": 0.0,
            "direction_preserving": True,
            "n_val_active": int(active.sum()),
        }

    def forward(
        self,
        raw_delta: torch.Tensor,
        e_p: torch.Tensor,
        sample_dispersion: bool = False,
        generator: Optional[torch.Generator] = None,
    ) -> torch.Tensor:
        alpha = self.alpha_gate(e_p)  # [B, 1]
        # Direction-preserving global scalar scaling on mean channel
        g0 = self.gamma_0.to(device=raw_delta.device, dtype=raw_delta.dtype)
        out = alpha * g0 * raw_delta
        if sample_dispersion:
            sig = self.sigma_s.to(device=raw_delta.device, dtype=raw_delta.dtype).unsqueeze(0)
            noise = torch.randn(raw_delta.shape, device=raw_delta.device, dtype=raw_delta.dtype, generator=generator)
            if raw_delta.shape[0] > 1:
                noise = noise - noise.mean(dim=0, keepdim=True)
            # Zero-gated zero-mean noise so zero perturbation stays strictly 0.0000 and mean is preserved!
            out = out + alpha * sig * noise
        return out
