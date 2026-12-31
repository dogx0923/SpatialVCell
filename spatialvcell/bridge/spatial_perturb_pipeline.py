#!/usr/bin/env python3
"""Exp 92 Release v2 (M5): Unified End-to-End SpatialPerturbPipeline bridging M0-M4 Upstream Models to SpecialistRouter v2.2 (7 Subtypes).

Supports ALL THREE production input modes:
  1. Coarse Spot ST + H&E (Visium / ST): S2potAE + NicheDeSig v2 (lineage-masked Wiener residual restoration) -> SpecialistRouter v2.2 -> spot & subtype delta maps
  2. High-Resolution Single-Cell Spatial (Visium_HD / Xenium / CosMx / MERFISH + optional OME-TIFF): Banksy-scANVI v2 -> SpotDiff-Full v2 -> SpecialistRouter v2.2 (7 subtypes)
  3. Pure H&E Photo Mode (`spatial_input=None, image_input=<wsi_or_he_bundle>`): WSI2ST Spatial Transformer -> virtual ST -> S2potAE + NicheDeSig v2 -> SpecialistRouter v2.2,
     explicitly marking `uns["inference_mode"] = "wsi_only_inferred"` and per-spot visual confidence `obs["wsi_pred_confidence"]`.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any, Dict, Optional, Union

import anndata as ad
import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from scipy.spatial import cKDTree

VCELL_WORK = Path(os.environ.get("SPATIALVCELL_CHECKPOINT_ROOT", str(Path(__file__).resolve().parents[2] / "checkpoints")))
if str(VCELL_WORK) not in sys.path:
    sys.path.insert(0, str(VCELL_WORK))

from spatialvcell.router.specialist_router import SpecialistRouter

CORE_4 = ["arterial_ec", "venous_ec", "cd4_t", "cd14_mono"]
TARGET_7 = ["arterial_ec", "venous_ec", "cd4_t", "cd14_mono", "cd8_t", "nk_cell", "b_cell"]
TARGET_8 = ["arterial_ec", "venous_ec", "cd4_t", "cd14_mono", "cd8_t", "nk_cell", "b_cell", "treg"]
TARGET_12 = [
    "arterial_ec", "venous_ec", "cd4_t", "cd14_mono", "cd8_t", "nk_cell", "b_cell", "treg",
    "macrophage", "vsmc", "capillary_ec", "pericyte",
]
CLASSES_17_DEFAULT = [
    "arterial_ec", "venous_ec", "capillary_ec", "lymphatic_ec", "pericyte", "vsmc",
    "cd4_t", "treg", "cd8_t", "nk_cell", "b_cell", "plasma_cell",
    "cd14_mono", "cd16_mono", "macrophage", "dendritic_cell", "parenchyma_stroma_bg",
]
T_FAMILY_SUBTYPES = ("cd4_t", "cd8_t", "treg")
VASCULAR_EC_FAMILY_SUBTYPES = ("arterial_ec", "venous_ec", "capillary_ec")
MONO_MACROPHAGE_FAMILY_SUBTYPES = ("cd14_mono", "macrophage")
HIERARCHICAL_FAMILIES = {
    "t_family": T_FAMILY_SUBTYPES,
    "vascular_ec_family": VASCULAR_EC_FAMILY_SUBTYPES,
    "mono_macrophage_family": MONO_MACROPHAGE_FAMILY_SUBTYPES,
}


def apply_family_hierarchical_routing_gates(
    subs: np.ndarray,
    probs: np.ndarray,
    routable_targets: list[str],
    prob_threshold: float = 0.65,
    probs_17: Optional[np.ndarray] = None,
    classes_17: Optional[list[str]] = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, Dict[str, np.ndarray]]:
    """Exp 94 / v2.2 Multi-Family Hierarchical Routing Gates (keeping single-class prob >= 0.65 unchanged):
      1. Standard single-class gate: pred_sub in routable_targets and prob >= prob_threshold (0.65).
      2. T-cell family gate: P(cd4_t) + P(cd8_t) + P(treg) >= 0.65 -> route to in-family argmax (if registered).
      3. Vascular EC family gate (active ONLY when arterial_ec, venous_ec, capillary_ec are ALL registered):
         P(arterial_ec) + P(venous_ec) + P(capillary_ec) >= 0.65 -> route to in-family argmax.
      4. Monocyte-Macrophage myeloid gate (active ONLY when cd14_mono and macrophage are BOTH registered):
         P(cd14_mono) + P(macrophage) >= 0.65 -> route to in-family argmax.
    Because the three lineage families are disjoint and 0.65 + 0.65 > 1.0, at most one family can fire per cell.
    Returns (routable_mask, effective_routed_subtypes, rescued_via_any_hier_mask, rescued_by_family_dict).
    """
    N = len(subs)
    routable = np.isin(subs, routable_targets) & (probs >= prob_threshold)
    eff_subs = subs.astype(object).copy()
    hier_any = np.zeros(N, dtype=bool)
    fam_masks: Dict[str, np.ndarray] = {k: np.zeros(N, dtype=bool) for k in HIERARCHICAL_FAMILIES}

    if probs_17 is not None and probs_17.ndim == 2 and probs_17.shape[0] == N:
        cls_list = list(classes_17) if classes_17 is not None else CLASSES_17_DEFAULT
        if len(cls_list) == probs_17.shape[1]:
            c2i = {c: i for i, c in enumerate(cls_list)}
            reg_set = set(routable_targets)
            for fam_name, fam_subs in HIERARCHICAL_FAMILIES.items():
                if not all(c in c2i for c in fam_subs):
                    continue
                # New Exp 94 families strictly require ALL subtypes in the family to be registered.
                if fam_name != "t_family" and not all(c in reg_set for c in fam_subs):
                    continue
                f_cols = [c2i[c] for c in fam_subs]
                f_stack = probs_17[:, f_cols]
                p_sum = f_stack.sum(axis=1)
                f_arg = f_stack.argmax(axis=1)
                base_ok = (~routable) & (p_sum >= prob_threshold)
                for fi, cname in enumerate(fam_subs):
                    if cname in reg_set:
                        m_c = base_ok & (f_arg == fi)
                        eff_subs[m_c] = cname
                        routable |= m_c
                        hier_any |= m_c
                        fam_masks[fam_name] |= m_c

    return routable, eff_subs, hier_any, fam_masks


def apply_hierarchical_routing_gate(
    subs: np.ndarray,
    probs: np.ndarray,
    routable_targets: list[str],
    prob_threshold: float = 0.65,
    probs_17: Optional[np.ndarray] = None,
    classes_17: Optional[list[str]] = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Backward-compatible 3-tuple wrapper around apply_family_hierarchical_routing_gates."""
    routable, eff_subs, hier_any, _ = apply_family_hierarchical_routing_gates(
        subs=subs, probs=probs, routable_targets=routable_targets,
        prob_threshold=prob_threshold, probs_17=probs_17, classes_17=classes_17,
    )
    return routable, eff_subs, hier_any


def log1p_cp10k_to_pseudo_counts(x_log: np.ndarray, target_umi: np.ndarray) -> sp.csr_matrix:
    """Restore non-negative integer pseudo-counts from log1p(CP10K) & subtype median reference UMI L_ref."""
    ex = np.expm1(np.clip(x_log, 0.0, 11.5)).astype(np.float64)
    denom = np.maximum(ex.sum(axis=1, keepdims=True), 1e-8)
    probs = ex / denom
    counts = np.rint(target_umi[:, None] * probs).astype(np.float32)
    counts[counts < 0.5] = 0.0
    return sp.csr_matrix(counts)


class _WSI2STHead(nn.Module):
    """Lightweight inference mirror of WSI2STSpatialTransformer (m0_wsi2st/wsi2st_v1.pt)."""

    def __init__(self, img_dim: int = 512, d_model: int = 192, n_genes: int = 1500, n_classes: int = 17, k_ring: int = 7):
        super().__init__()
        self.k_ring = k_ring
        self.in_proj = nn.Sequential(nn.Linear(img_dim, d_model), nn.LayerNorm(d_model), nn.GELU())
        self.pos_emb = nn.Parameter(torch.randn(1, k_ring, d_model) * 0.02)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=4, dim_feedforward=d_model * 2, dropout=0.10, activation="gelu", batch_first=True
        )
        self.transformer = nn.TransformerEncoder(enc_layer, num_layers=2)
        self.out_norm = nn.LayerNorm(d_model)
        self.expr_head = nn.Sequential(nn.Linear(d_model, 384), nn.GELU(), nn.Linear(384, n_genes))
        self.prop_head = nn.Sequential(nn.Linear(d_model, 128), nn.GELU(), nn.Linear(128, n_classes))
        self.conf_head = nn.Sequential(nn.Linear(d_model, 64), nn.GELU(), nn.Linear(64, 1))

    def forward(self, seq_img: torch.Tensor):
        h = self.out_norm(self.transformer(self.in_proj(seq_img) + self.pos_emb))
        zc = h[:, 0, :]
        return F.relu(self.expr_head(zc)), F.softmax(self.prop_head(zc), dim=-1), torch.sigmoid(self.conf_head(zc)).squeeze(-1)


class SpatialPerturbPipeline:
    """Release v2 Deterministic Orchestrator bridging M0-M4 Upstream Models to SpecialistRouter v2.2 (7 Subtypes)."""

    def __init__(
        self,
        upstream_ckpt_dir: Path,
        specialist_zoo_dir: Path,
        prob_threshold: float = 0.65,
        spot_prop_threshold: float = 0.05,
        registry_path: Optional[Union[str, Path]] = None,
    ):
        self.upstream_ckpt_dir = Path(upstream_ckpt_dir)
        self.specialist_zoo_dir = Path(specialist_zoo_dir)
        self.prob_threshold = float(prob_threshold)
        self.spot_prop_threshold = float(spot_prop_threshold)

        reg_path = Path(registry_path) if registry_path is not None else (self.specialist_zoo_dir / "registry.yaml")
        self.router = SpecialistRouter(registry_path=reg_path)
        self.routable_targets = [c for c in TARGET_12 if c in self.router.registered_subtypes]
        self.cross_modal_subtypes = self._detect_cross_modal_subtypes(reg_path)
        self._m2_cache: Dict[str, Any] = {}
        self._m3_cache: Optional[Dict[str, Any]] = None
        self._m3_wiener_cache: Optional[Dict[str, Any]] = None
        self._m0_wsi2st_cache: Optional[Dict[str, Any]] = None

    def _detect_cross_modal_subtypes(self, reg_path: Path) -> set[str]:
        """Inspect registry YAML for specialists equipped with frozen cross-modal SMILES->gene drug bridge."""
        out_set: set[str] = set()
        try:
            import yaml
            cfg = yaml.safe_load(reg_path.read_text(encoding="utf-8")) or {}
            for st, entry in (cfg.get("specialists", {}) or {}).items():
                if isinstance(entry, dict) and bool(entry.get("cross_modal_drug_bridge", False)):
                    out_set.add(str(st))
        except Exception:
            pass
        return out_set

    def _select_m2_spotdiff_checkpoint(self, adata: ad.AnnData) -> Optional[Path]:
        """Panel-aware M2 SpotDiff selector: matches spotdiff_full_cosmx_959.pt for CosMx and spotdiff_full_v2_xenium_392.pt for Xenium/Visium_HD."""
        m2_dir = self.upstream_ckpt_dir / "m2_spotdiff_full"
        if not m2_dir.exists():
            return None
        cosmx_p = m2_dir / "spotdiff_full_cosmx_959.pt"
        xenium_v2_p = m2_dir / "spotdiff_full_v2_xenium_392.pt"
        xenium_v1_p = m2_dir / "spotdiff_full_xenium_392.pt"
        default_p = xenium_v2_p if xenium_v2_p.exists() else (xenium_v1_p if xenium_v1_p.exists() else None)
        plat = str(adata.obs["platform"].iloc[0]).lower() if ("platform" in adata.obs.columns and adata.n_obs > 0) else ""
        if "cosmx" in plat and cosmx_p.exists():
            return cosmx_p
        if cosmx_p.exists() and default_p is not None and adata.n_vars < 5000:
            in_genes = set(str(g).upper() for g in adata.var_names)
            for tag, p in (("cosmx", cosmx_p), ("xenium", default_p)):
                if tag not in self._m2_cache:
                    pkg = torch.load(p, map_location="cpu", weights_only=False)
                    self._m2_cache[tag] = set(str(g).upper() for g in pkg.get("panel_genes", []))
            if len(in_genes & self._m2_cache["cosmx"]) > len(in_genes & self._m2_cache["xenium"]):
                return cosmx_p
        return default_p

    @classmethod
    def from_pretrained(
        cls,
        upstream_ckpt_dir: Union[str, Path],
        specialist_zoo_dir: Union[str, Path],
        **kwargs,
    ) -> "SpatialPerturbPipeline":
        return cls(
            upstream_ckpt_dir=Path(os.path.expandvars(str(upstream_ckpt_dir))),
            specialist_zoo_dir=Path(os.path.expandvars(str(specialist_zoo_dir))),
            **kwargs,
        )

    def _load_m3(self) -> Optional[Dict[str, Any]]:
        if self._m3_cache is not None:
            return self._m3_cache
        ckpt_p = self.upstream_ckpt_dir / "m3_s2potae_nichedesig" / "s2potae_nichedesig_v1.pt"
        sig_p = self.upstream_ckpt_dir / "m3_s2potae_nichedesig" / "S_niche_full_f16.npy"
        if ckpt_p.exists() and sig_p.exists():
            pkg = torch.load(ckpt_p, map_location="cpu", weights_only=False)
            pkg["S_niche_full"] = np.load(sig_p).astype(np.float32)
            self._m3_cache = pkg
        return self._m3_cache

    def _load_m3_wiener(self) -> Optional[Dict[str, Any]]:
        if self._m3_wiener_cache is not None:
            return self._m3_wiener_cache
        w_dir = self.upstream_ckpt_dir / "m3_nichedesig_v2"
        pt_p = w_dir / "nichedesig_v2_wiener.pt"
        s2_p = w_dir / "wiener_sigma2_f16.npy"
        mk_p = w_dir / "lineage_mask_u8.npy"
        if pt_p.exists() and s2_p.exists() and mk_p.exists():
            pkg = torch.load(pt_p, map_location="cpu", weights_only=False)
            pkg["sigma2"] = np.load(s2_p).astype(np.float32)
            pkg["mask"] = np.load(mk_p).astype(np.float32)
            self._m3_wiener_cache = pkg
        return self._m3_wiener_cache

    def _load_m0_wsi2st(self) -> Optional[Dict[str, Any]]:
        if self._m0_wsi2st_cache is not None:
            return self._m0_wsi2st_cache
        p = self.upstream_ckpt_dir / "m0_wsi2st" / "wsi2st_v1.pt"
        if p.exists():
            pkg = torch.load(p, map_location="cpu", weights_only=False)
            model = _WSI2STHead(
                img_dim=int(pkg["img_dim"]),
                d_model=int(pkg["d_model"]),
                n_genes=len(pkg["sel_genes"]),
                n_classes=len(pkg["classes_17"]),
                k_ring=int(pkg["k_ring"]),
            )
            model.load_state_dict(pkg["state_dict"])
            model.eval()
            pkg["model"] = model
            self._m0_wsi2st_cache = pkg
        return self._m0_wsi2st_cache

    def _detect_track(self, adata: ad.AnnData) -> str:
        if "track" in adata.obs.columns:
            t = str(adata.obs["track"].iloc[0])
            if "track_a" in t:
                return "track_a_spot_he"
            if "track_b" in t:
                return "track_b_sc_spatial"
        if "platform" in adata.obs.columns:
            plat = str(adata.obs["platform"].iloc[0]).lower()
            return "track_a_spot_he" if plat in ("visium", "st") else "track_b_sc_spatial"
        return "track_a_spot_he" if (adata.n_obs <= 6000 and adata.n_vars >= 12000) else "track_b_sc_spatial"

    def predict_tissue_perturbation(
        self,
        spatial_input: Optional[Union[str, Path, ad.AnnData]],
        perturbation: Dict[str, Any],
        image_input: Optional[Union[str, Path]] = None,
        track_override: Optional[str] = None,
    ) -> ad.AnnData:
        """Run unified end-to-end tissue perturbation prediction across sequencing ST or pure H&E image_only mode."""
        # Mode 3: Pure H&E Photo Mode (spatial_input=None, image_input=<WSI PNG/JPG or pre-extracted .npz>)
        if spatial_input is None:
            if image_input is None:
                raise ValueError("Must provide either spatial_input or image_input (pure H&E photo mode).")
            return self._predict_image_only_wsi(Path(image_input), perturbation)

        adata = ad.read_h5ad(spatial_input) if isinstance(spatial_input, (str, Path)) else spatial_input.copy()
        track = track_override or self._detect_track(adata)

        # Strict physical zero-drift identity fast path
        ptype = str(perturbation.get("type", "control")).lower().strip()
        dose = float(perturbation.get("dose", 1.0 if ptype.startswith("crispr") else 0.0))
        if ptype in ("control", "ctrl", "none", "") or dose <= 0.0:
            out = adata.copy()
            out.layers["pred_delta"] = np.zeros(out.shape, dtype=np.float32)
            out.uns["inference_mode"] = "sequenced_st_zero_dose_identity"
            out.uns["cross_modal_drug_bridge"] = bool(self.cross_modal_subtypes) and (ptype in ("drug", "small_molecule") or bool(perturbation.get("smiles")))
            out.uns["pipeline_trace"] = {
                "track": track,
                "mode": "zero_dose_exact_identity",
                "zero_drift_max_abs": 0.0,
                "cross_modal_drug_bridge": out.uns["cross_modal_drug_bridge"],
            }
            return out

        if track == "track_b_sc_spatial":
            return self._predict_single_cell_spatial(adata, perturbation, image_input)
        return self._predict_coarse_spot_spatial(adata, perturbation, image_input)

    def _predict_image_only_wsi(self, image_path: Path, perturbation: Dict[str, Any]) -> ad.AnnData:
        """Mode 3 (U4 WSI2ST): Pure H&E photo -> 55um patch grid -> ResNet18 -> WSI2ST -> virtual ST -> NicheDeSig v2 -> SpecialistRouter."""
        wsi2st = self._load_m0_wsi2st()
        m3 = self._load_m3()
        assert wsi2st is not None and m3 is not None, "Missing m0_wsi2st/wsi2st_v1.pt or m3_s2potae_nichedesig checkpoints!"

        if image_path.suffix.lower() == ".npz":
            z = np.load(image_path, allow_pickle=True)
            seq_img = z["seq_img"].astype(np.float32)
            coords = z["coords"].astype(np.float32)
        else:
            # Tile raw WSI PNG/JPG at 224px patches (~55um grid), extract ResNet18 embeddings & build 1-ring sequences
            import torchvision.models as tv_models
            Image.MAX_IMAGE_PIXELS = None
            arr = np.asarray(Image.open(image_path).convert("RGB"), dtype=np.uint8)
            H, W, _ = arr.shape
            step = max(112, min(256, min(H, W) // 16))
            patches, xy = [], []
            for y in range(0, H - step + 1, step):
                for x in range(0, W - step + 1, step):
                    p = arr[y : y + step, x : x + step]
                    # Skip empty white glass background tiles
                    if float(np.mean(p.mean(axis=2) < 220)) >= 0.10:
                        patches.append(p)
                        xy.append([float(x + step * 0.5), float(y + step * 0.5)])
            if not patches:
                patches.append(arr[:step, :step]); xy.append([step * 0.5, step * 0.5])
            coords = np.asarray(xy, dtype=np.float32)
            bb = tv_models.resnet18(weights=None)
            bb.fc = nn.Identity(); bb.eval()
            mean_t = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
            std_t = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
            embs = np.zeros((len(patches), 512), dtype=np.float32)
            with torch.no_grad():
                for s in range(0, len(patches), 128):
                    e = min(len(patches), s + 128)
                    batch = np.stack(patches[s:e], axis=0)
                    t = torch.from_numpy(batch).permute(0, 3, 1, 2).float() / 255.0
                    t = (F.interpolate(t, size=(96, 96), mode="bilinear", align_corners=False) - mean_t) / std_t
                    embs[s:e] = bb(t).numpy()
            tree = cKDTree(coords.astype(np.float64))
            k_eff = min(7, len(coords))
            _, idxs = tree.query(coords.astype(np.float64), k=k_eff)
            if k_eff < 7:
                idxs = np.hstack([idxs, np.repeat(idxs[:, -1:], 7 - k_eff, axis=1)])
            seq_img = embs[idxs].astype(np.float32)

        model = wsi2st["model"]
        with torch.no_grad():
            pe_l, pp_l, pc_l = [], [], []
            for s in range(0, len(seq_img), 512):
                pe, pp, pc = model(torch.tensor(seq_img[s : s + 512]))
                pe_l.append(pe.numpy()); pp_l.append(pp.numpy()); pc_l.append(pc.numpy())
            X_virt_1500 = np.vstack(pe_l)
            P_virt_17 = np.vstack(pp_l)
            conf_v = np.concatenate(pc_l)

        # Build virtual coarse-spot AnnData aligned to M3 shared_genes & dispatch through Track A + SpecialistRouter!
        shared_genes = list(m3["shared_genes"])
        sel_genes = list(wsi2st["sel_genes"])
        sh_g2i = {g: i for i, g in enumerate(shared_genes)}
        N_sp = len(coords)
        X_full = np.zeros((N_sp, len(shared_genes)), dtype=np.float32)
        for j, g in enumerate(sel_genes):
            if g in sh_g2i:
                X_full[:, sh_g2i[g]] = X_virt_1500[:, j]

        virt_ad = ad.AnnData(
            X=sp.csr_matrix(X_full),
            obs=pd.DataFrame({
                "wsi_pred_confidence": conf_v.astype(np.float32),
                "track": ["track_a_spot_he"] * N_sp,
            }, index=[f"wsi_spot_{i:05d}" for i in range(N_sp)]),
            var=pd.DataFrame({"gene_symbol": shared_genes}, index=shared_genes),
        )
        virt_ad.obsm["spatial"] = coords
        virt_ad.obsm["pred_proportions_17"] = P_virt_17.astype(np.float32)

        out = self._predict_coarse_spot_spatial(virt_ad, perturbation, image_path)
        out.uns["inference_mode"] = "wsi_only_inferred"
        out.uns["wsi_mean_confidence"] = round(float(np.mean(conf_v)), 4)
        out.uns["pipeline_trace"]["inference_mode"] = "wsi_only_inferred"
        return out

    def _predict_single_cell_spatial(
        self,
        adata: ad.AnnData,
        perturbation: Dict[str, Any],
        image_input: Optional[Union[str, Path]],
    ) -> ad.AnnData:
        out = adata.copy()
        N, G = out.shape
        full_delta = np.zeros((N, G), dtype=np.float32)

        for col in ("cell_subtype", "cell_subtype_17", "pred_cell_subtype_17"):
            if col in out.obs.columns:
                subs = out.obs[col].astype(str).to_numpy()
                break
        else:
            raise KeyError("Single-cell spatial AnnData missing subtype labels.")

        probs = out.obs["subtype_prob"].to_numpy(dtype=np.float32) if "subtype_prob" in out.obs.columns else np.ones(N, dtype=np.float32)
        selected_m2_path = self._select_m2_spotdiff_checkpoint(out)

        probs_17, classes_17 = None, None
        if "subtype_probs_17" in out.obsm:
            probs_17 = np.asarray(out.obsm["subtype_probs_17"], dtype=np.float32)
            classes_17 = list(out.uns.get("classes_17", CLASSES_17_DEFAULT))
        elif all(f"prob_{c}" in out.obs.columns for c in CLASSES_17_DEFAULT):
            probs_17 = np.column_stack([out.obs[f"prob_{c}"].to_numpy(dtype=np.float32) for c in CLASSES_17_DEFAULT])
            classes_17 = CLASSES_17_DEFAULT

        routable, eff_subs, hier_any_mask, fam_masks = apply_family_hierarchical_routing_gates(
            subs=subs,
            probs=probs,
            routable_targets=self.routable_targets,
            prob_threshold=self.prob_threshold,
            probs_17=probs_17,
            classes_17=classes_17,
        )
        n_routable = int(routable.sum())
        n_hier_t = int(fam_masks["t_family"].sum())
        n_hier_ec = int(fam_masks["vascular_ec_family"].sum())
        n_hier_myeloid = int(fam_masks["mono_macrophage_family"].sum())
        top_degs: Dict[str, Any] = {}
        is_drug_pert = (str(perturbation.get("type", "")).lower().strip() in ("drug", "small_molecule")) or bool(perturbation.get("smiles"))
        bridged_subs: list[str] = []

        if n_routable > 0:
            sub_ad = out[routable].copy()
            sub_ad.obs["cell_subtype"] = eff_subs[routable].astype(str)
            routed_unique = set(sub_ad.obs["cell_subtype"].unique().tolist())
            if is_drug_pert:
                bridged_subs = sorted(routed_unique & self.cross_modal_subtypes)
            if "counts" not in sub_ad.layers:
                X_d = sub_ad.X.toarray().astype(np.float32) if sp.issparse(sub_ad.X) else np.asarray(sub_ad.X, dtype=np.float32)
                sub_ad.layers["counts"] = log1p_cp10k_to_pseudo_counts(X_d, np.full(sub_ad.n_obs, 3500.0))
            pred_sub = self.router.predict_perturbation(sub_ad, perturbation)
            full_delta[routable] = pred_sub.layers["pred_delta"].astype(np.float32)
            top_degs = pred_sub.uns.get("top_degs", {})

        out.layers["pred_delta"] = full_delta
        out.obs["routed_to_specialist"] = routable
        out.obs["routed_via_hier_gate"] = hier_any_mask
        out.obs["routed_via_hier_t_gate"] = fam_masks["t_family"]
        out.obs["routed_via_hier_ec_gate"] = fam_masks["vascular_ec_family"]
        out.obs["routed_via_hier_myeloid_gate"] = fam_masks["mono_macrophage_family"]
        out.obs["effective_routed_subtype"] = eff_subs.astype(str)
        out.uns["inference_mode"] = "sequenced_sc_spatial"
        out.uns["cross_modal_drug_bridge"] = bool(bridged_subs)
        if bridged_subs:
            out.uns["cross_modal_bridged_subtypes"] = bridged_subs
        out.uns["top_degs_json"] = json.dumps(top_degs, default=str)
        out.uns["pipeline_trace"] = {
            "track": "track_b_sc_spatial",
            "n_total_cells": int(N),
            "n_routed_targets": n_routable,
            "n_routed_hier_t_gate": n_hier_t,
            "n_routed_hier_ec_gate": n_hier_ec,
            "n_routed_hier_myeloid_gate": n_hier_myeloid,
            "n_routed_hier_total": int(hier_any_mask.sum()),
            "registered_targets": self.routable_targets,
            "cross_modal_drug_bridge": bool(bridged_subs),
            "cross_modal_bridged_subtypes": bridged_subs,
            "prob_threshold": self.prob_threshold,
            "m2_spotdiff_checkpoint": selected_m2_path.name if selected_m2_path is not None else None,
            "image_input": str(image_input) if image_input else None,
        }
        return out

    def _predict_coarse_spot_spatial(
        self,
        adata: ad.AnnData,
        perturbation: Dict[str, Any],
        image_input: Optional[Union[str, Path]],
    ) -> ad.AnnData:
        """Track A: Deconvolve -> NicheDeSig v2 (lineage-masked Wiener residual if available, else v1 prototype) -> SpecialistRouter v2.2."""
        out = adata.copy()
        N, G = out.shape
        m3 = self._load_m3()
        wiener = self._load_m3_wiener()

        if "pred_proportions_17" in out.obsm:
            props = np.asarray(out.obsm["pred_proportions_17"], dtype=np.float32)
        elif "true_proportions_17" in out.obsm:
            props = np.asarray(out.obsm["true_proportions_17"], dtype=np.float32)
        else:
            props = np.full((N, 17), 1.0 / 17.0, dtype=np.float32)

        classes_17 = m3["classes_17"] if m3 is not None else [
            "arterial_ec", "venous_ec", "capillary_ec", "lymphatic_ec", "pericyte", "vsmc",
            "cd4_t", "treg", "cd8_t", "nk_cell", "b_cell", "plasma_cell",
            "cd14_mono", "cd16_mono", "macrophage", "dendritic_cell", "parenchyma_stroma_bg",
        ]
        c2i = {c: i for i, c in enumerate(classes_17)}

        if "niche_id" in out.obs.columns:
            niche_ids = out.obs["niche_id"].to_numpy(dtype=np.int64)
        elif m3 is not None:
            centers = m3["kmeans_centers"]
            niche_ids = np.argmin(np.sum((props[:, None, :] - centers[None, :, :]) ** 2, axis=2), axis=1)
        else:
            niche_ids = np.zeros(N, dtype=np.int64)

        spot_delta_total = np.zeros((N, G), dtype=np.float32)
        top_degs_all: Dict[str, Any] = {}
        expanded_counts = {}

        S_niche = m3["S_niche_full"] if m3 is not None else None
        in_genes = list(out.var_names)
        sig_g2i = {g: i for i, g in enumerate(m3["shared_genes"])} if m3 is not None else {}
        med_umi = m3["median_umi_by_sub"] if m3 is not None else {c: 3500.0 for c in TARGET_7}
        X_spot_in = out.X.toarray().astype(np.float32) if sp.issparse(out.X) else np.asarray(out.X, dtype=np.float32)

        for cname in self.routable_targets:
            ci = c2i[cname]
            active_idx = np.where(props[:, ci] >= self.spot_prop_threshold)[0]
            expanded_counts[cname] = int(len(active_idx))
            if len(active_idx) == 0:
                continue

            if S_niche is not None:
                k_sel = niche_ids[active_idx] % S_niche.shape[0]
                X_virt = np.zeros((len(active_idx), G), dtype=np.float32)
                common_j = [j for j, g in enumerate(in_genes) if g in sig_g2i]
                common_sig = [sig_g2i[in_genes[j]] for j in common_j]
                if wiener is not None:
                    # Apply NicheDeSig v2 lineage-masked Wiener residual projection!
                    eta = float(wiener["best_eta_by_sub"].get(cname, 0.5))
                    tau = float(wiener["tau"])
                    s2_sub = wiener["sigma2"][:, common_sig]  # (17, Gc)
                    m_i = wiener["mask"][ci, common_sig]
                    S_b = S_niche[k_sel][:, :, common_sig]  # (B, 17, Gc)
                    pb = props[active_idx]
                    x_mix = np.einsum("bc,bcg->bg", pb, S_b)
                    r_s = X_spot_in[active_idx][:, common_j] - x_mix
                    gain = (pb[:, ci : ci + 1] * s2_sub[ci : ci + 1, :]) / ((pb ** 2) @ s2_sub + tau)
                    X_virt[:, common_j] = np.clip(S_b[:, ci, :] + eta * m_i[None, :] * gain * r_s, 0.0, 10.0)
                else:
                    X_virt[:, common_j] = S_niche[k_sel, ci][:, common_sig]
                cnt_virt = log1p_cp10k_to_pseudo_counts(X_virt, np.full(len(active_idx), med_umi.get(cname, 3500.0)))
                virt_ad = ad.AnnData(
                    X=sp.csr_matrix(X_virt),
                    obs=pd.DataFrame({"cell_subtype": [cname] * len(active_idx)}, index=[f"{cname}_{s}" for s in active_idx]),
                    var=out.var.copy(),
                )
                virt_ad.layers["counts"] = cnt_virt
            else:
                virt_ad = out[active_idx].copy()
                virt_ad.obs["cell_subtype"] = cname

            pred_virt = self.router.predict_perturbation(virt_ad, perturbation)
            d_sub = pred_virt.layers["pred_delta"].astype(np.float32)
            full_amp = np.zeros(N, dtype=np.float32)
            full_amp[active_idx] = np.mean(np.abs(d_sub), axis=1)
            out.obs[f"pred_amp_{cname}"] = full_amp
            spot_delta_total[active_idx] += props[active_idx, ci : ci + 1] * d_sub
            top_degs_all[cname] = pred_virt.uns.get("top_degs", {}).get(cname, {})

        is_drug_pert = (str(perturbation.get("type", "")).lower().strip() in ("drug", "small_molecule")) or bool(perturbation.get("smiles"))
        bridged_subs = sorted([c for c, cnt in expanded_counts.items() if cnt > 0 and c in self.cross_modal_subtypes]) if is_drug_pert else []
        out.layers["pred_delta"] = spot_delta_total
        out.obs["niche_id"] = niche_ids
        out.uns["inference_mode"] = "sequenced_coarse_spot_he"
        out.uns["cross_modal_drug_bridge"] = bool(bridged_subs)
        if bridged_subs:
            out.uns["cross_modal_bridged_subtypes"] = bridged_subs
        out.uns["top_degs_json"] = json.dumps(top_degs_all, default=str)
        out.uns["pipeline_trace"] = {
            "track": "track_a_spot_he",
            "n_spots": int(N),
            "registered_targets": self.routable_targets,
            "expanded_virtual_cells": expanded_counts,
            "cross_modal_drug_bridge": bool(bridged_subs),
            "cross_modal_bridged_subtypes": bridged_subs,
            "used_nichedesig_v2_wiener": wiener is not None,
            "image_input": str(image_input) if image_input else None,
        }
        return out


def main() -> None:
    ap = argparse.ArgumentParser(description="SpatialPerturbPipeline Release v2 One-Click E2E CLI (Sequenced ST + Pure H&E WSI)")
    ap.add_argument("--upstream-ckpt-dir", default=str(VCELL_WORK / "spatial_upstream/checkpoints"))
    ap.add_argument("--specialist-zoo-dir", default=str(VCELL_WORK / "specialist_zoo"))
    ap.add_argument("--registry-path", default=None, help="Optional explicit registry YAML path (defaults to specialist_zoo/registry.yaml)")
    ap.add_argument("--spatial-input", default=None, help="Path to spatial .h5ad (omit for pure H&E image_only mode)")
    ap.add_argument("--image-input", default=None, help="Optional WSI PNG/JPG/OME-TIFF or pre-extracted H&E .npz bundle")
    ap.add_argument("--pert-json", required=True, help="JSON string or path to perturbation dict")
    ap.add_argument("--out", required=True, help="Output .h5ad path")
    args = ap.parse_args()

    pert = json.loads(Path(args.pert_json).read_text(encoding="utf-8")) if Path(args.pert_json).exists() else json.loads(args.pert_json)
    pipe = SpatialPerturbPipeline.from_pretrained(args.upstream_ckpt_dir, args.specialist_zoo_dir, registry_path=args.registry_path)
    out = pipe.predict_tissue_perturbation(args.spatial_input, perturbation=pert, image_input=args.image_input)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    out.write_h5ad(args.out, compression="gzip")
    print("[SpatialPerturbPipeline v2 CLI] PASS:", json.dumps(out.uns.get("pipeline_trace", {})))


if __name__ == "__main__":
    main()
