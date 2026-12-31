"""Step 5 & Step 9: Universal .h5ad SpecialistRouter (Section 2.5 & AC-ZOO-06).

Plugs directly downstream of the mentor's cell subtype classifier (adata.obs["cell_subtype"]).
Provides three physically decoupled APIs:
  1. predict_perturbation(adata_ctrl, perturbation) -> AnnData
     Splits mixed-subtype AnnData by obs["cell_subtype"], lazy-loads each subtype's
     champion adapter bundle (< 50 MB), predicts continuous deltas & post-perturbation X,
     and reassembles the AnnData in 100% lossless original cell order with:
       - layers["pred_delta"]
       - X (predicted post-perturbation log1p(CP10K))
       - uns["top_degs"] (Top-50 & Top-200 predicted DEGs per subtype)
  2. extract_subtype_grn(cell_subtype, top_k=500) -> pd.DataFrame
     Read-only, zero-interference: loads ONLY frozen Step A LoRA_domain (zero PertAdaptHead!)
  3. impute_expression(adata_ctrl) -> AnnData
     Read-only, zero-interference: uses ONLY frozen Step A LoRA_domain native self-supervised head.
"""
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

try:
    import anndata as ad
except ImportError:  # Optional on CPU-only statistical/audit runs
    ad = None  # type: ignore[assignment]
import numpy as np
import pandas as pd
import scipy.sparse as sp
import yaml

from spatialvcell.paths import REGISTRY_PATH, ZOO_DIR


class SubtypeSpecialistBundle:
    """Runtime container for a single subtype's champion adapter bundle (< 50 MB).
    Supports both Step A read-only mode (domain only) and Step A+B+C perturbation mode."""

    def __init__(self, subtype: str, config: Dict[str, Any], predictor_fn: Optional[Callable] = None,
                 grn_fn: Optional[Callable] = None, impute_fn: Optional[Callable] = None):
        self.subtype = subtype
        self.config = config
        self._predictor_fn = predictor_fn
        self._grn_fn = grn_fn
        self._impute_fn = impute_fn

    def predict(self, adata_sub: ad.AnnData, perturbation: Optional[Dict]) -> np.ndarray:
        if self._predictor_fn is None:
            raise RuntimeError(f"Predictor not initialized for subtype '{self.subtype}'")
        return self._predictor_fn(adata_sub, perturbation)

    def extract_grn(self, top_k: int = 500) -> pd.DataFrame:
        if self._grn_fn is not None:
            return self._grn_fn(top_k)
        grn_csv = self.config.get("grn_csv")
        if grn_csv and Path(grn_csv).exists():
            return pd.read_csv(grn_csv).head(int(top_k))
        raise RuntimeError(f"GRN extractor not configured for subtype '{self.subtype}'")

    def impute(self, adata_sub: ad.AnnData) -> np.ndarray:
        if self._impute_fn is None:
            raise RuntimeError(f"Imputation head not initialized for subtype '{self.subtype}'")
        return self._impute_fn(adata_sub)


class SpecialistRouter:
    """Universal single-cell (.h5ad) router dispatching cells by obs['cell_subtype']
    to lazily loaded per-subtype champion specialist models registered in registry.yaml."""

    def __init__(
        self,
        registry_path: Optional[Path] = None,
        bundle_loader: Optional[Callable[[str, Dict[str, Any]], SubtypeSpecialistBundle]] = None,
        subtype_col: str = "cell_subtype",
    ):
        self.registry_path = Path(registry_path) if registry_path is not None else REGISTRY_PATH
        self.subtype_col = subtype_col
        self._bundle_loader = bundle_loader
        self._registry: Dict[str, Dict[str, Any]] = {}
        self._cache: Dict[str, SubtypeSpecialistBundle] = {}
        if self.registry_path.exists():
            self.reload_registry()

    def reload_registry(self):
        raw = yaml.safe_load(self.registry_path.read_text(encoding="utf-8")) or {}
        self._registry = dict(raw.get("specialists", raw))

    def register_bundle(self, subtype: str, bundle: SubtypeSpecialistBundle):
        """Programmatic registration (useful for unit tests & live inference)."""
        self._cache[str(subtype)] = bundle
        self._registry.setdefault(str(subtype), bundle.config)

    @property
    def registered_subtypes(self) -> List[str]:
        return sorted(self._registry.keys())

    def _get_bundle(self, subtype: str) -> SubtypeSpecialistBundle:
        st = str(subtype)
        if st in self._cache:
            return self._cache[st]
        if st not in self._registry:
            raise KeyError(
                f"Subtype '{st}' not registered in {self.registry_path}. "
                f"Available: {self.registered_subtypes}"
            )
        if self._bundle_loader is None:
            from spatialvcell.adapters.runtime_loader import load_champion_bundle
            self._bundle_loader = load_champion_bundle
        bundle = self._bundle_loader(st, self._registry[st])
        self._cache[st] = bundle
        return bundle

    @staticmethod
    def _validate_input_anndata(adata_ctrl: ad.AnnData, subtype_col: str):
        if not isinstance(adata_ctrl, ad.AnnData):
            raise TypeError("adata_ctrl must be an anndata.AnnData object")
        if subtype_col not in adata_ctrl.obs.columns:
            raise KeyError(f"adata_ctrl.obs must contain '{subtype_col}'")
        if "counts" not in adata_ctrl.layers:
            raise KeyError("adata_ctrl.layers must contain integer raw UMI matrix 'counts'")

    @staticmethod
    def _to_dense_f32(X) -> np.ndarray:
        if sp.issparse(X):
            return X.toarray().astype(np.float32)
        return np.asarray(X, dtype=np.float32)

    @staticmethod
    def _is_zero_pert(perturbation: Optional[Dict]) -> bool:
        if not perturbation:
            return True
        ptype = str(perturbation.get("type", "control")).lower().strip()
        if ptype in ("control", "ctrl", "none", "empty", ""):
            return True
        if ptype == "combo":
            items = perturbation.get("items", [])
            return (not items) or all(SpecialistRouter._is_zero_pert(it) for it in items)
        dose = perturbation.get("dose", 1.0 if ptype.startswith("crispr") else None)
        if dose is not None and float(dose) <= 0.0:
            return True
        return False

    def predict_perturbation(
        self,
        adata_ctrl: ad.AnnData,
        perturbation: Optional[Dict],
    ) -> ad.AnnData:
        """Route mixed-subtype AnnData to per-subtype champions and reassemble losslessly in original order."""
        self._validate_input_anndata(adata_ctrl, self.subtype_col)
        N, G = adata_ctrl.shape
        X_ctrl = self._to_dense_f32(adata_ctrl.X)
        pred_delta = np.zeros((N, G), dtype=np.float32)
        subtypes_arr = adata_ctrl.obs[self.subtype_col].astype(str).to_numpy()
        gene_names = (
            adata_ctrl.var["gene_symbol"].astype(str).tolist()
            if "gene_symbol" in adata_ctrl.var.columns
            else [str(g).upper() for g in adata_ctrl.var_names]
        )

        is_zero = self._is_zero_pert(perturbation)
        top_degs: Dict[str, Dict[str, Any]] = {}
        routed_counts: Dict[str, int] = {}

        for st in sorted(set(subtypes_arr.tolist())):
            idx = np.where(subtypes_arr == st)[0]
            routed_counts[st] = int(len(idx))
            if is_zero:
                sub_delta = np.zeros((len(idx), G), dtype=np.float32)
            else:
                bundle = self._get_bundle(st)
                sub_ad = adata_ctrl[idx].copy()
                sub_delta = np.asarray(bundle.predict(sub_ad, perturbation), dtype=np.float32)
                assert sub_delta.shape == (len(idx), G), (
                    f"Subtype '{st}' returned delta shape {sub_delta.shape}, expected {(len(idx), G)}"
                )
            # Lossless placement back to exact original indices
            pred_delta[idx] = sub_delta

            mean_d = sub_delta.mean(axis=0)
            order = np.argsort(-np.abs(mean_d))
            top50 = [{"gene": gene_names[j], "pred_delta": round(float(mean_d[j]), 5)} for j in order[: min(50, G)]]
            top200 = [{"gene": gene_names[j], "pred_delta": round(float(mean_d[j]), 5)} for j in order[: min(200, G)]]
            top_degs[st] = {"top50": top50, "top200": top200}

        X_post = np.maximum(X_ctrl + pred_delta, 0.0).astype(np.float32)
        if is_zero:
            # Strict physical zero identity: zero drift == 0.0000
            pred_delta[:] = 0.0
            X_post = X_ctrl.copy()

        out = ad.AnnData(
            X=X_post,
            obs=adata_ctrl.obs.copy(),
            var=adata_ctrl.var.copy(),
        )
        out.layers["counts"] = adata_ctrl.layers["counts"].copy()
        out.layers["pred_delta"] = pred_delta
        out.uns["top_degs"] = top_degs
        out.uns["perturbation"] = perturbation if perturbation is not None else {"type": "control"}
        out.uns["routed_subtypes"] = routed_counts
        return out

    def extract_subtype_grn(self, cell_subtype: str, top_k: int = 500) -> pd.DataFrame:
        """Read-only zero-interference GRN extraction from frozen Step A LoRA_domain."""
        bundle = self._get_bundle(cell_subtype)
        return bundle.extract_grn(top_k=top_k)

    def impute_expression(self, adata_ctrl: ad.AnnData) -> ad.AnnData:
        """Read-only zero-interference gene denoising/imputation using ONLY frozen Step A LoRA_domain."""
        self._validate_input_anndata(adata_ctrl, self.subtype_col)
        N, G = adata_ctrl.shape
        X_imp = np.zeros((N, G), dtype=np.float32)
        subtypes_arr = adata_ctrl.obs[self.subtype_col].astype(str).to_numpy()
        for st in sorted(set(subtypes_arr.tolist())):
            idx = np.where(subtypes_arr == st)[0]
            bundle = self._get_bundle(st)
            sub_imp = np.asarray(bundle.impute(adata_ctrl[idx].copy()), dtype=np.float32)
            assert sub_imp.shape == (len(idx), G)
            X_imp[idx] = sub_imp
        out = ad.AnnData(X=X_imp, obs=adata_ctrl.obs.copy(), var=adata_ctrl.var.copy())
        out.layers["counts"] = adata_ctrl.layers["counts"].copy()
        out.uns["imputation_mode"] = "frozen_stepA_lora_domain_only"
        return out
