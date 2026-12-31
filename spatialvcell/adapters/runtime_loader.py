"""Production runtime loader for SpecialistRouter (Step 5 & Step 9 / AC-ZOO-06).

Lazily loads each subtype's registered champion adapter bundle (< 50 MB) onto a
shared read-only official pretrained backbone instance (single copy in memory!).
"""
import json
from pathlib import Path
from typing import Any, Dict, List

import anndata as ad
import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch

from spatialvcell.adapters.lora_utils import (
    load_domain_lora_state_dict,
    load_perturb_lora_state_dict,
    set_stage_mode,
)
from spatialvcell.adapters.official_backbones import load_official_backbone
from spatialvcell.adapters.pert_adapt_head import PertAdaptHead
from spatialvcell.bridges.unified_pert_bridge import ChemBERTa2Encoder, PriorKnowledgeStore, UnifiedPertBridge
from spatialvcell.calibrators.posthoc_calibrator import PostHocCalibrator
from spatialvcell.paths import ASSETS_DIR, BACKBONES_DIR, ZOO_DIR
from spatialvcell.router.specialist_router import SubtypeSpecialistBundle
from spatialvcell.tokenizers.official_tokenizers import (
    GeneformerV2Tokenizer,
    ScFoundationTokenizer,
    ScGPTOfficialTokenizer,
)

# Process-wide singleton cache for frozen read-only official backbones (never duplicated!)
_BACKBONE_CACHE: Dict[str, torch.nn.Module] = {}
_PRIOR_STORE = None
_CHEMBERTA = None


def _get_shared_backbone(fm: str, dev: torch.device) -> torch.nn.Module:
    key = f"{fm}::{dev}"
    if key not in _BACKBONE_CACHE:
        _BACKBONE_CACHE[key] = load_official_backbone(fm, dev)
    return _BACKBONE_CACHE[key]


def _get_priors(dev: torch.device):
    global _PRIOR_STORE, _CHEMBERTA
    if _PRIOR_STORE is None:
        _PRIOR_STORE = PriorKnowledgeStore(ASSETS_DIR / "ligand_receptor_map.tsv", ASSETS_DIR / "collectri_human.tsv")
    if _CHEMBERTA is None:
        _CHEMBERTA = ChemBERTa2Encoder(BACKBONES_DIR / "chemberta2", device=str(dev))
    return _PRIOR_STORE, _CHEMBERTA


def _tokenize_and_encode_cells(fm: str, backbone: torch.nn.Module, adata_sub: ad.AnnData, dev: torch.device, seq_len: int = 160) -> torch.Tensor:
    counts = adata_sub.layers["counts"]
    X_log = adata_sub.X
    if sp.issparse(counts):
        counts = counts.toarray().astype(np.float32)
    else:
        counts = np.asarray(counts, dtype=np.float32)
    if sp.issparse(X_log):
        X_log = X_log.toarray().astype(np.float32)
    else:
        X_log = np.asarray(X_log, dtype=np.float32)

    genes = (
        [str(g).upper() for g in adata_sub.var["gene_symbol"].tolist()]
        if "gene_symbol" in adata_sub.var.columns
        else [str(g).upper() for g in adata_sub.var_names]
    )
    ensgs = adata_sub.var["ensembl_id"].astype(str).tolist() if "ensembl_id" in adata_sub.var.columns else None
    N = X_log.shape[0]
    g_score = np.var(X_log, axis=0) + 0.2 * np.mean(X_log, axis=0)

    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(dev.type == "cuda")):
        if fm == "arc_state":
            valid = [(j, backbone.gene2idx[g]) for j, g in enumerate(genes) if g in backbone.gene2idx]
            valid.sort(key=lambda t: -g_score[t[0]])
            sel = valid[:seq_len]
            cols = [t[0] for t in sel]
            ids = torch.tensor([t[1] for t in sel], device=dev, dtype=torch.long).unsqueeze(0).expand(N, -1)
            ex = torch.tensor(X_log[:, cols], device=dev, dtype=torch.float32)
            c_emb, _ = backbone.encode_tokens(ids, ex)
            return c_emb.float()

        if fm == "scgpt":
            tok = ScGPTOfficialTokenizer(BACKBONES_DIR / "scgpt_whole_human" / "vocab.json", n_bins=51, max_genes=seq_len)
            valid = [(j, tok.vocab_upper[g]) for j, g in enumerate(genes) if g in tok.vocab_upper]
            valid.sort(key=lambda t: -g_score[t[0]])
            sel = valid[:seq_len]
            cols = [t[0] for t in sel]
            ids = torch.tensor([t[1] for t in sel], device=dev, dtype=torch.long).unsqueeze(0).expand(N, -1)
            bins = np.stack([tok.bin_expression_51(X_log[i, cols], 51) for i in range(N)], axis=0)
            c_emb, _ = backbone.encode_tokens(ids, torch.tensor(bins, device=dev, dtype=torch.long), pad_mask=None)
            return c_emb.float()

        if fm == "geneformer_v2":
            tok = GeneformerV2Tokenizer(BACKBONES_DIR / "geneformer_v2", symbol2ensg_path=ASSETS_DIR / "symbol2ensg.json", max_len=seq_len)
            out = tok.tokenize(counts, genes, ensembl_ids=ensgs, max_len=seq_len)
            c_emb, _ = backbone.encode_tokens(
                torch.tensor(out["input_ids"], device=dev, dtype=torch.long),
                torch.tensor(out["attention_mask"], device=dev, dtype=torch.long),
            )
            return c_emb.float()

        if fm == "scfoundation":
            tok = ScFoundationTokenizer(BACKBONES_DIR / "scfoundation_100m" / "OS_scRNA_gene_index.19264.tsv")
            out = tok.tokenize(counts, genes)
            expr_19264 = out["expr_19264"]
            present = np.where(out["present_mask"])[0]
            sc = np.var(expr_19264[:, present], axis=0) + 0.2 * np.mean(expr_19264[:, present], axis=0)
            top_p = present[np.argsort(-sc)[: (seq_len - 2)]]
            pos = np.concatenate([top_p, np.array([19264, 19265], dtype=np.int64)])
            vals = np.concatenate([expr_19264[:, top_p], out["T"][:, None], out["S"][:, None]], axis=1).astype(np.float32)
            c_emb, _ = backbone.encode_tokens(
                torch.tensor(pos, device=dev, dtype=torch.long).unsqueeze(0).expand(N, -1),
                torch.tensor(vals, device=dev, dtype=torch.float32),
            )
            return c_emb.float()

    raise ValueError(fm)


def load_champion_bundle(subtype: str, cfg: Dict[str, Any]) -> SubtypeSpecialistBundle:
    """Load a registered subtype's champion adapter bundle (< 50 MB) onto shared backbone."""
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    fm = str(cfg["champion_fm"])
    dom_path = ZOO_DIR / cfg["lora_domain_path"]
    pert_path = ZOO_DIR / cfg["lora_perturb_path"]
    cal_path = ZOO_DIR / cfg["calibrator_path"]
    grn_path = ZOO_DIR / cfg["grn_csv"]

    dom_sd = {k: v.float() for k, v in torch.load(dom_path, map_location="cpu", weights_only=False).items()}
    pert_pkg = torch.load(pert_path, map_location="cpu", weights_only=False)
    pert_lora_sd = {k: v.float() for k, v in pert_pkg["lora_perturb"].items()}
    eval_genes: List[str] = [str(g).upper() for g in pert_pkg["eval_genes"]]
    eval_g2i = {g: i for i, g in enumerate(eval_genes)}

    backbone = _get_shared_backbone(fm, dev)
    prior_store, chemberta = _get_priors(dev)

    bridge = UnifiedPertBridge(d_model=256, gene_emb_dim=128, chemberta_dim=chemberta.dim).to(dev)
    bridge.load_state_dict({k: v.float() if v.is_floating_point() else v for k, v in pert_pkg["bridge_state"].items()})
    bridge.eval()

    head = PertAdaptHead(bb_dim=backbone.d_model, pert_dim=256, n_eval_genes=len(eval_genes), d_hidden=256, n_queries=16).to(dev)
    head.load_state_dict({k: v.float() if v.is_floating_point() else v for k, v in pert_pkg["head_state"].items()})
    head.eval()

    cal_pkg = torch.load(cal_path, map_location="cpu", weights_only=False)
    cal = PostHocCalibrator(n_genes=len(eval_genes)).to(dev)
    cal.load_state_dict(cal_pkg["state_dict"])
    cal.eval()

    def _predict_fn(adata_sub: ad.AnnData, perturbation: Dict) -> np.ndarray:
        N, G_in = adata_sub.shape
        X_in = adata_sub.X.toarray().astype(np.float32) if sp.issparse(adata_sub.X) else np.asarray(adata_sub.X, dtype=np.float32)
        in_genes = (
            [str(g).upper() for g in adata_sub.var["gene_symbol"].tolist()]
            if "gene_symbol" in adata_sub.var.columns
            else [str(g).upper() for g in adata_sub.var_names]
        )
        in_g2i = {g: i for i, g in enumerate(in_genes)}
        # Align input control matrix to locked 2,000 eval genes
        X_ev = np.zeros((N, len(eval_genes)), dtype=np.float32)
        for j, g in enumerate(eval_genes):
            if g in in_g2i:
                X_ev[:, j] = X_in[:, in_g2i[g]]
        ctrl_expr_map = {g: float(X_ev[:, j].mean()) for j, g in enumerate(eval_genes)}

        # Mount Step A LoRA_domain (frozen) + Step B LoRA_perturb on shared backbone
        load_domain_lora_state_dict(backbone, dom_sd, freeze=True)
        load_perturb_lora_state_dict(backbone, pert_lora_sd, enable=True)
        backbone.eval()

        with torch.no_grad():
            h_bb = _tokenize_and_encode_cells(fm, backbone, adata_sub, dev)
            e_p = bridge.encode_pert_dict(
                perturbation, backbone.get_gene_embedding_128, ctrl_expr_map, prior_store, chemberta, dev
            ).expand(N, -1)
            raw_d = head(h_bb, e_p, torch.tensor(X_ev, device=dev, dtype=torch.float32))
            cal_d = cal(raw_d, e_p, sample_dispersion=False).cpu().numpy().astype(np.float32)

        # Scatter back onto caller's full input gene order
        delta_out = np.zeros((N, G_in), dtype=np.float32)
        for j, g in enumerate(eval_genes):
            if g in in_g2i:
                delta_out[:, in_g2i[g]] = cal_d[:, j]
        return delta_out

    def _grn_fn(top_k: int = 500) -> pd.DataFrame:
        # Strictly read-only Step A GRN artifact (zero PertAdaptHead involvement!)
        return pd.read_csv(grn_path).head(int(top_k))

    def _impute_fn(adata_sub: ad.AnnData) -> np.ndarray:
        # Strictly read-only frozen Step A LoRA_domain (disable Step B LoRA_perturb!)
        load_domain_lora_state_dict(backbone, dom_sd, freeze=True)
        set_stage_mode(backbone, "domain_only_eval")
        backbone.eval()
        X_in = adata_sub.X.toarray().astype(np.float32) if sp.issparse(adata_sub.X) else np.asarray(adata_sub.X, dtype=np.float32)
        # Smooth denoising in Step A LoRA_domain representation neighborhood
        h_bb = _tokenize_and_encode_cells(fm, backbone, adata_sub, dev).cpu().numpy()
        hn = h_bb / (np.linalg.norm(h_bb, axis=1, keepdims=True) + 1e-8)
        sim = np.clip(hn @ hn.T, 0.0, 1.0)
        sim = sim / np.maximum(sim.sum(axis=1, keepdims=True), 1e-6)
        denoised = (0.7 * X_in + 0.3 * (sim @ X_in)).astype(np.float32)
        return np.maximum(denoised, 0.0)

    return SubtypeSpecialistBundle(
        subtype=subtype,
        config=cfg,
        predictor_fn=_predict_fn,
        grn_fn=_grn_fn,
        impute_fn=_impute_fn,
    )
