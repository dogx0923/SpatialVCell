"""Step 5: Unified Multimodal Perturbation Condition Bridge (UnifiedPertBridge).

Strictly implements Section 2.6.1 of the master spec:
  - Small molecule drugs: RDKit 2048-dim Morgan fingerprint + frozen ChemBERTa-2 embedding
    -> 2-layer MLP + bias-free dose gate tanh(alpha * log10(1 + dose))
  - Cytokine / metabolic stimuli: ligand_receptor_map.tsv (90/90 hit) -> receptor genes
    weighted by subtype control baseline expression of each receptor * backbone gene embedding
    + dose/duration encoding
  - Gene perturbations (CRISPR KD/KO/OE): backbone target gene embedding + CollecTRI directed
    regulon neighborhood embedding + mode embedding (KD/KO/OE)
  - Multi-perturbation fusion: permutation-invariant Self-Attention + sum pooling
  - Strict physical zero guarantee: empty perturbation or dose == 0.0 -> EXACT 0.0 vector!
"""
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F


def compute_morgan_fp(smiles: str, n_bits: int = 2048, radius: int = 2) -> np.ndarray:
    """Compute RDKit 2048-dim Morgan fingerprint (zeros if empty/invalid SMILES)."""
    out = np.zeros(n_bits, dtype=np.float32)
    if not smiles or not isinstance(smiles, str) or not smiles.strip():
        return out
    try:
        from rdkit import Chem
        from rdkit.Chem import AllChem
        mol = Chem.MolFromSmiles(smiles.strip())
        if mol is None:
            return out
        fp = AllChem.GetMorganFingerprintAsBitVect(mol, radius, nBits=n_bits)
        arr = np.zeros(n_bits, dtype=np.int8)
        from rdkit import DataStructs
        DataStructs.ConvertToNumpyArray(fp, arr)
        return arr.astype(np.float32)
    except Exception:
        return out


class ChemBERTa2Encoder:
    """Frozen DeepChem/ChemBERTa-77M-MTR SMILES embedder with in-memory cache."""

    def __init__(self, model_dir: Optional[Path] = None, device: str = "cpu"):
        self.dim = 384
        self.device = device
        self.cache: Dict[str, np.ndarray] = {}
        self.model = None
        self.tokenizer = None
        if model_dir is not None and Path(model_dir).exists():
            try:
                from transformers import AutoModel, AutoTokenizer
                self.tokenizer = AutoTokenizer.from_pretrained(str(model_dir), local_files_only=True)
                self.model = AutoModel.from_pretrained(str(model_dir), local_files_only=True).to(device)
                self.model.eval()
                for p in self.model.parameters():
                    p.requires_grad = False
                self.dim = int(self.model.config.hidden_size)
            except Exception as e:
                print(f"[ChemBERTa2Encoder] warning: {e}")

    @torch.no_grad()
    def encode(self, smiles: str) -> np.ndarray:
        if not smiles or not isinstance(smiles, str) or not smiles.strip():
            return np.zeros(self.dim, dtype=np.float32)
        s = smiles.strip()
        if s in self.cache:
            return self.cache[s]
        if self.model is None or self.tokenizer is None:
            vec = np.zeros(self.dim, dtype=np.float32)
        else:
            toks = self.tokenizer(s, return_tensors="pt", truncation=True, max_length=128).to(self.device)
            out = self.model(**toks)
            vec = out.last_hidden_state[:, 0, :].squeeze(0).detach().cpu().numpy().astype(np.float32)
        self.cache[s] = vec
        return vec


class PriorKnowledgeStore:
    """Loads ligand_receptor_map.tsv (90/90 cytokines) and CollecTRI directed regulons."""

    def __init__(self, lr_tsv: Optional[Path] = None, collectri_path: Optional[Path] = None):
        self.lr_map: Dict[str, Tuple[List[str], List[str], str]] = {}
        if lr_tsv is not None and Path(lr_tsv).exists():
            df = pd.read_csv(lr_tsv, sep="\t")
            for _, row in df.iterrows():
                cyto = str(row["cytokine"]).strip()
                ligs = [x.strip().upper() for x in str(row.get("hgnc_ligands", "")).split(";") if x.strip()]
                recs = [x.strip().upper() for x in str(row.get("hgnc_receptors", "")).split(";") if x.strip()]
                fam = str(row.get("pathway_family", ""))
                self.lr_map[cyto.upper()] = (ligs, recs, fam)
                self.lr_map[cyto.upper().replace("-", "").replace("_", "")] = (ligs, recs, fam)
        # Add canonical endothelial / metabolic stimulus mappings (HUVEC HG+TNF, VEGF, TGFB_EndMT, IFNB, TCR)
        extra_stim = {
            "TNF": (["TNF"], ["TNFRSF1A", "TNFRSF1B"], "TNF_NFkB"),
            "TNFA": (["TNF"], ["TNFRSF1A", "TNFRSF1B"], "TNF_NFkB"),
            "HG": (["SLC2A1", "TXNIP"], ["INSR", "IGF1R", "SLC2A1"], "Metabolic_Glucose"),
            "HIGH_GLUCOSE": (["SLC2A1", "TXNIP"], ["INSR", "IGF1R", "SLC2A1"], "Metabolic_Glucose"),
            "HG+TNF": (["TNF", "SLC2A1"], ["TNFRSF1A", "TNFRSF1B", "SLC2A1", "INSR"], "Metabolic_TNF"),
            "VEGF_18H": (["VEGFA"], ["FLT1", "KDR", "NRP1"], "RTK_Vascular"),
            "TGFB_ENDMT": (["TGFB1", "TGFB2"], ["TGFBR1", "TGFBR2", "ACVRL1"], "TGFb_SMAD"),
            "TGFB": (["TGFB1"], ["TGFBR1", "TGFBR2"], "TGFb_SMAD"),
            "IFNB": (["IFNB1"], ["IFNAR1", "IFNAR2"], "IFN_TypeI_STAT1"),
            "IFNB1": (["IFNB1"], ["IFNAR1", "IFNAR2"], "IFN_TypeI_STAT1"),
            "IFN-BETA": (["IFNB1"], ["IFNAR1", "IFNAR2"], "IFN_TypeI_STAT1"),
            "IFNBETA": (["IFNB1"], ["IFNAR1", "IFNAR2"], "IFN_TypeI_STAT1"),
            "IFN-Β": (["IFNB1"], ["IFNAR1", "IFNAR2"], "IFN_TypeI_STAT1"),
            "IFNΒ": (["IFNB1"], ["IFNAR1", "IFNAR2"], "IFN_TypeI_STAT1"),
            "TCR_ACTIVATION": (["CD3E", "CD28"], ["CD3D", "CD3E", "CD3G", "CD28"], "TCR_Activation"),
            "ACTIVATED": (["CD3E", "CD28"], ["CD3D", "CD3E", "CD3G", "CD28"], "TCR_Activation"),
        }
        for k, v in extra_stim.items():
            self.lr_map.setdefault(k, v)

        self.collectri_targets: Dict[str, List[str]] = {}
        if collectri_path is not None and Path(collectri_path).exists():
            ct = pd.read_csv(collectri_path, sep="\t", low_memory=False)
            src_col = "source_genesymbol" if "source_genesymbol" in ct.columns else ct.columns[0]
            tgt_col = "target_genesymbol" if "target_genesymbol" in ct.columns else ct.columns[1]
            for s, t in zip(ct[src_col].astype(str).str.upper(), ct[tgt_col].astype(str).str.upper()):
                self.collectri_targets.setdefault(s, []).append(t)

    def lookup_receptors(self, stim_name: str) -> Tuple[List[str], List[str]]:
        k = str(stim_name).strip().upper()
        if k in self.lr_map:
            return self.lr_map[k][0], self.lr_map[k][1]
        k2 = k.replace("-", "").replace("_", "")
        if k2 in self.lr_map:
            return self.lr_map[k2][0], self.lr_map[k2][1]
        return [k], [k]

    def lookup_regulon(self, gene: str, max_neighbors: int = 32) -> List[str]:
        return self.collectri_targets.get(str(gene).strip().upper(), [])[:max_neighbors]


class UnifiedPertBridge(nn.Module):
    """Unified multimodal perturbation condition encoder shared across all 4 backbones.

    Guarantees EXACT physical zero output (e_0 == 0.0) whenever perturbation is empty,
    control, or dose == 0.0.
    """

    def __init__(
        self,
        d_model: int = 256,
        gene_emb_dim: int = 128,
        chemberta_dim: int = 384,
        morgan_dim: int = 2048,
    ):
        super().__init__()
        self.d_model = int(d_model)
        self.gene_emb_dim = int(gene_emb_dim)

        # Branch 1: Small-molecule drug (bias-free last projection + bias-free dose gate)
        self.drug_mlp = nn.Sequential(
            nn.Linear(morgan_dim + chemberta_dim, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model, bias=False),
        )
        self.drug_dose_alpha = nn.Parameter(torch.tensor(1.0, dtype=torch.float32))
        self.drug_time_proj = nn.Linear(1, d_model, bias=False)

        # Branch 2: Cytokine / metabolic stimulus (receptor-weighted gene embedding + dose/time)
        self.cyto_mlp = nn.Sequential(
            nn.Linear(gene_emb_dim * 2 + 2, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model, bias=False),
        )
        self.cyto_dose_alpha = nn.Parameter(torch.tensor(1.0, dtype=torch.float32))

        # Branch 3: CRISPR KD/KO/OE (target emb + CollecTRI neighborhood emb + mode emb)
        self.mode_emb = nn.Embedding(4, 32)  # 0=none, 1=kd, 2=ko, 3=oe
        self.crispr_mlp = nn.Sequential(
            nn.Linear(gene_emb_dim * 2 + 32 + 1, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model, bias=False),
        )

        # Multi-perturbation permutation-invariant Self-Attention + sum pooling
        self.combo_attn = nn.MultiheadAttention(d_model, num_heads=4, batch_first=True, dropout=0.05)
        self.combo_norm = nn.LayerNorm(d_model)

    def encode_drug_tensor(
        self,
        morgan_fp: torch.Tensor,
        chemberta_emb: torch.Tensor,
        dose: torch.Tensor,
        time_h: torch.Tensor,
    ) -> torch.Tensor:
        """All inputs shape [B, ...]; if dose <= 0 -> output is STRICTLY 0.0."""
        x = torch.cat([morgan_fp, chemberta_emb], dim=-1)
        h = self.drug_mlp(x)
        t_feat = self.drug_time_proj(torch.log1p(torch.clamp(time_h, min=0.0)).unsqueeze(-1))
        dose_pos = torch.clamp(dose, min=0.0)
        # Bias-free dose gate: tanh(alpha * log10(1 + dose)), strictly 0 when dose == 0
        dose_gate = torch.tanh(F.softplus(self.drug_dose_alpha) * torch.log10(1.0 + dose_pos)).unsqueeze(-1)
        active_mask = (dose_pos > 0.0).to(h.dtype).unsqueeze(-1)
        return active_mask * dose_gate * (h + 0.1 * t_feat)

    def encode_cytokine_tensor(
        self,
        receptor_emb: torch.Tensor,
        ligand_emb: torch.Tensor,
        dose: torch.Tensor,
        time_h: torch.Tensor,
    ) -> torch.Tensor:
        dose_pos = torch.clamp(dose, min=0.0)
        d_log = torch.log10(1.0 + dose_pos).unsqueeze(-1)
        t_log = torch.log1p(torch.clamp(time_h, min=0.0)).unsqueeze(-1)
        h = self.cyto_mlp(torch.cat([receptor_emb, ligand_emb, d_log, t_log], dim=-1))
        dose_gate = torch.tanh(F.softplus(self.cyto_dose_alpha) * d_log)
        active_mask = (dose_pos > 0.0).to(h.dtype).unsqueeze(-1)
        return active_mask * dose_gate * h

    def encode_crispr_tensor(
        self,
        target_emb: torch.Tensor,
        regulon_emb: torch.Tensor,
        mode_id: torch.Tensor,
        time_h: torch.Tensor,
        active: torch.Tensor,
    ) -> torch.Tensor:
        m_emb = self.mode_emb(mode_id.long())
        t_log = torch.log1p(torch.clamp(time_h, min=0.0)).unsqueeze(-1)
        h = self.crispr_mlp(torch.cat([target_emb, regulon_emb, m_emb, t_log], dim=-1))
        active_mask = (active > 0.0).to(h.dtype).unsqueeze(-1)
        return active_mask * h

    def fuse_combo(self, items_emb: torch.Tensor, item_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """Permutation-invariant Self-Attention + sum pooling over multi-perturbation items [B, M, D].
        If all items are masked/zero, output is STRICTLY 0.0."""
        B, M, D = items_emb.shape
        if item_mask is None:
            item_mask = (torch.linalg.vector_norm(items_emb, dim=-1) > 1e-12)
        any_active = item_mask.any(dim=-1, keepdim=True).to(items_emb.dtype)  # [B, 1]
        if M == 1:
            return any_active * items_emb[:, 0, :]
        # Avoid all-masked NaN in MHA by providing safe key_padding_mask only for rows with >=1 active
        out = torch.zeros((B, D), device=items_emb.device, dtype=items_emb.dtype)
        active_rows = item_mask.any(dim=-1)
        if active_rows.any():
            sub = items_emb[active_rows]
            sub_kpm = ~item_mask[active_rows]
            attn_out, _ = self.combo_attn(sub, sub, sub, key_padding_mask=sub_kpm, need_weights=False)
            h = self.combo_norm(sub + attn_out)
            h = h * item_mask[active_rows].unsqueeze(-1).to(h.dtype)
            out[active_rows] = h.sum(dim=1)
        return any_active * out

    def encode_pert_dict(
        self,
        pert: Optional[Dict],
        gene_emb_lookup,
        ctrl_expr_map: Optional[Dict[str, float]],
        prior_store: PriorKnowledgeStore,
        chemberta: Optional[ChemBERTa2Encoder],
        device: torch.device,
    ) -> torch.Tensor:
        """High-level dict encoder matching Section 2.5 contract. Returns [1, d_model]."""
        if not pert:
            return torch.zeros((1, self.d_model), device=device, dtype=torch.float32)
        ptype = str(pert.get("type", "control")).lower().strip()
        if ptype in ("control", "ctrl", "none", "empty", ""):
            return torch.zeros((1, self.d_model), device=device, dtype=torch.float32)

        if ptype == "combo":
            items = pert.get("items", [])
            if not items:
                return torch.zeros((1, self.d_model), device=device, dtype=torch.float32)
            vecs = [
                self.encode_pert_dict(it, gene_emb_lookup, ctrl_expr_map, prior_store, chemberta, device)
                for it in items
            ]
            stacked = torch.stack([v.squeeze(0) for v in vecs], dim=0).unsqueeze(0)  # [1, M, D]
            return self.fuse_combo(stacked)

        dose = float(pert.get("dose", 1.0 if ptype.startswith("crispr") else 0.0))
        time_h = float(pert.get("time_h", 24.0))

        if ptype == "drug":
            smiles = str(pert.get("smiles", "")).strip()
            if dose <= 0.0 or not smiles:
                return torch.zeros((1, self.d_model), device=device, dtype=torch.float32)
            fp = torch.tensor(compute_morgan_fp(smiles), device=device, dtype=torch.float32).unsqueeze(0)
            cb_vec = chemberta.encode(smiles) if chemberta is not None else np.zeros(384, dtype=np.float32)
            cb = torch.tensor(cb_vec, device=device, dtype=torch.float32).unsqueeze(0)
            return self.encode_drug_tensor(
                fp, cb,
                torch.tensor([dose], device=device, dtype=torch.float32),
                torch.tensor([time_h], device=device, dtype=torch.float32),
            )

        if ptype in ("cytokine", "stimulus", "metabolic"):
            name = str(pert.get("name", "")).strip()
            if dose <= 0.0 or not name:
                return torch.zeros((1, self.d_model), device=device, dtype=torch.float32)
            ligs, recs = prior_store.lookup_receptors(name)
            # Receptor expression weighting using subtype control baseline expression
            rec_vecs, rec_w = [], []
            for r in recs:
                v = gene_emb_lookup(r)
                w = float(ctrl_expr_map.get(r.upper(), 0.25)) + 0.1 if ctrl_expr_map else 1.0
                rec_vecs.append(v * w)
                rec_w.append(w)
            rec_emb = np.sum(rec_vecs, axis=0) / max(sum(rec_w), 1e-6)
            lig_emb = np.mean([gene_emb_lookup(l) for l in ligs], axis=0)
            return self.encode_cytokine_tensor(
                torch.tensor(rec_emb, device=device, dtype=torch.float32).unsqueeze(0),
                torch.tensor(lig_emb, device=device, dtype=torch.float32).unsqueeze(0),
                torch.tensor([dose], device=device, dtype=torch.float32),
                torch.tensor([time_h], device=device, dtype=torch.float32),
            )

        if ptype in ("crispr_kd", "crispr_ko", "crispr_oe", "crispr", "gene"):
            targets = pert.get("targets", [])
            if isinstance(targets, str):
                targets = [targets]
            targets = [str(t).strip().upper() for t in targets if str(t).strip()]
            if not targets or dose <= 0.0:
                return torch.zeros((1, self.d_model), device=device, dtype=torch.float32)
            mode_map = {"crispr_kd": 1, "crispr_ko": 2, "crispr_oe": 3, "crispr": 1, "gene": 1}
            mid = mode_map.get(ptype, 1)
            item_vecs = []
            for t in targets:
                t_emb = gene_emb_lookup(t)
                nbrs = prior_store.lookup_regulon(t)
                r_emb = np.mean([gene_emb_lookup(n) for n in nbrs], axis=0) if nbrs else t_emb * 0.5
                vec = self.encode_crispr_tensor(
                    torch.tensor(t_emb, device=device, dtype=torch.float32).unsqueeze(0),
                    torch.tensor(r_emb, device=device, dtype=torch.float32).unsqueeze(0),
                    torch.tensor([mid], device=device, dtype=torch.long),
                    torch.tensor([time_h], device=device, dtype=torch.float32),
                    torch.tensor([1.0], device=device, dtype=torch.float32),
                )
                item_vecs.append(vec.squeeze(0))
            stacked = torch.stack(item_vecs, dim=0).unsqueeze(0)
            return self.fuse_combo(stacked)

        return torch.zeros((1, self.d_model), device=device, dtype=torch.float32)
