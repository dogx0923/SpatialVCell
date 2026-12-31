"""Official Tokenizers for all 4 Pretrained Foundation Backbones (AC-ZOO-02).

Strictly implements each model's paper-specified input representation:
  1. FM-1 Arc State: log1p(CP10K) continuous expression + same-batch K=64 Set sampling
  2. FM-2 scGPT: Official 51-bin relative expression binning + HGNC vocab.json
  3. FM-3 Geneformer-V2: HGNC -> Ensembl ID -> divide by gene_median_dictionary_gc104M.pkl
                         -> rank descending non-zero genes -> <cls> ... <eos> up to 4096 tokens
  4. FM-4 scFoundation: Official fixed 19,264 HGNC gene order (OS_scRNA_gene_index.19264.tsv)
                        + real total read count S and target read count T depth indicators
"""
import json
import pickle
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import scipy.sparse as sp


def _to_dense_f32(X) -> np.ndarray:
    if sp.issparse(X):
        return X.toarray().astype(np.float32)
    return np.asarray(X, dtype=np.float32)


def log1p_cp10k(counts: np.ndarray) -> np.ndarray:
    c = np.maximum(np.asarray(counts, dtype=np.float32), 0.0)
    lib = np.maximum(c.sum(axis=1, keepdims=True), 1.0)
    return np.log1p(c / lib * 1e4).astype(np.float32)


# ==============================================================================
# FM-1: Arc State Tokenizer (Set-LogCP10K, K=64 same-batch sets)
# ==============================================================================
class ArcStateTokenizer:
    """Prepares log1p(CP10K) continuous expression aligned to Arc State SE-600M gene list
    and builds same-batch cell sets of size K=64."""

    def __init__(self, protein_emb_genes: Optional[List[str]] = None, set_size: int = 64):
        self.set_size = int(set_size)
        self.gene_order = [str(g).upper() for g in protein_emb_genes] if protein_emb_genes is not None else None

    def tokenize_matrix(self, counts_or_log, gene_names: List[str], is_counts: bool = True) -> Dict[str, np.ndarray]:
        X = _to_dense_f32(counts_or_log)
        if is_counts:
            X = log1p_cp10k(X)
        g_up = [str(g).upper() for g in gene_names]
        if self.gene_order is not None:
            g2i = {g: i for i, g in enumerate(g_up)}
            aligned = np.zeros((X.shape[0], len(self.gene_order)), dtype=np.float32)
            mask = np.zeros(len(self.gene_order), dtype=np.bool_)
            for j, tg in enumerate(self.gene_order):
                if tg in g2i:
                    aligned[:, j] = X[:, g2i[tg]]
                    mask[j] = True
            return {"X_log": aligned, "gene_mask": mask}
        return {"X_log": X, "gene_mask": np.ones(X.shape[1], dtype=np.bool_)}

    def sample_same_batch_sets(
        self, batch_ids: np.ndarray, rng: Optional[np.random.Generator] = None
    ) -> np.ndarray:
        """Return array of shape [N_sets, K] where every row draws K cells from the SAME batch."""
        if rng is None:
            rng = np.random.default_rng(42)
        b_arr = np.asarray(batch_ids).astype(str)
        sets = []
        for b in sorted(set(b_arr.tolist())):
            idx = np.where(b_arr == b)[0]
            if len(idx) == 0:
                continue
            n_sets = max(1, int(np.ceil(len(idx) / self.set_size)))
            for s in range(n_sets):
                replace = len(idx) < self.set_size
                picked = rng.choice(idx, size=self.set_size, replace=replace)
                sets.append(picked)
        return np.stack(sets, axis=0).astype(np.int64)


# ==============================================================================
# FM-2: scGPT Official 51-Bin Tokenizer
# ==============================================================================
class ScGPTOfficialTokenizer:
    """Official scGPT 51-bin relative expression binning + HGNC vocab.json."""

    def __init__(self, vocab_path: Path, n_bins: int = 51, max_genes: int = 1200):
        self.vocab: Dict[str, int] = json.loads(Path(vocab_path).read_text(encoding="utf-8"))
        self.vocab_upper: Dict[str, int] = {k.upper(): int(v) for k, v in self.vocab.items()}
        self.pad_id = int(self.vocab.get("<pad>", 0))
        self.cls_id = int(self.vocab.get("<cls>", self.vocab.get("<eoc>", 1)))
        self.n_bins = int(n_bins)
        self.max_genes = int(max_genes)

    @staticmethod
    def bin_expression_51(x_row: np.ndarray, n_bins: int = 51) -> np.ndarray:
        """Official scGPT relative quantile binning: zeros -> bin 0, non-zeros -> bins 1..(n_bins-1)."""
        out = np.zeros_like(x_row, dtype=np.int64)
        nz = x_row > 0
        if not np.any(nz):
            return out
        vals = x_row[nz]
        if vals.size == 1 or float(vals.max() - vals.min()) < 1e-8:
            out[nz] = n_bins // 2
            return out
        edges = np.quantile(vals, np.linspace(0.0, 1.0, n_bins))
        # Ensure strict monotonicity for digitize
        bins = np.digitize(vals, edges[1:-1], right=False) + 1
        out[nz] = np.clip(bins, 1, n_bins - 1)
        return out

    def tokenize(
        self,
        counts_or_log,
        gene_names: List[str],
        is_counts: bool = True,
        max_len: Optional[int] = None,
    ) -> Dict[str, np.ndarray]:
        X = _to_dense_f32(counts_or_log)
        if is_counts:
            X = log1p_cp10k(X)
        g_up = [str(g).upper() for g in gene_names]
        keep_cols, token_ids = [], []
        for j, g in enumerate(g_up):
            if g in self.vocab_upper:
                keep_cols.append(j)
                token_ids.append(self.vocab_upper[g])
        keep_cols = np.asarray(keep_cols, dtype=np.int64)
        token_ids = np.asarray(token_ids, dtype=np.int64)
        X_sub = X[:, keep_cols]
        L = min(max_len or self.max_genes, len(keep_cols))

        N = X_sub.shape[0]
        gene_ids_out = np.full((N, L), self.pad_id, dtype=np.int64)
        bin_vals_out = np.zeros((N, L), dtype=np.int64)
        pad_mask_out = np.ones((N, L), dtype=np.bool_)

        for i in range(N):
            row = X_sub[i]
            binned = self.bin_expression_51(row, self.n_bins)
            # Prioritize expressed genes, then fill up to L
            nz_idx = np.where(row > 0)[0]
            if len(nz_idx) >= L:
                sel = nz_idx[np.argsort(-row[nz_idx])[:L]]
            else:
                z_idx = np.where(row <= 0)[0]
                need = L - len(nz_idx)
                sel = np.concatenate([nz_idx, z_idx[:need]])
            gene_ids_out[i, : len(sel)] = token_ids[sel]
            bin_vals_out[i, : len(sel)] = binned[sel]
            pad_mask_out[i, : len(sel)] = False

        return {
            "gene_ids": gene_ids_out,
            "bin_values": bin_vals_out,
            "pad_mask": pad_mask_out,
            "n_matched_genes": int(len(keep_cols)),
        }


# ==============================================================================
# FM-3: Geneformer-V2 Official Rank-Value Tokenizer (gc104M, i4096)
# ==============================================================================
class GeneformerV2Tokenizer:
    """Official Geneformer-V2 Rank-Value Encoding:
    HGNC -> Ensembl ID -> normalize by 10k counts -> divide by gene_median_dictionary_gc104M.pkl
    -> sort non-zero genes descending -> [<cls>, g1, g2, ..., <eos>] truncated to 4096 tokens."""

    def __init__(
        self,
        gf_dir: Path,
        symbol2ensg_path: Optional[Path] = None,
        max_len: int = 4096,
    ):
        gf_dir = Path(gf_dir)
        gfd = gf_dir / "geneformer"
        with open(gfd / "gene_median_dictionary_gc104M.pkl", "rb") as f:
            self.median_dict: Dict[str, float] = pickle.load(f)
        with open(gfd / "token_dictionary_gc104M.pkl", "rb") as f:
            self.token_dict: Dict[str, int] = pickle.load(f)
        with open(gfd / "gene_name_id_dict_gc104M.pkl", "rb") as f:
            raw_g2e: Dict[str, str] = pickle.load(f)
        self.sym2ensg: Dict[str, str] = {str(k).upper(): str(v) for k, v in raw_g2e.items()}
        if symbol2ensg_path is not None and Path(symbol2ensg_path).exists():
            extra = json.loads(Path(symbol2ensg_path).read_text(encoding="utf-8"))
            for k, v in extra.items():
                ku = str(k).upper()
                if ku not in self.sym2ensg:
                    self.sym2ensg[ku] = str(v).split(".")[0]
        self.pad_id = int(self.token_dict.get("<pad>", 0))
        self.mask_id = int(self.token_dict.get("<mask>", 1))
        self.cls_id = int(self.token_dict.get("<cls>", 2))
        self.eos_id = int(self.token_dict.get("<eos>", 3))
        self.max_len = int(max_len)

    def map_genes_to_tokens(
        self, gene_names: List[str], ensembl_ids: Optional[List[str]] = None
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return (col_indices, token_ids, median_values) for all mappable genes."""
        cols, tids, meds = [], [], []
        for j, g in enumerate(gene_names):
            ensg = None
            if ensembl_ids is not None:
                cand = str(ensembl_ids[j]).split(".")[0]
                if cand in self.token_dict and cand in self.median_dict:
                    ensg = cand
            if ensg is None:
                gu = str(g).upper()
                if gu.startswith("ENSG") and gu.split(".")[0] in self.token_dict:
                    ensg = gu.split(".")[0]
                elif gu in self.sym2ensg:
                    cand = self.sym2ensg[gu].split(".")[0]
                    if cand in self.token_dict and cand in self.median_dict:
                        ensg = cand
            if ensg is not None and float(self.median_dict[ensg]) > 0:
                cols.append(j)
                tids.append(int(self.token_dict[ensg]))
                meds.append(float(self.median_dict[ensg]))
        return (
            np.asarray(cols, dtype=np.int64),
            np.asarray(tids, dtype=np.int64),
            np.asarray(meds, dtype=np.float32),
        )

    def tokenize(
        self,
        counts,
        gene_names: List[str],
        ensembl_ids: Optional[List[str]] = None,
        max_len: Optional[int] = None,
    ) -> Dict[str, np.ndarray]:
        C = _to_dense_f32(counts)
        cols, tids, meds = self.map_genes_to_tokens(gene_names, ensembl_ids)
        L = int(max_len or self.max_len)
        N = C.shape[0]
        # Total counts across all genes per cell for CP10K scaling
        lib = np.maximum(C.sum(axis=1, keepdims=True), 1.0)
        C_sub = (C[:, cols] / lib) * 1e4
        # Divide by official Genecorpus-104M gene medians
        norm_rank_val = C_sub / meds[None, :]

        input_ids = np.full((N, L), self.pad_id, dtype=np.int64)
        attn_mask = np.zeros((N, L), dtype=np.int64)
        lengths = np.zeros(N, dtype=np.int64)

        max_genes_seq = L - 2  # reserve <cls> and <eos>
        for i in range(N):
            row = norm_rank_val[i]
            nz = np.where(row > 0)[0]
            if len(nz) > 0:
                order = nz[np.argsort(-row[nz], kind="mergesort")[:max_genes_seq]]
                seq = tids[order]
            else:
                seq = np.empty(0, dtype=np.int64)
            seq_len = len(seq) + 2
            input_ids[i, 0] = self.cls_id
            if len(seq) > 0:
                input_ids[i, 1 : 1 + len(seq)] = seq
            input_ids[i, 1 + len(seq)] = self.eos_id
            attn_mask[i, :seq_len] = 1
            lengths[i] = seq_len

        return {
            "input_ids": input_ids,
            "attention_mask": attn_mask,
            "lengths": lengths,
            "n_matched_genes": int(len(cols)),
        }


# ==============================================================================
# FM-4: scFoundation Official 19,264 HGNC + (S, T) Read-Depth Tokenizer
# ==============================================================================
class ScFoundationTokenizer:
    """Official BioMap scFoundation fixed 19,264 HGNC gene alignment + read-depth (S, T) tokens."""

    def __init__(self, gene_index_tsv: Path):
        df = pd.read_csv(gene_index_tsv, sep="\t")
        col = "gene_name" if "gene_name" in df.columns else df.columns[0]
        self.gene_list: List[str] = [str(g).strip().upper() for g in df[col].tolist()]
        assert len(self.gene_list) == 19264, f"Expected 19,264 genes, got {len(self.gene_list)}"
        self.gene2idx: Dict[str, int] = {g: i for i, g in enumerate(self.gene_list)}

    def tokenize(self, counts, gene_names: List[str], target_depth_shift: float = 0.0) -> Dict[str, np.ndarray]:
        C = np.maximum(_to_dense_f32(counts), 0.0)
        N = C.shape[0]
        # True input total UMI read count S = log10(sum_counts)
        total_umi = np.maximum(C.sum(axis=1), 1.0)
        S = np.log10(total_umi).astype(np.float32)
        T = (S + float(target_depth_shift)).astype(np.float32)

        # Log1p(CP10K) aligned strictly to the fixed 19,264 gene slots (missing genes 0-padded)
        X_log = np.log1p(C / total_umi[:, None] * 1e4).astype(np.float32)
        aligned = np.zeros((N, 19264), dtype=np.float32)
        present = np.zeros(19264, dtype=np.bool_)
        src_cols, dst_cols = [], []
        seen = set()
        for j, g in enumerate(gene_names):
            gu = str(g).strip().upper()
            if gu in self.gene2idx and gu not in seen:
                idx = self.gene2idx[gu]
                src_cols.append(j)
                dst_cols.append(idx)
                present[idx] = True
                seen.add(gu)
        if src_cols:
            aligned[:, dst_cols] = X_log[:, src_cols]

        # Append T and S as columns 19264 and 19265 per official scFoundation spec
        full_19266 = np.concatenate([aligned, T[:, None], S[:, None]], axis=1).astype(np.float32)
        return {
            "expr_19264": aligned,
            "S": S,
            "T": T,
            "input_19266": full_19266,
            "present_mask": present,
            "n_matched_genes": int(len(dst_cols)),
        }
