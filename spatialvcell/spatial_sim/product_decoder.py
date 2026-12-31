"""Step 3 (Gate 3): Two-Tier Cellular Product Decoder (CellularProductDecoder).

Strictly separates biological layers (NEVER equates mRNA directly with small-molecule metabolites):
  Tier 1 — Secreted Proteins, Adhesion Molecules & Extracellular Matrix (ΔSecretome):
    - Expression-presence masked linear abundance change in CP10K units:
        ΔS_g = expm1(X_post,g) - expm1(X_ctrl,g)  [= exp(X_post,g) - exp(X_ctrl,g)]
      and safe relative percentage change ΔS_g%.
    - Covers 4 core diabetic functional groups + pancreas islet hormone supplement:
        1. Chemokines & leukocyte recruitment: CCL2, CXCL8, CXCL10, CCL5, VCAM1, ICAM1
        2. Pro-inflammatory cytokines: IL1B, IL6, TNF, IFNG
        3. Vascular tone, permeability & angiogenesis: VEGFA, EDN1, ANGPT2, NOS3
        4. Pro-fibrotic ECM remodeling: COL1A1, COL1A2, COL3A1, FN1, TGFB1, TIMP1, MMP7
        5. Pancreas islet hormones (Track A supplement): INS, GCG, SST

  Tier 2 — Enzyme-Constrained Small-Molecule Metabolite Flux Proxies (ΔMetaboliteFlux):
    - Deterministic scFEA / KEGG rate-limiting enzyme stoichiometric balance:
        ΔFlux = Flux(X_post) - Flux(X_ctrl)
    - Guarantees STRICT 0.0000 whenever Δx == 0.0, zero NaN/Inf, and transparently logs
      exact panel-present canonical enzymes vs panel-absent enzymes & canonical proxies.
    - Axes:
        1. Lactate_Efflux (glycolytic uptake/lactate export - mitochondrial pyruvate oxidation)
        2. NO_Bioavailability (eNOS/BH4 synthesis axis - superoxide/uncoupling loss)
        3. ROS_AGE_Stress (hyperglycemic oxidative/dicarbonyl axis - antioxidant/GLO1 clearance)
        4. Vasoactive_Eicosanoids (arachidonic acid -> PGE2/TXA2 synthase axis)
"""
from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np
import scipy.sparse as sp


TIER1_SECRETOME_GROUPS: Dict[str, List[str]] = {
    "chemokine_adhesion": ["CCL2", "CXCL8", "CXCL10", "CCL5", "VCAM1", "ICAM1"],
    "proinflammatory_cytokine": ["IL1B", "IL6", "TNF", "IFNG"],
    "vascular_tone_angiogenesis": ["VEGFA", "EDN1", "ANGPT2", "NOS3"],
    "profibrotic_ecm": ["COL1A1", "COL1A2", "COL3A1", "FN1", "TGFB1", "TIMP1", "MMP7"],
    "pancreas_islet_hormone": ["INS", "GCG", "SST"],
}

# Canonical primary enzyme lists + panel-fallback KEGG endothelial/metabolic proxy enzymes
# (fallback proxies are ONLY activated when canonical genes are absent from a targeted spatial panel like CosMx-2974,
#  and every used vs absent gene is transparently reported in decoder metadata!)
TIER2_FLUX_SPECS: Dict[str, Dict[str, List[str]]] = {
    "Lactate_Efflux": {
        "pos_canonical": ["SLC2A1", "HK1", "HK2", "PFKL", "PFKP", "GAPDH", "PKM", "LDHA", "SLC16A3"],
        "pos_panel_supplement": ["PFKFB3", "ENO1", "PGK1", "ALDOA"],
        "neg_canonical": ["PDHA1", "PDHB", "LDHB"],
        "neg_panel_supplement": ["IDH2", "COX4I1"],
    },
    "NO_Bioavailability": {
        "pos_canonical": ["NOS3", "GCH1", "DHFR", "ASS1"],
        # When NOS3/GCH1/DHFR/ASS1 are outside targeted CosMx-2974 panel, retain ONLY laminar-shear protective
        # transcription factors (KLF2, KLF4), explicitly excluding hypoxia-inducible permeability receptor KDR
        "pos_panel_supplement": ["KLF2", "KLF4"],
        "neg_canonical": ["NOX4", "CYBB"],
        # Vasoconstrictor / eNOS-uncoupling antagonist opposing shear-protective NO bioavailability
        "neg_panel_supplement": ["EDN1"],
    },
    "ROS_AGE_Stress": {
        "pos_canonical": ["TXNIP", "NOX4", "CYBB", "AGER"],
        # Activated when NOX4/AGER are outside CosMx-2974 panel (NADPH oxidase p47phox, RAGE ligands, COX-2 ROS)
        "pos_panel_supplement": ["NCF1", "S100A8", "S100A9", "PTGS2"],
        "neg_canonical": ["GLO1", "SOD2", "GPX1", "PRDX1", "TXN", "NFE2L2"],
        "neg_panel_supplement": ["SOD1", "CAT", "TXNRD1"],
    },
    "Vasoactive_Eicosanoids": {
        "pos_canonical": ["PLA2G4A", "PTGS1", "PTGS2", "PTGES", "TBXAS1"],
        "pos_panel_supplement": ["PTGES2", "ALOX5AP"],
        "neg_canonical": [],
        "neg_panel_supplement": [],
    },
}


class CellularProductDecoder:
    """Two-tier deterministic cellular product decoder with strict zero-drift guarantee."""

    def __init__(self, var_genes: List[str], max_log1p_clip: float = 11.0):
        self.var_genes = [str(g).upper() for g in var_genes]
        self.g2i = {g: i for i, g in enumerate(self.var_genes)}
        self.max_log1p_clip = float(max_log1p_clip)

        # Resolve exact gene sets present in this panel & record full transparency audit
        self.tier1_resolved: Dict[str, Dict[str, List[str]]] = {}
        for grp, gs in TIER1_SECRETOME_GROUPS.items():
            self.tier1_resolved[grp] = {
                "present": [g for g in gs if g in self.g2i],
                "absent": [g for g in gs if g not in self.g2i],
            }

        self.tier2_resolved: Dict[str, Dict[str, List[str]]] = {}
        for axis, spec in TIER2_FLUX_SPECS.items():
            pos_can = [g for g in spec["pos_canonical"] if g in self.g2i]
            pos_abs = [g for g in spec["pos_canonical"] if g not in self.g2i]
            pos_sup = [g for g in spec["pos_panel_supplement"] if g in self.g2i] if len(pos_can) < 2 else []
            # Include panel supplements when canonical rate-limiting enzymes/receptors (e.g. HK/PFK or NOX4/AGER) are panel-absent
            if axis in ("Lactate_Efflux", "ROS_AGE_Stress") and len(pos_abs) > 0:
                pos_sup = [g for g in spec["pos_panel_supplement"] if g in self.g2i]
            neg_can = [g for g in spec["neg_canonical"] if g in self.g2i]
            neg_abs = [g for g in spec["neg_canonical"] if g not in self.g2i]
            neg_sup = [g for g in spec["neg_panel_supplement"] if g in self.g2i] if (len(spec["neg_canonical"]) > 0 and len(neg_can) < 2) else []
            self.tier2_resolved[axis] = {
                "pos_used": pos_can + pos_sup,
                "pos_canonical_present": pos_can,
                "pos_canonical_absent": pos_abs,
                "pos_proxy_supplement": pos_sup,
                "neg_used": neg_can + neg_sup,
                "neg_canonical_present": neg_can,
                "neg_canonical_absent": neg_abs,
                "neg_proxy_supplement": neg_sup,
            }

    def get_schema_audit(self) -> Dict:
        return {
            "n_panel_genes": len(self.var_genes),
            "tier1_secretome_coverage": self.tier1_resolved,
            "tier2_metabolite_flux_coverage": self.tier2_resolved,
        }

    def decode(
        self,
        X_ctrl: np.ndarray | sp.spmatrix,
        dx: np.ndarray,
        subtypes: Optional[np.ndarray] = None,
    ) -> Dict[str, Dict[str, np.ndarray]]:
        """Decode (X_ctrl, dx) -> Tier 1 ΔSecretome (linear CP10K & %) and Tier 2 ΔMetaboliteFlux.

        Guarantees exact 0.0000 when dx == 0.0 and zero NaN/Inf.
        """
        Xc = X_ctrl.toarray().astype(np.float64) if sp.issparse(X_ctrl) else np.asarray(X_ctrl, dtype=np.float64)
        D = np.asarray(dx, dtype=np.float64)
        N = Xc.shape[0]

        # Exact zero mask per cell (preserves bit-exact 0.0000 when dx == 0)
        nz_cell = np.any(D != 0.0, axis=1)
        Xp = np.where(nz_cell[:, None], np.clip(Xc + D, 0.0, self.max_log1p_clip), Xc)

        # ---- Tier 1: Secreted Proteins, Adhesion Molecules & ECM ----
        t1_delta_cp10k: Dict[str, np.ndarray] = {}
        t1_delta_pct: Dict[str, np.ndarray] = {}
        t1_group_scores: Dict[str, np.ndarray] = {}

        # Optional subtype expression-presence mask: gene active in subtype if >=1% cells express it OR induced
        st_active_cache: Dict[str, np.ndarray] = {}
        if subtypes is not None:
            st_arr = np.asarray(subtypes).astype(str)
            unique_st = sorted(set(st_arr.tolist()))
        else:
            st_arr = None
            unique_st = []

        for grp, info in self.tier1_resolved.items():
            grp_vals = []
            for g in info["present"]:
                j = self.g2i[g]
                c_lin = np.expm1(np.clip(Xc[:, j], 0.0, self.max_log1p_clip))
                p_lin = np.expm1(Xp[:, j])
                d_lin = np.where(D[:, j] != 0.0, p_lin - c_lin, 0.0)

                # Expression-presence mask per cell/subtype (suppress noise in completely non-expressing lineages)
                if st_arr is not None:
                    mask = np.zeros(N, dtype=bool)
                    for st in unique_st:
                        m_st = st_arr == st
                        # Active if subtype expresses gene at baseline (>0.5% cells or mean>0.01) OR strong induction
                        if (Xc[m_st, j] > 0.0).mean() >= 0.005 or np.abs(D[m_st, j]).mean() >= 0.02:
                            mask[m_st] = True
                    d_lin = np.where(mask, d_lin, 0.0)

                denom = np.maximum(c_lin, 0.25)
                d_pct = np.where(d_lin != 0.0, 100.0 * d_lin / denom, 0.0)
                t1_delta_cp10k[g] = d_lin.astype(np.float32)
                t1_delta_pct[g] = np.clip(d_pct, -500.0, 2000.0).astype(np.float32)
                grp_vals.append(np.sign(d_lin) * np.log1p(np.abs(d_lin)))

            if grp_vals:
                t1_group_scores[grp] = np.mean(np.stack(grp_vals, axis=0), axis=0).astype(np.float32)
            else:
                t1_group_scores[grp] = np.zeros(N, dtype=np.float32)

        # ---- Tier 2: Enzyme-Constrained Small-Molecule Metabolite Flux Proxies ----
        t2_flux_delta: Dict[str, np.ndarray] = {}
        for axis, info in self.tier2_resolved.items():
            pos_idx = [self.g2i[g] for g in info["pos_used"]]
            neg_idx = [self.g2i[g] for g in info["neg_used"]]

            # Stoichiometric balance on enzyme expression changes ΔE = Xp - Xc
            # (rate-limiting co-factor / detoxification step change vs active pro-oxidant / uncoupling surge)
            if pos_idx:
                d_mat_pos = Xp[:, pos_idx] - Xc[:, pos_idx]
                if axis == "NO_Bioavailability":
                    # Shear-protective eNOS output is rate-limited by the most depleted shear factor (min of ΔKLF2, ΔKLF4)
                    d_pos = np.min(d_mat_pos, axis=1)
                elif axis == "ROS_AGE_Stress":
                    # Parallel pro-oxidant / RAGE / COX-2 ROS sources (upper-quartile active generator across EC/myeloid panel)
                    d_pos = np.percentile(d_mat_pos, 75, axis=1)
                else:
                    d_pos = d_mat_pos.mean(axis=1)
            else:
                d_pos = np.zeros(N, dtype=np.float64)

            if neg_idx:
                d_mat_neg = Xp[:, neg_idx] - Xc[:, neg_idx]
                if axis == "NO_Bioavailability":
                    # Dominant endothelial vasoconstrictor (ΔEDN1) or superoxide uncoupler (ΔCYBB)
                    d_neg = np.max(d_mat_neg, axis=1)
                elif axis == "ROS_AGE_Stress":
                    # Multi-step ROS/dicarbonyl clearance (GLO1 + SOD2 -> GPX1/PRDX1/TXN) is bottlenecked by
                    # rate-limiting depleted detoxification enzyme change (25th percentile of ΔE_detox)
                    d_neg = np.percentile(d_mat_neg, 25, axis=1)
                else:
                    d_neg = d_mat_neg.mean(axis=1)
            else:
                d_neg = np.zeros(N, dtype=np.float64)

            d_flux = np.where(nz_cell, d_pos - d_neg, 0.0)
            # Verify no NaN/Inf
            d_flux = np.nan_to_num(d_flux, nan=0.0, posinf=0.0, neginf=0.0)
            t2_flux_delta[axis] = d_flux.astype(np.float32)

        return {
            "tier1_delta_cp10k": t1_delta_cp10k,
            "tier1_delta_pct": t1_delta_pct,
            "tier1_group_scores": t1_group_scores,
            "tier2_flux_delta": t2_flux_delta,
        }
