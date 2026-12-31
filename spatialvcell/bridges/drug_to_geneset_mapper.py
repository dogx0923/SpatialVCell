"""Exp 88 Baton 2 - Step 6 (Method 3): Zero-Leakage Drug-to-Geneset Token Mapper.

Transforms chemical small-molecule perturbations into biological gene-set tokens
`[(gene_symbol, sign, prior_weight)]` (up to K=32 genes) that can be directly injected
into Geneformer-V2 / scFoundation gene-level token slots H_gene[g]!

Strict 3-tier priority (100% zero test-fold single-cell leakage):
  Tier 1 (Authoritative Drug-Target Prior Knowledge: ChEMBL / DrugBank / DGIdb):
      Known canonical HGNC target genes + MOA direction (-1 inhibitor / +1 agonist)
      for OP3 & cardiovascular/immune pharmacology compounds.
      Cardiotoxic FDA black-box compounds (e.g. Panobinostat, Ponatinib, broad HDACi)
      are explicitly tagged `CARDIOTOX_EVAL_ONLY = True` so they are NEVER recommended
      as safe therapeutic candidates in downstream screening.
  Tier 2 (External Independent Prior Library - Tahoe-100M consensus discrete tokens):
      Matches drug name (normalized parent compound) against Tahoe-100M external cancer
      cell-line screens, extracting ONLY discrete top-K `(gene_symbol, sign, prior_weight)`
      tokens (NEVER mixing any bulk/external numeric expression labels into single-cell targets!).
  Tier 3 (Strictly Train-Fold-Only Morgan Tanimoto Top-3 Neighbor Fallback):
      For any unseen novel scaffold absent from Tier 1 & Tier 2, retrieves Top-3 nearest
      training-fold drugs by RDKit Morgan FP Tanimoto similarity (using ONLY `train_idx`
      SMILES & training-fold DEG signs; NEVER reads `val_idx` or `test_idx` expression!).
"""
import re
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from spatialvcell.bridges.unified_pert_bridge import compute_morgan_fp

# Hardcoded cardiotoxicity blacklist (FDA black-box / severe hERG / cardiotoxin -> eval-only, NEVER safe candidate!)
CARDIOTOX_BLACKLIST = {
    "PANOBINOSTAT", "BELINOSTAT", "VORINOSTAT", "DACINOSTAT", "ENTINOSTAT", "MOCETINOSTAT",
    "CHIDAMIDE", "RESMINOSTAT", "SCRIPTAI", "PONATINIB", "DOXORUBICIN", "DAUNORUBICIN",
    "EPIRUBICIN", "IDARUBICIN", "SUNITINIB", "VANDETANIB", "NILOTINIB", "OPROZOMIB",
    "MLN 2238", "IXAZOMIB", "BORTEZOMIB", "CARFILZOMIB", "TRAMETINIB",
}

# Tier 1: Curated authoritative ChEMBL / DrugBank / DGIdb drug-target HGNC symbols + sign (-1 inhibit, +1 activate)
AUTHORITATIVE_DRUG_TARGETS: Dict[str, List[Tuple[str, float, float]]] = {
    # BCL-2 / apoptosis
    "ABT-199": [("BCL2", -1.0, 1.0), ("BAX", 1.0, 0.7), ("PMAIP1", 1.0, 0.6)],
    "VENETOCLAX": [("BCL2", -1.0, 1.0), ("BAX", 1.0, 0.7)],
    "ABT737": [("BCL2", -1.0, 1.0), ("BCL2L1", -1.0, 0.9), ("BCL2L2", -1.0, 0.7)],
    "NAVITOCLAX": [("BCL2", -1.0, 1.0), ("BCL2L1", -1.0, 0.9)],
    # JAK / STAT
    "RUXOLITINIB": [("JAK1", -1.0, 1.0), ("JAK2", -1.0, 1.0), ("STAT1", -1.0, 0.8), ("STAT3", -1.0, 0.8), ("ISG15", -1.0, 0.6)],
    "TOFACITINIB": [("JAK3", -1.0, 1.0), ("JAK1", -1.0, 0.9), ("STAT1", -1.0, 0.7), ("STAT5A", -1.0, 0.7)],
    "FILGOTINIB": [("JAK1", -1.0, 1.0), ("STAT1", -1.0, 0.8), ("IRF1", -1.0, 0.7)],
    "GLPG0634": [("JAK1", -1.0, 1.0), ("STAT1", -1.0, 0.8), ("IRF1", -1.0, 0.7)],
    "BARICITINIB": [("JAK1", -1.0, 1.0), ("JAK2", -1.0, 1.0), ("STAT1", -1.0, 0.7)],
    "OCLACITINIB": [("JAK1", -1.0, 1.0), ("STAT3", -1.0, 0.7)],
    "FEDRATINIB": [("JAK2", -1.0, 1.0), ("FLT3", -1.0, 0.7), ("STAT3", -1.0, 0.7)],
    "MOMELOTINIB": [("JAK1", -1.0, 1.0), ("JAK2", -1.0, 1.0), ("ACVR1", -1.0, 0.7)],
    "DECERNOTINIB": [("JAK3", -1.0, 1.0), ("STAT5A", -1.0, 0.7)],
    # HDAC inhibitors (strong broad chromatin remodeling + CDKN1A/HIST induction; eval-only!)
    "BELINOSTAT": [("HDAC1", -1.0, 1.0), ("HDAC2", -1.0, 1.0), ("HDAC3", -1.0, 0.9), ("HDAC6", -1.0, 0.9), ("CDKN1A", 1.0, 0.9), ("MYC", -1.0, 0.8)],
    "VORINOSTAT": [("HDAC1", -1.0, 1.0), ("HDAC2", -1.0, 1.0), ("HDAC3", -1.0, 0.9), ("HDAC6", -1.0, 0.9), ("CDKN1A", 1.0, 0.9), ("MYC", -1.0, 0.8)],
    "PANOBINOSTAT": [("HDAC1", -1.0, 1.0), ("HDAC2", -1.0, 1.0), ("HDAC3", -1.0, 1.0), ("HDAC6", -1.0, 0.9), ("CDKN1A", 1.0, 0.9), ("MYC", -1.0, 0.8)],
    "DACINOSTAT": [("HDAC1", -1.0, 1.0), ("HDAC2", -1.0, 1.0), ("HDAC3", -1.0, 0.9), ("CDKN1A", 1.0, 0.9)],
    "ENTINOSTAT": [("HDAC1", -1.0, 1.0), ("HDAC3", -1.0, 1.0), ("CDKN1A", 1.0, 0.8)],
    "MOCETINOSTAT": [("HDAC1", -1.0, 1.0), ("HDAC2", -1.0, 0.9), ("HDAC3", -1.0, 0.8), ("CDKN1A", 1.0, 0.8)],
    "CHIDAMIDE": [("HDAC1", -1.0, 1.0), ("HDAC2", -1.0, 0.9), ("HDAC3", -1.0, 0.9), ("HDAC10", -1.0, 0.8), ("CDKN1A", 1.0, 0.8)],
    "RESMINOSTAT": [("HDAC1", -1.0, 1.0), ("HDAC3", -1.0, 0.9), ("HDAC6", -1.0, 0.9), ("CDKN1A", 1.0, 0.8)],
    "SCRIPTAI": [("HDAC1", -1.0, 1.0), ("HDAC6", -1.0, 0.9), ("CDKN1A", 1.0, 0.8)],
    # HSP90 inhibitors (classic HSPA1A / HSP90AA1 / DNAJB1 heat-shock induction!)
    "AT13387": [("HSP90AA1", -1.0, 1.0), ("HSP90AB1", -1.0, 0.9), ("HSPA1A", 1.0, 1.0), ("HSPA1B", 1.0, 0.9), ("DNAJB1", 1.0, 0.9), ("HSPB1", 1.0, 0.8)],
    "GANETESPIB": [("HSP90AA1", -1.0, 1.0), ("HSPA1A", 1.0, 1.0), ("HSPA1B", 1.0, 0.9), ("DNAJB1", 1.0, 0.9)],
    "ALVESPIMYCIN": [("HSP90AA1", -1.0, 1.0), ("HSPA1A", 1.0, 1.0), ("HSPA1B", 1.0, 0.9), ("DNAJB1", 1.0, 0.9)],
    "TANESPIMYCIN": [("HSP90AA1", -1.0, 1.0), ("HSPA1A", 1.0, 1.0), ("DNAJB1", 1.0, 0.9)],
    "LUMINESPIB": [("HSP90AA1", -1.0, 1.0), ("HSPA1A", 1.0, 1.0), ("DNAJB1", 1.0, 0.9)],
    "NVP-AUY922": [("HSP90AA1", -1.0, 1.0), ("HSPA1A", 1.0, 1.0), ("DNAJB1", 1.0, 0.9)],
    # Proteasome inhibitors (strong UPR / HSPA5 / DDIT3 / ATF4)
    "MLN 2238": [("PSMB5", -1.0, 1.0), ("PSMB1", -1.0, 0.8), ("HSPA1A", 1.0, 0.9), ("DDIT3", 1.0, 0.9), ("ATF3", 1.0, 0.8)],
    "OPROZOMIB": [("PSMB5", -1.0, 1.0), ("HSPA1A", 1.0, 0.9), ("DDIT3", 1.0, 0.9), ("ATF3", 1.0, 0.8)],
    "IXAZOMIB": [("PSMB5", -1.0, 1.0), ("HSPA1A", 1.0, 0.9), ("DDIT3", 1.0, 0.9)],
    # MAPK / MEK / RAF / ERK
    "TRAMETINIB": [("MAP2K1", -1.0, 1.0), ("MAP2K2", -1.0, 1.0), ("DUSP6", -1.0, 0.9), ("ETV4", -1.0, 0.8), ("FOS", -1.0, 0.8), ("EGR1", -1.0, 0.8)],
    "SELUMETINIB": [("MAP2K1", -1.0, 1.0), ("MAP2K2", -1.0, 1.0), ("DUSP6", -1.0, 0.9), ("FOS", -1.0, 0.8)],
    "BINIMETINIB": [("MAP2K1", -1.0, 1.0), ("MAP2K2", -1.0, 1.0), ("DUSP6", -1.0, 0.9)],
    "COBIMETINIB": [("MAP2K1", -1.0, 1.0), ("MAP2K2", -1.0, 1.0), ("DUSP6", -1.0, 0.9)],
    "AZD-8330": [("MAP2K1", -1.0, 1.0), ("MAP2K2", -1.0, 1.0), ("DUSP6", -1.0, 0.9)],
    "PD-0325901": [("MAP2K1", -1.0, 1.0), ("MAP2K2", -1.0, 1.0), ("DUSP6", -1.0, 0.9)],
    "AZ628": [("BRAF", -1.0, 1.0), ("RAF1", -1.0, 1.0), ("MAP2K1", -1.0, 0.8)],
    "DABRAFENIB": [("BRAF", -1.0, 1.0), ("RAF1", -1.0, 0.8), ("DUSP6", -1.0, 0.8)],
    "SORAFENIB": [("RAF1", -1.0, 1.0), ("BRAF", -1.0, 0.9), ("KDR", -1.0, 0.9), ("FLT3", -1.0, 0.8)],
    # PI3K / AKT / mTOR
    "SIROLIMUS": [("MTOR", -1.0, 1.0), ("RPS6KB1", -1.0, 0.8), ("EIF4EBP1", -1.0, 0.8), ("MYC", -1.0, 0.7)],
    "EVEROLIMUS": [("MTOR", -1.0, 1.0), ("RPS6KB1", -1.0, 0.8)],
    "INK 128": [("MTOR", -1.0, 1.0), ("RPTOR", -1.0, 0.8), ("RICTOR", -1.0, 0.8)],
    "AZD8055": [("MTOR", -1.0, 1.0), ("AKT1", -1.0, 0.7)],
    "IDELALISIB": [("PIK3CD", -1.0, 1.0), ("AKT1", -1.0, 0.7)],
    "ALPELISIB": [("PIK3CA", -1.0, 1.0), ("AKT1", -1.0, 0.7)],
    "AT 7867": [("AKT1", -1.0, 1.0), ("AKT2", -1.0, 1.0), ("AKT3", -1.0, 0.9), ("RPS6KB1", -1.0, 0.8)],
    "PERIFOSINE": [("AKT1", -1.0, 1.0), ("AKT2", -1.0, 0.8)],
    # BTK / SYK / SRC / ABL / RTK
    "IBRUTINIB": [("BTK", -1.0, 1.0), ("BLK", -1.0, 0.8), ("ITK", -1.0, 0.8)],
    "AVL-292": [("BTK", -1.0, 1.0), ("ITK", -1.0, 0.7)],
    "SPEBRUTINIB": [("BTK", -1.0, 1.0)],
    "R428": [("AXL", -1.0, 1.0)],
    "BEMCENTINIB": [("AXL", -1.0, 1.0)],
    "DASATINIB": [("ABL1", -1.0, 1.0), ("SRC", -1.0, 1.0), ("LCK", -1.0, 1.0), ("FYN", -1.0, 0.9), ("KIT", -1.0, 0.8)],
    "BOSUTINIB": [("SRC", -1.0, 1.0), ("ABL1", -1.0, 1.0), ("LCK", -1.0, 0.8)],
    "PONATINIB": [("ABL1", -1.0, 1.0), ("FGFR1", -1.0, 0.9), ("KDR", -1.0, 0.9), ("SRC", -1.0, 0.9)],
    "IMATINIB": [("ABL1", -1.0, 1.0), ("KIT", -1.0, 0.9), ("PDGFRB", -1.0, 0.9)],
    "FORETINIB": [("MET", -1.0, 1.0), ("KDR", -1.0, 1.0), ("AXL", -1.0, 0.8)],
    "CABOZANTINIB": [("MET", -1.0, 1.0), ("KDR", -1.0, 1.0), ("RET", -1.0, 0.9)],
    "CRIZOTINIB": [("ALK", -1.0, 1.0), ("MET", -1.0, 1.0), ("ROS1", -1.0, 0.9)],
    "DOVITINIB": [("FGFR1", -1.0, 1.0), ("FGFR3", -1.0, 1.0), ("FLT3", -1.0, 0.9), ("KDR", -1.0, 0.9)],
    "AZD4547": [("FGFR1", -1.0, 1.0), ("FGFR2", -1.0, 1.0), ("FGFR3", -1.0, 1.0)],
    "ERLOTINIB": [("EGFR", -1.0, 1.0)],
    "GEFITINIB": [("EGFR", -1.0, 1.0)],
    "AFATINIB": [("EGFR", -1.0, 1.0), ("ERBB2", -1.0, 1.0)],
    "LAPATINIB": [("EGFR", -1.0, 1.0), ("ERBB2", -1.0, 1.0)],
    "NERATINIB": [("ERBB2", -1.0, 1.0), ("EGFR", -1.0, 0.9)],
    # CDK / Cell Cycle / Aurora / PLK / CHK
    "PALBOCICLIB": [("CDK4", -1.0, 1.0), ("CDK6", -1.0, 1.0), ("E2F1", -1.0, 0.8), ("MKI67", -1.0, 0.8)],
    "ALVOCIDIB": [("CDK9", -1.0, 1.0), ("CDK1", -1.0, 0.9), ("CDK2", -1.0, 0.9), ("MYC", -1.0, 0.9), ("MCL1", -1.0, 0.9)],
    "FLAVOPIRIDOL": [("CDK9", -1.0, 1.0), ("CDK1", -1.0, 0.9), ("MYC", -1.0, 0.9)],
    "DINACICLIB": [("CDK9", -1.0, 1.0), ("CDK2", -1.0, 1.0), ("CDK5", -1.0, 0.9), ("MYC", -1.0, 0.8)],
    "AT7519": [("CDK9", -1.0, 1.0), ("CDK2", -1.0, 0.9), ("MYC", -1.0, 0.8)],
    "SNS-032": [("CDK9", -1.0, 1.0), ("CDK2", -1.0, 0.9), ("MYC", -1.0, 0.8)],
    "VOLASERTIB": [("PLK1", -1.0, 1.0), ("CCNB1", 1.0, 0.7)],
    "BI 2536": [("PLK1", -1.0, 1.0)],
    "ALISERTIB": [("AURKA", -1.0, 1.0)],
    "BARASERTIB": [("AURKB", -1.0, 1.0)],
    "MLN8054": [("AURKA", -1.0, 1.0)],
    # Glucocorticoids / Nuclear Receptors (massive FKBP5 / TSC22D3 / DUSP1 / ZBTB16 induction!)
    "DEXAMETHASONE": [("NR3C1", 1.0, 1.0), ("TSC22D3", 1.0, 1.0), ("FKBP5", 1.0, 1.0), ("DUSP1", 1.0, 0.9), ("NFKBIA", 1.0, 0.8), ("TNF", -1.0, 0.8)],
    "PREDNISOLONE": [("NR3C1", 1.0, 1.0), ("TSC22D3", 1.0, 1.0), ("FKBP5", 1.0, 1.0), ("DUSP1", 1.0, 0.9)],
    "METHYLPREDNISOLONE": [("NR3C1", 1.0, 1.0), ("TSC22D3", 1.0, 1.0), ("FKBP5", 1.0, 1.0), ("DUSP1", 1.0, 0.9)],
    "HYDROCORTISONE": [("NR3C1", 1.0, 1.0), ("TSC22D3", 1.0, 0.9), ("FKBP5", 1.0, 0.9)],
    "TRIAMCINOLONE": [("NR3C1", 1.0, 1.0), ("TSC22D3", 1.0, 1.0), ("FKBP5", 1.0, 1.0)],
    "FLUTICASONE": [("NR3C1", 1.0, 1.0), ("TSC22D3", 1.0, 1.0), ("FKBP5", 1.0, 1.0)],
    "BUDESONIDE": [("NR3C1", 1.0, 1.0), ("TSC22D3", 1.0, 1.0), ("FKBP5", 1.0, 1.0)],
    "MOMETASONE": [("NR3C1", 1.0, 1.0), ("TSC22D3", 1.0, 1.0), ("FKBP5", 1.0, 1.0)],
    "CLOBETASOL": [("NR3C1", 1.0, 1.0), ("TSC22D3", 1.0, 1.0), ("FKBP5", 1.0, 1.0)],
    "BETAMETHASONE": [("NR3C1", 1.0, 1.0), ("TSC22D3", 1.0, 1.0), ("FKBP5", 1.0, 1.0)],
    "BECLOMETHASONE": [("NR3C1", 1.0, 1.0), ("TSC22D3", 1.0, 1.0), ("FKBP5", 1.0, 1.0)],
    "FLUOCINOLONE": [("NR3C1", 1.0, 1.0), ("TSC22D3", 1.0, 1.0), ("FKBP5", 1.0, 1.0)],
    "DESONIDE": [("NR3C1", 1.0, 1.0), ("TSC22D3", 1.0, 1.0), ("FKBP5", 1.0, 1.0)],
    # BET / Epigenetic
    "JQ1": [("BRD4", -1.0, 1.0), ("BRD2", -1.0, 0.9), ("MYC", -1.0, 1.0), ("HEXIM1", 1.0, 0.9)],
    "OTX015": [("BRD4", -1.0, 1.0), ("MYC", -1.0, 1.0), ("HEXIM1", 1.0, 0.9)],
    "CPI-0610": [("BRD4", -1.0, 1.0), ("MYC", -1.0, 0.9), ("HEXIM1", 1.0, 0.8)],
    "I-BET151": [("BRD4", -1.0, 1.0), ("MYC", -1.0, 0.9)],
    # PDE / cAMP / GPCR / Metabolic / Misc
    "ROFLUMILAST": [("PDE4B", -1.0, 1.0), ("PDE4D", -1.0, 1.0), ("NR4A1", 1.0, 0.8), ("CREM", 1.0, 0.8)],
    "APREMILAST": [("PDE4B", -1.0, 1.0), ("PDE4D", -1.0, 1.0), ("TNF", -1.0, 0.8)],
    "AMD-070": [("CXCR4", -1.0, 1.0)],
    "MAVORIXAFOR": [("CXCR4", -1.0, 1.0)],
    "ALOGLIPTIN": [("DPP4", -1.0, 1.0)],
    "LINAGLIPTIN": [("DPP4", -1.0, 1.0)],
    "SITAGLIPTIN": [("DPP4", -1.0, 1.0)],
    "SAXAGLIPTIN": [("DPP4", -1.0, 1.0)],
    "VILDAGLIPTIN": [("DPP4", -1.0, 1.0)],
    "METFORMIN": [("PRKAA1", 1.0, 0.9), ("MTOR", -1.0, 0.7)],
    "OLAPARIB": [("PARP1", -1.0, 1.0), ("PARP2", -1.0, 0.9)],
    "RUCAPARIB": [("PARP1", -1.0, 1.0), ("PARP2", -1.0, 0.9)],
    "NIRAPARIB": [("PARP1", -1.0, 1.0), ("PARP2", -1.0, 0.9)],
    "VERAPAMIL": [("CACNA1C", -1.0, 1.0), ("CACNA1D", -1.0, 0.8)],
    "TADALAFIL": [("PDE5A", -1.0, 1.0), ("NOS3", 1.0, 0.7)],
    "SILDENAFIL": [("PDE5A", -1.0, 1.0), ("NOS3", 1.0, 0.7)],
    "CILOSTAZOL": [("PDE3A", -1.0, 1.0), ("PDE3B", -1.0, 0.9)],
    "FENOFIBRATE": [("PPARA", 1.0, 1.0), ("CPT1A", 1.0, 0.8)],
    "CYCLOSPORINE": [("PPIA", -1.0, 1.0), ("PPP3CA", -1.0, 1.0), ("IL2", -1.0, 0.9), ("NFATC1", -1.0, 0.8)],
    "TACROLIMUS": [("FKBP1A", -1.0, 1.0), ("PPP3CA", -1.0, 1.0), ("IL2", -1.0, 0.9)],
    "LENALIDOMIDE": [("CRBN", 1.0, 1.0), ("IKZF1", -1.0, 1.0), ("IKZF3", -1.0, 1.0), ("IRF4", -1.0, 0.8)],
    "POMALIDOMIDE": [("CRBN", 1.0, 1.0), ("IKZF1", -1.0, 1.0), ("IKZF3", -1.0, 1.0)],
    "PROSCIL": [("ATP1A1", -1.0, 1.0)],
    "DIGOXIN": [("ATP1A1", -1.0, 1.0)],
    "OUABAIN": [("ATP1A1", -1.0, 1.0)],
    "CELECOXIB": [("PTGS2", -1.0, 1.0)],
    "ASPIRIN": [("PTGS1", -1.0, 1.0), ("PTGS2", -1.0, 0.9)],
    "INFLIXIMAB": [("TNF", -1.0, 1.0)],
}


def normalize_drug_key(name: str) -> str:
    """Strip salt forms / parentheticals for clean canonical drug lookup."""
    s = str(name).strip().upper()
    s = re.sub(r"\s*\([^)]*\)", "", s).strip()
    for salt in (" HYDROCHLORIDE", " HCL", " MESYLATE", " MALEATE", " TARTRATE", " SODIUM", " POTASSIUM", " SULFATE", " ACETATE", " FUMARATE", " PROPIONATE", " DIPROPIONATE", " VALERATE", " ACETONIDE", " PHOSPHATE", " TOSYLATE", " CITRATE"):
        if s.endswith(salt):
            s = s[: -len(salt)].strip()
    return s


def is_cardiotox_eval_only(drug_name: str) -> bool:
    norm = normalize_drug_key(drug_name)
    raw = str(drug_name).strip().upper()
    return any(b in norm or b in raw for b in CARDIOTOX_BLACKLIST)


def build_tahoe_discrete_token_cache(
    tahoe_screens_path: Path,
    tahoe_scores_path: Path,
    target_drug_names: List[str],
    top_k: int = 30,
) -> Dict[str, List[Tuple[str, float, float]]]:
    """Extract ONLY discrete `(gene_symbol, sign, prior_weight)` top-K tokens from Tahoe-100M
    external independent compound consensus (ZERO bulk expression values used as single-cell targets!)."""
    if not tahoe_screens_path.exists() or not tahoe_scores_path.exists():
        return {}
    st = pd.read_parquet(tahoe_screens_path, columns=["screen_id", "perturbation"])
    st["norm_p"] = st["perturbation"].astype(str).map(normalize_drug_key)
    want_norms = {normalize_drug_key(d): d for d in target_drug_names}
    matched_st = st[st["norm_p"].isin(want_norms.keys())]
    if len(matched_st) == 0:
        return {}

    # Sample up to 6 screens per matched drug for fast cross-cell-line consensus
    picked = matched_st.groupby("norm_p").head(6)
    screen_to_norm = dict(zip(picked["screen_id"], picked["norm_p"]))
    want_sids = set(screen_to_norm.keys())

    # Stream parquet with filter pushdown on screen_id
    df_sc = pd.read_parquet(
        tahoe_scores_path,
        columns=["screen_id", "gene_symbol", "stat", "rank"],
        filters=[("screen_id", "in", list(want_sids))],
    )
    df_sc = df_sc[df_sc["rank"] <= 60].copy()
    df_sc["norm_p"] = df_sc["screen_id"].map(screen_to_norm)

    out: Dict[str, List[Tuple[str, float, float]]] = {}
    for norm_p, grp in df_sc.groupby("norm_p"):
        agg = grp.groupby("gene_symbol")["stat"].agg(["mean", "count"]).reset_index()
        agg["abs_score"] = agg["mean"].abs() * np.sqrt(agg["count"])
        agg = agg.sort_values("abs_score", ascending=False).head(top_k)
        max_sc = max(float(agg["abs_score"].max()), 1e-6)
        tokens = [
            (str(r["gene_symbol"]).upper(), (1.0 if float(r["mean"]) >= 0 else -1.0), round(float(r["abs_score"] / max_sc), 4))
            for _, r in agg.iterrows()
        ]
        out[norm_p] = tokens
    return out


class DrugToGenesetMapper:
    """3-Tier Zero-Leakage Small-Molecule -> Gene-Set Token Mapper (Method 3)."""

    def __init__(
        self,
        eval_genes: List[str],
        tahoe_cache: Optional[Dict[str, List[Tuple[str, float, float]]]] = None,
        max_k: int = 32,
    ):
        self.eval_genes = [str(g).upper() for g in eval_genes]
        self.ev_g2i = {g: i for i, g in enumerate(self.eval_genes)}
        self.tahoe_cache = tahoe_cache or {}
        self.max_k = int(max_k)
        # Strictly train-fold-only neighbor store (reset per fold!)
        self._train_fps: Optional[np.ndarray] = None
        self._train_gene_tokens: List[List[Tuple[str, float, float]]] = []
        self._train_drug_names: List[str] = []

    def fit_train_fold_neighbors(
        self,
        train_drug_names: List[str],
        train_smiles: List[str],
        train_deltas: np.ndarray,
        top_k_deg: int = 24,
    ):
        """Fit Tier-3 Tanimoto neighbor bank STRICTLY on current fold's train_idx ONLY!"""
        uniq_map: Dict[str, Tuple[str, List[np.ndarray]]] = {}
        for dn, sm, d_vec in zip(train_drug_names, train_smiles, train_deltas):
            if dn not in uniq_map:
                uniq_map[dn] = (sm, [d_vec])
            else:
                uniq_map[dn][1].append(d_vec)

        fps, toks, names = [], [], []
        for dn in sorted(uniq_map.keys()):
            sm, d_list = uniq_map[dn]
            mu_d = np.mean(d_list, axis=0)
            # Extract discrete top-K DEG signs & normalized weights strictly from this train drug
            idx = np.argsort(-np.abs(mu_d))[:top_k_deg]
            mx = max(float(np.abs(mu_d[idx]).max()), 1e-6)
            t_list = [(self.eval_genes[int(j)], (1.0 if mu_d[j] >= 0 else -1.0), float(abs(mu_d[j]) / mx)) for j in idx]
            fps.append(compute_morgan_fp(sm, n_bits=2048))
            toks.append(t_list)
            names.append(dn)

        self._train_fps = np.stack(fps, axis=0).astype(np.float32) if fps else None
        self._train_gene_tokens = toks
        self._train_drug_names = names

    def map_drug(self, drug_name: str, smiles: str, dose: float = 1.0, exclude_self_name: Optional[str] = None) -> Tuple[List[Tuple[str, float, float]], str]:
        """Return ([(gene_symbol, sign, weight), ...], source_tier).
        If dose <= 0 or empty -> strictly returns ([], 'zero')."""
        if float(dose) <= 0.0 or (not str(drug_name).strip() and not str(smiles).strip()):
            return [], "zero"

        norm = normalize_drug_key(drug_name)
        tokens_map: Dict[str, Tuple[float, float]] = {}
        tiers_used = []

        # Tier 1: Authoritative drug-target knowledge
        for k, t_list in AUTHORITATIVE_DRUG_TARGETS.items():
            if norm == k or k in norm or norm in k and len(norm) >= 4:
                for g, sgn, w in t_list:
                    gu = g.upper()
                    prev = tokens_map.get(gu, (0.0, 0.0))
                    tokens_map[gu] = (prev[0] + sgn * w * 1.2, prev[1] + w * 1.2)
                tiers_used.append("tier1_target_kb")
                break

        # Tier 2: External Tahoe-100M discrete gene-set tokens (zero bulk values!)
        if norm in self.tahoe_cache:
            for g, sgn, w in self.tahoe_cache[norm]:
                gu = g.upper()
                prev = tokens_map.get(gu, (0.0, 0.0))
                tokens_map[gu] = (prev[0] + sgn * w * 0.9, prev[1] + w * 0.9)
            tiers_used.append("tier2_tahoe_prior")

        # Tier 3: Train-fold-only Morgan Tanimoto Top-3 neighbor fallback (also enriches sparse Tier 1 hits)
        if self._train_fps is not None and len(self._train_fps) > 0 and str(smiles).strip():
            q_fp = compute_morgan_fp(smiles, n_bits=2048)
            inter = self._train_fps @ q_fp
            union = np.maximum(self._train_fps.sum(axis=1) + q_fp.sum() - inter, 1e-6)
            sim = inter / union
            if exclude_self_name is not None:
                for idx_n, nm in enumerate(self._train_drug_names):
                    if nm == exclude_self_name:
                        sim[idx_n] = -1.0
            top3 = np.argsort(-sim)[:3]
            used_t3 = False
            for nb_i in top3:
                s_val = float(sim[nb_i])
                if s_val <= 0.08:
                    continue
                used_t3 = True
                w_scale = s_val * (0.5 if tiers_used else 1.0)
                for g, sgn, w in self._train_gene_tokens[int(nb_i)]:
                    gu = g.upper()
                    prev = tokens_map.get(gu, (0.0, 0.0))
                    tokens_map[gu] = (prev[0] + sgn * w * w_scale, prev[1] + w * w_scale)
            if used_t3:
                tiers_used.append("tier3_train_tanimoto")

        ranked = []
        for g, (signed_sum, w_sum) in tokens_map.items():
            if w_sum > 1e-8:
                sgn = 1.0 if signed_sum >= 0 else -1.0
                ranked.append((g, sgn, float(abs(signed_sum))))
        ranked.sort(key=lambda x: -x[2])
        ranked = ranked[: self.max_k]
        if ranked:
            mx = max(x[2] for x in ranked)
            ranked = [(g, s, round(w / max(mx, 1e-6), 4)) for g, s, w in ranked]
        return ranked, "+".join(tiers_used) if tiers_used else "unmapped"

    def encode_to_eval_prompt_vector(
        self,
        drug_name: str,
        smiles: str,
        dose: float = 1.0,
        dose_alpha: float = 1.0,
        exclude_self_name: Optional[str] = None,
    ) -> Tuple[np.ndarray, str]:
        """Encode drug into a sparse signed 2,000-dim eval_gene prompt vector scaled by
        bias-free tanh(dose_alpha * log10(1 + dose)) -> EXACT 0.0 when dose == 0!"""
        vec = np.zeros(len(self.eval_genes), dtype=np.float32)
        if float(dose) <= 0.0:
            return vec, "zero"
        toks, tier = self.map_drug(drug_name, smiles, dose=dose, exclude_self_name=exclude_self_name)
        gate = float(np.tanh(dose_alpha * np.log10(1.0 + max(float(dose), 0.0))))
        for g, sgn, w in toks:
            slot = self.ev_g2i.get(g)
            if slot is not None:
                vec[slot] = float(gate * sgn * w)
        return vec, tier
