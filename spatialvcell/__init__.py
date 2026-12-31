"""SpatialVCell: Virtual Tissue Reaction-Diffusion, Organotypic Barrier Tipping,
and Zero-Leakage Symbolic Disease Motif Discovery (KDD 2027 AI for Sciences Track).
"""
__version__ = "1.0.0"

from spatialvcell.spatial_sim import (
    CHANNELS_3,
    COMPARTMENTS_4,
    MOTIF_CATALOG,
    MOTIF_NAMES,
    NORMAL_GLUCOSE_MM,
    FoldNestedMotifAgent,
    audit_zero_handcrafted_gene_constants,
    compute_organotypic_barrier_stoichiometry,
    extract_symbolic_motifs,
    hba1c_to_eag_mM,
    hill_glucose_scale,
    hill_unit_scale,
    krogh_local_hypoxia,
)

__all__ = [
    "__version__",
    "NORMAL_GLUCOSE_MM",
    "COMPARTMENTS_4",
    "CHANNELS_3",
    "MOTIF_CATALOG",
    "MOTIF_NAMES",
    "FoldNestedMotifAgent",
    "extract_symbolic_motifs",
    "audit_zero_handcrafted_gene_constants",
    "compute_organotypic_barrier_stoichiometry",
    "hill_glucose_scale",
    "hill_unit_scale",
    "krogh_local_hypoxia",
    "hba1c_to_eag_mM",
]
