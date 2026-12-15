"""Modular Swing Quant Engine: Features, Triple-Barrier Labels, Models, Simulator & Reporting."""

from intelligence.swing.features import (
    SWING_FEATURE_COLUMNS,
    build_swing_feature_panel,
    cross_sectional_zscore_by_dt,
)
from intelligence.swing.labels import compute_triple_barrier_labels
from intelligence.swing.models import (
    LambdaRankCrossSectionalModel,
    MetaLabelGateModel,
    MonotonicSimpleGBDT,
    SimpleMomentumQualityBaseline,
)
from intelligence.swing.reporting import (
    compute_psi,
    compute_trade_attribution,
    run_cpcv_validation,
)
from intelligence.swing.simulator import compute_hrp_weights

__all__ = [
    "SWING_FEATURE_COLUMNS",
    "build_swing_feature_panel",
    "cross_sectional_zscore_by_dt",
    "compute_triple_barrier_labels",
    "SimpleMomentumQualityBaseline",
    "LambdaRankCrossSectionalModel",
    "MonotonicSimpleGBDT",
    "MetaLabelGateModel",
    "compute_hrp_weights",
    "run_cpcv_validation",
    "compute_psi",
    "compute_trade_attribution",
]
