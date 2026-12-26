"""Challenger GBDT models (LightGBM & XGBoost) and unified model evaluation/stability metrics."""

from credit.models.challengers import ChallengerModel, fit_lgbm_challenger, fit_xgb_challenger
from credit.models.metrics import (
    audit_bin_monotonicity,
    compute_categorical_psi,
    compute_classification_metrics,
    compute_score_psi,
    compute_subgroup_stability,
)

__all__ = [
    "ChallengerModel",
    "audit_bin_monotonicity",
    "compute_categorical_psi",
    "compute_classification_metrics",
    "compute_score_psi",
    "compute_subgroup_stability",
    "fit_lgbm_challenger",
    "fit_xgb_challenger",
]
