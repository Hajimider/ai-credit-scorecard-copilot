"""Iterative Variance Inflation Factor (VIF) multicollinearity screening on WOE matrix."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class VifResult:
    kept_features: list[str]
    final_vifs: dict[str, float]
    dropped_log: list[dict[str, Any]]


def compute_vif_dict(X_woe: pd.DataFrame) -> dict[str, float]:
    """Compute exact VIF_j = 1 / (1 - R_j^2) for every column via correlation-matrix inverse / QR reduction."""
    cols = list(X_woe.columns)
    p = len(cols)
    if p == 0:
        return {}
    if p == 1:
        std0 = float(X_woe.iloc[:, 0].std())
        return {cols[0]: float("inf") if std0 < 1e-12 else 1.0}

    mat = X_woe.to_numpy(dtype=np.float64)
    centered = mat - mat.mean(axis=0, keepdims=True)
    norms = np.linalg.norm(centered, axis=0)
    vifs: dict[str, float] = {}

    valid_idx = [j for j in range(p) if norms[j] >= 1e-12]
    for j in range(p):
        if norms[j] < 1e-12:
            vifs[cols[j]] = float("inf")

    m = len(valid_idx)
    if m == 0:
        return vifs
    if m == 1:
        vifs[cols[valid_idx[0]]] = 1.0
        return vifs

    # Unit-norm centered columns -> Gram matrix R = Z^T Z is the exact correlation matrix
    Z = centered[:, valid_idx] / norms[valid_idx]
    corr = Z.T @ Z

    # Fast exact path when correlation matrix is well-conditioned: diag(R^{-1}) == 1 / (1 - R_j^2)
    try:
        cond = float(np.linalg.cond(corr))
    except np.linalg.LinAlgError:
        cond = float("inf")

    if np.isfinite(cond) and cond < 1e9:
        inv_diag = np.diag(np.linalg.inv(corr))
        for local_i, orig_j in enumerate(valid_idx):
            val = float(inv_diag[local_i])
            vifs[cols[orig_j]] = float("inf") if (not np.isfinite(val) or val < 0.0) else max(1.0, val)
        return vifs

    # Exact fallback for singular/near-singular matrices via thin QR factor R_qr (shape m x m)
    # Since ||Z_other @ c - z_i||_2 == ||R_qr[:, other] @ c - R_qr[:, i]||_2 and ||z_i||_2^2 == 1
    _, r_qr = np.linalg.qr(Z, mode="reduced")
    for local_i, orig_j in enumerate(valid_idx):
        y_i = r_qr[:, local_i]
        other = [k for k in range(m) if k != local_i]
        X_other = r_qr[:, other]
        coef, *_ = np.linalg.lstsq(X_other, y_i, rcond=None)
        resid = y_i - X_other @ coef
        sse = float(np.dot(resid, resid))
        r2 = max(0.0, min(1.0, 1.0 - sse))
        vifs[cols[orig_j]] = float("inf") if r2 >= 1.0 - 1e-12 else float(1.0 / (1.0 - r2))

    return vifs


def screen_vif(
    X_woe: pd.DataFrame,
    iv_map: dict[str, float],
    max_vif: float = 5.0,
) -> VifResult:
    """Iteratively remove constant features and highest-VIF features (> max_vif).

    Tie-breaking rule (architecture_spec.md Section 5):
    - Drop constant columns immediately.
    - When max VIF > max_vif, drop largest VIF; ties within 1e-9 drop lower IV first, then feature name ascending.
    """
    remaining = list(X_woe.columns)
    dropped_log: list[dict[str, Any]] = []

    # 1. Remove constant columns immediately
    non_const: list[str] = []
    for col in remaining:
        if float(X_woe[col].std()) < 1e-12:
            dropped_log.append(
                {
                    "feature": col,
                    "reason": "constant_woe",
                    "vif": None,
                    "iv": round(float(iv_map.get(col, 0.0)), 6),
                }
            )
        else:
            non_const.append(col)
    remaining = non_const

    # 2. Iterative VIF elimination
    while len(remaining) > 1:
        vifs = compute_vif_dict(X_woe[remaining])
        max_val = max(vifs.values())
        if max_val <= max_vif:
            return VifResult(
                kept_features=remaining,
                final_vifs={k: round(v, 6) for k, v in vifs.items()},
                dropped_log=dropped_log,
            )

        # Find all tied at max_val (handle inf cleanly)
        if np.isinf(max_val):
            candidates = [f for f, v in vifs.items() if np.isinf(v)]
        else:
            candidates = [f for f, v in vifs.items() if abs(v - max_val) <= 1e-9]

        # Tie-break: lowest IV first, then feature name ascending
        candidates.sort(key=lambda f: (float(iv_map.get(f, 0.0)), f))
        to_drop = candidates[0]
        dropped_log.append(
            {
                "feature": to_drop,
                "reason": "vif_exceeded",
                "vif": None if np.isinf(vifs[to_drop]) else round(float(vifs[to_drop]), 6),
                "iv": round(float(iv_map.get(to_drop, 0.0)), 6),
            }
        )
        remaining.remove(to_drop)

    final_vifs = {remaining[0]: 1.0} if remaining else {}
    return VifResult(kept_features=remaining, final_vifs=final_vifs, dropped_log=dropped_log)
