"""Unified credit risk evaluation metrics: KS, ROC-AUC, PR-AUC, Gini, Brier, Monotonicity, PSI, Subgroup Stability."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score, roc_curve

from credit.scorecard.model import CreditScorecard


def compute_ks(y_true: np.ndarray, y_prob: np.ndarray) -> float | None:
    """KS = max|TPR - FPR| with bad (TARGET=1) as positive class and tied scores moved together."""
    y = np.asarray(y_true, dtype=np.int64)
    if len(y) == 0 or len(np.unique(y)) < 2:
        return None
    fpr, tpr, _ = roc_curve(y, np.asarray(y_prob, dtype=np.float64), pos_label=1, drop_intermediate=False)
    return float(np.max(np.abs(tpr - fpr)))


def compute_calibration_bins(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> list[dict[str, Any]]:
    y = np.asarray(y_true, dtype=np.int64)
    p = np.asarray(y_prob, dtype=np.float64)
    if len(y) == 0:
        return []
    edges = np.unique(np.quantile(p, np.linspace(0.0, 1.0, n_bins + 1)))
    if len(edges) < 2:
        return [
            {
                "bin": 0,
                "count": int(len(y)),
                "mean_pred_pd": round(float(p.mean()), 6),
                "observed_bad_rate": round(float(y.mean()), 6),
                "abs_calibration_error": round(abs(float(p.mean()) - float(y.mean())), 6),
            }
        ]
    inner = edges[1:-1]
    idx = np.searchsorted(inner, p, side="right")
    rows: list[dict[str, Any]] = []
    for b in range(len(inner) + 1):
        mask = idx == b
        cnt = int(mask.sum())
        if cnt == 0:
            continue
        mp = float(p[mask].mean())
        ob = float(y[mask].mean())
        rows.append(
            {
                "bin": b,
                "count": cnt,
                "mean_pred_pd": round(mp, 6),
                "observed_bad_rate": round(ob, 6),
                "abs_calibration_error": round(abs(mp - ob), 6),
            }
        )
    return rows


def compute_classification_metrics(y_true: np.ndarray, y_prob: np.ndarray) -> dict[str, Any]:
    """Compute KS, ROC-AUC, PR-AUC, Gini, Brier, and calibration table with null+reason for degenerate groups."""
    y = np.asarray(y_true, dtype=np.int64)
    p = np.asarray(y_prob, dtype=np.float64)
    n = int(len(y))
    if n == 0:
        return {
            "n": 0,
            "bads": 0,
            "bad_rate": None,
            "ks": None,
            "roc_auc": None,
            "gini": None,
            "pr_auc": None,
            "brier": None,
            "reason": "empty_sample",
            "calibration_bins": [],
        }

    bads = int(y.sum())
    bad_rate = float(bads / n)
    brier = float(brier_score_loss(y, np.clip(p, 0.0, 1.0)))
    if bads == 0 or bads == n:
        return {
            "n": n,
            "bads": bads,
            "bad_rate": round(bad_rate, 6),
            "ks": None,
            "roc_auc": None,
            "gini": None,
            "pr_auc": None,
            "brier": round(brier, 6),
            "reason": "single_class_group",
            "calibration_bins": compute_calibration_bins(y, p),
        }

    auc = float(roc_auc_score(y, p))
    ks = compute_ks(y, p)
    pr_auc = float(average_precision_score(y, p))
    gini = 2.0 * auc - 1.0
    return {
        "n": n,
        "bads": bads,
        "bad_rate": round(bad_rate, 6),
        "ks": round(ks, 6) if ks is not None else None,
        "roc_auc": round(auc, 6),
        "gini": round(gini, 6),
        "pr_auc": round(pr_auc, 6),
        "brier": round(brier, 6),
        "reason": None,
        "calibration_bins": compute_calibration_bins(y, p),
    }


def _psi_status(psi_val: float) -> str:
    if psi_val >= 0.25:
        return "review_required"
    if psi_val >= 0.10:
        return "warning"
    return "ok"


def compute_categorical_psi(
    train_bins: np.ndarray,
    comp_bins: np.ndarray,
    bin_order: list[str],
) -> dict[str, Any]:
    """Compute smoothed PSI over frozen bin labels (add 0.5 per bin then normalize)."""
    n_tr = len(train_bins)
    n_co = len(comp_bins)
    if n_tr == 0 or n_co == 0:
        return {"psi": None, "status": "unavailable", "reason": "empty_sample", "bins": []}

    labels = list(bin_order)
    extra = sorted((set(train_bins.tolist()) | set(comp_bins.tolist())) - set(labels))
    labels.extend(extra)
    k = len(labels)
    if k == 0:
        return {"psi": None, "status": "unavailable", "reason": "no_bins", "bins": []}

    tr_counts = pd.Series(train_bins).value_counts().to_dict()
    co_counts = pd.Series(comp_bins).value_counts().to_dict()

    denom_tr = n_tr + 0.5 * k
    denom_co = n_co + 0.5 * k
    total_psi = 0.0
    bin_rows: list[dict[str, Any]] = []
    for lbl in labels:
        c_tr = int(tr_counts.get(lbl, 0))
        c_co = int(co_counts.get(lbl, 0))
        p_i = (c_tr + 0.5) / denom_tr
        q_i = (c_co + 0.5) / denom_co
        contrib = (q_i - p_i) * math.log(q_i / p_i)
        total_psi += contrib
        bin_rows.append(
            {
                "bin_id": str(lbl),
                "train_count": c_tr,
                "comp_count": c_co,
                "p_train": round(p_i, 6),
                "q_comp": round(q_i, 6),
                "psi_contribution": round(contrib, 6),
            }
        )

    # Guard floating-point -0.0
    total_psi = max(0.0, float(total_psi))
    return {
        "psi": round(total_psi, 6),
        "status": _psi_status(total_psi),
        "reason": None,
        "bins": bin_rows,
    }


def compute_score_psi(
    train_scores: np.ndarray,
    comp_scores: np.ndarray,
    n_deciles: int = 10,
) -> dict[str, Any]:
    """Compute score PSI using training decile cutpoints (merged duplicates, missing bin separate)."""
    tr = np.asarray(train_scores, dtype=np.float64)
    co = np.asarray(comp_scores, dtype=np.float64)
    if len(tr) == 0 or len(co) == 0:
        return {"psi": None, "status": "unavailable", "reason": "empty_sample", "bins": []}

    tr_valid = tr[np.isfinite(tr)]
    if len(tr_valid) == 0:
        return {"psi": None, "status": "unavailable", "reason": "all_missing_train", "bins": []}

    edges = np.unique(np.quantile(tr_valid, np.linspace(0.0, 1.0, n_deciles + 1)))
    inner_cuts = edges[1:-1] if len(edges) > 2 else np.array([], dtype=np.float64)
    n_ord = len(inner_cuts) + 1

    def _assign(arr: np.ndarray) -> np.ndarray:
        out = np.empty(len(arr), dtype=object)
        miss = ~np.isfinite(arr)
        if (~miss).any():
            idx = np.searchsorted(inner_cuts, arr[~miss], side="right")
            out[~miss] = [f"D{i}" for i in idx]
        if miss.any():
            out[miss] = "MISSING"
        return out

    tr_b = _assign(tr)
    co_b = _assign(co)
    bin_order = [f"D{i}" for i in range(n_ord)]
    if (~np.isfinite(tr)).any() or (~np.isfinite(co)).any():
        bin_order.append("MISSING")

    res = compute_categorical_psi(tr_b, co_b, bin_order)
    res["cutpoints"] = [round(float(c), 6) for c in inner_cuts]
    return res


def audit_bin_monotonicity(
    scorecard: CreditScorecard,
    splits_X: dict[str, pd.DataFrame],
    splits_y: dict[str, np.ndarray],
) -> list[dict[str, Any]]:
    """Audit per-feature ordinary bin monotonicity across train / val / oot_proxy_test."""
    reports: list[dict[str, Any]] = []
    for feat in scorecard.features:
        fb = scorecard.binner.feature_binnings[feat]
        ord_ids = [b.bin_id for b in fb.ordinary_bins()]
        direction = fb.direction or "non_decreasing"
        per_split: dict[str, Any] = {}

        for sname, X_df in splits_X.items():
            y = np.asarray(splits_y[sname], dtype=np.int64)
            assigned = scorecard.binner.assign_bin_ids(fb, X_df[feat])
            bin_stats: list[dict[str, Any]] = []
            rates: list[float] = []
            for bid in ord_ids:
                mask = assigned == bid
                cnt = int(mask.sum())
                bads = int(y[mask].sum()) if cnt > 0 else 0
                br = float(bads / cnt) if cnt > 0 else None
                bin_stats.append(
                    {
                        "bin_id": bid,
                        "count": cnt,
                        "bads": bads,
                        "bad_rate": round(br, 6) if br is not None else None,
                    }
                )
                if br is not None:
                    rates.append(br)

            reversals = 0
            max_rev = 0.0
            for i in range(1, len(rates)):
                if direction == "non_decreasing" and rates[i] < rates[i - 1] - 1e-12:
                    reversals += 1
                    max_rev = max(max_rev, rates[i - 1] - rates[i])
                elif direction == "non_increasing" and rates[i] > rates[i - 1] + 1e-12:
                    reversals += 1
                    max_rev = max(max_rev, rates[i] - rates[i - 1])

            per_split[sname] = {
                "reversal_count": reversals,
                "max_reversal_magnitude": round(max_rev, 6),
                "ordinary_bins": bin_stats,
            }

        reports.append(
            {
                "feature": feat,
                "direction": direction,
                "splits": per_split,
            }
        )
    return reports


def assign_income_quartiles(
    train_income: pd.Series,
    target_income: pd.Series,
) -> tuple[np.ndarray, list[float]]:
    """Assign income quartile labels using strictly training cutpoints (missing kept separate)."""
    tr_vals = train_income.dropna().to_numpy(dtype=np.float64)
    q_cuts = np.unique(np.quantile(tr_vals, [0.25, 0.50, 0.75])) if len(tr_vals) >= 4 else np.array([], dtype=np.float64)
    arr = target_income.to_numpy(dtype=np.float64)
    out = np.full(len(arr), "MISSING", dtype=object)
    valid = np.isfinite(arr)
    if valid.any():
        idx = np.searchsorted(q_cuts, arr[valid], side="right")
        out[valid] = [f"Q{i + 1}" for i in idx]
    return out, [round(float(c), 2) for c in q_cuts]


def compute_subgroup_stability(
    y_true: np.ndarray,
    pd_scorecard: np.ndarray,
    decisions: np.ndarray,
    train_score_ref: np.ndarray,
    comp_scores: np.ndarray,
    group_map: dict[str, np.ndarray],
) -> dict[str, Any]:
    """Compute subgroup stability across income quartile, audit-only age band, and contract type."""
    y = np.asarray(y_true, dtype=np.int64)
    p = np.asarray(pd_scorecard, dtype=np.float64)
    dec = np.asarray(decisions, dtype=object)
    sc = np.asarray(comp_scores, dtype=np.float64)

    result: dict[str, list[dict[str, Any]]] = {}
    for dim_name, labels in group_map.items():
        lbl_arr = np.asarray(labels, dtype=object)
        unique_groups = sorted(set(lbl_arr.tolist()), key=lambda x: (x == "MISSING", str(x)))
        rows: list[dict[str, Any]] = []
        for g in unique_groups:
            mask = lbl_arr == g
            n_g = int(mask.sum())
            if n_g == 0:
                continue
            m = compute_classification_metrics(y[mask], p[mask])
            app_rate = float(np.mean(dec[mask] == "APPROVE"))
            psi_res = compute_score_psi(train_score_ref, sc[mask])
            rows.append(
                {
                    "group": str(g),
                    "n": n_g,
                    "bad_rate": m["bad_rate"],
                    "approval_rate": round(app_rate, 6),
                    "ks": m["ks"],
                    "roc_auc": m["roc_auc"],
                    "score_psi": psi_res["psi"],
                    "psi_status": psi_res["status"],
                    "reason": m["reason"],
                }
            )
        result[dim_name] = rows
    return result
