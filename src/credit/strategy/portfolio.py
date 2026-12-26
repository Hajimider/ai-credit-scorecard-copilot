"""Equal-volume approval-rate trade-off curves, Swap Set 2x2 matrix, and LGD x funding sensitivity grid."""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from credit.strategy.pricing import evaluate_portfolio_decisions

APPROVAL_RATES: tuple[float, ...] = tuple(round(0.10 + 0.05 * i, 2) for i in range(17))  # 0.10 .. 0.90
LGD_GRID: tuple[float, ...] = (0.40, 0.60, 0.80)
R_FUND_GRID: tuple[float, ...] = (0.02, 0.04, 0.06)


def _rank_order(pd_vals: np.ndarray, sk_id_curr: np.ndarray) -> np.ndarray:
    """Deterministic ascending sort by (pd, sk_id_curr)."""
    return np.lexsort((np.asarray(sk_id_curr, dtype=np.int64), np.asarray(pd_vals, dtype=np.float64)))


def compute_approval_curve(
    sk_id_curr: np.ndarray,
    y_true: np.ndarray,
    amt_credit: np.ndarray,
    pd_by_model: dict[str, np.ndarray],
    fixed_apr: float = 0.12,
    lgd: float = 0.60,
    r_fund: float = 0.04,
    rates: tuple[float, ...] = APPROVAL_RATES,
) -> dict[str, list[dict[str, Any]]]:
    """Compute equal-volume approval-rate vs bad-rate & EV curve on oot_proxy_test.

    Uses EAD = AMT_CREDIT, fixed APR = 0.12, and each model's own calibrated PD
    so equal-volume ranking stays cleanly decoupled from online Grade-E zero-limit rules.
    """
    keys = np.asarray(sk_id_curr, dtype=np.int64)
    y = np.asarray(y_true, dtype=np.int64)
    amt = np.maximum(0.0, np.asarray(amt_credit, dtype=np.float64))
    n = len(keys)

    curves: dict[str, list[dict[str, Any]]] = {}
    for model_name, p_arr in pd_by_model.items():
        p = np.asarray(p_arr, dtype=np.float64)
        order = _rank_order(p, keys)
        points: list[dict[str, Any]] = []
        for r in rates:
            k = int(math.floor(n * r))
            sel = order[:k]
            if k == 0:
                points.append(
                    {
                        "target_approval_rate": round(r, 2),
                        "approved_count": 0,
                        "actual_approval_rate": 0.0,
                        "approved_bad_rate": None,
                        "total_ev": 0.0,
                        "total_exposure": 0.0,
                    }
                )
                continue
            p_sel = p[sel]
            amt_sel = amt[sel]
            ev_sel = amt_sel * ((1.0 - p_sel) * fixed_apr - p_sel * lgd - r_fund)
            points.append(
                {
                    "target_approval_rate": round(r, 2),
                    "approved_count": k,
                    "actual_approval_rate": round(float(k / n), 6),
                    "approved_bad_rate": round(float(y[sel].mean()), 6),
                    "total_ev": round(float(ev_sel.sum()), 2),
                    "total_exposure": round(float(amt_sel.sum()), 2),
                }
            )
        curves[model_name] = points
    return curves


def compute_swap_set(
    sk_id_curr: np.ndarray,
    y_true: np.ndarray,
    amt_credit: np.ndarray,
    pd_scorecard: np.ndarray,
    pd_lgbm: np.ndarray,
    approval_rate: float = 0.70,
) -> dict[str, Any]:
    """Compute exact 2x2 Swap Set matrix (Scorecard S baseline vs LightGBM L challenger).

    Swap-In = L \\ S, Swap-Out = S \\ L.
    Asserts |Swap-In| == |Swap-Out| and sum of 4 cells == N.
    """
    keys = np.asarray(sk_id_curr, dtype=np.int64)
    y = np.asarray(y_true, dtype=np.int64)
    amt = np.maximum(0.0, np.asarray(amt_credit, dtype=np.float64))
    n = len(keys)
    k = int(math.floor(n * approval_rate))

    s_mask = np.zeros(n, dtype=bool)
    l_mask = np.zeros(n, dtype=bool)
    s_mask[_rank_order(pd_scorecard, keys)[:k]] = True
    l_mask[_rank_order(pd_lgbm, keys)[:k]] = True

    both_approve = s_mask & l_mask
    both_reject = (~s_mask) & (~l_mask)
    swap_in = l_mask & (~s_mask)
    swap_out = s_mask & (~l_mask)

    n_ba = int(both_approve.sum())
    n_br = int(both_reject.sum())
    n_in = int(swap_in.sum())
    n_out = int(swap_out.sum())

    if n_in != n_out:
        raise AssertionError(f"Swap Set symmetry violated: |Swap-In|={n_in} != |Swap-Out|={n_out}")
    if n_ba + n_br + n_in + n_out != n:
        raise AssertionError(f"Swap Set partition violated: sum={n_ba + n_br + n_in + n_out} != N={n}")

    def _cell(mask: np.ndarray) -> dict[str, Any]:
        cnt = int(mask.sum())
        bads = int(y[mask].sum()) if cnt > 0 else 0
        br = round(float(bads / cnt), 6) if cnt > 0 else None
        return {
            "count": cnt,
            "bad_count": bads,
            "bad_rate": br,
            "total_amount": round(float(amt[mask].sum()), 2),
        }

    c_in = _cell(swap_in)
    c_out = _cell(swap_out)
    diff = (
        round(float(c_in["bad_rate"] - c_out["bad_rate"]), 6)
        if c_in["bad_rate"] is not None and c_out["bad_rate"] is not None
        else None
    )

    return {
        "approval_rate": round(approval_rate, 2),
        "approved_volume_k": k,
        "total_n": n,
        "conservation_verified": True,
        "both_approve": _cell(both_approve),
        "both_reject": _cell(both_reject),
        "swap_in": c_in,
        "swap_out": c_out,
        "swap_bad_rate_diff": diff,
        "disclaimer": (
            "Same-applicant, same-assumption offline counterfactual comparison on oot_proxy_test; "
            "estimated EV is not realized accounting profit and does not perform reject inference."
        ),
    }


def compute_sensitivity_grid(
    pd_scorecard: np.ndarray,
    y_true: np.ndarray,
    amt_credit: np.ndarray,
    base_apr: float = 0.12,
    lgd_values: tuple[float, ...] = LGD_GRID,
    r_fund_values: tuple[float, ...] = R_FUND_GRID,
) -> dict[str, Any]:
    """Evaluate 3x3 LGD x funding-cost sensitivity grid under online risk-grading policy."""
    p = np.asarray(pd_scorecard, dtype=np.float64)
    y = np.asarray(y_true, dtype=np.int64)
    amt = np.maximum(0.0, np.asarray(amt_credit, dtype=np.float64))
    n = len(p)

    cells: list[dict[str, Any]] = []
    for lgd in lgd_values:
        for rf in r_fund_values:
            res = evaluate_portfolio_decisions(p, amt, base_apr=base_apr, lgd=lgd, r_fund=rf)
            app_mask = res["decision"] == "APPROVE"
            rev_mask = res["decision"] == "REVIEW"
            rej_mask = res["decision"] == "REJECT"
            n_app = int(app_mask.sum())
            cells.append(
                {
                    "lgd": round(lgd, 2),
                    "r_fund": round(rf, 2),
                    "approve_count": n_app,
                    "approve_rate": round(float(n_app / n), 6) if n > 0 else 0.0,
                    "review_count": int(rev_mask.sum()),
                    "reject_count": int(rej_mask.sum()),
                    "approved_bad_rate": round(float(y[app_mask].mean()), 6) if n_app > 0 else None,
                    "approved_total_ev": round(float(res["expected_value"][app_mask].sum()), 2),
                    "approved_total_ead": round(float(res["ead"][app_mask].sum()), 2),
                    "quoted_total_ev": round(float(res["expected_value"][~rej_mask].sum()), 2),
                }
            )

    return {
        "base_apr": base_apr,
        "lgd_grid": list(lgd_values),
        "r_fund_grid": list(r_fund_values),
        "cells": cells,
        "disclosure": (
            "One-year offline scenario assuming no prepayment and zero interest on defaulted loans; "
            "excludes operating costs, recovery timing discount, and sample selection bias."
        ),
    }
