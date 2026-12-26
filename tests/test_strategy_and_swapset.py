"""Tests for risk-based pricing boundaries, EV hand calculation, Swap Set conservation, and sensitivity grid."""

from __future__ import annotations

import numpy as np
import pytest

from credit.strategy.portfolio import (
    compute_approval_curve,
    compute_sensitivity_grid,
    compute_swap_set,
)
from credit.strategy.pricing import evaluate_applicant_pricing


def test_exact_hand_calculated_pricing_example() -> None:
    """Architecture spec Section 7 example: amount=10,000, p=0.06 -> C, EAD=8,000, APR=0.144, EV=474.88."""
    res = evaluate_applicant_pricing(pd_scorecard=0.06, application_amount=10_000.0)
    assert res.risk_grade == "C"
    assert res.decision == "APPROVE"
    assert res.credit_limit_multiplier == 0.80
    assert res.pricing_multiplier == 1.20
    assert res.ead == 8_000.0
    assert res.apr == pytest.approx(0.144, abs=1e-9)
    assert res.expected_value == 474.88
    assert res.is_quoted is True


def test_grade_boundaries_ev_zero_downgrade_and_grade_e_unquoted() -> None:
    assert evaluate_applicant_pricing(0.0, 10_000).risk_grade == "A"
    assert evaluate_applicant_pricing(0.029999, 10_000).risk_grade == "A"
    assert evaluate_applicant_pricing(0.03, 10_000).risk_grade == "B"
    assert evaluate_applicant_pricing(0.059999, 10_000).risk_grade == "B"
    assert evaluate_applicant_pricing(0.06, 10_000).risk_grade == "C"
    assert evaluate_applicant_pricing(0.099999, 10_000).risk_grade == "C"

    d_res = evaluate_applicant_pricing(0.10, 10_000)
    assert d_res.risk_grade == "D"
    assert d_res.decision == "REVIEW"
    assert d_res.credit_limit_multiplier == 0.50

    # Grade E at exact 0.15 and 1.0: unquoted APR=None, EV=0.0
    for p_e in (0.15, 0.50, 1.0):
        e_res = evaluate_applicant_pricing(p_e, 10_000)
        assert e_res.risk_grade == "E"
        assert e_res.decision == "REJECT"
        assert e_res.apr is None
        assert e_res.expected_value == 0.0
        assert e_res.is_quoted is False

    # Non-E grade with EV <= 0 must downgrade APPROVE -> REVIEW (e.g. high LGD=0.95 & r_fund=0.10 at p=0.09)
    ev_neg = evaluate_applicant_pricing(0.09, 10_000, base_apr=0.12, lgd=0.95, r_fund=0.10)
    assert ev_neg.risk_grade == "C"
    assert ev_neg.expected_value <= 0.0
    assert ev_neg.decision == "REVIEW"
    assert ev_neg.ev_downgraded_to_review is True


def test_swap_set_conservation_empty_swap_and_sensitivity_grid() -> None:
    rng = np.random.default_rng(2026)
    n = 500
    keys = np.arange(1, n + 1, dtype=np.int64)
    y = (rng.random(n) < 0.08).astype(np.int64)
    amt = rng.uniform(20_000, 150_000, size=n)
    pd_sc = np.clip(rng.beta(1.5, 15.0, size=n), 0.001, 0.5)
    pd_lgb = np.clip(pd_sc + rng.normal(0.0, 0.03, size=n), 0.001, 0.5)

    sw = compute_swap_set(keys, y, amt, pd_sc, pd_lgb, approval_rate=0.70)
    assert sw["swap_in"]["count"] == sw["swap_out"]["count"]
    total = (
        sw["both_approve"]["count"]
        + sw["both_reject"]["count"]
        + sw["swap_in"]["count"]
        + sw["swap_out"]["count"]
    )
    assert total == n

    # Identical rankings -> empty swap_in / swap_out -> bad_rate & diff must be None
    sw_empty = compute_swap_set(keys, y, amt, pd_sc, pd_sc, approval_rate=0.70)
    assert sw_empty["swap_in"]["count"] == 0
    assert sw_empty["swap_in"]["bad_rate"] is None
    assert sw_empty["swap_bad_rate_diff"] is None

    # Approval curve has 17 operating points (0.10 .. 0.90 step 0.05)
    curves = compute_approval_curve(keys, y, amt, {"scorecard": pd_sc, "lightgbm": pd_lgb})
    assert len(curves["scorecard"]) == 17
    assert curves["scorecard"][0]["target_approval_rate"] == 0.10
    assert curves["scorecard"][-1]["target_approval_rate"] == 0.90

    # Sensitivity grid has 3 x 3 = 9 cells
    grid = compute_sensitivity_grid(pd_sc, y, amt)
    assert len(grid["cells"]) == 9
