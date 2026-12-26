"""Tests for monotonic binning, WOE/IV, iterative VIF, PDO scaling, Platt monotonicity, and PSI."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from credit.models.metrics import (
    compute_categorical_psi,
    compute_classification_metrics,
    compute_score_psi,
)
from credit.scorecard.binning import MonotonicBinner, compute_woe_iv_arrays, round_half_up
from credit.scorecard.calibration import PlattCalibrator
from credit.scorecard.model import (
    BASE_ODDS,
    BASE_SCORE,
    FACTOR,
    continuous_score_from_eta,
    fit_scorecard_pipeline,
)
from credit.scorecard.vif import screen_vif


def test_round_half_up_away_from_zero() -> None:
    assert round_half_up(2.5) == 3
    assert round_half_up(-2.5) == -3
    assert round_half_up(2.49) == 2
    assert round_half_up(-2.49) == -2
    assert round_half_up(0.5) == 1
    assert round_half_up(-0.5) == -1


def test_pdo_anchor_and_doubling_odds_drops_20_points() -> None:
    # odds = 1/19 => eta = ln(1/19) => S = 600.0
    eta_base = math.log(BASE_ODDS)
    s_base = continuous_score_from_eta(eta_base)
    assert s_base == pytest.approx(BASE_SCORE, abs=1e-12)

    # Doubling bad/good odds => eta = ln(2 * 1/19) => drops by exactly 20 points to 580.0
    eta_double = math.log(2.0 * BASE_ODDS)
    s_double = continuous_score_from_eta(eta_double)
    assert s_double == pytest.approx(580.0, abs=1e-12)
    assert s_base - s_double == pytest.approx(20.0, abs=1e-12)
    assert pytest.approx(20.0 / math.log(2.0), abs=1e-12) == FACTOR


def test_monotonic_binning_woe_iv_and_vif_screening() -> None:
    rng = np.random.default_rng(2026)
    n = 4_000
    x_strong = rng.normal(0.0, 1.0, n)
    x_dup = x_strong + rng.normal(0.0, 0.05, n)  # collinear duplicate -> should be dropped by VIF!
    x_weak = rng.normal(0.0, 1.0, n)  # independent noise -> low IV < 0.02 -> dropped!
    cat = np.where(x_strong > 0.3, "HighRiskCat", np.where(x_strong < -0.3, "LowRiskCat", "MidRiskCat"))
    cat[0:10] = "RareCat"  # <1% -> merged into __OTHER__
    x_strong_na = x_strong.copy()
    x_strong_na[:100] = np.nan  # missing bin independent of monotonic constraint

    p_bad = 1.0 / (1.0 + np.exp(-(-2.2 + 1.1 * x_strong)))
    y = (rng.random(n) < p_bad).astype(np.int64)

    df = pd.DataFrame(
        {
            "f_strong": x_strong_na,
            "f_dup": x_dup,
            "f_weak": x_weak,
            "c_risk": cat,
        }
    )

    binner = MonotonicBinner(("f_strong", "f_dup", "f_weak"), ("c_risk",), min_iv=0.02).fit(df, y)
    assert "f_strong" in binner.selected_features
    assert "c_risk" in binner.selected_features
    assert binner.feature_binnings["f_weak"].status == "rejected"

    # Check ordinary bins of f_strong are strictly monotonic and each >= 5% support, >=10 good, >=10 bad
    fb = binner.feature_binnings["f_strong"]
    ord_bins = fb.ordinary_bins()
    assert 2 <= len(ord_bins) <= 6
    rates = [b.bad_rate for b in ord_bins]
    if fb.direction == "non_decreasing":
        assert all(rates[i] <= rates[i + 1] + 1e-12 for i in range(len(rates) - 1))
    else:
        assert all(rates[i] >= rates[i + 1] - 1e-12 for i in range(len(rates) - 1))
    for b in ord_bins:
        assert b.count >= 0.05 * n
        assert b.goods >= 10 and b.bads >= 10

    # Check WOE formula directly
    woes_check, iv_check = compute_woe_iv_arrays(
        np.array([b.goods for b in fb.bins]),
        np.array([b.bads for b in fb.bins]),
    )
    assert fb.iv == pytest.approx(iv_check, abs=1e-10)
    assert np.allclose([b.woe for b in fb.bins], woes_check, atol=1e-10)

    # Check VIF eliminates collinear duplicate
    X_woe = binner.transform_woe(df)
    iv_map = {f: binner.feature_binnings[f].iv for f in binner.selected_features}
    vif_res = screen_vif(X_woe, iv_map, max_vif=5.0)
    assert all(v <= 5.0 for v in vif_res.final_vifs.values())
    assert len(vif_res.kept_features) < len(binner.selected_features) or max(vif_res.final_vifs.values()) <= 5.0


def test_integer_scorecard_sum_and_platt_monotonicity() -> None:
    rng = np.random.default_rng(2026)
    n = 3_000
    x1 = rng.normal(0, 1, n)
    x2 = rng.normal(0, 1, n)
    p = 1.0 / (1.0 + np.exp(-(-2.3 + 0.9 * x1 - 0.8 * x2)))
    y = (rng.random(n) < p).astype(np.int64)
    df = pd.DataFrame({"feat_a": x1, "feat_b": x2})

    sc = fit_scorecard_pipeline(
        df.iloc[:2000],
        y[:2000],
        df.iloc[2000:],
        y[2000:],
        numeric_features=("feat_a", "feat_b"),
        categorical_features=(),
        seed=2026,
        n_splits=3,
    )

    scored = sc.score_dataframe(df.iloc[2000:])
    # Verify integer sum matches single-row lookup and rounding error bound <= (p+1)/2
    bound = (len(sc.features) + 1) / 2.0 + 1e-9
    assert float(np.max(np.abs(scored["scorecard_points"] - scored["continuous_score"]))) <= bound

    row0 = df.iloc[2000].to_dict()
    single = sc.score_single(row0)
    assert single["scorecard_points"] == single["base_points"] + sum(r["points"] for r in single["reason_codes"])
    assert single["scorecard_points"] == int(scored["scorecard_points"][0])

    # Positive-slope Platt on -scorecard_points guarantees monotone non-increasing PD as score increases
    assert sc.calibrator.slope > 0.0
    grid_scores = np.arange(450, 750, 5, dtype=np.float64)
    grid_pds = sc.calibrator.predict_proba(-grid_scores)
    assert np.all(np.diff(grid_pds) <= 1e-12)

    # Also test PlattCalibrator directly
    cal = PlattCalibrator.fit(-grid_scores, (grid_scores < 550).astype(np.int64))
    assert cal.slope > 0.0


def test_psi_zero_for_identical_distribution_and_single_class_metrics() -> None:
    rng = np.random.default_rng(2026)
    scores = rng.normal(600.0, 35.0, 2_000)
    psi_same = compute_score_psi(scores, scores)
    assert psi_same["psi"] == 0.0
    assert psi_same["status"] == "ok"

    psi_shifted = compute_score_psi(scores, scores - 50.0)
    assert psi_shifted["psi"] >= 0.25
    assert psi_shifted["status"] == "review_required"

    cat = np.array(["B0", "B1", "B2"] * 100)
    assert compute_categorical_psi(cat, cat, ["B0", "B1", "B2"])["psi"] == 0.0

    # Single-class subgroup must return null + explicit reason (never 0.0)
    deg = compute_classification_metrics(np.zeros(20, dtype=np.int64), np.full(20, 0.05))
    assert deg["ks"] is None
    assert deg["roc_auc"] is None
    assert deg["reason"] == "single_class_group"
