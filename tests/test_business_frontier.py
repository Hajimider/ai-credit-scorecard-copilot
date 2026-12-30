"""Fast CI-safe unit tests for proxy-OOT PSI audit, business EV frontier, reject-inference stress, and underwriting queue export."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from credit.copilot.reasons import build_approved_reason_dict
from credit.scorecard.model import fit_scorecard_pipeline
from credit.strategy.business_frontier import (
    FRONTIER_APPROVAL_TARGETS,
    FRONTIER_LGD_GRID,
    FRONTIER_NIM_GRID,
    FRONTIER_REJECT_MULT_GRID,
    audit_proxy_oot_suitability,
    build_underwriting_review_queue_sample,
    compute_baseline_rule_risk,
    compute_business_frontier_sensitivity,
    render_credit_strategy_tradeoff_report,
    summarize_frontier_regimes,
    write_business_deliverables,
)


def _make_synthetic_credit_frame(n: int = 1200, seed: int = 2026) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    sk_ids = np.arange(100_001, 100_001 + n, dtype=np.int64)
    ext1 = np.clip(rng.normal(0.55, 0.18, size=n), 0.02, 0.98)
    ext2 = np.clip(rng.normal(0.52, 0.20, size=n), 0.02, 0.98)
    ext_mean = 0.5 * (ext1 + ext2)
    amt_income = rng.uniform(60_000, 300_000, size=n)
    amt_credit = amt_income * rng.uniform(1.0, 7.0, size=n)
    cti = amt_credit / amt_income
    inst_late = np.clip(rng.beta(1.2, 8.0, size=n), 0.0, 1.0)
    income_type = rng.choice(["Working", "Commercial associate", "Pensioner"], size=n, p=[0.6, 0.25, 0.15])

    # True default log-odds strongly driven by ext_mean, cti, inst_late
    logits = -2.2 - 3.2 * (ext_mean - 0.5) + 0.28 * (cti - 3.0) + 2.4 * inst_late
    probs = 1.0 / (1.0 + np.exp(-logits))
    y = (rng.random(n) < probs).astype(np.int64)

    df = pd.DataFrame(
        {
            "ext_source_1": ext1,
            "ext_source_2": ext2,
            "ext_source_mean": ext_mean,
            "amt_income_total": amt_income,
            "amt_credit": amt_credit,
            "credit_to_income_ratio": cti,
            "inst_late_ratio": inst_late,
            "name_income_type": income_type,
        }
    )
    return df, y, sk_ids


def test_frontier_exact_math_reject_inference_and_negative_ev_detection() -> None:
    df, y, sk_ids = _make_synthetic_credit_frame(n=600, seed=2026)
    amt = df["amt_credit"].to_numpy(dtype=np.float64)
    rule_risk = compute_baseline_rule_risk(df)
    # Create synthetic scorecard & challenger risk rankings with distinct ordering
    rng = np.random.default_rng(7)
    sc_pd = np.clip(0.02 + 0.30 * rule_risk + rng.normal(0.0, 0.015, size=len(df)), 0.005, 0.65)
    lgb_pd = np.clip(sc_pd + rng.normal(0.0, 0.02, size=len(df)), 0.005, 0.65)
    sc_pts = np.round(620 - 35 * np.log(sc_pd / (1.0 - sc_pd))).astype(np.int64)

    frontier = compute_business_frontier_sensitivity(
        sk_id_curr=sk_ids,
        y_true=y,
        amt_credit=amt,
        risk_by_strategy={
            "baseline_rule": rule_risk,
            "scorecard_woe": sc_pd,
            "lgbm_challenger": lgb_pd,
        },
        scorecard_points=sc_pts,
    )

    expected_rows = (
        3
        * len(FRONTIER_APPROVAL_TARGETS)
        * len(FRONTIER_LGD_GRID)
        * len(FRONTIER_NIM_GRID)
        * len(FRONTIER_REJECT_MULT_GRID)
    )
    assert len(frontier) == expected_rows
    assert (frontier["assumption_scope"] == "offline_sensitivity_assumption_not_observed_profit").all()

    # For scorecard_woe at <= 70% approval, rejected_tail_share must be 0 and reject_mult must not alter EV
    sc_70 = frontier[
        (frontier["strategy"] == "scorecard_woe")
        & (frontier["target_approval_rate"] == 0.70)
        & (frontier["lgd"] == 0.65)
        & (frontier["net_interest_margin"] == 0.10)
    ]
    assert (sc_70["rejected_tail_share_of_approved"] == 0.0).all()
    assert sc_70["static_ev_total"].nunique() == 1

    # At 90% approval, increasing reject_bad_rate_multiplier (1.0 -> 2.5) must strictly decrease static EV
    sc_90 = frontier[
        (frontier["strategy"] == "scorecard_woe")
        & (frontier["target_approval_rate"] == 0.90)
        & (frontier["lgd"] == 0.85)
        & (frontier["net_interest_margin"] == 0.06)
    ].sort_values("reject_bad_rate_multiplier")
    evs = sc_90["static_ev_total"].to_list()
    assert evs[0] > evs[1] > evs[2]

    # Harsh regime (LGD=0.85, NIM=0.06, Mult=2.5x) must surface negative marginal EV (over-approval)
    summary = summarize_frontier_regimes(frontier)
    assert summary["total_grid_rows"] == expected_rows
    assert summary["negative_marginal_ev_rows"] > 0
    assert len(summary["optimal_cutoff_shifts"]) == 3 * len(FRONTIER_LGD_GRID) * len(FRONTIER_NIM_GRID)


def test_psi_audit_underwriting_queue_and_deliverable_export(tmp_path: Path) -> None:
    df, y, sk_ids = _make_synthetic_credit_frame(n=1200, seed=2026)
    X_tr, y_tr = df.iloc[:700].reset_index(drop=True), y[:700]
    X_cal, y_cal = df.iloc[700:950].reset_index(drop=True), y[700:950]
    X_oot, y_oot = df.iloc[950:].reset_index(drop=True), y[950:]
    oot_ids = sk_ids[950:]
    oot_amt = X_oot["amt_credit"].to_numpy(dtype=np.float64)

    sc = fit_scorecard_pipeline(
        X_train=X_tr,
        y_train=y_tr,
        X_val_cal=X_cal,
        y_val_cal=y_cal,
        numeric_features=("ext_source_1", "ext_source_2", "credit_to_income_ratio", "inst_late_ratio"),
        categorical_features=("name_income_type",),
        n_splits=3,
    )
    sc_tr = sc.score_dataframe(X_tr)
    sc_oot = sc.score_dataframe(X_oot)
    approved_reasons = build_approved_reason_dict(sc.reason_code_map)

    psi_audit = audit_proxy_oot_suitability(
        train_scores_pdo=sc_tr["scorecard_points"],
        oot_scores_pdo=sc_oot["scorecard_points"],
        split_summary={
            "total_rows": 1200,
            "counts": {"train": 700, "oot_proxy_test": 250},
            "bad_rates": {"train": float(y_tr.mean()), "oot_proxy_test": float(y_oot.mean())},
            "oot_boundary_sk_id_curr": int(oot_ids.min()),
        },
        feature_psi_rows=[{"feature": f, "psi": 0.002, "status": "ok"} for f in sc.features],
        monotonicity_audit=[
            {
                "feature": f,
                "direction": "non_decreasing",
                "splits": {"oot_proxy_test": {"reversal_count": 0, "max_reversal_magnitude": 0.0}},
            }
            for f in sc.features
        ],
    )
    assert psi_audit["suitability_verdict"] == "proxy_oot_holdout_only_not_calendar_oot"
    assert psi_audit["score_psi"]["scorecard_pdo"]["psi"] is not None
    assert len(psi_audit["limitations"]) >= 3

    queue_df, q_stats = build_underwriting_review_queue_sample(
        scorecard=sc,
        X_oot=X_oot,
        approved_reason_dict=approved_reasons,
        amt_credit=oot_amt,
        sample_size=60,
        reject_cutoff_pdo=sc.compute_reject_score_cutoff(0.15),
    )
    assert len(queue_df) == 60
    required_cols = {
        "application_ref",
        "score_pdo",
        "calibrated_pd",
        "risk_band",
        "decision_bucket",
        "top_reason_codes",
        "recommended_action",
        "underwriter_verdict",
        "override_flag",
        "observed_12m_default_flag",
        "appeal_notes",
    }
    assert required_cols.issubset(set(queue_df.columns))
    # Verify NO PII / raw SK_ID_CURR and blank human-feedback columns
    assert "SK_ID_CURR" not in queue_df.columns
    assert queue_df["application_ref"].str.startswith("APP_OOT_").all()
    for blank_col in ("underwriter_verdict", "override_flag", "observed_12m_default_flag", "appeal_notes"):
        assert (queue_df[blank_col] == "").all()

    frontier_df = compute_business_frontier_sensitivity(
        sk_id_curr=oot_ids,
        y_true=y_oot,
        amt_credit=oot_amt,
        risk_by_strategy={
            "baseline_rule": compute_baseline_rule_risk(X_oot),
            "scorecard_woe": sc_oot["pd_scorecard"],
            "lgbm_challenger": np.clip(sc_oot["pd_scorecard"] * 0.95, 0.001, 0.99),
        },
        scorecard_points=sc_oot["scorecard_points"],
    )
    reg_sum = summarize_frontier_regimes(frontier_df)
    md = render_credit_strategy_tradeoff_report(
        run_id="synthetic_test_run",
        mode="demo",
        psi_audit=psi_audit,
        frontier_df=frontier_df,
        regime_summary=reg_sum,
        queue_stats=q_stats,
        reject_cutoff_pdo=565,
    )
    assert "Proxy-OOT Split Suitability" in md
    assert "Reject-Inference Sensitivity" in md
    assert "offline sensitivity assumptions" in md

    out = write_business_deliverables(
        frontier_df=frontier_df,
        queue_df=queue_df,
        report_md=md,
        frontier_csv_path=tmp_path / "scorecard_frontier_sensitivity.csv",
        queue_csv_path=tmp_path / "underwriting_review_queue_sample.csv",
        report_md_path=tmp_path / "credit_strategy_tradeoff_report.md",
    )
    assert Path(out["frontier_csv"]).exists()
    assert Path(out["queue_csv"]).exists()
    assert Path(out["report_md"]).exists()
    assert pytest.approx(len(pd.read_csv(out["queue_csv"]))) == 60
