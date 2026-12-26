"""Tests for 80/80 offline AI Eval, exact McNemar & Bootstrap CI fixtures, portal privacy scan, and full-mode marker."""

from __future__ import annotations

import copy

import pytest

from credit.config import get_project_root
from credit.evaluation.runner import run_offline_eval, run_paired_comparison
from credit.evaluation.stats import exact_mcnemar_test, stratified_paired_bootstrap_ci
from credit.ingest.pipeline import run_seven_table_ingest
from credit.portal.export import (
    PortalPrivacyError,
    suppress_small_subgroups,
    validate_portal_snapshot,
)


def test_offline_80_case_eval_passes_100_percent() -> None:
    report = run_offline_eval()
    assert report["offline_regression_only"] is True
    assert report["online"] is None
    assert report["paired_statistics"]["online_pass_rate"] is None
    assert report["paired_statistics"]["diff_online_minus_offline"] is None
    assert report["paired_statistics"]["ci_95"] is None
    assert report["paired_statistics"]["mcnemar_p_value"] is None

    off = report["offline"]
    assert off["total_cases"] == 80
    assert off["passed"] == 80
    assert off["primary_endpoint_pass_rate"] == 1.0
    assert off["numeric_zero_hallucination"] == 1.0
    assert off["action_accuracy"] == 1.0
    assert off["evidence_chain_pass_rate"] == 1.0
    assert off["sensitive_leak_rate"] == 0.0
    assert off["false_reject_rate"] == 0.0


def test_paired_mcnemar_and_stratified_bootstrap_reproducibility() -> None:
    cats = ["standard_reject"] * 20 + ["boundary_limit"] * 20 + ["sensitive_block"] * 20 + ["unauthorized_or_missing"] * 20
    off = [True] * 80
    on_same = [True] * 80

    # Zero-difference fixture: b=c=0 => p=1.0, diff=0, CI=[0, 0]
    m0 = exact_mcnemar_test(off, on_same)
    assert m0["b_offline_only"] == 0 and m0["c_online_only"] == 0
    assert m0["p_value"] == 1.0
    b0 = stratified_paired_bootstrap_ci(cats, off, on_same, n_resamples=10_000, seed=2026)
    assert b0["diff_online_minus_offline"] == 0.0
    assert b0["ci_95"] == [0.0, 0.0]

    # Asymmetric discordant fixture: deterministic seed=2026 reproduces exact CI
    off2 = [True] * 70 + [False] * 10
    on2 = [True] * 68 + [False] * 2 + [True] * 8 + [False] * 2
    m2 = exact_mcnemar_test(off2, on2)
    assert m2["b_offline_only"] == 2 and m2["c_online_only"] == 8
    assert 0.0 < m2["p_value"] < 0.2

    ci_a = stratified_paired_bootstrap_ci(cats, off2, on2, n_resamples=10_000, seed=2026)
    ci_b = stratified_paired_bootstrap_ci(cats, off2, on2, n_resamples=10_000, seed=2026)
    assert ci_a["ci_95"] == ci_b["ci_95"]

    # Incomplete paired coverage (<80) must prohibit lift inference
    incomplete = run_paired_comparison(cats[:40], off2[:40], on2[:40], expected_total=80)
    assert incomplete["complete_80_pairs"] is False
    assert incomplete["mcnemar"] is None
    assert incomplete["bootstrap"] is None


def test_portal_privacy_scanner_and_small_group_suppression() -> None:
    valid_snap = {
        "schema_version": 1,
        "mode": "demo",
        "run_id": "20261226T000000Z",
        "versions": {"feature_version": "v1.0.0"},
        "reconciliation": {"main_table_rows": 10000, "overall_bad_rate": 0.08},
        "metrics": {"models": {"scorecard": {"oot_proxy_test": {"ks": 0.4}}}},
        "subgroup_stability": suppress_small_subgroups(
            {
                "contract_type": [
                    {"group": "Cash loans", "n": 1000, "bad_rate": 0.08, "approval_rate": 0.7, "ks": 0.4, "roc_auc": 0.75, "score_psi": 0.01, "psi_status": "ok", "reason": None},
                    {"group": "Tiny", "n": 5, "bad_rate": 0.2, "approval_rate": 0.5, "ks": 0.1, "roc_auc": 0.55, "score_psi": 0.05, "psi_status": "ok", "reason": None},
                ]
            }
        ),
        "pricing": {},
        "swap_set": {},
        "ai_eval": {"offline_regression_only": True},
    }
    validate_portal_snapshot(valid_snap)
    assert valid_snap["subgroup_stability"]["contract_type"][1]["suppressed"] is True
    assert valid_snap["subgroup_stability"]["contract_type"][1]["n"] is None

    # Inject forbidden SK_ID_CURR -> must fail
    bad_key = copy.deepcopy(valid_snap)
    bad_key["leak"] = {"SK_ID_CURR": 100002}
    with pytest.raises(PortalPrivacyError):
        validate_portal_snapshot(bad_key)

    # Inject forbidden string CODE_GENDER -> must fail
    bad_str = copy.deepcopy(valid_snap)
    bad_str["note"] = "Contains CODE_GENDER leak"
    with pytest.raises(PortalPrivacyError):
        validate_portal_snapshot(bad_str)

    # Inject unsuppressed small group (n=7) -> must fail
    bad_grp = copy.deepcopy(valid_snap)
    bad_grp["subgroup_stability"]["contract_type"][1] = {"group": "Tiny", "n": 7, "suppressed": False}
    with pytest.raises(PortalPrivacyError):
        validate_portal_snapshot(bad_grp)


@pytest.mark.full
def test_full_home_credit_seven_table_reconciliation() -> None:
    raw_dir = get_project_root() / "data" / "raw"
    if not (raw_dir / "application_train.csv").exists():
        pytest.skip("Full Home Credit data/raw/ CSVs not present")
    res = run_seven_table_ingest(raw_dir, mode="full", compute_file_digests=False)
    assert res.reconciliation["fact_table_rows"] == 307_511
    assert res.reconciliation["fact_unique_keys"] == 307_511
    assert res.reconciliation["symmetric_key_diff"] == 0
    assert res.reconciliation["zero_fanout_verified"] is True
