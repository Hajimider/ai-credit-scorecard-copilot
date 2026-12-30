"""CLI to generate Phase-1 business deliverables from published credit scorecard & challenger artifacts.

Outputs (non-JSON business deliverables):
- artifacts/scorecard_frontier_sensitivity.csv
- artifacts/underwriting_review_queue_sample.csv
- reports/credit_strategy_tradeoff_report.md
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

# Allow running directly via `python scripts/run_business_frontier.py`
_REPO_ROOT = Path(__file__).resolve().parents[1]
_SRC_DIR = _REPO_ROOT / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from credit.config import DEFAULT_SEED, get_artifacts_dir  # noqa: E402
from credit.models.challengers import ChallengerModel  # noqa: E402
from credit.scorecard.model import CreditScorecard  # noqa: E402
from credit.scorecard.split import make_splits  # noqa: E402
from credit.strategy.business_frontier import (  # noqa: E402
    audit_proxy_oot_suitability,
    build_underwriting_review_queue_sample,
    compute_baseline_rule_risk,
    compute_business_frontier_sensitivity,
    render_credit_strategy_tradeoff_report,
    summarize_frontier_regimes,
    write_business_deliverables,
)


def _resolve_run_dir(artifacts_dir: Path, mode: str, run_id: str | None) -> tuple[str, Path]:
    if run_id:
        rdir = artifacts_dir / mode / run_id
        if not rdir.exists():
            raise FileNotFoundError(f"Specified run directory does not exist: {rdir}")
        return run_id, rdir
    latest_path = artifacts_dir / mode / "latest.json"
    if not latest_path.exists():
        raise FileNotFoundError(f"Release pointer missing: {latest_path}")
    latest = json.loads(latest_path.read_text(encoding="utf-8"))
    resolved_id = str(latest["run_id"])
    return resolved_id, artifacts_dir / mode / resolved_id


def run_business_frontier_cli(
    mode: str = "full",
    run_id: str | None = None,
    artifacts_dir: str | Path | None = None,
    data_dir: str | Path | None = None,
    frontier_csv: str | Path = Path("artifacts/scorecard_frontier_sensitivity.csv"),
    queue_csv: str | Path = Path("artifacts/underwriting_review_queue_sample.csv"),
    report_md: str | Path = Path("reports/credit_strategy_tradeoff_report.md"),
    sample_size: int = 75,
    seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    art_root = get_artifacts_dir(artifacts_dir)
    resolved_run_id, run_dir = _resolve_run_dir(art_root, mode, run_id)

    resolved_data_dir = Path(data_dir) if data_dir is not None else Path("data") / ("raw" if mode == "full" else "demo")
    app_csv = resolved_data_dir / "application_train.csv"
    if not app_csv.exists():
        raise FileNotFoundError(f"application_train.csv not found at {app_csv}")

    # Load published artifacts
    scorecard: CreditScorecard = joblib.load(run_dir / "scorecard.joblib")
    lgbm_model: ChallengerModel = joblib.load(run_dir / "lgbm.joblib")
    feature_snapshot: dict[int, dict[str, Any]] = joblib.load(run_dir / "feature_snapshot.joblib")
    metrics_report: dict[str, Any] = json.loads((run_dir / "metrics_report.json").read_text(encoding="utf-8"))
    policy_config: dict[str, Any] = json.loads((run_dir / "policy_config.json").read_text(encoding="utf-8"))
    approved_reasons: dict[str, dict[str, str]] = json.loads(
        (run_dir / "approved_reasons.json").read_text(encoding="utf-8")
    )

    # Reconstruct exact deterministic split (verified via split_digest)
    app_df = pd.read_csv(app_csv, usecols=["SK_ID_CURR", "TARGET"])
    sk_ids = app_df["SK_ID_CURR"].to_numpy(dtype=np.int64)
    y_all = app_df["TARGET"].to_numpy(dtype=np.int64)
    splits = make_splits(sk_ids, y_all, seed=seed)

    expected_digest = metrics_report.get("split_summary", {}).get("split_digest")
    if expected_digest and splits.split_digest != expected_digest:
        raise RuntimeError(
            f"Split digest mismatch: computed {splits.split_digest} != published {expected_digest}"
        )

    train_ids = sk_ids[splits.train_idx]
    oot_ids = sk_ids[splits.oot_idx]
    y_oot = y_all[splits.oot_idx]

    X_train = pd.DataFrame([feature_snapshot[int(k)] for k in train_ids])
    X_oot = pd.DataFrame([feature_snapshot[int(k)] for k in oot_ids])
    oot_amt = pd.to_numeric(X_oot["amt_credit"], errors="coerce").fillna(0.0).to_numpy(dtype=np.float64)

    # Score train & proxy-OOT
    sc_train = scorecard.score_dataframe(X_train)
    sc_oot = scorecard.score_dataframe(X_oot)
    lgb_train_pd = lgbm_model.predict_proba(X_train)
    lgb_oot_pd = lgbm_model.predict_proba(X_oot)
    rule_oot_risk = compute_baseline_rule_risk(X_oot)

    # 1. Proxy-OOT Split Suitability & PSI Audit
    psi_audit = audit_proxy_oot_suitability(
        train_scores_pdo=sc_train["scorecard_points"],
        oot_scores_pdo=sc_oot["scorecard_points"],
        split_summary=metrics_report["split_summary"],
        feature_psi_rows=metrics_report.get("feature_psi", []),
        monotonicity_audit=metrics_report.get("monotonicity_audit", []),
        train_pd_lgbm=lgb_train_pd,
        oot_pd_lgbm=lgb_oot_pd,
    )

    # 2. Multi-Objective Approval x Bad Rate x Static EV Frontier & Reject-Inference Sensitivity
    frontier_df = compute_business_frontier_sensitivity(
        sk_id_curr=oot_ids,
        y_true=y_oot,
        amt_credit=oot_amt,
        risk_by_strategy={
            "baseline_rule": rule_oot_risk,
            "scorecard_woe": sc_oot["pd_scorecard"],
            "lgbm_challenger": lgb_oot_pd,
        },
        scorecard_points=sc_oot["scorecard_points"],
    )
    regime_summary = summarize_frontier_regimes(frontier_df)

    # 3. Underwriting Review Queue & Reason-Code Sample (75 anonymized proxy-OOT rows)
    reject_cutoff = policy_config.get("reject_score_cutoff")
    queue_df, queue_stats = build_underwriting_review_queue_sample(
        scorecard=scorecard,
        X_oot=X_oot,
        approved_reason_dict=approved_reasons,
        amt_credit=oot_amt,
        sample_size=sample_size,
        reject_cutoff_pdo=int(reject_cutoff) if reject_cutoff is not None else None,
        seed=seed,
    )

    # 4. Render Markdown report & write all three deliverables
    report_text = render_credit_strategy_tradeoff_report(
        run_id=resolved_run_id,
        mode=mode,
        psi_audit=psi_audit,
        frontier_df=frontier_df,
        regime_summary=regime_summary,
        queue_stats=queue_stats,
        reject_cutoff_pdo=int(reject_cutoff) if reject_cutoff is not None else None,
    )
    written = write_business_deliverables(
        frontier_df=frontier_df,
        queue_df=queue_df,
        report_md=report_text,
        frontier_csv_path=frontier_csv,
        queue_csv_path=queue_csv,
        report_md_path=report_md,
    )

    return {
        "mode": mode,
        "run_id": resolved_run_id,
        "oot_rows": int(len(oot_ids)),
        "score_psi": psi_audit["score_psi"],
        "max_feature_psi": {
            "feature": psi_audit["feature_psi_summary"]["max_psi_feature"],
            "psi": psi_audit["feature_psi_summary"]["max_psi"],
        },
        "frontier_rows": int(len(frontier_df)),
        "negative_total_ev_rows": regime_summary["negative_total_ev_rows"],
        "negative_marginal_ev_rows": regime_summary["negative_marginal_ev_rows"],
        "queue_rows": queue_stats["sample_size"],
        "queue_buckets": queue_stats["bucket_counts"],
        "deliverables": written,
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Generate credit strategy business frontier CSV, underwriting review queue CSV, and tradeoff Markdown report."
    )
    parser.add_argument("--mode", choices=["full", "demo"], default="full")
    parser.add_argument("--run-id", default=None, help="Optional specific run_id under artifacts/<mode>/")
    parser.add_argument("--artifacts-dir", default=None)
    parser.add_argument("--data-dir", default=None)
    parser.add_argument("--frontier-csv", default="artifacts/scorecard_frontier_sensitivity.csv")
    parser.add_argument("--queue-csv", default="artifacts/underwriting_review_queue_sample.csv")
    parser.add_argument("--report-md", default="reports/credit_strategy_tradeoff_report.md")
    parser.add_argument("--sample-size", type=int, default=75)
    args = parser.parse_args(argv)

    summary = run_business_frontier_cli(
        mode=args.mode,
        run_id=args.run_id,
        artifacts_dir=args.artifacts_dir,
        data_dir=args.data_dir,
        frontier_csv=args.frontier_csv,
        queue_csv=args.queue_csv,
        report_md=args.report_md,
        sample_size=args.sample_size,
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
