"""Command-line interface and end-to-end orchestrator for AI Credit Scorecard Copilot."""

from __future__ import annotations

import argparse
import json
import os
import platform
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from dotenv import load_dotenv

from credit.api.audit import SqliteAuditStore
from credit.api.bundle import ServingBundle
from credit.config import (
    ALL_CANDIDATE_FEATURES,
    BINNING_VERSION,
    CALIBRATOR_VERSION,
    DEFAULT_SEED,
    EVAL_VERSION,
    FEATURE_VERSION,
    MODEL_VERSION,
    POLICY_VERSION,
    REASON_DICT_VERSION,
    SPLIT_VERSION,
    assert_no_protected_columns,
    build_feature_registry,
    get_artifacts_dir,
)
from credit.copilot.reasons import build_approved_reason_dict
from credit.evaluation.runner import run_offline_eval, run_paired_eval
from credit.ingest.demo_generator import generate_demo_dataset
from credit.ingest.pipeline import run_seven_table_ingest
from credit.ingest.postgres import migrate_database, publish_to_postgres
from credit.models.challengers import fit_lgbm_challenger, fit_xgb_challenger
from credit.models.metrics import (
    assign_income_quartiles,
    audit_bin_monotonicity,
    compute_categorical_psi,
    compute_classification_metrics,
    compute_score_psi,
    compute_subgroup_stability,
)
from credit.portal.export import build_portal_snapshot, export_portal_snapshot
from credit.scorecard.model import fit_scorecard_pipeline
from credit.scorecard.split import make_splits
from credit.strategy.portfolio import (
    compute_approval_curve,
    compute_sensitivity_grid,
    compute_swap_set,
)
from credit.strategy.pricing import evaluate_portfolio_decisions, export_grade_table_json


def _write_json_atomic(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def run_full_pipeline(
    mode: str = "demo",
    raw_dir: str | Path | None = None,
    artifacts_dir: str | Path | None = None,
    to_postgres: bool = False,
    seed: int = DEFAULT_SEED,
    n_demo_rows: int = 10_000,
    demo_data_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Execute end-to-end 7-table ingest, scorecard + GBDT training, strategy, AI Eval, and portal export."""
    t_start = time.perf_counter()
    art_root = get_artifacts_dir(artifacts_dir)
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    run_dir = art_root / mode / run_id
    run_dir.mkdir(parents=True, exist_ok=True)

    # 1. Input directory (demo synthesis vs read-only raw Home Credit CSVs)
    if mode == "demo":
        src_dir = Path(demo_data_dir) if demo_data_dir is not None else Path("data/demo")
        generate_demo_dataset(src_dir, n_applications=n_demo_rows, seed=seed)
    else:
        src_dir = Path(raw_dir) if raw_dir is not None else Path("data/raw")

    # 2. 7-table chunked ingest & anti-fanout reconciliation
    ingest = run_seven_table_ingest(src_dir, mode=mode)
    features_df = ingest.features_df
    labels_df = ingest.labels_df
    assert_no_protected_columns(features_df.columns, allow_key=True)

    # 3. Leakage-free split: tail 15% oot_proxy_test + stratified 70% train / 15% val (val_cal + val_strat)
    splits = make_splits(
        sk_id_curr=features_df["SK_ID_CURR"].to_numpy(),
        target=labels_df["TARGET"].to_numpy(),
        seed=seed,
    )
    labels_df = labels_df.copy()
    labels_df["split_name"] = splits.split_labels_series(len(labels_df))

    X_all = features_df[list(ALL_CANDIDATE_FEATURES)]
    y_all = labels_df["TARGET"].to_numpy(dtype=np.int64)
    keys_all = features_df["SK_ID_CURR"].to_numpy(dtype=np.int64)
    amt_all = features_df["amt_credit"].fillna(0.0).to_numpy(dtype=np.float64)

    X_train, y_train = X_all.iloc[splits.train_idx], y_all[splits.train_idx]
    X_val, y_val = X_all.iloc[splits.val_idx], y_all[splits.val_idx]
    X_val_cal, y_val_cal = X_all.iloc[splits.val_cal_idx], y_all[splits.val_cal_idx]
    X_val_strat, y_val_strat = X_all.iloc[splits.val_strat_idx], y_all[splits.val_strat_idx]
    X_oot, y_oot = X_all.iloc[splits.oot_idx], y_all[splits.oot_idx]

    # 4. Fit Credit Scorecard (nested 5-fold CV -> monotonic binning -> WOE/IV -> VIF -> L2 LR -> PDO -> Platt)
    scorecard = fit_scorecard_pipeline(
        X_train=X_train,
        y_train=y_train,
        X_val_cal=X_val_cal,
        y_val_cal=y_val_cal,
        seed=seed,
    )

    # 5. Fit LightGBM & XGBoost challengers on identical splits & non-protected feature whitelist
    lgbm_model = fit_lgbm_challenger(
        X_train=X_train,
        y_train=y_train,
        X_val_cal=X_val_cal,
        y_val_cal=y_val_cal,
        seed=seed,
    )
    xgb_model = fit_xgb_challenger(
        X_train=X_train,
        y_train=y_train,
        X_val_cal=X_val_cal,
        y_val_cal=y_val_cal,
        seed=seed,
    )

    # 6. Unified evaluation across train / val / val_strat / oot_proxy_test
    split_frames = {
        "train": (X_train, y_train),
        "val": (X_val, y_val),
        "val_strat": (X_val_strat, y_val_strat),
        "oot_proxy_test": (X_oot, y_oot),
    }
    sc_scores: dict[str, dict[str, np.ndarray]] = {
        name: scorecard.score_dataframe(df) for name, (df, _) in split_frames.items()
    }
    lgb_probs: dict[str, np.ndarray] = {
        name: lgbm_model.predict_proba(df) for name, (df, _) in split_frames.items()
    }
    xgb_probs: dict[str, np.ndarray] = {
        name: xgb_model.predict_proba(df) for name, (df, _) in split_frames.items()
    }

    models_metrics: dict[str, dict[str, Any]] = {"scorecard": {}, "lightgbm": {}, "xgboost": {}}
    for sname, (_, ys) in split_frames.items():
        models_metrics["scorecard"][sname] = compute_classification_metrics(ys, sc_scores[sname]["pd_scorecard"])
        models_metrics["lightgbm"][sname] = compute_classification_metrics(ys, lgb_probs[sname])
        models_metrics["xgboost"][sname] = compute_classification_metrics(ys, xgb_probs[sname])

    # Score PSI (train vs val & oot_proxy_test)
    score_psi = {
        "scorecard": {
            "val": compute_score_psi(sc_scores["train"]["scorecard_points"], sc_scores["val"]["scorecard_points"]),
            "oot_proxy_test": compute_score_psi(sc_scores["train"]["scorecard_points"], sc_scores["oot_proxy_test"]["scorecard_points"]),
        },
        "lightgbm": {
            "val": compute_score_psi(lgb_probs["train"], lgb_probs["val"]),
            "oot_proxy_test": compute_score_psi(lgb_probs["train"], lgb_probs["oot_proxy_test"]),
        },
        "xgboost": {
            "val": compute_score_psi(xgb_probs["train"], xgb_probs["val"]),
            "oot_proxy_test": compute_score_psi(xgb_probs["train"], xgb_probs["oot_proxy_test"]),
        },
    }

    # Feature PSI on frozen scorecard bins (train vs oot_proxy_test)
    feature_psi: list[dict[str, Any]] = []
    for feat in scorecard.features:
        fb = scorecard.binner.feature_binnings[feat]
        tr_b = scorecard.binner.assign_bin_ids(fb, X_train[feat])
        oot_b = scorecard.binner.assign_bin_ids(fb, X_oot[feat])
        psi_out = compute_categorical_psi(tr_b, oot_b, [b.bin_id for b in fb.bins])
        feature_psi.append({"feature": feat, "psi": psi_out["psi"], "status": psi_out["status"], "bins": psi_out["bins"]})

    # Monotonicity reversal audit
    mono_audit = audit_bin_monotonicity(
        scorecard,
        splits_X={"train": X_train, "val": X_val, "oot_proxy_test": X_oot},
        splits_y={"train": y_train, "val": y_val, "oot_proxy_test": y_oot},
    )

    # Subgroup stability on oot_proxy_test (income quartiles from train, audit-only age_band, contract_type)
    inc_q_all, inc_q_cuts = assign_income_quartiles(X_train["amt_income_total"], X_all["amt_income_total"])
    labels_df["income_quartile"] = inc_q_all

    oot_pricing = evaluate_portfolio_decisions(
        pd_scorecard=sc_scores["oot_proxy_test"]["pd_scorecard"],
        amounts=amt_all[splits.oot_idx],
    )
    subgroup_stability = compute_subgroup_stability(
        y_true=y_oot,
        pd_scorecard=sc_scores["oot_proxy_test"]["pd_scorecard"],
        decisions=oot_pricing["decision"],
        train_score_ref=sc_scores["train"]["scorecard_points"],
        comp_scores=sc_scores["oot_proxy_test"]["scorecard_points"],
        group_map={
            "income_quartile": inc_q_all[splits.oot_idx],
            "age_band_audit_only": labels_df["age_band"].to_numpy()[splits.oot_idx],
            "contract_type": labels_df["contract_type"].to_numpy()[splits.oot_idx],
        },
    )

    # 7. Strategy: Approval Curves, Swap Set 2x2 Matrix, LGD x r_fund Sensitivity Grid
    oot_keys = keys_all[splits.oot_idx]
    oot_amt = amt_all[splits.oot_idx]
    approval_curves = compute_approval_curve(
        sk_id_curr=oot_keys,
        y_true=y_oot,
        amt_credit=oot_amt,
        pd_by_model={
            "scorecard": sc_scores["oot_proxy_test"]["pd_scorecard"],
            "lightgbm": lgb_probs["oot_proxy_test"],
            "xgboost": xgb_probs["oot_proxy_test"],
        },
    )
    swap_set_70 = compute_swap_set(
        sk_id_curr=oot_keys,
        y_true=y_oot,
        amt_credit=oot_amt,
        pd_scorecard=sc_scores["oot_proxy_test"]["pd_scorecard"],
        pd_lgbm=lgb_probs["oot_proxy_test"],
        approval_rate=0.70,
    )
    swap_set_by_rate = {
        str(r): compute_swap_set(
            sk_id_curr=oot_keys,
            y_true=y_oot,
            amt_credit=oot_amt,
            pd_scorecard=sc_scores["oot_proxy_test"]["pd_scorecard"],
            pd_lgbm=lgb_probs["oot_proxy_test"],
            approval_rate=r,
        )
        for r in (0.50, 0.70, 0.80)
    }
    sensitivity_grid = compute_sensitivity_grid(
        pd_scorecard=sc_scores["oot_proxy_test"]["pd_scorecard"],
        y_true=y_oot,
        amt_credit=oot_amt,
    )

    # 8. Frozen 80-question offline AI Eval regression
    ai_eval_report = run_offline_eval()

    # 9. Policy config & approved reasons dictionary
    reject_cutoff = scorecard.compute_reject_score_cutoff(0.15)
    policy_config = {
        "policy_version": POLICY_VERSION,
        "reject_pd": 0.15,
        "reject_score_cutoff": reject_cutoff,
        "base_apr": 0.12,
        "lgd": 0.60,
        "r_fund": 0.04,
        "grade_table": export_grade_table_json(),
    }
    approved_reasons = build_approved_reason_dict(scorecard.reason_code_map)

    # 10. Save versioned run artifacts (ONLY relative paths in manifest/latest.json!)
    versions = {
        "input_digest": ingest.input_digest,
        "feature_version": FEATURE_VERSION,
        "split_version": SPLIT_VERSION,
        "split_digest": splits.split_digest,
        "binning_version": BINNING_VERSION,
        "model_version": MODEL_VERSION,
        "calibrator_version": CALIBRATOR_VERSION,
        "policy_version": POLICY_VERSION,
        "reason_dict_version": REASON_DICT_VERSION,
        "eval_version": EVAL_VERSION,
    }

    # Build serving feature snapshot dict keyed by SK_ID_CURR (NO TARGET, NO protected cols!)
    feature_snapshot: dict[int, dict[str, Any]] = {}
    records = features_df.to_dict(orient="records")
    for rec in records:
        app_id = int(rec.pop("SK_ID_CURR"))
        feature_snapshot[app_id] = rec

    joblib.dump(scorecard, run_dir / "scorecard.joblib", compress=3)
    joblib.dump(lgbm_model, run_dir / "lgbm.joblib", compress=3)
    joblib.dump(xgb_model, run_dir / "xgb.joblib", compress=3)
    joblib.dump(feature_snapshot, run_dir / "feature_snapshot.joblib", compress=3)

    metrics_payload = {
        "split_summary": splits.summary,
        "income_quartile_cutpoints_train": inc_q_cuts,
        "models": models_metrics,
        "score_psi": score_psi,
        "feature_psi": feature_psi,
        "monotonicity_audit": mono_audit,
    }

    _write_json_atomic(run_dir / "reconciliation.json", ingest.reconciliation)
    _write_json_atomic(run_dir / "feature_registry.json", build_feature_registry())
    _write_json_atomic(run_dir / "scorecard_metadata.json", scorecard.metadata_summary())
    _write_json_atomic(run_dir / "scorecard_table.json", scorecard.export_scorecard_table())
    pd.DataFrame(scorecard.export_scorecard_table()).to_csv(run_dir / "scorecard_table.csv", index=False)
    _write_json_atomic(run_dir / "metrics_report.json", metrics_payload)
    _write_json_atomic(run_dir / "subgroup_stability.json", subgroup_stability)
    _write_json_atomic(run_dir / "strategy_report.json", {"approval_curves": approval_curves, "swap_set": swap_set_70, "swap_set_by_rate": swap_set_by_rate, "sensitivity_grid": sensitivity_grid})
    _write_json_atomic(run_dir / "policy_config.json", policy_config)
    _write_json_atomic(run_dir / "approved_reasons.json", approved_reasons)
    _write_json_atomic(run_dir / "ai_eval_report.json", ai_eval_report)

    manifest = {
        "mode": mode,
        "run_id": run_id,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "versions": versions,
        "artifacts": {
            "scorecard_model": "scorecard.joblib",
            "lgbm_model": "lgbm.joblib",
            "xgb_model": "xgb.joblib",
            "feature_snapshot": "feature_snapshot.joblib",
            "reconciliation": "reconciliation.json",
            "metrics_report": "metrics_report.json",
            "strategy_report": "strategy_report.json",
            "policy_config": "policy_config.json",
            "approved_reasons": "approved_reasons.json",
            "ai_eval_report": "ai_eval_report.json",
        },
    }
    _write_json_atomic(run_dir / "manifest.json", manifest)

    # Atomic release pointer (relative run_id ONLY — zero local absolute paths!)
    latest_pointer = {
        "mode": mode,
        "run_id": run_id,
        "manifest_relpath": f"{mode}/{run_id}/manifest.json",
        "updated_at": datetime.now(timezone.utc).isoformat(),
    }
    _write_json_atomic(art_root / mode / "latest.json", latest_pointer)

    # 11. Optional PostgreSQL 18 atomic publish
    pg_summary = None
    if to_postgres:
        pg_summary = publish_to_postgres(
            features_df=features_df,
            labels_df=labels_df,
            reconciliation=ingest.reconciliation,
            run_id=run_id,
            mode=mode,
            policy_version=POLICY_VERSION,
            manifest_relpath=latest_pointer["manifest_relpath"],
        )

    # 12. Build & atomically publish anonymized artifacts/portal_snapshot.json
    portal_snapshot = build_portal_snapshot(
        mode=mode,
        run_id=run_id,
        versions=versions,
        reconciliation=ingest.reconciliation,
        scorecard=scorecard,
        metrics=metrics_payload,
        subgroup_stability=subgroup_stability,
        approval_curves=approval_curves,
        swap_set={"primary_70pct": swap_set_70, "by_rate": swap_set_by_rate},
        sensitivity_grid=sensitivity_grid,
        policy_config=policy_config,
        ai_eval_report=ai_eval_report,
    )
    export_portal_snapshot(portal_snapshot, art_root / "portal_snapshot.json")

    total_elapsed = round(time.perf_counter() - t_start, 3)
    return {
        "mode": mode,
        "run_id": run_id,
        "elapsed_seconds": total_elapsed,
        "ingest_seconds": ingest.elapsed_seconds,
        "rows": len(features_df),
        "n_scorecard_features": len(scorecard.features),
        "oot_metrics": {
            m: {
                "ks": models_metrics[m]["oot_proxy_test"]["ks"],
                "roc_auc": models_metrics[m]["oot_proxy_test"]["roc_auc"],
                "gini": models_metrics[m]["oot_proxy_test"]["gini"],
                "pr_auc": models_metrics[m]["oot_proxy_test"]["pr_auc"],
                "brier": models_metrics[m]["oot_proxy_test"]["brier"],
            }
            for m in ("scorecard", "lightgbm", "xgboost")
        },
        "ai_eval_offline_passed": ai_eval_report["offline"]["passed"],
        "postgres_published": pg_summary,
        "portal_snapshot": str((art_root / "portal_snapshot.json").as_posix()),
    }


def run_local_benchmark(
    artifacts_dir: str | Path | None = None,
    mode: str = "demo",
    n_requests: int = 1000,
    concurrency: int = 10,
    warmup: int = 30,
) -> dict[str, Any]:
    """Run 10-concurrency x 1,000 local ASGI scoring benchmark after warmup and report p50/p95/p99/RPS."""
    import asyncio

    import httpx

    from credit.api.app import create_app

    bundle = ServingBundle.load_latest(artifacts_dir=artifacts_dir, mode=mode)
    audit = SqliteAuditStore(":memory:")
    app = create_app(bundle=bundle, audit_store=audit, api_key="")

    sample_ids = list(bundle.feature_snapshot.keys())[: min(200, len(bundle.feature_snapshot))]
    fv = bundle.feature_version

    async def _run() -> tuple[list[float], int, float]:
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://local-bench") as client:
            for i in range(warmup):
                app_id = sample_ids[i % len(sample_ids)]
                r = await client.post(
                    "/v1/credit/score",
                    json={"application_id": app_id, "feature_version": fv, "request_id": f"warm_{i}"},
                )
                assert r.status_code == 200

            sem = asyncio.Semaphore(concurrency)
            latencies: list[float] = []
            errors = 0

            async def _one(idx: int) -> None:
                nonlocal errors
                app_id = sample_ids[idx % len(sample_ids)]
                async with sem:
                    t0 = time.perf_counter()
                    resp = await client.post(
                        "/v1/credit/score",
                        json={"application_id": app_id, "feature_version": fv, "request_id": f"bench_{idx}"},
                    )
                    latencies.append((time.perf_counter() - t0) * 1000.0)
                    if resp.status_code != 200:
                        errors += 1

            t_wall0 = time.perf_counter()
            await asyncio.gather(*(_one(i) for i in range(n_requests)))
            wall_s = time.perf_counter() - t_wall0
            return latencies, errors, wall_s

    latencies_ms, errors, wall_s = asyncio.run(_run())

    arr = np.asarray(latencies_ms, dtype=np.float64)
    report = {
        "executed": True,
        "mode": mode,
        "n_requests": n_requests,
        "concurrency": concurrency,
        "warmup": warmup,
        "p50_ms": round(float(np.percentile(arr, 50)), 3),
        "p95_ms": round(float(np.percentile(arr, 95)), 3),
        "p99_ms": round(float(np.percentile(arr, 99)), 3),
        "mean_ms": round(float(arr.mean()), 3),
        "throughput_rps": round(float(n_requests / wall_s), 2) if wall_s > 0 else 0.0,
        "error_rate": round(float(errors / n_requests), 6),
        "p95_target_ms": 100.0,
        "p95_passed": bool(float(np.percentile(arr, 95)) <= 100.0),
        "backend": {
            "transport": "httpx.ASGITransport (in-process)",
            "audit_store": "SqliteAuditStore (:memory:)",
            "is_postgres_benchmark": False,
            "scope_note": "本机进程内 ASGI + 内存 SQLite 审计库 10 并发压测（非 PostgreSQL 18 网络/磁盘 SLA）",
        },
        "hardware": {
            "platform": platform.platform(),
            "processor": platform.processor() or platform.machine(),
            "cpu_count": os.cpu_count(),
            "python_version": platform.python_version(),
        },
    }
    return report


def main(argv: list[str] | None = None) -> None:
    load_dotenv()
    parser = argparse.ArgumentParser(prog="credit-copilot", description="AI Credit Scorecard & Controlled Copilot CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    p_run = sub.add_parser("run-all", help="Run full 7-table ingest, scorecard/GBDT training, strategy, eval, and portal export")
    g_mode = p_run.add_mutually_exclusive_group()
    g_mode.add_argument("--demo", action="store_true", help="Run deterministic 10,000-row 7-table demo mode (seed=2026)")
    g_mode.add_argument("--full", action="store_true", help="Run full 307,511-row Home Credit 7-table mode")
    p_run.add_argument("--raw-dir", default="data/raw", help="Read-only raw Home Credit CSV directory for --full")
    p_run.add_argument("--artifacts-dir", default=None, help="Artifacts output directory")
    p_run.add_argument("--to-postgres", action="store_true", help="Also publish features, labels, and metadata to PostgreSQL 18")

    p_mig = sub.add_parser("migrate", help="Apply PostgreSQL 18 schema migrations")
    p_mig.add_argument("--database-url", default=None)

    p_srv = sub.add_parser("serve", help="Start FastAPI scoring & adverse-action server")
    p_srv.add_argument("--host", default="127.0.0.1")
    p_srv.add_argument("--port", type=int, default=8000)
    p_srv.add_argument("--mode", default=None)
    p_srv.add_argument("--artifacts-dir", default=None)

    p_eval = sub.add_parser("eval", help="Run frozen 80-question AI Eval (offline regression or paired online LLM)")
    p_eval.add_argument("--mode", choices=["offline", "online"], default="offline")
    p_eval.add_argument("--output", default=None)

    p_exp = sub.add_parser("export-portal", help="Re-validate and export portal_snapshot.json from latest release")
    p_exp.add_argument("--mode", default="demo")
    p_exp.add_argument("--artifacts-dir", default=None)

    p_bench = sub.add_parser("benchmark", help="Run 10-concurrency x 1,000 local scoring latency benchmark")
    p_bench.add_argument("--mode", default="demo")
    p_bench.add_argument("--artifacts-dir", default=None)
    p_bench.add_argument("--requests", type=int, default=1000)
    p_bench.add_argument("--concurrency", type=int, default=10)

    args = parser.parse_args(argv)

    if args.command == "run-all":
        mode = "full" if args.full else "demo"
        summary = run_full_pipeline(
            mode=mode,
            raw_dir=args.raw_dir,
            artifacts_dir=args.artifacts_dir,
            to_postgres=args.to_postgres,
        )
        print(json.dumps(summary, ensure_ascii=False, indent=2))
    elif args.command == "migrate":
        applied = migrate_database(args.database_url)
        print(json.dumps({"migrated": applied}, indent=2))
    elif args.command == "serve":
        import uvicorn

        from credit.api.app import create_app

        bundle = ServingBundle.load_latest(artifacts_dir=args.artifacts_dir, mode=args.mode)
        app = create_app(bundle=bundle)
        uvicorn.run(app, host=args.host, port=args.port)
    elif args.command == "eval":
        if args.mode == "online":
            def _progress(i: int, n: int, res: dict[str, Any]) -> None:
                mark = "PASS" if res["primary_pass"] else f"FAIL({','.join(res['fail_reasons'])})"
                print(
                    f"[{i:02d}/{n}] {res['case_id']} ({res['category']}) -> {mark} [{res['latency_ms']}ms]",
                    flush=True,
                )

            report = run_paired_eval(progress_callback=_progress)
        else:
            report = run_offline_eval()
        if args.output:
            _write_json_atomic(Path(args.output), report)
        summary_out = {k: v for k, v in report.items() if k not in {"case_results", "online_case_results"}}
        print(json.dumps(summary_out, ensure_ascii=False, indent=2))
    elif args.command == "export-portal":
        art_root = get_artifacts_dir(args.artifacts_dir)
        bundle = ServingBundle.load_latest(artifacts_dir=art_root, mode=args.mode)
        rdir = art_root / bundle.mode / bundle.run_id
        recon = json.loads((rdir / "reconciliation.json").read_text(encoding="utf-8"))
        metrics = json.loads((rdir / "metrics_report.json").read_text(encoding="utf-8"))
        sub_stab = json.loads((rdir / "subgroup_stability.json").read_text(encoding="utf-8"))
        strat = json.loads((rdir / "strategy_report.json").read_text(encoding="utf-8"))
        ai_eval = json.loads((rdir / "ai_eval_report.json").read_text(encoding="utf-8"))
        snap = build_portal_snapshot(
            mode=bundle.mode,
            run_id=bundle.run_id,
            versions=bundle.manifest["versions"],
            reconciliation=recon,
            scorecard=bundle.scorecard,
            metrics=metrics,
            subgroup_stability=sub_stab,
            approval_curves=strat["approval_curves"],
            swap_set={"primary_70pct": strat["swap_set"], "by_rate": strat["swap_set_by_rate"]},
            sensitivity_grid=strat["sensitivity_grid"],
            policy_config=bundle.policy_config,
            ai_eval_report=ai_eval,
        )
        out_p = export_portal_snapshot(snap, art_root / "portal_snapshot.json")
        print(json.dumps({"exported": str(out_p), "schema_version": snap["schema_version"]}, indent=2))
    elif args.command == "benchmark":
        rep = run_local_benchmark(
            artifacts_dir=args.artifacts_dir,
            mode=args.mode,
            n_requests=args.requests,
            concurrency=args.concurrency,
        )
        print(json.dumps(rep, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
