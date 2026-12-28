"""Anonymized portal snapshot builder (schema_version=1), privacy scanner, and atomic publisher."""

from __future__ import annotations

import json
import os
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from credit.copilot.engine import AdverseActionCopilot
from credit.copilot.reasons import build_approved_reason_dict
from credit.scorecard.model import CreditScorecard
from credit.strategy.pricing import evaluate_applicant_pricing, export_grade_table_json

FORBIDDEN_PORTAL_KEYS: frozenset[str] = frozenset(
    {
        "sk_id_curr",
        "sk_id_bureau",
        "sk_id_prev",
        "application_id",
        "code_gender",
        "name_family_status",
        "days_birth",
        "user_query",
        "raw_prompt",
        "prompt_text",
        "password",
        "api_key",
        "database_url",
    }
)

FORBIDDEN_STRING_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\bSK_ID_CURR\b", re.IGNORECASE),
    re.compile(r"\bCODE_GENDER\b", re.IGNORECASE),
    re.compile(r"\bNAME_FAMILY_STATUS\b", re.IGNORECASE),
    re.compile(r"\bDAYS_BIRTH\b", re.IGNORECASE),
    re.compile(r"postgresql://", re.IGNORECASE),
    re.compile(r"[A-Za-z]:\\\\Users\\\\", re.IGNORECASE),
)

MIN_GROUP_SIZE_FOR_PORTAL = 10


class PortalPrivacyError(ValueError):
    """Raised when a portal snapshot violates privacy, suppression, or schema constraints."""


def suppress_small_subgroups(subgroup_stability: dict[str, list[dict[str, Any]]]) -> dict[str, list[dict[str, Any]]]:
    """Suppress metrics for any subgroup with n < 10 (setting metric values to null + explicit reason)."""
    sanitized: dict[str, list[dict[str, Any]]] = {}
    for dim, rows in subgroup_stability.items():
        clean_rows: list[dict[str, Any]] = []
        for row in rows:
            n = int(row.get("n", 0))
            if 0 < n < MIN_GROUP_SIZE_FOR_PORTAL:
                clean_rows.append(
                    {
                        "group": row["group"],
                        "n": None,
                        "suppressed": True,
                        "bad_rate": None,
                        "approval_rate": None,
                        "ks": None,
                        "roc_auc": None,
                        "score_psi": None,
                        "psi_status": "suppressed",
                        "reason": "suppressed_small_group_n_lt_10",
                    }
                )
            else:
                r = dict(row)
                r["suppressed"] = False
                clean_rows.append(r)
        sanitized[dim] = clean_rows
    return sanitized


def build_synthetic_portal_examples(
    scorecard: CreditScorecard,
    policy_config: dict[str, Any],
) -> list[dict[str, Any]]:
    """Build 5 completely synthetic, anonymized applicant scoring & adverse-action examples.

    Constructed directly from scorecard bin representatives (never copied from real applicants
    or carrying SK_ID_CURR / protected attributes).
    """
    reason_dict = build_approved_reason_dict(scorecard.reason_code_map)
    scenarios = [
        ("SYNTH-001", "优质低风险（A档自动通过）", 120_000.0, "best", "limit_explanation"),
        ("SYNTH-002", "稳健中低风险（B档通过）", 85_000.0, "good", "limit_explanation"),
        ("SYNTH-003", "标准中等风险（C档加价通过）", 60_000.0, "mid", "limit_explanation"),
        ("SYNTH-004", "临界高风险（D档人工复核）", 45_000.0, "borderline", "limit_explanation"),
        ("SYNTH-005", "高违约风险（E档规则拒贷）", 50_000.0, "worst", "reject_explanation"),
    ]

    examples: list[dict[str, Any]] = []
    for synth_id, label, amt, tier, _intent in scenarios:
        # Build synthetic feature vector by choosing target-ranked bins across scorecard features
        synth_row: dict[str, Any] = {"amt_credit": amt}
        for feat_idx, feat in enumerate(scorecard.features):
            fb = scorecard.binner.feature_binnings[feat]
            ord_bins = sorted(fb.ordinary_bins(), key=lambda b: b.points, reverse=True)
            if not ord_bins:
                synth_row[feat] = None
                continue
            if tier == "best":
                chosen = ord_bins[0]
            elif tier == "good":
                chosen = ord_bins[0] if feat_idx % 2 == 0 else ord_bins[min(1, len(ord_bins) - 1)]
            elif tier == "mid":
                chosen = ord_bins[len(ord_bins) // 2]
            elif tier == "borderline":
                chosen = ord_bins[-1] if feat_idx < max(2, len(scorecard.features) // 2) else ord_bins[len(ord_bins) // 2]
            else:
                chosen = ord_bins[-1]

            if fb.dtype == "numeric":
                if chosen.lower is not None and chosen.upper is not None:
                    synth_row[feat] = round((chosen.lower + chosen.upper) / 2.0, 4)
                elif chosen.upper is not None:
                    synth_row[feat] = round(chosen.upper - abs(chosen.upper) * 0.1 - 0.05, 4)
                elif chosen.lower is not None:
                    synth_row[feat] = round(chosen.lower + abs(chosen.lower) * 0.1 + 0.05, 4)
                else:
                    synth_row[feat] = 0.0
            else:
                synth_row[feat] = chosen.categories[0] if chosen.categories else None

        sc = scorecard.score_single(synth_row)
        pricing = evaluate_applicant_pricing(
            pd_scorecard=sc["pd_scorecard"],
            application_amount=amt,
            base_apr=policy_config["base_apr"],
            lgd=policy_config["lgd"],
            r_fund=policy_config["r_fund"],
        )
        # Align intent to actual decision so synthetic demo always shows valid ISSUED notice
        eff_intent = "reject_explanation" if pricing.decision == "REJECT" else "limit_explanation"
        trace_id = f"synth_trace_{synth_id.lower()}"
        reason_codes = [
            {
                "code": item["code"],
                "feature": item["feature"],
                "bin_id": item["bin_id"],
                "points": int(item["points"]),
                "reference_points": int(item["reference_points"]),
                "points_lost": int(item["points_lost"]),
            }
            for item in sc["reason_codes"]
        ]
        audit_rec = {
            "trace_id": trace_id,
            "decision": pricing.decision,
            "policy_version": policy_config["policy_version"],
            "evidence_payload": {
                "score": {
                    "scorecard_points": int(sc["scorecard_points"]),
                    "base_points": int(sc["base_points"]),
                    "pd_scorecard": round(float(sc["pd_scorecard"]), 6),
                    "risk_grade": pricing.risk_grade,
                    "decision": pricing.decision,
                    "credit_limit_multiplier": pricing.credit_limit_multiplier,
                    "pricing_multiplier": pricing.pricing_multiplier,
                    "apr": pricing.apr,
                    "expected_value": pricing.expected_value,
                    "is_quoted": pricing.is_quoted,
                    "reason_breakdown": reason_codes,
                },
                "policy": dict(policy_config),
                "reasons": {
                    "policy_version": policy_config["policy_version"],
                    "approved_dict": reason_dict,
                },
            },
        }
        copilot = AdverseActionCopilot(
            audit_lookup=lambda tid, _r=audit_rec: _r if tid == _r["trace_id"] else None,
            default_policy_version=policy_config["policy_version"],
        )
        notice = copilot.explain(trace_id=trace_id, intent=eff_intent, mode="offline")
        examples.append(
            {
                "synthetic_id": synth_id,
                "scenario_label": label,
                "synthetic_amount": amt,
                "scorecard_points": int(sc["scorecard_points"]),
                "base_points": int(sc["base_points"]),
                "pd_scorecard": round(float(sc["pd_scorecard"]), 6),
                "risk_grade": pricing.risk_grade,
                "decision": pricing.decision,
                "credit_limit_multiplier": pricing.credit_limit_multiplier,
                "pricing_multiplier": pricing.pricing_multiplier,
                "apr": pricing.apr,
                "expected_value": pricing.expected_value,
                "notice": notice.model_dump(),
            }
        )
    return examples


def _sanitize_reconciliation_for_portal(recon: dict[str, Any]) -> dict[str, Any]:
    """Strip any non-aggregate details while preserving 7-table row counts and key-diff counts."""
    clean_tables = []
    for t in recon.get("tables", []):
        clean_tables.append(
            {
                "table": t["table"],
                "raw_rows": int(t["raw_rows"]),
                "null_key_rows": int(t["null_key_rows"]),
                "orphan_key_rows": int(t["orphan_key_rows"]),
                "future_excluded_rows": int(t["future_excluded_rows"]),
                "retained_rows": int(t["retained_rows"]),
                "unique_applicants": int(t["unique_sk_id_curr"]),
                "join_step_rows": int(t["join_step_rows"]),
                "join_step_unique_keys": int(t["join_step_unique_keys"]),
                "symmetric_key_diff": int(t["left_only_diff"]) + int(t["right_only_diff"]),
            }
        )
    return {
        "mode": recon["mode"],
        "main_table_rows": int(recon["main_table_rows"]),
        "fact_table_rows": int(recon["fact_table_rows"]),
        "fact_unique_keys": int(recon["fact_unique_keys"]),
        "main_table_retention_rate": float(recon["main_table_retention_rate"]),
        "symmetric_key_diff": int(recon["symmetric_key_diff"]),
        "zero_fanout_verified": bool(recon["zero_fanout_verified"]),
        "target_isolated": bool(recon["target_isolated"]),
        "protected_attributes_excluded": bool(recon["protected_attributes_excluded"]),
        "overall_bad_rate": float(recon["overall_bad_rate"]),
        "elapsed_seconds": float(recon["elapsed_seconds"]),
        "tables": clean_tables,
    }


def _sanitize_metrics_for_portal(metrics: dict[str, Any]) -> dict[str, Any]:
    """Strip key boundaries and SK_ID_CURR references from split_summary before publishing to portal."""
    out = dict(metrics)
    sp = dict(out.get("split_summary", {}))
    for k in (
        "oot_boundary_sk_id_curr",
        "oot_min_sk_id_curr",
        "oot_max_sk_id_curr",
        "head_max_sk_id_curr",
    ):
        sp.pop(k, None)
    if "oot_proxy_disclaimer" in sp:
        sp["oot_proxy_disclaimer"] = (
            "Public Home Credit tables lack absolute application dates; tail application sequence "
            "serves strictly as an oot_proxy_test stress split and does not prove true temporal ordering."
        )
    out["split_summary"] = sp
    return out


def sanitize_ai_eval_for_portal(ai_eval_report: dict[str, Any]) -> dict[str, Any]:
    """Sanitize AI eval report (offline-only or full paired online+offline) for portal snapshot."""
    online_raw = ai_eval_report.get("online")
    online_clean: dict[str, Any] | None = None
    online_by_category: dict[str, dict[str, Any]] | None = None
    if isinstance(online_raw, dict):
        online_clean = {k: v for k, v in online_raw.items() if k != "by_category"}
        if "execution_mode" in online_raw:
            online_clean["execution_mode"] = online_raw["execution_mode"]
        elif "execution_mode" in ai_eval_report:
            online_clean["execution_mode"] = ai_eval_report["execution_mode"]
        if isinstance(online_raw.get("by_category"), dict):
            online_by_category = {
                cat: {
                    "passed": int(d["passed"]),
                    "total": int(d["total"]),
                    "pass_rate": float(d["pass_rate"]),
                    "failure_count": int(d["total"]) - int(d["passed"]),
                }
                for cat, d in online_raw["by_category"].items()
            }

    eval_generated_at = ai_eval_report.get("eval_generated_at") or (
        online_raw.get("executed_at") if isinstance(online_raw, dict) else None
    )

    return {
        "eval_version": ai_eval_report["eval_version"],
        "eval_generated_at": eval_generated_at,
        "offline_regression_only": bool(ai_eval_report["offline_regression_only"]),
        "coverage_pairs": int(ai_eval_report["coverage_pairs"]),
        "offline": {
            k: v
            for k, v in ai_eval_report["offline"].items()
            if k != "by_category"
        },
        "offline_by_category": {
            cat: {
                "passed": int(d["passed"]),
                "total": int(d["total"]),
                "pass_rate": float(d["pass_rate"]),
            }
            for cat, d in ai_eval_report["offline"]["by_category"].items()
        },
        "online": online_clean,
        "online_by_category": online_by_category,
        "paired_statistics": ai_eval_report["paired_statistics"],
    }


def build_portal_snapshot(
    mode: str,
    run_id: str,
    versions: dict[str, Any],
    reconciliation: dict[str, Any],
    scorecard: CreditScorecard,
    metrics: dict[str, Any],
    subgroup_stability: dict[str, list[dict[str, Any]]],
    approval_curves: dict[str, Any],
    swap_set: dict[str, Any],
    sensitivity_grid: dict[str, Any],
    policy_config: dict[str, Any],
    ai_eval_report: dict[str, Any],
    benchmark_report: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Assemble full schema_version=1 anonymized portal snapshot."""
    ai_eval_clean = sanitize_ai_eval_for_portal(ai_eval_report)

    snapshot = {
        "schema_version": 1,
        "mode": mode,
        "run_id": run_id,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "versions": dict(versions),
        "reconciliation": _sanitize_reconciliation_for_portal(reconciliation),
        "scorecard": {
            "base_score": scorecard.base_score,
            "pdo": scorecard.pdo,
            "base_odds": scorecard.base_odds,
            "base_points": scorecard.base_points,
            "chosen_c": scorecard.chosen_c,
            "n_features": len(scorecard.features),
            "reject_score_cutoff": policy_config.get("reject_score_cutoff"),
            "table": scorecard.export_scorecard_table(),
        },
        "metrics": _sanitize_metrics_for_portal(metrics),
        "subgroup_stability": suppress_small_subgroups(subgroup_stability),
        "pricing": {
            "assumptions": {
                "horizon": "1-year offline scenario (no prepayment, zero interest on defaulted loans)",
                "base_apr": policy_config["base_apr"],
                "lgd": policy_config["lgd"],
                "r_fund": policy_config["r_fund"],
                "reject_pd": policy_config["reject_pd"],
                "reject_score_cutoff": policy_config.get("reject_score_cutoff"),
            },
            "grade_table": export_grade_table_json(),
            "approval_curves": approval_curves,
            "sensitivity_grid": sensitivity_grid,
        },
        "swap_set": swap_set,
        "synthetic_examples": build_synthetic_portal_examples(scorecard, policy_config),
        "ai_eval": ai_eval_clean,
        "benchmark": benchmark_report
        or {
            "executed": False,
            "reason": "Not executed during pipeline run; run `credit-copilot benchmark` to measure local concurrency latency.",
        },
    }
    return snapshot


def validate_portal_snapshot(snapshot: dict[str, Any]) -> None:
    """Strictly validate schema_version, required sections, privacy rules, small-group suppression, and ratio bounds."""
    if snapshot.get("schema_version") != 1:
        raise PortalPrivacyError(f"Expected schema_version=1, got {snapshot.get('schema_version')!r}")

    required_top = {
        "schema_version",
        "mode",
        "run_id",
        "versions",
        "reconciliation",
        "metrics",
        "pricing",
        "swap_set",
        "ai_eval",
    }
    missing = required_top - set(snapshot.keys())
    if missing:
        raise PortalPrivacyError(f"Portal snapshot missing required top-level keys: {sorted(missing)}")

    # Verify oot_proxy_test labeling in metrics
    models_metrics = snapshot.get("metrics", {}).get("models", {})
    for m_name, splits in models_metrics.items():
        if "oot_proxy_test" not in splits:
            raise PortalPrivacyError(f"Model {m_name} metrics missing oot_proxy_test split")

    # Verify subgroup suppression (<10 must be suppressed)
    for dim, rows in snapshot.get("subgroup_stability", {}).items():
        for row in rows:
            n = row.get("n")
            if isinstance(n, int) and 0 < n < MIN_GROUP_SIZE_FOR_PORTAL and not row.get("suppressed"):
                raise PortalPrivacyError(f"Unsuppressed small subgroup (n={n}) in dimension {dim}")

    # Recursive privacy scan on all keys and string values
    def _scan(obj: Any, path: str) -> None:
        if isinstance(obj, dict):
            for k, v in obj.items():
                kl = str(k).lower()
                if kl in FORBIDDEN_PORTAL_KEYS:
                    raise PortalPrivacyError(f"Forbidden key {k!r} found at {path}")
                # Check ratio range [0, 1] for bad_rate / approval_rate / pass_rate
                if (
                    kl in {"bad_rate", "approval_rate", "actual_approval_rate", "approved_bad_rate", "pass_rate", "overall_bad_rate"}
                    and isinstance(v, int | float)
                    and not (0.0 <= float(v) <= 1.0)
                ):
                    raise PortalPrivacyError(f"Ratio {k}={v} out of [0,1] at {path}")
                _scan(v, f"{path}.{k}")
        elif isinstance(obj, list):
            for idx, item in enumerate(obj):
                _scan(item, f"{path}[{idx}]")
        elif isinstance(obj, str):
            for pat in FORBIDDEN_STRING_PATTERNS:
                if pat.search(obj):
                    raise PortalPrivacyError(f"Forbidden pattern {pat.pattern!r} matched in string at {path}")

    _scan(snapshot, "root")


def export_portal_snapshot(
    snapshot: dict[str, Any],
    output_path: str | Path,
) -> Path:
    """Validate and atomically publish portal_snapshot.json (temp file + os.replace)."""
    validate_portal_snapshot(snapshot)
    dest = Path(output_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = dest.with_suffix(".json.tmp")
    tmp_path.write_text(json.dumps(snapshot, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp_path, dest)
    return dest
