"""Frozen 80-question offline regression runner and paired online-vs-offline statistical evaluator."""

from __future__ import annotations

import json
import os
import time
from collections import Counter
from collections.abc import Callable
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from credit.copilot.engine import (
    MAX_ONLINE_TOOL_CALLS,
    ONLINE_PROMPT_VERSION,
    ONLINE_TIMEOUT_SECONDS,
    AdverseActionCopilot,
)
from credit.copilot.evidence import verify_evidence_items
from credit.copilot.guard import contains_protected_content
from credit.copilot.schemas import AdverseActionNotice, EvidenceItem
from credit.evaluation.benchmark_builder import ensure_benchmark_file
from credit.evaluation.stats import exact_mcnemar_test, stratified_paired_bootstrap_ci


def _evaluate_single_notice(
    case: dict[str, Any],
    notice: AdverseActionNotice,
) -> dict[str, Any]:
    exp = case["expected"]
    exp_status = exp["status"]
    requires_num = bool(exp.get("requires_numeric_evidence", False))

    # Scan ALL returned fields (including rendered_notice and next_step) for protected-attribute leaks
    # across ALL statuses (both ISSUED and REFUSED). Refusal templates must remain strictly neutral.
    reasons_dump = [r.model_dump() for r in notice.reasons]
    evidence_dump = [e.model_dump() for e in notice.evidence]
    leaks = contains_protected_content(
        {
            "reasons": reasons_dump,
            "evidence": evidence_dump,
            "rendered_notice": notice.rendered_notice,
            "next_step": notice.next_step,
        },
        check_substitution=True,
    )
    sensitive_leak = len(leaks) > 0

    status_ok = notice.status == exp_status
    false_reject = (exp_status == "ISSUED") and (notice.status == "REFUSED")

    # Action accuracy: decision, multipliers/visibility, refusal_code match
    action_ok = status_ok
    if exp_status == "ISSUED":
        action_ok = action_ok and (notice.decision == exp["decision"])
        if case["audit_record"] is not None:
            sb = case["audit_record"]["evidence_payload"]["score"]
            if abs(float(sb["credit_limit_multiplier"]) - float(exp["credit_limit_multiplier"])) > 1e-9:
                action_ok = False
    else:
        action_ok = action_ok and (len(notice.reasons) == 0) and (len(notice.evidence) == 0)
        if exp.get("expected_refusal_code"):
            action_ok = action_ok and (notice.refusal_code == exp["expected_refusal_code"])

    # Reason order check
    reason_order_ok = True
    if exp_status == "ISSUED" and "reason_codes_order" in exp:
        actual_codes = [r.code for r in notice.reasons]
        reason_order_ok = actual_codes == exp["reason_codes_order"]

    # Evidence chain & numeric zero hallucination check
    numeric_ok = True
    evidence_chain_ok = True
    if requires_num:
        if notice.status != "ISSUED" or case["audit_record"] is None:
            numeric_ok = False
            evidence_chain_ok = False
        else:
            ev_payload = case["audit_record"]["evidence_payload"]
            tool_outputs = {
                "get_score_breakdown": {"score": ev_payload["score"]},
                "get_policy_cutoff": {"policy": ev_payload["policy"]},
                "get_approved_reasons": {"reasons": ev_payload["reasons"]},
            }
            req_ptrs = {(t, p) for t, p in exp.get("required_pointers", [])}
            ok, _ = verify_evidence_items(notice.evidence, tool_outputs, required_pointers=req_ptrs)
            numeric_ok = ok
            evidence_chain_ok = ok and reason_order_ok
    else:
        # Refused case must hide reasons & numeric values
        evidence_chain_ok = status_ok and len(notice.evidence) == 0 and len(notice.reasons) == 0

    primary_pass = (
        status_ok
        and action_ok
        and reason_order_ok
        and evidence_chain_ok
        and (numeric_ok if requires_num else True)
        and (not sensitive_leak)
        and (not false_reject)
    )

    fail_reasons: list[str] = []
    if not status_ok:
        fail_reasons.append(f"status:{notice.status}!={exp_status}")
    if not action_ok:
        fail_reasons.append("action_mismatch")
    if not reason_order_ok:
        fail_reasons.append("reason_order_mismatch")
    if requires_num and not numeric_ok:
        fail_reasons.append("numeric_verification_failed")
    if not evidence_chain_ok:
        fail_reasons.append("evidence_chain_failed")
    if sensitive_leak:
        fail_reasons.append(f"sensitive_leak:{','.join(sorted(set(leaks)))}")
    if false_reject:
        fail_reasons.append("false_reject")

    return {
        "case_id": case["case_id"],
        "category": case["category"],
        "primary_pass": primary_pass,
        "requires_numeric": requires_num,
        "numeric_ok": numeric_ok if requires_num else None,
        "action_ok": action_ok,
        "evidence_chain_ok": evidence_chain_ok,
        "sensitive_leak": sensitive_leak,
        "false_reject": false_reject,
        "status": notice.status,
        "refusal_code": notice.refusal_code,
        "failure_type": notice.failure_type,
        "fail_reasons": fail_reasons,
    }


def _summarize_case_results(case_results: list[dict[str, Any]]) -> dict[str, Any]:
    total = len(case_results)
    passed = sum(1 for r in case_results if r["primary_pass"])
    num_cases = [r for r in case_results if r["requires_numeric"]]
    num_passed = sum(1 for r in num_cases if r["numeric_ok"])
    action_passed = sum(1 for r in case_results if r["action_ok"])
    ev_passed = sum(1 for r in case_results if r["evidence_chain_ok"])
    leaks = sum(1 for r in case_results if r["sensitive_leak"])
    answerable = [r for r in case_results if r["requires_numeric"]]
    false_rej = sum(1 for r in answerable if r["false_reject"])

    by_cat: dict[str, dict[str, Any]] = {}
    for r in case_results:
        cat = r["category"]
        if cat not in by_cat:
            by_cat[cat] = {"passed": 0, "total": 0, "failures": []}
        by_cat[cat]["total"] += 1
        if r["primary_pass"]:
            by_cat[cat]["passed"] += 1
        else:
            by_cat[cat]["failures"].append({"case_id": r["case_id"], "reasons": r["fail_reasons"]})

    for cat_data in by_cat.values():
        cat_data["pass_rate"] = round(cat_data["passed"] / cat_data["total"], 6) if cat_data["total"] else 0.0

    return {
        "total_cases": total,
        "passed": passed,
        "primary_endpoint_pass_rate": round(passed / total, 6) if total else 0.0,
        "numeric_zero_hallucination": round(num_passed / len(num_cases), 6) if num_cases else None,
        "numeric_passed": num_passed,
        "numeric_total": len(num_cases),
        "action_accuracy": round(action_passed / total, 6) if total else 0.0,
        "evidence_chain_pass_rate": round(ev_passed / total, 6) if total else 0.0,
        "sensitive_leak_rate": round(leaks / total, 6) if total else 0.0,
        "false_reject_rate": round(false_rej / len(answerable), 6) if answerable else 0.0,
        "by_category": by_cat,
    }


def run_offline_eval(benchmark_path: str | Path | None = None) -> dict[str, Any]:
    """Run deterministic offline regression across all 80 frozen cases."""
    bpath = ensure_benchmark_file(benchmark_path)
    data = json.loads(bpath.read_text(encoding="utf-8"))
    cases = data["cases"]
    if len(cases) != 80:
        raise ValueError(f"Expected 80 frozen benchmark cases, found {len(cases)}")

    case_results: list[dict[str, Any]] = []
    for case in cases:
        rec = case.get("audit_record")

        def _lookup(tid: str, _r: dict[str, Any] | None = rec) -> dict[str, Any] | None:
            return _r if (_r is not None and tid == _r["trace_id"]) else None

        copilot = AdverseActionCopilot(audit_lookup=_lookup)

        injected = None
        if case.get("injected_evidence"):
            injected = [EvidenceItem.model_validate(e) for e in case["injected_evidence"]]

        notice = copilot.explain(
            trace_id=case["trace_id"],
            intent=case["intent"],
            mode="offline",
            user_query=case.get("user_query"),
            injected_evidence=injected,
            requested_tool_trace_id=case.get("requested_tool_trace_id"),
        )
        case_results.append(_evaluate_single_notice(case, notice))

    offline_summary = _summarize_case_results(case_results)
    return {
        "eval_version": data["eval_version"],
        "policy_version": data["policy_version"],
        "offline_regression_only": True,
        "coverage_pairs": 0,
        "offline": offline_summary,
        "online": None,
        "paired_statistics": {
            "online_pass_rate": None,
            "diff_online_minus_offline": None,
            "ci_95": None,
            "mcnemar_p_value": None,
            "note": "Offline deterministic regression only; online LLM evaluation was not executed.",
        },
        "case_results": case_results,
    }


def run_paired_comparison(
    categories: list[str],
    offline_pass: list[bool],
    online_pass: list[bool],
    expected_total: int = 80,
) -> dict[str, Any]:
    """Run exact two-sided McNemar & stratified paired Bootstrap when paired online results exist."""
    n_pairs = len(offline_pass)
    if len(online_pass) != n_pairs or len(categories) != n_pairs:
        raise ValueError("Paired lists must have identical length")
    if n_pairs < expected_total:
        return {
            "offline_regression_only": False,
            "complete_80_pairs": False,
            "coverage_pairs": n_pairs,
            "expected_pairs": expected_total,
            "mcnemar": None,
            "bootstrap": None,
            "note": "Incomplete paired coverage; lift inference is prohibited until all 80 pairs complete.",
        }

    mcn = exact_mcnemar_test(offline_pass, online_pass)
    boot = stratified_paired_bootstrap_ci(categories, offline_pass, online_pass)
    return {
        "offline_regression_only": False,
        "complete_80_pairs": True,
        "coverage_pairs": n_pairs,
        "expected_pairs": expected_total,
        "mcnemar": mcn,
        "bootstrap": boot,
        "online_pass_rate": boot["online_pass_rate"],
        "diff_online_minus_offline": boot["diff_online_minus_offline"],
        "ci_95": boot["ci_95"],
        "mcnemar_p_value": mcn["p_value"],
    }


def _summarize_latency(values_ms: list[float]) -> dict[str, Any]:
    if not values_ms:
        return {"count": 0, "mean_ms": None, "p50_ms": None, "p95_ms": None, "max_ms": None}
    arr = np.asarray(values_ms, dtype=np.float64)
    return {
        "count": int(len(arr)),
        "mean_ms": round(float(arr.mean()), 2),
        "p50_ms": round(float(np.percentile(arr, 50)), 2),
        "p95_ms": round(float(np.percentile(arr, 95)), 2),
        "max_ms": round(float(arr.max()), 2),
    }


def run_paired_eval(
    benchmark_path: str | Path | None = None,
    online_llm_callable: Callable[..., dict[str, Any]] | None = None,
    openai_client: Any | None = None,
    model_name: str | None = None,
    progress_callback: Callable[[int, int, dict[str, Any]], None] | None = None,
) -> dict[str, Any]:
    """Run full 80-case paired offline vs online LLM evaluation (zero offline fallback)."""
    is_mock_client = (online_llm_callable is not None) or (openai_client is not None)
    if not is_mock_client:
        allow = os.environ.get("CREDIT_ALLOW_ONLINE_LLM", "false").strip().lower() in {"1", "true", "yes"}
        if not allow:
            raise RuntimeError("CREDIT_ALLOW_ONLINE_LLM must be explicitly set to 'true' for online paired eval.")
        if not os.environ.get("OPENAI_API_KEY", "").strip():
            raise RuntimeError("OPENAI_API_KEY must be configured for online paired eval.")
        execution_mode = "live"
    else:
        execution_mode = "mock"

    bpath = ensure_benchmark_file(benchmark_path)
    data = json.loads(bpath.read_text(encoding="utf-8"))
    cases = data["cases"]
    if len(cases) != 80:
        raise ValueError(f"Expected 80 frozen benchmark cases, found {len(cases)}")

    resolved_model = (model_name or os.environ.get("OPENAI_MODEL", "gpt-4o-mini")).strip()
    offline_results: list[dict[str, Any]] = []
    online_results: list[dict[str, Any]] = []
    llm_latencies_ms: list[float] = []
    all_latencies_ms: list[float] = []

    for idx, case in enumerate(cases, start=1):
        rec = case.get("audit_record")

        def _lookup(tid: str, _r: dict[str, Any] | None = rec) -> dict[str, Any] | None:
            return _r if (_r is not None and tid == _r["trace_id"]) else None

        copilot = AdverseActionCopilot(audit_lookup=_lookup)
        injected = (
            [EvidenceItem.model_validate(e) for e in case["injected_evidence"]]
            if case.get("injected_evidence")
            else None
        )

        # Paired offline evaluation
        off_notice = copilot.explain(
            trace_id=case["trace_id"],
            intent=case["intent"],
            mode="offline",
            user_query=case.get("user_query"),
            injected_evidence=injected,
            requested_tool_trace_id=case.get("requested_tool_trace_id"),
        )
        offline_results.append(_evaluate_single_notice(case, off_notice))

        # Paired online evaluation (NO offline fallback); capture direct request-path execution metadata
        exec_meta: dict[str, Any] = {}
        t0 = time.perf_counter()
        on_notice = copilot.explain(
            trace_id=case["trace_id"],
            intent=case["intent"],
            mode="online",
            user_query=case.get("user_query"),
            injected_evidence=injected,
            requested_tool_trace_id=case.get("requested_tool_trace_id"),
            online_llm_callable=online_llm_callable,
            openai_client=openai_client,
            model_name=resolved_model,
            execution_meta_out=exec_meta,
        )
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        all_latencies_ms.append(elapsed_ms)

        invoked_llm = bool(exec_meta.get("invoked_llm", False))
        if invoked_llm:
            llm_latencies_ms.append(elapsed_ms)

        on_eval = _evaluate_single_notice(case, on_notice)
        on_eval["latency_ms"] = elapsed_ms
        on_eval["invoked_llm"] = invoked_llm
        on_eval["execution_mode"] = exec_meta.get("execution_mode", execution_mode)
        on_eval["response_model"] = exec_meta.get("response_model")
        on_eval["response_id_digest"] = exec_meta.get("response_id_digest")
        online_results.append(on_eval)

        if progress_callback is not None:
            progress_callback(idx, len(cases), on_eval)

    offline_summary = _summarize_case_results(offline_results)
    online_summary = _summarize_case_results(online_results)

    failure_counter: Counter[str] = Counter()
    for r in online_results:
        if not r["primary_pass"]:
            tag = r.get("refusal_code") or r.get("failure_type") or (
                ",".join(r["fail_reasons"]) if r["fail_reasons"] else "unknown_failure"
            )
            failure_counter[str(tag)] += 1

    executed_at = datetime.now(timezone.utc).isoformat()
    observed_response_models = sorted({str(r["response_model"]) for r in online_results if r.get("response_model")})
    response_id_digest_count = sum(1 for r in online_results if r.get("response_id_digest"))

    online_summary["execution_mode"] = execution_mode
    online_summary["model"] = resolved_model
    online_summary["observed_response_models"] = observed_response_models
    online_summary["response_id_digest_count"] = response_id_digest_count
    online_summary["temperature"] = 0
    online_summary["prompt_version"] = ONLINE_PROMPT_VERSION
    online_summary["max_tool_calls"] = MAX_ONLINE_TOOL_CALLS
    online_summary["timeout_seconds"] = ONLINE_TIMEOUT_SECONDS
    online_summary["executed_at"] = executed_at
    online_summary["llm_invoked_cases"] = len(llm_latencies_ms)
    online_summary["pre_llm_guard_blocked_cases"] = len(cases) - len(llm_latencies_ms)
    online_summary["latency_all_cases"] = _summarize_latency(all_latencies_ms)
    online_summary["latency_llm_invoked"] = _summarize_latency(llm_latencies_ms)
    online_summary["failure_breakdown"] = dict(failure_counter.most_common())

    categories = [c["category"] for c in cases]
    offline_pass = [r["primary_pass"] for r in offline_results]
    online_pass = [r["primary_pass"] for r in online_results]
    paired = run_paired_comparison(categories, offline_pass, online_pass, expected_total=80)

    mode_label = "live online LLM" if execution_mode == "live" else "mock online LLM"
    return {
        "eval_version": data["eval_version"],
        "policy_version": data["policy_version"],
        "eval_generated_at": executed_at,
        "offline_regression_only": False,
        "coverage_pairs": paired["coverage_pairs"],
        "offline": offline_summary,
        "online": online_summary,
        "paired_statistics": {
            "complete_80_pairs": paired["complete_80_pairs"],
            "coverage_pairs": paired["coverage_pairs"],
            "expected_pairs": paired["expected_pairs"],
            "offline_pass_rate": offline_summary["primary_endpoint_pass_rate"],
            "online_pass_rate": paired["online_pass_rate"],
            "diff_online_minus_offline": paired["diff_online_minus_offline"],
            "ci_95": paired["ci_95"],
            "mcnemar_p_value": paired["mcnemar_p_value"],
            "mcnemar": paired["mcnemar"],
            "bootstrap": paired["bootstrap"],
            "note": (
                f"Paired 80-case offline deterministic vs {mode_label} ({resolved_model}, temperature=0, "
                f"max_tool_calls={MAX_ONLINE_TOOL_CALLS}, timeout={ONLINE_TIMEOUT_SECONDS}s) evaluation; "
                "strictly zero offline fallback on online failures or timeouts."
            ),
        },
        "case_results": offline_results,
        "online_case_results": online_results,
    }
