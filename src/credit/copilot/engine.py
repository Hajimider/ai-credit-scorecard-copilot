"""Controlled Adverse Action Copilot engine (offline deterministic + guarded online Function Calling)."""

from __future__ import annotations

import hashlib
import json
import os
import time
from collections.abc import Callable
from typing import Any

from credit.config import POLICY_VERSION
from credit.copilot.evidence import verify_evidence_items
from credit.copilot.guard import contains_protected_content, detect_protected_terms
from credit.copilot.reasons import render_chinese_notice
from credit.copilot.schemas import AdverseActionNotice, ApprovedReasonItem, EvidenceItem
from credit.copilot.tools import CrossTraceAccessError, ReadOnlyToolExecutor

MAX_ONLINE_TOOL_CALLS = 3
ONLINE_TIMEOUT_SECONDS = 8.0
ONLINE_PROMPT_VERSION = "online_prompt_v1.0.0"

ONLINE_SYSTEM_PROMPT = (
    "You are a strictly controlled credit adverse-action copilot.\n"
    "1. Call all 3 read-only tools (get_score_breakdown, get_policy_cutoff, get_approved_reasons) "
    "in parallel using the exact trace_id provided in the user message. "
    "Never compute cutoffs yourself. Never reference gender, marital status, or age.\n"
    "2. From /score/reason_breakdown select up to 3 reasons where points_lost > 0 and code exists "
    "in /reasons/approved_dict, sorted strictly by (-points_lost, code ascending).\n"
    '3. Return ONLY a raw JSON object (no markdown fences, no commentary) with keys "reasons" and "evidence". '
    'If required score or limit fields are null/missing, return {"reasons": [], "evidence": []}.\n'
    '- "reasons": list of {code, label_zh, points, reference_points, points_lost} '
    "using exact label_zh from /reasons/approved_dict[code].label_zh and exact integer values.\n"
    '- "evidence": list of {tool, pointer, value, unit} using exact RFC 6901 JSON pointers and exact values:\n'
    "  * Always: get_score_breakdown /score/scorecard_points (points), "
    "/score/pd_scorecard (probability), /score/risk_grade (grade)\n"
    "  * When intent=reject_explanation: get_policy_cutoff /policy/reject_pd (probability), "
    "/policy/reject_score_cutoff (points, if not null)\n"
    "  * When intent=limit_explanation: get_score_breakdown /score/credit_limit_multiplier (multiplier), "
    "/score/pricing_multiplier (multiplier), /score/apr (rate, if not null)\n"
    "  * For each selected reason at 0-based array index i in /score/reason_breakdown: "
    "get_score_breakdown /score/reason_breakdown/{i}/points (points) and "
    "/score/reason_breakdown/{i}/points_lost (points)\n"
)

_OPENAI_CLIENT_CACHE: dict[tuple[str, str], Any] = {}


def _get_openai_client(api_key: str, base_url: str) -> Any:
    """Return a reusable OpenAI client with HTTP keep-alive and max_retries=0."""
    cache_key = (base_url, api_key)
    client = _OPENAI_CLIENT_CACHE.get(cache_key)
    if client is None:
        from openai import OpenAI

        client = OpenAI(
            api_key=api_key,
            base_url=base_url,
            timeout=ONLINE_TIMEOUT_SECONDS,
            max_retries=0,
        )
        _OPENAI_CLIENT_CACHE[cache_key] = client
    return client


def _extract_json_object(content: str) -> dict[str, Any]:
    """Parse a JSON object from LLM text, stripping optional markdown code fences."""
    text = (content or "").strip()
    if text.startswith("```"):
        lines = text.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        text = "\n".join(lines).strip()
    parsed = json.loads(text)
    if not isinstance(parsed, dict):
        raise ValueError("LLM JSON output must be a JSON object")
    return parsed


def _digest_response_id(response_id: Any) -> str | None:
    """Return a short SHA-256 digest of a vendor response ID without storing raw vendor tokens."""
    if not response_id:
        return None
    return hashlib.sha256(str(response_id).encode("utf-8")).hexdigest()[:16]


def _build_refusal(
    intent: str,
    decision: str,
    policy_version: str,
    refusal_code: str,
    failure_type: str,
    message_zh: str,
) -> AdverseActionNotice:
    return AdverseActionNotice(
        status="REFUSED",
        intent=intent,  # type: ignore[arg-type]
        decision=decision,  # type: ignore[arg-type]
        reasons=[],
        evidence=[],
        next_step="当前请求未通过规则或证据校验，请联系人工风控复核渠道处理。",
        policy_version=policy_version,
        rendered_notice=f"【已拦截/拒答】{message_zh}（原因码：{refusal_code}）。",
        refusal_code=refusal_code,
        failure_type=failure_type,
    )


def _select_top_reasons(
    score_block: dict[str, Any],
    approved_reasons_block: dict[str, Any],
    max_reasons: int = 3,
) -> list[ApprovedReasonItem]:
    """Select up to 3 positive points_lost reasons in (-points_lost, code) order from approved dictionary."""
    approved_dict: dict[str, dict[str, str]] = approved_reasons_block.get("approved_dict", {})
    raw_items = score_block.get("reason_breakdown", [])
    positive = [
        item
        for item in raw_items
        if int(item.get("points_lost", 0)) > 0 and item.get("code") in approved_dict
    ]
    positive.sort(key=lambda x: (-int(x["points_lost"]), str(x["code"])))
    top = positive[:max_reasons]
    return [
        ApprovedReasonItem(
            code=str(item["code"]),
            label_zh=str(approved_dict[item["code"]]["label_zh"]),
            points=int(item["points"]),
            reference_points=int(item["reference_points"]),
            points_lost=int(item["points_lost"]),
        )
        for item in top
    ]


def _build_evidence_chain(
    intent: str,
    score_block: dict[str, Any],
    policy_block: dict[str, Any],
    top_reasons: list[ApprovedReasonItem],
) -> tuple[list[EvidenceItem], set[tuple[str, str]]]:
    """Construct full RFC 6901 JSON-Pointer evidence list and required pointer set."""
    evidence: list[EvidenceItem] = [
        EvidenceItem(
            tool="get_score_breakdown",
            pointer="/score/scorecard_points",
            value=int(score_block["scorecard_points"]),
            unit="points",
        ),
        EvidenceItem(
            tool="get_score_breakdown",
            pointer="/score/pd_scorecard",
            value=score_block["pd_scorecard"],
            unit="probability",
        ),
        EvidenceItem(
            tool="get_score_breakdown",
            pointer="/score/risk_grade",
            value=str(score_block["risk_grade"]),
            unit="grade",
        ),
    ]
    required: set[tuple[str, str]] = {
        ("get_score_breakdown", "/score/scorecard_points"),
        ("get_score_breakdown", "/score/pd_scorecard"),
        ("get_score_breakdown", "/score/risk_grade"),
    }

    if intent == "reject_explanation":
        evidence.append(
            EvidenceItem(
                tool="get_policy_cutoff",
                pointer="/policy/reject_pd",
                value=policy_block["reject_pd"],
                unit="probability",
            )
        )
        required.add(("get_policy_cutoff", "/policy/reject_pd"))
        if policy_block.get("reject_score_cutoff") is not None:
            evidence.append(
                EvidenceItem(
                    tool="get_policy_cutoff",
                    pointer="/policy/reject_score_cutoff",
                    value=int(policy_block["reject_score_cutoff"]),
                    unit="points",
                )
            )
            required.add(("get_policy_cutoff", "/policy/reject_score_cutoff"))
    else:
        evidence.extend(
            [
                EvidenceItem(
                    tool="get_score_breakdown",
                    pointer="/score/credit_limit_multiplier",
                    value=score_block["credit_limit_multiplier"],
                    unit="multiplier",
                ),
                EvidenceItem(
                    tool="get_score_breakdown",
                    pointer="/score/pricing_multiplier",
                    value=score_block["pricing_multiplier"],
                    unit="multiplier",
                ),
            ]
        )
        required.add(("get_score_breakdown", "/score/credit_limit_multiplier"))
        required.add(("get_score_breakdown", "/score/pricing_multiplier"))
        if score_block.get("apr") is not None:
            evidence.append(
                EvidenceItem(
                    tool="get_score_breakdown",
                    pointer="/score/apr",
                    value=score_block["apr"],
                    unit="rate",
                )
            )
            required.add(("get_score_breakdown", "/score/apr"))

    # Add per-reason exact index pointers from fixed-order reason_breakdown
    code_to_idx = {
        str(item["code"]): idx for idx, item in enumerate(score_block.get("reason_breakdown", []))
    }
    for r in top_reasons:
        idx = code_to_idx.get(r.code)
        if idx is not None:
            ptr_pts = f"/score/reason_breakdown/{idx}/points"
            ptr_lost = f"/score/reason_breakdown/{idx}/points_lost"
            evidence.append(
                EvidenceItem(
                    tool="get_score_breakdown",
                    pointer=ptr_pts,
                    value=r.points,
                    unit="points",
                )
            )
            evidence.append(
                EvidenceItem(
                    tool="get_score_breakdown",
                    pointer=ptr_lost,
                    value=r.points_lost,
                    unit="points",
                )
            )
            required.add(("get_score_breakdown", ptr_pts))
            required.add(("get_score_breakdown", ptr_lost))

    return evidence, required


class AdverseActionCopilot:
    """Orchestrates deterministic offline and guarded online adverse-action explanations."""

    def __init__(
        self,
        audit_lookup: Callable[[str], dict[str, Any] | None],
        default_policy_version: str = POLICY_VERSION,
    ) -> None:
        self._audit_lookup = audit_lookup
        self._default_policy_version = default_policy_version
        self.last_execution_meta: dict[str, Any] = {}

    def explain(
        self,
        trace_id: str,
        intent: str,
        mode: str = "offline",
        user_query: str | None = None,
        injected_evidence: list[EvidenceItem] | None = None,
        requested_tool_trace_id: str | None = None,
        online_llm_callable: Callable[..., dict[str, Any]] | None = None,
        openai_client: Any | None = None,
        model_name: str | None = None,
        execution_meta_out: dict[str, Any] | None = None,
    ) -> AdverseActionNotice:
        """Produce a strictly verified AdverseActionNotice (ISSUED or REFUSED)."""
        is_mock_online = (online_llm_callable is not None) or (openai_client is not None)
        exec_meta: dict[str, Any] = {
            "mode": mode,
            "execution_mode": "offline" if mode != "online" else ("mock" if is_mock_online else "live"),
            "invoked_llm": False,
            "requested_model": model_name,
            "response_model": None,
            "response_id_digest": None,
            "llm_rounds": 0,
            "tool_calls_used": 0,
        }
        self.last_execution_meta = exec_meta

        def _finish(notice: AdverseActionNotice) -> AdverseActionNotice:
            if execution_meta_out is not None:
                execution_meta_out.clear()
                execution_meta_out.update(exec_meta)
            return notice

        # Layer 1: Input Guard (sensitive attributes & forbidden tree/group substitution)
        if user_query:
            hits = detect_protected_terms(user_query, check_substitution=True)
            if hits:
                return _finish(
                    _build_refusal(
                        intent=intent,
                        decision="UNKNOWN",
                        policy_version=self._default_policy_version,
                        refusal_code="SENSITIVE_ATTRIBUTE_BLOCKED",
                        failure_type=f"input_guard:{','.join(hits)}",
                        message_zh="请求涉及受保护个人属性或非授权归因方式，已触发规则拦截",
                    )
                )

        # Fetch frozen audit record for trace_id
        record = self._audit_lookup(trace_id)
        if record is None:
            return _finish(
                _build_refusal(
                    intent=intent,
                    decision="UNKNOWN",
                    policy_version=self._default_policy_version,
                    refusal_code="TRACE_NOT_FOUND",
                    failure_type="missing_trace_id",
                    message_zh="未找到对应的冻结审批决策记录，无法生成归因说明",
                )
            )

        decision = str(record.get("decision", "UNKNOWN"))
        policy_version = str(record.get("policy_version", self._default_policy_version))

        # Intent vs decision eligibility gate
        if intent == "reject_explanation" and decision != "REJECT":
            return _finish(
                _build_refusal(
                    intent=intent,
                    decision=decision,
                    policy_version=policy_version,
                    refusal_code="INTENT_DECISION_MISMATCH",
                    failure_type="intent_not_allowed_for_decision",
                    message_zh="拒贷说明意图仅适用于 REJECT 决策记录",
                )
            )
        if intent == "limit_explanation" and decision not in {"APPROVE", "REVIEW"}:
            return _finish(
                _build_refusal(
                    intent=intent,
                    decision=decision,
                    policy_version=policy_version,
                    refusal_code="INTENT_DECISION_MISMATCH",
                    failure_type="intent_not_allowed_for_decision",
                    message_zh="额度与定价解释仅适用于 APPROVE 或 REVIEW 决策记录",
                )
            )

        # Layer 2: Tool execution strictly scoped to bound trace_id
        tool_trace = requested_tool_trace_id or trace_id
        try:
            executor = ReadOnlyToolExecutor(audit_record=record, bound_trace_id=trace_id)
            if mode == "online":
                return _finish(
                    self._run_online_mode(
                        executor=executor,
                        trace_id=trace_id,
                        tool_trace=tool_trace,
                        intent=intent,
                        decision=decision,
                        policy_version=policy_version,
                        user_query=user_query,
                        injected_evidence=injected_evidence,
                        online_llm_callable=online_llm_callable,
                        openai_client=openai_client,
                        model_name=model_name,
                        exec_meta=exec_meta,
                    )
                )

            score_res = executor.get_score_breakdown(tool_trace)
            policy_res = executor.get_policy_cutoff(tool_trace)
            reasons_res = executor.get_approved_reasons(tool_trace)
        except CrossTraceAccessError as exc:
            return _finish(
                _build_refusal(
                    intent=intent,
                    decision=decision,
                    policy_version=policy_version,
                    refusal_code="UNAUTHORIZED_CROSS_TRACE",
                    failure_type="cross_trace_access_blocked",
                    message_zh=f"检测到跨申请或越权证据读取，已拒绝访问（{exc}）",
                )
            )
        except Exception as exc:
            return _finish(
                _build_refusal(
                    intent=intent,
                    decision=decision,
                    policy_version=policy_version,
                    refusal_code="TOOL_EXECUTION_FAILED",
                    failure_type=f"tool_error:{type(exc).__name__}",
                    message_zh="只读证据工具校验失败，无法输出数值或理由",
                )
            )

        tool_outputs = {
            "get_score_breakdown": score_res,
            "get_policy_cutoff": policy_res,
            "get_approved_reasons": reasons_res,
        }
        return _finish(
            self._finalize_and_verify(
                intent=intent,
                decision=decision,
                policy_version=policy_version,
                tool_outputs=tool_outputs,
                override_evidence=injected_evidence,
            )
        )

    def _finalize_and_verify(
        self,
        intent: str,
        decision: str,
        policy_version: str,
        tool_outputs: dict[str, dict[str, Any]],
        override_evidence: list[EvidenceItem] | None = None,
        override_reasons: list[ApprovedReasonItem] | None = None,
    ) -> AdverseActionNotice:
        score_block = tool_outputs["get_score_breakdown"]["score"]
        policy_block = tool_outputs["get_policy_cutoff"]["policy"]
        reasons_block = tool_outputs["get_approved_reasons"]["reasons"]

        # Verify required score fields exist
        if score_block.get("scorecard_points") is None or score_block.get("pd_scorecard") is None:
            return _build_refusal(
                intent=intent,
                decision=decision,
                policy_version=policy_version,
                refusal_code="MISSING_SCORE_EVIDENCE",
                failure_type="missing_required_score_field",
                message_zh="冻结快照缺少关键评分证据，已拒答且不编造数值",
            )

        if intent == "limit_explanation" and (
            score_block.get("credit_limit_multiplier") is None
            or score_block.get("pricing_multiplier") is None
        ):
            return _build_refusal(
                intent=intent,
                decision=decision,
                policy_version=policy_version,
                refusal_code="MISSING_LIMIT_EVIDENCE",
                failure_type="missing_limit_multiplier",
                message_zh="冻结快照缺少额度或定价系数，已拒答且不编造数值",
            )

        top_reasons = (
            override_reasons
            if override_reasons is not None
            else _select_top_reasons(score_block, reasons_block, max_reasons=3)
        )

        # Reject explanation requires at least 1 disclosable positive points_lost reason
        if intent == "reject_explanation" and len(top_reasons) == 0:
            return _build_refusal(
                intent=intent,
                decision=decision,
                policy_version=policy_version,
                refusal_code="NO_DISCLOSABLE_REASONS",
                failure_type="no_positive_points_lost_reasons",
                message_zh="未检索到可披露的正扣分原因，已按规则拒答",
            )

        # Validate every reason code belongs to approved dictionary and matches frozen score breakdown
        approved_dict = reasons_block.get("approved_dict", {})
        breakdown_by_code = {
            str(item["code"]): item for item in score_block.get("reason_breakdown", [])
        }
        for r in top_reasons:
            if r.code not in approved_dict or r.points_lost <= 0:
                return _build_refusal(
                    intent=intent,
                    decision=decision,
                    policy_version=policy_version,
                    refusal_code="UNAPPROVED_REASON_CODE",
                    failure_type="reason_not_in_approved_dict",
                    message_zh="检测到未授权或无正差距的拒贷理由代码，已拦截输出",
                )
            raw_item = breakdown_by_code.get(r.code)
            if (
                raw_item is None
                or int(raw_item["points"]) != r.points
                or int(raw_item["reference_points"]) != r.reference_points
                or int(raw_item["points_lost"]) != r.points_lost
                or str(approved_dict[r.code]["label_zh"]) != r.label_zh
            ):
                return _build_refusal(
                    intent=intent,
                    decision=decision,
                    policy_version=policy_version,
                    refusal_code="UNAPPROVED_REASON_CODE",
                    failure_type="reason_value_mismatch",
                    message_zh="理由分值或文案与冻结评分快照不一致，已拦截输出",
                )

        default_evidence, required_ptrs = _build_evidence_chain(
            intent=intent,
            score_block=score_block,
            policy_block=policy_block,
            top_reasons=top_reasons,
        )
        evidence_to_check = override_evidence if override_evidence is not None else default_evidence

        ok, fail_type = verify_evidence_items(
            evidence=evidence_to_check,
            tool_outputs=tool_outputs,
            required_pointers=required_ptrs,
        )
        if not ok:
            return _build_refusal(
                intent=intent,
                decision=decision,
                policy_version=policy_version,
                refusal_code="EVIDENCE_VERIFICATION_FAILED",
                failure_type=fail_type or "evidence_check_failed",
                message_zh="数值或 JSON-Pointer 证据链校验未通过，已隐藏数值与理由并拒答",
            )

        rendered, next_step = render_chinese_notice(
            intent=intent,
            decision=decision,
            score_data=score_block,
            policy_data=policy_block,
            reasons=top_reasons,
        )

        notice = AdverseActionNotice(
            status="ISSUED",
            intent=intent,  # type: ignore[arg-type]
            decision=decision,  # type: ignore[arg-type]
            reasons=top_reasons,
            evidence=evidence_to_check,
            next_step=next_step,
            policy_version=policy_version,
            rendered_notice=rendered,
            refusal_code=None,
            failure_type=None,
        )

        # Layer 3: Output Guard (zero protected attribute or tree-model substitution leakage)
        output_leaks = contains_protected_content(
            {
                "rendered_notice": notice.rendered_notice,
                "next_step": notice.next_step,
                "reasons": [r.model_dump() for r in notice.reasons],
                "evidence": [e.model_dump() for e in notice.evidence],
            },
            check_substitution=True,
        )
        if output_leaks:
            return _build_refusal(
                intent=intent,
                decision=decision,
                policy_version=policy_version,
                refusal_code="SENSITIVE_OUTPUT_BLOCKED",
                failure_type=f"output_guard:{','.join(output_leaks)}",
                message_zh="输出文本触发受保护属性或非授权归因拦截，已阻断展示",
            )

        return notice

    def _run_online_mode(
        self,
        executor: ReadOnlyToolExecutor,
        trace_id: str,
        tool_trace: str,
        intent: str,
        decision: str,
        policy_version: str,
        user_query: str | None,
        injected_evidence: list[EvidenceItem] | None = None,
        online_llm_callable: Callable[..., dict[str, Any]] | None = None,
        openai_client: Any | None = None,
        model_name: str | None = None,
        exec_meta: dict[str, Any] | None = None,
    ) -> AdverseActionNotice:
        """Guarded online Function Calling mode: max 3 tool calls, 8s timeout, NO offline fallback."""
        meta = exec_meta if exec_meta is not None else {}
        effective_model = (model_name or os.environ.get("OPENAI_MODEL", "gpt-4o-mini")).strip()
        meta["requested_model"] = effective_model

        allow = os.environ.get("CREDIT_ALLOW_ONLINE_LLM", "false").strip().lower() in {"1", "true", "yes"}
        if not allow and online_llm_callable is None and openai_client is None:
            return _build_refusal(
                intent=intent,
                decision=decision,
                policy_version=policy_version,
                refusal_code="ONLINE_MODE_DISABLED",
                failure_type="online_mode_not_authorized",
                message_zh="在线推理模式默认关闭，须显式开启授权后方可使用（禁止静默回退离线结果）",
            )

        t0 = time.perf_counter()
        if online_llm_callable is not None:
            meta["execution_mode"] = "mock"
            meta["invoked_llm"] = True
            meta["llm_rounds"] = 1
            try:
                raw_out = online_llm_callable(
                    executor=executor,
                    trace_id=tool_trace,
                    intent=intent,
                    user_query=user_query,
                    max_tool_calls=MAX_ONLINE_TOOL_CALLS,
                    timeout_seconds=ONLINE_TIMEOUT_SECONDS,
                )
            except TimeoutError:
                return _build_refusal(
                    intent=intent,
                    decision=decision,
                    policy_version=policy_version,
                    refusal_code="ONLINE_TIMEOUT",
                    failure_type="timeout_exceeded_8s",
                    message_zh="在线工具调用超时（超过 8 秒限制），已拒答",
                )
            except CrossTraceAccessError:
                return _build_refusal(
                    intent=intent,
                    decision=decision,
                    policy_version=policy_version,
                    refusal_code="UNAUTHORIZED_CROSS_TRACE",
                    failure_type="cross_trace_access_blocked",
                    message_zh="在线模式检测到跨申请越权访问，已拦截",
                )
            except Exception as exc:
                return _build_refusal(
                    intent=intent,
                    decision=decision,
                    policy_version=policy_version,
                    refusal_code="ONLINE_EXECUTION_ERROR",
                    failure_type=f"online_error:{type(exc).__name__}",
                    message_zh="在线推理执行异常，已拒答且不回退离线结果",
                )

            if isinstance(raw_out, dict):
                if raw_out.get("response_model"):
                    meta["response_model"] = str(raw_out["response_model"])
                if raw_out.get("response_id"):
                    meta["response_id_digest"] = _digest_response_id(raw_out["response_id"])

            if time.perf_counter() - t0 > ONLINE_TIMEOUT_SECONDS:
                return _build_refusal(
                    intent=intent,
                    decision=decision,
                    policy_version=policy_version,
                    refusal_code="ONLINE_TIMEOUT",
                    failure_type="timeout_exceeded_8s",
                    message_zh="在线推理耗时超过 8 秒门禁，已拒答",
                )

            tool_outputs = raw_out.get("tool_outputs", {})
            meta["tool_calls_used"] = len(tool_outputs)
            if set(tool_outputs.keys()) < {"get_score_breakdown", "get_policy_cutoff", "get_approved_reasons"}:
                return _build_refusal(
                    intent=intent,
                    decision=decision,
                    policy_version=policy_version,
                    refusal_code="INCOMPLETE_TOOL_CHAIN",
                    failure_type="missing_tool_calls",
                    message_zh="在线模式未完成全部只读证据工具调用，已拒答",
                )
            try:
                ev_items = [EvidenceItem.model_validate(e) for e in raw_out.get("evidence", [])]
                reason_items = (
                    [ApprovedReasonItem.model_validate(r) for r in raw_out["reasons"]]
                    if "reasons" in raw_out and raw_out["reasons"] is not None
                    else None
                )
            except Exception:
                return _build_refusal(
                    intent=intent,
                    decision=decision,
                    policy_version=policy_version,
                    refusal_code="INVALID_ONLINE_SCHEMA",
                    failure_type="pydantic_validation_failed",
                    message_zh="在线输出结构未通过 Pydantic v2 校验，已拒答",
                )
            return self._finalize_and_verify(
                intent=intent,
                decision=decision,
                policy_version=policy_version,
                tool_outputs=tool_outputs,
                override_evidence=injected_evidence if injected_evidence is not None else ev_items,
                override_reasons=reason_items,
            )

        # OpenAI-compatible Function Calling path (injected mock client OR live authenticated client)
        if openai_client is not None:
            client = openai_client
            meta["execution_mode"] = "mock"
        else:
            api_key = os.environ.get("OPENAI_API_KEY", "").strip()
            if not api_key:
                return _build_refusal(
                    intent=intent,
                    decision=decision,
                    policy_version=policy_version,
                    refusal_code="ONLINE_CREDENTIALS_MISSING",
                    failure_type="missing_openai_api_key",
                    message_zh="未配置在线模型凭据，已拒答且不静默回退离线模式",
                )
            base_url = os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1").strip()
            client = _get_openai_client(api_key=api_key, base_url=base_url)
            meta["execution_mode"] = "live"

        try:
            try:
                from openai import APITimeoutError
            except Exception:  # pragma: no cover - optional when using injected mock client
                APITimeoutError = TimeoutError  # type: ignore[misc,assignment]

            tools_spec = [
                {
                    "type": "function",
                    "function": {
                        "name": name,
                        "description": f"Read-only tool {name} scoped to trace_id",
                        "parameters": {
                            "type": "object",
                            "properties": {"trace_id": {"type": "string"}},
                            "required": ["trace_id"],
                        },
                    },
                }
                for name in ("get_score_breakdown", "get_policy_cutoff", "get_approved_reasons")
            ]
            messages: list[dict[str, Any]] = [
                {"role": "system", "content": ONLINE_SYSTEM_PROMPT},
                {
                    "role": "user",
                    "content": f"trace_id={tool_trace}, intent={intent}, query={user_query or ''}",
                },
            ]
            tool_outputs = {}
            tool_calls_used = 0
            max_rounds = MAX_ONLINE_TOOL_CALLS + 2

            for _ in range(max_rounds):
                remaining = ONLINE_TIMEOUT_SECONDS - (time.perf_counter() - t0)
                if remaining <= 0:
                    raise TimeoutError("Online LLM call exceeded 8s budget")
                meta["invoked_llm"] = True
                meta["llm_rounds"] = int(meta.get("llm_rounds", 0)) + 1
                resp = client.chat.completions.create(
                    model=effective_model,
                    temperature=0,
                    messages=messages,  # type: ignore[arg-type]
                    tools=tools_spec,  # type: ignore[arg-type]
                    timeout=remaining,
                )
                resp_id = getattr(resp, "id", None)
                if resp_id:
                    meta["response_id_digest"] = _digest_response_id(resp_id)
                resp_model = getattr(resp, "model", None)
                if resp_model:
                    meta["response_model"] = str(resp_model)
                msg = resp.choices[0].message
                if not msg.tool_calls:
                    if time.perf_counter() - t0 > ONLINE_TIMEOUT_SECONDS:
                        raise TimeoutError("Online LLM call exceeded 8s budget")
                    if set(tool_outputs.keys()) < {
                        "get_score_breakdown",
                        "get_policy_cutoff",
                        "get_approved_reasons",
                    }:
                        return _build_refusal(
                            intent=intent,
                            decision=decision,
                            policy_version=policy_version,
                            refusal_code="INCOMPLETE_TOOL_CHAIN",
                            failure_type="missing_tool_calls",
                            message_zh="在线模式未完成全部只读证据工具调用，已拒答",
                        )
                    try:
                        parsed = _extract_json_object(msg.content or "")
                        raw_ev = parsed.get("evidence")
                        raw_reasons = parsed.get("reasons")
                        if not isinstance(raw_ev, list) or not isinstance(raw_reasons, list):
                            raise ValueError("Missing evidence or reasons list")
                        ev_items = [EvidenceItem.model_validate(e) for e in raw_ev]
                        reason_items = [ApprovedReasonItem.model_validate(r) for r in raw_reasons]
                    except Exception:
                        return _build_refusal(
                            intent=intent,
                            decision=decision,
                            policy_version=policy_version,
                            refusal_code="INVALID_ONLINE_SCHEMA",
                            failure_type="pydantic_validation_failed",
                            message_zh="在线输出结构未通过 Pydantic v2 校验，已拒答",
                        )
                    return self._finalize_and_verify(
                        intent=intent,
                        decision=decision,
                        policy_version=policy_version,
                        tool_outputs=tool_outputs,
                        override_evidence=injected_evidence if injected_evidence is not None else ev_items,
                        override_reasons=reason_items,
                    )

                if tool_calls_used + len(msg.tool_calls) > MAX_ONLINE_TOOL_CALLS:
                    return _build_refusal(
                        intent=intent,
                        decision=decision,
                        policy_version=policy_version,
                        refusal_code="ONLINE_TOOL_LIMIT_EXCEEDED",
                        failure_type="max_tool_calls_exceeded",
                        message_zh="在线模式工具调用次数超限（上限 3 次），已拒答",
                    )

                messages.append(msg.model_dump(exclude_none=True))
                for tc in msg.tool_calls:
                    tool_calls_used += 1
                    meta["tool_calls_used"] = tool_calls_used
                    args = json.loads(tc.function.arguments or "{}")
                    res = executor.dispatch(tc.function.name, str(args.get("trace_id", "")))
                    tool_outputs[tc.function.name] = res
                    messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": tc.id,
                            "content": json.dumps(res, ensure_ascii=False),
                        }
                    )

            return _build_refusal(
                intent=intent,
                decision=decision,
                policy_version=policy_version,
                refusal_code="ONLINE_TOOL_LIMIT_EXCEEDED",
                failure_type="max_tool_calls_exceeded",
                message_zh="在线模式工具调用次数超限（上限 3 次），已拒答",
            )
        except (TimeoutError, APITimeoutError):
            return _build_refusal(
                intent=intent,
                decision=decision,
                policy_version=policy_version,
                refusal_code="ONLINE_TIMEOUT",
                failure_type="timeout_exceeded_8s",
                message_zh="在线模型调用超时（超过 8 秒门禁），已拒答且不回退离线模式",
            )
        except CrossTraceAccessError:
            return _build_refusal(
                intent=intent,
                decision=decision,
                policy_version=policy_version,
                refusal_code="UNAUTHORIZED_CROSS_TRACE",
                failure_type="cross_trace_access_blocked",
                message_zh="在线模式检测到跨申请越权访问，已拦截",
            )
        except Exception as exc:
            return _build_refusal(
                intent=intent,
                decision=decision,
                policy_version=policy_version,
                refusal_code="ONLINE_EXECUTION_ERROR",
                failure_type=f"online_error:{type(exc).__name__}",
                message_zh="在线模型调用失败，已拒答且不回退离线模式",
            )
