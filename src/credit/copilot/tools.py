"""Three read-only whitelisted evidence tools scoped strictly to a single trace_id."""

from __future__ import annotations

from typing import Any

from credit.copilot.guard import contains_protected_content


class CrossTraceAccessError(PermissionError):
    """Raised when a tool call attempts to access another trace_id or application."""


class MissingTraceError(KeyError):
    """Raised when the requested trace_id does not exist in the frozen audit store."""


class ReadOnlyToolExecutor:
    """Executes the 3 whitelisted read-only tools strictly scoped to bound_trace_id.

    Root keys are fixed by contract:
    - get_score_breakdown -> {"score": ...}
    - get_policy_cutoff -> {"policy": ...}
    - get_approved_reasons -> {"reasons": ...}
    """

    def __init__(self, audit_record: dict[str, Any], bound_trace_id: str) -> None:
        if audit_record.get("trace_id") != bound_trace_id:
            raise CrossTraceAccessError("Audit record does not match bound trace_id")
        self._record = audit_record
        self._bound_trace_id = bound_trace_id

    def _assert_scope(self, trace_id: str) -> None:
        if trace_id != self._bound_trace_id:
            raise CrossTraceAccessError(
                f"Cross-application/cross-trace read denied: requested {trace_id!r}, bound {self._bound_trace_id!r}"
            )

    def _assert_clean_payload(self, payload: dict[str, Any]) -> dict[str, Any]:
        leaks = contains_protected_content(payload, check_substitution=False)
        if leaks:
            raise ValueError(f"Tool-layer protected attribute guard triggered: {leaks}")
        return payload

    def get_score_breakdown(self, trace_id: str) -> dict[str, Any]:
        self._assert_scope(trace_id)
        ev = self._record["evidence_payload"]
        score_block = dict(ev["score"])
        # Preserve fixed feature order from frozen audit record
        return self._assert_clean_payload({"score": score_block})

    def get_policy_cutoff(self, trace_id: str) -> dict[str, Any]:
        self._assert_scope(trace_id)
        ev = self._record["evidence_payload"]
        return self._assert_clean_payload({"policy": dict(ev["policy"])})

    def get_approved_reasons(self, trace_id: str) -> dict[str, Any]:
        self._assert_scope(trace_id)
        ev = self._record["evidence_payload"]
        return self._assert_clean_payload({"reasons": dict(ev["reasons"])})

    def dispatch(self, tool_name: str, trace_id: str) -> dict[str, Any]:
        if tool_name == "get_score_breakdown":
            return self.get_score_breakdown(trace_id)
        if tool_name == "get_policy_cutoff":
            return self.get_policy_cutoff(trace_id)
        if tool_name == "get_approved_reasons":
            return self.get_approved_reasons(trace_id)
        raise ValueError(f"Unauthorized tool requested: {tool_name!r}")
