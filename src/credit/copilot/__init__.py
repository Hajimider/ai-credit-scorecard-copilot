"""Controlled Adverse Action Copilot: 3-layer sensitive guard, RFC 6901 evidence verifier, read-only tools, and notice renderer."""

from credit.copilot.engine import AdverseActionCopilot
from credit.copilot.evidence import resolve_json_pointer, verify_evidence_items
from credit.copilot.guard import contains_protected_content, detect_protected_terms
from credit.copilot.reasons import build_approved_reason_dict
from credit.copilot.schemas import AdverseActionNotice, ApprovedReasonItem, EvidenceItem
from credit.copilot.tools import ReadOnlyToolExecutor

__all__ = [
    "AdverseActionCopilot",
    "AdverseActionNotice",
    "ApprovedReasonItem",
    "EvidenceItem",
    "ReadOnlyToolExecutor",
    "build_approved_reason_dict",
    "contains_protected_content",
    "detect_protected_terms",
    "resolve_json_pointer",
    "verify_evidence_items",
]
