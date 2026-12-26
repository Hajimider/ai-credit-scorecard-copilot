"""RFC 6901 JSON-Pointer resolver and strict Decimal evidence verifier."""

from __future__ import annotations

from decimal import Decimal, InvalidOperation
from typing import Any

from credit.copilot.schemas import EvidenceItem

UNIT_COMPATIBLE_TYPES: dict[str, tuple[type, ...]] = {
    "points": (int,),
    "count": (int,),
    "probability": (int, float),
    "multiplier": (int, float),
    "rate": (int, float),
    "currency": (int, float),
    "code": (str,),
    "grade": (str,),
}


class PointerResolutionError(ValueError):
    """Raised when an RFC 6901 JSON Pointer cannot be resolved against the target payload."""


def resolve_json_pointer(document: Any, pointer: str) -> Any:
    """Resolve an RFC 6901 JSON Pointer against a nested dict/list structure."""
    if pointer == "":
        return document
    if not pointer.startswith("/"):
        raise PointerResolutionError(f"RFC 6901 pointer must start with '/': {pointer!r}")

    tokens = pointer.split("/")[1:]
    current = document
    for raw_token in tokens:
        # RFC 6901 unescaping order: ~1 -> /, then ~0 -> ~
        token = raw_token.replace("~1", "/").replace("~0", "~")
        if isinstance(current, dict):
            if token not in current:
                raise PointerResolutionError(f"Key {token!r} not found at pointer {pointer!r}")
            current = current[token]
        elif isinstance(current, list):
            if token == "-" or (len(token) > 1 and token.startswith("0")) or not token.isdigit():
                raise PointerResolutionError(f"Invalid array index {token!r} at pointer {pointer!r}")
            idx = int(token)
            if idx < 0 or idx >= len(current):
                raise PointerResolutionError(f"Array index {idx} out of bounds at pointer {pointer!r}")
            current = current[idx]
        else:
            raise PointerResolutionError(f"Cannot traverse scalar value with token {token!r} at {pointer!r}")
    return current


def _to_exact_decimal(val: int | float | str) -> Decimal:
    try:
        return Decimal(str(val))
    except InvalidOperation as exc:
        raise ValueError(f"Non-decimal numeric value: {val!r}") from exc


def verify_evidence_items(
    evidence: list[EvidenceItem],
    tool_outputs: dict[str, dict[str, Any]],
    required_pointers: set[tuple[str, str]] | None = None,
) -> tuple[bool, str | None]:
    """Verify every EvidenceItem against frozen tool outputs with exact Decimal & type equality.

    Returns (ok, failure_type).
    """
    seen_pointers: set[tuple[str, str]] = set()
    for item in evidence:
        if item.tool not in tool_outputs:
            return False, "MISSING_TOOL_SOURCE"

        payload = tool_outputs[item.tool]
        try:
            actual = resolve_json_pointer(payload, item.pointer)
        except PointerResolutionError:
            return False, "INVALID_EVIDENCE_POINTER"

        # Handle None values explicitly (e.g., unquoted APR or unreachable cutoff)
        if actual is None or item.value is None:
            if actual is not None or item.value is not None:
                return False, "EVIDENCE_VALUE_MISMATCH"
            seen_pointers.add((item.tool, item.pointer))
            continue

        # Reject booleans masquerading as ints
        if isinstance(actual, bool) or isinstance(item.value, bool):
            return False, "EVIDENCE_TYPE_MISMATCH"

        allowed_types = UNIT_COMPATIBLE_TYPES.get(item.unit)
        if allowed_types is None or not isinstance(item.value, allowed_types) or not isinstance(actual, allowed_types):
            return False, "EVIDENCE_TYPE_MISMATCH"

        if item.unit in {"code", "grade"}:
            if str(item.value) != str(actual):
                return False, "EVIDENCE_VALUE_MISMATCH"
        else:
            try:
                d_claim = _to_exact_decimal(item.value)
                d_actual = _to_exact_decimal(actual)
            except ValueError:
                return False, "EVIDENCE_VALUE_MISMATCH"
            if d_claim != d_actual:
                return False, "EVIDENCE_VALUE_MISMATCH"

        seen_pointers.add((item.tool, item.pointer))

    if required_pointers:
        missing = required_pointers - seen_pointers
        if missing:
            return False, "MISSING_REQUIRED_EVIDENCE"

    return True, None
