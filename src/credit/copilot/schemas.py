"""Strict Pydantic v2 schemas for Controlled Adverse Action Copilot."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class EvidenceItem(BaseModel):
    model_config = ConfigDict(extra="forbid")

    tool: Literal["get_score_breakdown", "get_policy_cutoff", "get_approved_reasons"]
    pointer: str = Field(..., min_length=1, pattern=r"^/.*")
    value: int | float | str | None
    unit: Literal["points", "probability", "multiplier", "rate", "currency", "count", "code", "grade"]


class ApprovedReasonItem(BaseModel):
    model_config = ConfigDict(extra="forbid")

    code: str = Field(..., min_length=2)
    label_zh: str = Field(..., min_length=2)
    points: int
    reference_points: int
    points_lost: int = Field(..., ge=1)


class AdverseActionNotice(BaseModel):
    model_config = ConfigDict(extra="forbid")

    status: Literal["ISSUED", "REFUSED"]
    intent: Literal["reject_explanation", "limit_explanation"]
    decision: Literal["APPROVE", "REVIEW", "REJECT", "UNKNOWN"]
    reasons: list[ApprovedReasonItem] = Field(default_factory=list)
    evidence: list[EvidenceItem] = Field(default_factory=list)
    next_step: str
    policy_version: str
    rendered_notice: str
    refusal_code: str | None = None
    failure_type: str | None = None
