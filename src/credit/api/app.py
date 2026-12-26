"""FastAPI application exposing /healthz, /v1/credit/score, /v1/copilot/adverse-action, and optional /portal."""

from __future__ import annotations

import hashlib
import os
import time
import uuid
from pathlib import Path
from typing import Any, Literal

from fastapi import FastAPI, Header, HTTPException
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field

from credit.api.audit import (
    AuditConflictError,
    AuditStore,
    AuditWriteError,
    PostgresAuditStore,
    SqliteAuditStore,
)
from credit.api.bundle import ServingBundle
from credit.config import get_project_root
from credit.copilot.engine import AdverseActionCopilot
from credit.copilot.schemas import AdverseActionNotice
from credit.strategy.pricing import evaluate_applicant_pricing


class ScoreRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    application_id: int = Field(..., ge=1)
    feature_version: str = Field(..., min_length=1)
    request_id: str = Field(..., min_length=1, max_length=128)


class ReasonBreakdownItem(BaseModel):
    model_config = ConfigDict(extra="forbid")

    code: str
    feature: str
    bin_id: str
    points: int
    reference_points: int
    points_lost: int


class ScoreResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    trace_id: str
    scorecard_points: int
    base_points: int
    pd_scorecard: float
    pd_lgbm: float
    risk_grade: str
    decision: str
    credit_limit_multiplier: float
    pricing_multiplier: float
    apr: float | None
    expected_value: float
    is_quoted: bool
    policy_version: str
    reason_codes: list[ReasonBreakdownItem]


class AdverseActionRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    trace_id: str = Field(..., min_length=1)
    intent: Literal["reject_explanation", "limit_explanation"]
    mode: Literal["offline", "online"] = "offline"
    user_query: str | None = Field(default=None, max_length=500)


def _request_hash(req: ScoreRequest) -> str:
    raw = f"{req.application_id}|{req.feature_version}"
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def _build_default_audit_store() -> AuditStore:
    db_url = os.environ.get("DATABASE_URL", "").strip()
    if db_url.startswith("postgresql://") or db_url.startswith("postgres://"):
        return PostgresAuditStore(db_url)
    return SqliteAuditStore(":memory:")


def create_app(
    bundle: ServingBundle | None = None,
    audit_store: AuditStore | None = None,
    api_key: str | None = None,
    portal_dir: str | Path | None = None,
) -> FastAPI:
    """Create FastAPI app bound to a verified release bundle and transactional audit store."""
    resolved_bundle = bundle if bundle is not None else ServingBundle.load_latest()
    resolved_bundle.validate_integrity()
    resolved_audit = audit_store if audit_store is not None else _build_default_audit_store()
    configured_key = api_key if api_key is not None else os.environ.get("CREDIT_API_KEY", "").strip()

    copilot = AdverseActionCopilot(
        audit_lookup=resolved_audit.get_by_trace_id,
        default_policy_version=resolved_bundle.policy_version,
    )

    app = FastAPI(
        title="AI Credit Scorecard & Controlled Adverse Action Copilot",
        version="1.0.0",
    )
    app.state.bundle = resolved_bundle
    app.state.audit_store = resolved_audit
    app.state.copilot = copilot

    def _check_auth(x_api_key: str | None) -> None:
        if configured_key and (not x_api_key or x_api_key != configured_key):
            raise HTTPException(status_code=403, detail="Forbidden: invalid or missing API key")

    @app.get("/healthz")
    def healthz() -> dict[str, Any]:
        db_ok = resolved_audit.ping()
        try:
            resolved_bundle.validate_integrity()
            bundle_ok = True
        except Exception:
            bundle_ok = False
        if not db_ok or not bundle_ok:
            raise HTTPException(
                status_code=503,
                detail="Service unhealthy: database or model release version check failed",
            )
        return {
            "status": "ok",
            "mode": resolved_bundle.mode,
            "run_id": resolved_bundle.run_id,
            "feature_version": resolved_bundle.feature_version,
            "policy_version": resolved_bundle.policy_version,
            "reason_dict_version": resolved_bundle.reason_dict_version,
        }

    @app.post("/v1/credit/score", response_model=ScoreResponse)
    def score_application(
        req: ScoreRequest,
        x_api_key: str | None = Header(default=None, alias="X-API-Key"),
    ) -> dict[str, Any]:
        _check_auth(x_api_key)
        t0 = time.perf_counter()

        if req.feature_version != resolved_bundle.feature_version:
            raise HTTPException(
                status_code=422,
                detail=f"Feature version mismatch: requested {req.feature_version}, active {resolved_bundle.feature_version}",
            )

        req_hash = _request_hash(req)
        existing = resolved_audit.get_by_request_id(req.request_id)
        if existing is not None:
            if existing["request_hash"] != req_hash:
                raise HTTPException(
                    status_code=409,
                    detail="Idempotency conflict: request_id already bound to a different request payload",
                )
            return existing["response_payload"]

        row = resolved_bundle.get_application_features(req.application_id)
        if row is None:
            raise HTTPException(
                status_code=404,
                detail="Frozen application feature snapshot not found for application_id",
            )

        sc_out = resolved_bundle.scorecard.score_single(row)
        pd_sc = round(float(sc_out["pd_scorecard"]), 6)
        pd_lgbm = round(float(resolved_bundle.lgbm_model.predict_single(row)), 6)
        amt_credit = float(row.get("amt_credit") or 0.0)
        pricing = evaluate_applicant_pricing(
            pd_scorecard=sc_out["pd_scorecard"],
            application_amount=amt_credit,
            base_apr=resolved_bundle.policy_config["base_apr"],
            lgd=resolved_bundle.policy_config["lgd"],
            r_fund=resolved_bundle.policy_config["r_fund"],
        )

        trace_id = f"trc_{uuid.uuid4().hex[:16]}"
        reason_codes = [
            {
                "code": item["code"],
                "feature": item["feature"],
                "bin_id": item["bin_id"],
                "points": int(item["points"]),
                "reference_points": int(item["reference_points"]),
                "points_lost": int(item["points_lost"]),
            }
            for item in sc_out["reason_codes"]
        ]

        response_payload: dict[str, Any] = {
            "trace_id": trace_id,
            "scorecard_points": int(sc_out["scorecard_points"]),
            "base_points": int(sc_out["base_points"]),
            "pd_scorecard": pd_sc,
            "pd_lgbm": pd_lgbm,
            "risk_grade": pricing.risk_grade,
            "decision": pricing.decision,
            "credit_limit_multiplier": pricing.credit_limit_multiplier,
            "pricing_multiplier": pricing.pricing_multiplier,
            "apr": pricing.apr,
            "expected_value": pricing.expected_value,
            "is_quoted": pricing.is_quoted,
            "policy_version": resolved_bundle.policy_version,
            "reason_codes": reason_codes,
        }

        # Build frozen evidence payload for the 3 read-only Copilot tools (NO protected attributes, NO SK_ID_CURR)
        evidence_payload: dict[str, Any] = {
            "score": {
                "scorecard_points": int(sc_out["scorecard_points"]),
                "base_points": int(sc_out["base_points"]),
                "pd_scorecard": pd_sc,
                "risk_grade": pricing.risk_grade,
                "decision": pricing.decision,
                "credit_limit_multiplier": pricing.credit_limit_multiplier,
                "pricing_multiplier": pricing.pricing_multiplier,
                "apr": pricing.apr,
                "expected_value": pricing.expected_value,
                "is_quoted": pricing.is_quoted,
                "reason_breakdown": reason_codes,
            },
            "policy": dict(resolved_bundle.policy_config),
            "reasons": {
                "policy_version": resolved_bundle.policy_version,
                "reason_dict_version": resolved_bundle.reason_dict_version,
                "approved_dict": resolved_bundle.approved_reason_dict,
            },
        }

        latency_ms = round((time.perf_counter() - t0) * 1000.0, 3)
        audit_record = {
            "trace_id": trace_id,
            "request_id": req.request_id,
            "request_hash": req_hash,
            "application_id": req.application_id,
            "feature_version": req.feature_version,
            "policy_version": resolved_bundle.policy_version,
            "run_id": resolved_bundle.run_id,
            "scorecard_points": int(sc_out["scorecard_points"]),
            "pd_scorecard": pd_sc,
            "pd_lgbm": pd_lgbm,
            "risk_grade": pricing.risk_grade,
            "decision": pricing.decision,
            "response_payload": response_payload,
            "evidence_payload": evidence_payload,
            "latency_ms": latency_ms,
        }

        try:
            saved = resolved_audit.save_decision(audit_record)
        except AuditConflictError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        except AuditWriteError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc

        return saved["response_payload"]

    @app.post("/v1/copilot/adverse-action", response_model=AdverseActionNotice)
    def adverse_action(
        req: AdverseActionRequest,
        x_api_key: str | None = Header(default=None, alias="X-API-Key"),
    ) -> AdverseActionNotice:
        _check_auth(x_api_key)
        return copilot.explain(
            trace_id=req.trace_id,
            intent=req.intent,
            mode=req.mode,
            user_query=req.user_query,
        )

    # Mount static portal directory if present
    p_dir = Path(portal_dir) if portal_dir is not None else (get_project_root() / "portal")
    if p_dir.exists() and p_dir.is_dir():
        app.mount("/", StaticFiles(directory=str(p_dir), html=True), name="portal")

    return app
