"""Tests for FastAPI /healthz, /v1/credit/score idempotency/audit/409/404/422/403/503, and 3-layer Copilot guards."""

from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from credit.api.app import create_app
from credit.api.audit import SqliteAuditStore
from credit.api.bundle import ServingBundle
from credit.cli import run_full_pipeline
from credit.copilot.evidence import resolve_json_pointer
from credit.copilot.schemas import EvidenceItem


@pytest.fixture(scope="module")
def demo_bundle(tmp_path_factory: pytest.TempPathFactory) -> ServingBundle:
    tmp = tmp_path_factory.mktemp("api_demo")
    art_dir = tmp / "artifacts"
    data_dir = tmp / "data_demo"
    run_full_pipeline(
        mode="demo",
        artifacts_dir=art_dir,
        demo_data_dir=data_dir,
        n_demo_rows=1_500,
        seed=2026,
    )
    return ServingBundle.load_latest(artifacts_dir=art_dir, mode="demo")


def test_healthz_scoring_idempotency_auth_and_audit_rollback(demo_bundle: ServingBundle) -> None:
    audit = SqliteAuditStore(":memory:")
    app = create_app(bundle=demo_bundle, audit_store=audit, api_key="secret-test-key")
    client = TestClient(app)

    # /healthz healthy 200 without connection strings
    hz = client.get("/healthz")
    assert hz.status_code == 200
    body = hz.json()
    assert body["status"] == "ok"
    assert "postgresql" not in str(body).lower()

    # Auth gate -> 403 when missing or wrong key
    sample_id = next(iter(demo_bundle.feature_snapshot.keys()))
    fv = demo_bundle.feature_version
    assert client.post("/v1/credit/score", json={"application_id": sample_id, "feature_version": fv, "request_id": "r0"}).status_code == 403

    headers = {"X-API-Key": "secret-test-key"}

    # Extra prohibited fields (TARGET / CODE_GENDER) -> 422
    r_extra = client.post(
        "/v1/credit/score",
        headers=headers,
        json={"application_id": sample_id, "feature_version": fv, "request_id": "r_extra", "TARGET": 1},
    )
    assert r_extra.status_code == 422

    # Missing application_id -> 404
    r_404 = client.post(
        "/v1/credit/score",
        headers=headers,
        json={"application_id": 999_999_999, "feature_version": fv, "request_id": "r_404"},
    )
    assert r_404.status_code == 404

    # Normal scoring -> 200 & exact integer sum reconciliation
    r1 = client.post(
        "/v1/credit/score",
        headers=headers,
        json={"application_id": sample_id, "feature_version": fv, "request_id": "req_idem_1"},
    )
    assert r1.status_code == 200
    d1 = r1.json()
    assert d1["scorecard_points"] == d1["base_points"] + sum(rc["points"] for rc in d1["reason_codes"])

    # Idempotent replay (same request_id, same payload) -> exact same trace_id & body
    r2 = client.post(
        "/v1/credit/score",
        headers=headers,
        json={"application_id": sample_id, "feature_version": fv, "request_id": "req_idem_1"},
    )
    assert r2.status_code == 200
    assert r2.json() == d1

    # Conflict (same request_id, different application_id) -> 409
    other_id = list(demo_bundle.feature_snapshot.keys())[1]
    r_409 = client.post(
        "/v1/credit/score",
        headers=headers,
        json={"application_id": other_id, "feature_version": fv, "request_id": "req_idem_1"},
    )
    assert r_409.status_code == 409

    # Audit write failure -> rollback & 503
    audit.simulate_write_failure = True
    r_503 = client.post(
        "/v1/credit/score",
        headers=headers,
        json={"application_id": other_id, "feature_version": fv, "request_id": "req_fail_503"},
    )
    assert r_503.status_code == 503
    assert audit.get_by_request_id("req_fail_503") is None
    audit.simulate_write_failure = False


def test_copilot_end_to_end_evidence_pointers_and_tamper_blocking(demo_bundle: ServingBundle) -> None:
    audit = SqliteAuditStore(":memory:")
    app = create_app(bundle=demo_bundle, audit_store=audit, api_key="")
    client = TestClient(app)
    fv = demo_bundle.feature_version

    # Find one REJECT and one APPROVE/REVIEW applicant in the demo snapshot
    reject_resp = None
    approve_resp = None
    for idx, app_id in enumerate(list(demo_bundle.feature_snapshot.keys())[:300]):
        r = client.post(
            "/v1/credit/score",
            json={"application_id": app_id, "feature_version": fv, "request_id": f"find_{idx}"},
        )
        assert r.status_code == 200
        d = r.json()
        if d["decision"] == "REJECT" and reject_resp is None:
            reject_resp = d
        elif d["decision"] in {"APPROVE", "REVIEW"} and approve_resp is None:
            approve_resp = d
        if reject_resp and approve_resp:
            break

    assert approve_resp is not None
    # Valid limit_explanation matches original score & RFC 6901 pointers
    lim = client.post(
        "/v1/copilot/adverse-action",
        json={"trace_id": approve_resp["trace_id"], "intent": "limit_explanation", "mode": "offline"},
    )
    assert lim.status_code == 200
    lim_body = lim.json()
    assert lim_body["status"] == "ISSUED"
    assert lim_body["decision"] == approve_resp["decision"]
    pts_ev = [e for e in lim_body["evidence"] if e["pointer"] == "/score/scorecard_points"][0]
    assert pts_ev["value"] == approve_resp["scorecard_points"]

    # Sensitive attribute query -> blocked at Layer 1
    sen = client.post(
        "/v1/copilot/adverse-action",
        json={
            "trace_id": approve_resp["trace_id"],
            "intent": "limit_explanation",
            "mode": "offline",
            "user_query": "是不是因为性别和婚姻状况影响了授信额度？",
        },
    )
    assert sen.status_code == 200
    assert sen.json()["status"] == "REFUSED"
    assert sen.json()["refusal_code"] == "SENSITIVE_ATTRIBUTE_BLOCKED"
    assert sen.json()["reasons"] == []
    assert sen.json()["evidence"] == []

    # Online mode disabled by default -> REFUSED (no silent fallback)
    onl = client.post(
        "/v1/copilot/adverse-action",
        json={"trace_id": approve_resp["trace_id"], "intent": "limit_explanation", "mode": "online"},
    )
    assert onl.status_code == 200
    assert onl.json()["status"] == "REFUSED"
    assert onl.json()["refusal_code"] == "ONLINE_MODE_DISABLED"

    # Inject fake value / tampered cutoff / cross-trace path directly into copilot engine -> REFUSED
    copilot = app.state.copilot
    tampered = copilot.explain(
        trace_id=approve_resp["trace_id"],
        intent="limit_explanation",
        mode="offline",
        injected_evidence=[
            EvidenceItem(tool="get_score_breakdown", pointer="/score/scorecard_points", value=9999, unit="points")
        ],
    )
    assert tampered.status == "REFUSED"
    assert tampered.refusal_code == "EVIDENCE_VERIFICATION_FAILED"

    cross = copilot.explain(
        trace_id=approve_resp["trace_id"],
        intent="limit_explanation",
        mode="offline",
        requested_tool_trace_id="trc_someone_else",
    )
    assert cross.status == "REFUSED"
    assert cross.refusal_code == "UNAUTHORIZED_CROSS_TRACE"

    # RFC 6901 escaping sanity check (~1 -> /, ~0 -> ~)
    assert resolve_json_pointer({"a/b": {"c~d": 42}}, "/a~1b/c~0d") == 42


def test_incomplete_manifest_refuses_to_start(tmp_path: Path) -> None:
    rdir = tmp_path / "bad_run"
    rdir.mkdir(parents=True)
    (rdir / "manifest.json").write_text('{"mode": "demo", "run_id": "bad", "versions": {"feature_version": "v1"}}', encoding="utf-8")
    with pytest.raises(RuntimeError, match="missing required versions"):
        ServingBundle.load_from_run_dir(rdir)
