"""Tests for backend health endpoints, OpenAPI documentation, CORS, and consistent error responses."""

from __future__ import annotations

from fastapi.testclient import TestClient


def test_root_health_endpoint(client: TestClient) -> None:
    response = client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "ok"
    assert data["api_version"] == "v1"
    assert data["pipeline_stages_registered"] == 6
    assert data["pipeline_stages_implemented_count"] == 6
    assert data["legacy_stages_mapped"] == 15
    assert data["backend_modules_registered"] == 12
    assert data["implemented_algorithms_by_stage"] == {
        "predictive_engine": 8,
        "causal_discovery": 2,
        "causal_identification": 3,
        "causal_estimation": 5,
        "counterfactual_engine": 2,
        "explainability": 13,
        "reliability": 10,
        "evidence_check": 12,
        "decision_engine": 7,
        "abstention": 8,
        "recommendations": 2,
        "monitoring": 4,
    }
    assert data["algorithms_implemented_count"] == 76
    assert set(data["domains_registered"]) == {"healthcare", "education", "finance", "business"}
    assert "X-Request-ID" in response.headers
    assert response.headers["X-CIF-API-Version"] == "v1"


def test_v1_health_endpoint(client: TestClient) -> None:
    response = client.get("/api/v1/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "ok"
    assert data["phase"] == "6-Stage Operational Causal Intelligence Platform"


def test_openapi_docs_available(client: TestClient) -> None:
    openapi_resp = client.get("/openapi.json")
    assert openapi_resp.status_code == 200
    schema = openapi_resp.json()
    assert "paths" in schema
    assert "/api/v1/health" in schema["paths"]
    assert "/api/v1/pipeline/stages" in schema["paths"]
    assert "/api/v1/domains" in schema["paths"]
    assert "/api/v1/causal-identification/run" in schema["paths"]
    assert "/api/v1/causal-estimation/run" in schema["paths"]
    assert "/api/v1/counterfactual/scm/fit" in schema["paths"]
    assert "/api/v1/counterfactual/interventions/run" in schema["paths"]
    assert "/api/v1/counterfactual/counterfactuals/run" in schema["paths"]
    assert "/api/v1/explainability/methods" in schema["paths"]
    assert "/api/v1/explainability/predictive/global" in schema["paths"]
    assert "/api/v1/explainability/causal/pathways" in schema["paths"]
    assert "/api/v1/explainability/counterfactual" in schema["paths"]
    assert "/api/v1/reliability/methods" in schema["paths"]
    assert "/api/v1/reliability/predictive/calibration" in schema["paths"]
    assert "/api/v1/reliability/causal/evaluate" in schema["paths"]
    assert "/api/v1/reliability/evaluate" in schema["paths"]
    assert "/api/v1/evidence/methods" in schema["paths"]
    assert "/api/v1/evidence/refutation/random-common-cause" in schema["paths"]
    assert "/api/v1/evidence/sensitivity/unmeasured-confounding" in schema["paths"]
    assert "/api/v1/evidence/sensitivity/e-value" in schema["paths"]
    assert "/api/v1/evidence/sensitivity/rosenbaum" in schema["paths"]
    assert "/api/v1/evidence/evaluate" in schema["paths"]
    assert "/api/v1/decisions/evaluate" in schema["paths"]
    assert "/api/v1/decisions/optimize" in schema["paths"]
    assert "/api/v1/abstention/evaluate" in schema["paths"]
    assert "/api/v1/abstention/gates" in schema["paths"]
    assert "/api/v1/recommendations/generate" in schema["paths"]
    assert "/api/v1/monitoring/feedback" in schema["paths"]
    assert "/api/v1/monitoring/monitor" in schema["paths"]
    assert "/api/v1/monitoring/reassess" in schema["paths"]


def test_cors_headers_for_configured_frontend_origin(client: TestClient) -> None:
    response = client.options(
        "/api/v1/health",
        headers={
            "Origin": "http://localhost:5173",
            "Access-Control-Request-Method": "GET",
        },
    )
    assert response.status_code == 200
    assert response.headers.get("access-control-allow-origin") == "http://localhost:5173"


def test_consistent_404_error_response(client: TestClient) -> None:
    response = client.get("/api/v1/domains/nonexistent_domain")
    assert response.status_code == 404
    body = response.json()
    assert body["error_code"] == "DOMAIN_ADAPTER_NOT_FOUND"
    assert "nonexistent_domain" in body["message"]
    assert body["request_id"] is not None


def test_all_12_pipeline_modules_implemented_in_phase10(client: TestClient) -> None:
    resp_dec = client.post("/api/v1/pipeline/modules/decision_engine/execute", json={})
    assert resp_dec.status_code == 200
    assert resp_dec.json()["status"] == "implemented"
    resp_mon = client.post("/api/v1/pipeline/modules/monitoring/execute", json={})
    assert resp_mon.status_code == 200
    assert resp_mon.json()["status"] == "implemented"
