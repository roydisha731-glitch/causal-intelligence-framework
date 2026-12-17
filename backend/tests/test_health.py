"""Tests for backend health endpoints, OpenAPI documentation, CORS, and consistent error responses."""

from __future__ import annotations

from fastapi.testclient import TestClient


def test_root_health_endpoint(client: TestClient) -> None:
    response = client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "ok"
    assert data["api_version"] == "v1"
    assert data["pipeline_stages_registered"] == 15
    assert data["backend_modules_registered"] == 12
    assert data["algorithms_implemented_count"] == 0
    assert set(data["domains_registered"]) == {"healthcare", "education", "finance", "business"}
    assert "X-Request-ID" in response.headers
    assert response.headers["X-CIF-API-Version"] == "v1"


def test_v1_health_endpoint(client: TestClient) -> None:
    response = client.get("/api/v1/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "ok"
    assert data["phase"] == "Phase 1 - Research Foundation"


def test_openapi_docs_available(client: TestClient) -> None:
    openapi_resp = client.get("/openapi.json")
    assert openapi_resp.status_code == 200
    schema = openapi_resp.json()
    assert "paths" in schema
    assert "/api/v1/health" in schema["paths"]
    assert "/api/v1/pipeline/stages" in schema["paths"]
    assert "/api/v1/domains" in schema["paths"]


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


def test_unimplemented_module_execution_returns_501(client: TestClient) -> None:
    response = client.post("/api/v1/pipeline/modules/causal_estimation/execute", json={})
    assert response.status_code == 501
    body = response.json()
    assert body["error_code"] == "STAGE_NOT_IMPLEMENTED"
    assert body["details"]["module_id"] == "causal_estimation"
    assert body["details"]["algorithmic_capabilities_implemented"] is False
