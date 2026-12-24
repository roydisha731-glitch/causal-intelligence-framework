"""Production readiness regression tests covering P0 & P1 deployment safeguards.

Covers:
  - CIF_* environment variable precedence over configs/default.yaml
  - CIF_DATA_ROOT isolated persistent storage volume wiring
  - Production gating of /docs, /redoc, /openapi.json and HSTS/security headers
  - Container liveness (/health/live) and storage-verifying readiness (/health/ready) probes
  - Optional Bearer / X-CIF-API-Key authentication enforcement (with health exemptions)
  - Optional per-IP sliding-window rate limiting (HTTP 429)
  - Streaming upload size enforcement rejecting oversized payloads (HTTP 413)
  - Disk persistence of registered experiments across CIFRegistry restart
"""

from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from cif.core.config import CIFSettings
from cif.main import create_app


def test_env_vars_override_yaml_defaults(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    data_root = tmp_path / "cif_volume"
    monkeypatch.setenv("CIF_ENVIRONMENT", "production")
    monkeypatch.setenv("CIF_LOG_LEVEL", "WARNING")
    monkeypatch.setenv("CIF_CORS_ORIGINS", '["https://cif.example.org"]')
    monkeypatch.setenv("CIF_DATA_ROOT", str(data_root))
    monkeypatch.setenv("CIF_RATE_LIMIT_PER_MINUTE", "90")

    settings = CIFSettings.from_yaml_and_env()

    assert settings.environment == "production"
    assert settings.log_level == "WARNING"
    assert settings.cors_origins == ["https://cif.example.org"]
    assert settings.resolved_data_root == data_root
    assert settings.rate_limit_per_minute == 90
    assert settings.api_docs_enabled is False


def test_production_mode_disables_docs_and_emits_security_headers(tmp_path: Path) -> None:
    settings = CIFSettings(
        environment="production",
        data_root=tmp_path / "prod_data",
        cors_origins=["https://cif.example.org"],
    )
    app = create_app(settings=settings)
    with TestClient(app) as client:
        # API docs disabled in production by default
        assert client.get("/docs").status_code == 404
        assert client.get("/redoc").status_code == 404
        assert client.get("/openapi.json").status_code == 404

        # Security headers emitted on responses (including HSTS in production)
        resp = client.get("/health/live")
        assert resp.status_code == 200
        assert resp.json()["status"] == "alive"
        assert resp.headers.get("X-Content-Type-Options") == "nosniff"
        assert resp.headers.get("X-Frame-Options") == "DENY"
        assert resp.headers.get("Referrer-Policy") == "strict-origin-when-cross-origin"
        assert "Strict-Transport-Security" in resp.headers

        # Readiness verifies storage directories under CIF_DATA_ROOT are writable
        ready = client.get("/health/ready")
        assert ready.status_code == 200
        ready_body = ready.json()
        assert ready_body["status"] == "ready"
        assert ready_body["environment"] == "production"
        assert ready_body["auth_enabled"] is False
        assert ready_body["pipeline_stages_registered"] == 6
        assert (tmp_path / "prod_data" / "data" / "raw").exists()

        # v1 alias probes also succeed
        assert client.get("/api/v1/health/live").status_code == 200
        assert client.get("/api/v1/health/ready").status_code == 200


def test_optional_api_auth_protects_api_routes_and_exempts_health(tmp_path: Path) -> None:
    test_token = "unit-test-only-placeholder-token"
    settings = CIFSettings(
        environment="production",
        data_root=tmp_path / "auth_data",
        auth_enabled=True,
        api_access_token=test_token,
    )
    app = create_app(settings=settings)
    with TestClient(app) as client:
        # Health endpoints remain accessible for container orchestrators
        assert client.get("/health").status_code == 200
        assert client.get("/health/live").status_code == 200
        assert client.get("/health/ready").status_code == 200
        assert client.get("/api/v1/health/ready").status_code == 200

        # Unauthenticated API call is rejected with 401
        unauth = client.get("/api/v1/datasets")
        assert unauth.status_code == 401
        assert unauth.json()["error_code"] == "UNAUTHORIZED"

        # Wrong token is rejected with 401
        wrong = client.get(
            "/api/v1/datasets",
            headers={"Authorization": "Bearer wrong-token"},
        )
        assert wrong.status_code == 401

        # Valid Bearer token succeeds
        bearer_ok = client.get(
            "/api/v1/datasets",
            headers={"Authorization": f"Bearer {test_token}"},
        )
        assert bearer_ok.status_code == 200

        # Valid X-CIF-API-Key header succeeds
        header_ok = client.get(
            "/api/v1/datasets",
            headers={"X-CIF-API-Key": test_token},
        )
        assert header_ok.status_code == 200


def test_rate_limiter_enforces_per_minute_threshold(tmp_path: Path) -> None:
    settings = CIFSettings(
        environment="development",
        data_root=tmp_path / "rl_data",
        rate_limit_per_minute=3,
    )
    app = create_app(settings=settings)
    with TestClient(app) as client:
        for _ in range(3):
            assert client.get("/api/v1/datasets").status_code == 200
        throttled = client.get("/api/v1/datasets")
        assert throttled.status_code == 429
        assert throttled.json()["error_code"] == "RATE_LIMIT_EXCEEDED"
        assert throttled.headers.get("Retry-After") == "60"

        # Health probes are exempt from API throttling
        assert client.get("/health/live").status_code == 200
        assert client.get("/health/ready").status_code == 200


def test_streaming_upload_rejects_oversized_payload_with_413(tmp_path: Path) -> None:
    settings = CIFSettings(
        environment="development",
        data_root=tmp_path / "upload_data",
        max_upload_size_mb=1,
    )
    app = create_app(settings=settings)
    with TestClient(app) as client:
        oversized_csv = b"a,b\n" + (b"1,2\n" * (300 * 1024))  # ~1.2 MB > 1 MB limit
        resp = client.post(
            "/api/v1/datasets/upload",
            files={"file": ("oversized.csv", oversized_csv, "text/csv")},
            data={"domain_type": "business", "dataset_name": "Oversized"},
        )
        assert resp.status_code == 413
        assert resp.json()["error_code"] == "FILE_SIZE_LIMIT_ERROR"


def test_experiments_persist_across_registry_restart(tmp_path: Path) -> None:
    data_root = tmp_path / "exp_data"
    settings = CIFSettings(environment="development", data_root=data_root)
    app = create_app(settings=settings)
    with TestClient(app) as client:
        create_resp = client.post(
            "/api/v1/experiments",
            json={
                "name": "Production Persistence Verification",
                "domain": "healthcare",
                "random_seed": 42,
                "hypothesis": "Verifies experiment records survive restart.",
                "notes": "Production readiness regression check",
            },
        )
        assert create_resp.status_code == 201
        created_id = create_resp.json()["experiment_id"]
        assert created_id.startswith("exp-")

    # Simulate container restart with fresh FastAPI app pointed at the same CIF_DATA_ROOT
    restarted_app = create_app(settings=CIFSettings(environment="development", data_root=data_root))
    with TestClient(restarted_app) as restarted_client:
        fetched = restarted_client.get(f"/api/v1/experiments/{created_id}")
        assert fetched.status_code == 200
        assert fetched.json()["experiment_id"] == created_id
        assert fetched.json()["name"] == "Production Persistence Verification"


def test_backend_dockerfile_respects_dynamic_port() -> None:
    """Render compatibility: backend/Dockerfile must bind dynamic ${PORT:-8000} rather than hardcoding --port 8000."""
    dockerfile = Path(__file__).resolve().parents[1] / "Dockerfile"
    text = dockerfile.read_text(encoding="utf-8")
    assert "${PORT:-8000}" in text
    assert '"--port", "8000"' not in text
