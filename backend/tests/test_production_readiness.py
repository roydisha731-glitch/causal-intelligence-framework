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
        # while withholding internal configuration details from unauthenticated production callers
        ready = client.get("/health/ready")
        assert ready.status_code == 200
        ready_body = ready.json()
        assert ready_body["status"] == "ready"
        assert ready_body["pipeline_stages_registered"] == 6
        assert "environment" not in ready_body
        assert "auth_enabled" not in ready_body
        assert "auth_mode" not in ready_body
        assert "datasets_hydrated" not in ready_body
        assert (tmp_path / "prod_data" / "data" / "raw").exists()

        # v1 alias probes, trailing-slash variants, and HEAD probes also succeed publicly
        assert client.get("/health/live/").status_code == 200
        assert client.head("/health/live").status_code == 200
        assert client.get("/health/ready/").status_code == 200
        assert client.head("/health/ready").status_code == 200
        assert client.get("/api/v1/health/live").status_code == 200
        assert client.head("/api/v1/health/live").status_code == 200
        assert client.get("/api/v1/health/ready").status_code == 200
        assert client.head("/api/v1/health/ready").status_code == 200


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
        # Health endpoints remain accessible for container orchestrators (including trailing slash & HEAD)
        assert client.get("/health").status_code == 200
        live = client.get("/health/live")
        assert live.status_code == 200
        assert live.json() == {"status": "alive"}
        assert client.get("/health/live/").status_code == 200
        assert client.get("/health/live/").json() == {"status": "alive"}
        assert client.head("/health/live").status_code == 200
        assert client.get("/api/v1/health/live").status_code == 200
        assert client.get("/api/v1/health/live/").status_code == 200
        assert client.head("/api/v1/health/live").status_code == 200

        ready = client.get("/health/ready")
        assert ready.status_code == 200
        ready_json = ready.json()
        assert ready_json["status"] == "ready"
        assert "environment" not in ready_json
        assert "auth_enabled" not in ready_json
        assert "auth_mode" not in ready_json
        assert client.get("/health/ready/").status_code == 200
        assert client.head("/health/ready").status_code == 200
        assert client.get("/api/v1/health/ready").status_code == 200
        assert client.get("/api/v1/health/ready/").status_code == 200

        # Admin token sees full internal diagnostics on /health/ready
        admin_ready = client.get("/health/ready", headers={"Authorization": f"Bearer {test_token}"})
        assert admin_ready.status_code == 200
        assert admin_ready.json()["environment"] == "production"
        assert admin_ready.json()["auth_enabled"] is True
        assert admin_ready.json()["auth_mode"] == "rbac"

        # Unauthenticated protected API calls remain strictly rejected with 401
        unauth = client.get("/api/v1/datasets")
        assert unauth.status_code == 401
        assert unauth.json()["error_code"] == "UNAUTHORIZED"
        assert client.get("/api/v1/admin/users").status_code == 401
        assert client.get("/api/v1/workspace/summary").status_code == 401
        assert client.post("/api/v1/causal-discovery/run", json={}).status_code == 401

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


def test_production_rbac_public_observatory_integration_cors_and_protected_boundaries(tmp_path: Path) -> None:
    """Verify Render production mode (auth_mode=rbac, auth_enabled=false, public_registration_enabled=false):

    1. Public Observatory endpoints & root descriptor return HTTP 200 without authentication.
    2. Private datasets remain strictly hidden from public callers (only published_public visible).
    3. All Admin, Reviewer, workspace, upload, and scientific compute endpoints return 401/403.
    4. CORSMiddleware attaches Access-Control-Allow-Origin to BOTH 200 and 401/403 responses
       for configured origins, and omits it for untrusted origins.
    """
    from cif.security.models import Visibility

    frontend_origin = "https://cif-observatory.onrender.com"
    admin_token = "unit-test-admin-api-token-for-cors-check"
    settings = CIFSettings(
        environment="production",
        auth_mode="rbac",
        auth_enabled=False,
        public_registration_enabled=False,
        data_root=tmp_path / "render_prod",
        cors_origins=[frontend_origin],
        frontend_base_url=frontend_origin,
        api_access_token=admin_token,
    )
    app = create_app(settings=settings)

    with TestClient(app) as client:
        # Seed 1 private Admin dataset and 1 explicitly published_public dataset via Admin token
        admin_hdrs = {"Authorization": f"Bearer {admin_token}"}
        csv_body = b"age,treatment,outcome\n40,1,80\n55,0,65\n48,1,78\n62,0,60\n"
        priv_up = client.post(
            "/api/v1/datasets/upload",
            files={"file": ("private_study.csv", csv_body, "text/csv")},
            data={"domain_type": "healthcare", "dataset_name": "Private Study"},
            headers=admin_hdrs,
        )
        assert priv_up.status_code == 201
        priv_id = priv_up.json()["dataset_id"]

        pub_up = client.post(
            "/api/v1/datasets/upload",
            files={"file": ("public_sample.csv", csv_body, "text/csv")},
            data={"domain_type": "healthcare", "dataset_name": "Published Sample"},
            headers=admin_hdrs,
        )
        assert pub_up.status_code == 201
        pub_id = pub_up.json()["dataset_id"]
        vis_resp = client.put(
            f"/api/v1/admin/visibility/dataset/{pub_id}",
            json={"visibility": Visibility.PUBLISHED_PUBLIC.value, "allow_raw_preview": False},
            headers=admin_hdrs,
        )
        assert vis_resp.status_code == 200

        # 1. Public Observatory landing & catalog endpoints succeed without authentication + CORS header
        origin_hdr = {"Origin": frontend_origin}
        root_resp = client.get("/", headers=origin_hdr)
        assert root_resp.status_code == 200
        assert root_resp.json() == {
            "service": settings.service_name,
            "status": "ok",
            "health": "/health/live",
        }
        assert root_resp.headers.get("access-control-allow-origin") == frontend_origin
        assert client.head("/").status_code == 200

        public_paths = [
            "/health",
            "/health/live",
            "/health/live/",
            "/health/ready",
            "/api/v1/health",
            "/api/v1/health/live",
            "/api/v1/health/ready",
            "/api/v1/auth/me",
            "/api/v1/public/showcase",
            "/api/v1/pipeline/stages",
            "/api/v1/pipeline/modules",
            "/api/v1/domains",
            "/api/v1/datasets",
            "/api/v1/experiments",
            "/api/v1/predictive/algorithms",
            "/api/v1/causal-discovery/algorithms",
            "/api/v1/causal-identification/methods",
            "/api/v1/causal-estimation/estimators",
            "/api/v1/counterfactual/methods",
            "/api/v1/explainability/methods",
            "/api/v1/reliability/methods",
            "/api/v1/evidence/methods",
            "/api/v1/decisions/methods",
            "/api/v1/abstention/gates",
        ]
        for path in public_paths:
            resp = client.get(path, headers=origin_hdr)
            assert resp.status_code == 200, f"Expected 200 on public {path}, got {resp.status_code}: {resp.text}"
            assert resp.headers.get("access-control-allow-origin") == frontend_origin

        # 2. Private dataset isolation & path redaction verified on public list/detail/showcase
        ds_list = client.get("/api/v1/datasets", headers=origin_hdr).json()
        assert [d["dataset_id"] for d in ds_list] == [pub_id]
        assert ds_list[0]["source_uri"] == f"cif://datasets/{pub_id}"
        assert client.get(f"/api/v1/datasets/{priv_id}", headers=origin_hdr).status_code == 404
        showcase = client.get("/api/v1/public/showcase", headers=origin_hdr).json()
        assert [d["dataset_id"] for d in showcase["published_datasets"]] == [pub_id]

        # 3. Protected endpoints remain strictly blocked (401/403) AND still carry CORS headers for allowed origin
        protected_checks = [
            ("GET", "/api/v1/admin/users", None, 401),
            ("GET", "/api/v1/admin/visibility", None, 401),
            ("GET", "/api/v1/admin/audit-logs", None, 401),
            ("GET", "/api/v1/workspace/summary", None, 401),
            ("GET", "/api/v1/auth/sessions", None, 401),
            ("GET", "/api/v1/monitoring/alerts", None, 401),
            ("GET", "/api/v1/monitoring/events", None, 401),
            ("GET", "/api/v1/monitoring/feedback", None, 401),
            ("POST", "/api/v1/datasets/upload", None, 401),
            ("POST", "/api/v1/predictive/train", {}, 401),
            ("POST", "/api/v1/causal-discovery/run", {}, 401),
            ("POST", "/api/v1/causal-identification/run", {}, 401),
            ("POST", "/api/v1/causal-estimation/run", {}, 401),
            ("POST", "/api/v1/counterfactual/scm/fit", {}, 401),
            ("POST", "/api/v1/decisions/evaluate", {}, 401),
            ("POST", "/api/v1/monitoring/feedback", {}, 401),
            (
                "POST",
                "/api/v1/auth/register",
                {
                    "full_name": "Blocked User",
                    "email": "blocked@example.org",
                    "date_of_birth": "1992-01-01",
                    "password": "BlockedUserPass2026!",
                    "confirm_password": "BlockedUserPass2026!",
                },
                403,
            ),
        ]
        for method, path, payload, expected_status in protected_checks:
            if method == "GET":
                resp = client.get(path, headers=origin_hdr)
            else:
                resp = client.post(path, json=payload, headers=origin_hdr)
            assert resp.status_code == expected_status, (
                f"Expected {expected_status} on protected {method} {path}, got {resp.status_code}"
            )
            assert resp.headers.get("access-control-allow-origin") == frontend_origin
            assert resp.headers.get("access-control-allow-credentials") == "true"

        # 4. Untrusted origins do NOT receive Access-Control-Allow-Origin
        evil = client.get("/api/v1/admin/users", headers={"Origin": "https://evil.example"})
        assert evil.status_code == 401
        assert evil.headers.get("access-control-allow-origin") is None

    # 5. Also verify CIF_AUTH_ENABLED=true still returns CORS headers on 401 and keeps / & /health/* public
    strict_settings = CIFSettings(
        environment="production",
        auth_mode="rbac",
        auth_enabled=True,
        data_root=tmp_path / "render_strict",
        cors_origins=[frontend_origin],
        api_access_token=admin_token,
    )
    with TestClient(create_app(settings=strict_settings)) as strict_client:
        assert strict_client.get("/", headers={"Origin": frontend_origin}).status_code == 200
        assert strict_client.get("/health/live/", headers={"Origin": frontend_origin}).status_code == 200
        blocked_ds = strict_client.get("/api/v1/datasets", headers={"Origin": frontend_origin})
        assert blocked_ds.status_code == 401
        assert blocked_ds.headers.get("access-control-allow-origin") == frontend_origin
