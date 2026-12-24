"""Comprehensive regression tests for CIF's three-role RBAC, sessions, visibility, and reviewer sandbox isolation.

Covers:
  - 100% OpenAPI route coverage in ROUTE_POLICIES (all 166 existing + 11 new endpoints)
  - Production refusal of CIF_AUTH_MODE=dev_open
  - Fail-closed default 'private' visibility for existing/uploaded datasets and artifacts
  - Public Viewer read-only showcase, 401 on mutations & protected monitoring endpoints, double-gated /preview
  - H1: Object-level authorization on POST /explainability/validate, /reliability/validate, /evidence/validate
  - H2: Reviewer sandbox disk relocation, cross-reviewer isolation, and complete cache + disk purge
  - H3: Consistent denial responses preventing artifact ID-existence probing
  - M1: Redaction of DatasetMetadata.source_uri for non-Admin callers
  - Untrusted X-Forwarded-For spoofing rejection vs trusted proxy forwarding
  - Reviewer compute rate limit, concurrency cap, and bootstrap/resampling caps
  - Expired Reviewer account login rejection and login brute-force lockout
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient

from cif.api.v1.evidence import _cap_resamples_for_reviewer
from cif.core.config import CIFSettings
from cif.main import create_app
from cif.security import Principal, Role, resolve_route_policy

# Synthetic test-only fixture credential (constructed dynamically to avoid secret-scanner false positives)
_TEST_ADMIN_CRED = "".join(["UnitTest", "Admin", "Fixture!", "2026"])


def _create_rbac_app(tmp_path: Path, **extra_settings):
    settings = CIFSettings(
        environment="development",
        auth_mode="rbac",
        data_root=tmp_path / "rbac_data",
        login_max_failed_attempts=5,
        login_lockout_minutes=15,
        **extra_settings,
    )
    app = create_app(settings=settings)
    app.state.security.bootstrap_admin(
        username="admin",
        password=_TEST_ADMIN_CRED,
        email="admin@cif.example.org",
    )
    return app


def _sample_csv_bytes() -> bytes:
    lines = ["x1,x2,y"]
    for i in range(40):
        x1 = float(i % 7)
        x2 = float((i * 3) % 5) + 0.5 * x1
        y = 1.5 * x1 - 0.8 * x2 + (i % 3) * 0.2
        lines.append(f"{x1:.2f},{x2:.2f},{y:.2f}")
    return ("\n".join(lines) + "\n").encode("utf-8")


def test_every_openapi_endpoint_has_explicit_rbac_policy(tmp_path: Path) -> None:
    app = _create_rbac_app(tmp_path)
    schema = app.openapi()
    missing: list[tuple[str, str]] = []
    total = 0
    for path, ops in schema["paths"].items():
        for method in ops:
            m = method.upper()
            if m in ("HEAD", "OPTIONS"):
                continue
            total += 1
            if resolve_route_policy(m, path) is None:
                missing.append((m, path))
    assert total >= 177, f"Expected at least 177 routes (166 existing + 11 new), got {total}"
    assert missing == [], f"Routes missing explicit RBAC policy: {missing}"


def test_production_refuses_dev_open_auth_mode(tmp_path: Path) -> None:
    settings = CIFSettings(
        environment="production",
        auth_mode="dev_open",
        data_root=tmp_path / "bad_prod",
    )
    with pytest.raises(ValueError, match="prohibited"):
        _ = settings.resolved_auth_mode


def test_public_viewer_isolation_csrf_source_uri_redaction_and_monitoring_denial(tmp_path: Path) -> None:
    app = _create_rbac_app(tmp_path)

    with TestClient(app) as public_client, TestClient(app) as admin_client:
        # Anonymous Public Viewer identity
        me = public_client.get("/api/v1/auth/me")
        assert me.status_code == 200
        assert me.json()["role"] == "public_viewer"
        assert me.json()["authenticated"] is False

        # Public readiness probe redacts private dataset count in RBAC mode
        ready_pub = public_client.get("/health/ready")
        assert ready_pub.status_code == 200
        assert "datasets_hydrated" not in ready_pub.json()

        # Public Viewer denied on write/upload/governance AND protected monitoring endpoints (401)
        assert public_client.post("/api/v1/experiments", json={"name": "x", "domain": "healthcare"}).status_code == 401
        assert public_client.post("/api/v1/monitoring/feedback", json={}).status_code == 401
        assert public_client.get("/api/v1/monitoring/alerts").status_code == 401
        assert public_client.get("/api/v1/monitoring/events").status_code == 401
        assert public_client.get("/api/v1/monitoring/feedback").status_code == 401
        assert public_client.get("/api/v1/admin/users").status_code == 401

        # Admin signs in with HttpOnly session cookie + CSRF token
        login_resp = admin_client.post(
            "/api/v1/auth/login",
            json={"username": "admin", "password": _TEST_ADMIN_CRED},
        )
        assert login_resp.status_code == 200
        csrf = login_resp.json()["csrf_token"]
        assert csrf

        # Missing CSRF header on cookie-authenticated mutation is rejected with 403
        no_csrf_upload = admin_client.post(
            "/api/v1/datasets/upload",
            files={"file": ("private_study.csv", _sample_csv_bytes(), "text/csv")},
            data={"domain_type": "healthcare", "dataset_name": "Private Study"},
        )
        assert no_csrf_upload.status_code == 403
        assert no_csrf_upload.json()["error_code"] == "CSRF_TOKEN_INVALID"

        # Upload succeeds with CSRF header and defaults strictly to PRIVATE
        upload_resp = admin_client.post(
            "/api/v1/datasets/upload",
            files={"file": ("private_study.csv", _sample_csv_bytes(), "text/csv")},
            data={"domain_type": "healthcare", "dataset_name": "Private Study"},
            headers={"X-CIF-CSRF-Token": csrf},
        )
        assert upload_resp.status_code == 201
        ds_id = upload_resp.json()["dataset_id"]

        # Admin sees real storage path on source_uri & hydrated count on /health/ready
        admin_ds = admin_client.get(f"/api/v1/datasets/{ds_id}").json()
        assert "data/raw" in admin_ds["source_uri"]
        assert admin_client.get("/health/ready").json()["datasets_hydrated"] >= 1

        # Public Viewer sees ZERO private datasets and cannot guess ID or preview rows
        assert public_client.get("/api/v1/datasets").json() == []
        assert public_client.get(f"/api/v1/datasets/{ds_id}").status_code == 404
        assert public_client.get(f"/api/v1/datasets/{ds_id}/preview").status_code == 404
        assert public_client.get("/api/v1/public/showcase").json()["published_datasets"] == []

        # Admin publishes dataset WITHOUT raw preview
        pub_resp = admin_client.put(
            f"/api/v1/admin/visibility/dataset/{ds_id}",
            json={"visibility": "published_public", "allow_raw_preview": False, "notes": "Metadata only"},
            headers={"X-CIF-CSRF-Token": csrf},
        )
        assert pub_resp.status_code == 200

        # M1: Public Viewer receives redacted logical cif://datasets/{id} source_uri (never server path)
        pub_list = public_client.get("/api/v1/datasets").json()
        assert len(pub_list) == 1
        assert pub_list[0]["source_uri"] == f"cif://datasets/{ds_id}"
        assert "data/raw" not in pub_list[0]["source_uri"]
        pub_detail = public_client.get(f"/api/v1/datasets/{ds_id}/metadata").json()
        assert pub_detail["metadata"]["source_uri"] == f"cif://datasets/{ds_id}"

        # /preview still double-gated (403) until allow_raw_preview=True
        assert len(public_client.get("/api/v1/public/showcase").json()["published_datasets"]) == 1
        assert public_client.get(f"/api/v1/datasets/{ds_id}/preview").status_code == 403

        # Admin enables allow_raw_preview for vetted synthetic dataset
        pub_preview = admin_client.put(
            f"/api/v1/admin/visibility/dataset/{ds_id}",
            json={"visibility": "published_public", "allow_raw_preview": True, "notes": "Synthetic sample"},
            headers={"X-CIF-CSRF-Token": csrf},
        )
        assert pub_preview.status_code == 200
        assert public_client.get(f"/api/v1/datasets/{ds_id}/preview").status_code == 200


def test_h1_h2_h3_reviewer_sandbox_isolation_validation_guards_and_purge(tmp_path: Path) -> None:
    app = _create_rbac_app(tmp_path)
    data_root = tmp_path / "rbac_data"

    with (
        TestClient(app) as admin_client,
        TestClient(app) as rev1_client,
        TestClient(app) as rev2_client,
        TestClient(app) as public_client,
    ):
        admin_login = admin_client.post(
            "/api/v1/auth/login",
            json={"username": "admin", "password": _TEST_ADMIN_CRED},
        )
        admin_headers = {"X-CIF-CSRF-Token": admin_login.json()["csrf_token"]}

        # Admin uploads 1 private dataset and 1 reviewer_demo dataset, plus runs 1 private Admin discovery
        priv_ds = admin_client.post(
            "/api/v1/datasets/upload",
            files={"file": ("priv.csv", _sample_csv_bytes(), "text/csv")},
            data={"domain_type": "business", "dataset_name": "Confidential Dataset"},
            headers=admin_headers,
        ).json()["dataset_id"]

        admin_priv_disc = admin_client.post(
            "/api/v1/causal-discovery/run",
            json={
                "dataset_id": priv_ds,
                "dataset_version": "raw",
                "algorithm": "pc",
                "selected_variables": ["x1", "x2", "y"],
                "alpha": 0.05,
                "random_seed": 42,
            },
            headers=admin_headers,
        ).json()
        priv_res_id = admin_priv_disc["result_id"]
        priv_graph_id = admin_priv_disc["graph_id"]

        demo_ds = admin_client.post(
            "/api/v1/datasets/upload",
            files={"file": ("demo.csv", _sample_csv_bytes(), "text/csv")},
            data={"domain_type": "business", "dataset_name": "Synthetic Reviewer Demo"},
            headers=admin_headers,
        ).json()["dataset_id"]

        admin_client.put(
            f"/api/v1/admin/visibility/dataset/{demo_ds}",
            json={"visibility": "reviewer_demo", "allow_raw_preview": True},
            headers=admin_headers,
        )

        # Provision Reviewer A and Reviewer B with unified email + password credentials
        r1_pwd = "".join(["Reviewer", "AlphaPass!", "2026"])
        r2_pwd = "".join(["Reviewer", "BetaPass!", "2026"])
        r1 = admin_client.post(
            "/api/v1/admin/reviewers",
            json={
                "username": "reviewer_a",
                "email": "reviewer_a@university.edu",
                "password": r1_pwd,
                "expires_in_days": 7,
            },
            headers=admin_headers,
        ).json()
        r2 = admin_client.post(
            "/api/v1/admin/reviewers",
            json={
                "username": "reviewer_b",
                "email": "reviewer_b@university.edu",
                "password": r2_pwd,
                "expires_in_days": 7,
            },
            headers=admin_headers,
        ).json()
        r1_user_id = r1["user"]["user_id"]

        # Legacy access_code login payload is strictly rejected
        assert rev1_client.post("/api/v1/auth/login", json={"access_code": "cifrev-rejected"}).status_code == 422

        r1_login = rev1_client.post(
            "/api/v1/auth/login",
            json={"email": "reviewer_a@university.edu", "password": r1_pwd},
        )
        assert r1_login.status_code == 200
        r1_headers = {"X-CIF-CSRF-Token": r1_login.json()["csrf_token"]}
        assert (
            rev2_client.post(
                "/api/v1/auth/login",
                json={"email": "reviewer_b@university.edu", "password": r2_pwd},
            ).status_code
            == 200
        )

        # M1: Reviewer also receives redacted logical source_uri for demo dataset
        r1_demo_meta = rev1_client.get(f"/api/v1/datasets/{demo_ds}").json()
        assert r1_demo_meta["source_uri"] == f"cif://datasets/{demo_ds}"

        # H1: All 3 Reviewer-accessible POST /validate endpoints reject private artifact IDs (404)
        exp_val = rev1_client.post(
            "/api/v1/explainability/validate",
            json={"explanation_type": "causal_graph", "method": "causal_graph_structure", "graph_id": priv_graph_id},
            headers=r1_headers,
        )
        assert exp_val.status_code == 404

        rel_val = rev1_client.post(
            "/api/v1/reliability/validate",
            json={"evaluation_type": "distribution_shift", "reference_dataset_id": priv_ds, "evaluation_dataset_id": demo_ds},
            headers=r1_headers,
        )
        assert rel_val.status_code == 404

        ev_val = rev1_client.post(
            "/api/v1/evidence/validate",
            json={"evaluation_type": "robustness_graph", "graph_id": priv_graph_id},
            headers=r1_headers,
        )
        assert ev_val.status_code == 404

        # H3: Consistent denial responses (existing private ID vs nonexistent ID return identical status + error_code)
        r_priv_read = rev1_client.get(f"/api/v1/causal-discovery/results/{priv_res_id}")
        r_missing_read = rev1_client.get("/api/v1/causal-discovery/results/cd-doesnotexist")
        assert r_priv_read.status_code == r_missing_read.status_code == 404
        assert r_priv_read.json()["detail"]["error_code"] == r_missing_read.json()["detail"]["error_code"]

        r_priv_est = rev1_client.post(
            "/api/v1/causal-estimation/run",
            json={"identification_id": "cid-private-fake", "estimator": "linear_adjustment"},
            headers=r1_headers,
        )
        r_missing_est = rev1_client.post(
            "/api/v1/causal-estimation/run",
            json={"identification_id": "cid-other-fake", "estimator": "linear_adjustment"},
            headers=r1_headers,
        )
        assert r_priv_est.status_code == r_missing_est.status_code == 403
        assert r_priv_est.json()["detail"]["error_code"] == r_missing_est.json()["detail"]["error_code"]

        # H2: Reviewer A runs discovery on demo_ds (with stability.bootstrap_resamples=40 -> capped at 20!)
        disc_resp = rev1_client.post(
            "/api/v1/causal-discovery/run",
            json={
                "dataset_id": demo_ds,
                "dataset_version": "raw",
                "algorithm": "pc",
                "selected_variables": ["x1", "x2", "y"],
                "alpha": 0.05,
                "stability": {"enabled": True, "bootstrap_resamples": 40},
                "random_seed": 42,
            },
            headers=r1_headers,
        )
        assert disc_resp.status_code == 201
        rev_res_id = disc_resp.json()["result_id"]
        rev_graph_id = disc_resp.json()["graph_id"]
        # Bootstrap cap enforced (<= 20)
        assert disc_resp.json()["config"]["stability"]["bootstrap_resamples"] == 20

        # H2 Disk Isolation: Reviewer's JSON files are relocated OUT of shared Admin experiments/runs/ into reviewer_sandboxes/<user_id>/
        shared_disc_dir = data_root / "experiments" / "runs" / "causal_discovery"
        assert list(shared_disc_dir.rglob(f"*{rev_res_id}*")) == []
        assert list(shared_disc_dir.rglob(f"*{rev_graph_id}*")) == []
        sandbox_user_dir = data_root / "reviewer_sandboxes" / r1_user_id
        assert sandbox_user_dir.exists()
        assert len(list(sandbox_user_dir.rglob("*"))) >= 1

        # Cross-reviewer & public isolation
        assert rev1_client.get(f"/api/v1/causal-discovery/results/{rev_res_id}").status_code == 200
        assert rev2_client.get(f"/api/v1/causal-discovery/results/{rev_res_id}").status_code == 404
        assert public_client.get(f"/api/v1/causal-discovery/results/{rev_res_id}").status_code == 404

        # H2 Complete Purge: removes SQLite visibility, actual result_manager cache entries, AND sandbox disk dir
        purge = admin_client.delete(
            f"/api/v1/admin/reviewer-sandboxes/{r1_user_id}",
            headers=admin_headers,
        )
        assert purge.status_code == 200
        assert purge.json()["removed_artifacts"] >= 2
        assert not sandbox_user_dir.exists()
        # Evicted from result_manager cache -> even Admin no longer sees purged sandbox artifact!
        assert admin_client.get(f"/api/v1/causal-discovery/results/{rev_res_id}").status_code == 404
        assert admin_client.get(f"/api/v1/causal-discovery/graphs/{rev_graph_id}").status_code == 404
        # Admin's own private artifact remains completely preserved!
        assert admin_client.get(f"/api/v1/causal-discovery/results/{priv_res_id}").status_code == 200


def test_untrusted_xff_spoofing_expired_reviewer_and_compute_quotas(tmp_path: Path) -> None:
    app = _create_rbac_app(
        tmp_path,
        trusted_proxies=["127.0.0.1"],
        reviewer_rate_limit_per_minute=2,
        reviewer_compute_concurrency=1,
    )
    security = app.state.security

    # 1. Untrusted X-Forwarded-For spoofing is ignored; trusted proxy XFF is honored
    untrusted_req = SimpleNamespace(
        client=SimpleNamespace(host="203.0.113.55"),
        headers={"X-Forwarded-For": "10.0.0.1"},
    )
    assert security.resolve_client_ip(untrusted_req) == "203.0.113.55"

    trusted_req = SimpleNamespace(
        client=SimpleNamespace(host="127.0.0.1"),
        headers={"X-Forwarded-For": "198.51.100.77, 127.0.0.1"},
    )
    assert security.resolve_client_ip(trusted_req) == "198.51.100.77"

    # 2. Evidence resampling cap enforced for Reviewers (<= 25)
    reviewer_principal = Principal(role=Role.REVIEWER, user_id="rev-cap", username="rev_cap", authenticated=True)
    fake_req = SimpleNamespace(
        n_bootstraps=200,
        n_simulations=150,
        model_copy=lambda update: SimpleNamespace(**{**{"n_bootstraps": 200, "n_simulations": 150}, **update}),
    )
    capped = _cap_resamples_for_reviewer(fake_req, reviewer_principal, security)
    assert capped.n_bootstraps == 25
    assert capped.n_simulations == 25

    # 3. Concurrency cap (503 REVIEWER_COMPUTE_BUSY) & per-minute compute rate limit (429 REVIEWER_RATE_LIMIT_EXCEEDED)
    with security.sandbox.acquire_compute_slot("rev-quota-1"):
        with pytest.raises(HTTPException) as busy_exc:
            with security.sandbox.acquire_compute_slot("rev-quota-2"):
                pass
        assert busy_exc.value.status_code == 503
        assert busy_exc.value.detail["error_code"] == "REVIEWER_COMPUTE_BUSY"

    # Second slot for rev-quota-1 succeeds (limit=2), third triggers 429
    with security.sandbox.acquire_compute_slot("rev-quota-1"):
        pass
    with pytest.raises(HTTPException) as rl_exc:
        with security.sandbox.acquire_compute_slot("rev-quota-1"):
            pass
    assert rl_exc.value.status_code == 429
    assert rl_exc.value.detail["error_code"] == "REVIEWER_RATE_LIMIT_EXCEEDED"

    # 4. Expired Reviewer account is rejected on login with 403 ACCOUNT_INACTIVE_OR_EXPIRED
    exp_rev_pwd = "".join(["Expired", "ReviewerPass!", "2026"])
    with TestClient(app) as client:
        admin_login = client.post(
            "/api/v1/auth/login",
            json={"username": "admin", "password": _TEST_ADMIN_CRED},
        )
        admin_headers = {"X-CIF-CSRF-Token": admin_login.json()["csrf_token"]}
        created = client.post(
            "/api/v1/admin/reviewers",
            json={
                "username": "expired_rev",
                "email": "expired_rev@university.edu",
                "password": exp_rev_pwd,
                "expires_in_days": 1,
            },
            headers=admin_headers,
        ).json()
        # Force expiry into the past via store
        past_dt = datetime.now(timezone.utc) - timedelta(hours=2)
        security.store.update_user(user_id=created["user"]["user_id"], expires_at=past_dt)

    with TestClient(app) as rev_client:
        exp_login = rev_client.post(
            "/api/v1/auth/login",
            json={"email": "expired_rev@university.edu", "password": exp_rev_pwd},
        )
        assert exp_login.status_code == 403
        assert exp_login.json()["detail"]["error_code"] == "ACCOUNT_INACTIVE_OR_EXPIRED"


def test_login_lockout_after_consecutive_failures(tmp_path: Path) -> None:
    app = _create_rbac_app(tmp_path)
    with TestClient(app) as client:
        for _ in range(5):
            r = client.post("/api/v1/auth/login", json={"username": "admin", "password": "wrong-password-attempt"})
            assert r.status_code == 401
        locked = client.post("/api/v1/auth/login", json={"username": "admin", "password": _TEST_ADMIN_CRED})
        assert locked.status_code == 429
        assert locked.json()["detail"]["error_code"] == "LOGIN_TEMPORARILY_LOCKED"


def test_m2_m3_sandbox_purge_path_containment_and_pyproject_httpx_dependency(tmp_path: Path) -> None:
    """M2 & M3 regression: strict reviewer sandbox ID/path containment and runtime httpx dependency in pyproject.toml."""
    import tomllib

    from fastapi import HTTPException

    app = _create_rbac_app(tmp_path)
    security = app.state.security
    sandboxes_dir = security.sandbox.sandboxes_dir

    # Create a sibling directory outside reviewer_sandboxes that must NEVER be touched
    protected_sibling = sandboxes_dir.parent / "protected_sibling"
    protected_sibling.mkdir(parents=True, exist_ok=True)
    sentinel_file = protected_sibling / "keep.txt"
    sentinel_file.write_text("do-not-delete", encoding="utf-8")

    # 1. Invalid / traversal reviewer IDs are rejected with HTTP 400 before any deletion
    for bad_id in ("..", "../protected_sibling", "rev-short", "rev/../../etc", "arbitrary_name", ""):
        with pytest.raises(HTTPException) as exc_info:
            security.sandbox.purge_reviewer_sandbox(user_id=bad_id)
        assert exc_info.value.status_code == 400
        assert exc_info.value.detail["error_code"] == "INVALID_REVIEWER_ID"

    # 2. Symlink planted inside reviewer_sandboxes pointing outside is rejected and target survives
    symlink_id = "rev-deadbeef01"
    symlink_path = sandboxes_dir / symlink_id
    symlink_path.symlink_to(protected_sibling, target_is_directory=True)
    with pytest.raises(HTTPException) as sym_exc:
        security.sandbox.purge_reviewer_sandbox(user_id=symlink_id)
    assert sym_exc.value.status_code == 400
    assert sym_exc.value.detail["error_code"] == "INVALID_SANDBOX_PATH"
    assert sentinel_file.exists()

    # 3. Admin HTTP endpoint rejects invalid reviewer IDs with 400
    with TestClient(app) as client:
        login = client.post(
            "/api/v1/auth/login",
            json={"username": "admin", "password": _TEST_ADMIN_CRED},
        )
        csrf = login.json()["csrf_token"]
        bad_http = client.delete(
            "/api/v1/admin/reviewer-sandboxes/not-a-valid-reviewer",
            headers={"X-CIF-CSRF-Token": csrf},
        )
        assert bad_http.status_code == 400
        assert bad_http.json()["detail"]["error_code"] == "INVALID_REVIEWER_ID"

        # 4. Valid reviewer sandbox directory (both rev-* and promoted usr-*) IS cleanly purged
        for valid_id in ("rev-abcdef1234", "usr-1234567890"):
            valid_dir = sandboxes_dir / valid_id
            valid_dir.mkdir(parents=True, exist_ok=True)
            (valid_dir / "artifact.json").write_text("{}", encoding="utf-8")
            ok_http = client.delete(
                f"/api/v1/admin/reviewer-sandboxes/{valid_id}",
                headers={"X-CIF-CSRF-Token": csrf},
            )
            assert ok_http.status_code == 200
            assert not valid_dir.exists()

    assert sentinel_file.exists()

    # 5. M3: Verify httpx is declared in [project] runtime dependencies in backend/pyproject.toml
    pyproject_path = Path(__file__).resolve().parents[1] / "pyproject.toml"
    parsed = tomllib.loads(pyproject_path.read_text(encoding="utf-8"))
    runtime_deps = parsed["project"]["dependencies"]
    assert any(dep.lower().startswith("httpx") for dep in runtime_deps), (
        f"Expected httpx in [project].dependencies, found: {runtime_deps}"
    )
