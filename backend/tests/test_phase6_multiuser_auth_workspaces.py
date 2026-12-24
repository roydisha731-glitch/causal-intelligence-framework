"""Comprehensive regression tests for CIF's Unified Email/Password Auth, Immediate Registration,
Admin User-to-Reviewer Promotion, Single-Use Password Reset Links, and Multi-User Workspace Isolation.
"""

from __future__ import annotations

import sqlite3
from datetime import datetime, timedelta, timezone
from pathlib import Path

from fastapi.testclient import TestClient

from cif.core.config import CIFSettings
from cif.main import create_app
from cif.security import Role, Visibility


def _make_phase6_app(tmp_path: Path, *, bootstrap: bool = True, **overrides):
    defaults = dict(
        environment="development",
        auth_mode="rbac",
        auth_enabled=False,
        data_root=str(tmp_path),
        email_provider="dev_console",
        frontend_base_url="https://cif.example.org",
        pii_encryption_key="test-phase6-pii-encryption-key-0123456789",
        otp_pepper="test-phase6-otp-pepper-0123456789",
        password_reset_ttl_minutes=30,
        password_reset_cooldown_seconds=60,
        user_max_upload_size_mb=1,
        user_storage_quota_mb=10,
        user_max_datasets=2,
        user_max_models=2,
        user_compute_hourly_limit=50,
    )
    defaults.update(overrides)
    settings = CIFSettings(**defaults)
    app = create_app(settings=settings)
    if bootstrap:
        app.state.security.bootstrap_admin(
            username="phase6_admin",
            password="AdminStrongPassword!2026",
            email="admin@cif.example.org",
        )
    return app


def _sample_csv_bytes(rows: int = 40, seed_offset: int = 0) -> bytes:
    lines = ["age,severity,treatment,recovery"]
    for i in range(rows):
        age = 30 + ((i + seed_offset) % 40)
        sev = round(1.5 + ((i * 3 + seed_offset) % 10) * 0.4, 2)
        trt = 1 if (i + seed_offset) % 2 == 0 else 0
        rec = round(50.0 + 12.0 * trt - 2.5 * sev + 0.15 * age + ((i % 5) - 2) * 0.3, 2)
        lines.append(f"{age},{sev},{trt},{rec}")
    return ("\n".join(lines) + "\n").encode("utf-8")


def _register_user(client: TestClient, *, name: str, email: str, dob: str, password: str) -> dict:
    reg = client.post(
        "/api/v1/auth/register",
        json={
            "full_name": name,
            "email": email,
            "date_of_birth": dob,
            "password": password,
            "confirm_password": password,
        },
    )
    assert reg.status_code == 201, reg.text
    return reg.json()


def test_immediate_registration_dob_encryption_no_role_selection_and_legacy_unverified_login(tmp_path: Path) -> None:
    # Registration works WITHOUT any email provider configured!
    app = _make_phase6_app(tmp_path, email_provider=None)
    client = TestClient(app)

    # 1. Underage DOB, password-contains-DOB, and public role selection are all rejected
    bad_age = client.post(
        "/api/v1/auth/register",
        json={
            "full_name": "Too Young",
            "email": "young@example.org",
            "date_of_birth": "2020-05-15",
            "password": "ValidPassword123!",
            "confirm_password": "ValidPassword123!",
        },
    )
    assert bad_age.status_code == 422

    dob_in_pwd = client.post(
        "/api/v1/auth/register",
        json={
            "full_name": "DOB Password",
            "email": "dobpwd@example.org",
            "date_of_birth": "1994-08-21",
            "password": "My19940821Password!",
            "confirm_password": "My19940821Password!",
        },
    )
    assert dob_in_pwd.status_code == 422

    role_escalation = client.post(
        "/api/v1/auth/register",
        json={
            "full_name": "Role Escalator",
            "email": "escalate@example.org",
            "date_of_birth": "1991-05-10",
            "password": "StrongCausalPassword2026!",
            "confirm_password": "StrongCausalPassword2026!",
            "role": "admin",
        },
    )
    assert role_escalation.status_code == 422

    # 2. Successful registration immediately creates an active Role.USER account + session cookie (no OTP!)
    reg = client.post(
        "/api/v1/auth/register",
        json={
            "full_name": "Dr. Alice Researcher",
            "email": "Alice@University.edu",
            "date_of_birth": "1992-04-18",
            "password": "StrongCausalPassword2026!",
            "confirm_password": "StrongCausalPassword2026!",
        },
    )
    assert reg.status_code == 201, reg.text
    me = reg.json()
    assert me["authenticated"] is True
    assert me["role"] == "user"
    assert me["email"] == "alice@university.edu"
    assert me["email_verified"] is True
    assert me["csrf_token"]
    assert me["workspace_quota"] is not None
    assert "1992-04-18" not in reg.text

    # Duplicate email rejected with HTTP 409
    dup = client.post(
        "/api/v1/auth/register",
        json={
            "full_name": "Duplicate Alice",
            "email": "alice@university.edu",
            "date_of_birth": "1992-04-18",
            "password": "StrongCausalPassword2026!",
            "confirm_password": "StrongCausalPassword2026!",
        },
    )
    assert dup.status_code == 409
    assert dup.json()["detail"]["error_code"] == "EMAIL_ALREADY_REGISTERED"

    # DOB is encrypted at rest in SQLite and never stored in plaintext
    with sqlite3.connect(app.state.settings.security_db_path) as conn:
        row = conn.execute(
            "SELECT date_of_birth_enc FROM users WHERE email = ?",
            ("alice@university.edu",),
        ).fetchone()
    assert row is not None
    assert row[0].startswith("pii_v1$")
    assert "1992-04-18" not in row[0]

    # 3. Legacy pre-migration unverified user row (email_verified = 0) can immediately log in without OTP!
    with sqlite3.connect(app.state.settings.security_db_path) as conn:
        conn.execute("UPDATE users SET email_verified = 0 WHERE email = ?", ("alice@university.edu",))
        conn.commit()

    legacy_client = TestClient(app)
    legacy_login = legacy_client.post(
        "/api/v1/auth/login",
        json={"email": "alice@university.edu", "password": "StrongCausalPassword2026!"},
    )
    assert legacy_login.status_code == 200, legacy_login.text
    assert legacy_login.json()["authenticated"] is True
    assert legacy_login.json()["role"] == "user"
    assert legacy_login.json()["email_verified"] is True

    # Removed OTP endpoints return 404
    assert legacy_client.post("/api/v1/auth/verify-email", json={"email": "alice@university.edu", "otp": "123456"}).status_code == 404
    assert legacy_client.post("/api/v1/auth/resend-otp", json={"email": "alice@university.edu"}).status_code == 404


def test_password_reset_link_single_use_expiry_change_password_and_session_revocation(tmp_path: Path) -> None:
    app = _make_phase6_app(tmp_path)
    c1 = TestClient(app)
    c2 = TestClient(app)

    auth1 = _register_user(
        c1,
        name="Bob Analyst",
        email="bob@lab.org",
        dob="1988-11-02",
        password="InitialPassword2026!",
    )
    csrf1 = auth1["csrf_token"]

    # Second session on c2 via unified email + password login
    login2 = c2.post(
        "/api/v1/auth/login",
        json={"email": "bob@lab.org", "password": "InitialPassword2026!"},
    )
    assert login2.status_code == 200
    csrf2 = login2.json()["csrf_token"]

    # List active sessions from c1 -> sees both
    sessions = c1.get("/api/v1/auth/sessions")
    assert sessions.status_code == 200
    assert len(sessions.json()) == 2
    other_sess = [s for s in sessions.json() if not s["is_current"]][0]

    # Revoke c2 session from c1
    rev = c1.delete(
        f"/api/v1/auth/sessions/{other_sess['session_id']}",
        headers={"X-CIF-CSRF-Token": csrf1},
    )
    assert rev.status_code == 200
    assert c2.get("/api/v1/auth/me").json()["authenticated"] is False

    # Change password from c1
    chg = c1.post(
        "/api/v1/auth/change-password",
        json={
            "current_password": "InitialPassword2026!",
            "new_password": "UpdatedStrongPassword2026!",
            "confirm_password": "UpdatedStrongPassword2026!",
        },
        headers={"X-CIF-CSRF-Token": csrf1},
    )
    assert chg.status_code == 200

    # Forgot password -> single-use reset link emailed -> reset revokes ALL existing sessions (including c1)
    fp = c2.post("/api/v1/auth/forgot-password", json={"email": "bob@lab.org"})
    assert fp.status_code == 200
    reset_msg = [m for m in app.state.security.email_provider.sent_messages if m.purpose == "password_reset"][-1]
    assert reset_msg.reset_url and reset_msg.reset_url.startswith("https://cif.example.org/?reset_token=")
    assert reset_msg.reset_token and len(reset_msg.reset_token) >= 32

    rst = c2.post(
        "/api/v1/auth/reset-password",
        json={
            "token": reset_msg.reset_token,
            "new_password": "RecoveredPassword2026!",
            "confirm_password": "RecoveredPassword2026!",
        },
    )
    assert rst.status_code == 200, rst.text
    assert rst.json()["sessions_revoked"] >= 1
    assert c1.get("/api/v1/auth/me").json()["authenticated"] is False

    # Token is strictly single-use (replay rejected)
    replay = c2.post(
        "/api/v1/auth/reset-password",
        json={
            "token": reset_msg.reset_token,
            "new_password": "AnotherPassword2026!",
            "confirm_password": "AnotherPassword2026!",
        },
    )
    assert replay.status_code == 400
    assert replay.json()["detail"]["error_code"] == "RESET_TOKEN_INVALID_OR_EXPIRED"

    # Login succeeds with recovered password
    relogin = c2.post(
        "/api/v1/auth/login",
        json={"email": "bob@lab.org", "password": "RecoveredPassword2026!"},
    )
    assert relogin.status_code == 200
    assert csrf2 != relogin.json()["csrf_token"]


def test_expired_password_reset_link_rejected(tmp_path: Path) -> None:
    app = _make_phase6_app(tmp_path)
    client = TestClient(app)
    _register_user(
        client,
        name="Expired Reset User",
        email="expired@example.org",
        dob="1995-03-10",
        password="ObservatoryCheck2026!",
    )
    assert client.post("/api/v1/auth/forgot-password", json={"email": "expired@example.org"}).status_code == 200
    token = app.state.security.email_provider.sent_messages[-1].reset_token
    assert token

    past_iso = (datetime.now(timezone.utc) - timedelta(minutes=60)).isoformat()
    with sqlite3.connect(app.state.settings.security_db_path) as conn:
        conn.execute("UPDATE password_reset_tokens SET expires_at = ?", (past_iso,))
        conn.commit()

    res = client.post(
        "/api/v1/auth/reset-password",
        json={
            "token": token,
            "new_password": "FreshStrongPassword2026!",
            "confirm_password": "FreshStrongPassword2026!",
        },
    )
    assert res.status_code == 400
    assert res.json()["detail"]["error_code"] == "RESET_TOKEN_EXPIRED"


def test_admin_promotes_registered_user_to_reviewer_and_preserves_rbac_boundaries(tmp_path: Path) -> None:
    app = _make_phase6_app(tmp_path)
    admin_c = TestClient(app)
    user_c = TestClient(app)

    # Admin signs in with email + password
    adm_login = admin_c.post(
        "/api/v1/auth/login",
        json={"email": "admin@cif.example.org", "password": "AdminStrongPassword!2026"},
    )
    assert adm_login.status_code == 200
    adm_csrf = adm_login.json()["csrf_token"]

    # Admin uploads a PRIVATE dataset and a REVIEWER_DEMO dataset
    priv_ds = admin_c.post(
        "/api/v1/datasets/upload",
        files={"file": ("admin_priv.csv", _sample_csv_bytes(25, 1), "text/csv")},
        data={"domain_type": "healthcare", "dataset_name": "Admin Private Study"},
        headers={"X-CIF-CSRF-Token": adm_csrf},
    ).json()["dataset_id"]

    demo_ds = admin_c.post(
        "/api/v1/datasets/upload",
        files={"file": ("rev_demo.csv", _sample_csv_bytes(25, 2), "text/csv")},
        data={"domain_type": "healthcare", "dataset_name": "Approved Reviewer Demo"},
        headers={"X-CIF-CSRF-Token": adm_csrf},
    ).json()["dataset_id"]
    assert (
        admin_c.put(
            f"/api/v1/admin/visibility/dataset/{demo_ds}",
            json={"visibility": Visibility.REVIEWER_DEMO.value, "allow_raw_preview": True},
            headers={"X-CIF-CSRF-Token": adm_csrf},
        ).status_code
        == 200
    )

    # Ordinary user registers -> Role.USER
    usr_auth = _register_user(
        user_c,
        name="Prof. Reviewer Candidate",
        email="candidate@university.edu",
        dob="1985-03-14",
        password="AcademicReviewPass2026!",
    )
    assert usr_auth["role"] == "user"
    usr_id = usr_auth["user_id"]

    # Admin CANNOT promote to Admin via web API (403 ROLE_CHANGE_FORBIDDEN)
    bad_promote = admin_c.patch(
        f"/api/v1/admin/users/{usr_id}",
        json={"role": "admin"},
        headers={"X-CIF-CSRF-Token": adm_csrf},
    )
    assert bad_promote.status_code == 403
    assert bad_promote.json()["detail"]["error_code"] == "ROLE_CHANGE_FORBIDDEN"

    # Admin promotes registered user to Academic Reviewer (revokes prior Role.USER session)
    promoted = admin_c.patch(
        f"/api/v1/admin/users/{usr_id}",
        json={"role": "reviewer", "expires_in_days": 14, "notes": "Peer review committee"},
        headers={"X-CIF-CSRF-Token": adm_csrf},
    )
    assert promoted.status_code == 200, promoted.text
    assert promoted.json()["role"] == "reviewer"
    assert promoted.json()["expires_at"] is not None

    # Old Role.USER session was revoked automatically on role change
    assert user_c.get("/api/v1/auth/me").json()["authenticated"] is False

    # User logs in with the SAME email and password -> now has Reviewer role & permissions!
    rev_login = user_c.post(
        "/api/v1/auth/login",
        json={"email": "candidate@university.edu", "password": "AcademicReviewPass2026!"},
    )
    assert rev_login.status_code == 200
    assert rev_login.json()["role"] == "reviewer"

    # Reviewer sees reviewer_demo dataset, CANNOT see Admin private dataset, CANNOT access Admin endpoints
    rev_ds_ids = {d["dataset_id"] for d in user_c.get("/api/v1/datasets").json()}
    assert demo_ds in rev_ds_ids
    assert priv_ds not in rev_ds_ids
    assert user_c.get(f"/api/v1/datasets/{priv_ds}").status_code == 404
    assert user_c.get("/api/v1/admin/users").status_code == 403

    # Admin demotes Reviewer back to Registered User
    demoted = admin_c.patch(
        f"/api/v1/admin/users/{usr_id}",
        json={"role": "user", "clear_expiration": True},
        headers={"X-CIF-CSRF-Token": adm_csrf},
    )
    assert demoted.status_code == 200
    assert demoted.json()["role"] == "user"
    assert demoted.json()["expires_at"] is None
    assert user_c.get("/api/v1/auth/me").json()["authenticated"] is False


def test_multiuser_workspace_isolation_real_scientific_workflow_and_quotas(tmp_path: Path) -> None:
    app = _make_phase6_app(tmp_path)
    admin_client = TestClient(app)
    user_a = TestClient(app)
    user_b = TestClient(app)

    adm_login = admin_client.post(
        "/api/v1/auth/login",
        json={"email": "admin@cif.example.org", "password": "AdminStrongPassword!2026"},
    )
    adm_csrf = adm_login.json()["csrf_token"]

    priv_up = admin_client.post(
        "/api/v1/datasets/upload",
        files={"file": ("admin_private.csv", _sample_csv_bytes(30, 1), "text/csv")},
        data={"domain_type": "healthcare", "dataset_name": "Admin Private Cohort"},
        headers={"X-CIF-CSRF-Token": adm_csrf},
    )
    assert priv_up.status_code == 201
    admin_private_ds_id = priv_up.json()["dataset_id"]

    sample_up = admin_client.post(
        "/api/v1/datasets/upload",
        files={"file": ("public_sample.csv", _sample_csv_bytes(35, 2), "text/csv")},
        data={"domain_type": "healthcare", "dataset_name": "Public Synthetic Healthcare Sample"},
        headers={"X-CIF-CSRF-Token": adm_csrf},
    )
    assert sample_up.status_code == 201
    sample_ds_id = sample_up.json()["dataset_id"]

    assert (
        admin_client.put(
            f"/api/v1/admin/visibility/dataset/{sample_ds_id}",
            json={"visibility": Visibility.PUBLISHED_PUBLIC.value, "allow_raw_preview": True},
            headers={"X-CIF-CSRF-Token": adm_csrf},
        ).status_code
        == 200
    )

    auth_a = _register_user(
        user_a,
        name="User Alpha",
        email="alpha@research.org",
        dob="1990-01-10",
        password="CausalStudyPass2026!",
    )
    csrf_a = auth_a["csrf_token"]
    _register_user(
        user_b,
        name="User Beta",
        email="beta@research.org",
        dob="1991-02-20",
        password="ObservatoryVault2026!",
    )

    assert user_a.get("/api/v1/datasets").json() == []
    assert user_b.get("/api/v1/datasets").json() == []
    assert user_a.get(f"/api/v1/datasets/{admin_private_ds_id}").status_code == 404

    up_a = user_a.post(
        "/api/v1/datasets/upload",
        files={"file": ("alpha_study.csv", _sample_csv_bytes(45, 5), "text/csv")},
        data={"domain_type": "healthcare", "dataset_name": "Alpha Private Dataset"},
        headers={"X-CIF-CSRF-Token": csrf_a},
    )
    assert up_a.status_code == 201, up_a.text
    ds_a = up_a.json()["dataset_id"]
    assert up_a.json()["metadata"]["source_uri"] == f"cif://datasets/{ds_a}"
    assert str(tmp_path) not in up_a.text

    user_a_dir = tmp_path / "workspaces" / "users" / auth_a["user_id"]
    assert user_a_dir.exists()

    assert user_b.get("/api/v1/datasets").json() == []
    assert user_b.get(f"/api/v1/datasets/{ds_a}").status_code == 404
    assert user_b.get(f"/api/v1/datasets/{ds_a}/preview").status_code == 404
    admin_ds_ids = {d["dataset_id"] for d in admin_client.get("/api/v1/datasets").json()}
    assert ds_a not in admin_ds_ids

    train_a = user_a.post(
        "/api/v1/predictive/train",
        json={
            "dataset_id": ds_a,
            "dataset_version": "raw",
            "task_type": "regression",
            "algorithm": "linear_regression",
            "target_column": "recovery",
            "feature_columns": ["age", "severity", "treatment"],
        },
        headers={"X-CIF-CSRF-Token": csrf_a},
    )
    assert train_a.status_code == 201, train_a.text
    model_a = train_a.json()["model_id"]
    assert user_b.get("/api/v1/predictive/models").json() == []
    assert user_b.get(f"/api/v1/predictive/models/{model_a}").status_code == 404

    disc_a = user_a.post(
        "/api/v1/causal-discovery/run",
        json={
            "dataset_id": ds_a,
            "dataset_version": "raw",
            "algorithm": "ges",
            "selected_variables": ["age", "severity", "treatment", "recovery"],
            "stability": {"enabled": False, "bootstrap_resamples": 40},
        },
        headers={"X-CIF-CSRF-Token": csrf_a},
    )
    assert disc_a.status_code == 201, disc_a.text
    disc_id_a = disc_a.json()["result_id"]
    assert user_b.get("/api/v1/causal-discovery/results").json() == []
    assert user_b.get(f"/api/v1/causal-discovery/results/{disc_id_a}").status_code == 404

    assert user_a.get("/api/v1/admin/users").status_code == 403
    assert user_a.get("/api/v1/admin/audit-logs").status_code == 403

    clone_res = user_a.post(
        f"/api/v1/workspace/clone-sample/{sample_ds_id}",
        headers={"X-CIF-CSRF-Token": csrf_a},
    )
    assert clone_res.status_code == 201, clone_res.text
    cloned_ds_id = clone_res.json()["dataset_id"]
    assert cloned_ds_id != sample_ds_id
    assert (
        user_a.post(
            f"/api/v1/workspace/clone-sample/{admin_private_ds_id}",
            headers={"X-CIF-CSRF-Token": csrf_a},
        ).status_code
        == 403
    )

    over_quota = user_a.post(
        "/api/v1/datasets/upload",
        files={"file": ("third.csv", _sample_csv_bytes(20, 9), "text/csv")},
        data={"domain_type": "healthcare"},
        headers={"X-CIF-CSRF-Token": csrf_a},
    )
    assert over_quota.status_code == 429

    assert (
        user_a.delete(f"/api/v1/workspace/datasets/{cloned_ds_id}", headers={"X-CIF-CSRF-Token": csrf_a}).status_code
        == 200
    )
    assert len(user_a.get("/api/v1/datasets").json()) == 1
    assert sample_ds_id in {d["dataset_id"] for d in admin_client.get("/api/v1/datasets").json()}

    assert (
        user_a.delete(f"/api/v1/workspace/artifacts/model/{model_a}", headers={"X-CIF-CSRF-Token": csrf_a}).status_code
        == 200
    )
    assert user_a.get("/api/v1/predictive/models").json() == []

    bad_del = user_a.request(
        "DELETE",
        "/api/v1/workspace/account",
        json={"current_password": "CausalStudyPass2026!", "confirm_phrase": "WRONG"},
        headers={"X-CIF-CSRF-Token": csrf_a},
    )
    assert bad_del.status_code == 422

    ok_del = user_a.request(
        "DELETE",
        "/api/v1/workspace/account",
        json={"current_password": "CausalStudyPass2026!", "confirm_phrase": "DELETE MY WORKSPACE"},
        headers={"X-CIF-CSRF-Token": csrf_a},
    )
    assert ok_del.status_code == 200
    assert ok_del.json()["workspace_purged"] is True
    assert not user_a_dir.exists()
    assert user_a.get("/api/v1/auth/me").json()["authenticated"] is False

    rem_users = admin_client.get("/api/v1/admin/users?role=user").json()
    assert any(u["email"] == "beta@research.org" for u in rem_users)
    assert admin_private_ds_id in {d["dataset_id"] for d in admin_client.get("/api/v1/datasets").json()}


def test_h1_workspace_deletion_rejects_glob_and_path_traversal_payloads(tmp_path: Path) -> None:
    app = _make_phase6_app(tmp_path)
    user = TestClient(app)
    auth = _register_user(
        user,
        name="H1 Guard User",
        email="h1guard@lab.org",
        dob="1991-06-14",
        password="CausalGuardPass2026!",
    )
    csrf = auth["csrf_token"]
    up = user.post(
        "/api/v1/datasets/upload",
        files={"file": ("cohort.csv", _sample_csv_bytes(25, 1), "text/csv")},
        data={"domain_type": "healthcare", "dataset_name": "Protected Dataset"},
        headers={"X-CIF-CSRF-Token": csrf},
    )
    assert up.status_code == 201
    ds_id = up.json()["dataset_id"]

    for malicious_id in ["*", "ds-*", "ds-?", "[a-z]*", "%2e%2e", "..%2Fraw", "bad id"]:
        r_ds = user.delete(
            f"/api/v1/workspace/datasets/{malicious_id}",
            headers={"X-CIF-CSRF-Token": csrf},
        )
        assert r_ds.status_code in (400, 404)
        r_art = user.delete(
            f"/api/v1/workspace/artifacts/model/{malicious_id}",
            headers={"X-CIF-CSRF-Token": csrf},
        )
        assert r_art.status_code in (400, 404)

    remaining = user.get("/api/v1/datasets").json()
    assert len(remaining) == 1
    assert remaining[0]["dataset_id"] == ds_id


def test_h2_workspace_summary_for_admin_reviewer_and_user_hides_private_admin_counts(tmp_path: Path) -> None:
    app = _make_phase6_app(tmp_path)
    admin_c = TestClient(app)
    rev_c = TestClient(app)
    user_c = TestClient(app)

    adm_csrf = admin_c.post(
        "/api/v1/auth/login",
        json={"email": "admin@cif.example.org", "password": "AdminStrongPassword!2026"},
    ).json()["csrf_token"]

    priv = admin_c.post(
        "/api/v1/datasets/upload",
        files={"file": ("secret_admin.csv", _sample_csv_bytes(20, 3), "text/csv")},
        data={"domain_type": "healthcare", "dataset_name": "Admin Secret"},
        headers={"X-CIF-CSRF-Token": adm_csrf},
    )
    assert priv.status_code == 201

    rev_pwd = "ReviewerStrongPass2026!"
    rev_resp = admin_c.post(
        "/api/v1/admin/reviewers",
        json={
            "username": "prof_h2_reviewer",
            "email": "prof_h2@university.edu",
            "password": rev_pwd,
            "expires_in_days": 7,
        },
        headers={"X-CIF-CSRF-Token": adm_csrf},
    )
    assert rev_resp.status_code == 201

    rev_login = rev_c.post("/api/v1/auth/login", json={"email": "prof_h2@university.edu", "password": rev_pwd})
    assert rev_login.status_code == 200

    adm_sum = admin_c.get("/api/v1/workspace/summary")
    assert adm_sum.status_code == 200
    assert adm_sum.json()["quota"] is None
    assert adm_sum.json()["counts"]["datasets"] == 1

    rev_sum = rev_c.get("/api/v1/workspace/summary")
    assert rev_sum.status_code == 200
    assert rev_sum.json()["quota"] is None
    assert rev_sum.json()["counts"]["datasets"] == 0

    _register_user(
        user_c,
        name="Summary User",
        email="sumuser@lab.org",
        dob="1990-07-07",
        password="WorkspaceSummary2026!",
    )
    usr_sum = user_c.get("/api/v1/workspace/summary")
    assert usr_sum.status_code == 200
    assert usr_sum.json()["quota"] is not None
    assert usr_sum.json()["counts"]["datasets"] == 0


def test_h3_atomic_v1_to_v4_sqlite_migration_preserves_data_and_rolls_back_on_fault(tmp_path: Path) -> None:
    from cif.security.store import SecurityStore

    v1_db = tmp_path / "security_v1.db"
    with sqlite3.connect(v1_db) as conn:
        conn.executescript(
            """
            CREATE TABLE schema_migrations (version INTEGER PRIMARY KEY, applied_at TEXT NOT NULL);
            INSERT INTO schema_migrations (version, applied_at) VALUES (1, '2026-01-01T00:00:00+00:00');
            CREATE TABLE users (
                user_id TEXT PRIMARY KEY,
                username TEXT NOT NULL UNIQUE,
                email TEXT,
                role TEXT NOT NULL CHECK (role IN ('admin', 'reviewer')),
                password_hash TEXT,
                access_code_hash TEXT,
                is_active INTEGER NOT NULL DEFAULT 1,
                expires_at TEXT,
                created_at TEXT NOT NULL,
                created_by TEXT,
                last_login_at TEXT,
                failed_login_count INTEGER NOT NULL DEFAULT 0,
                locked_until TEXT,
                notes TEXT NOT NULL DEFAULT ''
            );
            CREATE TABLE sessions (
                session_id TEXT PRIMARY KEY,
                token_hash TEXT NOT NULL UNIQUE,
                user_id TEXT NOT NULL,
                role TEXT NOT NULL CHECK (role IN ('admin', 'reviewer')),
                csrf_token TEXT NOT NULL,
                issued_at TEXT NOT NULL,
                expires_at TEXT NOT NULL,
                last_seen_at TEXT NOT NULL,
                revoked_at TEXT,
                ip_address TEXT
            );
            INSERT INTO users (user_id, username, email, role, password_hash, is_active, created_at)
            VALUES ('adm-legacy1234', 'legacy_admin', 'adm@example.org', 'admin', 'scrypt$stub', 1, '2026-01-01T00:00:00+00:00');
            INSERT INTO sessions (session_id, token_hash, user_id, role, csrf_token, issued_at, expires_at, last_seen_at)
            VALUES ('sess-leg1', 'tokhash1', 'adm-legacy1234', 'admin', 'csrf1', '2026-01-01T00:00:00+00:00', '2099-01-01T00:00:00+00:00', '2026-01-01T00:00:00+00:00');
            """
        )

    fault_db = tmp_path / "security_v1_fault.db"
    fault_db.write_bytes(v1_db.read_bytes())
    with sqlite3.connect(fault_db) as conn:
        conn.execute(
            """
            INSERT INTO users (user_id, username, email, role, password_hash, is_active, created_at)
            VALUES ('rev-dup123456', 'dup_reviewer', 'adm@example.org', 'reviewer', 'scrypt$stub', 1, '2026-01-02T00:00:00+00:00')
            """
        )
    try:
        SecurityStore(fault_db)
        assert False, "Expected IntegrityError on duplicate email migration fault"
    except sqlite3.IntegrityError:
        pass
    with sqlite3.connect(fault_db) as conn:
        tables = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()}
        assert "users_v1_backup" not in tables
        cnt = conn.execute("SELECT COUNT(*) FROM users").fetchone()[0]
        assert cnt == 2

    store = SecurityStore(v1_db)
    assert v1_db.with_suffix(".db.v1.bak").exists()
    migrated_user = store.get_user_row_by_id("adm-legacy1234")
    assert migrated_user is not None
    assert migrated_user["username"] == "legacy_admin"
    assert store.get_active_session_by_token_hash("tokhash1") is not None
    with sqlite3.connect(v1_db) as conn:
        tables = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()}
        assert "password_reset_tokens" in tables
        versions = {r[0] for r in conn.execute("SELECT version FROM schema_migrations").fetchall()}
        assert {1, 2, 3, 4}.issubset(versions)


def test_m1_anti_enumeration_on_forgot_password(tmp_path: Path) -> None:
    app = _make_phase6_app(tmp_path)
    client = TestClient(app)
    _register_user(
        client,
        name="Enum Guard",
        email="known@research.org",
        dob="1992-05-12",
        password="AntiEnumPassword2026!",
    )

    for email in ("known@research.org", "unknown@research.org"):
        r1 = client.post("/api/v1/auth/forgot-password", json={"email": email})
        r2 = client.post("/api/v1/auth/forgot-password", json={"email": email})
        assert r1.status_code == 200 and r2.status_code == 200
        assert r1.json() == r2.json()


def test_m2_path_redaction_m3_quotas_and_m4_predictive_model_persistence_across_restart_and_lru(
    tmp_path: Path,
) -> None:
    app = _make_phase6_app(tmp_path, user_max_datasets=2, workspace_cache_max_entries=2)
    user = TestClient(app)
    auth = _register_user(
        user,
        name="Persistence User",
        email="persist@lab.org",
        dob="1989-09-19",
        password="ObservatoryVault2026!",
    )
    csrf = auth["csrf_token"]

    csv_lines = ["domain,age,severity,treatment,recovery"]
    for i in range(40):
        dom = "clinic_a" if i < 20 else "clinic_b"
        age = 30 + (i % 35)
        sev = round(1.2 + (i % 8) * 0.3, 2)
        trt = i % 2
        rec = round(45.0 + 10.0 * trt - 2.0 * sev + 0.1 * age, 2)
        csv_lines.append(f"{dom},{age},{sev},{trt},{rec}")
    up = user.post(
        "/api/v1/datasets/upload",
        files={"file": ("multi.csv", ("\n".join(csv_lines) + "\n").encode("utf-8"), "text/csv")},
        data={"domain_type": "healthcare", "dataset_name": "Multi Clinic Study"},
        headers={"X-CIF-CSRF-Token": csrf},
    )
    assert up.status_code == 201
    ds_id = up.json()["dataset_id"]
    assert str(tmp_path) not in up.text

    prep = user.post(
        f"/api/v1/datasets/{ds_id}/preprocess",
        json={},
        headers={"X-CIF-CSRF-Token": csrf},
    )
    assert prep.status_code == 201, prep.text
    assert str(tmp_path) not in prep.text

    train = user.post(
        "/api/v1/predictive/train",
        json={
            "dataset_id": ds_id,
            "dataset_version": "raw",
            "task_type": "regression",
            "algorithm": "linear_regression",
            "target_column": "recovery",
            "feature_columns": ["age", "severity", "treatment"],
        },
        headers={"X-CIF-CSRF-Token": csrf},
    )
    assert train.status_code == 201, train.text
    model_id = train.json()["model_id"]
    assert str(tmp_path) not in train.text
    assert train.json()["artifact_path"].startswith("cif://models/")

    s1 = user.post(
        f"/api/v1/datasets/{ds_id}/intelligence/extract-domain",
        json={"domain_column": "domain", "domain_value": "clinic_a"},
        headers={"X-CIF-CSRF-Token": csrf},
    )
    assert s1.status_code == 201, s1.text
    assert str(tmp_path) not in s1.text
    s2 = user.post(
        f"/api/v1/datasets/{ds_id}/intelligence/extract-domain",
        json={"domain_column": "domain", "domain_value": "clinic_b"},
        headers={"X-CIF-CSRF-Token": csrf},
    )
    assert s2.status_code == 429

    app.state.workspace_pool._pool.clear()
    listed_after_lru = user.get("/api/v1/predictive/models")
    assert listed_after_lru.status_code == 200
    assert any(m["model_id"] == model_id for m in listed_after_lru.json())
    assert str(tmp_path) not in listed_after_lru.text

    pred_after_lru = user.post(
        f"/api/v1/predictive/models/{model_id}/predict",
        json={"record": {"age": 42, "severity": 2.1, "treatment": 1}},
        headers={"X-CIF-CSRF-Token": csrf},
    )
    assert pred_after_lru.status_code == 200, pred_after_lru.text

    restarted = _make_phase6_app(tmp_path, bootstrap=False)
    restarted_client = TestClient(restarted)
    relogin = restarted_client.post(
        "/api/v1/auth/login",
        json={"email": "persist@lab.org", "password": "ObservatoryVault2026!"},
    )
    assert relogin.status_code == 200
    r_csrf = relogin.json()["csrf_token"]
    assert any(m["model_id"] == model_id for m in restarted_client.get("/api/v1/predictive/models").json())
    pred_after_restart = restarted_client.post(
        f"/api/v1/predictive/models/{model_id}/predict",
        json={"record": {"age": 42, "severity": 2.1, "treatment": 1}},
        headers={"X-CIF-CSRF-Token": r_csrf},
    )
    assert pred_after_restart.status_code == 200


def test_m6_dob_rejected_in_change_and_reset_password_and_m7_schema_alignment(tmp_path: Path) -> None:
    app = _make_phase6_app(tmp_path)
    client = TestClient(app)
    auth = _register_user(
        client,
        name="Schema DOB User",
        email="schemadob@lab.org",
        dob="1994-08-21",
        password="InitialStrongPass2026!",
    )
    csrf = auth["csrf_token"]

    caps = auth["capabilities"]
    assert caps["workspace_scope"] == "personal"
    assert caps["can_train_models"] is True
    assert caps["can_manage_own_account"] is True
    assert caps["has_private_workspace"] is True
    sessions = client.get("/api/v1/auth/sessions").json()
    assert len(sessions) == 1
    assert {"session_id", "issued_at", "expires_at", "last_seen_at", "device_label", "is_current"}.issubset(
        sessions[0].keys()
    )

    chg_dob = client.post(
        "/api/v1/auth/change-password",
        json={
            "current_password": "InitialStrongPass2026!",
            "new_password": "Changed19940821Pass!",
            "confirm_password": "Changed19940821Pass!",
        },
        headers={"X-CIF-CSRF-Token": csrf},
    )
    assert chg_dob.status_code == 422
    assert chg_dob.json()["detail"]["error_code"] == "WEAK_PASSWORD"

    client.post("/api/v1/auth/forgot-password", json={"email": "schemadob@lab.org"})
    reset_token = [
        m for m in app.state.security.email_provider.sent_messages if m.purpose == "password_reset"
    ][-1].reset_token
    rst_dob = client.post(
        "/api/v1/auth/reset-password",
        json={
            "token": reset_token,
            "new_password": "Reset1994-08-21Pass!",
            "confirm_password": "Reset1994-08-21Pass!",
        },
    )
    assert rst_dob.status_code == 422
    assert rst_dob.json()["detail"]["error_code"] == "WEAK_PASSWORD"


def test_l1_l5_prod_fail_closed_logout_all_and_cross_role_isolation(tmp_path: Path) -> None:
    # 1. Production fail-closed checks: unconfigured PII key blocks registration (503); unconfigured email blocks recovery (503)
    prod_app = create_app(
        settings=CIFSettings(
            environment="production",
            auth_mode="rbac",
            data_root=str(tmp_path / "prod"),
            cors_origins=["https://cif.example.org"],
        )
    )
    prod_app.state.security.bootstrap_admin(
        username="prod_admin",
        password="AdminStrongPassword!2026",
        email="prod_admin@cif.example.org",
    )
    prod_c = TestClient(prod_app)
    ready = prod_c.get("/health/ready")
    assert ready.status_code == 200
    mu = ready.json()["multiuser_readiness"]
    assert mu["registration_ready"] is False
    assert mu["password_recovery_email_ready"] is False
    # L1: Public production /health/ready omits verbose internal config diagnostics
    for internal_key in (
        "email_provider",
        "email_configured",
        "email_config_issue",
        "pii_encryption_key_configured",
        "pii_cipher",
        "otp_pepper_configured",
    ):
        assert internal_key not in mu

    # Authenticated Admin (over HTTPS, matching production Secure cookie flag) receives complete diagnostic fields on /health/ready
    prod_admin_c = TestClient(prod_app, base_url="https://testserver")
    assert (
        prod_admin_c.post(
            "/api/v1/auth/login",
            json={"email": "prod_admin@cif.example.org", "password": "AdminStrongPassword!2026"},
        ).status_code
        == 200
    )
    admin_mu = prod_admin_c.get("/health/ready").json()["multiuser_readiness"]
    assert admin_mu["email_configured"] is False
    assert admin_mu["pii_encryption_key_configured"] is False
    assert admin_mu["otp_pepper_configured"] is False
    assert admin_mu["registration_ready"] is False
    assert admin_mu["password_recovery_email_ready"] is False
    assert admin_mu["email_config_issue"]

    reg_prod = prod_c.post(
        "/api/v1/auth/register",
        json={
            "full_name": "Prod Fail Closed",
            "email": "prod@example.org",
            "date_of_birth": "1990-01-01",
            "password": "CausalVaultStrong2026!",
            "confirm_password": "CausalVaultStrong2026!",
        },
    )
    assert reg_prod.status_code == 503

    forgot_prod = prod_c.post("/api/v1/auth/forgot-password", json={"email": "prod@example.org"})
    assert forgot_prod.status_code == 503
    assert forgot_prod.json()["detail"]["error_code"] == "EMAIL_PROVIDER_NOT_CONFIGURED"

    # 2. logout-all + Reviewer <-> User isolation
    dev_app = _make_phase6_app(tmp_path / "dev")
    s1 = TestClient(dev_app)
    s2 = TestClient(dev_app)
    a1 = _register_user(
        s1,
        name="Logout All User",
        email="logoutall@lab.org",
        dob="1990-04-04",
        password="ObservatorySession2026!",
    )
    assert (
        s2.post(
            "/api/v1/auth/login",
            json={"email": "logoutall@lab.org", "password": "ObservatorySession2026!"},
        ).status_code
        == 200
    )

    exp = s1.post(
        "/api/v1/experiments",
        json={
            "name": "Private User Study",
            "domain": "healthcare",
            "random_seed": 42,
            "hypothesis": "Private hypothesis",
        },
        headers={"X-CIF-CSRF-Token": a1["csrf_token"]},
    )
    assert exp.status_code == 201
    exp_id = exp.json()["experiment_id"]

    adm_c = TestClient(dev_app)
    adm_csrf = adm_c.post(
        "/api/v1/auth/login",
        json={"email": "admin@cif.example.org", "password": "AdminStrongPassword!2026"},
    ).json()["csrf_token"]
    rev_pwd = "IsolatedReviewer2026!"
    assert (
        adm_c.post(
            "/api/v1/admin/reviewers",
            json={"username": "iso_reviewer", "email": "iso_rev@university.edu", "password": rev_pwd},
            headers={"X-CIF-CSRF-Token": adm_csrf},
        ).status_code
        == 201
    )
    rev_c = TestClient(dev_app)
    assert rev_c.post("/api/v1/auth/login", json={"email": "iso_rev@university.edu", "password": rev_pwd}).status_code == 200
    assert rev_c.get("/api/v1/experiments").json() == []
    assert rev_c.get(f"/api/v1/experiments/{exp_id}").status_code == 404

    la = s1.post("/api/v1/auth/logout-all", headers={"X-CIF-CSRF-Token": a1["csrf_token"]})
    assert la.status_code == 200
    assert la.json()["sessions_revoked"] >= 2
    assert s1.get("/api/v1/auth/me").json()["authenticated"] is False
    assert s2.get("/api/v1/auth/me").json()["authenticated"] is False


def test_m1_atomic_single_use_password_reset_token_and_concurrent_race(tmp_path: Path) -> None:
    """M1 regression: password reset token consumption is atomic and strictly single-use under concurrency."""
    import threading
    from concurrent.futures import ThreadPoolExecutor

    app = _make_phase6_app(tmp_path)
    outbox = app.state.security.email_provider
    client = TestClient(app)
    _register_user(
        client,
        name="Atomic Reset User",
        email="atomicreset@lab.org",
        dob="1992-05-15",
        password="InitialAtomicPass2026!",
    )

    assert client.post("/api/v1/auth/forgot-password", json={"email": "atomicreset@lab.org"}).status_code == 200
    reset_token = outbox.sent_messages[-1].reset_token
    assert reset_token

    # Direct store atomic check on an expired token returns False when require_unexpired=True
    expired_user = _register_user(
        TestClient(app),
        name="Expired Token User",
        email="expired_check@lab.org",
        dob="1991-03-11",
        password="ExpiredTokenPass2026!",
    )
    store = app.state.security.store
    expired_id = "rst-expired0001"
    past_dt = datetime.now(timezone.utc) - timedelta(minutes=5)
    store.create_password_reset_token(
        token_id=expired_id,
        user_id=expired_user["user_id"],
        email="expired_check@lab.org",
        token_hash="hash-expired-unit-test-only",
        expires_at=past_dt,
        resend_available_at=past_dt,
    )
    assert store.consume_password_reset_token(expired_id, require_unexpired=True) is False
    assert store.consume_password_reset_token(expired_id, require_unexpired=False) is True
    assert store.consume_password_reset_token(expired_id, require_unexpired=False) is False

    # Concurrent HTTP redemption race: barrier forces simultaneous reset attempts with the same token
    n_threads = 5
    barrier = threading.Barrier(n_threads)

    def _attempt(idx: int) -> int:
        c = TestClient(app)
        barrier.wait()
        resp = c.post(
            "/api/v1/auth/reset-password",
            json={
                "token": reset_token,
                "new_password": f"AtomicWinnerPass{idx}2026!",
                "confirm_password": f"AtomicWinnerPass{idx}2026!",
            },
        )
        return resp.status_code

    with ThreadPoolExecutor(max_workers=n_threads) as pool:
        statuses = list(pool.map(_attempt, range(n_threads)))

    assert statuses.count(200) == 1, f"Expected exactly 1 successful redemption, got {statuses}"
    assert statuses.count(400) == n_threads - 1


def test_public_registration_disabled_enforces_403_preserves_rbac_and_login(tmp_path: Path) -> None:
    """Render demo safeguard: CIF_PUBLIC_REGISTRATION_ENABLED=false blocks registration while preserving RBAC & login."""
    app = create_app(
        settings=CIFSettings(
            environment="production",
            auth_mode="rbac",
            public_registration_enabled=False,
            data_root=str(tmp_path / "render_demo"),
            cors_origins=["https://cif-demo.onrender.com"],
            pii_encryption_key="unit-test-pii-key-0123456789abcdef",
            otp_pepper="unit-test-otp-pepper-0123456789abcdef",
        )
    )
    app.state.security.bootstrap_admin(
        username="demo_admin",
        password="AdminStrongPassword!2026",
        email="demo_admin@cif.example.org",
    )

    anon = TestClient(app)

    # 1. /api/v1/auth/me exposes public_registration_enabled=False
    me = anon.get("/api/v1/auth/me")
    assert me.status_code == 200
    assert me.json()["role"] == "public_viewer"
    assert me.json()["public_registration_enabled"] is False

    # 2. /health/ready reports healthy readiness with registration_ready=False
    ready = anon.get("/health/ready")
    assert ready.status_code == 200
    assert ready.json()["status"] == "ready"
    assert ready.json()["multiuser_readiness"]["registration_ready"] is False

    # 3. POST /api/v1/auth/register is strictly blocked with HTTP 403 REGISTRATION_DISABLED
    users_before = len(app.state.security.store.list_users())
    reg = anon.post(
        "/api/v1/auth/register",
        json={
            "full_name": "Blocked Public User",
            "email": "blocked@university.edu",
            "date_of_birth": "1993-06-15",
            "password": "BlockedDemoPassword2026!",
            "confirm_password": "BlockedDemoPassword2026!",
        },
    )
    assert reg.status_code == 403
    assert reg.json()["detail"]["error_code"] == "REGISTRATION_DISABLED"
    assert len(app.state.security.store.list_users()) == users_before

    # 4. Admin and Reviewer/mutation endpoints remain strictly protected from anonymous callers
    assert anon.get("/api/v1/admin/users").status_code == 401
    assert anon.get("/api/v1/admin/visibility").status_code == 401
    assert anon.post("/api/v1/causal-discovery/run", json={}).status_code == 401
    assert anon.post("/api/v1/datasets/upload").status_code == 401

    # 5. Existing Admin account can still sign in over HTTPS and view audit log of denied registration
    admin_c = TestClient(app, base_url="https://testserver")
    login = admin_c.post(
        "/api/v1/auth/login",
        json={"email": "demo_admin@cif.example.org", "password": "AdminStrongPassword!2026"},
    )
    assert login.status_code == 200
    assert login.json()["role"] == "admin"
    assert login.json()["public_registration_enabled"] is False
    logs = admin_c.get("/api/v1/admin/audit-logs").json()
    assert any(
        ev["action"] == "auth.register"
        and ev["outcome"] == "denied"
        and ev["details"].get("reason") == "public_registration_disabled"
        for ev in logs
    )
