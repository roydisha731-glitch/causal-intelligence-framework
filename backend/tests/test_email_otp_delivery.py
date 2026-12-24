"""Regression tests for real transactional password-recovery email delivery (SMTP STARTTLS/SSL & Resend),
fail-closed recovery config validation, .env loading precedence, cooldown & prior-token preservation,
and verifying that account registration does NOT require email delivery.
"""

from __future__ import annotations

import logging
import re
import smtplib
import sqlite3
import ssl
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import MagicMock, patch

import httpx
import pytest
from fastapi.testclient import TestClient

from cif.core.config import CIFSettings
from cif.main import create_app
from cif.security.email import (
    ProductionUnconfiguredEmailProvider,
    ResendEmailProvider,
    SMTPEmailProvider,
    create_email_provider,
)

_RESET_TOKEN_RE = re.compile(r"reset_token=([A-Za-z0-9_\-]+)")


def _extract_reset_token(text: str) -> str:
    match = _RESET_TOKEN_RE.search(text)
    assert match is not None, f"Expected reset_token link in email body: {text!r}"
    return match.group(1)


def _register_payload(email: str = "researcher@university.edu") -> dict[str, str]:
    return {
        "full_name": "Dr. Ada Researcher",
        "email": email,
        "date_of_birth": "1991-04-12",
        "password": "CausalObservatory2026!",
        "confirm_password": "CausalObservatory2026!",
    }


def test_unconfigured_email_still_allows_registration_but_fails_closed_for_password_recovery(tmp_path: Path) -> None:
    dev_unset = CIFSettings(
        environment="development",
        auth_mode="rbac",
        data_root=tmp_path / "dev_unset",
    )
    provider = create_email_provider(dev_unset)
    assert isinstance(provider, ProductionUnconfiguredEmailProvider)
    assert provider.is_configured is False
    assert provider.configuration_issue

    app = create_app(settings=dev_unset)
    client = TestClient(app)
    ready = client.get("/health/ready").json()["multiuser_readiness"]
    assert ready["email_provider"] == "unconfigured"
    assert ready["email_configured"] is False
    assert ready["registration_ready"] is True
    assert ready["password_recovery_email_ready"] is False
    assert ready["email_config_issue"]

    # Registration succeeds immediately WITHOUT email delivery
    reg = client.post("/api/v1/auth/register", json=_register_payload("unset@university.edu"))
    assert reg.status_code == 201, reg.text
    assert reg.json()["authenticated"] is True
    assert reg.json()["role"] == "user"

    # Password recovery fails closed with HTTP 503 when email provider is unconfigured
    forgot = client.post("/api/v1/auth/forgot-password", json={"email": "unset@university.edu"})
    assert forgot.status_code == 503
    assert forgot.json()["detail"]["error_code"] == "EMAIL_PROVIDER_NOT_CONFIGURED"

    # dev_console is strictly prohibited in production
    prod_dev = CIFSettings(
        environment="production",
        email_provider="dev_console",
        email_from="no-reply@cif.example.org",
    )
    assert isinstance(create_email_provider(prod_dev), ProductionUnconfiguredEmailProvider)

    # Placeholder .local sender is rejected for real SMTP and Resend providers
    smtp_local_sender = CIFSettings(
        environment="production",
        email_provider="smtp",
        smtp_host="smtp.example.org",
        smtp_port=587,
        smtp_use_tls=True,
        email_from="no-reply@cif.local",
    )
    p_local = create_email_provider(smtp_local_sender)
    assert isinstance(p_local, ProductionUnconfiguredEmailProvider)
    assert ".local" in (p_local.configuration_issue or "")

    # Partial SMTP credentials (username without password) fail closed
    smtp_partial_auth = CIFSettings(
        environment="production",
        email_provider="smtp",
        smtp_host="smtp.example.org",
        smtp_port=587,
        smtp_username="mailer@cif.example.org",
        smtp_password="",
        email_from="no-reply@cif.example.org",
    )
    assert isinstance(create_email_provider(smtp_partial_auth), ProductionUnconfiguredEmailProvider)

    # Production SMTP without TLS or SSL fails closed
    smtp_plain_prod = CIFSettings(
        environment="production",
        email_provider="smtp",
        smtp_host="smtp.example.org",
        smtp_port=25,
        smtp_use_tls=False,
        smtp_use_ssl=False,
        email_from="no-reply@cif.example.org",
    )
    assert isinstance(create_email_provider(smtp_plain_prod), ProductionUnconfiguredEmailProvider)

    # Resend without API key fails closed
    resend_no_key = CIFSettings(
        environment="production",
        email_provider="resend",
        email_api_key="",
        email_from="no-reply@cif.example.org",
    )
    assert isinstance(create_email_provider(resend_no_key), ProductionUnconfiguredEmailProvider)


def test_smtp_starttls_password_reset_link_delivery_and_secret_safe_logging(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    smtp_secret = "unit-test-smtp-secret-not-real-987654"
    settings = CIFSettings(
        environment="production",
        auth_mode="rbac",
        data_root=tmp_path / "smtp587",
        cors_origins=["https://cif.example.org"],
        frontend_base_url="https://cif.example.org",
        pii_encryption_key="unit-test-pii-key-0123456789abcdef",
        otp_pepper="unit-test-otp-pepper-0123456789abcdef",
        email_provider="smtp",
        email_from="CIF Observatory <no-reply@cif.example.org>",
        smtp_host="smtp.example.org",
        smtp_port=587,
        smtp_username="mailer@cif.example.org",
        smtp_password=smtp_secret,
        smtp_use_tls=True,
        smtp_use_ssl=False,
    )
    assert isinstance(create_email_provider(settings), SMTPEmailProvider)
    app = create_app(settings=settings)
    app.state.security.bootstrap_admin(
        username="smtp_admin",
        password="AdminStrongPassword!2026",
        email="smtp_admin@cif.example.org",
    )
    client = TestClient(app)

    # L1: Public /health/ready in production RBAC keeps health checks healthy while omitting verbose internal diagnostics
    public_ready = client.get("/health/ready").json()["multiuser_readiness"]
    assert public_ready["registration_ready"] is True
    assert public_ready["password_recovery_email_ready"] is True
    assert "email_provider" not in public_ready
    assert "email_config_issue" not in public_ready
    assert "pii_cipher" not in public_ready

    # Authenticated Admin (over HTTPS, matching production Secure cookie flag) receives complete diagnostic fields
    admin_client = TestClient(app, base_url="https://testserver")
    assert (
        admin_client.post(
            "/api/v1/auth/login",
            json={"email": "smtp_admin@cif.example.org", "password": "AdminStrongPassword!2026"},
        ).status_code
        == 200
    )
    ready = admin_client.get("/health/ready").json()["multiuser_readiness"]
    assert ready["email_provider"] == "smtp"
    assert ready["email_configured"] is True
    assert ready["email_config_issue"] is None
    assert ready["registration_ready"] is True
    assert ready["password_recovery_email_ready"] is True

    # Register succeeds without touching SMTP
    assert client.post("/api/v1/auth/register", json=_register_payload("smtpuser@university.edu")).status_code == 201

    sent_messages = []
    mock_server = MagicMock()
    mock_server.__enter__.return_value = mock_server
    mock_server.send_message.side_effect = lambda msg: sent_messages.append(msg)

    with caplog.at_level(logging.INFO), patch("cif.security.email.smtplib.SMTP", return_value=mock_server) as smtp_cls:
        fp = client.post("/api/v1/auth/forgot-password", json={"email": "smtpuser@university.edu"})

    assert fp.status_code == 200, fp.text
    smtp_cls.assert_called_once_with("smtp.example.org", 587, timeout=15)
    assert mock_server.ehlo.call_count == 2
    mock_server.starttls.assert_called_once()
    mock_server.login.assert_called_once_with("mailer@cif.example.org", smtp_secret)
    assert len(sent_messages) == 1

    mime_msg = sent_messages[0]
    assert mime_msg["To"] == "smtpuser@university.edu"
    assert mime_msg["From"] == "CIF Observatory <no-reply@cif.example.org>"
    body_text = mime_msg.get_content()
    assert "https://cif.example.org/?reset_token=" in body_text
    reset_token = _extract_reset_token(body_text)

    # Neither SMTP password nor plaintext reset token appears anywhere in logs
    log_dump = "\n".join(rec.getMessage() + " " + str(rec.__dict__) for rec in caplog.records)
    assert smtp_secret not in log_dump
    assert reset_token not in log_dump

    # Complete password recovery with the emailed single-use token
    reset_res = client.post(
        "/api/v1/auth/reset-password",
        json={
            "token": reset_token,
            "new_password": "RecoveredViaSMTP2026!",
            "confirm_password": "RecoveredViaSMTP2026!",
        },
    )
    assert reset_res.status_code == 200, reset_res.text
    login_res = client.post(
        "/api/v1/auth/login",
        json={"email": "smtpuser@university.edu", "password": "RecoveredViaSMTP2026!"},
    )
    assert login_res.status_code == 200


def test_smtp_implicit_ssl_port_465_recovery_delivery(tmp_path: Path) -> None:
    settings = CIFSettings(
        environment="production",
        auth_mode="rbac",
        data_root=tmp_path / "smtp465",
        pii_encryption_key="unit-test-pii-key-0123456789abcdef",
        otp_pepper="unit-test-otp-pepper-0123456789abcdef",
        email_provider="smtp",
        email_from="no-reply@cif.example.org",
        smtp_host="smtp.example.org",
        smtp_port=465,
        smtp_username="mailer@cif.example.org",
        smtp_password="unit-test-ssl-password",
        smtp_use_tls=False,
        smtp_use_ssl=True,
    )
    app = create_app(settings=settings)
    client = TestClient(app)
    assert client.post("/api/v1/auth/register", json=_register_payload("ssluser@university.edu")).status_code == 201

    mock_ssl_server = MagicMock()
    mock_ssl_server.__enter__.return_value = mock_ssl_server

    with (
        patch("cif.security.email.smtplib.SMTP_SSL", return_value=mock_ssl_server) as ssl_cls,
        patch("cif.security.email.smtplib.SMTP") as plain_cls,
    ):
        fp = client.post("/api/v1/auth/forgot-password", json={"email": "ssluser@university.edu"})

    assert fp.status_code == 200, fp.text
    ssl_cls.assert_called_once()
    assert ssl_cls.call_args.args[:2] == ("smtp.example.org", 465)
    assert isinstance(ssl_cls.call_args.kwargs["context"], ssl.SSLContext)
    plain_cls.assert_not_called()
    mock_ssl_server.starttls.assert_not_called()
    mock_ssl_server.ehlo.assert_called_once()
    mock_ssl_server.login.assert_called_once()
    mock_ssl_server.send_message.assert_called_once()


def test_resend_api_recovery_delivery_and_error_handling(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    api_key = "dummy-resend-unit-test-placeholder-key"
    settings = CIFSettings(
        environment="production",
        auth_mode="rbac",
        data_root=tmp_path / "resend",
        pii_encryption_key="unit-test-pii-key-0123456789abcdef",
        otp_pepper="unit-test-otp-pepper-0123456789abcdef",
        email_provider="resend",
        email_from="no-reply@cif.example.org",
        email_api_key=api_key,
    )
    assert isinstance(create_email_provider(settings), ResendEmailProvider)
    app = create_app(settings=settings)
    client = TestClient(app)

    assert client.post("/api/v1/auth/register", json=_register_payload("resenduser@university.edu")).status_code == 201

    captured_calls: list[dict] = []

    def _fake_post(url: str, *, headers: dict, json: dict, timeout: float):
        captured_calls.append({"url": url, "headers": headers, "json": json, "timeout": timeout})
        return httpx.Response(200, json={"id": "email_test_123"})

    with caplog.at_level(logging.INFO), patch("cif.security.email.httpx.post", side_effect=_fake_post):
        fp = client.post("/api/v1/auth/forgot-password", json={"email": "resenduser@university.edu"})

    assert fp.status_code == 200, fp.text
    assert len(captured_calls) == 1
    call = captured_calls[0]
    assert call["url"] == "https://api.resend.com/emails"
    assert call["headers"]["Authorization"] == f"Bearer {api_key}"
    assert call["json"]["from"] == "no-reply@cif.example.org"
    assert call["json"]["to"] == ["resenduser@university.edu"]
    reset_token = _extract_reset_token(call["json"]["text"])

    log_dump = "\n".join(rec.getMessage() + " " + str(rec.__dict__) for rec in caplog.records)
    assert api_key not in log_dump
    assert reset_token not in log_dump

    rst = client.post(
        "/api/v1/auth/reset-password",
        json={
            "token": reset_token,
            "new_password": "RecoveredViaResend2026!",
            "confirm_password": "RecoveredViaResend2026!",
        },
    )
    assert rst.status_code == 200

    # Verify Resend 401/422/429/500 errors map to clear 503 codes on recovery
    for status_code, expected_err in [
        (401, "EMAIL_AUTH_FAILED"),
        (422, "EMAIL_SENDER_REJECTED"),
        (429, "EMAIL_RATE_LIMITED"),
        (500, "EMAIL_DELIVERY_FAILED"),
    ]:
        fail_email = f"fail{status_code}@university.edu"
        assert client.post("/api/v1/auth/register", json=_register_payload(fail_email)).status_code == 201
        with patch(
            "cif.security.email.httpx.post",
            return_value=httpx.Response(status_code, json={"message": "provider error"}),
        ):
            r = client.post("/api/v1/auth/forgot-password", json={"email": fail_email})
            assert r.status_code == 503
            assert r.json()["detail"]["error_code"] == expected_err


def test_smtp_outage_during_recovery_retry_preserves_prior_valid_reset_token(tmp_path: Path) -> None:
    settings = CIFSettings(
        environment="production",
        auth_mode="rbac",
        data_root=tmp_path / "reset_reliability",
        pii_encryption_key="unit-test-pii-key-0123456789abcdef",
        otp_pepper="unit-test-otp-pepper-0123456789abcdef",
        email_provider="smtp",
        email_from="no-reply@cif.example.org",
        smtp_host="smtp.example.org",
        smtp_port=587,
        smtp_username="mailer@cif.example.org",
        smtp_password="unit-test-password",
        smtp_use_tls=True,
        password_reset_cooldown_seconds=60,
    )
    app = create_app(settings=settings)
    client = TestClient(app)
    email = "resetflow@university.edu"
    assert client.post("/api/v1/auth/register", json=_register_payload(email)).status_code == 201

    delivered: list[str] = []
    ok_smtp = MagicMock()
    ok_smtp.__enter__.return_value = ok_smtp
    ok_smtp.send_message.side_effect = lambda msg: delivered.append(_extract_reset_token(msg.get_content()))

    with patch("cif.security.email.smtplib.SMTP", return_value=ok_smtp):
        assert client.post("/api/v1/auth/forgot-password", json={"email": email}).status_code == 200
    assert len(delivered) == 1
    first_token = delivered[0]

    # Retry inside cooldown does NOT call SMTP
    with patch("cif.security.email.smtplib.SMTP", return_value=ok_smtp) as smtp_cd:
        assert client.post("/api/v1/auth/forgot-password", json={"email": email}).status_code == 200
    smtp_cd.assert_not_called()

    # Expire cooldown, simulate SMTP outage -> returns 503 AND preserves first_token unconsumed!
    past_cd = (datetime.now(timezone.utc) - timedelta(seconds=5)).isoformat()
    with sqlite3.connect(settings.security_db_path) as conn:
        conn.execute("UPDATE password_reset_tokens SET resend_available_at = ? WHERE email = ?", (past_cd, email))
        conn.commit()

    outage_smtp = MagicMock()
    outage_smtp.__enter__.return_value = outage_smtp
    outage_smtp.send_message.side_effect = smtplib.SMTPAuthenticationError(535, b"Invalid credentials")
    with patch("cif.security.email.smtplib.SMTP", return_value=outage_smtp):
        fail_res = client.post("/api/v1/auth/forgot-password", json={"email": email})
    assert fail_res.status_code == 503
    assert fail_res.json()["detail"]["error_code"] == "EMAIL_AUTH_FAILED"

    # Prior valid token still works cleanly!
    rst = client.post(
        "/api/v1/auth/reset-password",
        json={
            "token": first_token,
            "new_password": "RecoveredAfterOutage2026!",
            "confirm_password": "RecoveredAfterOutage2026!",
        },
    )
    assert rst.status_code == 200


def test_dotenv_file_loading_and_os_env_precedence(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    env_file = tmp_path / ".env"
    env_file.write_text(
        "\n".join(
            [
                "CIF_ENVIRONMENT=production",
                "CIF_EMAIL_PROVIDER=smtp",
                "CIF_EMAIL_FROM=no-reply@cif.example.org",
                "CIF_SMTP_HOST=smtp.dotenv.example.org",
                "CIF_SMTP_PORT=465",
                "CIF_SMTP_USE_SSL=true",
                "CIF_SMTP_USE_TLS=false",
                "CIF_SMTP_USERNAME=dotenv-user",
                "CIF_SMTP_PASSWORD=dotenv-pass",
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    for var in (
        "CIF_ENVIRONMENT",
        "CIF_EMAIL_PROVIDER",
        "CIF_EMAIL_FROM",
        "CIF_SMTP_HOST",
        "CIF_SMTP_PORT",
        "CIF_SMTP_USE_SSL",
        "CIF_SMTP_USE_TLS",
        "CIF_SMTP_USERNAME",
        "CIF_SMTP_PASSWORD",
    ):
        monkeypatch.delenv(var, raising=False)

    monkeypatch.setenv("CIF_SMTP_HOST", "smtp.os-override.example.org")

    settings = CIFSettings.from_yaml_and_env(env_file=env_file)
    assert settings.environment == "production"
    assert settings.email_provider == "smtp"
    assert settings.email_from == "no-reply@cif.example.org"
    assert settings.smtp_host == "smtp.os-override.example.org"
    assert settings.smtp_port == 465
    assert settings.smtp_use_ssl is True
    assert settings.smtp_use_tls is False
    assert isinstance(create_email_provider(settings), SMTPEmailProvider)
