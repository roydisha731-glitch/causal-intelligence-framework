"""Pluggable transactional email provider for CIF password-recovery links.

Supports:
  - SMTPEmailProvider (STARTTLS on port 587 or implicit SSL/SMTPS on port 465 via CIF_SMTP_* env vars)
  - ResendEmailProvider (HTTPS transactional email API via CIF_EMAIL_API_KEY)
  - DevConsoleEmailProvider (in-memory outbox ONLY when CIF_EMAIL_PROVIDER=dev_console in non-production)
  - ProductionUnconfiguredEmailProvider (fail-closed HTTP 503 whenever real email config is missing/invalid)

Security guarantees:
  - Email delivery is required ONLY for password recovery links, not account registration.
  - Never logs plaintext reset tokens, reset URLs, SMTP passwords, or API keys.
  - Never silently falls back to DevConsoleEmailProvider when CIF_EMAIL_PROVIDER is unset.
  - Never allows DevConsoleEmailProvider in production.
"""

from __future__ import annotations

import re
import smtplib
import ssl
from dataclasses import dataclass
from datetime import datetime, timezone
from email.message import EmailMessage
from email.utils import formatdate, make_msgid, parseaddr
from typing import Protocol
from urllib.parse import parse_qs, urlparse

import httpx
from fastapi import HTTPException, status

from cif.core.config import CIFSettings
from cif.core.logging import get_logger
from cif.security.otp import mask_email

logger = get_logger("security.email")

_SENDER_EMAIL_RE = re.compile(r"^[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}$")
_RESERVED_NON_DELIVERABLE_TLDS = (".local", ".localhost", ".invalid", ".internal")


def validate_sender_address(sender: str | None) -> tuple[bool, str | None]:
    """Validate that CIF_EMAIL_FROM is a syntactically valid, deliverable sender address."""
    raw = (sender or "").strip()
    if not raw:
        return False, "CIF_EMAIL_FROM is required for real email delivery."
    _, addr = parseaddr(raw)
    addr = addr.strip().lower()
    if not addr or not _SENDER_EMAIL_RE.match(addr):
        return False, "CIF_EMAIL_FROM must be a valid email address (for example 'CIF <no-reply@yourdomain.com>')."
    if any(addr.endswith(tld) for tld in _RESERVED_NON_DELIVERABLE_TLDS):
        return (
            False,
            "CIF_EMAIL_FROM uses a non-deliverable local domain (.local/.localhost); configure a real verified sender address.",
        )
    return True, None


@dataclass(frozen=True)
class OutboxEmail:
    """Captured email record stored only by DevConsoleEmailProvider for local dev & unit tests."""

    to_email: str
    subject: str
    purpose: str
    expires_minutes: int
    sent_at: str
    reset_url: str | None = None
    reset_token: str | None = None
    otp_code: str = ""


class EmailProvider(Protocol):
    provider_name: str
    is_configured: bool
    configuration_issue: str | None

    def send_password_reset_link(
        self,
        *,
        to_email: str,
        full_name: str,
        reset_url: str,
        expires_minutes: int,
    ) -> None: ...


def _build_reset_link_copy(*, full_name: str, reset_url: str, expires_minutes: int) -> tuple[str, str]:
    greeting = f"Hello {full_name}," if full_name else "Hello,"
    subject = "CIF Password Recovery — Single-Use Reset Link"
    body = (
        f"{greeting}\n\n"
        "A password reset was requested for your Causal Intelligence Framework (CIF) account.\n\n"
        f"Open this single-use link to choose a new password:\n{reset_url}\n\n"
        f"This link expires in {expires_minutes} minutes and can be used once.\n"
        "If you did not request a password reset, you can safely ignore this email.\n"
    )
    return subject, body


def _extract_reset_token(reset_url: str) -> str | None:
    parsed = urlparse(reset_url)
    vals = parse_qs(parsed.query).get("reset_token")
    return vals[0] if vals else None


class DevConsoleEmailProvider:
    """In-memory dev/test email provider capturing reset links without external network calls.

    Activated ONLY when explicitly requested via CIF_EMAIL_PROVIDER=dev_console in non-production.
    """

    provider_name = "dev"
    is_configured = True
    configuration_issue: str | None = None

    def __init__(self) -> None:
        self.sent_messages: list[OutboxEmail] = []

    def send_password_reset_link(
        self,
        *,
        to_email: str,
        full_name: str,
        reset_url: str,
        expires_minutes: int,
    ) -> None:
        subject, _ = _build_reset_link_copy(
            full_name=full_name,
            reset_url=reset_url,
            expires_minutes=expires_minutes,
        )
        self.sent_messages.append(
            OutboxEmail(
                to_email=to_email.strip().lower(),
                subject=subject,
                purpose="password_reset",
                expires_minutes=expires_minutes,
                sent_at=datetime.now(timezone.utc).isoformat(),
                reset_url=reset_url,
                reset_token=_extract_reset_token(reset_url),
            )
        )
        # Never log plaintext reset token or URL; log redacted recipient & purpose only.
        logger.info(
            "Dev password reset email queued in local outbox",
            extra={"recipient": mask_email(to_email), "purpose": "password_reset"},
        )


class ProductionUnconfiguredEmailProvider:
    """Fail-closed provider used whenever real transactional email delivery is unconfigured or invalid."""

    provider_name = "unconfigured"
    is_configured = False

    def __init__(self, reason: str | None = None) -> None:
        self.configuration_issue: str | None = (
            reason
            or "Transactional email delivery is not configured. Set CIF_EMAIL_PROVIDER to 'smtp' or 'resend' with valid credentials."
        )

    def send_password_reset_link(
        self,
        *,
        to_email: str,
        full_name: str,
        reset_url: str,
        expires_minutes: int,
    ) -> None:
        logger.warning(
            "Password reset email blocked: email provider is not configured",
            extra={
                "recipient": mask_email(to_email),
                "purpose": "password_reset",
                "reason": self.configuration_issue,
            },
        )
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail={
                "error_code": "EMAIL_PROVIDER_NOT_CONFIGURED",
                "message": (
                    "Password recovery email delivery is not configured on this CIF server. "
                    "Contact the administrator to configure SMTP or Resend email delivery."
                ),
            },
        )


class SMTPEmailProvider:
    """STARTTLS / implicit-SSL SMTP email provider using CIF_SMTP_* environment variables."""

    provider_name = "smtp"
    is_configured = True
    configuration_issue: str | None = None

    def __init__(self, settings: CIFSettings) -> None:
        self._host = (settings.smtp_host or "").strip()
        self._port = int(settings.smtp_port)
        self._username = (settings.smtp_username or "").strip() or None
        self._password = (settings.smtp_password or "").strip() or None
        self._use_ssl = bool(settings.smtp_use_ssl) or self._port == 465
        self._use_tls = bool(settings.smtp_use_tls) and not self._use_ssl
        self._timeout = int(getattr(settings, "email_timeout_seconds", 15))
        self._sender = settings.email_from.strip()

    def _send_email(self, *, to_email: str, subject: str, body: str, purpose: str) -> None:
        msg = EmailMessage()
        msg["Subject"] = subject
        msg["From"] = self._sender
        msg["To"] = to_email
        msg["Date"] = formatdate(localtime=False)
        msg["Message-ID"] = make_msgid()
        msg.set_content(body)

        tls_context = ssl.create_default_context()
        try:
            if self._use_ssl:
                with smtplib.SMTP_SSL(
                    self._host,
                    self._port,
                    timeout=self._timeout,
                    context=tls_context,
                ) as server:
                    server.ehlo()
                    if self._username and self._password:
                        server.login(self._username, self._password)
                    server.send_message(msg)
            else:
                with smtplib.SMTP(self._host, self._port, timeout=self._timeout) as server:
                    server.ehlo()
                    if self._use_tls:
                        server.starttls(context=tls_context)
                        server.ehlo()
                    if self._username and self._password:
                        server.login(self._username, self._password)
                    server.send_message(msg)
            logger.info(
                "SMTP recovery email delivered",
                extra={"recipient": mask_email(to_email), "purpose": purpose, "port": self._port},
            )
        except smtplib.SMTPAuthenticationError as exc:
            logger.error(
                "SMTP authentication failed",
                extra={"recipient": mask_email(to_email), "purpose": purpose, "smtp_code": exc.smtp_code},
            )
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail={
                    "error_code": "EMAIL_AUTH_FAILED",
                    "message": (
                        "Password reset email could not be sent because mail server authentication failed. "
                        "Please contact the administrator."
                    ),
                },
            ) from exc
        except smtplib.SMTPSenderRefused as exc:
            logger.error(
                "SMTP sender address rejected",
                extra={"recipient": mask_email(to_email), "purpose": purpose, "smtp_code": exc.smtp_code},
            )
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail={
                    "error_code": "EMAIL_SENDER_REJECTED",
                    "message": (
                        "Password reset email could not be sent because the configured sender address was rejected "
                        "by the mail server."
                    ),
                },
            ) from exc
        except smtplib.SMTPRecipientsRefused as exc:
            logger.error(
                "SMTP recipient rejected",
                extra={"recipient": mask_email(to_email), "purpose": purpose},
            )
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail={
                    "error_code": "EMAIL_RECIPIENT_REJECTED",
                    "message": "The mail server rejected this recipient email address. Verify your email and try again.",
                },
            ) from exc
        except (ssl.SSLError, smtplib.SMTPNotSupportedError) as exc:
            logger.error(
                "SMTP TLS/SSL negotiation failed",
                extra={"recipient": mask_email(to_email), "purpose": purpose, "error_type": type(exc).__name__},
            )
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail={
                    "error_code": "EMAIL_TLS_ERROR",
                    "message": (
                        "Password reset email could not be sent due to a mail server TLS/SSL configuration error. "
                        "Please contact the administrator."
                    ),
                },
            ) from exc
        except Exception as exc:
            logger.error(
                "SMTP email delivery failed",
                extra={"recipient": mask_email(to_email), "purpose": purpose, "error_type": type(exc).__name__},
            )
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail={
                    "error_code": "EMAIL_DELIVERY_FAILED",
                    "message": "Unable to deliver password reset email right now. Please retry shortly.",
                },
            ) from exc

    def send_password_reset_link(
        self,
        *,
        to_email: str,
        full_name: str,
        reset_url: str,
        expires_minutes: int,
    ) -> None:
        subject, body = _build_reset_link_copy(
            full_name=full_name,
            reset_url=reset_url,
            expires_minutes=expires_minutes,
        )
        self._send_email(to_email=to_email, subject=subject, body=body, purpose="password_reset")


class ResendEmailProvider:
    """Transactional email delivery via Resend HTTPS API using CIF_EMAIL_API_KEY."""

    provider_name = "resend"
    is_configured = True
    configuration_issue: str | None = None

    def __init__(self, settings: CIFSettings) -> None:
        self._api_key = (settings.email_api_key or "").strip()
        self._sender = settings.email_from.strip()
        self._timeout = float(getattr(settings, "email_timeout_seconds", 15))

    def send_password_reset_link(
        self,
        *,
        to_email: str,
        full_name: str,
        reset_url: str,
        expires_minutes: int,
    ) -> None:
        subject, body = _build_reset_link_copy(
            full_name=full_name,
            reset_url=reset_url,
            expires_minutes=expires_minutes,
        )
        try:
            resp = httpx.post(
                "https://api.resend.com/emails",
                headers={"Authorization": f"Bearer {self._api_key}", "Content-Type": "application/json"},
                json={"from": self._sender, "to": [to_email], "subject": subject, "text": body},
                timeout=self._timeout,
            )
        except Exception as exc:
            logger.error(
                "Resend email network request failed",
                extra={"recipient": mask_email(to_email), "purpose": "password_reset", "error_type": type(exc).__name__},
            )
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail={
                    "error_code": "EMAIL_DELIVERY_FAILED",
                    "message": "Unable to reach the email delivery service right now. Please retry shortly.",
                },
            ) from exc

        if resp.status_code in (401, 403):
            logger.error(
                "Resend email auth or sender domain rejected",
                extra={"recipient": mask_email(to_email), "purpose": "password_reset", "status_code": resp.status_code},
            )
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail={
                    "error_code": "EMAIL_AUTH_FAILED",
                    "message": (
                        "Password reset email could not be sent because the email API key or sender domain is not authorized."
                    ),
                },
            )
        if resp.status_code in (400, 422):
            logger.error(
                "Resend email validation rejected",
                extra={"recipient": mask_email(to_email), "purpose": "password_reset", "status_code": resp.status_code},
            )
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail={
                    "error_code": "EMAIL_SENDER_REJECTED",
                    "message": "Password reset email was rejected by the email provider. Check sender and recipient addresses.",
                },
            )
        if resp.status_code == 429:
            logger.warning(
                "Resend email provider rate limited",
                extra={"recipient": mask_email(to_email), "purpose": "password_reset", "status_code": resp.status_code},
            )
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail={
                    "error_code": "EMAIL_RATE_LIMITED",
                    "message": "The email delivery service is temporarily rate-limited. Please retry in a moment.",
                },
            )
        if resp.status_code >= 400:
            logger.error(
                "Resend email delivery failed",
                extra={"recipient": mask_email(to_email), "purpose": "password_reset", "status_code": resp.status_code},
            )
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail={
                    "error_code": "EMAIL_DELIVERY_FAILED",
                    "message": "Unable to deliver password reset email right now. Please retry shortly.",
                },
            )

        logger.info(
            "Resend recovery email delivered",
            extra={"recipient": mask_email(to_email), "purpose": "password_reset"},
        )


def create_email_provider(settings: CIFSettings) -> EmailProvider:
    """Select and validate the configured email provider for password recovery, failing closed when invalid."""
    is_prod = settings.environment.strip().lower() == "production"
    selected = (settings.email_provider or "").strip().lower()

    if not selected:
        return ProductionUnconfiguredEmailProvider(
            reason="CIF_EMAIL_PROVIDER is not configured. Set 'smtp' or 'resend' to enable password-recovery emails."
        )

    if selected in ("dev", "dev_console"):
        if is_prod:
            return ProductionUnconfiguredEmailProvider(
                reason="Dev console email provider is prohibited in production. Configure 'smtp' or 'resend'."
            )
        return DevConsoleEmailProvider()

    if selected == "smtp":
        host = (settings.smtp_host or "").strip()
        if not host:
            return ProductionUnconfiguredEmailProvider(
                reason="CIF_EMAIL_PROVIDER=smtp requires CIF_SMTP_HOST to be configured."
            )
        sender_ok, sender_err = validate_sender_address(settings.email_from)
        if not sender_ok:
            return ProductionUnconfiguredEmailProvider(reason=sender_err)
        has_user = bool((settings.smtp_username or "").strip())
        has_pass = bool((settings.smtp_password or "").strip())
        if has_user != has_pass:
            return ProductionUnconfiguredEmailProvider(
                reason="Both CIF_SMTP_USERNAME and CIF_SMTP_PASSWORD must be provided together for SMTP authentication."
            )
        use_ssl = bool(getattr(settings, "smtp_use_ssl", False)) or int(settings.smtp_port) == 465
        if is_prod and not (use_ssl or bool(settings.smtp_use_tls)):
            return ProductionUnconfiguredEmailProvider(
                reason="Production SMTP requires TLS (CIF_SMTP_USE_TLS=true) or SSL (CIF_SMTP_USE_SSL=true / port 465)."
            )
        return SMTPEmailProvider(settings)

    if selected == "resend":
        api_key = (settings.email_api_key or "").strip()
        if not api_key:
            return ProductionUnconfiguredEmailProvider(
                reason="CIF_EMAIL_PROVIDER=resend requires CIF_EMAIL_API_KEY to be configured."
            )
        sender_ok, sender_err = validate_sender_address(settings.email_from)
        if not sender_ok:
            return ProductionUnconfiguredEmailProvider(reason=sender_err)
        return ResendEmailProvider(settings)

    return ProductionUnconfiguredEmailProvider(
        reason=f"Unsupported CIF_EMAIL_PROVIDER '{selected}'. Supported real providers are 'smtp' and 'resend'."
    )
