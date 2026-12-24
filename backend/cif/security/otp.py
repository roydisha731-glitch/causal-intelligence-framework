"""CSPRNG 6-digit OTP generation, salted HMAC-SHA256 hashing, constant-time verification, and email masking."""

from __future__ import annotations

import hashlib
import hmac
import secrets


def generate_numeric_otp(digits: int = 6) -> str:
    """Generate a cryptographically secure numeric OTP (default 6 digits)."""
    bound = 10**digits
    return f"{secrets.randbelow(bound):0{digits}d}"


def generate_otp_salt() -> str:
    """Generate a 128-bit hex salt for a single OTP challenge."""
    return secrets.token_hex(16)


def hash_otp(*, code: str, salt: str, pepper: str, purpose: str, email: str) -> str:
    """Hash an OTP with per-challenge salt, server pepper, purpose, and email binding."""
    msg = f"{purpose}:{email.strip().lower()}:{salt}:{code.strip()}".encode("utf-8")
    return hmac.new(pepper.encode("utf-8"), msg, hashlib.sha256).hexdigest()


def verify_otp(*, code: str, salt: str, pepper: str, purpose: str, email: str, expected_hash: str) -> bool:
    """Constant-time verification of a supplied OTP against its stored hash."""
    if not code or not expected_hash:
        return False
    candidate = hash_otp(code=code, salt=salt, pepper=pepper, purpose=purpose, email=email)
    return hmac.compare_digest(candidate, expected_hash)


def mask_email(email: str) -> str:
    """Return a privacy-preserving masked email address (e.g., 'd***a@example.org')."""
    cleaned = email.strip()
    if "@" not in cleaned:
        return "***"
    local, domain = cleaned.split("@", 1)
    if len(local) <= 2:
        masked_local = local[0] + "***" if local else "***"
    else:
        masked_local = f"{local[0]}***{local[-1]}"
    return f"{masked_local}@{domain}"
