"""Memory-hard password/code hashing and constant-time session token helpers (stdlib scrypt + SHA-256)."""

from __future__ import annotations

import base64
import hashlib
import hmac
import secrets

_SCRYPT_N = 16384
_SCRYPT_R = 8
_SCRYPT_P = 1
_SCRYPT_DKLEN = 32


def hash_secret(plaintext: str) -> str:
    """Hash a password or reviewer access code using scrypt with a 128-bit random salt."""
    if not plaintext:
        raise ValueError("Secret plaintext must be non-empty.")
    salt = secrets.token_bytes(16)
    derived = hashlib.scrypt(
        plaintext.encode("utf-8"),
        salt=salt,
        n=_SCRYPT_N,
        r=_SCRYPT_R,
        p=_SCRYPT_P,
        dklen=_SCRYPT_DKLEN,
    )
    salt_b64 = base64.b64encode(salt).decode("ascii")
    hash_b64 = base64.b64encode(derived).decode("ascii")
    return f"scrypt${_SCRYPT_N}${_SCRYPT_R}${_SCRYPT_P}${salt_b64}${hash_b64}"


def verify_secret(plaintext: str, encoded_hash: str | None) -> bool:
    """Verify plaintext against a stored scrypt hash in constant time."""
    if not plaintext or not encoded_hash:
        return False
    try:
        parts = encoded_hash.split("$")
        if len(parts) != 6 or parts[0] != "scrypt":
            return False
        n = int(parts[1])
        r = int(parts[2])
        p = int(parts[3])
        salt = base64.b64decode(parts[4].encode("ascii"))
        expected = base64.b64decode(parts[5].encode("ascii"))
        derived = hashlib.scrypt(
            plaintext.encode("utf-8"),
            salt=salt,
            n=n,
            r=r,
            p=p,
            dklen=len(expected),
        )
        return hmac.compare_digest(derived, expected)
    except Exception:
        return False


def generate_session_token() -> str:
    """Generate a 256-bit URL-safe opaque session token."""
    return secrets.token_urlsafe(32)


def generate_csrf_token() -> str:
    """Generate a 256-bit URL-safe CSRF token bound to a session."""
    return secrets.token_urlsafe(32)


def generate_reviewer_access_code() -> str:
    """Generate a high-entropy revocable academic reviewer access code with O(1) lookup key ID prefix."""
    key_id = secrets.token_hex(4)
    secret_part = secrets.token_urlsafe(24)
    return f"cifrev-{key_id}.{secret_part}"


def extract_reviewer_code_key_id(raw_code: str) -> str | None:
    """Extract the non-secret 8-hex key prefix from a prefixed reviewer access code, if present."""
    cleaned = raw_code.strip()
    if not cleaned.startswith("cifrev-") or "." not in cleaned:
        return None
    prefix = cleaned[len("cifrev-") :].split(".", 1)[0]
    if len(prefix) == 8 and all(c in "0123456789abcdef" for c in prefix):
        return prefix
    return None


def hash_session_token(raw_token: str) -> str:
    """Return SHA-256 hex digest of an opaque session token for safe DB storage."""
    return hashlib.sha256(raw_token.encode("utf-8")).hexdigest()
