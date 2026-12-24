"""Protected PII helpers: Date-of-birth age validation and authenticated encryption at rest.

Security invariants:
  - Date of birth is NEVER used as a password, login credential, or account-recovery factor.
  - Plaintext date of birth is NEVER logged or returned in public/admin list APIs.
  - Uses standard AES-256-GCM AEAD (`pii_v2_aesgcm$`) automatically when `cryptography` is
    installed; otherwise uses stdlib Encrypt-then-MAC (`pii_v1$`: 128-bit CSPRNG nonce +
    domain-separated SHA-256 CTR + HMAC-SHA256). Both formats remain decryptable for smooth
    upgrades without breaking existing encrypted records.
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import secrets
from datetime import date, datetime, timezone

try:
    from cryptography.hazmat.primitives.ciphers.aead import AESGCM as _AESGCM
except ImportError:  # pragma: no cover - optional dependency
    _AESGCM = None


def active_pii_cipher_name() -> str:
    """Return the active at-rest PII cipher identifier."""
    return "aes-256-gcm" if _AESGCM is not None else "sha256-ctr-hmac-sha256"


def validate_date_of_birth(raw_dob: str, *, min_age_years: int = 16) -> date:
    """Parse ISO YYYY-MM-DD date of birth and enforce realistic bounds and minimum registration age."""
    try:
        dob = date.fromisoformat(raw_dob.strip())
    except ValueError as exc:
        raise ValueError("Date of birth must be a valid calendar date in YYYY-MM-DD format.") from exc

    today = datetime.now(timezone.utc).date()
    if dob >= today:
        raise ValueError("Date of birth must be in the past.")
    if dob.year < 1900:
        raise ValueError("Date of birth year must be 1900 or later.")

    age = today.year - dob.year - ((today.month, today.day) < (dob.month, dob.day))
    if age < min_age_years:
        raise ValueError(f"You must be at least {min_age_years} years old to register for CIF.")
    return dob


def _derive_subkeys(master_key: str) -> tuple[bytes, bytes]:
    raw = master_key.encode("utf-8")
    enc_key = hashlib.sha256(b"cif-pii-enc-v1:" + raw).digest()
    mac_key = hashlib.sha256(b"cif-pii-mac-v1:" + raw).digest()
    return enc_key, mac_key


def _derive_aesgcm_key(master_key: str) -> bytes:
    return hashlib.sha256(b"cif-pii-aesgcm-v2:" + master_key.encode("utf-8")).digest()


def _keystream(enc_key: bytes, nonce: bytes, length: int) -> bytes:
    out = bytearray()
    counter = 0
    while len(out) < length:
        block = hashlib.sha256(enc_key + nonce + counter.to_bytes(4, "big")).digest()
        out.extend(block)
        counter += 1
    return bytes(out[:length])


def encrypt_pii(plaintext: str, *, master_key: str) -> str:
    """Encrypt a PII string using AES-256-GCM when available, else Encrypt-then-MAC (`pii_v1$`)."""
    pt_bytes = plaintext.encode("utf-8")
    if _AESGCM is not None:
        aes_key = _derive_aesgcm_key(master_key)
        nonce = secrets.token_bytes(12)
        ct_and_tag = _AESGCM(aes_key).encrypt(nonce, pt_bytes, b"pii_v2_aesgcm")
        return (
            "pii_v2_aesgcm$"
            + base64.urlsafe_b64encode(nonce).decode("ascii")
            + "$"
            + base64.urlsafe_b64encode(ct_and_tag).decode("ascii")
        )

    enc_key, mac_key = _derive_subkeys(master_key)
    nonce = secrets.token_bytes(16)
    ks = _keystream(enc_key, nonce, len(pt_bytes))
    ct = bytes(a ^ b for a, b in zip(pt_bytes, ks))
    tag = hmac.new(mac_key, b"pii_v1:" + nonce + ct, hashlib.sha256).digest()
    return (
        "pii_v1$"
        + base64.urlsafe_b64encode(nonce).decode("ascii")
        + "$"
        + base64.urlsafe_b64encode(ct).decode("ascii")
        + "$"
        + base64.urlsafe_b64encode(tag).decode("ascii")
    )


def decrypt_pii(token: str, *, master_key: str) -> str:
    """Verify integrity and decrypt a `pii_v2_aesgcm$` or `pii_v1$` ciphertext."""
    parts = token.split("$")
    if len(parts) == 3 and parts[0] == "pii_v2_aesgcm":
        if _AESGCM is None:
            raise ValueError("cryptography package is required to decrypt AES-256-GCM PII records.")
        aes_key = _derive_aesgcm_key(master_key)
        nonce = base64.urlsafe_b64decode(parts[1].encode("ascii"))
        ct_and_tag = base64.urlsafe_b64decode(parts[2].encode("ascii"))
        return _AESGCM(aes_key).decrypt(nonce, ct_and_tag, b"pii_v2_aesgcm").decode("utf-8")

    if len(parts) != 4 or parts[0] != "pii_v1":
        raise ValueError("Invalid encrypted PII format.")
    enc_key, mac_key = _derive_subkeys(master_key)
    nonce = base64.urlsafe_b64decode(parts[1].encode("ascii"))
    ct = base64.urlsafe_b64decode(parts[2].encode("ascii"))
    tag = base64.urlsafe_b64decode(parts[3].encode("ascii"))
    expected = hmac.new(mac_key, b"pii_v1:" + nonce + ct, hashlib.sha256).digest()
    if not hmac.compare_digest(tag, expected):
        raise ValueError("Encrypted PII integrity verification failed.")
    ks = _keystream(enc_key, nonce, len(ct))
    return bytes(a ^ b for a, b in zip(ct, ks)).decode("utf-8")
