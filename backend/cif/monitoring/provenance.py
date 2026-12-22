"""Provenance builder for Stage 15 Human Feedback and Monitoring artifacts."""

from __future__ import annotations

import hashlib
import json
from typing import Any


class MonitoringProvenanceBuilder:
    """Computes SHA-256 hashes and preserves immutable artifact provenance for Stage 15 events."""

    @staticmethod
    def hash_payload(payload: dict[str, Any]) -> str:
        raw = json.dumps(payload, sort_keys=True, default=str)
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]
