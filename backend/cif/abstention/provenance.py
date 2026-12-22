"""Provenance builder for Stage 13 Abstention artifacts."""

from __future__ import annotations

import hashlib
import json
from typing import Any

import pydantic

from cif.schemas.abstention import AbstentionEvaluationRequest


class AbstentionProvenanceBuilder:
    """Builds SHA-256 configuration hash and artifact lineage for Stage 13 records."""

    @staticmethod
    def library_versions() -> dict[str, str]:
        return {"pydantic": pydantic.__version__}

    @staticmethod
    def build(request: AbstentionEvaluationRequest, resolved_ids: dict[str, Any]) -> dict[str, Any]:
        raw = json.dumps(request.model_dump(mode="json"), sort_keys=True, default=str)
        return {
            "configuration_hash": hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16],
            "resolved_upstream_artifacts": resolved_ids,
        }
