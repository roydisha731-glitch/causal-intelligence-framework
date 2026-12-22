"""Provenance builder for Stage 14 Explainable Decision Recommendation artifacts."""

from __future__ import annotations

import hashlib
import json
from typing import Any

import pydantic

from cif.schemas.recommendations import RecommendationGenerateRequest


class RecommendationProvenanceBuilder:
    """Records SHA-256 config hash and upstream artifact lineage for Stage 14 records."""

    @staticmethod
    def library_versions() -> dict[str, str]:
        return {"pydantic": pydantic.__version__}

    @staticmethod
    def build(request: RecommendationGenerateRequest, source_refs: dict[str, Any]) -> dict[str, Any]:
        raw = json.dumps(request.model_dump(mode="json"), sort_keys=True, default=str)
        return {
            "configuration_hash": hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16],
            "source_artifact_references": source_refs,
        }
