"""Provenance, Configuration Hashing, and Scientific Disclaimers for Stage 11."""

from __future__ import annotations

import hashlib
import json
from typing import Any


class EvidenceProvenanceBuilder:
    """Constructs immutable lineage records, SHA-256 config hashes, and epistemic disclaimers."""

    @staticmethod
    def hash_config(config: dict[str, Any]) -> str:
        canonical = json.dumps(config, sort_keys=True, default=str, separators=(",", ":"))
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()

    @staticmethod
    def build_lineage(
        *,
        evaluation_type: str,
        dataset_ids: list[str],
        graph_id: str | None = None,
        identification_id: str | None = None,
        estimation_ids: list[str] | None = None,
        reliability_id: str | None = None,
        scm_id: str | None = None,
        counterfactual_run_id: str | None = None,
        config_hash: str,
        extra: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        lineage: dict[str, Any] = {
            "cif_stage": 11,
            "evaluation_type": evaluation_type,
            "dataset_ids": list(dataset_ids),
            "graph_id": graph_id,
            "identification_id": identification_id,
            "estimation_ids": list(estimation_ids or []),
            "reliability_id": reliability_id,
            "scm_id": scm_id,
            "counterfactual_run_id": counterfactual_run_id,
            "config_hash": config_hash,
            "stage12_decision_engine_implemented": False,
        }
        if extra:
            lineage.update(extra)
        return lineage

    @staticmethod
    def build_disclaimer(context: str) -> str:
        return (
            f"Stage 11 evidence and robustness check ({context}). "
            "Refutation tests, sensitivity bounds, E-values, and multi-estimator agreement NEVER prove "
            "that a causal model is true or eliminate actual unmeasured confounding; conclusions remain "
            "strictly limited to the tested alternatives, data, and declared assumptions."
        )
