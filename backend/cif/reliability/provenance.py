"""Provenance & scientific integrity disclaimer builder for Stage 10 Reliability evaluations."""

from __future__ import annotations

import hashlib
import json
from typing import Any


class ReliabilityProvenanceBuilder:
    """Constructs deterministic configuration hashes, artifact lineage, and mandatory disclaimers."""

    @staticmethod
    def hash_config(config: dict[str, Any]) -> str:
        canonical = json.dumps(config, sort_keys=True, default=str, separators=(",", ":"))
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()

    @staticmethod
    def build_lineage(
        *,
        evaluation_type: str,
        dataset_ids: list[str],
        model_id: str | None = None,
        identification_id: str | None = None,
        estimation_id: str | None = None,
        scm_id: str | None = None,
        counterfactual_run_id: str | None = None,
        config_hash: str,
        extra: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        lineage: dict[str, Any] = {
            "cif_stage": 10,
            "evaluation_type": evaluation_type,
            "dataset_ids": list(dataset_ids),
            "model_id": model_id,
            "identification_id": identification_id,
            "estimation_id": estimation_id,
            "scm_id": scm_id,
            "counterfactual_run_id": counterfactual_run_id,
            "config_hash": config_hash,
            "stage11_evidence_check_implemented": False,
            "stage13_full_abstention_workflow_implemented": False,
        }
        if extra:
            lineage.update(extra)
        return lineage

    @staticmethod
    def build_disclaimer(scope_description: str, *, is_predictive_only: bool = False) -> str:
        if is_predictive_only:
            return (
                f"Stage 10 predictive reliability evaluation ({scope_description}). "
                "Predictive accuracy, probability calibration, and interval coverage are strictly associational "
                "and NEVER establish causal validity, unconfoundedness, or transportability."
            )
        return (
            f"Stage 10 reliability and uncertainty evaluation ({scope_description}). "
            "Conclusions are strictly restricted to the evaluated data, model, thresholds, and declared assumptions. "
            "Narrow statistical intervals, estimator agreement, SCM fit, or distribution similarity NEVER prove "
            "real-world causal validity or eliminate unmeasured confounding."
        )
