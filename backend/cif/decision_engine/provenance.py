"""Provenance and configuration hashing for Stage 12 Decision Intelligence artifacts."""

from __future__ import annotations

import hashlib
import json
from typing import Any

import numpy as np
import pandas as pd
import pydantic
import scipy

from cif.schemas.decision_intelligence import DecisionProblemRequest


class DecisionProvenanceBuilder:
    """Captures deterministic config hashes, library versions, and upstream artifact lineage."""

    @staticmethod
    def library_versions() -> dict[str, str]:
        return {
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scipy": scipy.__version__,
            "pydantic": pydantic.__version__,
        }

    @staticmethod
    def build(request: DecisionProblemRequest) -> dict[str, Any]:
        payload = request.model_dump(mode="json")
        raw_json = json.dumps(payload, sort_keys=True, default=str)
        cfg_hash = hashlib.sha256(raw_json.encode("utf-8")).hexdigest()[:16]
        option_artifact_map = {
            o.option_id: {
                "estimation_id": o.estimation_id,
                "counterfactual_run_id": o.counterfactual_run_id,
                "cost_source": o.cost_source.value,
            }
            for o in request.options
        }
        return {
            "configuration_hash": cfg_hash,
            "domain_type": request.domain_type.value,
            "target_population": request.target_population,
            "target_outcome": request.target_outcome,
            "desired_direction": request.desired_direction.value,
            "optimization_objective": request.optimization_objective.value,
            "upstream_artifacts": {
                "dataset_id": request.dataset_id,
                "graph_id": request.graph_id,
                "scm_id": request.scm_id,
                "identification_id": request.identification_id,
                "estimation_ids": request.estimation_ids,
                "counterfactual_run_ids": request.counterfactual_run_ids,
                "explainability_id": request.explainability_id,
                "reliability_id": request.reliability_id,
                "evidence_id": request.evidence_id,
            },
            "option_artifact_map": option_artifact_map,
            "random_seed": request.random_seed,
        }
