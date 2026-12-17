"""Common data contract inspection and validation endpoints."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter

from cif.schemas import (
    CausalEstimationRequest,
    CausalGraphMetadata,
    DatasetMetadata,
    DecisionRecommendation,
    PredictionResult,
    UncertaintyInformation,
)

router = APIRouter(prefix="/contracts", tags=["Common Data Contracts"])

CONTRACT_MODELS = {
    "DatasetMetadata": DatasetMetadata,
    "CausalGraphMetadata": CausalGraphMetadata,
    "CausalEstimationRequest": CausalEstimationRequest,
    "PredictionResult": PredictionResult,
    "UncertaintyInformation": UncertaintyInformation,
    "DecisionRecommendation": DecisionRecommendation,
}


@router.get("/schemas", summary="List JSON Schema metadata for core CIF Pydantic data contracts")
def list_contract_schemas() -> dict[str, Any]:
    return {
        "count": len(CONTRACT_MODELS),
        "contracts": [
            {
                "name": name,
                "title": model.model_json_schema().get("title", name),
                "required_fields": model.model_json_schema().get("required", []),
            }
            for name, model in CONTRACT_MODELS.items()
        ],
    }


@router.post("/validate/causal-request", summary="Validate a CausalEstimationRequest payload")
def validate_causal_request(payload: CausalEstimationRequest) -> dict[str, Any]:
    return {
        "valid": True,
        "request_id": payload.request_id,
        "estimand_type": payload.estimand_type.value,
        "treatment": payload.treatment.name,
        "outcome": payload.outcome.name,
        "missing_data_policy": payload.missing_data_policy.value,
    }


@router.post("/validate/decision", summary="Validate a DecisionRecommendation payload and evidence gate")
def validate_decision(payload: DecisionRecommendation) -> dict[str, Any]:
    return {
        "valid": True,
        "recommendation_id": payload.recommendation_id,
        "pathway": payload.pathway.value,
        "evidence_sufficient": payload.evidence_assessment.evidence_sufficient,
        "epistemic_status": payload.epistemic_status.value,
    }
