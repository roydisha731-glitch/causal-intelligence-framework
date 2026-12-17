"""Tests for CIF Pydantic v2 common data contracts and scientific guardrails."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from cif.schemas import (
    AbstentionReason,
    AssumptionStatus,
    CausalAssumption,
    CausalEdge,
    CausalEstimationRequest,
    CausalGraphMetadata,
    ConfounderDeclaration,
    ConfounderSource,
    DatasetMetadata,
    DecisionPathway,
    DecisionRecommendation,
    DomainIdentification,
    DomainType,
    EpistemicStatus,
    EstimandType,
    EvidenceAssessment,
    FeatureDataType,
    FeatureMetadata,
    FeatureRole,
    MissingDataPolicy,
    OutcomeVariable,
    PredictionResult,
    ProvenanceRecord,
    ReliabilityGrade,
    TreatmentVariable,
    UncertaintyInformation,
    UncertaintyInterval,
    VariableSupportType,
)


def _sample_domain() -> DomainIdentification:
    return DomainIdentification(
        domain_type=DomainType.HEALTHCARE,
        subdomain="clinical_observational",
        adapter_id="cif.domain_adapters.healthcare",
    )


def _sample_provenance() -> ProvenanceRecord:
    return ProvenanceRecord(
        source_id="unit-test-suite",
        assumptions_preserved=["hc-ignorability"],
    )


def test_dataset_metadata_rejects_duplicate_features() -> None:
    with pytest.raises(ValidationError, match="Duplicate feature names"):
        DatasetMetadata(
            dataset_id="ds-dup-01",
            name="Duplicate Features Dataset",
            domain=_sample_domain(),
            source_uri="data/raw/sample.csv",
            features=[
                FeatureMetadata(name="x1", data_type=FeatureDataType.CONTINUOUS),
                FeatureMetadata(name="x1", data_type=FeatureDataType.BINARY),
            ],
            provenance=_sample_provenance(),
        )


def test_feature_metadata_rejects_invalid_missing_rate_and_bounds() -> None:
    with pytest.raises(ValidationError):
        FeatureMetadata(name="age", data_type=FeatureDataType.CONTINUOUS, missing_rate=1.2)

    with pytest.raises(ValidationError, match="lower bound"):
        FeatureMetadata(name="score", data_type=FeatureDataType.CONTINUOUS, valid_range=(10.0, 5.0))


def test_prediction_result_enforces_non_causal_epistemic_status() -> None:
    pred = PredictionResult(
        prediction_id="pred-01",
        model_id="rf-baseline",
        dataset_id="ds-01",
        target_variable="readmission_30d",
        provenance=_sample_provenance(),
    )
    assert pred.epistemic_status == EpistemicStatus.ASSOCIATIONAL_ONLY
    assert pred.causal_interpretation_allowed is False

    with pytest.raises(ValidationError):
        PredictionResult(
            prediction_id="pred-bad-01",
            model_id="rf-baseline",
            dataset_id="ds-01",
            target_variable="readmission_30d",
            epistemic_status=EpistemicStatus.CAUSAL_ROBUST,  # type: ignore[arg-type]
            provenance=_sample_provenance(),
        )

    with pytest.raises(ValidationError):
        PredictionResult(
            prediction_id="pred-bad-02",
            model_id="rf-baseline",
            dataset_id="ds-01",
            target_variable="readmission_30d",
            causal_interpretation_allowed=True,  # type: ignore[arg-type]
            provenance=_sample_provenance(),
        )


def test_causal_graph_rejects_self_loops_and_unknown_edge_nodes() -> None:
    with pytest.raises(ValidationError, match="Self-loop"):
        CausalEdge(source="T", target="T")

    with pytest.raises(ValidationError, match="not declared in graph nodes"):
        CausalGraphMetadata(
            graph_id="g-01",
            name="Invalid Edge Graph",
            dataset_id="ds-01",
            domain=_sample_domain(),
            nodes=["T", "Y"],
            edges=[CausalEdge(source="Z_missing", target="Y")],
            provenance=_sample_provenance(),
        )


def test_causal_estimation_request_rejects_conflicted_variables() -> None:
    treatment = TreatmentVariable(
        name="therapy_a",
        variable_type=VariableSupportType.BINARY,
        control_value=0,
        intervention_values=[1],
        manipulability_note="Clinician-prescribed therapy assignment.",
    )
    same_outcome = OutcomeVariable(
        name="therapy_a",
        variable_type=VariableSupportType.BINARY,
    )

    with pytest.raises(ValidationError, match="distinct"):
        CausalEstimationRequest(
            request_id="req-bad-01",
            dataset_id="ds-01",
            domain=_sample_domain(),
            treatment=treatment,
            outcome=same_outcome,
            provenance=_sample_provenance(),
        )

    valid_outcome = OutcomeVariable(name="recovery_30d", variable_type=VariableSupportType.BINARY)
    with pytest.raises(ValidationError, match="cannot also be declared as a confounder"):
        CausalEstimationRequest(
            request_id="req-bad-02",
            dataset_id="ds-01",
            domain=_sample_domain(),
            treatment=treatment,
            outcome=valid_outcome,
            confounders=[
                ConfounderDeclaration(
                    variable_names=["therapy_a"],
                    justification="Invalid self-confounder",
                    source=ConfounderSource.DOMAIN_EXPERT,
                )
            ],
            provenance=_sample_provenance(),
        )


def test_decision_recommendation_enforces_abstention_on_insufficient_evidence() -> None:
    uncertainty = UncertaintyInformation(
        interval=UncertaintyInterval(lower=-0.2, upper=0.4, confidence_level=0.95, method="bootstrap"),
        overlap_positivity_score=0.42,
        reliability_grade=ReliabilityGrade.INSUFFICIENT,
        warnings=["Positivity violation detected in high-severity stratum."],
    )
    insufficient_evidence = EvidenceAssessment(
        evidence_sufficient=False,
        identifiability_verified=False,
        refutation_tests_passed=False,
        failed_checks=["backdoor_identifiability", "positivity_overlap"],
        missing_evidence_items=["Unmeasured baseline severity covariate"],
    )

    # Attempting to recommend an action despite insufficient evidence must fail validation
    with pytest.raises(ValidationError, match="abstain_request_evidence"):
        DecisionRecommendation(
            recommendation_id="dec-bad-01",
            request_id="req-01",
            domain=_sample_domain(),
            pathway=DecisionPathway.RECOMMEND,
            epistemic_status=EpistemicStatus.CAUSAL_ESTIMATED_UNVERIFIED,
            recommended_action="Assign therapy_a",
            uncertainty=uncertainty,
            evidence_assessment=insufficient_evidence,
            explanation_summary="Invalid recommendation ignoring failed evidence check.",
            provenance=_sample_provenance(),
        )

    # Proper Stage 13 abstention succeeds
    abstain_decision = DecisionRecommendation(
        recommendation_id="dec-abstain-01",
        request_id="req-01",
        domain=_sample_domain(),
        pathway=DecisionPathway.ABSTAIN_REQUEST_EVIDENCE,
        epistemic_status=EpistemicStatus.ABSTAINED,
        recommended_action=None,
        uncertainty=uncertainty,
        evidence_assessment=insufficient_evidence,
        abstention_reasons=[
            AbstentionReason(
                code="NON_IDENTIFIABLE_AND_LOW_OVERLAP",
                message="Target causal effect is not formally identified and overlap is insufficient.",
                required_evidence=["Baseline clinical severity index"],
                suggested_next_steps=["Consult clinical domain expert to expand confounder set."],
            )
        ],
        explanation_summary="CIF abstains from recommending an intervention until required evidence is gathered.",
        assumptions_relied_upon=[
            CausalAssumption(
                assumption_id="a1",
                name="Conditional Ignorability",
                description="Requires measurement of baseline severity.",
                status=AssumptionStatus.VIOLATED,
            )
        ],
        provenance=_sample_provenance(),
    )
    assert abstain_decision.pathway == DecisionPathway.ABSTAIN_REQUEST_EVIDENCE
    assert abstain_decision.recommended_action is None


def test_api_schema_validation_endpoints(client: TestClient) -> None:
    schemas_resp = client.get("/api/v1/contracts/schemas")
    assert schemas_resp.status_code == 200
    assert schemas_resp.json()["count"] == 6

    valid_request_payload = {
        "request_id": "req-api-01",
        "dataset_id": "ds-api-01",
        "domain": {
            "domain_type": "education",
            "adapter_id": "cif.domain_adapters.education",
            "decision_stakes": "high",
        },
        "treatment": {
            "name": "tutoring_program",
            "variable_type": "binary",
            "control_value": 0,
            "intervention_values": [1],
            "manipulability_note": "Institution can allocate supplemental tutoring hours.",
        },
        "outcome": {
            "name": "course_completion",
            "variable_type": "binary",
            "desirable_direction": "higher_is_better",
        },
        "confounders": [
            {
                "variable_names": ["prior_gpa", "attendance_rate"],
                "justification": "Prior academic performance affects both enrollment and completion.",
                "source": "domain_expert",
                "observed": True,
            }
        ],
        "estimand_type": EstimandType.ATE.value,
        "missing_data_policy": MissingDataPolicy.FLAG_AND_PRESERVE.value,
        "provenance": {"source_id": "api-test"},
    }
    resp = client.post("/api/v1/contracts/validate/causal-request", json=valid_request_payload)
    assert resp.status_code == 200
    assert resp.json()["valid"] is True

    # Invalid payload triggers consistent 422 ErrorResponse
    bad_payload = {**valid_request_payload, "outcome": {"name": "tutoring_program", "variable_type": "binary"}}
    bad_resp = client.post("/api/v1/contracts/validate/causal-request", json=bad_payload)
    assert bad_resp.status_code == 422
    assert bad_resp.json()["error_code"] == "VALIDATION_ERROR"
