"""Phase 5 Pydantic v2 schemas for Stage 6: Causal Identification Engine.

Strictly additive contracts preserving all Phase 1-4 schemas.
"""

from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from cif.schemas.causal import EstimandType
from cif.schemas.causal_discovery import CandidateCausalGraph, GraphStructureType
from cif.schemas.common import CausalAssumption, EpistemicStatus


class IdentificationMethodId(str, Enum):
    """Registered graphical causal identification criteria in Phase 5."""

    BACKDOOR = "backdoor"
    FRONTDOOR = "frontdoor"
    INSTRUMENTAL_VARIABLE = "instrumental_variable"


class IdentificationStatus(str, Enum):
    """Explicit epistemic outcome of a causal identification check."""

    IDENTIFIABLE_UNDER_ASSUMPTIONS = "identifiable_under_assumptions"
    NOT_IDENTIFIABLE = "not_identifiable"
    INSUFFICIENT_GRAPH_INFORMATION = "insufficient_graph_information"
    UNSUPPORTED_IDENTIFICATION_METHOD = "unsupported_identification_method"
    INVALID_CAUSAL_QUERY = "invalid_causal_query"


class Stage7EligibilityStatus(str, Enum):
    """Live revalidation status of a Stage 6 identification record for Stage 7 estimation."""

    VALIDATED_AND_ELIGIBLE = "validated_and_eligible"
    REQUIRES_REVALIDATION = "requires_revalidation"
    REJECTED_TEMPORAL_VIOLATION = "rejected_temporal_violation"
    REJECTED_INVALID_ADJUSTMENT_SET = "rejected_invalid_adjustment_set"
    REJECTED_DATASET_GRAPH_MISMATCH = "rejected_dataset_graph_mismatch"
    REJECTED_NOT_IDENTIFIABLE = "rejected_not_identifiable"
    REJECTED_UNSUPPORTED_METHOD = "rejected_unsupported_method"


class IdentificationRevalidationSummary(BaseModel):
    """Read-only revalidation audit of a stored Stage 6 identification record against current rules."""

    model_config = ConfigDict(extra="forbid")

    eligibility_status: Stage7EligibilityStatus
    eligible_for_estimation: bool
    status_label: str
    reasons: list[str] = Field(default_factory=list)
    temporal_violations: list[str] = Field(default_factory=list)
    adjustment_set_violations: list[str] = Field(default_factory=list)
    ownership_violations: list[str] = Field(default_factory=list)
    graph_ambiguity_reasons: list[str] = Field(default_factory=list)
    identification_failure_reasons: list[str] = Field(default_factory=list)
    estimator_incompatibility_reasons: list[str] = Field(default_factory=list)
    validated_against_current_rules: bool = True


class StudyDesignType(str, Enum):
    """Declared study design context for empirical interpretation."""

    OBSERVATIONAL = "observational"
    EXPERIMENTAL_RCT = "experimental_rct"
    QUASI_EXPERIMENTAL = "quasi_experimental"


class IdentificationMethodDescriptor(BaseModel):
    """Metadata, graphical criteria, assumptions, and limitations for an identification method."""

    model_config = ConfigDict(extra="forbid")

    method_id: IdentificationMethodId
    display_name: str
    criterion_summary: str
    graphical_requirements: list[str]
    statistical_assumptions: list[str]
    known_limitations: list[str]
    supports_cpdag_analysis: bool = True
    supported_estimands: list[EstimandType]
    library_name: str = "networkx"
    library_version: str = ""


class CausalQuery(BaseModel):
    """Typed causal identification query against a candidate causal graph and dataset."""

    model_config = ConfigDict(extra="forbid")

    dataset_id: str = Field(..., min_length=1)
    dataset_version: str = Field(default="raw", min_length=1)
    graph_id: str | None = Field(
        default=None,
        description="Identifier of a Phase 4 discovered CandidateCausalGraph.",
    )
    inline_graph: CandidateCausalGraph | None = Field(
        default=None,
        description="Optional inline CandidateCausalGraph when querying a researcher-supplied structure.",
    )
    treatment: str = Field(..., min_length=1)
    outcome: str = Field(..., min_length=1)
    method: IdentificationMethodId = Field(default=IdentificationMethodId.BACKDOOR)
    estimand_type: EstimandType = Field(default=EstimandType.ATE)
    candidate_instruments: list[str] = Field(
        default_factory=list,
        description="Optional candidate instrumental variable names for IV eligibility assessment.",
    )
    unobserved_confounders: list[str] = Field(
        default_factory=list,
        description="Explicitly declared suspected unobserved confounders affecting treatment and outcome.",
    )
    study_design: StudyDesignType = Field(default=StudyDesignType.OBSERVATIONAL)
    evaluate_admissible_cpdag_orientations: bool = Field(
        default=False,
        description=(
            "If True on a partially directed CPDAG, explicitly enumerates admissible DAG orientations "
            "(up to max_admissible_orientations) without silently mutating the stored CPDAG."
        ),
    )
    max_admissible_orientations: int = Field(default=32, ge=1, le=256)
    measurement_limitations: list[str] = Field(default_factory=list)
    notes: str = Field(default="")

    @model_validator(mode="after")
    def ensure_graph_source(self) -> CausalQuery:
        if not self.graph_id and self.inline_graph is None:
            raise ValueError("Either 'graph_id' or 'inline_graph' must be supplied for causal identification.")
        return self


class CausalQueryValidationReport(BaseModel):
    """Structured pre-identification query validation result."""

    model_config = ConfigDict(extra="forbid")

    valid: bool
    dataset_id: str
    dataset_version: str
    graph_id: str | None = None
    treatment: str
    outcome: str
    method: IdentificationMethodId
    graph_structure_type: GraphStructureType | None = None
    dataset_row_count: int = 0
    treatment_support_summary: dict[str, Any] = Field(default_factory=dict)
    outcome_support_summary: dict[str, Any] = Field(default_factory=dict)
    errors: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    sample_size_warnings: list[str] = Field(default_factory=list)


class AdjustmentSetCandidate(BaseModel):
    """A valid graphical adjustment set satisfying the declared criterion."""

    model_config = ConfigDict(extra="forbid")

    variables: list[str] = Field(default_factory=list)
    is_minimal: bool = True
    criterion: IdentificationMethodId = IdentificationMethodId.BACKDOOR
    blocks_all_backdoor_paths: bool = True
    contains_descendants_of_treatment: bool = False
    explanation: str = ""


class FrontdoorCandidate(BaseModel):
    """Candidate mediator set evaluated against Pearl's frontdoor criterion."""

    model_config = ConfigDict(extra="forbid")

    mediators: list[str] = Field(default_factory=list)
    intercepts_all_directed_paths: bool
    no_unblocked_treatment_mediator_backdoor: bool
    treatment_blocks_mediator_outcome_backdoor: bool
    satisfies_frontdoor: bool
    explanation: str


class InstrumentalVariableAssessment(BaseModel):
    """Graphical eligibility assessment for a candidate instrumental variable."""

    model_config = ConfigDict(extra="forbid")

    instrument: str
    relevance_graph_supported: bool
    exclusion_graph_supported: bool
    independence_graph_supported: bool
    eligible_under_graph: bool
    untestable_assumptions: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    explanation: str


class CPDAGAdmissibleOrientation(BaseModel):
    """One acyclic DAG extension evaluated from a partially directed CPDAG."""

    model_config = ConfigDict(extra="forbid")

    orientation_id: str
    oriented_edges: list[str] = Field(default_factory=list)
    edge_directions: dict[str, str] = Field(default_factory=dict)
    differences_from_reference: list[str] = Field(default_factory=list)
    is_identifiable: bool
    valid_adjustment_sets: list[list[str]] = Field(default_factory=list)
    minimal_adjustment_sets: list[list[str]] = Field(default_factory=list)
    explanation: str = ""


class CPDAGUnresolvedEdgeDiagnostic(BaseModel):
    """Sensitivity analysis of one unresolved CPDAG edge on adjustment-set invariance."""

    model_config = ConfigDict(extra="forbid")

    edge_key: str
    node_a: str
    node_b: str
    causes_adjustment_disagreement: bool
    causes_identifiability_disagreement: bool
    affected_orientation_pairs: list[str] = Field(default_factory=list)
    adjustment_sets_when_forward: list[list[str]] = Field(default_factory=list)
    adjustment_sets_when_reverse: list[list[str]] = Field(default_factory=list)
    explanation: str
    suggested_constraint_guidance: str


class CPDAGOrientationSummary(BaseModel):
    """Explicit analysis of unresolved edge orientations in a partially directed graph."""

    model_config = ConfigDict(extra="forbid")

    has_unresolved_orientations: bool
    unresolved_edge_count: int
    orientations_evaluated: int = 0
    orientations_truncated: bool = False
    all_orientations_identifiable: bool = False
    invariant_adjustment_sets: list[list[str]] = Field(default_factory=list)
    explanation: str
    evaluated_orientations: list[CPDAGAdmissibleOrientation] = Field(default_factory=list)
    unresolved_edge_diagnostics: list[CPDAGUnresolvedEdgeDiagnostic] = Field(default_factory=list)
    disagreement_edges: list[str] = Field(default_factory=list)
    constraint_guidance: list[str] = Field(default_factory=list)


class IdentificationResultRecord(BaseModel):
    """Persisted, immutable Stage 6 Causal Identification artifact with full provenance."""

    model_config = ConfigDict(extra="forbid")

    identification_id: str = Field(..., min_length=1)
    dataset_id: str
    dataset_version: str
    schema_hash: str | None = None
    graph_id: str
    graph_name: str
    graph_structure_type: GraphStructureType
    graph_is_fully_directed: bool
    graph_is_validated_causal_model: Literal[False] = Field(
        default=False,
        description="Discovered or user-supplied graphs are never automatically treated as proven SCMs.",
    )
    graph_validation_status: bool
    treatment: str
    outcome: str
    estimand_type: EstimandType
    method: IdentificationMethodId
    status: IdentificationStatus
    is_identifiable: bool
    identified_confounders: list[str] = Field(default_factory=list)
    recommended_adjustment_set: list[str] | None = None
    valid_adjustment_sets: list[AdjustmentSetCandidate] = Field(default_factory=list)
    frontdoor_candidates: list[FrontdoorCandidate] = Field(default_factory=list)
    iv_assessments: list[InstrumentalVariableAssessment] = Field(default_factory=list)
    cpdag_orientation_summary: CPDAGOrientationSummary | None = None

    # Mandatory scientific integrity declarations (Section 7)
    study_design: StudyDesignType
    causal_sufficiency_assumed: bool
    unmeasured_confounding_possible: bool
    consistency_and_positivity_assumed: bool
    conditional_exchangeability_assumed: bool
    measurement_limitations: list[str] = Field(default_factory=list)
    selection_bias_warning: str

    identification_assumptions: list[CausalAssumption] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    failure_explanations: list[str] = Field(default_factory=list)

    query: CausalQuery
    config_hash: str
    sample_size: int
    library_versions: dict[str, str] = Field(default_factory=dict)
    execution_duration_ms: float
    executed_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    epistemic_status: EpistemicStatus = Field(default=EpistemicStatus.CAUSAL_HYPOTHESIZED)
    epistemic_disclaimer: str
    storage_path: str = ""
    current_revalidation: IdentificationRevalidationSummary | None = Field(
        default=None,
        description=(
            "Live read-only revalidation summary against current temporal, adjustment-set, and "
            "ownership rules. Historical records on disk are never mutated."
        ),
    )
