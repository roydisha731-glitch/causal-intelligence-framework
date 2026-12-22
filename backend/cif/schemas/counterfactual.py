"""Phase 6 Pydantic v2 schemas for Stage 8: Counterfactual and Intervention Engine.

Strictly additive data contracts preserving all Phase 1-5 schemas.
Explicitly separates:
- Structural Causal Model (SCM) fitting and inspection
- Interventional do-operator queries: P(Y | do(X = x))
- Individual counterfactual queries: Abduction -> Action -> Prediction for an observed unit
"""

from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from cif.schemas.causal_discovery import CandidateCausalGraph, GraphStructureType
from cif.schemas.causal_identification import StudyDesignType
from cif.schemas.common import CausalAssumption, EpistemicStatus, MissingDataPolicy


class SCMMethodId(str, Enum):
    """Registered structural causal equation families in Phase 6."""

    LINEAR_ADDITIVE_NOISE = "linear_additive_noise"
    MIXED_LINEAR_LOGISTIC = "mixed_linear_logistic"


class CounterfactualRunType(str, Enum):
    """Distinguishes SCM fitting, interventional do-queries, and individual counterfactuals."""

    SCM_FIT = "scm_fit"
    INTERVENTION = "intervention"
    COUNTERFACTUAL = "counterfactual"


class CounterfactualExecutionStatus(str, Enum):
    """Honest epistemic execution status for Stage 8 runs."""

    COMPLETED_UNDER_ASSUMPTIONS = "completed_under_assumptions"
    REFUSED_INELIGIBLE = "refused_ineligible"
    REFUSED_NON_IDENTIFIABLE = "refused_non_identifiable"
    FAILED = "failed"


class SCMRuntimeStatus(str, Enum):
    """Distinguishes executable in-memory SCMs from historical read-only audit records."""

    EXECUTABLE_IN_MEMORY = "executable_in_memory"
    HISTORICAL_READ_ONLY_NEEDS_REFIT = "historical_read_only_needs_refit"


class SCMRuntimeState(BaseModel):
    """Live read-only runtime executability and ownership audit for an SCM record."""

    model_config = ConfigDict(extra="forbid")

    status: SCMRuntimeStatus
    executable: bool
    has_in_memory_residual_state: bool
    requires_refit: bool
    status_label: str
    reason: str
    dataset_ownership_valid: bool = True
    graph_ownership_valid: bool = True
    ownership_warnings: list[str] = Field(default_factory=list)


class SCMMethodDescriptor(BaseModel):
    """Metadata, equations, assumptions, and limitations for a supported SCM family."""

    model_config = ConfigDict(extra="forbid")

    method_id: SCMMethodId
    display_name: str
    equation_form: str
    supported_variable_types: list[str]
    statistical_assumptions: list[str]
    known_limitations: list[str]
    supports_do_operator: bool = True
    supports_abduction: bool = True
    library_stack: list[str] = Field(default_factory=list)


class SCMConfig(BaseModel):
    """Explicit configuration for constructing and fitting a Structural Causal Model."""

    model_config = ConfigDict(extra="forbid")

    dataset_id: str = Field(..., min_length=1)
    dataset_version: str = Field(default="raw", min_length=1)
    graph_id: str | None = Field(
        default=None,
        description="Identifier of a Phase 4 discovered CandidateCausalGraph.",
    )
    inline_graph: CandidateCausalGraph | None = Field(
        default=None,
        description="Optional inline CandidateCausalGraph for researcher-specified DAG structures.",
    )
    identification_id: str | None = Field(
        default=None,
        description="Optional Stage 6 IdentificationResultRecord ID for contextual compatibility validation.",
    )
    method: SCMMethodId = Field(default=SCMMethodId.LINEAR_ADDITIVE_NOISE)
    study_design: StudyDesignType = Field(default=StudyDesignType.OBSERVATIONAL)
    graph_independently_validated: bool = Field(
        default=False,
        description="Whether the supplied causal graph has been independently validated outside observational discovery.",
    )
    research_mode_acknowledged: bool = Field(
        default=False,
        description=(
            "Must be explicitly True when fitting an SCM on an unvalidated candidate graph in research mode. "
            "Outputs remain labeled assumption-dependent and unverified."
        ),
    )
    missing_data_policy: MissingDataPolicy = Field(default=MissingDataPolicy.FAIL_ON_MISSING)
    bootstrap_replicates: int = Field(default=50, ge=20, le=500)
    random_seed: int = Field(default=42, ge=0)
    scm_name: str | None = Field(default=None, max_length=160)
    notes: str = Field(default="")

    @model_validator(mode="after")
    def ensure_graph_source(self) -> SCMConfig:
        if not self.graph_id and self.inline_graph is None:
            raise ValueError("Either 'graph_id' or 'inline_graph' must be supplied to construct an SCM.")
        return self


class SCMValidationReport(BaseModel):
    """Pre-construction validation and eligibility check for an SCM."""

    model_config = ConfigDict(extra="forbid")

    valid: bool
    eligible: bool
    refusal_reason: str | None = None
    dataset_id: str
    dataset_version: str
    graph_id: str | None = None
    identification_id: str | None = None
    graph_structure_type: GraphStructureType | None = None
    topological_order: list[str] = Field(default_factory=list)
    sample_size: int = 0
    missing_value_summary: dict[str, int] = Field(default_factory=dict)
    unsupported_columns: list[str] = Field(default_factory=list)
    binary_variables: list[str] = Field(default_factory=list)
    binary_endogenous_children: list[str] = Field(default_factory=list)
    continuous_variables: list[str] = Field(default_factory=list)
    recommended_method: SCMMethodId | None = None
    errors: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)


class StructuralEquationSpec(BaseModel):
    """Transparent specification of a single fitted structural equation X_i = f_i(PA_i, U_i)."""

    model_config = ConfigDict(extra="forbid")

    variable: str
    parents: list[str] = Field(default_factory=list)
    equation_type: str = "linear_additive_noise"
    intercept: float
    coefficients: dict[str, float] = Field(default_factory=dict)
    residual_mean: float
    residual_std: float
    r_squared: float | None = None
    sample_size: int
    observed_min: float
    observed_max: float
    observed_p05: float
    observed_p95: float
    is_binary_observed: bool = False
    condition_number: float | None = None
    formula_display: str
    assumptions: list[str] = Field(default_factory=list)


class SCMDiagnosticsReport(BaseModel):
    """Structural equation fit and residual diagnostics (never proof of causal validity)."""

    model_config = ConfigDict(extra="forbid")

    sample_size: int
    rows_dropped_for_missing: int = 0
    equation_count: int
    mean_r_squared: float | None = None
    max_residual_std: float | None = None
    residual_summary: dict[str, dict[str, float]] = Field(default_factory=dict)
    collinearity_warnings: list[str] = Field(default_factory=list)
    model_fit_caveat: str = (
        "High R-squared or low residual variance measures in-sample statistical fit ONLY; "
        "it does NOT establish that the causal graph, functional form, or unconfoundedness assumptions are true."
    )


class SCMModelRecord(BaseModel):
    """Persisted, immutable Stage 8 fitted Structural Causal Model with full provenance."""

    model_config = ConfigDict(extra="forbid")

    scm_id: str = Field(..., min_length=1)
    scm_name: str
    dataset_id: str
    dataset_version: str
    schema_hash: str | None = None
    graph_id: str
    graph_name: str
    graph_structure_type: GraphStructureType
    graph_is_fully_directed: bool
    graph_independently_validated: bool = False
    identification_id: str | None = None
    identification_compatible: bool | None = None
    method: SCMMethodId
    method_display_name: str
    topological_order: list[str] = Field(default_factory=list)
    equations: list[StructuralEquationSpec] = Field(default_factory=list)
    diagnostics: SCMDiagnosticsReport

    # Mandatory scientific integrity declarations
    study_design: StudyDesignType
    causal_sufficiency_assumed: bool = True
    unmeasured_confounding_possible: bool = True
    research_mode_unverified: bool = True
    assumptions: list[CausalAssumption] = Field(default_factory=list)
    limitations: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)

    config: SCMConfig
    config_hash: str
    random_seed: int
    library_versions: dict[str, str] = Field(default_factory=dict)
    execution_duration_ms: float
    executed_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    epistemic_status: EpistemicStatus = Field(default=EpistemicStatus.CAUSAL_HYPOTHESIZED)
    epistemic_disclaimer: str
    storage_path: str = ""
    runtime_state: SCMRuntimeState | None = Field(
        default=None,
        description=(
            "Live read-only executability & ownership audit. Persisted historical SCM files on disk "
            "are never mutated."
        ),
    )


class CounterfactualUncertaintyInfo(BaseModel):
    """Explicit separation of statistical, structural/model, identification, and data uncertainty."""

    model_config = ConfigDict(extra="forbid")

    standard_error: float | None = None
    ci_lower: float | None = None
    ci_upper: float | None = None
    confidence_level: float = 0.95
    uncertainty_method: str = "unavailable"
    uncertainty_available: bool = False
    statistical_uncertainty_note: str
    model_uncertainty_note: str
    identification_uncertainty_note: str
    data_limitations: list[str] = Field(default_factory=list)
    narrow_ci_caveat: str = (
        "Narrow uncertainty intervals reflect parametric/sampling variance under the fitted SCM ONLY; "
        "they do NOT resolve unmeasured confounding, graph misspecification, or nonlinear structural errors."
    )


class InterventionSupportCheck(BaseModel):
    """Range and support check for one intervened variable."""

    model_config = ConfigDict(extra="forbid")

    variable: str
    intervened_value: float
    observed_min: float
    observed_max: float
    observed_p05: float
    observed_p95: float
    is_binary_observed: bool = False
    out_of_observed_range: bool = False
    out_of_core_support: bool = False
    warning: str | None = None


class InterventionDiagnosticsReport(BaseModel):
    """Diagnostics for an interventional or counterfactual propagation run."""

    model_config = ConfigDict(extra="forbid")

    affected_descendants: list[str] = Field(default_factory=list)
    unaffected_variables: list[str] = Field(default_factory=list)
    support_checks: list[InterventionSupportCheck] = Field(default_factory=list)
    extrapolation_detected: bool = False
    extrapolation_warnings: list[str] = Field(default_factory=list)
    n_samples_propagated: int = 0
    sensitivity_note: str = (
        "Structural propagation depends directly on linearity, additive noise, and the absence of "
        "omitted confounders or unmodeled interactions along downstream pathways."
    )


class InterventionRequest(BaseModel):
    """Request to evaluate an interventional do-operator query P(Y | do(X = x))."""

    model_config = ConfigDict(extra="forbid")

    scm_id: str = Field(..., min_length=1)
    interventions: dict[str, float] = Field(
        ...,
        min_length=1,
        description="Mapping of intervened variable name -> active intervention value do(X = x).",
    )
    target_outcome: str = Field(..., min_length=1)
    reference_interventions: dict[str, float] | None = Field(
        default=None,
        description="Optional baseline do-intervention to compare against; if omitted compares to natural observational baseline.",
    )
    confidence_level: float = Field(default=0.95, gt=0.5, lt=0.999)
    allow_extrapolation: bool = Field(
        default=True,
        description="If False, refuses interventions outside the observed [min, max] support of intervened variable(s).",
    )
    random_seed: int = Field(default=42, ge=0)
    scenario_name: str | None = Field(default=None, max_length=160)
    notes: str = Field(default="")


class InterventionValidationReport(BaseModel):
    """Pre-execution validation for a do-operator intervention or counterfactual intervention."""

    model_config = ConfigDict(extra="forbid")

    valid: bool
    eligible: bool
    refusal_reason: str | None = None
    scm_id: str
    target_outcome: str
    intervened_variables: list[str] = Field(default_factory=list)
    affected_descendants: list[str] = Field(default_factory=list)
    out_of_range_variables: list[str] = Field(default_factory=list)
    support_checks: list[InterventionSupportCheck] = Field(default_factory=list)
    extrapolation_warnings: list[str] = Field(default_factory=list)
    errors: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)


class InterventionResultRecord(BaseModel):
    """Persisted, immutable Stage 8 do-operator intervention result (population / interventional level)."""

    model_config = ConfigDict(extra="forbid")

    run_id: str = Field(..., min_length=1)
    run_type: Literal["intervention"] = "intervention"
    scm_id: str
    dataset_id: str
    dataset_version: str
    schema_hash: str | None = None
    graph_id: str
    graph_structure_type: GraphStructureType
    graph_independently_validated: bool = False
    identification_id: str | None = None
    scenario_name: str
    interventions: dict[str, float]
    reference_interventions: dict[str, float] | None = None
    target_outcome: str

    baseline_outcome_mean: float
    baseline_outcome_std: float
    intervened_outcome_mean: float
    intervened_outcome_std: float
    outcome_difference: float
    all_variable_means_baseline: dict[str, float] = Field(default_factory=dict)
    all_variable_means_intervened: dict[str, float] = Field(default_factory=dict)
    affected_descendants: list[str] = Field(default_factory=list)

    status: CounterfactualExecutionStatus
    uncertainty: CounterfactualUncertaintyInfo
    diagnostics: InterventionDiagnosticsReport

    study_design: StudyDesignType
    research_mode_unverified: bool = True
    assumptions: list[CausalAssumption] = Field(default_factory=list)
    limitations: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    provenance: dict[str, Any] = Field(default_factory=dict)
    random_seed: int
    library_versions: dict[str, str] = Field(default_factory=dict)
    execution_duration_ms: float
    executed_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    epistemic_status: EpistemicStatus = Field(default=EpistemicStatus.CAUSAL_ESTIMATED_UNVERIFIED)
    epistemic_disclaimer: str
    storage_path: str = ""


class CounterfactualRequest(BaseModel):
    """Request for an individual structural counterfactual via Abduction -> Action -> Prediction."""

    model_config = ConfigDict(extra="forbid")

    scm_id: str = Field(..., min_length=1)
    factual_observation: dict[str, float] | None = Field(
        default=None,
        description="Observed factual values for all variables in the SCM for this specific individual.",
    )
    dataset_row_index: int | None = Field(
        default=None,
        ge=0,
        description="Optional row index in the fitted dataset to pull factual observations from.",
    )
    interventions: dict[str, float] = Field(
        ...,
        min_length=1,
        description="Alternative intervention values do(X = x') to evaluate for this individual.",
    )
    target_outcome: str = Field(..., min_length=1)
    confidence_level: float = Field(default=0.95, gt=0.5, lt=0.999)
    allow_extrapolation: bool = Field(default=True)
    random_seed: int = Field(default=42, ge=0)
    notes: str = Field(default="")

    @model_validator(mode="after")
    def ensure_factual_source(self) -> CounterfactualRequest:
        if self.factual_observation is None and self.dataset_row_index is None:
            raise ValueError(
                "Either 'factual_observation' or 'dataset_row_index' must be provided for an individual counterfactual."
            )
        return self


class AbductionSummary(BaseModel):
    """Explicit record of Step A (Abduction): inferring individual exogenous noise terms U_i."""

    model_config = ConfigDict(extra="forbid")

    abduction_method: str
    exogenous_identifiable: bool
    inferred_exogenous_noise: dict[str, float] = Field(default_factory=dict)
    reconstructed_factual_values: dict[str, float] = Field(default_factory=dict)
    max_factual_reconstruction_error: float = 0.0
    explanation: str


class CounterfactualResultRecord(BaseModel):
    """Persisted, immutable Stage 8 individual counterfactual record (Abduction-Action-Prediction)."""

    model_config = ConfigDict(extra="forbid")

    run_id: str = Field(..., min_length=1)
    run_type: Literal["counterfactual"] = "counterfactual"
    scm_id: str
    dataset_id: str
    dataset_version: str
    schema_hash: str | None = None
    graph_id: str
    graph_structure_type: GraphStructureType
    graph_independently_validated: bool = False
    identification_id: str | None = None
    target_outcome: str

    factual_inputs: dict[str, float] = Field(default_factory=dict)
    factual_observed_outcome: float
    interventions: dict[str, float] = Field(default_factory=dict)
    abduction: AbductionSummary
    counterfactual_values: dict[str, float] = Field(default_factory=dict)
    counterfactual_outcome: float
    individual_difference: float
    affected_descendants: list[str] = Field(default_factory=list)

    status: CounterfactualExecutionStatus
    uncertainty: CounterfactualUncertaintyInfo
    diagnostics: InterventionDiagnosticsReport

    study_design: StudyDesignType
    research_mode_unverified: bool = True
    assumptions: list[CausalAssumption] = Field(default_factory=list)
    limitations: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    provenance: dict[str, Any] = Field(default_factory=dict)
    random_seed: int
    library_versions: dict[str, str] = Field(default_factory=dict)
    execution_duration_ms: float
    executed_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    epistemic_status: EpistemicStatus = Field(default=EpistemicStatus.CAUSAL_ESTIMATED_UNVERIFIED)
    epistemic_disclaimer: str
    storage_path: str = ""


class CounterfactualRunSummary(BaseModel):
    """Lightweight summary entry for listing prior intervention & counterfactual runs."""

    model_config = ConfigDict(extra="forbid")

    run_id: str
    run_type: CounterfactualRunType
    scm_id: str
    dataset_id: str
    graph_id: str
    target_outcome: str
    interventions: dict[str, float]
    status: CounterfactualExecutionStatus
    effect_summary: float | None = None
    extrapolation_detected: bool = False
    executed_at: datetime


class InterventionComparisonRequest(BaseModel):
    """Request to compare two or more intervention scenario runs."""

    model_config = ConfigDict(extra="forbid")

    run_ids: list[str] = Field(..., min_length=2)


class InterventionComparisonItem(BaseModel):
    """Summary of one intervention scenario in a cross-scenario comparison."""

    model_config = ConfigDict(extra="forbid")

    run_id: str
    scm_id: str
    scenario_name: str
    target_outcome: str
    interventions: dict[str, float]
    baseline_outcome_mean: float
    intervened_outcome_mean: float
    outcome_difference: float
    standard_error: float | None = None
    ci_lower: float | None = None
    ci_upper: float | None = None
    extrapolation_detected: bool = False


class InterventionComparisonReport(BaseModel):
    """Comparison across two or more do-operator intervention scenarios."""

    model_config = ConfigDict(extra="forbid")

    run_ids: list[str]
    same_scm_and_outcome: bool
    target_outcome: str | None = None
    items: list[InterventionComparisonItem]
    best_scenario_run_id: str | None = None
    outcome_range: tuple[float, float] | None = None
    interpretation_note: str
