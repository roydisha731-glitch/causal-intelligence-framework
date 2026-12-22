"""Phase 5 Pydantic v2 schemas for Stage 7: Causal Effect Estimation Engine.

Strictly additive contracts preserving all Phase 1-4 schemas.
"""

from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from cif.schemas.causal import EstimandType
from cif.schemas.causal_discovery import GraphStructureType
from cif.schemas.causal_identification import (
    IdentificationMethodId,
    Stage7EligibilityStatus,
    StudyDesignType,
)
from cif.schemas.common import CausalAssumption, EpistemicStatus, MissingDataPolicy


class EstimatorId(str, Enum):
    """Registered Phase 5 baseline causal effect estimators."""

    OUTCOME_REGRESSION_G_COMPUTATION = "outcome_regression_g_computation"
    IPTW = "iptw"
    PROPENSITY_SCORE_MATCHING = "propensity_score_matching"
    DOUBLY_ROBUST_AIPW = "doubly_robust_aipw"
    LINEAR_ADJUSTMENT = "linear_adjustment"


class NuisanceModelType(str, Enum):
    """Configurable nuisance model families for outcome and propensity models."""

    LINEAR_REGRESSION = "linear_regression"
    RIDGE = "ridge"
    LOGISTIC_REGRESSION = "logistic_regression"
    RANDOM_FOREST = "random_forest"
    GRADIENT_BOOSTING = "gradient_boosting"


class EstimationStatus(str, Enum):
    """Explicit outcome status of a causal effect estimation execution."""

    ESTIMATED_UNDER_ASSUMPTIONS = "estimated_under_assumptions"
    REFUSED_UNIDENTIFIED = "refused_unidentified"
    REFUSED_POSITIVITY_VIOLATION = "refused_positivity_violation"
    REFUSED_INVALID_CONFIGURATION = "refused_invalid_configuration"
    FAILED = "failed"


class EstimatorDescriptor(BaseModel):
    """Metadata, assumptions, data requirements, and limitations for an estimator."""

    model_config = ConfigDict(extra="forbid")

    estimator_id: EstimatorId
    display_name: str
    family: str
    supported_treatment_types: list[str]
    supported_outcome_types: list[str]
    supported_estimands: list[EstimandType]
    statistical_assumptions: list[str]
    data_requirements: list[str]
    known_limitations: list[str]
    default_parameters: dict[str, Any] = Field(default_factory=dict)
    library_stack: list[str] = Field(default_factory=list)


class EstimationConfig(BaseModel):
    """Explicit configuration for Stage 7 causal effect estimation."""

    model_config = ConfigDict(extra="forbid")

    identification_id: str = Field(..., min_length=1)
    estimator: EstimatorId
    estimator_selection_rationale: str = Field(
        default="",
        description="Explicit justification for selecting this estimator; populated transparently if omitted.",
    )
    adjustment_variables: list[str] | None = Field(
        default=None,
        description="Optional explicit adjustment set (must be valid per Stage 6 identification).",
    )
    estimand_type: EstimandType = Field(default=EstimandType.ATE)
    outcome_model: NuisanceModelType | None = Field(
        default=None,
        description="Optional nuisance outcome model (defaults honestly based on outcome type and estimator).",
    )
    propensity_model: NuisanceModelType = Field(default=NuisanceModelType.LOGISTIC_REGRESSION)
    use_cross_fitting: bool = Field(
        default=False,
        description="Optional K-fold cross-fitting for AIPW nuisance models.",
    )
    n_folds: int = Field(default=3, ge=2, le=10)
    propensity_clip_min: float = Field(default=0.01, ge=0.0001, lt=0.25)
    propensity_clip_max: float = Field(default=0.99, gt=0.75, le=0.9999)
    strict_positivity_refusal: bool = Field(
        default=True,
        description="Refuse estimation when propensity overlap or positivity is severely violated.",
    )
    max_outside_support_fraction: float = Field(
        default=0.5,
        gt=0.0,
        le=1.0,
        description="Threshold of observations outside common propensity support triggering refusal when strict.",
    )
    max_extreme_weight_fraction: float = Field(
        default=0.35,
        gt=0.0,
        le=1.0,
        description="Threshold of extreme IPTW weights (>20) triggering refusal when strict.",
    )
    matching_k_neighbors: int = Field(default=1, ge=1, le=10)
    matching_caliper_std: float | None = Field(default=0.2, gt=0.0, le=5.0)
    matching_with_replacement: bool = Field(default=True)
    include_treatment_covariate_interactions: bool = Field(
        default=False,
        description="Optional centered T * (X - X_bar) interaction terms in linear_adjustment.",
    )
    confidence_level: float = Field(default=0.95, gt=0.5, lt=0.999)
    bootstrap_replicates: int = Field(default=100, ge=20, le=1000)
    missing_data_policy: MissingDataPolicy = Field(default=MissingDataPolicy.FAIL_ON_MISSING)
    random_seed: int = Field(default=42, ge=0)
    notes: str = Field(default="")


class EstimationValidationReport(BaseModel):
    """Structured pre-estimation validation check."""

    model_config = ConfigDict(extra="forbid")

    valid: bool
    can_proceed: bool
    identification_id: str
    estimator: EstimatorId
    eligibility_status: Stage7EligibilityStatus | None = None
    refusal_reason: str | None = None
    sample_size: int = 0
    treated_count: int | None = None
    control_count: int | None = None
    adjustment_variables: list[str] = Field(default_factory=list)
    missing_value_summary: dict[str, int] = Field(default_factory=dict)
    errors: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)


class EffectQuantityEstimate(BaseModel):
    """Estimated causal quantity (ATE or ATT) with statistical uncertainty."""

    model_config = ConfigDict(extra="forbid")

    estimand: EstimandType
    estimate: float | None = None
    standard_error: float | None = None
    ci_lower: float | None = None
    ci_upper: float | None = None
    confidence_level: float = 0.95
    ci_method: str = "unavailable"
    p_value: float | None = None
    supported: bool = True
    unavailable_reason: str | None = None


class CovariateBalanceMetric(BaseModel):
    """Standardized mean difference and variance ratio before and after adjustment."""

    model_config = ConfigDict(extra="forbid")

    covariate: str
    smd_before: float | None = None
    smd_after: float | None = None
    variance_ratio_before: float | None = None
    variance_ratio_after: float | None = None
    balanced_after: bool | None = None


class PropensityOverlapDiagnostics(BaseModel):
    """Propensity score distribution and positivity/overlap assessment."""

    model_config = ConfigDict(extra="forbid")

    applicable: bool = False
    propensity_min: float | None = None
    propensity_max: float | None = None
    treated_propensity_mean: float | None = None
    control_propensity_mean: float | None = None
    overlap_region_min: float | None = None
    overlap_region_max: float | None = None
    share_outside_common_support: float | None = None
    share_clipped: float | None = None
    positivity_adequate: bool | None = None
    warnings: list[str] = Field(default_factory=list)


class WeightDiagnostics(BaseModel):
    """Inverse probability weight stability and Kish Effective Sample Size diagnostics."""

    model_config = ConfigDict(extra="forbid")

    applicable: bool = False
    weight_min: float | None = None
    weight_max: float | None = None
    weight_mean: float | None = None
    weight_p95: float | None = None
    weight_p99: float | None = None
    effective_sample_size_total: float | None = None
    effective_sample_size_treated: float | None = None
    effective_sample_size_control: float | None = None
    ess_ratio: float | None = None
    extreme_weight_count: int = 0
    extreme_weight_fraction: float = 0.0
    weights_stable: bool | None = None
    warnings: list[str] = Field(default_factory=list)


class MatchingDiagnostics(BaseModel):
    """Propensity score matching coverage and distance diagnostics."""

    model_config = ConfigDict(extra="forbid")

    applicable: bool = False
    matched_treated_count: int = 0
    unmatched_treated_count: int = 0
    matched_control_count: int = 0
    caliper_used: float | None = None
    mean_match_distance: float | None = None
    warnings: list[str] = Field(default_factory=list)


class UncertaintyBreakdown(BaseModel):
    """Explicit separation of statistical, model, identification, and data uncertainties."""

    model_config = ConfigDict(extra="forbid")

    statistical_uncertainty_note: str
    model_uncertainty_note: str
    identification_uncertainty_note: str
    data_limitations: list[str] = Field(default_factory=list)
    narrow_ci_caveat: str = (
        "A narrow confidence interval reflects finite-sample sampling precision only; "
        "it does NOT validate causal identification assumptions or rule out unmeasured confounding."
    )


class EstimationDiagnosticsReport(BaseModel):
    """Comprehensive Phase 5 estimation quality and assumption diagnostic report."""

    model_config = ConfigDict(extra="forbid")

    sample_size: int
    rows_dropped_for_missing: int = 0
    treated_count: int | None = None
    control_count: int | None = None
    effective_sample_size: float | None = None
    model_specification: dict[str, Any] = Field(default_factory=dict)
    model_converged: bool = True
    convergence_notes: list[str] = Field(default_factory=list)
    propensity_overlap: PropensityOverlapDiagnostics = Field(default_factory=PropensityOverlapDiagnostics)
    weight_diagnostics: WeightDiagnostics = Field(default_factory=WeightDiagnostics)
    matching_diagnostics: MatchingDiagnostics = Field(default_factory=MatchingDiagnostics)
    covariate_balance: list[CovariateBalanceMetric] = Field(default_factory=list)
    max_abs_smd_before: float | None = None
    max_abs_smd_after: float | None = None
    balance_adequate: bool | None = None
    specification_sensitivity_note: str = (
        "Compare estimates across multiple estimators (e.g., G-computation, IPTW, AIPW, linear adjustment) "
        "to assess sensitivity to functional-form assumptions."
    )
    diagnostic_warnings: list[str] = Field(default_factory=list)


class EstimationResultRecord(BaseModel):
    """Persisted, immutable Stage 7 Causal Effect Estimation record with full provenance."""

    model_config = ConfigDict(extra="forbid")

    estimation_id: str = Field(..., min_length=1)
    identification_id: str
    dataset_id: str
    dataset_version: str
    schema_hash: str | None = None
    graph_id: str
    graph_structure_type: GraphStructureType
    graph_is_fully_directed: bool
    graph_is_validated_causal_model: Literal[False] = False
    graph_validation_status: bool
    treatment: str
    outcome: str
    identification_method: IdentificationMethodId
    adjustment_set: list[str] = Field(default_factory=list)
    estimator: EstimatorId
    estimator_display_name: str
    estimator_version: str
    estimator_selection_reason: str
    estimator_parameters: dict[str, Any] = Field(default_factory=dict)

    status: EstimationStatus
    refusal_reason: str | None = None
    ate: EffectQuantityEstimate
    att: EffectQuantityEstimate
    diagnostics: EstimationDiagnosticsReport
    uncertainty_breakdown: UncertaintyBreakdown

    # Mandatory scientific integrity fields (Section 7)
    causal_effect_identified: bool
    study_design: StudyDesignType
    causal_sufficiency_assumed: bool
    unmeasured_confounding_possible: bool
    consistency_and_positivity_assumed: bool
    conditional_exchangeability_assumed: bool
    measurement_limitations: list[str] = Field(default_factory=list)
    selection_bias_warning: str

    assumptions: list[CausalAssumption] = Field(default_factory=list)
    limitations: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)

    preprocessing_note: str
    random_seed: int
    config: EstimationConfig
    config_hash: str
    library_versions: dict[str, str] = Field(default_factory=dict)
    execution_duration_ms: float
    executed_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    epistemic_status: EpistemicStatus = Field(default=EpistemicStatus.CAUSAL_HYPOTHESIZED)
    epistemic_disclaimer: str
    storage_path: str = ""


class EstimationComparisonRequest(BaseModel):
    """Request to compare two or more Stage 7 causal effect estimation results."""

    model_config = ConfigDict(extra="forbid")

    estimation_ids: list[str] = Field(..., min_length=2)


class EstimationComparisonItem(BaseModel):
    """Summary row for one estimation result in a cross-estimator comparison."""

    model_config = ConfigDict(extra="forbid")

    estimation_id: str
    identification_id: str
    estimator: EstimatorId
    estimator_display_name: str
    status: EstimationStatus
    ate_estimate: float | None = None
    ate_se: float | None = None
    ate_ci_lower: float | None = None
    ate_ci_upper: float | None = None
    att_estimate: float | None = None
    max_abs_smd_after: float | None = None
    effective_sample_size: float | None = None
    positivity_adequate: bool | None = None


class EstimationComparisonReport(BaseModel):
    """Cross-estimator sensitivity comparison report (never proof of causal truth)."""

    model_config = ConfigDict(extra="forbid")

    estimation_ids: list[str]
    same_identification_context: bool
    treatment: str | None = None
    outcome: str | None = None
    items: list[EstimationComparisonItem]
    ate_min: float | None = None
    ate_max: float | None = None
    ate_spread: float | None = None
    all_ate_cis_overlap: bool | None = None
    sign_consistent: bool | None = None
    interpretation_note: str
