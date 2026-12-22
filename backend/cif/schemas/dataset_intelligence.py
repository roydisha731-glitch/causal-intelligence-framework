"""Pydantic v2 contracts for the Dataset-Adaptive Intelligence Architecture (Phases 1–6).

Strictly additive and backward-compatible with all existing Stage 1–15 contracts:
- Profiles numerical, categorical, binary, ordinal, temporal, text, constant, and identifier variables.
- Never silently converts categorical variables into numerical values.
- Records calibrated confidence, uncertainty, and rationale for every inferred role.
- Supports user-confirmed overrides with versioned profile history and full provenance.
- Supports multi-domain detection, anti-pooling safeguards, domain slicing, and cross-domain comparison.
- Orchestrates adaptive recommendations across all 8 CIF capability workspaces and pre-execution validation.
"""

from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from cif.schemas.common import DomainType, ProvenanceRecord
from cif.schemas.dataset import FeatureDataType, FeatureRole


class AdaptiveMeasurementType(str, Enum):
    """Granular measurement scale detected without mutating or coercing raw values."""

    CONTINUOUS = "continuous"
    COUNT = "count"
    BINARY = "binary"
    ORDINAL = "ordinal"
    CATEGORICAL = "categorical"
    TEMPORAL = "temporal"
    IDENTIFIER = "identifier"
    TEXT = "text"
    CONSTANT = "constant"


class AdaptiveVariableRole(str, Enum):
    """Candidate structural or analytical role inferred for a variable."""

    TARGET = "target"
    TREATMENT = "treatment"
    OUTCOME = "outcome"
    CONFOUNDER = "confounder"
    MEDIATOR = "mediator"
    POST_TREATMENT = "post_treatment"
    IDENTIFIER = "identifier"
    DOMAIN_STRATIFIER = "domain_stratifier"
    TEMPORAL_INDEX = "temporal_index"
    COVARIATE = "covariate"
    UNASSIGNED = "unassigned"


class UncertaintyLevel(str, Enum):
    """Qualitative epistemic uncertainty band for an automated inference."""

    LOW = "low"
    MODERATE = "moderate"
    HIGH = "high"


class WorkspaceReadinessStatus(str, Enum):
    """Readiness classification for each of the 8 CIF workspaces on the active dataset."""

    READY = "ready"
    CAUTION = "caution"
    BLOCKED = "blocked"


class ValidationCheckStatus(str, Enum):
    """Status of an individual Phase 4 pre-execution adaptive scientific validation check."""

    PASS = "pass"
    WARNING = "warning"
    BLOCKED = "blocked"
    NOT_APPLICABLE = "not_applicable"


class VariableOverrideInput(BaseModel):
    """User-confirmed correction for a single variable's measurement type, role, or notes."""

    model_config = ConfigDict(extra="forbid")

    column_name: str = Field(..., min_length=1)
    measurement_type: AdaptiveMeasurementType | None = None
    role: AdaptiveVariableRole | None = None
    is_post_treatment: bool | None = None
    is_target_leakage: bool | None = None
    temporal_tier: int | None = Field(default=None, ge=0, le=20)
    rationale: str = Field(default="", max_length=1000)


class DatasetIntelligenceOverrideRequest(BaseModel):
    """Request to save user-confirmed variable or domain classification overrides."""

    model_config = ConfigDict(extra="forbid")

    confirmed_domain: DomainType | None = None
    domain_column_override: str | None = None
    variable_overrides: list[VariableOverrideInput] = Field(default_factory=list)
    reviewer_note: str = Field(default="", max_length=1000)


class VariableOverrideRecord(BaseModel):
    """Persisted user-confirmed override with timestamp and audit metadata."""

    model_config = ConfigDict(extra="forbid")

    column_name: str
    measurement_type: AdaptiveMeasurementType | None = None
    role: AdaptiveVariableRole | None = None
    is_post_treatment: bool | None = None
    is_target_leakage: bool | None = None
    temporal_tier: int | None = None
    rationale: str = ""
    updated_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))


class VariableIntelligenceProfile(BaseModel):
    """Comprehensive adaptive profile for a single dataset column."""

    model_config = ConfigDict(extra="forbid")

    name: str
    raw_dtype: str
    declared_data_type: FeatureDataType
    declared_role: FeatureRole

    # Automated detections
    inferred_measurement_type: AdaptiveMeasurementType
    measurement_type_confidence: float = Field(..., ge=0.0, le=1.0)
    inferred_role: AdaptiveVariableRole
    role_confidence: float = Field(..., ge=0.0, le=1.0)
    role_uncertainty: UncertaintyLevel
    role_rationale: str
    alternative_roles: list[AdaptiveVariableRole] = Field(default_factory=list)

    # Effective (post-override) values
    effective_measurement_type: AdaptiveMeasurementType
    effective_role: AdaptiveVariableRole
    user_confirmed: bool = False
    user_override: VariableOverrideRecord | None = None

    # Quality and distributional diagnostics
    non_null_count: int = Field(..., ge=0)
    missing_count: int = Field(..., ge=0)
    missing_rate: float = Field(..., ge=0.0, le=1.0)
    unique_count: int = Field(..., ge=0)
    cardinality_ratio: float = Field(..., ge=0.0, le=1.0)
    is_constant: bool = False
    is_numeric_native: bool = False
    is_binary_01_numeric: bool = False
    invalid_type_count: int = Field(default=0, ge=0)
    sample_values: list[str] = Field(default_factory=list)

    # Scientific risks
    target_leakage_risk: bool = False
    target_leakage_reason: str | None = None
    post_treatment_risk: bool = False
    post_treatment_reason: str | None = None
    temporal_tier_hint: int | None = None
    categorical_handling_note: str | None = None
    warnings: list[str] = Field(default_factory=list)


class LeakageAndTemporalAlert(BaseModel):
    """Explicit target-leakage or post-treatment ordering alert."""

    model_config = ConfigDict(extra="forbid")

    column_name: str
    alert_type: Literal["target_leakage", "post_treatment", "identifier_in_features", "temporal_ambiguity"]
    severity: Literal["warning", "high"]
    confidence: float = Field(..., ge=0.0, le=1.0)
    plain_language_message: str
    researcher_detail: str


class DomainStratumSummary(BaseModel):
    """Observed profile for a single domain stratum inside a multi-domain dataset."""

    model_config = ConfigDict(extra="forbid")

    domain_value: str
    canonical_domain: DomainType | None = None
    row_count: int = Field(..., ge=0)
    row_share: float = Field(..., ge=0.0, le=1.0)
    missing_rate: float = Field(..., ge=0.0, le=1.0)
    treatment_column: str | None = None
    treatment_positive_rate: float | None = None
    outcome_column: str | None = None
    outcome_mean: float | None = None
    outcome_std: float | None = None
    eligible_for_standalone_analysis: bool = True
    warnings: list[str] = Field(default_factory=list)


class DomainDetectionSummary(BaseModel):
    """Detected domain metadata and multi-domain heterogeneity assessment."""

    model_config = ConfigDict(extra="forbid")

    declared_domain: DomainType
    detected_domain: DomainType
    detection_confidence: float = Field(..., ge=0.0, le=1.0)
    detection_uncertainty: UncertaintyLevel
    detection_evidence: list[str] = Field(default_factory=list)
    user_confirmed_domain: DomainType | None = None

    multi_domain_detected: bool = False
    domain_column: str | None = None
    domain_values: list[str] = Field(default_factory=list)
    domain_strata: list[DomainStratumSummary] = Field(default_factory=list)
    pooling_allowed_by_default: bool = True
    pooling_risk_warning: str | None = None
    cross_domain_semantic_warning: str | None = None
    heterogeneity_score: float | None = Field(
        default=None,
        ge=0.0,
        description="Standardized cross-domain distributional divergence indicator (higher = stronger heterogeneity).",
    )


class MultiDomainComparisonMetric(BaseModel):
    """Side-by-side comparison of one variable across detected domain strata."""

    model_config = ConfigDict(extra="forbid")

    variable_name: str
    measurement_type: AdaptiveMeasurementType
    per_domain_mean: dict[str, float | None] = Field(default_factory=dict)
    per_domain_std: dict[str, float | None] = Field(default_factory=dict)
    per_domain_missing_rate: dict[str, float] = Field(default_factory=dict)
    max_standardized_mean_diff: float | None = None
    heterogeneity_flag: bool = False
    semantic_equivalence_assumed: Literal[False] = False
    interpretation_note: str


class MultiDomainComparisonReport(BaseModel):
    """Phase 3 multi-domain comparison report with anti-pooling and semantic-equivalence guards."""

    model_config = ConfigDict(extra="forbid")

    dataset_id: str
    version_id: str
    multi_domain_detected: bool
    domain_column: str | None = None
    strata: list[DomainStratumSummary] = Field(default_factory=list)
    comparison_statistically_appropriate: bool
    comparison_rationale: str
    pooling_prohibited_reason: str | None = None
    semantic_caveat: str
    variable_comparisons: list[MultiDomainComparisonMetric] = Field(default_factory=list)
    existing_domain_slice_datasets: list[dict[str, str]] = Field(default_factory=list)
    generated_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))


class DomainSliceRequest(BaseModel):
    """Request to materialize an immutable, provenance-linked dataset slice for one domain stratum."""

    model_config = ConfigDict(extra="forbid")

    domain_value: str = Field(..., min_length=1)
    domain_column: str | None = None
    dataset_name: str | None = None


class DomainSliceResponse(BaseModel):
    """Response returned after extracting a domain-specific child dataset with full provenance."""

    model_config = ConfigDict(extra="forbid")

    parent_dataset_id: str
    child_dataset_id: str
    domain_column: str
    domain_value: str
    resolved_domain_type: DomainType
    row_count: int = Field(..., ge=1)
    column_count: int = Field(..., ge=1)
    raw_storage_path: str
    already_existed: bool = False
    provenance: ProvenanceRecord


class AdaptiveWorkspaceRecommendation(BaseModel):
    """Tailored Phase 2 orchestration guidance for one of the 8 CIF capability workspaces."""

    model_config = ConfigDict(extra="forbid")

    workspace_number: int = Field(..., ge=1, le=8)
    workspace_id: str
    workspace_name: str
    nav_page_id: str
    readiness: WorkspaceReadinessStatus
    plain_language_summary: str
    recommended_action: str
    compatible_methods: list[str] = Field(default_factory=list)
    incompatible_or_blocked_methods: list[str] = Field(default_factory=list)
    prerequisites: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    assumptions: list[str] = Field(default_factory=list)
    researcher_diagnostics: dict[str, Any] = Field(default_factory=dict)


class AdaptiveValidationCheck(BaseModel):
    """Individual Phase 4 pre-execution scientific validation gate result."""

    model_config = ConfigDict(extra="forbid")

    check_id: str
    check_name: str
    status: ValidationCheckStatus
    plain_language_summary: str
    researcher_detail: str
    blocking_reasons: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)


class AdaptiveValidationRequest(BaseModel):
    """Optional targeted pre-execution validation request for a specific workspace or artifact set."""

    model_config = ConfigDict(extra="forbid")

    target_workspace: str | None = None
    version_id: str = Field(default="raw")
    graph_id: str | None = None
    identification_id: str | None = None
    scm_id: str | None = None
    treatment: str | None = None
    outcome: str | None = None
    estimator: str | None = None


class AdaptiveValidationSummary(BaseModel):
    """Phase 4 comprehensive pre-execution scientific validation summary."""

    model_config = ConfigDict(extra="forbid")

    dataset_id: str
    version_id: str
    target_workspace: str | None = None
    overall_status: ValidationCheckStatus
    can_execute_safely: bool
    checks: list[AdaptiveValidationCheck] = Field(default_factory=list)
    limitations: list[str] = Field(default_factory=list)
    uncertainty_notes: list[str] = Field(default_factory=list)
    refusal_safeguards_intact: Literal[True] = True
    validated_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))


class DataQualitySnapshot(BaseModel):
    """Compact summary of Stage 2 quality findings embedded in the Dataset Intelligence Profile."""

    model_config = ConfigDict(extra="forbid")

    row_count: int = Field(..., ge=0)
    column_count: int = Field(..., ge=0)
    total_missing_cells: int = Field(..., ge=0)
    overall_missing_rate: float = Field(..., ge=0.0, le=1.0)
    duplicate_row_count: int = Field(..., ge=0)
    duplicate_row_rate: float = Field(..., ge=0.0, le=1.0)
    constant_columns: list[str] = Field(default_factory=list)
    invalid_type_columns: dict[str, int] = Field(default_factory=dict)
    categorical_columns: list[str] = Field(default_factory=list)
    identifier_columns: list[str] = Field(default_factory=list)
    temporal_columns: list[str] = Field(default_factory=list)
    quality_warnings: list[str] = Field(default_factory=list)
    raw_data_modified: Literal[False] = False


class DatasetIntelligenceProfileVersionSummary(BaseModel):
    """Metadata entry for a persisted version of a Dataset Intelligence Profile."""

    model_config = ConfigDict(extra="forbid")

    profile_id: str
    profile_version: int = Field(..., ge=1)
    dataset_id: str
    dataset_version: str
    schema_hash: str | None = None
    override_count: int = Field(..., ge=0)
    generated_at: datetime
    trigger_reason: str


class DatasetIntelligenceProfile(BaseModel):
    """Versioned Dataset Intelligence Profile (Phases 1–6) with viewer + researcher diagnostics."""

    model_config = ConfigDict(extra="forbid")

    profile_id: str
    profile_version: int = Field(..., ge=1)
    dataset_id: str
    dataset_name: str
    dataset_version: str = "raw"
    schema_hash: str | None = None
    generated_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    trigger_reason: str = "initial_profile"

    # Plain-language overview for ordinary viewers
    executive_summary: str
    recommended_next_steps: list[str] = Field(default_factory=list)

    # Core analytical intelligence sections
    quality_summary: DataQualitySnapshot
    domain_detection: DomainDetectionSummary
    variables: list[VariableIntelligenceProfile] = Field(default_factory=list)
    leakage_and_temporal_alerts: list[LeakageAndTemporalAlert] = Field(default_factory=list)
    workspace_recommendations: list[AdaptiveWorkspaceRecommendation] = Field(default_factory=list)
    adaptive_validation: AdaptiveValidationSummary

    # Unresolved assumptions, warnings, and user-confirmed overrides
    warnings: list[str] = Field(default_factory=list)
    unresolved_assumptions: list[str] = Field(default_factory=list)
    user_overrides: list[VariableOverrideRecord] = Field(default_factory=list)
    reviewer_note: str = ""

    # Immutable provenance
    provenance: ProvenanceRecord
