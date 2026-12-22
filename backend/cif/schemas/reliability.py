"""Phase 8 Pydantic v2 schemas for Stage 10: Reliability and Uncertainty Evaluation Engine.

Enforces strict scientific separation across:
- Predictive reliability, probability calibration, and regression interval coverage
- Aleatoric vs. epistemic predictive uncertainty (never fabricating unavailable components)
- Causal effect reliability (identification, overlap/positivity, ESS, extreme weights, balance)
- Structural Causal Model (SCM) and individual counterfactual reliability
- Covariate, prior/label, and concept distribution-shift evaluation
- Transparent rule-based reliability gates (NO unexplained weighted confidence score)
- 7-component separated uncertainty decomposition
"""

from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from cif.schemas.common import EpistemicStatus


class ReliabilityGateStatus(str, Enum):
    """Explicit rule-based reliability outcomes (Section 11)."""

    RELIABLE_WITHIN_EVALUATED_SCOPE = "reliable_within_evaluated_scope"
    RELIABLE_WITH_CAVEATS = "reliable_with_caveats"
    INSUFFICIENT_EVIDENCE = "insufficient_evidence"
    UNRELIABLE = "unreliable"
    NOT_EVALUABLE = "not_evaluable"


class ReliabilityEvaluationType(str, Enum):
    """Type of Stage 10 reliability evaluation artifact."""

    PREDICTIVE_RELIABILITY = "predictive_reliability"
    PREDICTIVE_CALIBRATION = "predictive_calibration"
    PREDICTIVE_UNCERTAINTY = "predictive_uncertainty"
    CAUSAL_RELIABILITY = "causal_reliability"
    SCM_RELIABILITY = "scm_reliability"
    COUNTERFACTUAL_RELIABILITY = "counterfactual_reliability"
    DISTRIBUTION_SHIFT = "distribution_shift"
    INTEGRATED_RELIABILITY = "integrated_reliability"


class ReliabilityMethodId(str, Enum):
    """Registered Stage 10 reliability, calibration, uncertainty, and shift methods."""

    CLASSIFICATION_CALIBRATION_DIAGNOSTICS = "classification_calibration_diagnostics"
    PLATT_SCALING_CALIBRATION = "platt_scaling_calibration"
    ISOTONIC_REGRESSION_CALIBRATION = "isotonic_regression_calibration"
    REGRESSION_INTERVAL_CALIBRATION = "regression_interval_calibration"
    PREDICTIVE_UNCERTAINTY_QUANTIFICATION = "predictive_uncertainty_quantification"
    CAUSAL_EFFECT_RELIABILITY_AUDIT = "causal_effect_reliability_audit"
    SCM_STRUCTURAL_RELIABILITY_AUDIT = "scm_structural_reliability_audit"
    COUNTERFACTUAL_RELIABILITY_AUDIT = "counterfactual_reliability_audit"
    DISTRIBUTION_SHIFT_EVALUATOR = "distribution_shift_evaluator"
    INTEGRATED_RELIABILITY_GATE = "integrated_reliability_gate"


class CalibrationMethodOption(str, Enum):
    """Supported calibration evaluation / recalibration options."""

    NONE_EVALUATE_ONLY = "none_evaluate_only"
    PLATT_SCALING = "platt_scaling"
    ISOTONIC_REGRESSION = "isotonic_regression"


class UncertaintyComponentType(str, Enum):
    """Mandatory 7 separated uncertainty dimensions (Sections 3 & 12)."""

    STATISTICAL = "statistical"
    MODEL = "model"
    DATA = "data"
    IDENTIFICATION = "identification"
    STRUCTURAL = "structural"
    METHODOLOGICAL = "methodological"
    DISTRIBUTION_SHIFT = "distribution_shift"


class ReliabilityThresholds(BaseModel):
    """Explicit, configurable decision-gate thresholds (zero hidden weights)."""

    model_config = ConfigDict(extra="forbid")

    max_ece_reliable: float = Field(default=0.05, gt=0.0, lt=1.0)
    max_ece_caveat: float = Field(default=0.12, gt=0.0, lt=1.0)
    min_calibration_samples: int = Field(default=50, ge=10)
    interval_coverage_tolerance: float = Field(default=0.08, gt=0.0, lt=0.5)
    min_ess_ratio_reliable: float = Field(default=0.50, gt=0.0, le=1.0)
    min_ess_ratio_caveat: float = Field(default=0.25, gt=0.0, le=1.0)
    max_smd_reliable: float = Field(default=0.10, gt=0.0)
    max_smd_caveat: float = Field(default=0.25, gt=0.0)
    max_outside_support_reliable: float = Field(default=0.05, ge=0.0, le=1.0)
    max_outside_support_caveat: float = Field(default=0.20, ge=0.0, le=1.0)
    max_extreme_weight_fraction: float = Field(default=0.10, ge=0.0, le=1.0)
    psi_moderate_threshold: float = Field(default=0.10, gt=0.0)
    psi_severe_threshold: float = Field(default=0.25, gt=0.0)
    missingness_delta_warning: float = Field(default=0.05, gt=0.0, le=1.0)
    min_scm_mean_r2_reliable: float = Field(default=0.50, ge=0.0, le=1.0)
    max_factual_reconstruction_error: float = Field(default=1e-4, gt=0.0)

    @model_validator(mode="after")
    def validate_threshold_ordering(self) -> ReliabilityThresholds:
        if self.max_ece_reliable > self.max_ece_caveat:
            raise ValueError("max_ece_reliable must be <= max_ece_caveat.")
        if self.min_ess_ratio_caveat > self.min_ess_ratio_reliable:
            raise ValueError("min_ess_ratio_caveat must be <= min_ess_ratio_reliable.")
        if self.max_smd_reliable > self.max_smd_caveat:
            raise ValueError("max_smd_reliable must be <= max_smd_caveat.")
        if self.psi_moderate_threshold > self.psi_severe_threshold:
            raise ValueError("psi_moderate_threshold must be <= psi_severe_threshold.")
        return self


class ReliabilityMethodDescriptor(BaseModel):
    """Documentation of a registered Stage 10 reliability method."""

    model_config = ConfigDict(extra="forbid")

    method_id: ReliabilityMethodId
    display_name: str
    category: Literal[
        "predictive",
        "calibration",
        "uncertainty",
        "causal",
        "scm",
        "counterfactual",
        "distribution_shift",
        "gate",
    ]
    assumptions: list[str]
    limitations: list[str]
    outputs_summary: list[str]
    library_stack: list[str] = Field(default_factory=list)


class ReliabilityValidationRequest(BaseModel):
    """Pre-evaluation eligibility check across any Stage 10 endpoint."""

    model_config = ConfigDict(extra="forbid")

    evaluation_type: ReliabilityEvaluationType
    model_id: str | None = None
    identification_id: str | None = None
    estimation_id: str | None = None
    scm_id: str | None = None
    run_id: str | None = None
    reference_dataset_id: str | None = None
    evaluation_dataset_id: str | None = None


class ReliabilityValidationReport(BaseModel):
    """Structured pre-evaluation validation and eligibility result."""

    model_config = ConfigDict(extra="forbid")

    valid: bool
    eligible: bool
    refusal_reason: str | None = None
    evaluation_type: ReliabilityEvaluationType
    errors: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)


class PredictiveReliabilityRequest(BaseModel):
    """Request for predictive reliability (classification/regression metrics, calibration, interval coverage)."""

    model_config = ConfigDict(extra="forbid")

    model_id: str = Field(..., min_length=1)
    evaluation_dataset_id: str | None = Field(
        default=None,
        description="Optional held-out external dataset ID; if omitted uses the model's test split.",
    )
    evaluation_dataset_version: str = Field(default="raw")
    n_bins: int = Field(default=10, ge=3, le=25)
    nominal_coverage: float = Field(default=0.90, gt=0.5, lt=0.999)
    random_seed: int = Field(default=42, ge=0)
    thresholds: ReliabilityThresholds = Field(default_factory=ReliabilityThresholds)


class PredictiveCalibrationRequest(BaseModel):
    """Request for dedicated calibration diagnostics and optional Platt/Isotonic recalibration."""

    model_config = ConfigDict(extra="forbid")

    model_id: str = Field(..., min_length=1)
    calibration_method: CalibrationMethodOption = Field(
        default=CalibrationMethodOption.NONE_EVALUATE_ONLY
    )
    n_bins: int = Field(default=10, ge=3, le=25)
    random_seed: int = Field(default=42, ge=0)
    thresholds: ReliabilityThresholds = Field(default_factory=ReliabilityThresholds)


class PredictiveUncertaintyRequest(BaseModel):
    """Request for predictive uncertainty evaluation separating aleatoric and epistemic components."""

    model_config = ConfigDict(extra="forbid")

    model_id: str = Field(..., min_length=1)
    n_bootstrap: int = Field(default=30, ge=10, le=200)
    confidence_level: float = Field(default=0.90, gt=0.5, lt=0.999)
    random_seed: int = Field(default=42, ge=0)
    thresholds: ReliabilityThresholds = Field(default_factory=ReliabilityThresholds)


class CausalReliabilityRequest(BaseModel):
    """Request for causal effect reliability evaluation consuming Stage 6 & Stage 7 artifacts."""

    model_config = ConfigDict(extra="forbid")

    estimation_id: str | None = Field(default=None)
    identification_id: str | None = Field(default=None)
    thresholds: ReliabilityThresholds = Field(default_factory=ReliabilityThresholds)

    @model_validator(mode="after")
    def ensure_causal_source(self) -> CausalReliabilityRequest:
        if not self.estimation_id and not self.identification_id:
            raise ValueError("Either 'estimation_id' or 'identification_id' must be provided.")
        return self


class SCMReliabilityRequest(BaseModel):
    """Request for Stage 8 SCM structural reliability audit."""

    model_config = ConfigDict(extra="forbid")

    scm_id: str = Field(..., min_length=1)
    thresholds: ReliabilityThresholds = Field(default_factory=ReliabilityThresholds)


class CounterfactualReliabilityRequest(BaseModel):
    """Request for Stage 8 intervention or individual counterfactual reliability audit."""

    model_config = ConfigDict(extra="forbid")

    run_id: str = Field(..., min_length=1)
    thresholds: ReliabilityThresholds = Field(default_factory=ReliabilityThresholds)


class DistributionShiftRequest(BaseModel):
    """Request to evaluate covariate, label/prior, and (when labeled) concept shift between two datasets."""

    model_config = ConfigDict(extra="forbid")

    reference_dataset_id: str = Field(..., min_length=1)
    reference_dataset_version: str = Field(default="raw")
    evaluation_dataset_id: str = Field(..., min_length=1)
    evaluation_dataset_version: str = Field(default="raw")
    feature_columns: list[str] | None = Field(default=None)
    target_column: str | None = Field(default=None)
    model_id: str | None = Field(
        default=None,
        description="Optional Stage 3 predictive model ID to measure performance shift when target_column is present.",
    )
    n_psi_bins: int = Field(default=10, ge=4, le=20)
    thresholds: ReliabilityThresholds = Field(default_factory=ReliabilityThresholds)


class IntegratedReliabilityRequest(BaseModel):
    """Integrated Stage 10 reliability evaluation spanning predictive, causal, SCM, counterfactual, and shift artifacts."""

    model_config = ConfigDict(extra="forbid")

    model_id: str | None = None
    identification_id: str | None = None
    estimation_id: str | None = None
    scm_id: str | None = None
    run_id: str | None = None
    reference_dataset_id: str | None = None
    evaluation_dataset_id: str | None = None
    calibration_method: CalibrationMethodOption = Field(
        default=CalibrationMethodOption.NONE_EVALUATE_ONLY
    )
    n_bootstrap: int = Field(default=25, ge=10, le=200)
    confidence_level: float = Field(default=0.90, gt=0.5, lt=0.999)
    random_seed: int = Field(default=42, ge=0)
    thresholds: ReliabilityThresholds = Field(default_factory=ReliabilityThresholds)

    @model_validator(mode="after")
    def ensure_at_least_one_artifact(self) -> IntegratedReliabilityRequest:
        if not any(
            [
                self.model_id,
                self.identification_id,
                self.estimation_id,
                self.scm_id,
                self.run_id,
                self.reference_dataset_id and self.evaluation_dataset_id,
            ]
        ):
            raise ValueError(
                "Integrated reliability evaluation requires at least one source artifact "
                "(model_id, identification_id, estimation_id, scm_id, run_id, or reference+evaluation datasets)."
            )
        return self


class ReliabilityDiagramBin(BaseModel):
    """Single bin of a classification reliability diagram."""

    model_config = ConfigDict(extra="forbid")

    bin_index: int
    bin_lower: float
    bin_upper: float
    count: int
    mean_predicted_probability: float | None = None
    empirical_positive_rate: float | None = None
    abs_calibration_gap: float | None = None


class ReliabilityFinding(BaseModel):
    """Individual rule-based reliability gate finding (Section 11 — no unexplained weights)."""

    model_config = ConfigDict(extra="forbid")

    dimension: str
    status: ReliabilityGateStatus
    evidence: dict[str, Any] = Field(default_factory=dict)
    threshold_or_criterion: str
    reason: str
    severity: Literal["info", "warning", "critical"]
    limitations: list[str] = Field(default_factory=list)
    recommended_additional_evidence: list[str] = Field(default_factory=list)


class UncertaintyComponentEntry(BaseModel):
    """One of the 7 mandatory separated uncertainty dimensions (Section 12)."""

    model_config = ConfigDict(extra="forbid")

    component: UncertaintyComponentType
    evaluated: bool
    available: bool
    quantified_or_qualitative: Literal["quantified", "qualitative", "unavailable"]
    method_used: str | None = None
    available_evidence: str
    result_summary: str
    numeric_estimate: float | None = None
    limitations: list[str] = Field(default_factory=list)


class UncertaintyDecompositionReport(BaseModel):
    """Transparent 7-way uncertainty decomposition without arbitrary score collapsing."""

    model_config = ConfigDict(extra="forbid")

    components: list[UncertaintyComponentEntry]
    no_arbitrary_aggregation_notice: str = (
        "Statistical, model, data, identification, structural, methodological, and distribution-shift "
        "uncertainties are reported separately and NEVER collapsed into an unexplained single confidence score."
    )


class ReliabilityDiagnosticsReport(BaseModel):
    """Structured diagnostic summary attached to every persisted Stage 10 artifact."""

    model_config = ConfigDict(extra="forbid")

    dimensions_evaluated: list[str] = Field(default_factory=list)
    dimensions_not_evaluated: list[str] = Field(default_factory=list)
    critical_failure_count: int = 0
    warning_count: int = 0
    missing_evidence_flags: list[str] = Field(default_factory=list)
    abstention_signals: list[str] = Field(
        default_factory=list,
        description="Informational signals for future Stage 13 abstention workflow (Stage 13 remains unimplemented).",
    )
    quality_notes: list[str] = Field(default_factory=list)


class ReliabilityResultRecord(BaseModel):
    """Persisted, immutable Stage 10 Reliability & Uncertainty Evaluation artifact."""

    model_config = ConfigDict(extra="forbid")

    reliability_id: str = Field(..., min_length=1)
    evaluation_type: ReliabilityEvaluationType
    methods_used: list[ReliabilityMethodId] = Field(default_factory=list)
    overall_status: ReliabilityGateStatus
    gate_decision_rule: str

    # Source lineage identifiers
    dataset_ids: list[str] = Field(default_factory=list)
    model_id: str | None = None
    identification_id: str | None = None
    estimation_id: str | None = None
    scm_id: str | None = None
    counterfactual_run_id: str | None = None

    epistemic_status: EpistemicStatus
    epistemic_disclaimer: str
    summary: str

    findings: list[ReliabilityFinding] = Field(default_factory=list)
    uncertainty_decomposition: UncertaintyDecompositionReport
    predictive_metrics: dict[str, Any] | None = None
    calibration_metrics: dict[str, Any] | None = None
    predictive_uncertainty: dict[str, Any] | None = None
    causal_reliability: dict[str, Any] | None = None
    scm_reliability: dict[str, Any] | None = None
    counterfactual_reliability: dict[str, Any] | None = None
    distribution_shift: dict[str, Any] | None = None

    warnings: list[str] = Field(default_factory=list)
    limitations: list[str] = Field(default_factory=list)
    diagnostics: ReliabilityDiagnosticsReport = Field(default_factory=ReliabilityDiagnosticsReport)
    thresholds_used: ReliabilityThresholds = Field(default_factory=ReliabilityThresholds)
    configuration: dict[str, Any] = Field(default_factory=dict)
    provenance: dict[str, Any] = Field(default_factory=dict)

    random_seed: int | None = None
    library_versions: dict[str, str] = Field(default_factory=dict)
    cif_phase: str = "Phase 8 - Reliability & Uncertainty Evaluation"
    cif_stage: int = 10
    execution_duration_ms: float
    evaluated_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    storage_path: str = ""


class ReliabilitySummary(BaseModel):
    """Lightweight summary row for listing stored Stage 10 reliability evaluations."""

    model_config = ConfigDict(extra="forbid")

    reliability_id: str
    evaluation_type: ReliabilityEvaluationType
    overall_status: ReliabilityGateStatus
    epistemic_status: EpistemicStatus
    source_artifact_id: str | None = None
    critical_failure_count: int = 0
    warning_count: int = 0
    summary: str
    evaluated_at: datetime
