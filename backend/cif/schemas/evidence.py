"""Phase 9 Pydantic v2 schemas for Stage 11: Evidence and Robustness Check Engine.

Enforces strict scientific separation across:
- Causal refutation tests (random common cause, placebo treatment, placebo outcome, subsample, bootstrap)
- Unmeasured-confounding sensitivity (Cinelli-Hazlett partial R^2 OVB, Robustness Value, tipping point)
- E-value calculations (RR, justified OR, and RD with valid baseline risk ONLY — never blind ATE)
- Rosenbaum bounds (strictly for valid matched-pair designs ONLY)
- Alternative valid adjustment-set robustness, estimator robustness, graph/CPDAG orientation robustness,
  and specification/data robustness
- Transparent rule-based Evidence Assessment (NO arbitrary numerical robustness score)
"""

from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from cif.schemas.common import EpistemicStatus


class EvidenceStatus(str, Enum):
    """Explicit rule-based Stage 11 evidence assessment statuses (Section 13)."""

    SUPPORTS_ROBUSTNESS_WITHIN_SCOPE = "supports_robustness_within_scope"
    SUPPORTS_WITH_CAVEATS = "supports_with_caveats"
    SENSITIVE_TO_ASSUMPTIONS = "sensitive_to_assumptions"
    CONTRADICTORY_EVIDENCE = "contradictory_evidence"
    INSUFFICIENT_EVIDENCE = "insufficient_evidence"
    NOT_EVALUABLE = "not_evaluable"


class EvidenceEvaluationType(str, Enum):
    """Category of Stage 11 evidence and robustness artifact."""

    REFUTATION_RANDOM_COMMON_CAUSE = "refutation_random_common_cause"
    REFUTATION_PLACEBO_TREATMENT = "refutation_placebo_treatment"
    REFUTATION_PLACEBO_OUTCOME = "refutation_placebo_outcome"
    REFUTATION_SUBSAMPLE = "refutation_subsample"
    REFUTATION_BOOTSTRAP = "refutation_bootstrap"
    SENSITIVITY_UNMEASURED_CONFOUNDING = "sensitivity_unmeasured_confounding"
    SENSITIVITY_E_VALUE = "sensitivity_e_value"
    SENSITIVITY_ROSENBAUM = "sensitivity_rosenbaum"
    ROBUSTNESS_ADJUSTMENT_SETS = "robustness_adjustment_sets"
    ROBUSTNESS_ESTIMATORS = "robustness_estimators"
    ROBUSTNESS_GRAPH = "robustness_graph"
    ROBUSTNESS_SPECIFICATION = "robustness_specification"
    INTEGRATED_EVIDENCE_ASSESSMENT = "integrated_evidence_assessment"


class EvidenceMethodId(str, Enum):
    """Registered Stage 11 refutation, sensitivity, and robustness methods."""

    RANDOM_COMMON_CAUSE_REFUTATION = "random_common_cause_refutation"
    PLACEBO_TREATMENT_REFUTATION = "placebo_treatment_refutation"
    PLACEBO_OUTCOME_NEGATIVE_CONTROL = "placebo_outcome_negative_control"
    SUBSAMPLE_STABILITY_REFUTATION = "subsample_stability_refutation"
    BOOTSTRAP_STABILITY_REFUTATION = "bootstrap_stability_refutation"
    PARTIAL_R2_OVB_SENSITIVITY = "partial_r2_ovb_sensitivity"
    E_VALUE_SENSITIVITY = "e_value_sensitivity"
    ROSENBAUM_BOUNDS_SENSITIVITY = "rosenbaum_bounds_sensitivity"
    ALTERNATIVE_ADJUSTMENT_SET_ROBUSTNESS = "alternative_adjustment_set_robustness"
    ESTIMATOR_ROBUSTNESS_COMPARISON = "estimator_robustness_comparison"
    GRAPH_CPDAG_ORIENTATION_ROBUSTNESS = "graph_cpdag_orientation_robustness"
    SPECIFICATION_DATA_ROBUSTNESS = "specification_data_robustness"


class EValueEffectMeasure(str, Enum):
    """Eligible effect measures for VanderWeele-Ding E-value calculation (Section 7)."""

    RISK_RATIO = "risk_ratio"
    ODDS_RATIO_RARE_OUTCOME = "odds_ratio_rare_outcome"
    ODDS_RATIO_COMMON_OUTCOME_SQRT = "odds_ratio_common_outcome_sqrt"
    RISK_DIFFERENCE_WITH_BASELINE_RISK = "risk_difference_with_baseline_risk"


class EvidenceMethodDescriptor(BaseModel):
    """Documentation of a registered Stage 11 refutation, sensitivity, or robustness method."""

    model_config = ConfigDict(extra="forbid")

    method_id: EvidenceMethodId
    display_name: str
    category: Literal["refutation", "sensitivity", "robustness"]
    assumptions: list[str]
    limitations: list[str]
    outputs_summary: list[str]
    library_stack: list[str] = Field(default_factory=list)


class EvidenceValidationRequest(BaseModel):
    """Pre-check eligibility validation for any Stage 11 endpoint."""

    model_config = ConfigDict(extra="forbid")

    evaluation_type: EvidenceEvaluationType
    estimation_id: str | None = None
    estimation_ids: list[str] | None = None
    identification_id: str | None = None
    graph_id: str | None = None
    reliability_id: str | None = None
    placebo_outcome_column: str | None = None
    negative_control_role_confirmed: bool = False


class EvidenceValidationReport(BaseModel):
    """Structured Stage 11 pre-execution validation report."""

    model_config = ConfigDict(extra="forbid")

    valid: bool
    eligible: bool
    refusal_reason: str | None = None
    evaluation_type: EvidenceEvaluationType
    errors: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)


class RandomCommonCauseRequest(BaseModel):
    """Refutation Test A: introduce reproducible random covariate and evaluate estimate stability."""

    model_config = ConfigDict(extra="forbid")

    estimation_id: str = Field(..., min_length=1)
    n_simulations: int = Field(default=5, ge=1, le=25)
    relative_tolerance: float = Field(default=0.10, gt=0.0, le=1.0)
    absolute_tolerance: float = Field(default=0.05, gt=0.0)
    random_seed: int = Field(default=42, ge=0)


class PlaceboTreatmentRequest(BaseModel):
    """Refutation Test B: replace treatment with a valid type-preserving placebo treatment."""

    model_config = ConfigDict(extra="forbid")

    estimation_id: str = Field(..., min_length=1)
    placebo_method: Literal["permutation", "independent_draw"] = Field(default="permutation")
    n_simulations: int = Field(default=10, ge=3, le=50)
    null_tolerance: float = Field(
        default=0.15,
        gt=0.0,
        description="Maximum tolerable ratio |mean_placebo_ate| / max(|original_ate|, 1e-6) before flagging suspicious bias.",
    )
    alpha: float = Field(default=0.05, gt=0.001, lt=0.5)
    random_seed: int = Field(default=42, ge=0)


class PlaceboOutcomeRequest(BaseModel):
    """Refutation Test C: negative-control outcome test requiring explicit scientific role validation."""

    model_config = ConfigDict(extra="forbid")

    estimation_id: str = Field(..., min_length=1)
    placebo_outcome_column: str = Field(..., min_length=1)
    negative_control_role_confirmed: bool = Field(
        default=False,
        description="Must be explicitly True confirming researcher validated this column as a negative-control outcome.",
    )
    scientific_rationale: str = Field(
        default="",
        description="Required justification explaining why this outcome should not respond to treatment.",
    )
    alpha: float = Field(default=0.05, gt=0.001, lt=0.5)
    random_seed: int = Field(default=42, ge=0)


class SubsampleStabilityRequest(BaseModel):
    """Refutation Test D: repeat estimation across reproducible subsamples."""

    model_config = ConfigDict(extra="forbid")

    estimation_id: str = Field(..., min_length=1)
    subsample_fraction: float = Field(default=0.80, ge=0.40, le=0.95)
    n_subsamples: int = Field(default=10, ge=3, le=40)
    random_seed: int = Field(default=42, ge=0)


class BootstrapStabilityRequest(BaseModel):
    """Refutation Test E: reproducible nonparametric bootstrap effect stability."""

    model_config = ConfigDict(extra="forbid")

    estimation_id: str = Field(..., min_length=1)
    n_bootstrap: int = Field(default=25, ge=5, le=150)
    confidence_level: float = Field(default=0.95, gt=0.5, lt=0.999)
    random_seed: int = Field(default=42, ge=0)


class UnmeasuredConfoundingRequest(BaseModel):
    """Cinelli-Hazlett partial R^2 omitted-variable sensitivity, robustness value, and tipping point."""

    model_config = ConfigDict(extra="forbid")

    estimation_id: str = Field(..., min_length=1)
    practical_effect_threshold: float = Field(
        default=0.0,
        ge=0.0,
        description="Optional practical-importance threshold |effect| <= threshold (default 0.0 tests zero-crossing).",
    )
    hypothetical_r2_t_grid: list[float] = Field(
        default_factory=lambda: [0.01, 0.05, 0.10, 0.20, 0.30, 0.50]
    )
    hypothetical_r2_y_grid: list[float] = Field(
        default_factory=lambda: [0.01, 0.05, 0.10, 0.20, 0.30, 0.50]
    )
    alpha: float = Field(default=0.05, gt=0.001, lt=0.5)


class EValueRequest(BaseModel):
    """VanderWeele-Ding E-value sensitivity calculation for eligible effect measures only."""

    model_config = ConfigDict(extra="forbid")

    effect_measure: EValueEffectMeasure
    point_estimate: float = Field(..., description="Observed point estimate (RR > 0, OR > 0, or RD in (-1, 1)).")
    ci_lower: float | None = Field(default=None)
    ci_upper: float | None = Field(default=None)
    baseline_risk: float | None = Field(
        default=None,
        gt=0.0,
        lt=1.0,
        description="Required ONLY for risk_difference_with_baseline_risk to compute RR = (p0 + RD) / p0.",
    )
    estimation_id: str | None = Field(default=None, description="Optional Stage 7 estimation ID for provenance linking.")
    notes: str = Field(default="")


class RosenbaumBoundsRequest(BaseModel):
    """Rosenbaum hidden-bias sensitivity bounds strictly for valid matched-pair observational designs."""

    model_config = ConfigDict(extra="forbid")

    treated_outcomes: list[float] = Field(..., min_length=6)
    control_outcomes: list[float] = Field(..., min_length=6)
    gamma_grid: list[float] = Field(
        default_factory=lambda: [1.0, 1.1, 1.25, 1.5, 2.0, 2.5, 3.0, 4.0]
    )
    alternative: Literal["greater", "less", "two_sided"] = Field(default="greater")
    alpha: float = Field(default=0.05, gt=0.001, lt=0.5)
    matching_design_description: str = Field(
        default="1:1 matched observational pairs",
        min_length=3,
    )
    estimation_id: str | None = Field(default=None)

    @model_validator(mode="after")
    def validate_matched_pairs(self) -> RosenbaumBoundsRequest:
        if len(self.treated_outcomes) != len(self.control_outcomes):
            raise ValueError("treated_outcomes and control_outcomes must have equal length (valid 1:1 matched pairs).")
        if any(g < 1.0 for g in self.gamma_grid):
            raise ValueError("All Rosenbaum sensitivity parameter Gamma values must be >= 1.0.")
        return self


class AlternativeAdjustmentRequest(BaseModel):
    """Re-estimate causal effect across multiple Stage 6 valid adjustment sets."""

    model_config = ConfigDict(extra="forbid")

    estimation_id: str = Field(..., min_length=1)
    max_sets: int = Field(default=6, ge=1, le=12)
    candidate_adjustment_sets: list[list[str]] | None = Field(
        default=None,
        description="Optional explicit adjustment sets; every set is verified against Stage 6 valid sets (invalid sets refused).",
    )
    random_seed: int = Field(default=42, ge=0)


class EstimatorRobustnessRequest(BaseModel):
    """Compare multiple persisted Stage 7 estimation artifacts without silently substituting failed runs."""

    model_config = ConfigDict(extra="forbid")

    estimation_ids: list[str] = Field(..., min_length=2)
    practical_difference_threshold: float = Field(default=0.25, gt=0.0)


class GraphRobustnessRequest(BaseModel):
    """Evaluate adjustment-set & effect sensitivity across admissible DAG extensions of a candidate graph/CPDAG."""

    model_config = ConfigDict(extra="forbid")

    graph_id: str = Field(..., min_length=1)
    dataset_id: str = Field(..., min_length=1)
    dataset_version: str = Field(default="raw")
    treatment: str = Field(..., min_length=1)
    outcome: str = Field(..., min_length=1)
    max_orientations: int = Field(default=16, ge=1, le=64)
    reestimate_effects: bool = Field(default=True)
    random_seed: int = Field(default=42, ge=0)


class SpecificationRobustnessRequest(BaseModel):
    """Evaluate causal effect sensitivity across justified alternative specifications."""

    model_config = ConfigDict(extra="forbid")

    estimation_id: str = Field(..., min_length=1)
    include_alternative_outcome_model: bool = Field(default=True)
    include_trimming_sensitivity: bool = Field(default=True)
    trim_quantile: float = Field(default=0.02, ge=0.005, le=0.10)
    include_propensity_clip_sensitivity: bool = Field(default=True)
    include_subsample_sensitivity: bool = Field(default=True)
    random_seed: int = Field(default=42, ge=0)


class IntegratedEvidenceRequest(BaseModel):
    """Integrated Stage 11 Evidence & Robustness Assessment combining Stage 6/7/10 artifacts and selected checks."""

    model_config = ConfigDict(extra="forbid")

    estimation_id: str | None = None
    estimation_ids: list[str] | None = None
    identification_id: str | None = None
    graph_id: str | None = None
    reliability_id: str | None = None
    scm_id: str | None = None
    counterfactual_run_id: str | None = None
    run_random_common_cause: bool = Field(default=True)
    run_placebo_treatment: bool = Field(default=True)
    run_subsample_stability: bool = Field(default=True)
    run_unmeasured_confounding: bool = Field(default=True)
    run_adjustment_set_robustness: bool = Field(default=True)
    run_specification_robustness: bool = Field(default=True)
    practical_effect_threshold: float = Field(default=0.0, ge=0.0)
    random_seed: int = Field(default=42, ge=0)

    @model_validator(mode="after")
    def ensure_source_artifact(self) -> IntegratedEvidenceRequest:
        if not any(
            [
                self.estimation_id,
                self.estimation_ids,
                self.identification_id,
                self.graph_id,
                self.reliability_id,
            ]
        ):
            raise ValueError(
                "Integrated evidence assessment requires at least one source artifact "
                "(estimation_id, estimation_ids, identification_id, graph_id, or reliability_id)."
            )
        return self


class EvidenceFinding(BaseModel):
    """Individual Stage 11 finding for one evidence dimension (Section 13 — no hidden weights)."""

    model_config = ConfigDict(extra="forbid")

    dimension: str
    test_or_method: str
    input_artifact_references: list[str] = Field(default_factory=list)
    status: EvidenceStatus
    result: dict[str, Any] = Field(default_factory=dict)
    evidence: dict[str, Any] = Field(default_factory=dict)
    assumptions: list[str] = Field(default_factory=list)
    limitations: list[str] = Field(default_factory=list)
    severity: Literal["info", "warning", "critical"]
    interpretation: str
    recommended_additional_evidence: list[str] = Field(default_factory=list)


class EvidenceDiagnosticsReport(BaseModel):
    """Diagnostics summary for a Stage 11 evidence artifact."""

    model_config = ConfigDict(extra="forbid")

    dimensions_evaluated: list[str] = Field(default_factory=list)
    dimensions_missing: list[str] = Field(default_factory=list)
    failed_tests: list[str] = Field(default_factory=list)
    sign_flip_detected: bool = False
    stage10_reliability_warnings_propagated: list[str] = Field(default_factory=list)
    critical_count: int = 0
    warning_count: int = 0
    quality_notes: list[str] = Field(default_factory=list)


class EvidenceResultRecord(BaseModel):
    """Persisted, immutable Stage 11 Evidence & Robustness Check artifact."""

    model_config = ConfigDict(extra="forbid")

    evidence_id: str = Field(..., min_length=1)
    evaluation_type: EvidenceEvaluationType
    methods_used: list[EvidenceMethodId] = Field(default_factory=list)
    overall_status: EvidenceStatus
    assessment_rule: str

    # Source lineage identifiers
    dataset_ids: list[str] = Field(default_factory=list)
    graph_id: str | None = None
    identification_id: str | None = None
    estimation_ids: list[str] = Field(default_factory=list)
    reliability_id: str | None = None
    scm_id: str | None = None
    counterfactual_run_id: str | None = None

    epistemic_status: EpistemicStatus
    epistemic_disclaimer: str
    summary: str

    findings: list[EvidenceFinding] = Field(default_factory=list)
    refutation_results: dict[str, Any] | None = None
    sensitivity_results: dict[str, Any] | None = None
    e_value_results: dict[str, Any] | None = None
    rosenbaum_results: dict[str, Any] | None = None
    adjustment_set_robustness: dict[str, Any] | None = None
    estimator_robustness: dict[str, Any] | None = None
    graph_robustness: dict[str, Any] | None = None
    specification_robustness: dict[str, Any] | None = None
    stage10_reliability_context: dict[str, Any] | None = None

    tested_assumptions: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    limitations: list[str] = Field(default_factory=list)
    diagnostics: EvidenceDiagnosticsReport = Field(default_factory=EvidenceDiagnosticsReport)
    configuration: dict[str, Any] = Field(default_factory=dict)
    provenance: dict[str, Any] = Field(default_factory=dict)

    random_seed: int | None = None
    library_versions: dict[str, str] = Field(default_factory=dict)
    cif_phase: str = "Phase 9 - Evidence & Robustness Check"
    cif_stage: int = 11
    execution_duration_ms: float
    evaluated_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    storage_path: str = ""


class EvidenceSummary(BaseModel):
    """Lightweight summary row for listing stored Stage 11 evidence evaluations."""

    model_config = ConfigDict(extra="forbid")

    evidence_id: str
    evaluation_type: EvidenceEvaluationType
    overall_status: EvidenceStatus
    epistemic_status: EpistemicStatus
    source_artifact_id: str | None = None
    failed_test_count: int = 0
    warning_count: int = 0
    summary: str
    evaluated_at: datetime
