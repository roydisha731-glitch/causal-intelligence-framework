"""Phase 10 Pydantic v2 schemas for Stage 12: Decision Intelligence Engine.

Enforces strict scientific and decision-theoretic separation between:
- Causal effect estimates (from Stages 6-8) and subjective stakeholder utility scores
- Measured costs, user-supplied cost estimates, and hypothetical assumptions (never invented)
- Constrained decision optimization with explicit infeasibility reporting
- Multi-criteria decision analysis (MCDA) with transparent criterion contributions and weight sensitivity
"""

from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from cif.schemas.common import DomainType, EpistemicStatus


class DecisionMethodId(str, Enum):
    """Registered Stage 12 decision evaluation and constrained optimization methods."""

    LINEAR_UTILITY = "linear_utility"
    WEIGHTED_UTILITY = "weighted_utility"
    COST_BENEFIT_ANALYSIS = "cost_benefit_analysis"
    MCDA_WEIGHTED_SUM = "mcda_weighted_sum"
    CONSTRAINED_UTILITY_OPTIMIZATION = "constrained_utility_optimization"
    CONSTRAINED_COST_MINIMIZATION = "constrained_cost_minimization"
    CONSTRAINED_BENEFIT_MAXIMIZATION = "constrained_benefit_maximization"


class OutcomeDirection(str, Enum):
    """Desired direction of change for the target outcome."""

    MAXIMIZE = "maximize"
    MINIMIZE = "minimize"


class CostSourceType(str, Enum):
    """Explicit provenance tag distinguishing measured costs from estimates or assumptions."""

    MEASURED = "measured"
    USER_SUPPLIED_ESTIMATE = "user_supplied_estimate"
    HYPOTHETICAL_ASSUMPTION = "hypothetical_assumption"
    UNAVAILABLE = "unavailable"


class OptimizationObjective(str, Enum):
    """Supported mathematically specified constrained selection objectives (no RL)."""

    MAXIMIZE_EXPECTED_UTILITY = "maximize_expected_utility"
    MINIMIZE_EXPECTED_COST_UNDER_BENEFIT_CONSTRAINT = "minimize_expected_cost_under_benefit_constraint"
    MAXIMIZE_BENEFIT_UNDER_BUDGET_CONSTRAINT = "maximize_benefit_under_budget_constraint"
    MAXIMIZE_MCDA_SCORE = "maximize_mcda_score"


class DecisionMethodDescriptor(BaseModel):
    """Documentation of a Stage 12 decision analysis or optimization method."""

    model_config = ConfigDict(extra="forbid")

    method_id: DecisionMethodId
    display_name: str
    category: Literal["utility", "cost_benefit", "mcda", "optimization"]
    assumptions: list[str]
    limitations: list[str]
    required_inputs: list[str]
    outputs_summary: list[str]


class InterventionOptionSpec(BaseModel):
    """Specification of a single candidate decision alternative (including baseline / no-intervention)."""

    model_config = ConfigDict(extra="forbid")

    option_id: str = Field(..., min_length=1)
    name: str = Field(..., min_length=1)
    description: str = Field(default="")
    is_baseline: bool = Field(
        default=False,
        description="True when representing baseline / status-quo / no-intervention (distinct from abstention).",
    )
    intervention_variable: str | None = Field(default=None)
    intervention_value: float | str | None = Field(default=None)

    # Upstream causal artifact linkages (Stages 7-8)
    estimation_id: str | None = Field(default=None)
    counterfactual_run_id: str | None = Field(default=None)
    estimand_preference: Literal["ate", "att", "intervention_outcome"] = Field(default="ate")

    # Optional explicit effect/outcome overrides ONLY when marked as external/baseline context
    baseline_outcome_reference: float | None = Field(default=None)
    direct_cost: float | None = Field(default=None, ge=0.0)
    indirect_cost: float | None = Field(default=None, ge=0.0)
    cost_source: CostSourceType = Field(default=CostSourceType.UNAVAILABLE)
    cost_units: str = Field(default="unspecified")

    expected_harm: float | None = Field(default=None, ge=0.0)
    harm_source: CostSourceType = Field(default=CostSourceType.UNAVAILABLE)
    budget_required: float | None = Field(default=None, ge=0.0)
    capacity_required: float | None = Field(default=None, ge=0.0)

    # Optional explicit MCDA criteria ratings in [0, 1] (never invented silently)
    safety_score: float | None = Field(default=None, ge=0.0, le=1.0)
    feasibility_score: float | None = Field(default=None, ge=0.0, le=1.0)
    equity_score: float | None = Field(default=None, ge=0.0, le=1.0)
    operational_complexity_score: float | None = Field(
        default=None,
        ge=0.0,
        le=1.0,
        description="Higher values indicate higher operational complexity (undesirable).",
    )

    population_matches_source_study: bool = Field(
        default=True,
        description="False flags population transportability / applicability gap.",
    )
    population_applicability_note: str = Field(default="")


class UtilitySpec(BaseModel):
    """Explicit stakeholder utility, cost-benefit, and MCDA specification (never silently fabricated)."""

    model_config = ConfigDict(extra="forbid")

    utility_type: Literal["linear", "weighted", "cost_benefit", "mcda"] = Field(default="weighted")
    benefit_weight: float = Field(default=1.0, ge=0.0)
    cost_weight: float = Field(default=0.0, ge=0.0)
    harm_weight: float = Field(default=0.0, ge=0.0)
    risk_aversion_penalty: float = Field(
        default=0.0,
        ge=0.0,
        description="Penalty multiplier applied to effect standard error (mean - lambda * SE).",
    )
    monetary_value_per_outcome_unit: float | None = Field(
        default=None,
        gt=0.0,
        description="Explicit conversion factor for Net Monetary Benefit; never invented if omitted.",
    )
    practical_effect_threshold: float = Field(default=0.0, ge=0.0)
    outcome_units: str = Field(default="outcome_units")
    cost_units: str = Field(default="currency_units")
    normalization_method: Literal["minmax", "none"] = Field(default="minmax")
    mcda_weights: dict[str, float] = Field(
        default_factory=dict,
        description=(
            "Explicit weights over MCDA criteria: expected_benefit, financial_cost, safety, "
            "feasibility, equity, operational_complexity, uncertainty."
        ),
    )
    weight_justification: str = Field(
        default="",
        description="Required justification explaining stakeholder preference weights.",
    )
    require_explicit_costs: bool = Field(
        default=False,
        description="If True, missing costs for non-baseline options trigger explicit missing-evidence failure.",
    )


class DecisionConstraintsSpec(BaseModel):
    """Operational, budget, capacity, harm, and safety constraints."""

    model_config = ConfigDict(extra="forbid")

    max_budget: float | None = Field(default=None, ge=0.0)
    max_capacity: float | None = Field(default=None, ge=0.0)
    max_acceptable_harm: float | None = Field(default=None, ge=0.0)
    min_practical_benefit: float | None = Field(default=None)
    min_feasibility_score: float | None = Field(default=None, ge=0.0, le=1.0)
    max_uncertainty_se: float | None = Field(default=None, gt=0.0)
    custom_prohibited_interventions: list[str] = Field(default_factory=list)


class DecisionProblemRequest(BaseModel):
    """Complete Stage 12 Decision Problem specification."""

    model_config = ConfigDict(extra="forbid")

    decision_problem_id: str | None = Field(default=None)
    name: str = Field(..., min_length=2)
    domain_type: DomainType = Field(default=DomainType.HEALTHCARE)
    target_population: str = Field(..., min_length=2)
    target_outcome: str = Field(..., min_length=1)
    outcome_type: Literal["numeric", "binary", "categorical"] = Field(default="numeric")
    desired_direction: OutcomeDirection = Field(default=OutcomeDirection.MAXIMIZE)
    decision_horizon: str = Field(default="unspecified")

    options: list[InterventionOptionSpec] = Field(..., min_length=2)
    utility: UtilitySpec = Field(default_factory=UtilitySpec)
    constraints: DecisionConstraintsSpec = Field(default_factory=DecisionConstraintsSpec)
    optimization_objective: OptimizationObjective = Field(
        default=OptimizationObjective.MAXIMIZE_EXPECTED_UTILITY
    )

    # Upstream artifact linkages (Stages 4-11)
    dataset_id: str | None = Field(default=None)
    graph_id: str | None = Field(default=None)
    scm_id: str | None = Field(default=None)
    identification_id: str | None = Field(default=None)
    estimation_ids: list[str] = Field(default_factory=list)
    counterfactual_run_ids: list[str] = Field(default_factory=list)
    explainability_id: str | None = Field(default=None)
    reliability_id: str | None = Field(default=None)
    evidence_id: str | None = Field(default=None)

    random_seed: int = Field(default=42, ge=0)
    notes: str = Field(default="")

    @model_validator(mode="after")
    def validate_unique_option_ids(self) -> DecisionProblemRequest:
        ids = [o.option_id for o in self.options]
        if len(ids) != len(set(ids)):
            raise ValueError("All decision option_id values must be unique.")
        return self


class DecisionValidationReport(BaseModel):
    """Structured Stage 12 pre-execution validation report."""

    model_config = ConfigDict(extra="forbid")

    valid: bool
    eligible: bool
    errors: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    missing_information: list[str] = Field(default_factory=list)
    domain_constraint_flags: list[str] = Field(default_factory=list)


class EvaluatedOptionResult(BaseModel):
    """Evaluated causal, cost-benefit, utility, MCDA, and constraint metrics for a single option."""

    model_config = ConfigDict(extra="forbid")

    option_id: str
    name: str
    is_baseline: bool
    intervention_variable: str | None = None
    intervention_value: float | str | None = None

    # Causal & outcome quantities (strictly separated from utility)
    expected_outcome: float | None = None
    baseline_outcome: float | None = None
    estimated_effect: float | None = None
    oriented_benefit: float | None = Field(
        default=None,
        description="Directional causal benefit (+ is favorable according to desired_direction).",
    )
    effect_estimand: str | None = None
    effect_standard_error: float | None = None
    effect_ci_lower: float | None = None
    effect_ci_upper: float | None = None

    # Cost & harm quantities (explicit provenance, never fabricated)
    direct_cost: float | None = None
    indirect_cost: float | None = None
    total_cost: float | None = None
    cost_source: CostSourceType = CostSourceType.UNAVAILABLE
    expected_harm: float | None = None
    harm_source: CostSourceType = CostSourceType.UNAVAILABLE
    net_benefit: float | None = None
    incremental_net_benefit: float | None = None
    net_benefit_ci_lower: float | None = None
    net_benefit_ci_upper: float | None = None
    cost_per_unit_improvement: float | None = None

    # Decision-theoretic utility & MCDA quantities
    expected_utility: float | None = None
    risk_adjusted_utility: float | None = None
    utility_ci_lower: float | None = None
    utility_ci_upper: float | None = None
    mcda_score: float | None = None
    mcda_criterion_contributions: dict[str, float] = Field(default_factory=dict)

    # Feasibility, dominance, support & applicability
    feasible: bool = True
    constraint_violations: list[str] = Field(default_factory=list)
    dominated_by: list[str] = Field(default_factory=list)
    population_applicable: bool = True
    extrapolation_detected: bool = False
    support_warnings: list[str] = Field(default_factory=list)
    source_artifact_ids: list[str] = Field(default_factory=list)
    assumptions: list[str] = Field(default_factory=list)
    rank: int | None = None


class WeightSensitivityEntry(BaseModel):
    """Single perturbation scenario testing ranking stability under explicit MCDA/utility weight changes."""

    model_config = ConfigDict(extra="forbid")

    scenario_name: str
    perturbed_weights: dict[str, float]
    top_option_id: str | None
    ranking_order: list[str]
    rank_changed_from_baseline: bool


class OptimizationSummary(BaseModel):
    """Constrained selection optimization output with explicit infeasibility reporting."""

    model_config = ConfigDict(extra="forbid")

    objective: OptimizationObjective
    feasible: bool
    selected_option_id: str | None = None
    selected_option_name: str | None = None
    objective_value: float | None = None
    feasible_option_ids: list[str] = Field(default_factory=list)
    infeasible_option_ids: list[str] = Field(default_factory=list)
    active_constraints: list[str] = Field(default_factory=list)
    infeasibility_reason: str | None = None
    solver_method: str = "exact_discrete_constrained_enumeration"


class DecisionDiagnosticsReport(BaseModel):
    """Diagnostics for a Stage 12 decision evaluation artifact."""

    model_config = ConfigDict(extra="forbid")

    feasible_options_count: int = 0
    infeasible_options_count: int = 0
    missing_cost_options: list[str] = Field(default_factory=list)
    missing_causal_evidence_options: list[str] = Field(default_factory=list)
    extrapolation_flagged_options: list[str] = Field(default_factory=list)
    population_mismatch_options: list[str] = Field(default_factory=list)
    ranking_sensitive_to_weights: bool = False
    upstream_warnings_propagated: list[str] = Field(default_factory=list)
    quality_notes: list[str] = Field(default_factory=list)


class DecisionResultRecord(BaseModel):
    """Persisted, immutable Stage 12 Decision Intelligence artifact."""

    model_config = ConfigDict(extra="forbid")

    decision_id: str = Field(..., min_length=1)
    decision_problem_id: str = Field(..., min_length=1)
    name: str
    domain_type: DomainType
    target_population: str
    target_outcome: str
    desired_direction: OutcomeDirection
    decision_horizon: str

    methods_used: list[DecisionMethodId] = Field(default_factory=list)
    epistemic_status: EpistemicStatus
    epistemic_disclaimer: str
    summary: str

    evaluated_options: list[EvaluatedOptionResult] = Field(default_factory=list)
    preferred_option_id: str | None = None
    second_best_option_id: str | None = None
    baseline_option_id: str | None = None

    utility_documentation: dict[str, Any] = Field(default_factory=dict)
    cost_benefit_summary: dict[str, Any] = Field(default_factory=dict)
    mcda_summary: dict[str, Any] = Field(default_factory=dict)
    weight_sensitivity: list[WeightSensitivityEntry] = Field(default_factory=list)
    optimization: OptimizationSummary
    risk_summary: dict[str, Any] = Field(default_factory=dict)

    # Upstream artifact references preserved unchanged
    dataset_id: str | None = None
    graph_id: str | None = None
    scm_id: str | None = None
    identification_id: str | None = None
    estimation_ids: list[str] = Field(default_factory=list)
    counterfactual_run_ids: list[str] = Field(default_factory=list)
    explainability_id: str | None = None
    reliability_id: str | None = None
    evidence_id: str | None = None

    assumptions: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    limitations: list[str] = Field(default_factory=list)
    diagnostics: DecisionDiagnosticsReport = Field(default_factory=DecisionDiagnosticsReport)
    configuration: dict[str, Any] = Field(default_factory=dict)
    provenance: dict[str, Any] = Field(default_factory=dict)

    random_seed: int = 42
    library_versions: dict[str, str] = Field(default_factory=dict)
    cif_phase: str = "Phase 10 - Decision, Abstention, Recommendations & Monitoring"
    cif_stage: int = 12
    execution_duration_ms: float
    evaluated_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    storage_path: str = ""


class DecisionSummary(BaseModel):
    """Lightweight summary row for listing stored Stage 12 decision evaluations."""

    model_config = ConfigDict(extra="forbid")

    decision_id: str
    decision_problem_id: str
    name: str
    domain_type: DomainType
    target_outcome: str
    preferred_option_id: str | None = None
    feasible: bool
    options_count: int
    warning_count: int
    summary: str
    evaluated_at: datetime
