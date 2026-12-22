"""Phase 10 Pydantic v2 schemas for Stage 14: Explainable Decision Recommendations.

Strictly enforces that NO recommendation may be generated unless Stage 13 Abstention
explicitly permits it (`recommendation_permitted` or `recommendation_permitted_with_caveats`).
"""

from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from cif.schemas.common import DomainType, EpistemicStatus


class RecommendationStatus(str, Enum):
    """Lifecycle status of an immutable Stage 14 recommendation (outdated status tracked via Stage 15 overlay)."""

    RECOMMENDED = "recommended"
    RECOMMENDED_WITH_CAVEATS = "recommended_with_caveats"
    OUTDATED_PENDING_REASSESSMENT = "outdated_pending_reassessment"


class RankedAlternativeEntry(BaseModel):
    """Explicit classification of each evaluated alternative (preferred, second-best, baseline, dominated, infeasible)."""

    model_config = ConfigDict(extra="forbid")

    option_id: str
    name: str
    classification: Literal["preferred", "second_best", "baseline", "feasible_alternative", "dominated", "infeasible"]
    rank: int | None = None
    estimated_effect: float | None = None
    expected_utility: float | None = None
    total_cost: float | None = None
    rationale: str


class EvidenceLinkEntry(BaseModel):
    """Traceable link connecting a recommendation claim to an exact upstream Stage 4-13 artifact."""

    model_config = ConfigDict(extra="forbid")

    stage_number: int
    stage_name: str
    artifact_id: str
    evidence_category: Literal[
        "predictive_associational",
        "causal_graph_structural",
        "causal_identification",
        "causal_effect_estimation",
        "counterfactual_intervention",
        "explainability",
        "reliability_uncertainty",
        "evidence_robustness",
        "decision_utility",
        "abstention_gate",
    ]
    summary_contribution: str


class RecommendationExplanation(BaseModel):
    """Structured 10-point human-readable and scientifically precise explanation (Section 7.2)."""

    model_config = ConfigDict(extra="forbid")

    what_is_recommended: str
    alternatives_evaluated: str
    why_selected_ranked_highest: str
    supporting_causal_findings: str
    affecting_uncertainty_estimates: str
    supporting_or_weakening_robustness: str
    constraints_affecting_result: str
    tradeoffs_considered: str
    unverified_assumptions: list[str] = Field(default_factory=list)
    what_would_change_recommendation: list[str] = Field(default_factory=list)

    # Strict epistemic separation (Section 7.2)
    epistemic_separation: dict[str, str] = Field(default_factory=dict)
    evidence_links: list[EvidenceLinkEntry] = Field(default_factory=list)
    audience_summaries: dict[str, str] = Field(
        default_factory=dict,
        description="Structured summaries tailored for researchers, domain experts, and decision-makers.",
    )
    non_advisory_disclaimer: str = Field(
        default=(
            "This CIF output is a decision-support research analysis conditioned on declared causal "
            "assumptions and stakeholder utility inputs. It is NOT automated professional, medical, "
            "legal, or financial advice and requires qualified human review prior to any action."
        )
    )


class RecommendationGenerateRequest(BaseModel):
    """Request to generate a Stage 14 Explainable Decision Recommendation (strictly gated by Stage 13)."""

    model_config = ConfigDict(extra="forbid")

    decision_id: str = Field(..., min_length=1)
    abstention_id: str = Field(..., min_length=1)
    explainability_id: str | None = Field(default=None)
    notes: str = Field(default="")


class RecommendationValidateRequest(BaseModel):
    """Pre-generation validation request checking whether Stage 12 & Stage 13 artifacts permit recommendation."""

    model_config = ConfigDict(extra="forbid")

    decision_id: str = Field(..., min_length=1)
    abstention_id: str = Field(..., min_length=1)


class RecommendationValidationReport(BaseModel):
    """Structured Stage 14 pre-generation eligibility check."""

    model_config = ConfigDict(extra="forbid")

    valid: bool
    permitted: bool
    abstention_status: str | None = None
    blocking_reasons: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)


class RecommendationResultRecord(BaseModel):
    """Persisted, immutable Stage 14 Explainable Decision Recommendation artifact."""

    model_config = ConfigDict(extra="forbid")

    recommendation_id: str = Field(..., min_length=1)
    decision_id: str
    decision_problem_id: str
    abstention_id: str
    domain_type: DomainType
    status: RecommendationStatus
    epistemic_status: EpistemicStatus

    selected_option_id: str
    selected_option_name: str
    selected_intervention_variable: str | None = None
    selected_intervention_value: float | str | None = None
    is_baseline_selected: bool = False

    expected_outcome: float | None = None
    baseline_outcome: float | None = None
    estimated_causal_effect: float | None = None
    effect_ci: list[float] | None = None
    expected_utility: float | None = None
    cost_benefit_summary: dict[str, Any] = Field(default_factory=dict)
    uncertainty_summary: dict[str, Any] = Field(default_factory=dict)
    risk_assessment: dict[str, Any] = Field(default_factory=dict)
    evidence_quality_summary: dict[str, Any] = Field(default_factory=dict)

    alternatives: list[RankedAlternativeEntry] = Field(default_factory=list)
    tradeoffs: list[dict[str, Any]] = Field(default_factory=list)
    explanation: RecommendationExplanation

    assumptions: list[str] = Field(default_factory=list)
    applicability: str
    limitations: list[str] = Field(default_factory=list)
    caveats: list[str] = Field(default_factory=list)
    human_review_required: bool = True

    # Source artifact lineage
    source_artifact_references: dict[str, Any] = Field(default_factory=dict)
    provenance: dict[str, Any] = Field(default_factory=dict)
    library_versions: dict[str, str] = Field(default_factory=dict)
    cif_phase: str = "Phase 10 - Decision, Abstention, Recommendations & Monitoring"
    cif_stage: int = 14
    execution_duration_ms: float
    generated_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    storage_path: str = ""


class RecommendationSummary(BaseModel):
    """Lightweight summary row for listing stored Stage 14 recommendations."""

    model_config = ConfigDict(extra="forbid")

    recommendation_id: str
    decision_id: str
    abstention_id: str
    domain_type: DomainType
    status: RecommendationStatus
    selected_option_name: str
    estimated_causal_effect: float | None = None
    expected_utility: float | None = None
    is_outdated: bool = False
    generated_at: datetime
