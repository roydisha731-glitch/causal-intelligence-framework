"""Phase 10 Pydantic v2 schemas for Stage 13: Abstain / Request More Evidence.

Mandatory safety layer enforcing deterministic, auditable abstention gates across:
- Causal identification sufficiency (Stages 4-6)
- Reliability, overlap, ESS, distribution shift, and SCM validity (Stages 7-10)
- Evidence and robustness refutation/sensitivity findings (Stage 11)
- Decision feasibility, harm, uncertainty, and completeness (Stage 12)
"""

from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from cif.schemas.common import EpistemicStatus


class AbstentionStatus(str, Enum):
    """All 8 required Stage 13 abstention and recommendation-permission statuses."""

    RECOMMENDATION_PERMITTED = "recommendation_permitted"
    RECOMMENDATION_PERMITTED_WITH_CAVEATS = "recommendation_permitted_with_caveats"
    ABSTAIN_INSUFFICIENT_IDENTIFICATION = "abstain_insufficient_identification"
    ABSTAIN_RELIABILITY_FAILURE = "abstain_reliability_failure"
    ABSTAIN_EVIDENCE_FAILURE = "abstain_evidence_failure"
    ABSTAIN_UNSAFE_DECISION = "abstain_unsafe_decision"
    ABSTAIN_MISSING_INFORMATION = "abstain_missing_information"
    ABSTAIN_INFEASIBLE_CONSTRAINTS = "abstain_infeasible_constraints"


class GateCategory(str, Enum):
    """Canonical safety gate domains."""

    IDENTIFICATION = "identification"
    RELIABILITY = "reliability"
    EVIDENCE = "evidence"
    DECISION = "decision"


class DecisionGateDescriptor(BaseModel):
    """Metadata describing a configurable Stage 13 abstention gate."""

    model_config = ConfigDict(extra="forbid")

    gate_id: str
    category: GateCategory
    display_name: str
    trigger_condition: str
    default_threshold: str
    blocks_by_default: bool
    target_cif_stage: int


class DecisionGateEvaluation(BaseModel):
    """Auditable evaluation record for a single Stage 13 safety gate."""

    model_config = ConfigDict(extra="forbid")

    gate_id: str
    gate_category: GateCategory
    trigger_condition: str
    threshold: str
    observed_value: str
    severity: Literal["info", "warning", "critical"]
    evaluation_status: Literal["passed", "warning", "failed", "not_evaluable"]
    blocks_recommendation: bool
    explanation: str
    provenance: list[str] = Field(default_factory=list)


class EvidenceRequestItem(BaseModel):
    """Structured actionable request generated whenever CIF abstains or flags gaps."""

    model_config = ConfigDict(extra="forbid")

    request_id: str
    missing_evidence: str
    why_it_matters: str
    affected_gate_or_assumption: str
    required_data_or_validation: str
    target_cif_stage: int
    could_change_decision: bool
    non_guarantee_note: str = Field(
        default=(
            "Additional observational data may reduce statistical uncertainty or improve overlap, "
            "but does NOT guarantee that an unidentifiable causal question will become identifiable."
        )
    )
    priority: Literal["high", "medium", "low"]


class AbstentionThresholdsConfig(BaseModel):
    """Explicit configurable thresholds for Stage 13 safety gates."""

    model_config = ConfigDict(extra="forbid")

    require_identification_artifact: bool = Field(default=True)
    require_reliability_artifact: bool = Field(default=False)
    require_evidence_artifact: bool = Field(default=False)
    block_on_sensitive_evidence: bool = Field(default=False)
    block_on_missing_costs: bool = Field(default=False)
    max_acceptable_harm: float | None = Field(default=None, ge=0.0)
    max_uncertainty_to_effect_ratio: float | None = Field(
        default=None,
        gt=0.0,
        description="Optional cap on SE / max(|effect|, 1e-6) to guard against excessive decision uncertainty.",
    )
    block_on_population_mismatch: bool = Field(default=True)
    block_on_extrapolation: bool = Field(default=False)


class AbstentionEvaluationRequest(BaseModel):
    """Request to evaluate all Stage 13 safety gates for a Stage 12 decision or upstream artifacts."""

    model_config = ConfigDict(extra="forbid")

    decision_id: str | None = Field(default=None)
    identification_id: str | None = Field(default=None)
    estimation_ids: list[str] = Field(default_factory=list)
    reliability_id: str | None = Field(default=None)
    evidence_id: str | None = Field(default=None)
    thresholds: AbstentionThresholdsConfig = Field(default_factory=AbstentionThresholdsConfig)
    notes: str = Field(default="")


class AbstentionDiagnosticsReport(BaseModel):
    """Diagnostics summary for a Stage 13 abstention evaluation."""

    model_config = ConfigDict(extra="forbid")

    gates_evaluated_count: int = 0
    blocking_gates_count: int = 0
    warning_gates_count: int = 0
    passed_gates_count: int = 0
    missing_upstream_artifacts: list[str] = Field(default_factory=list)
    quality_notes: list[str] = Field(default_factory=list)


class AbstentionResultRecord(BaseModel):
    """Persisted, immutable Stage 13 Abstain / Request More Evidence artifact."""

    model_config = ConfigDict(extra="forbid")

    abstention_id: str = Field(..., min_length=1)
    status: AbstentionStatus
    recommendation_permitted: bool
    precedence_rule: str
    epistemic_status: EpistemicStatus
    summary: str
    baseline_vs_abstention_note: str = Field(
        default=(
            "Abstention is a safety refusal to recommend due to inadequate evidence or infeasible/unsafe "
            "conditions; it is strictly distinct from recommending a baseline/no-intervention option."
        )
    )

    # Source artifact lineage
    decision_id: str | None = None
    identification_id: str | None = None
    estimation_ids: list[str] = Field(default_factory=list)
    reliability_id: str | None = None
    evidence_id: str | None = None

    gate_evaluations: list[DecisionGateEvaluation] = Field(default_factory=list)
    blocking_reasons: list[str] = Field(default_factory=list)
    caveats: list[str] = Field(default_factory=list)
    evidence_requests: list[EvidenceRequestItem] = Field(default_factory=list)

    diagnostics: AbstentionDiagnosticsReport = Field(default_factory=AbstentionDiagnosticsReport)
    thresholds_used: dict[str, Any] = Field(default_factory=dict)
    provenance: dict[str, Any] = Field(default_factory=dict)
    library_versions: dict[str, str] = Field(default_factory=dict)
    cif_phase: str = "Phase 10 - Decision, Abstention, Recommendations & Monitoring"
    cif_stage: int = 13
    execution_duration_ms: float
    evaluated_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    storage_path: str = ""


class AbstentionSummary(BaseModel):
    """Lightweight summary row for listing stored Stage 13 abstention evaluations."""

    model_config = ConfigDict(extra="forbid")

    abstention_id: str
    decision_id: str | None = None
    status: AbstentionStatus
    recommendation_permitted: bool
    blocking_gates_count: int
    evidence_requests_count: int
    summary: str
    evaluated_at: datetime
