"""Phase 10 Pydantic v2 schemas for Stage 15: Human Feedback and Monitoring.

Preserves:
- Immutable original recommendations (feedback never mutates Stage 14 artifacts)
- Strict separation between acceptance and implementation, and between observed change and causal effect
- Stage 10 distribution-shift integration (zero metric duplication)
- Controlled Stage 15 -> Stage 2 feedback loop triggers (never silently alters raw data or causal assumptions)
"""

from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field


class HumanDecisionAction(str, Enum):
    """Human reviewer disposition toward a Stage 14 recommendation."""

    ACCEPTED = "accepted"
    REJECTED = "rejected"
    MODIFIED = "modified"
    NOT_APPLICABLE = "not_applicable"


class ImplementationStatusFlag(str, Enum):
    """Explicit operational implementation tracking (never assumed from acceptance)."""

    NOT_IMPLEMENTED = "not_implemented"
    IN_PROGRESS = "in_progress"
    IMPLEMENTED = "implemented"
    UNKNOWN = "unknown"


class FeedbackCategory(str, Enum):
    """Structured category of reviewer feedback."""

    DOMAIN_JUDGMENT = "domain_judgment"
    OPERATIONAL_CONSTRAINT = "operational_constraint"
    EVIDENCE_CONCERN = "evidence_concern"
    COST_OR_FEASIBILITY = "cost_or_feasibility"
    EQUITY_OR_SAFETY = "equity_or_safety"
    DATA_QUALITY_ISSUE = "data_quality_issue"
    OTHER = "other"


class HumanFeedbackRequest(BaseModel):
    """Submit human review feedback on an existing Stage 14 recommendation (preserves original unchanged)."""

    model_config = ConfigDict(extra="forbid")

    recommendation_id: str = Field(..., min_length=1)
    reviewer_id: str = Field(
        default="anonymous_reviewer",
        min_length=1,
        description="User-supplied reviewer identifier (CIF does not implement external OAuth/RBAC).",
    )
    human_decision: HumanDecisionAction
    modified_action: str | None = Field(
        default=None,
        description="Required when human_decision == 'modified'; describes the human-adjusted action.",
    )
    actual_decision_made: str = Field(default="")
    implementation_status: ImplementationStatusFlag = Field(default=ImplementationStatusFlag.UNKNOWN)
    feedback_category: FeedbackCategory = Field(default=FeedbackCategory.DOMAIN_JUDGMENT)
    written_rationale: str = Field(..., min_length=3)
    disagreement_reasons: list[str] = Field(default_factory=list)
    flags_data_quality_issue: bool = Field(default=False)


class HumanFeedbackRecord(BaseModel):
    """Persisted, immutable Stage 15 human feedback artifact."""

    model_config = ConfigDict(extra="forbid")

    feedback_id: str
    recommendation_id: str
    decision_id: str
    reviewer_id: str
    original_recommended_action: str
    original_recommendation_preserved: bool = True
    human_decision: HumanDecisionAction
    modified_action: str | None = None
    actual_decision_made: str
    implementation_status: ImplementationStatusFlag
    feedback_category: FeedbackCategory
    written_rationale: str
    disagreement_reasons: list[str] = Field(default_factory=list)
    flags_data_quality_issue: bool = False
    epistemic_note: str = Field(
        default=(
            "Human acceptance does NOT prove causal validity and does NOT imply implementation; "
            "human rejection does NOT automatically invalidate scientific evidence."
        )
    )
    provenance: dict[str, Any] = Field(default_factory=dict)
    recorded_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    storage_path: str = ""


class ObservedOutcomeRequest(BaseModel):
    """Record post-decision observed outcomes without conflating observed changes with causal effects."""

    model_config = ConfigDict(extra="forbid")

    recommendation_id: str = Field(..., min_length=1)
    observed_outcome_mean: float
    observed_sample_size: int = Field(..., ge=1)
    observed_outcome_std: float | None = Field(default=None, ge=0.0)
    implementation_rate: float | None = Field(default=None, ge=0.0, le=1.0)
    outcome_delay_days: float | None = Field(default=None, ge=0.0)
    evaluation_dataset_id: str | None = Field(default=None)
    missingness_rate: float | None = Field(default=None, ge=0.0, le=1.0)
    notes: str = Field(default="")


class ObservedOutcomeRecord(BaseModel):
    """Persisted, immutable Stage 15 post-decision outcome monitoring artifact."""

    model_config = ConfigDict(extra="forbid")

    outcome_record_id: str
    recommendation_id: str
    decision_id: str
    expected_outcome: float | None = None
    observed_outcome_mean: float
    outcome_deviation: float | None = None
    observed_sample_size: int
    observed_outcome_std: float | None = None
    implementation_rate: float | None = None
    outcome_delay_days: float | None = None
    evaluation_dataset_id: str | None = None
    missingness_rate: float | None = None
    notes: str = ""
    causal_monitoring_disclaimer: str = Field(
        default=(
            "Observed post-decision outcome deviations are monitoring signals only and MUST NOT "
            "be interpreted as causal effects without an appropriate causal identification design."
        )
    )
    recorded_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    storage_path: str = ""


class MonitoringRunRequest(BaseModel):
    """Run Stage 15 performance, outcome, and Stage 10 distribution-shift monitoring."""

    model_config = ConfigDict(extra="forbid")

    recommendation_id: str = Field(..., min_length=1)
    reference_dataset_id: str | None = Field(default=None)
    evaluation_dataset_id: str | None = Field(default=None)
    target_column: str | None = Field(default=None)
    model_id: str | None = Field(default=None)
    outcome_deviation_alert_threshold: float = Field(default=0.5, gt=0.0)
    missingness_alert_threshold: float = Field(default=0.10, gt=0.0, le=1.0)
    auto_create_reassessment_on_alert: bool = Field(default=True)


class MonitoringAlertRecord(BaseModel):
    """Structured Stage 15 alert (never automatically claims causal change or retrains models)."""

    model_config = ConfigDict(extra="forbid")

    alert_id: str
    recommendation_id: str
    decision_id: str
    alert_type: Literal[
        "outcome_deviation",
        "distribution_shift",
        "missingness_increase",
        "low_implementation_rate",
        "human_override_data_concern",
    ]
    severity: Literal["info", "warning", "critical"]
    observed_metric: str
    threshold: str
    message: str
    source_reliability_id: str | None = None
    recommended_upstream_stages: list[int] = Field(default_factory=list)
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))


class Stage2FeedbackSignal(BaseModel):
    """Explicit controlled trigger from Stage 15 back to Stage 2 (Data Quality and Preprocessing)."""

    model_config = ConfigDict(extra="forbid")

    signal_id: str
    source_stage: int = 15
    target_stage: int = 2
    trigger_reason: str
    affected_dataset_ids: list[str] = Field(default_factory=list)
    recommended_stage2_actions: list[str] = Field(default_factory=list)
    requires_human_approval: bool = True
    mutates_raw_data: bool = False
    emitted_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))


class ReassessmentRequest(BaseModel):
    """Create a formal Stage 15 reassessment event marking a prior recommendation potentially outdated."""

    model_config = ConfigDict(extra="forbid")

    recommendation_id: str = Field(..., min_length=1)
    trigger_reason: str = Field(..., min_length=3)
    alert_ids: list[str] = Field(default_factory=list)
    affected_assumptions: list[str] = Field(default_factory=list)
    required_upstream_stages: list[int] = Field(default_factory=lambda: [2, 6, 7, 10, 11, 12, 13, 14])
    emit_stage2_feedback: bool = Field(default=True)


class ReassessmentEventRecord(BaseModel):
    """Persisted, immutable Stage 15 reassessment event preserving prior recommendations unchanged."""

    model_config = ConfigDict(extra="forbid")

    reassessment_id: str
    recommendation_id: str
    decision_id: str
    trigger_reason: str
    alert_ids: list[str] = Field(default_factory=list)
    affected_assumptions: list[str] = Field(default_factory=list)
    required_upstream_stages: list[int] = Field(default_factory=list)
    previous_recommendation_marked_outdated: bool = True
    previous_recommendation_preserved_immutable: bool = True
    automatic_retraining_performed: bool = False
    stage2_feedback_signal: Stage2FeedbackSignal | None = None
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    storage_path: str = ""


class MonitoringRunResultRecord(BaseModel):
    """Persisted, immutable Stage 15 monitoring run artifact."""

    model_config = ConfigDict(extra="forbid")

    event_id: str
    event_type: Literal["monitoring_run", "human_feedback", "observed_outcome", "reassessment"]
    recommendation_id: str
    decision_id: str
    summary: str
    alerts_generated: list[MonitoringAlertRecord] = Field(default_factory=list)
    distribution_shift_reliability_id: str | None = None
    distribution_shift_summary: dict[str, Any] | None = None
    outcome_monitoring_summary: dict[str, Any] | None = None
    reassessment_event: ReassessmentEventRecord | None = None
    stage2_feedback_signal: Stage2FeedbackSignal | None = None
    provenance: dict[str, Any] = Field(default_factory=dict)
    cif_phase: str = "Phase 10 - Decision, Abstention, Recommendations & Monitoring"
    cif_stage: int = 15
    recorded_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    storage_path: str = ""


class DecisionAuditTrailRecord(BaseModel):
    """Complete end-to-end immutable audit trail across Stages 12-15 for a decision_id."""

    model_config = ConfigDict(extra="forbid")

    decision_id: str
    decision_summary: dict[str, Any]
    abstention_records: list[dict[str, Any]] = Field(default_factory=list)
    recommendation_records: list[dict[str, Any]] = Field(default_factory=list)
    outdated_recommendation_ids: list[str] = Field(default_factory=list)
    human_feedback_records: list[HumanFeedbackRecord] = Field(default_factory=list)
    observed_outcome_records: list[ObservedOutcomeRecord] = Field(default_factory=list)
    alerts: list[MonitoringAlertRecord] = Field(default_factory=list)
    reassessment_events: list[ReassessmentEventRecord] = Field(default_factory=list)
    stage2_feedback_signals: list[Stage2FeedbackSignal] = Field(default_factory=list)
    audit_generated_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
