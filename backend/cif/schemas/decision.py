"""Decision Intelligence, Evidence Gate, and Abstention contracts (Stages 11-14)."""

from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, model_validator

from cif.schemas.common import CausalAssumption, EpistemicStatus, ProvenanceRecord
from cif.schemas.dataset import DomainIdentification
from cif.schemas.uncertainty import UncertaintyInformation


class DecisionPathway(str, Enum):
    """Two mutually exclusive outputs of the Decision Intelligence Engine (Stage 12)."""

    RECOMMEND = "recommend"  # Routes to Stage 14: Explainable Decision Recommendations
    ABSTAIN_REQUEST_EVIDENCE = "abstain_request_evidence"  # Routes to Stage 13: Abstain / Request More Evidence


class EvidenceAssessment(BaseModel):
    """Output of Stage 11: Evidence and Robustness Check."""

    model_config = ConfigDict(extra="forbid")

    evidence_sufficient: bool = Field(
        ...,
        description="Gate decision: False forces routing to Stage 13 (Abstain / Request More Evidence).",
    )
    identifiability_verified: bool = Field(
        default=False,
        description="Whether the target causal estimand is formally identified under declared assumptions.",
    )
    refutation_tests_passed: bool = Field(
        default=False,
        description="Whether placebo, subset, and unobserved-confounder refutation checks passed.",
    )
    robustness_score: float | None = Field(
        default=None,
        ge=0.0,
        le=1.0,
        description="Composite robustness score in [0, 1], if computed.",
    )
    failed_checks: list[str] = Field(
        default_factory=list,
        description="List of specific identification, positivity, missingness, or refutation checks that failed.",
    )
    missing_evidence_items: list[str] = Field(
        default_factory=list,
        description="Specific data, domain knowledge, or experimental evidence required before acting.",
    )


class AbstentionReason(BaseModel):
    """Structured explanation issued when CIF abstains from recommending an intervention (Stage 13)."""

    model_config = ConfigDict(extra="forbid")

    code: str = Field(..., min_length=1, description="Machine-readable abstention code (e.g., 'NON_IDENTIFIABLE').")
    message: str = Field(..., min_length=1, description="Human-readable rationale for abstention.")
    required_evidence: list[str] = Field(
        default_factory=list,
        description="Concrete evidence or measurements needed to resolve the abstention.",
    )
    suggested_next_steps: list[str] = Field(
        default_factory=list,
        description="Actionable guidance for domain experts or researchers.",
    )


class DecisionRecommendation(BaseModel):
    """Final output contract covering both Stage 13 (Abstain) and Stage 14 (Explainable Recommendation).

    Enforced invariant:
    If `evidence_assessment.evidence_sufficient` is False, `pathway` MUST be
    `DecisionPathway.ABSTAIN_REQUEST_EVIDENCE`, `recommended_action` MUST be None,
    and at least one `AbstentionReason` MUST be provided.
    """

    model_config = ConfigDict(extra="forbid")

    recommendation_id: str = Field(..., min_length=1)
    request_id: str = Field(..., min_length=1)
    domain: DomainIdentification
    pathway: DecisionPathway = Field(..., description="Selected output pathway (Stage 13 vs Stage 14).")
    epistemic_status: EpistemicStatus = Field(..., description="Epistemic basis of this decision output.")
    recommended_action: str | None = Field(
        default=None,
        description="Recommended intervention (permitted ONLY when pathway == 'recommend' and evidence_sufficient is True).",
    )
    expected_causal_effect: float | None = Field(
        default=None,
        description="Estimated causal effect supporting the recommendation, if identified and verified.",
    )
    predictive_context: dict[str, Any] | None = Field(
        default=None,
        description="Optional associational risk context (explicitly separated from causal effect).",
    )
    uncertainty: UncertaintyInformation
    evidence_assessment: EvidenceAssessment
    abstention_reasons: list[AbstentionReason] = Field(
        default_factory=list,
        description="Required when pathway == 'abstain_request_evidence'.",
    )
    explanation_summary: str = Field(
        ...,
        min_length=1,
        description="Human-readable explanation separating causal rationale, assumptions, and uncertainty.",
    )
    assumptions_relied_upon: list[CausalAssumption] = Field(
        default_factory=list,
        description="Causal assumptions preserved and disclosed alongside the decision.",
    )
    human_review_required: bool = Field(
        default=True,
        description="Whether human-in-the-loop sign-off is mandatory prior to execution.",
    )
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    provenance: ProvenanceRecord

    @model_validator(mode="after")
    def enforce_evidence_gate(self) -> DecisionRecommendation:
        if not self.evidence_assessment.evidence_sufficient:
            if self.pathway != DecisionPathway.ABSTAIN_REQUEST_EVIDENCE:
                raise ValueError(
                    "Insufficient evidence: DecisionRecommendation must route to 'abstain_request_evidence' (Stage 13)."
                )
            if self.recommended_action is not None:
                raise ValueError(
                    "Insufficient evidence: recommended_action must be None when abstaining."
                )
            if not self.abstention_reasons:
                raise ValueError(
                    "Insufficient evidence: at least one AbstentionReason must be provided."
                )
        else:
            if self.pathway == DecisionPathway.RECOMMEND:
                if not self.recommended_action:
                    raise ValueError(
                        "recommended_action is required when pathway is 'recommend'."
                    )
                if self.epistemic_status == EpistemicStatus.ASSOCIATIONAL_ONLY:
                    raise ValueError(
                        "Cannot issue a causal decision recommendation based solely on ASSOCIATIONAL_ONLY evidence."
                    )
        return self
