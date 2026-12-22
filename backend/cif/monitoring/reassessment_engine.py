"""Stage 15 Reassessment Engine & Stage 15 -> Stage 2 Controlled Feedback Loop (Sections 8.5-8.6)."""

from __future__ import annotations

import uuid

from cif.schemas.monitoring import (
    ReassessmentEventRecord,
    ReassessmentRequest,
    Stage2FeedbackSignal,
)
from cif.schemas.recommendations import RecommendationResultRecord


class ReassessmentEngine:
    """Creates immutable reassessment events and explicit Stage 15 -> Stage 2 feedback triggers.

    Never automatically retrains models, never mutates original recommendations,
    and never modifies raw datasets or causal assumptions silently.
    """

    @staticmethod
    def build_stage2_signal(
        *,
        trigger_reason: str,
        dataset_ids: list[str],
        actions: list[str] | None = None,
    ) -> Stage2FeedbackSignal:
        return Stage2FeedbackSignal(
            signal_id=f"fb2-{uuid.uuid4().hex[:8]}",
            source_stage=15,
            target_stage=2,
            trigger_reason=trigger_reason,
            affected_dataset_ids=list(dict.fromkeys([d for d in dataset_ids if d])),
            recommended_stage2_actions=actions
            or [
                "Re-run Stage 2 Data Quality Report on newly ingested monitoring cohort.",
                "Audit missingness, schema drift, and unseen categories before re-running Stages 3-14.",
                "Preserve raw dataset snapshots unchanged; require human approval before updating preprocessing configs.",
            ],
            requires_human_approval=True,
            mutates_raw_data=False,
        )

    @classmethod
    def create_reassessment(
        cls,
        request: ReassessmentRequest,
        recommendation: RecommendationResultRecord,
        *,
        extra_dataset_ids: list[str] | None = None,
    ) -> ReassessmentEventRecord:
        ds_ids: list[str] = []
        src_ds = recommendation.source_artifact_references.get("dataset_id")
        if isinstance(src_ds, str) and src_ds:
            ds_ids.append(src_ds)
        if extra_dataset_ids:
            ds_ids.extend(extra_dataset_ids)

        signal = (
            cls.build_stage2_signal(
                trigger_reason=request.trigger_reason,
                dataset_ids=ds_ids,
            )
            if request.emit_stage2_feedback
            else None
        )

        return ReassessmentEventRecord(
            reassessment_id=f"reas-{uuid.uuid4().hex[:8]}",
            recommendation_id=recommendation.recommendation_id,
            decision_id=recommendation.decision_id,
            trigger_reason=request.trigger_reason,
            alert_ids=list(request.alert_ids),
            affected_assumptions=list(request.affected_assumptions)
            or [
                "Population distribution stability / transportability",
                "Causal effect invariance under post-decision operational conditions",
            ],
            required_upstream_stages=sorted(set(request.required_upstream_stages)),
            previous_recommendation_marked_outdated=True,
            previous_recommendation_preserved_immutable=True,
            automatic_retraining_performed=False,
            stage2_feedback_signal=signal,
        )
