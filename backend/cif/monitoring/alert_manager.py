"""Stage 15 Alert Manager generating structured, non-causal monitoring alerts."""

from __future__ import annotations

import uuid

from cif.schemas.monitoring import (
    HumanFeedbackRecord,
    MonitoringAlertRecord,
    MonitoringRunRequest,
    ObservedOutcomeRecord,
)
from cif.schemas.recommendations import RecommendationResultRecord
from cif.schemas.reliability import ReliabilityGateStatus, ReliabilityResultRecord


class AlertManager:
    """Evaluates observed outcomes, Stage 10 distribution shift, and human flags to emit alerts."""

    @staticmethod
    def evaluate_alerts(
        *,
        recommendation: RecommendationResultRecord,
        request: MonitoringRunRequest,
        outcomes: list[ObservedOutcomeRecord],
        feedbacks: list[HumanFeedbackRecord],
        shift_record: ReliabilityResultRecord | None,
    ) -> list[MonitoringAlertRecord]:
        alerts: list[MonitoringAlertRecord] = []

        # 1. Observed outcome deviation & missingness & implementation alerts
        if outcomes:
            latest = outcomes[0]
            if (
                latest.outcome_deviation is not None
                and abs(latest.outcome_deviation) >= request.outcome_deviation_alert_threshold
            ):
                alerts.append(
                    MonitoringAlertRecord(
                        alert_id=f"alrt-{uuid.uuid4().hex[:8]}",
                        recommendation_id=recommendation.recommendation_id,
                        decision_id=recommendation.decision_id,
                        alert_type="outcome_deviation",
                        severity="critical",
                        observed_metric=f"|observed - expected| = {abs(latest.outcome_deviation):.4f}",
                        threshold=f">= {request.outcome_deviation_alert_threshold:.4f}",
                        message=(
                            f"Observed outcome mean ({latest.observed_outcome_mean}) deviated from expected "
                            f"({latest.expected_outcome}) by {latest.outcome_deviation:.4f}. "
                            "Monitoring signal only — NOT proof of causal change; formal reassessment required."
                        ),
                        recommended_upstream_stages=[2, 7, 10, 11, 12],
                    )
                )
            if (
                latest.missingness_rate is not None
                and latest.missingness_rate >= request.missingness_alert_threshold
            ):
                alerts.append(
                    MonitoringAlertRecord(
                        alert_id=f"alrt-{uuid.uuid4().hex[:8]}",
                        recommendation_id=recommendation.recommendation_id,
                        decision_id=recommendation.decision_id,
                        alert_type="missingness_increase",
                        severity="warning",
                        observed_metric=f"missingness_rate = {latest.missingness_rate:.2%}",
                        threshold=f">= {request.missingness_alert_threshold:.2%}",
                        message=(
                            f"Post-decision data missingness ({latest.missingness_rate:.2%}) exceeded alert threshold; "
                            "trigger Stage 2 data quality & preprocessing review."
                        ),
                        recommended_upstream_stages=[2],
                    )
                )
            if latest.implementation_rate is not None and latest.implementation_rate < 0.50:
                alerts.append(
                    MonitoringAlertRecord(
                        alert_id=f"alrt-{uuid.uuid4().hex[:8]}",
                        recommendation_id=recommendation.recommendation_id,
                        decision_id=recommendation.decision_id,
                        alert_type="low_implementation_rate",
                        severity="warning",
                        observed_metric=f"implementation_rate = {latest.implementation_rate:.2%}",
                        threshold="< 50%",
                        message=(
                            f"Low operational implementation rate ({latest.implementation_rate:.2%}); "
                            "observed outcomes may reflect non-adherence rather than intervention effect."
                        ),
                        recommended_upstream_stages=[12, 15],
                    )
                )

        # 2. Stage 10 distribution-shift alerts
        if shift_record is not None and shift_record.overall_status in (
            ReliabilityGateStatus.UNRELIABLE,
            ReliabilityGateStatus.RELIABLE_WITH_CAVEATS,
        ):
            sev = "critical" if shift_record.overall_status == ReliabilityGateStatus.UNRELIABLE else "warning"
            alerts.append(
                MonitoringAlertRecord(
                    alert_id=f"alrt-{uuid.uuid4().hex[:8]}",
                    recommendation_id=recommendation.recommendation_id,
                    decision_id=recommendation.decision_id,
                    alert_type="distribution_shift",
                    severity=sev,  # type: ignore[arg-type]
                    observed_metric=f"stage10_shift_status = {shift_record.overall_status.value}",
                    threshold="reliable_within_evaluated_scope",
                    message=(
                        f"Stage 10 distribution-shift monitor ('{shift_record.reliability_id}') flagged "
                        f"'{shift_record.overall_status.value}': {shift_record.summary}"
                    ),
                    source_reliability_id=shift_record.reliability_id,
                    recommended_upstream_stages=[2, 6, 7, 10, 11, 12],
                )
            )

        # 3. Human-flagged data quality concerns
        dq_flags = [f for f in feedbacks if f.flags_data_quality_issue]
        if dq_flags:
            alerts.append(
                MonitoringAlertRecord(
                    alert_id=f"alrt-{uuid.uuid4().hex[:8]}",
                    recommendation_id=recommendation.recommendation_id,
                    decision_id=recommendation.decision_id,
                    alert_type="human_override_data_concern",
                    severity="warning",
                    observed_metric=f"{len(dq_flags)} reviewer data-quality flag(s)",
                    threshold=">= 1 flag",
                    message=(
                        f"Human reviewer(s) flagged data quality issue(s) on recommendation "
                        f"'{recommendation.recommendation_id}'; Stage 2 audit recommended."
                    ),
                    recommended_upstream_stages=[2],
                )
            )

        return alerts
