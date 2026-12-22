"""Immutable Disk Persistence Manager for Stage 15 Human Feedback, Outcomes, Alerts, and Reassessments.

Stores every event immutably at:
`experiments/runs/monitoring/<event_id>/result.json`
Never overwrites prior events or mutates upstream Stage 12-14 artifacts.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from cif.core.exceptions import ResourceNotFoundError
from cif.schemas.monitoring import (
    HumanFeedbackRecord,
    MonitoringAlertRecord,
    MonitoringRunResultRecord,
    ObservedOutcomeRecord,
    ReassessmentEventRecord,
)


class MonitoringResultManager:
    """Write-once immutable storage manager for all Stage 15 monitoring & feedback artifacts."""

    def __init__(self, storage_dir: Path) -> None:
        self.storage_dir = storage_dir
        self.storage_dir.mkdir(parents=True, exist_ok=True)
        self._feedbacks: dict[str, HumanFeedbackRecord] = {}
        self._outcomes: dict[str, ObservedOutcomeRecord] = {}
        self._alerts: dict[str, MonitoringAlertRecord] = {}
        self._reassessments: dict[str, ReassessmentEventRecord] = {}
        self._events: dict[str, MonitoringRunResultRecord] = {}
        self._outdated_recommendation_ids: set[str] = set()

    def _write_immutable(self, event_id: str, payload: dict[str, Any]) -> str:
        run_dir = self.storage_dir / event_id
        run_dir.mkdir(parents=True, exist_ok=False)
        out_path = run_dir / "result.json"
        out_path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
        return str(out_path)

    def save_feedback(self, record: HumanFeedbackRecord) -> HumanFeedbackRecord:
        path = self._write_immutable(
            record.feedback_id,
            {"kind": "human_feedback", **record.model_dump(mode="json")},
        )
        persisted = record.model_copy(update={"storage_path": path})
        # Rewrite with storage_path inside same freshly created directory
        Path(path).write_text(
            json.dumps({"kind": "human_feedback", **persisted.model_dump(mode="json")}, indent=2, sort_keys=True),
            encoding="utf-8",
        )
        self._feedbacks[persisted.feedback_id] = persisted
        return persisted

    def save_outcome(self, record: ObservedOutcomeRecord) -> ObservedOutcomeRecord:
        path = self._write_immutable(
            record.outcome_record_id,
            {"kind": "observed_outcome", **record.model_dump(mode="json")},
        )
        persisted = record.model_copy(update={"storage_path": path})
        Path(path).write_text(
            json.dumps({"kind": "observed_outcome", **persisted.model_dump(mode="json")}, indent=2, sort_keys=True),
            encoding="utf-8",
        )
        self._outcomes[persisted.outcome_record_id] = persisted
        return persisted

    def save_reassessment(self, record: ReassessmentEventRecord) -> ReassessmentEventRecord:
        path = self._write_immutable(
            record.reassessment_id,
            {"kind": "reassessment", **record.model_dump(mode="json")},
        )
        persisted = record.model_copy(update={"storage_path": path})
        Path(path).write_text(
            json.dumps({"kind": "reassessment", **persisted.model_dump(mode="json")}, indent=2, sort_keys=True),
            encoding="utf-8",
        )
        self._reassessments[persisted.reassessment_id] = persisted
        if persisted.previous_recommendation_marked_outdated:
            self._outdated_recommendation_ids.add(persisted.recommendation_id)
        return persisted

    def save_monitoring_event(self, record: MonitoringRunResultRecord) -> MonitoringRunResultRecord:
        path = self._write_immutable(
            record.event_id,
            {"kind": "monitoring_event", **record.model_dump(mode="json")},
        )
        persisted = record.model_copy(update={"storage_path": path})
        Path(path).write_text(
            json.dumps({"kind": "monitoring_event", **persisted.model_dump(mode="json")}, indent=2, sort_keys=True),
            encoding="utf-8",
        )
        self._events[persisted.event_id] = persisted
        for a in persisted.alerts_generated:
            self._alerts[a.alert_id] = a
        return persisted

    def get_feedback(self, feedback_id: str) -> HumanFeedbackRecord:
        if feedback_id in self._feedbacks:
            return self._feedbacks[feedback_id]
        raise ResourceNotFoundError("Human feedback record", feedback_id)

    def list_feedback(self, decision_id: str | None = None, recommendation_id: str | None = None) -> list[HumanFeedbackRecord]:
        items = list(self._feedbacks.values())
        if decision_id:
            items = [i for i in items if i.decision_id == decision_id]
        if recommendation_id:
            items = [i for i in items if i.recommendation_id == recommendation_id]
        return sorted(items, key=lambda r: r.recorded_at, reverse=True)

    def list_outcomes(self, decision_id: str | None = None, recommendation_id: str | None = None) -> list[ObservedOutcomeRecord]:
        items = list(self._outcomes.values())
        if decision_id:
            items = [i for i in items if i.decision_id == decision_id]
        if recommendation_id:
            items = [i for i in items if i.recommendation_id == recommendation_id]
        return sorted(items, key=lambda r: r.recorded_at, reverse=True)

    def get_alert(self, alert_id: str) -> MonitoringAlertRecord:
        if alert_id in self._alerts:
            return self._alerts[alert_id]
        raise ResourceNotFoundError("Monitoring alert", alert_id)

    def list_alerts(self, decision_id: str | None = None) -> list[MonitoringAlertRecord]:
        items = list(self._alerts.values())
        if decision_id:
            items = [i for i in items if i.decision_id == decision_id]
        return sorted(items, key=lambda r: r.created_at, reverse=True)

    def list_reassessments(self, decision_id: str | None = None) -> list[ReassessmentEventRecord]:
        items = list(self._reassessments.values())
        if decision_id:
            items = [i for i in items if i.decision_id == decision_id]
        return sorted(items, key=lambda r: r.created_at, reverse=True)

    def list_events(self) -> list[MonitoringRunResultRecord]:
        return sorted(self._events.values(), key=lambda r: r.recorded_at, reverse=True)

    def outdated_recommendation_ids(self) -> set[str]:
        return set(self._outdated_recommendation_ids)
