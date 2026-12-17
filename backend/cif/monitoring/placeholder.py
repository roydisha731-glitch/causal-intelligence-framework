"""Phase 1 placeholder implementation for Stage 15: Human Feedback and Monitoring."""

from __future__ import annotations

from typing import Any

from cif.core.exceptions import NotImplementedStageError
from cif.monitoring.interface import MonitoringInterface
from cif.schemas.common import ImplementationStatus
from cif.schemas.decision import DecisionRecommendation


class PlaceholderMonitoring(MonitoringInterface):
    """Interface-only placeholder for Stage 15 human feedback and closed-loop monitoring."""

    @property
    def module_id(self) -> str:
        return "monitoring"

    @property
    def display_name(self) -> str:
        return "Human Feedback and Monitoring"

    @property
    def stage_numbers(self) -> list[int]:
        return [15]

    @property
    def implementation_status(self) -> ImplementationStatus:
        return ImplementationStatus.INTERFACE_ONLY

    @property
    def planned_phase(self) -> str:
        return "Phase 5"

    def record_human_feedback(
        self,
        recommendation: DecisionRecommendation,
        feedback: dict[str, Any],
    ) -> dict[str, Any]:
        raise NotImplementedStageError(self.module_id, "record_human_feedback", self.planned_phase)

    def emit_preprocessing_feedback(self, monitoring_window_id: str) -> dict[str, Any]:
        raise NotImplementedStageError(self.module_id, "emit_preprocessing_feedback", self.planned_phase)

    def execute(self, payload: dict[str, Any]) -> dict[str, Any]:
        raise NotImplementedStageError(self.module_id, "execute", self.planned_phase)
