"""Phase 1 placeholder implementation for Stages 12-14: Decision Intelligence Engine."""

from __future__ import annotations

from typing import Any

from cif.core.exceptions import NotImplementedStageError
from cif.decision_engine.interface import DecisionEngineInterface
from cif.schemas.common import ImplementationStatus
from cif.schemas.decision import DecisionRecommendation, EvidenceAssessment
from cif.schemas.uncertainty import UncertaintyInformation


class PlaceholderDecisionEngine(DecisionEngineInterface):
    """Interface-only placeholder for Stages 12-14 decision and abstention routing."""

    @property
    def module_id(self) -> str:
        return "decision_engine"

    @property
    def display_name(self) -> str:
        return "Decision Intelligence Engine"

    @property
    def stage_numbers(self) -> list[int]:
        return [12, 13, 14]

    @property
    def implementation_status(self) -> ImplementationStatus:
        return ImplementationStatus.INTERFACE_ONLY

    @property
    def planned_phase(self) -> str:
        return "Phase 4"

    def formulate_decision(
        self,
        evidence: EvidenceAssessment,
        uncertainty: UncertaintyInformation,
        context: dict[str, Any],
    ) -> DecisionRecommendation:
        raise NotImplementedStageError(self.module_id, "formulate_decision", self.planned_phase)

    def execute(self, payload: dict[str, Any]) -> dict[str, Any]:
        raise NotImplementedStageError(self.module_id, "execute", self.planned_phase)
