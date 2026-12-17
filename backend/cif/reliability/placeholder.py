"""Phase 1 placeholder implementation for Stage 10: Reliability and Uncertainty Evaluation."""

from __future__ import annotations

from typing import Any

from cif.core.exceptions import NotImplementedStageError
from cif.reliability.interface import ReliabilityInterface
from cif.schemas.common import ImplementationStatus
from cif.schemas.uncertainty import UncertaintyInformation


class PlaceholderReliability(ReliabilityInterface):
    """Interface-only placeholder for Stage 10 uncertainty evaluation."""

    @property
    def module_id(self) -> str:
        return "reliability"

    @property
    def display_name(self) -> str:
        return "Reliability and Uncertainty Evaluation"

    @property
    def stage_numbers(self) -> list[int]:
        return [10]

    @property
    def implementation_status(self) -> ImplementationStatus:
        return ImplementationStatus.INTERFACE_ONLY

    @property
    def planned_phase(self) -> str:
        return "Phase 4"

    def evaluate_reliability(self, analysis_artifacts: dict[str, Any]) -> UncertaintyInformation:
        raise NotImplementedStageError(self.module_id, "evaluate_reliability", self.planned_phase)

    def execute(self, payload: dict[str, Any]) -> dict[str, Any]:
        raise NotImplementedStageError(self.module_id, "execute", self.planned_phase)
