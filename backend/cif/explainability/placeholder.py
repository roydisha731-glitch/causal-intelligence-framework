"""Phase 1 placeholder implementation for Stage 9: Explainability Engine."""

from __future__ import annotations

from typing import Any

from cif.core.exceptions import NotImplementedStageError
from cif.explainability.interface import ExplainabilityInterface
from cif.schemas.common import ImplementationStatus
from cif.schemas.prediction import PredictionResult


class PlaceholderExplainability(ExplainabilityInterface):
    """Interface-only placeholder for Stage 9 explainability synthesis."""

    @property
    def module_id(self) -> str:
        return "explainability"

    @property
    def display_name(self) -> str:
        return "Explainability Engine"

    @property
    def stage_numbers(self) -> list[int]:
        return [9]

    @property
    def implementation_status(self) -> ImplementationStatus:
        return ImplementationStatus.INTERFACE_ONLY

    @property
    def planned_phase(self) -> str:
        return "Phase 4"

    def synthesize_explanation(
        self,
        predictive_result: PredictionResult | None,
        causal_artifacts: dict[str, Any] | None,
    ) -> dict[str, Any]:
        raise NotImplementedStageError(self.module_id, "synthesize_explanation", self.planned_phase)

    def execute(self, payload: dict[str, Any]) -> dict[str, Any]:
        raise NotImplementedStageError(self.module_id, "execute", self.planned_phase)
