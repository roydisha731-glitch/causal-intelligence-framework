"""Phase 1 placeholder implementation for Stage 7: Causal Effect Estimation."""

from __future__ import annotations

from typing import Any

from cif.causal_estimation.interface import CausalEstimationInterface
from cif.core.exceptions import NotImplementedStageError
from cif.schemas.causal import CausalEstimationRequest
from cif.schemas.common import ImplementationStatus


class PlaceholderCausalEstimation(CausalEstimationInterface):
    """Interface-only placeholder for Stage 7 causal effect estimation."""

    @property
    def module_id(self) -> str:
        return "causal_estimation"

    @property
    def display_name(self) -> str:
        return "Causal Effect Estimation"

    @property
    def stage_numbers(self) -> list[int]:
        return [7]

    @property
    def implementation_status(self) -> ImplementationStatus:
        return ImplementationStatus.INTERFACE_ONLY

    @property
    def planned_phase(self) -> str:
        return "Phase 3"

    def estimate_effect(
        self,
        request: CausalEstimationRequest,
        identified_estimand: dict[str, Any],
        estimator_name: str = "doubly_robust",
    ) -> dict[str, Any]:
        raise NotImplementedStageError(self.module_id, "estimate_effect", self.planned_phase)

    def execute(self, payload: dict[str, Any]) -> dict[str, Any]:
        raise NotImplementedStageError(self.module_id, "execute", self.planned_phase)
