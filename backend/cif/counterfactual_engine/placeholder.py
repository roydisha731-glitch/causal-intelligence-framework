"""Phase 1 placeholder implementation for Stage 8: Counterfactual and Intervention Engine."""

from __future__ import annotations

from typing import Any

from cif.core.exceptions import NotImplementedStageError
from cif.counterfactual_engine.interface import CounterfactualEngineInterface
from cif.schemas.causal import CausalGraphMetadata, TreatmentVariable
from cif.schemas.common import ImplementationStatus


class PlaceholderCounterfactualEngine(CounterfactualEngineInterface):
    """Interface-only placeholder for Stage 8 counterfactual simulation."""

    @property
    def module_id(self) -> str:
        return "counterfactual_engine"

    @property
    def display_name(self) -> str:
        return "Counterfactual and Intervention Engine"

    @property
    def stage_numbers(self) -> list[int]:
        return [8]

    @property
    def implementation_status(self) -> ImplementationStatus:
        return ImplementationStatus.INTERFACE_ONLY

    @property
    def planned_phase(self) -> str:
        return "Phase 4"

    def simulate_intervention(
        self,
        graph: CausalGraphMetadata,
        treatment: TreatmentVariable,
        unit_context: dict[str, Any],
    ) -> dict[str, Any]:
        raise NotImplementedStageError(self.module_id, "simulate_intervention", self.planned_phase)

    def execute(self, payload: dict[str, Any]) -> dict[str, Any]:
        raise NotImplementedStageError(self.module_id, "execute", self.planned_phase)
