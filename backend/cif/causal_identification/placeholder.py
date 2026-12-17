"""Phase 1 placeholder implementation for Stage 6: Causal Identification."""

from __future__ import annotations

from typing import Any

from cif.causal_identification.interface import CausalIdentificationInterface
from cif.core.exceptions import NotImplementedStageError
from cif.schemas.causal import CausalEstimationRequest, CausalGraphMetadata
from cif.schemas.common import ImplementationStatus


class PlaceholderCausalIdentification(CausalIdentificationInterface):
    """Interface-only placeholder for Stage 6 formal causal identification."""

    @property
    def module_id(self) -> str:
        return "causal_identification"

    @property
    def display_name(self) -> str:
        return "Causal Identification"

    @property
    def stage_numbers(self) -> list[int]:
        return [6]

    @property
    def implementation_status(self) -> ImplementationStatus:
        return ImplementationStatus.INTERFACE_ONLY

    @property
    def planned_phase(self) -> str:
        return "Phase 3"

    def identify_estimand(
        self,
        graph: CausalGraphMetadata,
        request: CausalEstimationRequest,
    ) -> dict[str, Any]:
        raise NotImplementedStageError(self.module_id, "identify_estimand", self.planned_phase)

    def execute(self, payload: dict[str, Any]) -> dict[str, Any]:
        raise NotImplementedStageError(self.module_id, "execute", self.planned_phase)
