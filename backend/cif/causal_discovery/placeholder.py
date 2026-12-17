"""Phase 1 placeholder implementation for Stages 4 & 5: Causal Discovery & SCM."""

from __future__ import annotations

from typing import Any

from cif.causal_discovery.interface import CausalDiscoveryInterface
from cif.core.exceptions import NotImplementedStageError
from cif.schemas.causal import CausalGraphMetadata
from cif.schemas.common import ImplementationStatus
from cif.schemas.dataset import DatasetMetadata


class PlaceholderCausalDiscovery(CausalDiscoveryInterface):
    """Interface-only placeholder for causal discovery and SCM assembly."""

    @property
    def module_id(self) -> str:
        return "causal_discovery"

    @property
    def display_name(self) -> str:
        return "Causal Knowledge, Discovery & SCM"

    @property
    def stage_numbers(self) -> list[int]:
        return [4, 5]

    @property
    def implementation_status(self) -> ImplementationStatus:
        return ImplementationStatus.INTERFACE_ONLY

    @property
    def planned_phase(self) -> str:
        return "Phase 3"

    def discover_structure(
        self,
        dataset: DatasetMetadata,
        prior_graph: CausalGraphMetadata | None = None,
        algorithm: str = "pc",
    ) -> CausalGraphMetadata:
        raise NotImplementedStageError(self.module_id, "discover_structure", self.planned_phase)

    def validate_scm(self, graph: CausalGraphMetadata) -> dict[str, Any]:
        raise NotImplementedStageError(self.module_id, "validate_scm", self.planned_phase)

    def execute(self, payload: dict[str, Any]) -> dict[str, Any]:
        raise NotImplementedStageError(self.module_id, "execute", self.planned_phase)
