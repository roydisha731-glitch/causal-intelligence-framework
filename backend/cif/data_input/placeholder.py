"""Phase 1 placeholder implementation for Stage 1: Multi-Source Data Input."""

from __future__ import annotations

from typing import Any

from cif.core.exceptions import NotImplementedStageError
from cif.data_input.interface import DataInputInterface
from cif.schemas.common import ImplementationStatus
from cif.schemas.dataset import DatasetMetadata


class PlaceholderDataInput(DataInputInterface):
    """Interface-only placeholder for Stage 1 ingestion pipelines."""

    @property
    def module_id(self) -> str:
        return "data_input"

    @property
    def display_name(self) -> str:
        return "Multi-Source Data Input"

    @property
    def stage_numbers(self) -> list[int]:
        return [1]

    @property
    def implementation_status(self) -> ImplementationStatus:
        return ImplementationStatus.INTERFACE_ONLY

    @property
    def planned_phase(self) -> str:
        return "Phase 2"

    def ingest_metadata(self, source_uri: str, domain_adapter_id: str) -> DatasetMetadata:
        raise NotImplementedStageError(self.module_id, "ingest_metadata", self.planned_phase)

    def validate_source_integrity(self, dataset: DatasetMetadata) -> dict[str, Any]:
        raise NotImplementedStageError(self.module_id, "validate_source_integrity", self.planned_phase)

    def execute(self, payload: dict[str, Any]) -> dict[str, Any]:
        raise NotImplementedStageError(self.module_id, "execute", self.planned_phase)
