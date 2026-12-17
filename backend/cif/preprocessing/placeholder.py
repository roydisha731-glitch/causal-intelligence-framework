"""Phase 1 placeholder implementation for Stage 2: Data Quality and Preprocessing."""

from __future__ import annotations

from typing import Any

from cif.core.exceptions import NotImplementedStageError
from cif.preprocessing.interface import PreprocessingInterface
from cif.schemas.common import ImplementationStatus, MissingDataPolicy
from cif.schemas.dataset import DatasetMetadata


class PlaceholderPreprocessing(PreprocessingInterface):
    """Interface-only placeholder for Stage 2 preprocessing."""

    @property
    def module_id(self) -> str:
        return "preprocessing"

    @property
    def display_name(self) -> str:
        return "Data Quality and Preprocessing"

    @property
    def stage_numbers(self) -> list[int]:
        return [2]

    @property
    def implementation_status(self) -> ImplementationStatus:
        return ImplementationStatus.INTERFACE_ONLY

    @property
    def planned_phase(self) -> str:
        return "Phase 2"

    def audit_data_quality(self, dataset: DatasetMetadata) -> dict[str, Any]:
        raise NotImplementedStageError(self.module_id, "audit_data_quality", self.planned_phase)

    def apply_policy(
        self,
        dataset: DatasetMetadata,
        policy: MissingDataPolicy,
        feedback_adjustments: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        raise NotImplementedStageError(self.module_id, "apply_policy", self.planned_phase)

    def execute(self, payload: dict[str, Any]) -> dict[str, Any]:
        raise NotImplementedStageError(self.module_id, "execute", self.planned_phase)
