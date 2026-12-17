"""Phase 1 placeholder implementation for Stage 11: Evidence and Robustness Check."""

from __future__ import annotations

from typing import Any

from cif.core.exceptions import NotImplementedStageError
from cif.evidence_check.interface import EvidenceCheckInterface
from cif.schemas.common import ImplementationStatus
from cif.schemas.decision import EvidenceAssessment
from cif.schemas.uncertainty import UncertaintyInformation


class PlaceholderEvidenceCheck(EvidenceCheckInterface):
    """Interface-only placeholder for Stage 11 evidence and robustness verification."""

    @property
    def module_id(self) -> str:
        return "evidence_check"

    @property
    def display_name(self) -> str:
        return "Evidence and Robustness Check"

    @property
    def stage_numbers(self) -> list[int]:
        return [11]

    @property
    def implementation_status(self) -> ImplementationStatus:
        return ImplementationStatus.INTERFACE_ONLY

    @property
    def planned_phase(self) -> str:
        return "Phase 4"

    def assess_evidence(
        self,
        causal_artifacts: dict[str, Any],
        uncertainty: UncertaintyInformation,
    ) -> EvidenceAssessment:
        raise NotImplementedStageError(self.module_id, "assess_evidence", self.planned_phase)

    def execute(self, payload: dict[str, Any]) -> dict[str, Any]:
        raise NotImplementedStageError(self.module_id, "execute", self.planned_phase)
