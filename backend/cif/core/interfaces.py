"""Base abstract interface for all 12 independent CIF backend pipeline modules."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

from cif.schemas.common import ImplementationStatus


class CIFModuleInterface(ABC):
    """Abstract base class ensuring every CIF module is self-describing and decoupled."""

    @property
    @abstractmethod
    def module_id(self) -> str:
        """Canonical module directory identifier (e.g., 'causal_identification')."""

    @property
    @abstractmethod
    def display_name(self) -> str:
        """Human-readable name of this module."""

    @property
    @abstractmethod
    def stage_numbers(self) -> list[int]:
        """One or more canonical CIF architecture stage numbers (1..15) owned by this module."""

    @property
    @abstractmethod
    def implementation_status(self) -> ImplementationStatus:
        """Honest Phase-accurate implementation status."""

    @property
    @abstractmethod
    def planned_phase(self) -> str:
        """Roadmap phase when full algorithmic functionality is scheduled."""

    def describe(self) -> dict[str, Any]:
        """Return machine-readable metadata for API introspection and UI dashboards."""
        return {
            "module_id": self.module_id,
            "display_name": self.display_name,
            "stage_numbers": self.stage_numbers,
            "implementation_status": self.implementation_status.value,
            "algorithmic_capabilities_implemented": self.implementation_status
            in (ImplementationStatus.IMPLEMENTED, ImplementationStatus.VALIDATED),
            "planned_phase": self.planned_phase,
        }

    @abstractmethod
    def execute(self, payload: dict[str, Any]) -> dict[str, Any]:
        """Execute this module's primary operation (raises NotImplementedStageError in Phase 1)."""
