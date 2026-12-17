"""Typed interface for Stage 2: Data Quality and Preprocessing.

Enforces explicit missing-data handling (never silently replacing missing or invalid values)
and receives feedback loops from Stage 15 (Human Feedback and Monitoring).
"""

from __future__ import annotations

from abc import abstractmethod
from typing import Any

from cif.core.interfaces import CIFModuleInterface
from cif.schemas.common import MissingDataPolicy
from cif.schemas.dataset import DatasetMetadata


class PreprocessingInterface(CIFModuleInterface):
    """Contract for auditing data quality, explicit missingness handling, and provenance-preserving transforms."""

    @abstractmethod
    def audit_data_quality(self, dataset: DatasetMetadata) -> dict[str, Any]:
        """Compute missingness profiles, range violations, and drift flags without mutating values."""

    @abstractmethod
    def apply_policy(
        self,
        dataset: DatasetMetadata,
        policy: MissingDataPolicy,
        feedback_adjustments: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Apply declared preprocessing policy while preserving missingness indicators and provenance."""
