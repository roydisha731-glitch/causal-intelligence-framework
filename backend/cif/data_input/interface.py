"""Typed interface for Stage 1: Multi-Source Data Input."""

from __future__ import annotations

from abc import abstractmethod
from typing import Any

from cif.core.interfaces import CIFModuleInterface
from cif.schemas.dataset import DatasetMetadata


class DataInputInterface(CIFModuleInterface):
    """Contract for ingesting multi-source structured, temporal, and domain-adapted data."""

    @abstractmethod
    def ingest_metadata(self, source_uri: str, domain_adapter_id: str) -> DatasetMetadata:
        """Inspect an external source and return verified DatasetMetadata without altering raw values."""

    @abstractmethod
    def validate_source_integrity(self, dataset: DatasetMetadata) -> dict[str, Any]:
        """Verify checksum, schema adherence, and provenance completeness."""
