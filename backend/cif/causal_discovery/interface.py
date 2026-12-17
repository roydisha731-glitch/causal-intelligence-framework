"""Typed interface for Stages 4 & 5: Causal Discovery and Causal Graph / SCM Construction."""

from __future__ import annotations

from abc import abstractmethod
from typing import Any

from cif.core.interfaces import CIFModuleInterface
from cif.schemas.causal import CausalGraphMetadata
from cif.schemas.dataset import DatasetMetadata


class CausalDiscoveryInterface(CIFModuleInterface):
    """Contract for combining domain causal priors with structural discovery to produce SCMs."""

    @abstractmethod
    def discover_structure(
        self,
        dataset: DatasetMetadata,
        prior_graph: CausalGraphMetadata | None = None,
        algorithm: str = "pc",
    ) -> CausalGraphMetadata:
        """Discover candidate causal structure while explicitly tracking Markov equivalence and assumptions."""

    @abstractmethod
    def validate_scm(self, graph: CausalGraphMetadata) -> dict[str, Any]:
        """Verify acyclicity, latent node declarations, and structural assumption completeness."""
