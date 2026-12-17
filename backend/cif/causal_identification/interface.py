"""Typed interface for Stage 6: Causal Identification (backdoor, front-door, IV, do-calculus)."""

from __future__ import annotations

from abc import abstractmethod
from typing import Any

from cif.core.interfaces import CIFModuleInterface
from cif.schemas.causal import CausalEstimationRequest, CausalGraphMetadata


class CausalIdentificationInterface(CIFModuleInterface):
    """Contract for formally verifying identifiability of a causal estimand from an SCM."""

    @abstractmethod
    def identify_estimand(
        self,
        graph: CausalGraphMetadata,
        request: CausalEstimationRequest,
    ) -> dict[str, Any]:
        """Derive identification strategy (adjustment set, front-door, IV) or declare non-identifiable."""
