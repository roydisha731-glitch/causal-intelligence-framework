"""Typed interface for Stage 8: Counterfactual and Intervention Engine."""

from __future__ import annotations

from abc import abstractmethod
from typing import Any

from cif.core.interfaces import CIFModuleInterface
from cif.schemas.causal import CausalGraphMetadata, TreatmentVariable


class CounterfactualEngineInterface(CIFModuleInterface):
    """Contract for Pearl's abduction-action-prediction counterfactuals and do-interventions."""

    @abstractmethod
    def simulate_intervention(
        self,
        graph: CausalGraphMetadata,
        treatment: TreatmentVariable,
        unit_context: dict[str, Any],
    ) -> dict[str, Any]:
        """Simulate do(T=t) intervention or individual counterfactual query under explicit SCM assumptions."""
