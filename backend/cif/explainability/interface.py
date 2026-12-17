"""Typed interface for Stage 9: Explainability Engine.

Integrates associational attributions (Stage 3) and structural/counterfactual explanations
(Stages 5-8) while strictly tagging epistemic provenance so associational explanations
are never presented as causal mechanisms.
"""

from __future__ import annotations

from abc import abstractmethod
from typing import Any

from cif.core.interfaces import CIFModuleInterface
from cif.schemas.prediction import PredictionResult


class ExplainabilityInterface(CIFModuleInterface):
    """Contract for generating separated associational and causal/counterfactual explanations."""

    @abstractmethod
    def synthesize_explanation(
        self,
        predictive_result: PredictionResult | None,
        causal_artifacts: dict[str, Any] | None,
    ) -> dict[str, Any]:
        """Combine predictive and causal explanations with strict epistemic separation."""
