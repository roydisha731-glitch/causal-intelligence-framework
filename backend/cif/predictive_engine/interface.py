"""Typed interface for Stage 3: Predictive Intelligence Engine.

Produces associational risk/outcome predictions strictly tagged as
`EpistemicStatus.ASSOCIATIONAL_ONLY` so they are never confused with causal effects.
"""

from __future__ import annotations

from abc import abstractmethod
from typing import Any

from cif.core.interfaces import CIFModuleInterface
from cif.schemas.dataset import DatasetMetadata
from cif.schemas.prediction import PredictionResult


class PredictiveEngineInterface(CIFModuleInterface):
    """Contract for supervised/associational forecasting parallel to the causal branch."""

    @abstractmethod
    def train_associational_model(
        self,
        dataset: DatasetMetadata,
        target_variable: str,
        random_seed: int = 42,
    ) -> dict[str, Any]:
        """Train a reproducible associational predictor (non-causal)."""

    @abstractmethod
    def predict(self, model_id: str, records: list[dict[str, Any]]) -> list[PredictionResult]:
        """Generate typed PredictionResult outputs locked to associational_only status."""
