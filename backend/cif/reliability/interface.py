"""Typed interface for Stage 10: Reliability and Uncertainty Evaluation."""

from __future__ import annotations

from abc import abstractmethod
from typing import Any

from cif.core.interfaces import CIFModuleInterface
from cif.schemas.uncertainty import UncertaintyInformation


class ReliabilityInterface(CIFModuleInterface):
    """Contract for evaluating calibration, positivity/overlap, and epistemic/aleatoric uncertainty."""

    @abstractmethod
    def evaluate_reliability(self, analysis_artifacts: dict[str, Any]) -> UncertaintyInformation:
        """Quantify uncertainty intervals, overlap diagnostics, and sensitivity bounds."""
