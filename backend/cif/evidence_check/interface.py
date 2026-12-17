"""Typed interface for Stage 11: Evidence and Robustness Check."""

from __future__ import annotations

from abc import abstractmethod
from typing import Any

from cif.core.interfaces import CIFModuleInterface
from cif.schemas.decision import EvidenceAssessment
from cif.schemas.uncertainty import UncertaintyInformation


class EvidenceCheckInterface(CIFModuleInterface):
    """Contract for refutation tests, confounding sensitivity checks, and evidence sufficiency gating."""

    @abstractmethod
    def assess_evidence(
        self,
        causal_artifacts: dict[str, Any],
        uncertainty: UncertaintyInformation,
    ) -> EvidenceAssessment:
        """Run robustness and refutation battery to determine if evidence meets decision thresholds."""
