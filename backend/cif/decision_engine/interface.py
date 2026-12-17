"""Typed interface for Stages 12-14: Decision Intelligence Engine.

Routes strictly between:
- Stage 13: Abstain / Request More Evidence (whenever evidence_assessment.evidence_sufficient is False)
- Stage 14: Explainable Decision Recommendations (only when evidence, reliability, and domain constraints pass)
"""

from __future__ import annotations

from abc import abstractmethod
from typing import Any

from cif.core.interfaces import CIFModuleInterface
from cif.schemas.decision import DecisionRecommendation, EvidenceAssessment
from cif.schemas.uncertainty import UncertaintyInformation


class DecisionEngineInterface(CIFModuleInterface):
    """Contract for evidence-gated causal decision optimization and safe abstention."""

    @abstractmethod
    def formulate_decision(
        self,
        evidence: EvidenceAssessment,
        uncertainty: UncertaintyInformation,
        context: dict[str, Any],
    ) -> DecisionRecommendation:
        """Produce either Stage 13 abstention or Stage 14 explainable recommendation."""
