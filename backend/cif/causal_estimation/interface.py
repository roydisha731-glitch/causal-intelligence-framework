"""Typed interface for Stage 7: Causal Effect Estimation (IPW, AIPW/DR, DML, Causal Forests)."""

from __future__ import annotations

from abc import abstractmethod
from typing import Any

from cif.core.interfaces import CIFModuleInterface
from cif.schemas.causal import CausalEstimationRequest


class CausalEstimationInterface(CIFModuleInterface):
    """Contract for estimating identified causal effects (ATE, ATT, CATE) with uncertainty."""

    @abstractmethod
    def estimate_effect(
        self,
        request: CausalEstimationRequest,
        identified_estimand: dict[str, Any],
        estimator_name: str = "doubly_robust",
    ) -> dict[str, Any]:
        """Compute causal effect estimate strictly conditioned on a verified identification result."""
