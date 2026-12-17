"""Typed interface for Stage 15: Human Feedback and Monitoring.

Preserves the architectural feedback loop back to Stage 2 (Data Quality and Preprocessing)
to capture distribution drift, post-decision outcomes, data-quality anomalies, and expert overrides.
"""

from __future__ import annotations

from abc import abstractmethod
from typing import Any

from cif.core.interfaces import CIFModuleInterface
from cif.schemas.decision import DecisionRecommendation


class MonitoringInterface(CIFModuleInterface):
    """Contract for human-in-the-loop feedback ingestion, drift detection, and Stage 2 feedback signaling."""

    @abstractmethod
    def record_human_feedback(
        self,
        recommendation: DecisionRecommendation,
        feedback: dict[str, Any],
    ) -> dict[str, Any]:
        """Log domain expert feedback and generate structured signals for Stage 2 preprocessing."""

    @abstractmethod
    def emit_preprocessing_feedback(self, monitoring_window_id: str) -> dict[str, Any]:
        """Emit validated drift/missingness/schema feedback payload targeting Stage 2."""
