"""Registry of Stage 15 Human Feedback, Monitoring, and Reassessment methods."""

from __future__ import annotations

from typing import Any


class MonitoringMethodRegistry:
    """Catalog of Stage 15 monitoring, feedback, and Stage 15 -> Stage 2 feedback-loop capabilities."""

    def __init__(self) -> None:
        self._methods: list[dict[str, Any]] = [
            {
                "method_id": "human_feedback_capture",
                "display_name": "Immutable Human Review & Override Feedback Capture",
                "limitations": [
                    "Acceptance does not imply implementation or causal validity; rejection does not automatically invalidate evidence."
                ],
            },
            {
                "method_id": "post_decision_outcome_monitoring",
                "display_name": "Post-Decision Outcome Deviation & Implementation Rate Monitoring",
                "limitations": [
                    "Observed outcome changes are monitoring signals only and NEVER establish causal effects without a valid design."
                ],
            },
            {
                "method_id": "stage10_integrated_distribution_shift_monitoring",
                "display_name": "Stage 10 Integrated Distribution Shift Monitoring",
                "limitations": [
                    "Delegates PSI/Wasserstein/TVD shift detection to Stage 10 without duplicating metrics or auto-retraining."
                ],
            },
            {
                "method_id": "controlled_reassessment_stage2_feedback",
                "display_name": "Controlled Reassessment & Stage 15 -> Stage 2 Feedback Loop",
                "limitations": [
                    "Marks prior recommendations outdated via immutable overlay without mutating original artifacts or raw datasets."
                ],
            },
        ]

    def list_methods(self) -> list[dict[str, Any]]:
        return list(self._methods)
