"""Registry of Stage 14 Explainable Decision Recommendation methods."""

from __future__ import annotations

from typing import Any


class RecommendationMethodRegistry:
    """Catalog of Stage 14 explanation and evidence-linked recommendation capabilities."""

    def __init__(self) -> None:
        self._methods: list[dict[str, Any]] = [
            {
                "method_id": "evidence_linked_decision_recommendation",
                "display_name": "Evidence-Linked Explainable Decision Recommendation",
                "assumptions": [
                    "Stage 13 abstention evaluation explicitly returned recommendation_permitted or recommendation_permitted_with_caveats.",
                    "All causal claims link strictly to persisted Stage 4-11 artifacts.",
                ],
                "limitations": [
                    "Outputs are decision-support research analyses, NOT automated professional/medical/financial advice.",
                    "Human review is mandatory prior to operational implementation.",
                ],
            },
            {
                "method_id": "structured_10point_tradeoff_explanation",
                "display_name": "10-Point Causal, Uncertainty & Trade-Off Explanation Builder",
                "assumptions": [
                    "Explicit distinction is preserved across predictive, causal, counterfactual, robustness, utility, and human preferences.",
                ],
                "limitations": [
                    "Never fabricates causal mechanisms or cites feature attribution as causal proof.",
                ],
            },
        ]

    def list_methods(self) -> list[dict[str, Any]]:
        return list(self._methods)
