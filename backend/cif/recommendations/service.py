"""Stage 14 Explainable Decision Recommendations Service orchestrator."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

from cif.abstention.service import AbstentionService
from cif.causal_estimation.service import CausalEffectEstimationService
from cif.causal_identification.service import CausalIdentificationService
from cif.core.exceptions import AbstentionBlockedError
from cif.core.logging import get_logger
from cif.counterfactual_engine.service import CounterfactualInterventionService
from cif.decision_engine.service import DecisionIntelligenceService
from cif.evidence_check.service import EvidenceCheckService
from cif.explainability.service import ExplainabilityService
from cif.recommendations.recommendation_generator import RecommendationGenerator
from cif.recommendations.registry import RecommendationMethodRegistry
from cif.recommendations.result_manager import RecommendationResultManager
from cif.recommendations.validator import RecommendationGateValidator
from cif.reliability.service import ReliabilityService
from cif.schemas.recommendations import (
    RecommendationExplanation,
    RecommendationGenerateRequest,
    RecommendationResultRecord,
    RecommendationSummary,
    RecommendationValidateRequest,
    RecommendationValidationReport,
)

logger = get_logger("recommendations")


class RecommendationService:
    """Generates explainable Stage 14 recommendations strictly gated by Stage 13 abstention clearance."""

    def __init__(self, storage_dir: Path) -> None:
        self.storage_dir = storage_dir
        self.registry = RecommendationMethodRegistry()
        self.result_manager = RecommendationResultManager(storage_dir)

    def list_methods(self) -> list[dict[str, Any]]:
        return self.registry.list_methods()

    def validate(
        self,
        request: RecommendationValidateRequest,
        *,
        decision_service: DecisionIntelligenceService,
        abstention_service: AbstentionService,
    ) -> RecommendationValidationReport:
        decision = decision_service.get_result(request.decision_id)
        abstention = abstention_service.get_result(request.abstention_id)
        return RecommendationGateValidator.validate(decision, abstention)

    def generate(
        self,
        request: RecommendationGenerateRequest,
        *,
        decision_service: DecisionIntelligenceService,
        abstention_service: AbstentionService,
        identification_service: CausalIdentificationService,
        estimation_service: CausalEffectEstimationService,
        counterfactual_service: CounterfactualInterventionService,
        explainability_service: ExplainabilityService,
        reliability_service: ReliabilityService,
        evidence_service: EvidenceCheckService,
    ) -> RecommendationResultRecord:
        t0 = time.perf_counter()
        decision = decision_service.get_result(request.decision_id)
        abstention = abstention_service.get_result(request.abstention_id)

        val = RecommendationGateValidator.validate(decision, abstention)
        if not val.permitted:
            raise AbstentionBlockedError(
                "Stage 14 recommendation generation BLOCKED by Stage 13 abstention gates: "
                + "; ".join(val.blocking_reasons),
                details=val.model_dump(mode="json"),
            )

        record = RecommendationGenerator.generate(
            request,
            decision=decision,
            abstention=abstention,
            identification_service=identification_service,
            estimation_service=estimation_service,
            counterfactual_service=counterfactual_service,
            explainability_service=explainability_service,
            reliability_service=reliability_service,
            evidence_service=evidence_service,
            started_at=t0,
        )
        persisted = self.result_manager.save(record)
        logger.info("Stage 14 recommendation generated", extra={"module_id": "recommendations"})
        return persisted

    def get_result(self, recommendation_id: str) -> RecommendationResultRecord:
        return self.result_manager.get(recommendation_id)

    def get_explanation(self, recommendation_id: str) -> RecommendationExplanation:
        return self.get_result(recommendation_id).explanation

    def list_results(self, outdated_ids: set[str] | None = None) -> list[RecommendationSummary]:
        outdated = outdated_ids or set()
        return [
            RecommendationSummary(
                recommendation_id=r.recommendation_id,
                decision_id=r.decision_id,
                abstention_id=r.abstention_id,
                domain_type=r.domain_type,
                status=r.status,
                selected_option_name=r.selected_option_name,
                estimated_causal_effect=r.estimated_causal_effect,
                expected_utility=r.expected_utility,
                is_outdated=(r.recommendation_id in outdated),
                generated_at=r.generated_at,
            )
            for r in self.result_manager.list_all()
        ]

    def list_by_decision(self, decision_id: str) -> list[RecommendationResultRecord]:
        return [r for r in self.result_manager.list_all() if r.decision_id == decision_id]
