"""Stage 12 Decision Intelligence Service orchestrator implementing DecisionEngineInterface."""

from __future__ import annotations

import time
import uuid
from pathlib import Path
from typing import Any

from cif.causal_estimation.service import CausalEffectEstimationService
from cif.causal_identification.service import CausalIdentificationService
from cif.core.exceptions import DecisionRefusedError, DecisionValidationError
from cif.core.logging import get_logger
from cif.counterfactual_engine.service import CounterfactualInterventionService
from cif.decision_engine.decision_evaluator import DecisionEvaluator
from cif.decision_engine.diagnostics import DecisionDiagnosticsBuilder
from cif.decision_engine.interface import DecisionEngineInterface
from cif.decision_engine.metadata_manager import DecisionMetadataManager
from cif.decision_engine.provenance import DecisionProvenanceBuilder
from cif.decision_engine.registry import DecisionMethodRegistry
from cif.decision_engine.result_manager import DecisionResultManager
from cif.decision_engine.validator import DecisionValidator
from cif.domain_adapters import DomainAdapterRegistry
from cif.evidence_check.service import EvidenceCheckService
from cif.reliability.service import ReliabilityService
from cif.schemas.common import EpistemicStatus, ImplementationStatus, ProvenanceRecord
from cif.schemas.dataset import DecisionStakes, DomainIdentification
from cif.schemas.decision import (
    AbstentionReason,
    DecisionPathway,
    DecisionRecommendation,
    EvidenceAssessment,
)
from cif.schemas.decision_intelligence import (
    DecisionDiagnosticsReport,
    DecisionMethodDescriptor,
    DecisionProblemRequest,
    DecisionResultRecord,
    DecisionSummary,
    DecisionValidationReport,
)
from cif.schemas.uncertainty import UncertaintyInformation

logger = get_logger("decision_engine")


class DecisionIntelligenceService(DecisionEngineInterface):
    """Orchestrates Stage 12 Decision Intelligence evaluations, comparisons, and constrained optimization."""

    def __init__(self, storage_dir: Path) -> None:
        self.storage_dir = storage_dir
        self.registry = DecisionMethodRegistry()
        self.validator = DecisionValidator()
        self.evaluator = DecisionEvaluator()
        self.result_manager = DecisionResultManager(storage_dir)

    @property
    def module_id(self) -> str:
        return "decision_engine"

    @property
    def display_name(self) -> str:
        return "Decision Intelligence Engine"

    @property
    def stage_numbers(self) -> list[int]:
        return [12, 13, 14]

    @property
    def implementation_status(self) -> ImplementationStatus:
        return ImplementationStatus.IMPLEMENTED

    @property
    def algorithmic_capabilities_implemented(self) -> bool:
        return True

    @property
    def planned_phase(self) -> str:
        return "Phase 10"

    def list_methods(self) -> list[DecisionMethodDescriptor]:
        return self.registry.list_methods()

    def execute(self, payload: dict[str, Any]) -> dict[str, Any]:
        """Generic pipeline module bridge."""
        return {
            "module_id": self.module_id,
            "status": "implemented",
            "methods_count": len(self.list_methods()),
            "note": "Use /api/v1/decisions/*, /api/v1/abstention/*, and /api/v1/recommendations/* endpoints.",
        }

    def formulate_decision(
        self,
        evidence: EvidenceAssessment,
        uncertainty: UncertaintyInformation,
        context: dict[str, Any],
    ) -> DecisionRecommendation:
        """Legacy Phase 1 DecisionEngineInterface bridge honoring the Stage 13 safety invariant."""
        domain = context.get("domain") or DomainIdentification(
            domain_type="healthcare",
            adapter_id="cif.domain_adapters.healthcare",
            decision_stakes=DecisionStakes.HIGH,
        )
        req_id = str(context.get("request_id") or f"req-{uuid.uuid4().hex[:8]}")
        rec_id = f"rec-{uuid.uuid4().hex[:8]}"
        prov = ProvenanceRecord(source_id="cif.decision_engine", random_seed=int(context.get("random_seed", 42)))
        if not evidence.evidence_sufficient:
            return DecisionRecommendation(
                recommendation_id=rec_id,
                request_id=req_id,
                domain=domain,
                pathway=DecisionPathway.ABSTAIN_REQUEST_EVIDENCE,
                epistemic_status=EpistemicStatus.ABSTAINED,
                recommended_action=None,
                expected_causal_effect=None,
                uncertainty=uncertainty,
                evidence_assessment=evidence,
                abstention_reasons=[
                    AbstentionReason(
                        code="INSUFFICIENT_EVIDENCE",
                        message="Evidence assessment failed sufficiency criteria; abstaining per Stage 13 safety gate.",
                        required_evidence=evidence.missing_evidence_items or ["Additional validated causal evidence"],
                        suggested_next_steps=["Inspect Stage 13 abstention report and resolve blocking gates."],
                    )
                ],
                explanation_summary="CIF abstained because upstream evidence assessment did not establish sufficiency.",
                human_review_required=True,
                provenance=prov,
            )

        action = str(context.get("recommended_action") or "selected_intervention")
        return DecisionRecommendation(
            recommendation_id=rec_id,
            request_id=req_id,
            domain=domain,
            pathway=DecisionPathway.RECOMMEND,
            epistemic_status=EpistemicStatus.CAUSAL_IDENTIFIED,
            recommended_action=action,
            expected_causal_effect=context.get("expected_causal_effect"),
            uncertainty=uncertainty,
            evidence_assessment=evidence,
            explanation_summary=str(
                context.get("explanation_summary")
                or f"Selected '{action}' under explicit assumptions and passed Stage 13 gates."
            ),
            human_review_required=True,
            provenance=prov,
        )

    def validate_problem(
        self,
        request: DecisionProblemRequest,
        *,
        domain_registry: DomainAdapterRegistry,
        identification_service: CausalIdentificationService,
        estimation_service: CausalEffectEstimationService,
        counterfactual_service: CounterfactualInterventionService,
        reliability_service: ReliabilityService,
        evidence_service: EvidenceCheckService,
    ) -> DecisionValidationReport:
        return self.validator.validate(
            request,
            domain_registry=domain_registry,
            identification_service=identification_service,
            estimation_service=estimation_service,
            counterfactual_service=counterfactual_service,
            reliability_service=reliability_service,
            evidence_service=evidence_service,
        )

    def evaluate_decision(
        self,
        request: DecisionProblemRequest,
        *,
        domain_registry: DomainAdapterRegistry,
        identification_service: CausalIdentificationService,
        estimation_service: CausalEffectEstimationService,
        counterfactual_service: CounterfactualInterventionService,
        reliability_service: ReliabilityService,
        evidence_service: EvidenceCheckService,
        strict_infeasible_refusal: bool = False,
    ) -> DecisionResultRecord:
        t0 = time.perf_counter()
        val = self.validate_problem(
            request,
            domain_registry=domain_registry,
            identification_service=identification_service,
            estimation_service=estimation_service,
            counterfactual_service=counterfactual_service,
            reliability_service=reliability_service,
            evidence_service=evidence_service,
        )
        if not val.valid:
            raise DecisionValidationError(
                "Decision problem failed validation: " + "; ".join(val.errors),
                details=val.model_dump(mode="json"),
            )

        res = self.evaluator.evaluate_options(
            request,
            domain_registry=domain_registry,
            identification_service=identification_service,
            estimation_service=estimation_service,
            counterfactual_service=counterfactual_service,
            reliability_service=reliability_service,
            evidence_service=evidence_service,
        )

        if strict_infeasible_refusal and not res["optimization"].feasible:
            raise DecisionRefusedError(
                res["optimization"].infeasibility_reason or "Decision optimization problem is infeasible.",
                details=res["optimization"].model_dump(mode="json"),
            )

        decision_id = f"dec-{uuid.uuid4().hex[:8]}"
        problem_id = request.decision_problem_id or f"prob-{uuid.uuid4().hex[:8]}"
        diag = DecisionDiagnosticsBuilder.build(
            res["evaluated_options"],
            res["weight_sensitivity"],
            res["upstream_warnings"],
        )

        # Epistemic status reflects actual identification / optimization state honestly
        if not res["optimization"].feasible or diag.missing_causal_evidence_options:
            epistemic = EpistemicStatus.CAUSAL_HYPOTHESIZED
        elif request.identification_id:
            ident = identification_service.get_result(request.identification_id)
            epistemic = (
                EpistemicStatus.CAUSAL_IDENTIFIED
                if ident.is_identifiable
                else EpistemicStatus.CAUSAL_HYPOTHESIZED
            )
        else:
            epistemic = EpistemicStatus.CAUSAL_HYPOTHESIZED

        pref = next((o for o in res["evaluated_options"] if o.option_id == res["preferred_option_id"]), None)
        if pref is not None:
            summary = (
                f"Evaluated {len(res['evaluated_options'])} option(s) ({diag.feasible_options_count} feasible) "
                f"under {request.optimization_objective.value}. Highest-ranked feasible option: '{pref.name}' "
                f"(effect={pref.estimated_effect}, utility={pref.risk_adjusted_utility}). "
                "Requires Stage 13 abstention gate approval before issuing any Stage 14 recommendation."
            )
        else:
            summary = (
                f"Evaluated {len(res['evaluated_options'])} option(s): no feasible optimal option found "
                f"({res['optimization'].infeasibility_reason})."
            )

        all_est_ids = list(
            dict.fromkeys(
                [
                    *request.estimation_ids,
                    *[o.estimation_id for o in request.options if o.estimation_id],
                ]
            )
        )
        all_cf_ids = list(
            dict.fromkeys(
                [
                    *request.counterfactual_run_ids,
                    *[o.counterfactual_run_id for o in request.options if o.counterfactual_run_id],
                ]
            )
        )

        record = DecisionResultRecord(
            decision_id=decision_id,
            decision_problem_id=problem_id,
            name=request.name,
            domain_type=request.domain_type,
            target_population=request.target_population,
            target_outcome=request.target_outcome,
            desired_direction=request.desired_direction,
            decision_horizon=request.decision_horizon,
            methods_used=res["methods_used"],
            epistemic_status=epistemic,
            epistemic_disclaimer=(
                "Decision utilities combine assumption-dependent causal estimates with explicit stakeholder "
                "weights and costs. Higher utility NEVER proves causal validity and NEVER bypasses Stage 13 abstention."
            ),
            summary=summary,
            evaluated_options=res["evaluated_options"],
            preferred_option_id=res["preferred_option_id"],
            second_best_option_id=res["second_best_option_id"],
            baseline_option_id=res["baseline_option_id"],
            utility_documentation=res["utility_documentation"],
            cost_benefit_summary=res["cost_benefit_summary"],
            mcda_summary=res["mcda_summary"],
            weight_sensitivity=res["weight_sensitivity"],
            optimization=res["optimization"],
            risk_summary=res["risk_summary"],
            dataset_id=request.dataset_id,
            graph_id=request.graph_id,
            scm_id=request.scm_id,
            identification_id=request.identification_id,
            estimation_ids=all_est_ids,
            counterfactual_run_ids=all_cf_ids,
            explainability_id=request.explainability_id,
            reliability_id=request.reliability_id,
            evidence_id=request.evidence_id,
            assumptions=res["assumptions"],
            warnings=list(dict.fromkeys([*val.warnings, *val.domain_constraint_flags, *res["warnings"]])),
            limitations=[
                "Observational causal estimates depend on untestable identification and transportability assumptions.",
                "Missing costs or stakeholder ratings are preserved as unavailable rather than invented.",
                "Stage 12 decision evaluation is NOT a recommendation until permitted by Stage 13.",
            ],
            diagnostics=diag,
            configuration=request.model_dump(mode="json"),
            provenance=DecisionProvenanceBuilder.build(request),
            random_seed=request.random_seed,
            library_versions=DecisionProvenanceBuilder.library_versions(),
            execution_duration_ms=round((time.perf_counter() - t0) * 1000.0, 2),
        )
        persisted = self.result_manager.save(record)
        logger.info("Stage 12 decision evaluated", extra={"module_id": self.module_id})
        return persisted

    def get_result(self, decision_id: str) -> DecisionResultRecord:
        return self.result_manager.get(decision_id)

    def get_diagnostics(self, decision_id: str) -> DecisionDiagnosticsReport:
        return self.get_result(decision_id).diagnostics

    def list_results(self) -> list[DecisionSummary]:
        return [DecisionMetadataManager.to_summary(r) for r in self.result_manager.list_all()]
