"""Stage 9: Explainability Engine Orchestration Service.

Integrates through public contracts of:
- Stage 3: PredictiveIntelligenceService (trained models & pipelines)
- Stage 4/5: CausalDiscoveryService (candidate causal graphs)
- Stage 6: CausalIdentificationService (identification results)
- Stage 7: CausalEffectEstimationService (causal effect artifacts — never recomputed)
- Stage 8: CounterfactualInterventionService (SCMs, intervention & counterfactual runs)
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import pandas as pd

from cif.causal_discovery.service import CausalDiscoveryService
from cif.causal_estimation.service import CausalEffectEstimationService
from cif.causal_identification.service import CausalIdentificationService
from cif.core.exceptions import ExplainabilityRefusedError, ExplainabilityValidationError
from cif.counterfactual_engine.service import CounterfactualInterventionService
from cif.explainability.causal_explainer import CausalExplainer
from cif.explainability.counterfactual_explainer import CounterfactualExplainer
from cif.explainability.diagnostics import ExplainabilityDiagnosticsEngine
from cif.explainability.feature_attribution import FeatureAttributionEngine
from cif.explainability.interface import ExplainabilityInterface
from cif.explainability.intervention_explainer import InterventionExplainer
from cif.explainability.mediation_analyzer import MediationAnalyzer
from cif.explainability.metadata_manager import ExplainabilityMetadataManager
from cif.explainability.pathway_analyzer import CausalPathwayAnalyzer
from cif.explainability.predictive_explainer import PredictiveExplainer
from cif.explainability.provenance import ExplainabilityProvenanceBuilder
from cif.explainability.registry import ExplainabilityMethodRegistry
from cif.explainability.result_manager import ExplainabilityResultManager
from cif.explainability.uncertainty import ExplainabilityUncertaintyBuilder
from cif.explainability.validator import ExplainabilityValidator
from cif.predictive_engine.service import PredictiveIntelligenceService
from cif.schemas.common import ImplementationStatus
from cif.schemas.counterfactual import CounterfactualResultRecord, InterventionResultRecord
from cif.schemas.explainability import (
    CausalEffectExplanationRequest,
    CausalGraphExplanationRequest,
    CausalIdentificationExplanationRequest,
    CausalMediationExplanationRequest,
    CausalPathwayExplanationRequest,
    CounterfactualExplanationRequest,
    ExplainabilityMethodDescriptor,
    ExplanationDiagnosticsReport,
    ExplanationResultRecord,
    ExplanationSummary,
    ExplanationType,
    ExplanationValidationReport,
    ExplanationValidationRequest,
    InterventionExplanationRequest,
    PredictiveComparisonReport,
    PredictiveComparisonRequest,
    PredictiveGlobalExplanationRequest,
    PredictiveLocalExplanationRequest,
)
from cif.schemas.prediction import PredictionResult

logger = logging.getLogger(__name__)


class ExplainabilityService(ExplainabilityInterface):
    """Production Stage 9 Explainability Service preserving strict associational vs. causal separation."""

    def __init__(self, storage_dir: Path) -> None:
        self._storage_dir = Path(storage_dir)
        self._registry = ExplainabilityMethodRegistry()
        self._validator = ExplainabilityValidator(self._registry)
        self._diagnostics = ExplainabilityDiagnosticsEngine()
        self._uncertainty = ExplainabilityUncertaintyBuilder()
        self._provenance = ExplainabilityProvenanceBuilder()
        self._metadata = ExplainabilityMetadataManager()
        self._attributions = FeatureAttributionEngine()
        self._pathways = CausalPathwayAnalyzer()
        self._mediation = MediationAnalyzer(self._pathways)

        self._predictive_explainer = PredictiveExplainer(
            registry=self._registry,
            validator=self._validator,
            attribution_engine=self._attributions,
            diagnostics=self._diagnostics,
            uncertainty=self._uncertainty,
            provenance=self._provenance,
            metadata=self._metadata,
        )
        self._causal_explainer = CausalExplainer(
            registry=self._registry,
            validator=self._validator,
            pathway_analyzer=self._pathways,
            mediation_analyzer=self._mediation,
            diagnostics=self._diagnostics,
            uncertainty=self._uncertainty,
            provenance=self._provenance,
            metadata=self._metadata,
        )
        self._intervention_explainer = InterventionExplainer(
            registry=self._registry,
            uncertainty=self._uncertainty,
            provenance=self._provenance,
            metadata=self._metadata,
        )
        self._counterfactual_explainer = CounterfactualExplainer(
            registry=self._registry,
            uncertainty=self._uncertainty,
            provenance=self._provenance,
            metadata=self._metadata,
        )
        self._results = ExplainabilityResultManager(self._storage_dir)

    # ------------------------------------------------------------------
    # CIFModuleInterface properties & methods
    # ------------------------------------------------------------------
    @property
    def module_id(self) -> str:
        return "explainability"

    @property
    def display_name(self) -> str:
        return "Explainability Engine"

    @property
    def stage_numbers(self) -> list[int]:
        return [9]

    @property
    def implementation_status(self) -> ImplementationStatus:
        return ImplementationStatus.IMPLEMENTED

    @property
    def planned_phase(self) -> str:
        return "Phase 7"

    def execute(self, payload: dict[str, Any]) -> dict[str, Any]:
        action = payload.get("action", "list_methods")
        if action == "list_methods":
            return {"methods": [m.model_dump(mode="json") for m in self.list_methods()]}
        if action == "list_results":
            return {"results": [r.model_dump(mode="json") for r in self.list_results()]}
        raise ExplainabilityValidationError(f"Unsupported execute action '{action}' on ExplainabilityService.")

    def synthesize_explanation(
        self,
        predictive_result: PredictionResult | None,
        causal_artifacts: dict[str, Any] | None,
    ) -> dict[str, Any]:
        return {
            "predictive_associational_section": (
                {
                    "epistemic_status": "associational_only",
                    "is_causal_claim": False,
                    "prediction": predictive_result.model_dump(mode="json"),
                    "notice": "Predictive outputs and attributions are associational only and never establish causality.",
                }
                if predictive_result is not None
                else None
            ),
            "causal_structural_section": (
                {
                    "epistemic_status": "causal_hypothesized",
                    "is_causal_claim": True,
                    "artifacts": causal_artifacts,
                    "notice": "Causal explanations are conditional on declared graph, identification, and SCM assumptions.",
                }
                if causal_artifacts is not None
                else None
            ),
        }

    # ------------------------------------------------------------------
    # Public API Methods
    # ------------------------------------------------------------------
    def list_methods(self) -> list[ExplainabilityMethodDescriptor]:
        return self._registry.list_methods()

    def validate_request(
        self,
        request: ExplanationValidationRequest,
        *,
        predictive_service: PredictiveIntelligenceService,
        discovery_service: CausalDiscoveryService,
        identification_service: CausalIdentificationService,
        estimation_service: CausalEffectEstimationService,
        counterfactual_service: CounterfactualInterventionService,
    ) -> ExplanationValidationReport:
        et = request.explanation_type
        if et in (ExplanationType.PREDICTIVE_GLOBAL, ExplanationType.PREDICTIVE_LOCAL):
            if not request.model_id:
                return ExplanationValidationReport(
                    valid=False,
                    eligible=False,
                    refusal_reason="model_id is required to validate a predictive explanation.",
                    explanation_type=et,
                    method=request.method,
                    errors=["model_id is required."],
                )
            model_meta = predictive_service.get_model(request.model_id)
            return self._validator.validate_predictive(et, request.method, model_meta)

        if et == ExplanationType.CAUSAL_GRAPH:
            if not request.graph_id:
                return ExplanationValidationReport(
                    valid=False,
                    eligible=False,
                    refusal_reason="graph_id is required for causal graph explanation.",
                    explanation_type=et,
                    method=request.method,
                    errors=["graph_id is required."],
                )
            graph = discovery_service.get_graph(request.graph_id)
            return self._validator.validate_graph_explanation(graph, request.treatment, request.outcome)

        if et in (ExplanationType.CAUSAL_PATHWAYS, ExplanationType.CAUSAL_MEDIATION):
            if not request.scm_id or not request.treatment or not request.outcome:
                return ExplanationValidationReport(
                    valid=False,
                    eligible=False,
                    refusal_reason="scm_id, treatment, and outcome are required for SCM pathway/mediation explanation.",
                    explanation_type=et,
                    method=request.method,
                    errors=["Missing scm_id, treatment, or outcome."],
                )
            scm = counterfactual_service.get_scm(request.scm_id)
            return self._validator.validate_scm_pathway_or_mediation(
                et, request.method, scm, request.treatment, request.outcome
            )

        if et == ExplanationType.CAUSAL_IDENTIFICATION:
            if not request.identification_id:
                return ExplanationValidationReport(
                    valid=False,
                    eligible=False,
                    refusal_reason="identification_id is required.",
                    explanation_type=et,
                    method=request.method,
                    errors=["identification_id is required."],
                )
            identification_service.get_result(request.identification_id)
            return ExplanationValidationReport(valid=True, eligible=True, explanation_type=et, method=request.method)

        if et == ExplanationType.CAUSAL_EFFECT:
            if not request.estimation_id:
                return ExplanationValidationReport(
                    valid=False,
                    eligible=False,
                    refusal_reason="estimation_id is required.",
                    explanation_type=et,
                    method=request.method,
                    errors=["estimation_id is required."],
                )
            estimation_service.get_result(request.estimation_id)
            return ExplanationValidationReport(valid=True, eligible=True, explanation_type=et, method=request.method)

        if et in (ExplanationType.INTERVENTION, ExplanationType.COUNTERFACTUAL):
            if not request.run_id:
                return ExplanationValidationReport(
                    valid=False,
                    eligible=False,
                    refusal_reason="run_id is required.",
                    explanation_type=et,
                    method=request.method,
                    errors=["run_id is required."],
                )
            run = counterfactual_service.get_run(request.run_id)
            expected = "intervention" if et == ExplanationType.INTERVENTION else "counterfactual"
            if run.run_type != expected:
                msg = f"Run '{request.run_id}' has type '{run.run_type}', expected '{expected}'."
                return ExplanationValidationReport(
                    valid=False,
                    eligible=False,
                    refusal_reason=msg,
                    explanation_type=et,
                    method=request.method,
                    errors=[msg],
                )
            return ExplanationValidationReport(valid=True, eligible=True, explanation_type=et, method=request.method)

        return ExplanationValidationReport(
            valid=False,
            eligible=False,
            refusal_reason=f"Unsupported validation explanation_type '{et.value}'.",
            explanation_type=et,
            method=request.method,
            errors=[f"Unsupported explanation_type '{et.value}'."],
        )

    def explain_predictive_global(
        self,
        request: PredictiveGlobalExplanationRequest,
        *,
        predictive_service: PredictiveIntelligenceService,
        df: pd.DataFrame,
        dataset_schema_hash: str | None = None,
    ) -> ExplanationResultRecord:
        rec = self._predictive_explainer.explain_global(
            request, predictive_service, df, dataset_schema_hash=dataset_schema_hash
        )
        return self._results.save(rec)

    def explain_predictive_local(
        self,
        request: PredictiveLocalExplanationRequest,
        *,
        predictive_service: PredictiveIntelligenceService,
        df: pd.DataFrame,
        dataset_schema_hash: str | None = None,
    ) -> ExplanationResultRecord:
        rec = self._predictive_explainer.explain_local(
            request, predictive_service, df, dataset_schema_hash=dataset_schema_hash
        )
        return self._results.save(rec)

    def compare_predictive_explanations(
        self, request: PredictiveComparisonRequest
    ) -> PredictiveComparisonReport:
        records = [self._results.get(eid) for eid in request.explanation_ids]
        for rec in records:
            if rec.explanation_type not in (ExplanationType.PREDICTIVE_GLOBAL, ExplanationType.PREDICTIVE_LOCAL):
                raise ExplainabilityRefusedError(
                    f"Explanation '{rec.explanation_id}' is type '{rec.explanation_type.value}', not a predictive "
                    "attribution explanation; cannot compare predictive attributions directly with causal explanations."
                )
        return self._predictive_explainer.compare_explanations(records)

    def explain_causal_graph(
        self,
        request: CausalGraphExplanationRequest,
        *,
        discovery_service: CausalDiscoveryService,
        dataset_schema_hash: str | None = None,
    ) -> ExplanationResultRecord:
        graph = discovery_service.get_graph(request.graph_id)
        rec = self._causal_explainer.explain_graph(request, graph, dataset_schema_hash=dataset_schema_hash)
        return self._results.save(rec)

    def explain_causal_identification(
        self,
        request: CausalIdentificationExplanationRequest,
        *,
        identification_service: CausalIdentificationService,
    ) -> ExplanationResultRecord:
        id_result = identification_service.get_result(request.identification_id)
        rec = self._causal_explainer.explain_identification(request, id_result)
        return self._results.save(rec)

    def explain_causal_effect(
        self,
        request: CausalEffectExplanationRequest,
        *,
        estimation_service: CausalEffectEstimationService,
    ) -> ExplanationResultRecord:
        est_result = estimation_service.get_result(request.estimation_id)
        rec = self._causal_explainer.explain_effect(request, est_result)
        return self._results.save(rec)

    def explain_causal_pathways(
        self,
        request: CausalPathwayExplanationRequest,
        *,
        counterfactual_service: CounterfactualInterventionService,
    ) -> ExplanationResultRecord:
        scm = counterfactual_service.get_scm(request.scm_id)
        rec = self._causal_explainer.explain_pathways(request, scm)
        return self._results.save(rec)

    def explain_causal_mediation(
        self,
        request: CausalMediationExplanationRequest,
        *,
        counterfactual_service: CounterfactualInterventionService,
        identification_service: CausalIdentificationService,
    ) -> ExplanationResultRecord:
        scm = counterfactual_service.get_scm(request.scm_id)
        id_id = request.identification_id or scm.identification_id
        identification = identification_service.get_result(id_id) if id_id else None
        rec = self._causal_explainer.explain_mediation(request, scm, identification=identification)
        return self._results.save(rec)

    def explain_intervention(
        self,
        request: InterventionExplanationRequest,
        *,
        counterfactual_service: CounterfactualInterventionService,
    ) -> ExplanationResultRecord:
        run = counterfactual_service.get_run(request.run_id)
        if not isinstance(run, InterventionResultRecord):
            raise ExplainabilityRefusedError(
                f"Run '{request.run_id}' is a '{run.run_type}' run, not a Stage 8 population intervention run. "
                "Use /api/v1/explainability/counterfactual for individual counterfactuals."
            )
        scm = counterfactual_service.get_scm(run.scm_id)
        rec = self._intervention_explainer.explain(request, run, scm)
        return self._results.save(rec)

    def explain_counterfactual(
        self,
        request: CounterfactualExplanationRequest,
        *,
        counterfactual_service: CounterfactualInterventionService,
    ) -> ExplanationResultRecord:
        run = counterfactual_service.get_run(request.run_id)
        if not isinstance(run, CounterfactualResultRecord):
            raise ExplainabilityRefusedError(
                f"Run '{request.run_id}' is a '{run.run_type}' run, not a Stage 8 individual counterfactual run. "
                "Use /api/v1/explainability/intervention for population interventions."
            )
        scm = counterfactual_service.get_scm(run.scm_id)
        rec = self._counterfactual_explainer.explain(request, run, scm)
        return self._results.save(rec)

    def list_results(
        self,
        *,
        explanation_type: str | None = None,
        dataset_id: str | None = None,
    ) -> list[ExplanationSummary]:
        return self._results.list_summaries(explanation_type=explanation_type, dataset_id=dataset_id)

    def get_result(self, explanation_id: str) -> ExplanationResultRecord:
        return self._results.get(explanation_id)

    def get_diagnostics(self, explanation_id: str) -> ExplanationDiagnosticsReport:
        return self._results.get(explanation_id).diagnostics
