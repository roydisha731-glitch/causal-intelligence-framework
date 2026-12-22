"""Stage 11: Evidence and Robustness Check Orchestration Service.

Integrates cleanly with upstream Stages 4-10:
- Stage 4/5: CausalDiscoveryService (candidate graphs & CPDAGs)
- Stage 6: CausalIdentificationService (valid adjustment sets & identification provenance)
- Stage 7: CausalEffectEstimationService (persisted estimation artifacts & EstimatorRunner)
- Stage 10: ReliabilityService (upstream reliability & uncertainty findings — never concealed)
"""

from __future__ import annotations

import time
import uuid
from pathlib import Path
from typing import Any

import pandas as pd

from cif.causal_discovery.service import CausalDiscoveryService
from cif.causal_estimation.service import CausalEffectEstimationService
from cif.causal_identification.service import CausalIdentificationService
from cif.core.exceptions import EvidenceRefusedError, EvidenceValidationError
from cif.evidence_check.alternative_adjustment import AlternativeAdjustmentEvaluator
from cif.evidence_check.diagnostics import EvidenceDiagnosticsBuilder
from cif.evidence_check.estimator_comparison import EstimatorRobustnessEvaluator
from cif.evidence_check.evidence_assessment import EvidenceAssessmentOrchestrator
from cif.evidence_check.evidence_gates import EvidenceGateEngine
from cif.evidence_check.graph_robustness import GraphRobustnessEvaluator
from cif.evidence_check.interface import EvidenceCheckInterface
from cif.evidence_check.metadata_manager import EvidenceMetadataManager
from cif.evidence_check.provenance import EvidenceProvenanceBuilder
from cif.evidence_check.refutation_engine import RefutationEngine
from cif.evidence_check.registry import EvidenceMethodRegistry
from cif.evidence_check.result_manager import EvidenceResultManager
from cif.evidence_check.sensitivity_analysis import SensitivityAnalysisOrchestrator
from cif.evidence_check.specification_analysis import SpecificationRobustnessEvaluator
from cif.evidence_check.uncertainty_integration import ReliabilityIntegrationBridge
from cif.evidence_check.validator import EvidenceValidator
from cif.reliability.service import ReliabilityService
from cif.schemas.common import ImplementationStatus
from cif.schemas.decision import EvidenceAssessment
from cif.schemas.evidence import (
    AlternativeAdjustmentRequest,
    BootstrapStabilityRequest,
    EstimatorRobustnessRequest,
    EValueRequest,
    EvidenceDiagnosticsReport,
    EvidenceEvaluationType,
    EvidenceFinding,
    EvidenceMethodDescriptor,
    EvidenceMethodId,
    EvidenceResultRecord,
    EvidenceStatus,
    EvidenceSummary,
    EvidenceValidationReport,
    EvidenceValidationRequest,
    GraphRobustnessRequest,
    IntegratedEvidenceRequest,
    PlaceboOutcomeRequest,
    PlaceboTreatmentRequest,
    RandomCommonCauseRequest,
    RosenbaumBoundsRequest,
    SpecificationRobustnessRequest,
    SubsampleStabilityRequest,
    UnmeasuredConfoundingRequest,
)
from cif.schemas.uncertainty import UncertaintyInformation


class EvidenceCheckService(EvidenceCheckInterface):
    """Production Stage 11 Evidence and Robustness Check Service."""

    def __init__(self, storage_dir: Path) -> None:
        self._storage_dir = Path(storage_dir)
        self._registry = EvidenceMethodRegistry()
        self._validator = EvidenceValidator()
        self._refutation = RefutationEngine()
        self._sensitivity = SensitivityAnalysisOrchestrator()
        self._adj_robust = AlternativeAdjustmentEvaluator()
        self._est_robust = EstimatorRobustnessEvaluator()
        self._graph_robust = GraphRobustnessEvaluator()
        self._spec_robust = SpecificationRobustnessEvaluator()
        self._rel_bridge = ReliabilityIntegrationBridge()
        self._gates = EvidenceGateEngine()
        self._assessment = EvidenceAssessmentOrchestrator(self._gates)
        self._metadata = EvidenceMetadataManager()
        self._provenance = EvidenceProvenanceBuilder()
        self._results = EvidenceResultManager(self._storage_dir)

    # ------------------------------------------------------------------
    # CIFModuleInterface & EvidenceCheckInterface contracts
    # ------------------------------------------------------------------
    @property
    def module_id(self) -> str:
        return "evidence_check"

    @property
    def display_name(self) -> str:
        return "Evidence and Robustness Check"

    @property
    def stage_numbers(self) -> list[int]:
        return [11]

    @property
    def implementation_status(self) -> ImplementationStatus:
        return ImplementationStatus.IMPLEMENTED

    @property
    def planned_phase(self) -> str:
        return "Phase 9"

    def execute(self, payload: dict[str, Any]) -> dict[str, Any]:
        action = payload.get("action", "list_methods")
        if action == "list_methods":
            return {"methods": [m.model_dump(mode="json") for m in self.list_methods()]}
        if action == "list_results":
            return {"results": [r.model_dump(mode="json") for r in self.list_results()]}
        raise EvidenceValidationError(f"Unsupported execute action '{action}' on EvidenceCheckService.")

    def assess_evidence(
        self,
        causal_artifacts: dict[str, Any],
        uncertainty: UncertaintyInformation,
    ) -> EvidenceAssessment:
        """Legacy Phase 1 EvidenceCheckInterface bridge returning structured EvidenceAssessment."""
        status = causal_artifacts.get("overall_status")
        failed = list(causal_artifacts.get("failed_tests", []))
        missing = list(causal_artifacts.get("missing_evidence_items", []))
        sufficient = status in (
            EvidenceStatus.SUPPORTS_ROBUSTNESS_WITHIN_SCOPE.value,
            EvidenceStatus.SUPPORTS_WITH_CAVEATS.value,
        ) and len(failed) == 0
        return EvidenceAssessment(
            evidence_sufficient=sufficient,
            identifiability_verified=bool(causal_artifacts.get("identifiability_verified", False)),
            refutation_tests_passed=bool(causal_artifacts.get("refutation_tests_passed", False)),
            robustness_score=None,  # CIF explicitly refuses unexplained composite scores
            failed_checks=failed,
            missing_evidence_items=missing or ([] if sufficient else ["Resolve failed or missing Stage 11 evidence checks."]),
        )

    # ------------------------------------------------------------------
    # Public API Operations
    # ------------------------------------------------------------------
    def list_methods(self) -> list[EvidenceMethodDescriptor]:
        return self._registry.list_methods()

    def validate_request(
        self,
        request: EvidenceValidationRequest,
        *,
        discovery_service: CausalDiscoveryService,
        identification_service: CausalIdentificationService,
        estimation_service: CausalEffectEstimationService,
        reliability_service: ReliabilityService,
        dataframe_loader: Any,
    ) -> EvidenceValidationReport:
        et = request.evaluation_type
        if request.estimation_id:
            est = estimation_service.get_result(request.estimation_id)
            v = self._validator.validate_estimation_completed(est, et)
            if not v.valid:
                return v
            if et == EvidenceEvaluationType.REFUTATION_PLACEBO_OUTCOME:
                if not request.placebo_outcome_column:
                    return EvidenceValidationReport(
                        valid=False,
                        eligible=False,
                        refusal_reason="placebo_outcome_column is required.",
                        evaluation_type=et,
                        errors=["placebo_outcome_column is required."],
                    )
                df = dataframe_loader(est.dataset_id, est.dataset_version)
                return self._validator.validate_placebo_outcome(
                    PlaceboOutcomeRequest(
                        estimation_id=request.estimation_id,
                        placebo_outcome_column=request.placebo_outcome_column,
                        negative_control_role_confirmed=request.negative_control_role_confirmed,
                        scientific_rationale="validation_probe" if request.negative_control_role_confirmed else "",
                    ),
                    est,
                    df,
                )
        if request.estimation_ids:
            for eid in request.estimation_ids:
                estimation_service.get_result(eid)
        if request.identification_id:
            identification_service.get_result(request.identification_id)
        if request.graph_id:
            discovery_service.get_graph(request.graph_id)
        if request.reliability_id:
            reliability_service.get_result(request.reliability_id)
        return EvidenceValidationReport(valid=True, eligible=True, evaluation_type=et)

    def _persist_single(
        self,
        *,
        started: float,
        eval_type: EvidenceEvaluationType,
        method_id: EvidenceMethodId,
        finding: EvidenceFinding,
        warnings: list[str],
        dataset_ids: list[str],
        graph_id: str | None = None,
        identification_id: str | None = None,
        estimation_ids: list[str] | None = None,
        reliability_id: str | None = None,
        config: dict[str, Any],
        random_seed: int | None = None,
        sign_flip: bool = False,
        field_name: str,
        field_payload: dict[str, Any],
        summary: str,
    ) -> EvidenceResultRecord:
        overall, ep_status, diag = self._assessment.assess(
            [finding],
            sign_flip_detected=sign_flip,
        )
        cfg_hash = self._provenance.hash_config(config)
        kwargs: dict[str, Any] = {field_name: field_payload}
        rec = EvidenceResultRecord(
            evidence_id=f"evd-{uuid.uuid4().hex[:8]}",
            evaluation_type=eval_type,
            methods_used=[method_id],
            overall_status=overall,
            assessment_rule=self._gates.ASSESSMENT_RULE_DESCRIPTION,
            dataset_ids=dataset_ids,
            graph_id=graph_id,
            identification_id=identification_id,
            estimation_ids=list(estimation_ids or []),
            reliability_id=reliability_id,
            epistemic_status=ep_status,
            epistemic_disclaimer=self._provenance.build_disclaimer(eval_type.value),
            summary=summary,
            findings=[finding],
            tested_assumptions=list(finding.assumptions),
            warnings=warnings,
            limitations=list(finding.limitations),
            diagnostics=diag,
            configuration=config,
            provenance=self._provenance.build_lineage(
                evaluation_type=eval_type.value,
                dataset_ids=dataset_ids,
                graph_id=graph_id,
                identification_id=identification_id,
                estimation_ids=estimation_ids,
                reliability_id=reliability_id,
                config_hash=cfg_hash,
            ),
            random_seed=random_seed,
            library_versions=self._metadata.get_library_versions(),
            execution_duration_ms=round((time.perf_counter() - started) * 1000.0, 2),
            **kwargs,
        )
        return self._results.save(rec)

    def run_random_common_cause(
        self,
        request: RandomCommonCauseRequest,
        *,
        estimation_service: CausalEffectEstimationService,
        df: pd.DataFrame,
    ) -> EvidenceResultRecord:
        started = time.perf_counter()
        est = estimation_service.get_result(request.estimation_id)
        val = self._validator.validate_estimation_completed(est, EvidenceEvaluationType.REFUTATION_RANDOM_COMMON_CAUSE)
        if not val.valid:
            raise EvidenceRefusedError(val.refusal_reason or "Random common cause refused.", details=val.model_dump(mode="json"))

        payload, finding, warnings = self._refutation.run_random_common_cause(request, est, df, estimation_service)
        return self._persist_single(
            started=started,
            eval_type=EvidenceEvaluationType.REFUTATION_RANDOM_COMMON_CAUSE,
            method_id=EvidenceMethodId.RANDOM_COMMON_CAUSE_REFUTATION,
            finding=finding,
            warnings=warnings,
            dataset_ids=[est.dataset_id],
            graph_id=est.graph_id,
            identification_id=est.identification_id,
            estimation_ids=[est.estimation_id],
            config=request.model_dump(mode="json"),
            random_seed=request.random_seed,
            sign_flip=finding.status == EvidenceStatus.CONTRADICTORY_EVIDENCE,
            field_name="refutation_results",
            field_payload=payload,
            summary=finding.interpretation,
        )

    def run_placebo_treatment(
        self,
        request: PlaceboTreatmentRequest,
        *,
        estimation_service: CausalEffectEstimationService,
        df: pd.DataFrame,
    ) -> EvidenceResultRecord:
        started = time.perf_counter()
        est = estimation_service.get_result(request.estimation_id)
        val = self._validator.validate_estimation_completed(est, EvidenceEvaluationType.REFUTATION_PLACEBO_TREATMENT)
        if not val.valid:
            raise EvidenceRefusedError(val.refusal_reason or "Placebo treatment refused.", details=val.model_dump(mode="json"))

        payload, finding, warnings = self._refutation.run_placebo_treatment(request, est, df, estimation_service)
        return self._persist_single(
            started=started,
            eval_type=EvidenceEvaluationType.REFUTATION_PLACEBO_TREATMENT,
            method_id=EvidenceMethodId.PLACEBO_TREATMENT_REFUTATION,
            finding=finding,
            warnings=warnings,
            dataset_ids=[est.dataset_id],
            graph_id=est.graph_id,
            identification_id=est.identification_id,
            estimation_ids=[est.estimation_id],
            config=request.model_dump(mode="json"),
            random_seed=request.random_seed,
            field_name="refutation_results",
            field_payload=payload,
            summary=finding.interpretation,
        )

    def run_placebo_outcome(
        self,
        request: PlaceboOutcomeRequest,
        *,
        estimation_service: CausalEffectEstimationService,
        df: pd.DataFrame,
    ) -> EvidenceResultRecord:
        started = time.perf_counter()
        est = estimation_service.get_result(request.estimation_id)
        val_est = self._validator.validate_estimation_completed(est, EvidenceEvaluationType.REFUTATION_PLACEBO_OUTCOME)
        if not val_est.valid:
            raise EvidenceRefusedError(val_est.refusal_reason or "Placebo outcome refused.", details=val_est.model_dump(mode="json"))
        val_nc = self._validator.validate_placebo_outcome(request, est, df)
        if not val_nc.valid:
            raise EvidenceRefusedError(val_nc.refusal_reason or "Placebo outcome refused.", details=val_nc.model_dump(mode="json"))

        payload, finding, warnings = self._refutation.run_placebo_outcome(request, est, df, estimation_service)
        return self._persist_single(
            started=started,
            eval_type=EvidenceEvaluationType.REFUTATION_PLACEBO_OUTCOME,
            method_id=EvidenceMethodId.PLACEBO_OUTCOME_NEGATIVE_CONTROL,
            finding=finding,
            warnings=warnings,
            dataset_ids=[est.dataset_id],
            graph_id=est.graph_id,
            identification_id=est.identification_id,
            estimation_ids=[est.estimation_id],
            config=request.model_dump(mode="json"),
            random_seed=request.random_seed,
            field_name="refutation_results",
            field_payload=payload,
            summary=finding.interpretation,
        )

    def run_subsample_stability(
        self,
        request: SubsampleStabilityRequest,
        *,
        estimation_service: CausalEffectEstimationService,
        df: pd.DataFrame,
    ) -> EvidenceResultRecord:
        started = time.perf_counter()
        est = estimation_service.get_result(request.estimation_id)
        val = self._validator.validate_estimation_completed(est, EvidenceEvaluationType.REFUTATION_SUBSAMPLE)
        if not val.valid:
            raise EvidenceRefusedError(val.refusal_reason or "Subsample stability refused.", details=val.model_dump(mode="json"))

        payload, finding, warnings = self._refutation.run_subsample_stability(request, est, df, estimation_service)
        return self._persist_single(
            started=started,
            eval_type=EvidenceEvaluationType.REFUTATION_SUBSAMPLE,
            method_id=EvidenceMethodId.SUBSAMPLE_STABILITY_REFUTATION,
            finding=finding,
            warnings=warnings,
            dataset_ids=[est.dataset_id],
            graph_id=est.graph_id,
            identification_id=est.identification_id,
            estimation_ids=[est.estimation_id],
            config=request.model_dump(mode="json"),
            random_seed=request.random_seed,
            sign_flip=(payload.get("sign_consistency_rate") or 1.0) < 1.0,
            field_name="refutation_results",
            field_payload=payload,
            summary=finding.interpretation,
        )

    def run_bootstrap_stability(
        self,
        request: BootstrapStabilityRequest,
        *,
        estimation_service: CausalEffectEstimationService,
        df: pd.DataFrame,
    ) -> EvidenceResultRecord:
        started = time.perf_counter()
        est = estimation_service.get_result(request.estimation_id)
        val = self._validator.validate_estimation_completed(est, EvidenceEvaluationType.REFUTATION_BOOTSTRAP)
        if not val.valid:
            raise EvidenceRefusedError(val.refusal_reason or "Bootstrap stability refused.", details=val.model_dump(mode="json"))

        payload, finding, warnings = self._refutation.run_bootstrap_stability(request, est, df, estimation_service)
        return self._persist_single(
            started=started,
            eval_type=EvidenceEvaluationType.REFUTATION_BOOTSTRAP,
            method_id=EvidenceMethodId.BOOTSTRAP_STABILITY_REFUTATION,
            finding=finding,
            warnings=warnings,
            dataset_ids=[est.dataset_id],
            graph_id=est.graph_id,
            identification_id=est.identification_id,
            estimation_ids=[est.estimation_id],
            config=request.model_dump(mode="json"),
            random_seed=request.random_seed,
            sign_flip=(payload.get("sign_consistency_rate") or 1.0) < 1.0,
            field_name="refutation_results",
            field_payload=payload,
            summary=finding.interpretation,
        )

    def run_unmeasured_confounding(
        self,
        request: UnmeasuredConfoundingRequest,
        *,
        estimation_service: CausalEffectEstimationService,
    ) -> EvidenceResultRecord:
        started = time.perf_counter()
        est = estimation_service.get_result(request.estimation_id)
        val = self._validator.validate_estimation_completed(est, EvidenceEvaluationType.SENSITIVITY_UNMEASURED_CONFOUNDING)
        if not val.valid:
            raise EvidenceRefusedError(val.refusal_reason or "Sensitivity analysis refused.", details=val.model_dump(mode="json"))

        payload, finding, warnings = self._sensitivity.run_unmeasured_confounding(request, est)
        return self._persist_single(
            started=started,
            eval_type=EvidenceEvaluationType.SENSITIVITY_UNMEASURED_CONFOUNDING,
            method_id=EvidenceMethodId.PARTIAL_R2_OVB_SENSITIVITY,
            finding=finding,
            warnings=warnings,
            dataset_ids=[est.dataset_id],
            graph_id=est.graph_id,
            identification_id=est.identification_id,
            estimation_ids=[est.estimation_id],
            config=request.model_dump(mode="json"),
            field_name="sensitivity_results",
            field_payload=payload,
            summary=finding.interpretation,
        )

    def run_e_value(
        self,
        request: EValueRequest,
        *,
        estimation_service: CausalEffectEstimationService,
    ) -> EvidenceResultRecord:
        started = time.perf_counter()
        val = self._validator.validate_e_value_request(request)
        if not val.valid:
            raise EvidenceRefusedError(val.refusal_reason or "E-value request refused.", details=val.model_dump(mode="json"))

        dataset_ids: list[str] = []
        est_ids: list[str] = []
        graph_id: str | None = None
        id_id: str | None = None
        if request.estimation_id:
            est = estimation_service.get_result(request.estimation_id)
            dataset_ids = [est.dataset_id]
            est_ids = [est.estimation_id]
            graph_id = est.graph_id
            id_id = est.identification_id

        payload, finding, warnings = self._sensitivity.run_e_value(request)
        return self._persist_single(
            started=started,
            eval_type=EvidenceEvaluationType.SENSITIVITY_E_VALUE,
            method_id=EvidenceMethodId.E_VALUE_SENSITIVITY,
            finding=finding,
            warnings=warnings,
            dataset_ids=dataset_ids,
            graph_id=graph_id,
            identification_id=id_id,
            estimation_ids=est_ids,
            config=request.model_dump(mode="json"),
            field_name="e_value_results",
            field_payload=payload,
            summary=finding.interpretation,
        )

    def run_rosenbaum_bounds(
        self,
        request: RosenbaumBoundsRequest,
        *,
        estimation_service: CausalEffectEstimationService,
    ) -> EvidenceResultRecord:
        started = time.perf_counter()
        dataset_ids: list[str] = []
        est_ids: list[str] = []
        if request.estimation_id:
            est = estimation_service.get_result(request.estimation_id)
            dataset_ids = [est.dataset_id]
            est_ids = [est.estimation_id]

        payload, finding, warnings = self._sensitivity.run_rosenbaum(request)
        return self._persist_single(
            started=started,
            eval_type=EvidenceEvaluationType.SENSITIVITY_ROSENBAUM,
            method_id=EvidenceMethodId.ROSENBAUM_BOUNDS_SENSITIVITY,
            finding=finding,
            warnings=warnings,
            dataset_ids=dataset_ids,
            estimation_ids=est_ids,
            config=request.model_dump(mode="json"),
            field_name="rosenbaum_results",
            field_payload=payload,
            summary=finding.interpretation,
        )

    def run_adjustment_set_robustness(
        self,
        request: AlternativeAdjustmentRequest,
        *,
        estimation_service: CausalEffectEstimationService,
        identification_service: CausalIdentificationService,
        df: pd.DataFrame,
    ) -> EvidenceResultRecord:
        started = time.perf_counter()
        est = estimation_service.get_result(request.estimation_id)
        ident = identification_service.get_result(est.identification_id)
        payload, finding, warnings = self._adj_robust.evaluate(request, est, ident, df, estimation_service)
        return self._persist_single(
            started=started,
            eval_type=EvidenceEvaluationType.ROBUSTNESS_ADJUSTMENT_SETS,
            method_id=EvidenceMethodId.ALTERNATIVE_ADJUSTMENT_SET_ROBUSTNESS,
            finding=finding,
            warnings=warnings,
            dataset_ids=[est.dataset_id],
            graph_id=est.graph_id,
            identification_id=ident.identification_id,
            estimation_ids=[est.estimation_id],
            config=request.model_dump(mode="json"),
            random_seed=request.random_seed,
            sign_flip=bool(payload.get("sign_flip_detected")),
            field_name="adjustment_set_robustness",
            field_payload=payload,
            summary=finding.interpretation,
        )

    def run_estimator_robustness(
        self,
        request: EstimatorRobustnessRequest,
        *,
        estimation_service: CausalEffectEstimationService,
    ) -> EvidenceResultRecord:
        started = time.perf_counter()
        records = [estimation_service.get_result(eid) for eid in request.estimation_ids]
        payload, finding, warnings = self._est_robust.evaluate(request, records)
        dataset_ids = sorted({r.dataset_id for r in records})
        return self._persist_single(
            started=started,
            eval_type=EvidenceEvaluationType.ROBUSTNESS_ESTIMATORS,
            method_id=EvidenceMethodId.ESTIMATOR_ROBUSTNESS_COMPARISON,
            finding=finding,
            warnings=warnings,
            dataset_ids=dataset_ids,
            graph_id=records[0].graph_id if records else None,
            identification_id=records[0].identification_id if records else None,
            estimation_ids=[r.estimation_id for r in records],
            config=request.model_dump(mode="json"),
            sign_flip=bool(payload.get("sign_flip_detected")),
            field_name="estimator_robustness",
            field_payload=payload,
            summary=finding.interpretation,
        )

    def run_graph_robustness(
        self,
        request: GraphRobustnessRequest,
        *,
        discovery_service: CausalDiscoveryService,
        df: pd.DataFrame,
    ) -> EvidenceResultRecord:
        started = time.perf_counter()
        graph = discovery_service.get_graph(request.graph_id)
        payload, finding, warnings = self._graph_robust.evaluate(request, graph, df)
        return self._persist_single(
            started=started,
            eval_type=EvidenceEvaluationType.ROBUSTNESS_GRAPH,
            method_id=EvidenceMethodId.GRAPH_CPDAG_ORIENTATION_ROBUSTNESS,
            finding=finding,
            warnings=warnings,
            dataset_ids=[request.dataset_id],
            graph_id=graph.graph_id,
            config=request.model_dump(mode="json"),
            random_seed=request.random_seed,
            sign_flip=bool(payload.get("sign_flip_across_orientations")),
            field_name="graph_robustness",
            field_payload=payload,
            summary=finding.interpretation,
        )

    def run_specification_robustness(
        self,
        request: SpecificationRobustnessRequest,
        *,
        estimation_service: CausalEffectEstimationService,
        df: pd.DataFrame,
    ) -> EvidenceResultRecord:
        started = time.perf_counter()
        est = estimation_service.get_result(request.estimation_id)
        val = self._validator.validate_estimation_completed(est, EvidenceEvaluationType.ROBUSTNESS_SPECIFICATION)
        if not val.valid:
            raise EvidenceRefusedError(val.refusal_reason or "Specification robustness refused.", details=val.model_dump(mode="json"))

        payload, finding, warnings = self._spec_robust.evaluate(request, est, df, estimation_service)
        return self._persist_single(
            started=started,
            eval_type=EvidenceEvaluationType.ROBUSTNESS_SPECIFICATION,
            method_id=EvidenceMethodId.SPECIFICATION_DATA_ROBUSTNESS,
            finding=finding,
            warnings=warnings,
            dataset_ids=[est.dataset_id],
            graph_id=est.graph_id,
            identification_id=est.identification_id,
            estimation_ids=[est.estimation_id],
            config=request.model_dump(mode="json"),
            random_seed=request.random_seed,
            sign_flip=bool(payload.get("sign_flip_detected")),
            field_name="specification_robustness",
            field_payload=payload,
            summary=finding.interpretation,
        )

    def evaluate_integrated(
        self,
        request: IntegratedEvidenceRequest,
        *,
        discovery_service: CausalDiscoveryService,
        identification_service: CausalIdentificationService,
        estimation_service: CausalEffectEstimationService,
        reliability_service: ReliabilityService,
        dataframe_loader: Any,
    ) -> EvidenceResultRecord:
        """Execute integrated multi-dimensional Stage 11 Evidence & Robustness Assessment."""
        started = time.perf_counter()
        findings: list[EvidenceFinding] = []
        warnings: list[str] = []
        methods_used: list[EvidenceMethodId] = []
        dataset_ids: set[str] = set()
        estimation_ids: list[str] = []
        stage10_warnings: list[str] = []
        sign_flip = False

        ref_results: dict[str, Any] = {}
        sens_results: dict[str, Any] | None = None
        adj_results: dict[str, Any] | None = None
        est_results: dict[str, Any] | None = None
        graph_results: dict[str, Any] | None = None
        spec_results: dict[str, Any] | None = None
        rel_context: dict[str, Any] | None = None

        resolved_graph_id = request.graph_id
        resolved_id_id = request.identification_id

        # 1. Stage 10 Reliability Integration (critical failures NEVER concealed)
        if request.reliability_id:
            rel_rec = reliability_service.get_result(request.reliability_id)
            dataset_ids.update(rel_rec.dataset_ids)
            rel_context, rel_findings, rel_warns = self._rel_bridge.integrate(rel_rec)
            findings.extend(rel_findings)
            stage10_warnings.extend(rel_warns)
            warnings.extend(rel_warns)

        # 2. Primary Stage 7 estimation battery
        primary_est = estimation_service.get_result(request.estimation_id) if request.estimation_id else None
        if primary_est is not None:
            estimation_ids.append(primary_est.estimation_id)
            dataset_ids.add(primary_est.dataset_id)
            resolved_graph_id = resolved_graph_id or primary_est.graph_id
            resolved_id_id = resolved_id_id or primary_est.identification_id
            df_est = dataframe_loader(primary_est.dataset_id, primary_est.dataset_version)

            val_est = self._validator.validate_estimation_completed(
                primary_est, EvidenceEvaluationType.INTEGRATED_EVIDENCE_ASSESSMENT
            )
            if not val_est.valid:
                findings.append(
                    EvidenceFinding(
                        dimension="refutation_tests",
                        test_or_method="estimation_eligibility_guard",
                        input_artifact_references=[primary_est.estimation_id],
                        status=EvidenceStatus.CONTRADICTORY_EVIDENCE,
                        severity="critical",
                        interpretation=val_est.refusal_reason or "Estimation did not complete cleanly.",
                    )
                )
            else:
                if request.run_random_common_cause:
                    p, f, w = self._refutation.run_random_common_cause(
                        RandomCommonCauseRequest(estimation_id=primary_est.estimation_id, n_simulations=3, random_seed=request.random_seed),
                        primary_est,
                        df_est,
                        estimation_service,
                    )
                    ref_results["random_common_cause"] = p
                    findings.append(f)
                    warnings.extend(w)
                    methods_used.append(EvidenceMethodId.RANDOM_COMMON_CAUSE_REFUTATION)

                if request.run_placebo_treatment:
                    p, f, w = self._refutation.run_placebo_treatment(
                        PlaceboTreatmentRequest(estimation_id=primary_est.estimation_id, n_simulations=5, random_seed=request.random_seed),
                        primary_est,
                        df_est,
                        estimation_service,
                    )
                    ref_results["placebo_treatment"] = p
                    findings.append(f)
                    warnings.extend(w)
                    methods_used.append(EvidenceMethodId.PLACEBO_TREATMENT_REFUTATION)

                if request.run_subsample_stability:
                    p, f, w = self._refutation.run_subsample_stability(
                        SubsampleStabilityRequest(estimation_id=primary_est.estimation_id, n_subsamples=5, random_seed=request.random_seed),
                        primary_est,
                        df_est,
                        estimation_service,
                    )
                    ref_results["subsample_stability"] = p
                    findings.append(f)
                    warnings.extend(w)
                    methods_used.append(EvidenceMethodId.SUBSAMPLE_STABILITY_REFUTATION)

                if request.run_unmeasured_confounding:
                    try:
                        p, f, w = self._sensitivity.run_unmeasured_confounding(
                            UnmeasuredConfoundingRequest(
                                estimation_id=primary_est.estimation_id,
                                practical_effect_threshold=request.practical_effect_threshold,
                            ),
                            primary_est,
                        )
                        sens_results = p
                        findings.append(f)
                        warnings.extend(w)
                        methods_used.append(EvidenceMethodId.PARTIAL_R2_OVB_SENSITIVITY)
                    except EvidenceRefusedError as exc:
                        warnings.append(exc.message)

                if request.run_adjustment_set_robustness and resolved_id_id:
                    try:
                        ident = identification_service.get_result(resolved_id_id)
                        if len(ident.valid_adjustment_sets) >= 2:
                            p, f, w = self._adj_robust.evaluate(
                                AlternativeAdjustmentRequest(estimation_id=primary_est.estimation_id, random_seed=request.random_seed),
                                primary_est,
                                ident,
                                df_est,
                                estimation_service,
                            )
                            adj_results = p
                            findings.append(f)
                            warnings.extend(w)
                            sign_flip = sign_flip or bool(p.get("sign_flip_detected"))
                            methods_used.append(EvidenceMethodId.ALTERNATIVE_ADJUSTMENT_SET_ROBUSTNESS)
                    except Exception as exc:
                        warnings.append(f"Adjustment-set robustness skipped: {exc}")

                if request.run_specification_robustness:
                    p, f, w = self._spec_robust.evaluate(
                        SpecificationRobustnessRequest(estimation_id=primary_est.estimation_id, random_seed=request.random_seed),
                        primary_est,
                        df_est,
                        estimation_service,
                    )
                    spec_results = p
                    findings.append(f)
                    warnings.extend(w)
                    sign_flip = sign_flip or bool(p.get("sign_flip_detected"))
                    methods_used.append(EvidenceMethodId.SPECIFICATION_DATA_ROBUSTNESS)

        # 3. Cross-estimator robustness if multiple estimation_ids supplied
        if request.estimation_ids and len(request.estimation_ids) >= 2:
            recs = [estimation_service.get_result(eid) for eid in request.estimation_ids]
            for r in recs:
                dataset_ids.add(r.dataset_id)
                if r.estimation_id not in estimation_ids:
                    estimation_ids.append(r.estimation_id)
            p, f, w = self._est_robust.evaluate(EstimatorRobustnessRequest(estimation_ids=request.estimation_ids), recs)
            est_results = p
            findings.append(f)
            warnings.extend(w)
            sign_flip = sign_flip or bool(p.get("sign_flip_detected"))
            methods_used.append(EvidenceMethodId.ESTIMATOR_ROBUSTNESS_COMPARISON)

        # 4. Graph robustness if graph_id and identification/estimation context exist
        if resolved_graph_id:
            try:
                graph = discovery_service.get_graph(resolved_graph_id)
                ds_for_graph = graph.dataset_id or (next(iter(dataset_ids)) if dataset_ids else None)
                t_name = primary_est.treatment if primary_est else None
                y_name = primary_est.outcome if primary_est else None
                if (not t_name or not y_name) and resolved_id_id:
                    ident_tmp = identification_service.get_result(resolved_id_id)
                    t_name, y_name = ident_tmp.treatment, ident_tmp.outcome
                    ds_for_graph = ds_for_graph or ident_tmp.dataset_id
                if ds_for_graph and t_name and y_name:
                    df_g = dataframe_loader(ds_for_graph, "raw")
                    p, f, w = self._graph_robust.evaluate(
                        GraphRobustnessRequest(
                            graph_id=resolved_graph_id,
                            dataset_id=ds_for_graph,
                            treatment=t_name,
                            outcome=y_name,
                            random_seed=request.random_seed,
                        ),
                        graph,
                        df_g,
                    )
                    graph_results = p
                    findings.append(f)
                    warnings.extend(w)
                    sign_flip = sign_flip or bool(p.get("sign_flip_across_orientations"))
                    methods_used.append(EvidenceMethodId.GRAPH_CPDAG_ORIENTATION_ROBUSTNESS)
            except Exception as exc:
                warnings.append(f"Graph robustness skipped: {exc}")

        overall, ep_status, diag = self._assessment.assess(
            findings,
            expected_dimensions=EvidenceDiagnosticsBuilder.CORE_DIMENSIONS,
            sign_flip_detected=sign_flip,
            stage10_warnings=stage10_warnings,
        )

        cfg = request.model_dump(mode="json")
        tested_assumptions = sorted({a for f in findings for a in f.assumptions})
        record = EvidenceResultRecord(
            evidence_id=f"evd-{uuid.uuid4().hex[:8]}",
            evaluation_type=EvidenceEvaluationType.INTEGRATED_EVIDENCE_ASSESSMENT,
            methods_used=list(dict.fromkeys(methods_used)),
            overall_status=overall,
            assessment_rule=self._gates.ASSESSMENT_RULE_DESCRIPTION,
            dataset_ids=sorted(dataset_ids),
            graph_id=resolved_graph_id,
            identification_id=resolved_id_id,
            estimation_ids=estimation_ids,
            reliability_id=request.reliability_id,
            scm_id=request.scm_id,
            counterfactual_run_id=request.counterfactual_run_id,
            epistemic_status=ep_status,
            epistemic_disclaimer=self._provenance.build_disclaimer("integrated evidence & robustness assessment"),
            summary=(
                f"Integrated Stage 11 evidence assessment across {len(findings)} finding(s): "
                f"overall_status={overall.value}, failed_tests={len(diag.failed_tests)}, "
                f"missing_dimensions={len(diag.dimensions_missing)}."
            ),
            findings=findings,
            refutation_results=ref_results or None,
            sensitivity_results=sens_results,
            adjustment_set_robustness=adj_results,
            estimator_robustness=est_results,
            graph_robustness=graph_results,
            specification_robustness=spec_results,
            stage10_reliability_context=rel_context,
            tested_assumptions=tested_assumptions,
            warnings=warnings,
            limitations=[
                "Passing refutation and sensitivity checks NEVER proves a causal model is true.",
                "Missing evidence dimensions are explicitly recorded and NEVER treated as passing.",
                "Stage 12 Decision Intelligence and Stage 13 full abstention workflow remain unimplemented.",
            ],
            diagnostics=diag,
            configuration=cfg,
            provenance=self._provenance.build_lineage(
                evaluation_type=EvidenceEvaluationType.INTEGRATED_EVIDENCE_ASSESSMENT.value,
                dataset_ids=sorted(dataset_ids),
                graph_id=resolved_graph_id,
                identification_id=resolved_id_id,
                estimation_ids=estimation_ids,
                reliability_id=request.reliability_id,
                scm_id=request.scm_id,
                counterfactual_run_id=request.counterfactual_run_id,
                config_hash=self._provenance.hash_config(cfg),
            ),
            random_seed=request.random_seed,
            library_versions=self._metadata.get_library_versions(),
            execution_duration_ms=round((time.perf_counter() - started) * 1000.0, 2),
        )
        return self._results.save(record)

    def list_results(
        self,
        *,
        evaluation_type: str | None = None,
        overall_status: str | None = None,
    ) -> list[EvidenceSummary]:
        return self._results.list_summaries(
            evaluation_type=evaluation_type,
            overall_status=overall_status,
        )

    def get_result(self, evidence_id: str) -> EvidenceResultRecord:
        return self._results.get(evidence_id)

    def get_diagnostics(self, evidence_id: str) -> EvidenceDiagnosticsReport:
        return self._results.get(evidence_id).diagnostics
