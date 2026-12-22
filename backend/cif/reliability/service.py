"""Stage 10: Reliability and Uncertainty Evaluation Orchestration Service.

Integrates cleanly with upstream Stage 1-9 public contracts:
- Predictive reliability, calibration (Platt/Isotonic/diagnostics), & aleatoric/epistemic uncertainty
- Causal effect reliability (Stage 6 identification + Stage 7 estimation diagnostics)
- SCM structural reliability & individual/interventional counterfactual reliability (Stage 8)
- Covariate, prior/label, and labeled concept distribution-shift evaluation
- Transparent rule-based reliability gates & 7-component separated uncertainty decomposition
- Immutable artifact persistence under experiments/runs/reliability/<reliability_id>/result.json
"""

from __future__ import annotations

import time
import uuid
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from cif.causal_estimation.service import CausalEffectEstimationService
from cif.causal_identification.service import CausalIdentificationService
from cif.core.exceptions import ReliabilityRefusedError, ReliabilityValidationError
from cif.counterfactual_engine.service import CounterfactualInterventionService
from cif.predictive_engine.service import PredictiveIntelligenceService
from cif.predictive_engine.splitting import split_dataset
from cif.reliability.calibration import CalibrationEvaluator
from cif.reliability.causal_reliability import CausalReliabilityEvaluator
from cif.reliability.counterfactual_reliability import CounterfactualReliabilityEvaluator
from cif.reliability.diagnostics import ReliabilityDiagnosticsBuilder
from cif.reliability.distribution_shift import DistributionShiftEvaluator
from cif.reliability.interface import ReliabilityInterface
from cif.reliability.metadata_manager import ReliabilityMetadataManager
from cif.reliability.overlap_diagnostics import OverlapDiagnosticsAuditor
from cif.reliability.predictive_reliability import PredictiveReliabilityEvaluator
from cif.reliability.provenance import ReliabilityProvenanceBuilder
from cif.reliability.registry import ReliabilityMethodRegistry
from cif.reliability.reliability_gates import ReliabilityGateEngine
from cif.reliability.result_manager import ReliabilityResultManager
from cif.reliability.scm_reliability import SCMReliabilityEvaluator
from cif.reliability.uncertainty_decomposition import UncertaintyDecompositionBuilder
from cif.reliability.uncertainty_evaluator import PredictiveUncertaintyEvaluator
from cif.reliability.validator import ReliabilityValidator
from cif.schemas.common import EpistemicStatus, ImplementationStatus
from cif.schemas.counterfactual import CounterfactualResultRecord
from cif.schemas.predictive import PredictiveTaskType
from cif.schemas.reliability import (
    CalibrationMethodOption,
    CausalReliabilityRequest,
    CounterfactualReliabilityRequest,
    DistributionShiftRequest,
    IntegratedReliabilityRequest,
    PredictiveCalibrationRequest,
    PredictiveReliabilityRequest,
    PredictiveUncertaintyRequest,
    ReliabilityDiagnosticsReport,
    ReliabilityEvaluationType,
    ReliabilityFinding,
    ReliabilityGateStatus,
    ReliabilityMethodDescriptor,
    ReliabilityMethodId,
    ReliabilityResultRecord,
    ReliabilitySummary,
    ReliabilityValidationReport,
    ReliabilityValidationRequest,
    SCMReliabilityRequest,
    UncertaintyComponentEntry,
    UncertaintyComponentType,
)
from cif.schemas.uncertainty import ReliabilityGrade, UncertaintyInformation


class ReliabilityService(ReliabilityInterface):
    """Production Stage 10 Reliability and Uncertainty Evaluation Service."""

    def __init__(self, storage_dir: Path) -> None:
        self._storage_dir = Path(storage_dir)
        self._registry = ReliabilityMethodRegistry()
        self._validator = ReliabilityValidator()
        self._calibration = CalibrationEvaluator()
        self._predictive = PredictiveReliabilityEvaluator(self._calibration)
        self._uncertainty_eval = PredictiveUncertaintyEvaluator()
        self._overlap = OverlapDiagnosticsAuditor()
        self._causal = CausalReliabilityEvaluator(self._overlap)
        self._scm = SCMReliabilityEvaluator()
        self._counterfactual = CounterfactualReliabilityEvaluator()
        self._shift = DistributionShiftEvaluator()
        self._gates = ReliabilityGateEngine()
        self._decomp = UncertaintyDecompositionBuilder()
        self._diagnostics = ReliabilityDiagnosticsBuilder()
        self._metadata = ReliabilityMetadataManager()
        self._provenance = ReliabilityProvenanceBuilder()
        self._results = ReliabilityResultManager(self._storage_dir)

    # ------------------------------------------------------------------
    # CIFModuleInterface & ReliabilityInterface contracts
    # ------------------------------------------------------------------
    @property
    def module_id(self) -> str:
        return "reliability"

    @property
    def display_name(self) -> str:
        return "Reliability and Uncertainty Evaluation"

    @property
    def stage_numbers(self) -> list[int]:
        return [10]

    @property
    def implementation_status(self) -> ImplementationStatus:
        return ImplementationStatus.IMPLEMENTED

    @property
    def planned_phase(self) -> str:
        return "Phase 8"

    def execute(self, payload: dict[str, Any]) -> dict[str, Any]:
        action = payload.get("action", "list_methods")
        if action == "list_methods":
            return {"methods": [m.model_dump(mode="json") for m in self.list_methods()]}
        if action == "list_results":
            return {"results": [r.model_dump(mode="json") for r in self.list_results()]}
        raise ReliabilityValidationError(f"Unsupported execute action '{action}' on ReliabilityService.")

    def evaluate_reliability(self, analysis_artifacts: dict[str, Any]) -> UncertaintyInformation:
        """Legacy Phase 1 ReliabilityInterface bridge returning UncertaintyInformation summary."""
        warnings: list[str] = []
        cal_err = analysis_artifacts.get("ece")
        ess = analysis_artifacts.get("effective_sample_size")
        grade = ReliabilityGrade.INSUFFICIENT
        if analysis_artifacts.get("overall_status") == ReliabilityGateStatus.RELIABLE_WITHIN_EVALUATED_SCOPE.value:
            grade = ReliabilityGrade.HIGH
        elif analysis_artifacts.get("overall_status") == ReliabilityGateStatus.RELIABLE_WITH_CAVEATS.value:
            grade = ReliabilityGrade.MODERATE
        elif analysis_artifacts.get("overall_status") == ReliabilityGateStatus.UNRELIABLE.value:
            grade = ReliabilityGrade.LOW
        if not analysis_artifacts:
            warnings.append("Empty analysis_artifacts passed to evaluate_reliability; graded insufficient.")
        return UncertaintyInformation(
            calibration_error=float(cal_err) if cal_err is not None else None,
            effective_sample_size=int(ess) if ess is not None else None,
            reliability_grade=grade,
            warnings=warnings,
        )

    @staticmethod
    def _load_pipeline(predictive_service: PredictiveIntelligenceService, model_id: str):
        meta = predictive_service.get_model(model_id)
        pipeline = predictive_service.pipelines.get(model_id)
        if pipeline is None:
            pipeline = predictive_service.store.load_pipeline(meta.artifact_path)
        return meta, pipeline

    # ------------------------------------------------------------------
    # Public API Operations
    # ------------------------------------------------------------------
    def list_methods(self) -> list[ReliabilityMethodDescriptor]:
        return self._registry.list_methods()

    def validate_request(
        self,
        request: ReliabilityValidationRequest,
        *,
        predictive_service: PredictiveIntelligenceService,
        identification_service: CausalIdentificationService,
        estimation_service: CausalEffectEstimationService,
        counterfactual_service: CounterfactualInterventionService,
        dataframe_loader: Any,
    ) -> ReliabilityValidationReport:
        et = request.evaluation_type
        if et in (
            ReliabilityEvaluationType.PREDICTIVE_RELIABILITY,
            ReliabilityEvaluationType.PREDICTIVE_CALIBRATION,
            ReliabilityEvaluationType.PREDICTIVE_UNCERTAINTY,
        ):
            if not request.model_id:
                return ReliabilityValidationReport(
                    valid=False,
                    eligible=False,
                    refusal_reason="model_id is required.",
                    evaluation_type=et,
                    errors=["model_id is required."],
                )
            meta = predictive_service.get_model(request.model_id)
            if et == ReliabilityEvaluationType.PREDICTIVE_CALIBRATION:
                cal_val = self._validator.validate_calibration_eligibility(
                    meta, CalibrationMethodOption.NONE_EVALUATE_ONLY
                )
                if not cal_val.valid:
                    return cal_val
            df = dataframe_loader(request.evaluation_dataset_id or meta.dataset_id, meta.dataset_version)
            return self._validator.validate_predictive_dataset(meta, df, evaluation_type=et)

        if et == ReliabilityEvaluationType.CAUSAL_RELIABILITY:
            if not request.estimation_id and not request.identification_id:
                return ReliabilityValidationReport(
                    valid=False,
                    eligible=False,
                    refusal_reason="estimation_id or identification_id is required.",
                    evaluation_type=et,
                    errors=["Missing estimation_id and identification_id."],
                )
            if request.identification_id:
                identification_service.get_result(request.identification_id)
            if request.estimation_id:
                estimation_service.get_result(request.estimation_id)
            return ReliabilityValidationReport(valid=True, eligible=True, evaluation_type=et)

        if et == ReliabilityEvaluationType.SCM_RELIABILITY:
            if not request.scm_id:
                return ReliabilityValidationReport(
                    valid=False,
                    eligible=False,
                    refusal_reason="scm_id is required.",
                    evaluation_type=et,
                    errors=["scm_id is required."],
                )
            counterfactual_service.get_scm(request.scm_id)
            return ReliabilityValidationReport(valid=True, eligible=True, evaluation_type=et)

        if et == ReliabilityEvaluationType.COUNTERFACTUAL_RELIABILITY:
            if not request.run_id:
                return ReliabilityValidationReport(
                    valid=False,
                    eligible=False,
                    refusal_reason="run_id is required.",
                    evaluation_type=et,
                    errors=["run_id is required."],
                )
            counterfactual_service.get_run(request.run_id)
            return ReliabilityValidationReport(valid=True, eligible=True, evaluation_type=et)

        if et == ReliabilityEvaluationType.DISTRIBUTION_SHIFT:
            if not request.reference_dataset_id or not request.evaluation_dataset_id:
                return ReliabilityValidationReport(
                    valid=False,
                    eligible=False,
                    refusal_reason="Both reference_dataset_id and evaluation_dataset_id are required.",
                    evaluation_type=et,
                    errors=["Missing reference_dataset_id or evaluation_dataset_id."],
                )
            ref_df = dataframe_loader(request.reference_dataset_id, "raw")
            eval_df = dataframe_loader(request.evaluation_dataset_id, "raw")
            return self._validator.validate_distribution_shift_pair(ref_df, eval_df)

        return ReliabilityValidationReport(valid=True, eligible=True, evaluation_type=et)

    def evaluate_predictive(
        self,
        request: PredictiveReliabilityRequest,
        *,
        predictive_service: PredictiveIntelligenceService,
        df: pd.DataFrame,
        is_external_eval_dataset: bool,
    ) -> ReliabilityResultRecord:
        started = time.perf_counter()
        meta, pipeline = self._load_pipeline(predictive_service, request.model_id)
        val = self._validator.validate_predictive_dataset(
            meta, df, evaluation_type=ReliabilityEvaluationType.PREDICTIVE_RELIABILITY
        )
        if not val.valid:
            raise ReliabilityRefusedError(val.refusal_reason or "Predictive reliability refused.", details=val.model_dump(mode="json"))

        pred_metrics, cal_metrics, findings, warnings = self._predictive.evaluate(
            pipeline=pipeline,
            meta=meta,
            df=df,
            is_external_eval_dataset=is_external_eval_dataset,
            n_bins=request.n_bins,
            nominal_coverage=request.nominal_coverage,
            thresholds=request.thresholds,
        )
        warnings = list(val.warnings) + warnings
        status, signals = self._gates.evaluate_gate(findings)
        methods = (
            [ReliabilityMethodId.CLASSIFICATION_CALIBRATION_DIAGNOSTICS, ReliabilityMethodId.INTEGRATED_RELIABILITY_GATE]
            if meta.task_type == PredictiveTaskType.CLASSIFICATION
            else [ReliabilityMethodId.REGRESSION_INTERVAL_CALIBRATION, ReliabilityMethodId.INTEGRATED_RELIABILITY_GATE]
        )

        decomp = self._decomp.build(
            {
                UncertaintyComponentType.STATISTICAL: UncertaintyComponentEntry(
                    component=UncertaintyComponentType.STATISTICAL,
                    evaluated=True,
                    available=True,
                    quantified_or_qualitative="quantified",
                    method_used=methods[0].value,
                    available_evidence=f"Evaluated on n={pred_metrics['sample_size']} held-out observations.",
                    result_summary=(
                        f"ECE={pred_metrics.get('ece')}, Brier={pred_metrics.get('brier_score')}"
                        if meta.task_type == PredictiveTaskType.CLASSIFICATION
                        else f"Empirical coverage={pred_metrics.get('empirical_coverage')} vs nominal {request.nominal_coverage}"
                    ),
                    numeric_estimate=pred_metrics.get("ece") if meta.task_type == PredictiveTaskType.CLASSIFICATION else pred_metrics.get("coverage_gap"),
                    limitations=["Finite-sample metric variance increases rapidly for small evaluation splits."],
                ),
                UncertaintyComponentType.MODEL: UncertaintyComponentEntry(
                    component=UncertaintyComponentType.MODEL,
                    evaluated=True,
                    available=True,
                    quantified_or_qualitative="qualitative",
                    method_used="stage3_model_audit",
                    available_evidence=f"Single trained model '{meta.algorithm.value}'.",
                    result_summary="Predictive reliability applies ONLY to this fitted model family; model misspecification remains possible.",
                    limitations=["Run /predictive/uncertainty for bootstrap epistemic variance."],
                ),
                UncertaintyComponentType.IDENTIFICATION: UncertaintyComponentEntry(
                    component=UncertaintyComponentType.IDENTIFICATION,
                    evaluated=False,
                    available=False,
                    quantified_or_qualitative="unavailable",
                    available_evidence="Predictive evaluation has ZERO causal identification.",
                    result_summary="Not applicable/unavailable: predictive accuracy and calibration never identify causal effects.",
                ),
            }
        )

        dataset_ids = sorted({meta.dataset_id, *( [request.evaluation_dataset_id] if request.evaluation_dataset_id else [] )})
        cfg = request.model_dump(mode="json")
        record = ReliabilityResultRecord(
            reliability_id=f"rel-{uuid.uuid4().hex[:8]}",
            evaluation_type=ReliabilityEvaluationType.PREDICTIVE_RELIABILITY,
            methods_used=methods,
            overall_status=status,
            gate_decision_rule=self._gates.DECISION_RULE_DESCRIPTION,
            dataset_ids=dataset_ids,
            model_id=meta.model_id,
            epistemic_status=EpistemicStatus.ASSOCIATIONAL_ONLY,
            epistemic_disclaimer=self._provenance.build_disclaimer(f"predictive model '{meta.model_id}'", is_predictive_only=True),
            summary=(
                f"Predictive reliability for '{meta.model_name}' ({meta.task_type.value}): "
                f"status={status.value} across n={pred_metrics['sample_size']} evaluation samples."
            ),
            findings=findings,
            uncertainty_decomposition=decomp,
            predictive_metrics=pred_metrics,
            calibration_metrics=cal_metrics,
            warnings=warnings,
            limitations=[
                "Predictive accuracy and calibration are strictly associational and NEVER prove causal validity."
            ],
            diagnostics=self._diagnostics.build(findings, signals),
            thresholds_used=request.thresholds,
            configuration=cfg,
            provenance=self._provenance.build_lineage(
                evaluation_type=ReliabilityEvaluationType.PREDICTIVE_RELIABILITY.value,
                dataset_ids=dataset_ids,
                model_id=meta.model_id,
                config_hash=self._provenance.hash_config(cfg),
            ),
            random_seed=request.random_seed,
            library_versions=self._metadata.get_library_versions(),
            execution_duration_ms=round((time.perf_counter() - started) * 1000.0, 2),
        )
        return self._results.save(record)

    def evaluate_calibration(
        self,
        request: PredictiveCalibrationRequest,
        *,
        predictive_service: PredictiveIntelligenceService,
        df: pd.DataFrame,
    ) -> ReliabilityResultRecord:
        started = time.perf_counter()
        meta, pipeline = self._load_pipeline(predictive_service, request.model_id)
        cal_val = self._validator.validate_calibration_eligibility(meta, request.calibration_method)
        if not cal_val.valid:
            raise ReliabilityRefusedError(cal_val.refusal_reason or "Calibration refused.", details=cal_val.model_dump(mode="json"))
        ds_val = self._validator.validate_predictive_dataset(
            meta, df, evaluation_type=ReliabilityEvaluationType.PREDICTIVE_CALIBRATION
        )
        if not ds_val.valid:
            raise ReliabilityRefusedError(ds_val.refusal_reason or "Calibration dataset invalid.", details=ds_val.model_dump(mode="json"))

        splits = split_dataset(
            df,
            feature_columns=meta.feature_columns,
            target_column=meta.target_column,
            task_type=meta.task_type,
            split_config=meta.config.split,
        )
        classes = list(pipeline.classes_)
        warnings = list(cal_val.warnings) + list(ds_val.warnings)
        if len(classes) == 2:
            pos_cls = classes[1]
            y_test_bin = (np.asarray(splits.y_test) == pos_cls).astype(int)
            p_test = pipeline.predict_proba(splits.X_test)[:, 1]
            y_val_bin = (np.asarray(splits.y_val) == pos_cls).astype(int) if splits.y_val is not None and len(splits.y_val) > 0 else None
            p_val = pipeline.predict_proba(splits.X_val)[:, 1] if splits.X_val is not None and len(splits.X_val) > 0 else None
            cal_payload, findings, c_warn = self._calibration.run_calibration(
                y_cal_bin=y_val_bin,
                p_cal=p_val,
                y_eval_bin=y_test_bin,
                p_eval=p_test,
                method=request.calibration_method,
                n_bins=request.n_bins,
                thresholds=request.thresholds,
            )
            warnings.extend(c_warn)
        else:
            cls_to_idx = {c: i for i, c in enumerate(classes)}
            y_idx = np.array([cls_to_idx[v] for v in splits.y_test], dtype=int)
            mc = self._calibration.evaluate_multiclass_top_label(y_idx, pipeline.predict_proba(splits.X_test), n_bins=request.n_bins)
            cal_payload = {"raw_calibration": mc, "recalibrated_calibration": None, "same_split_leakage_warning": False}
            ece = mc["ece"]
            st = (
                ReliabilityGateStatus.INSUFFICIENT_EVIDENCE
                if len(y_idx) < request.thresholds.min_calibration_samples
                else ReliabilityGateStatus.UNRELIABLE
                if ece > request.thresholds.max_ece_caveat
                else ReliabilityGateStatus.RELIABLE_WITH_CAVEATS
                if ece > request.thresholds.max_ece_reliable
                else ReliabilityGateStatus.RELIABLE_WITHIN_EVALUATED_SCOPE
            )
            findings = [
                ReliabilityFinding(
                    dimension="predictive_calibration",
                    status=st,
                    evidence={"top_label_ece": ece, "brier_score": mc["brier_score"], "sample_size": len(y_idx)},
                    threshold_or_criterion=f"ECE <= {request.thresholds.max_ece_reliable} (reliable)",
                    reason=f"Multiclass top-label ECE={ece:.4f}.",
                    severity="critical" if st == ReliabilityGateStatus.UNRELIABLE else ("warning" if st != ReliabilityGateStatus.RELIABLE_WITHIN_EVALUATED_SCOPE else "info"),
                )
            ]

        status, signals = self._gates.evaluate_gate(findings)
        method_id = {
            CalibrationMethodOption.NONE_EVALUATE_ONLY: ReliabilityMethodId.CLASSIFICATION_CALIBRATION_DIAGNOSTICS,
            CalibrationMethodOption.PLATT_SCALING: ReliabilityMethodId.PLATT_SCALING_CALIBRATION,
            CalibrationMethodOption.ISOTONIC_REGRESSION: ReliabilityMethodId.ISOTONIC_REGRESSION_CALIBRATION,
        }[request.calibration_method]

        raw_ece = cal_payload["raw_calibration"]["ece"]
        recal_ece = cal_payload["recalibrated_calibration"]["ece"] if cal_payload.get("recalibrated_calibration") else None
        decomp = self._decomp.build(
            {
                UncertaintyComponentType.STATISTICAL: UncertaintyComponentEntry(
                    component=UncertaintyComponentType.STATISTICAL,
                    evaluated=True,
                    available=True,
                    quantified_or_qualitative="quantified",
                    method_used=method_id.value,
                    available_evidence=f"n={cal_payload['raw_calibration']['sample_size']} held-out test samples.",
                    result_summary=f"Raw ECE={raw_ece}, Recalibrated ECE={recal_ece}, Brier={cal_payload['raw_calibration']['brier_score']}.",
                    numeric_estimate=recal_ece if recal_ece is not None else raw_ece,
                    limitations=["ECE is bin-sensitive and finite-sample biased."],
                ),
                UncertaintyComponentType.METHODOLOGICAL: UncertaintyComponentEntry(
                    component=UncertaintyComponentType.METHODOLOGICAL,
                    evaluated=True,
                    available=True,
                    quantified_or_qualitative="qualitative",
                    method_used=method_id.value,
                    available_evidence=f"Calibration method: {request.calibration_method.value}.",
                    result_summary="Calibration reflects associational probability alignment ONLY; zero causal guarantee.",
                ),
            }
        )

        cfg = request.model_dump(mode="json")
        record = ReliabilityResultRecord(
            reliability_id=f"rel-{uuid.uuid4().hex[:8]}",
            evaluation_type=ReliabilityEvaluationType.PREDICTIVE_CALIBRATION,
            methods_used=[method_id, ReliabilityMethodId.INTEGRATED_RELIABILITY_GATE],
            overall_status=status,
            gate_decision_rule=self._gates.DECISION_RULE_DESCRIPTION,
            dataset_ids=[meta.dataset_id],
            model_id=meta.model_id,
            epistemic_status=EpistemicStatus.ASSOCIATIONAL_ONLY,
            epistemic_disclaimer=self._provenance.build_disclaimer(f"calibration of '{meta.model_id}'", is_predictive_only=True),
            summary=(
                f"Calibration evaluation ({request.calibration_method.value}) for '{meta.model_name}': "
                f"raw ECE={raw_ece:.4f}" + (f", post-calibration ECE={recal_ece:.4f}" if recal_ece is not None else "")
                + f", status={status.value}."
            ),
            findings=findings,
            uncertainty_decomposition=decomp,
            calibration_metrics=cal_payload,
            warnings=warnings,
            limitations=[
                "ECE is not an unbiased or universal calibration metric; inspect Brier score and reliability diagram jointly.",
                "Calibration NEVER establishes causal validity.",
            ],
            diagnostics=self._diagnostics.build(findings, signals),
            thresholds_used=request.thresholds,
            configuration=cfg,
            provenance=self._provenance.build_lineage(
                evaluation_type=ReliabilityEvaluationType.PREDICTIVE_CALIBRATION.value,
                dataset_ids=[meta.dataset_id],
                model_id=meta.model_id,
                config_hash=self._provenance.hash_config(cfg),
            ),
            random_seed=request.random_seed,
            library_versions=self._metadata.get_library_versions(),
            execution_duration_ms=round((time.perf_counter() - started) * 1000.0, 2),
        )
        return self._results.save(record)

    def evaluate_predictive_uncertainty(
        self,
        request: PredictiveUncertaintyRequest,
        *,
        predictive_service: PredictiveIntelligenceService,
        df: pd.DataFrame,
    ) -> ReliabilityResultRecord:
        started = time.perf_counter()
        meta, pipeline = self._load_pipeline(predictive_service, request.model_id)
        val = self._validator.validate_predictive_dataset(
            meta, df, evaluation_type=ReliabilityEvaluationType.PREDICTIVE_UNCERTAINTY
        )
        if not val.valid:
            raise ReliabilityRefusedError(val.refusal_reason or "Predictive uncertainty refused.", details=val.model_dump(mode="json"))

        unc_payload, findings, warnings = self._uncertainty_eval.evaluate(
            pipeline=pipeline,
            meta=meta,
            df=df,
            n_bootstrap=request.n_bootstrap,
            confidence_level=request.confidence_level,
            random_seed=request.random_seed,
            thresholds=request.thresholds,
        )
        warnings = list(val.warnings) + warnings
        status, signals = self._gates.evaluate_gate(findings)

        epi = unc_payload["epistemic_uncertainty"]
        alea = unc_payload["aleatoric_uncertainty"]
        decomp = self._decomp.build(
            {
                UncertaintyComponentType.STATISTICAL: UncertaintyComponentEntry(
                    component=UncertaintyComponentType.STATISTICAL,
                    evaluated=True,
                    available=epi["available"],
                    quantified_or_qualitative="quantified" if epi["available"] else "unavailable",
                    method_used=epi["method"],
                    available_evidence=f"B={unc_payload['n_bootstrap_valid']} bootstrap resamples (seed={request.random_seed}).",
                    result_summary=f"Epistemic bootstrap std={epi['bootstrap_mean_std']}, mean {int(request.confidence_level*100)}% interval width={epi['bootstrap_interval_mean_width']}.",
                    numeric_estimate=epi["bootstrap_mean_std"],
                ),
                UncertaintyComponentType.MODEL: UncertaintyComponentEntry(
                    component=UncertaintyComponentType.MODEL,
                    evaluated=True,
                    available=epi["ensemble_disagreement_available"],
                    quantified_or_qualitative="quantified" if epi["ensemble_disagreement_available"] else "unavailable",
                    method_used="rf_tree_ensemble_disagreement" if epi["ensemble_disagreement_available"] else None,
                    available_evidence=(
                        f"Random Forest inter-tree std={epi['ensemble_disagreement_std']}."
                        if epi["ensemble_disagreement_available"]
                        else f"Ensemble disagreement unavailable for algorithm '{meta.algorithm.value}'."
                    ),
                    result_summary=(
                        f"Inter-tree disagreement std={epi['ensemble_disagreement_std']}."
                        if epi["ensemble_disagreement_available"]
                        else "Unavailable for non-ensemble model (explicitly not fabricated)."
                    ),
                    numeric_estimate=epi["ensemble_disagreement_std"],
                ),
                UncertaintyComponentType.DATA: UncertaintyComponentEntry(
                    component=UncertaintyComponentType.DATA,
                    evaluated=True,
                    available=alea["available"],
                    quantified_or_qualitative="quantified" if alea["available"] else "unavailable",
                    method_used=alea["method"],
                    available_evidence=f"Held-out test split n={unc_payload['n_test']}.",
                    result_summary=f"Aleatoric variability proxy ({alea['method']})={alea['estimate']}.",
                    numeric_estimate=alea["estimate"],
                    limitations=["Confounded with model misspecification if the model is systematically biased."],
                ),
            }
        )

        cfg = request.model_dump(mode="json")
        record = ReliabilityResultRecord(
            reliability_id=f"rel-{uuid.uuid4().hex[:8]}",
            evaluation_type=ReliabilityEvaluationType.PREDICTIVE_UNCERTAINTY,
            methods_used=[
                ReliabilityMethodId.PREDICTIVE_UNCERTAINTY_QUANTIFICATION,
                ReliabilityMethodId.INTEGRATED_RELIABILITY_GATE,
            ],
            overall_status=status,
            gate_decision_rule=self._gates.DECISION_RULE_DESCRIPTION,
            dataset_ids=[meta.dataset_id],
            model_id=meta.model_id,
            epistemic_status=EpistemicStatus.ASSOCIATIONAL_ONLY,
            epistemic_disclaimer=self._provenance.build_disclaimer(f"uncertainty of '{meta.model_id}'", is_predictive_only=True),
            summary=(
                f"Predictive uncertainty for '{meta.model_name}': epistemic_bootstrap_std={epi['bootstrap_mean_std']}, "
                f"aleatoric={alea['estimate']} ({alea['method']}), status={status.value}."
            ),
            findings=findings,
            uncertainty_decomposition=decomp,
            predictive_uncertainty=unc_payload,
            warnings=warnings,
            limitations=[
                "Bootstrap/ensemble uncertainty does not capture unmodeled covariate shift or causal misspecification.",
                "Unavailable uncertainty components are reported explicitly rather than invented.",
            ],
            diagnostics=self._diagnostics.build(findings, signals),
            thresholds_used=request.thresholds,
            configuration=cfg,
            provenance=self._provenance.build_lineage(
                evaluation_type=ReliabilityEvaluationType.PREDICTIVE_UNCERTAINTY.value,
                dataset_ids=[meta.dataset_id],
                model_id=meta.model_id,
                config_hash=self._provenance.hash_config(cfg),
            ),
            random_seed=request.random_seed,
            library_versions=self._metadata.get_library_versions(),
            execution_duration_ms=round((time.perf_counter() - started) * 1000.0, 2),
        )
        return self._results.save(record)

    def evaluate_causal(
        self,
        request: CausalReliabilityRequest,
        *,
        identification_service: CausalIdentificationService,
        estimation_service: CausalEffectEstimationService,
    ) -> ReliabilityResultRecord:
        started = time.perf_counter()
        estimation = estimation_service.get_result(request.estimation_id) if request.estimation_id else None
        id_id = request.identification_id or (estimation.identification_id if estimation else None)
        identification = None
        if id_id:
            try:
                identification = identification_service.get_result(id_id)
            except Exception:
                identification = None

        causal_payload, findings, warnings = self._causal.evaluate(
            identification=identification,
            estimation=estimation,
            thresholds=request.thresholds,
        )
        status, signals = self._gates.evaluate_gate(findings)

        dataset_ids = sorted(
            {
                *( [identification.dataset_id] if identification else [] ),
                *( [estimation.dataset_id] if estimation else [] ),
            }
        )
        decomp = self._decomp.build(
            {
                UncertaintyComponentType.STATISTICAL: UncertaintyComponentEntry(
                    component=UncertaintyComponentType.STATISTICAL,
                    evaluated=estimation is not None,
                    available=estimation is not None and estimation.ate.standard_error is not None,
                    quantified_or_qualitative="quantified" if (estimation and estimation.ate.standard_error is not None) else "unavailable",
                    method_used=estimation.ate.ci_method if estimation else None,
                    available_evidence=f"Stage 7 estimation '{estimation.estimation_id}'." if estimation else "No estimation supplied.",
                    result_summary=(
                        f"ATE={estimation.ate.estimate}, SE={estimation.ate.standard_error}, CI=[{estimation.ate.ci_lower}, {estimation.ate.ci_upper}]."
                        if estimation
                        else "Stage 7 estimation not evaluated."
                    ),
                    numeric_estimate=estimation.ate.standard_error if estimation else None,
                ),
                UncertaintyComponentType.IDENTIFICATION: UncertaintyComponentEntry(
                    component=UncertaintyComponentType.IDENTIFICATION,
                    evaluated=True,
                    available=identification is not None,
                    quantified_or_qualitative="qualitative" if identification else "unavailable",
                    method_used=identification.method.value if identification else None,
                    available_evidence=f"Stage 6 identification '{identification.identification_id}'." if identification else "Missing Stage 6 identification.",
                    result_summary=(
                        f"Identifiable={identification.is_identifiable}, study_design={identification.study_design.value}, "
                        f"unmeasured_confounding_possible={identification.unmeasured_confounding_possible}."
                        if identification
                        else "Identification provenance missing."
                    ),
                    limitations=["Identification uncertainty cannot be eliminated by narrow statistical CIs."],
                ),
                UncertaintyComponentType.DATA: UncertaintyComponentEntry(
                    component=UncertaintyComponentType.DATA,
                    evaluated=estimation is not None,
                    available=estimation is not None,
                    quantified_or_qualitative="quantified" if (estimation and estimation.diagnostics.effective_sample_size is not None) else ("qualitative" if estimation else "unavailable"),
                    method_used="stage7_overlap_ess_balance_audit",
                    available_evidence=f"Sample size={estimation.diagnostics.sample_size}, ESS={estimation.diagnostics.effective_sample_size}." if estimation else "No estimation supplied.",
                    result_summary=(
                        f"Positivity adequate={estimation.diagnostics.propensity_overlap.positivity_adequate}, "
                        f"max |SMD|={estimation.diagnostics.max_abs_smd_after}."
                        if estimation
                        else "Data support not evaluated."
                    ),
                    numeric_estimate=estimation.diagnostics.effective_sample_size if estimation else None,
                ),
                UncertaintyComponentType.METHODOLOGICAL: UncertaintyComponentEntry(
                    component=UncertaintyComponentType.METHODOLOGICAL,
                    evaluated=estimation is not None,
                    available=estimation is not None,
                    quantified_or_qualitative="qualitative" if estimation else "unavailable",
                    method_used=estimation.estimator.value if estimation else None,
                    available_evidence="Estimator functional-form specification.",
                    result_summary=(
                        f"Results depend on '{estimation.estimator.value}' nuisance specification; estimator agreement does NOT prove causality."
                        if estimation
                        else "No estimator evaluated."
                    ),
                ),
            }
        )

        ep_status = (
            EpistemicStatus.ABSTAINED
            if status in (ReliabilityGateStatus.UNRELIABLE, ReliabilityGateStatus.INSUFFICIENT_EVIDENCE)
            else EpistemicStatus.CAUSAL_ESTIMATED_UNVERIFIED
        )
        cfg = request.model_dump(mode="json")
        record = ReliabilityResultRecord(
            reliability_id=f"rel-{uuid.uuid4().hex[:8]}",
            evaluation_type=ReliabilityEvaluationType.CAUSAL_RELIABILITY,
            methods_used=[
                ReliabilityMethodId.CAUSAL_EFFECT_RELIABILITY_AUDIT,
                ReliabilityMethodId.INTEGRATED_RELIABILITY_GATE,
            ],
            overall_status=status,
            gate_decision_rule=self._gates.DECISION_RULE_DESCRIPTION,
            dataset_ids=dataset_ids,
            identification_id=id_id,
            estimation_id=estimation.estimation_id if estimation else None,
            epistemic_status=ep_status,
            epistemic_disclaimer=self._provenance.build_disclaimer(
                f"causal artifact '{estimation.estimation_id if estimation else id_id}'"
            ),
            summary=(
                f"Causal reliability audit ({estimation.estimation_id if estimation else id_id}): "
                f"overall_status={status.value} across {len(findings)} evaluated causal dimension(s)."
            ),
            findings=findings,
            uncertainty_decomposition=decomp,
            causal_reliability=causal_payload,
            warnings=warnings,
            limitations=[
                "Stage 10 evaluates reliability within declared assumptions; Stage 11 refutation/sensitivity bounds remain unimplemented.",
                "Observational causal estimates are NEVER experimentally established.",
            ],
            diagnostics=self._diagnostics.build(findings, signals),
            thresholds_used=request.thresholds,
            configuration=cfg,
            provenance=self._provenance.build_lineage(
                evaluation_type=ReliabilityEvaluationType.CAUSAL_RELIABILITY.value,
                dataset_ids=dataset_ids,
                identification_id=id_id,
                estimation_id=estimation.estimation_id if estimation else None,
                config_hash=self._provenance.hash_config(cfg),
            ),
            library_versions=self._metadata.get_library_versions(),
            execution_duration_ms=round((time.perf_counter() - started) * 1000.0, 2),
        )
        return self._results.save(record)

    def evaluate_scm(
        self,
        request: SCMReliabilityRequest,
        *,
        counterfactual_service: CounterfactualInterventionService,
        df: pd.DataFrame,
    ) -> ReliabilityResultRecord:
        started = time.perf_counter()
        scm = counterfactual_service.get_scm(request.scm_id)
        scm_payload, findings, warnings = self._scm.evaluate(scm, df, request.thresholds)
        status, signals = self._gates.evaluate_gate(findings)

        decomp = self._decomp.build(
            {
                UncertaintyComponentType.STRUCTURAL: UncertaintyComponentEntry(
                    component=UncertaintyComponentType.STRUCTURAL,
                    evaluated=True,
                    available=True,
                    quantified_or_qualitative="quantified",
                    method_used=ReliabilityMethodId.SCM_STRUCTURAL_RELIABILITY_AUDIT.value,
                    available_evidence=f"SCM '{scm.scm_id}' with {len(scm.equations)} linear equations.",
                    result_summary=(
                        f"mean_r2={scm_payload['mean_r_squared']}, max_reproduction_error={scm_payload['max_mean_reproduction_error']}. "
                        "Good fit does NOT prove structural validity."
                    ),
                    numeric_estimate=scm_payload["mean_r_squared"],
                    limitations=scm_payload["unsupported_model_classes"],
                ),
                UncertaintyComponentType.DATA: UncertaintyComponentEntry(
                    component=UncertaintyComponentType.DATA,
                    evaluated=True,
                    available=True,
                    quantified_or_qualitative="quantified",
                    method_used="scm_sample_support",
                    available_evidence=f"Fitted on n={scm.diagnostics.sample_size} rows.",
                    result_summary=f"Sample support n={scm.diagnostics.sample_size}.",
                    numeric_estimate=float(scm.diagnostics.sample_size),
                ),
            }
        )

        cfg = request.model_dump(mode="json")
        record = ReliabilityResultRecord(
            reliability_id=f"rel-{uuid.uuid4().hex[:8]}",
            evaluation_type=ReliabilityEvaluationType.SCM_RELIABILITY,
            methods_used=[
                ReliabilityMethodId.SCM_STRUCTURAL_RELIABILITY_AUDIT,
                ReliabilityMethodId.INTEGRATED_RELIABILITY_GATE,
            ],
            overall_status=status,
            gate_decision_rule=self._gates.DECISION_RULE_DESCRIPTION,
            dataset_ids=[scm.dataset_id],
            identification_id=scm.identification_id,
            scm_id=scm.scm_id,
            epistemic_status=EpistemicStatus.CAUSAL_HYPOTHESIZED,
            epistemic_disclaimer=self._provenance.build_disclaimer(f"SCM '{scm.scm_id}'"),
            summary=(
                f"SCM reliability audit for '{scm.scm_id}': overall_status={status.value}, "
                f"mean R^2={scm_payload['mean_r_squared']}, max_reproduction_error={scm_payload['max_mean_reproduction_error']}."
            ),
            findings=findings,
            uncertainty_decomposition=decomp,
            scm_reliability=scm_payload,
            warnings=warnings,
            limitations=scm_payload["unsupported_model_classes"],
            diagnostics=self._diagnostics.build(findings, signals),
            thresholds_used=request.thresholds,
            configuration=cfg,
            provenance=self._provenance.build_lineage(
                evaluation_type=ReliabilityEvaluationType.SCM_RELIABILITY.value,
                dataset_ids=[scm.dataset_id],
                identification_id=scm.identification_id,
                scm_id=scm.scm_id,
                config_hash=self._provenance.hash_config(cfg),
            ),
            random_seed=scm.random_seed,
            library_versions=self._metadata.get_library_versions(),
            execution_duration_ms=round((time.perf_counter() - started) * 1000.0, 2),
        )
        return self._results.save(record)

    def evaluate_counterfactual(
        self,
        request: CounterfactualReliabilityRequest,
        *,
        counterfactual_service: CounterfactualInterventionService,
    ) -> ReliabilityResultRecord:
        started = time.perf_counter()
        run = counterfactual_service.get_run(request.run_id)
        scm = counterfactual_service.get_scm(run.scm_id)
        cf_payload, findings, warnings = self._counterfactual.evaluate(run, scm, request.thresholds)
        status, signals = self._gates.evaluate_gate(findings)

        is_ind = isinstance(run, CounterfactualResultRecord)
        decomp = self._decomp.build(
            {
                UncertaintyComponentType.STATISTICAL: UncertaintyComponentEntry(
                    component=UncertaintyComponentType.STATISTICAL,
                    evaluated=True,
                    available=run.uncertainty.uncertainty_available,
                    quantified_or_qualitative="quantified" if run.uncertainty.uncertainty_available else "unavailable",
                    method_used=run.uncertainty.uncertainty_method,
                    available_evidence=f"Stage 8 run '{run.run_id}'.",
                    result_summary=(
                        f"SE={run.uncertainty.standard_error}, CI=[{run.uncertainty.ci_lower}, {run.uncertainty.ci_upper}]."
                        if run.uncertainty.uncertainty_available
                        else "Bootstrap uncertainty unavailable."
                    ),
                    numeric_estimate=run.uncertainty.standard_error,
                ),
                UncertaintyComponentType.STRUCTURAL: UncertaintyComponentEntry(
                    component=UncertaintyComponentType.STRUCTURAL,
                    evaluated=True,
                    available=True,
                    quantified_or_qualitative="qualitative",
                    method_used=ReliabilityMethodId.COUNTERFACTUAL_RELIABILITY_AUDIT.value,
                    available_evidence=f"SCM '{scm.scm_id}' ({run.run_type}).",
                    result_summary=(
                        "Individual counterfactual depends on exact abduction, noise invariance, and linear ANM equations (NEVER observed)."
                        if is_ind
                        else "Population do-operator intervention depends on graph correctness and linear ANM equations."
                    ),
                ),
                UncertaintyComponentType.DATA: UncertaintyComponentEntry(
                    component=UncertaintyComponentType.DATA,
                    evaluated=True,
                    available=True,
                    quantified_or_qualitative="qualitative",
                    method_used="intervention_support_check",
                    available_evidence=f"Extrapolation detected={run.diagnostics.extrapolation_detected}.",
                    result_summary=(
                        f"Out-of-range variables: {cf_payload['out_of_observed_range_variables'] or ['none']}."
                    ),
                ),
            }
        )

        cfg = request.model_dump(mode="json")
        record = ReliabilityResultRecord(
            reliability_id=f"rel-{uuid.uuid4().hex[:8]}",
            evaluation_type=ReliabilityEvaluationType.COUNTERFACTUAL_RELIABILITY,
            methods_used=[
                ReliabilityMethodId.COUNTERFACTUAL_RELIABILITY_AUDIT,
                ReliabilityMethodId.INTEGRATED_RELIABILITY_GATE,
            ],
            overall_status=status,
            gate_decision_rule=self._gates.DECISION_RULE_DESCRIPTION,
            dataset_ids=[run.dataset_id],
            identification_id=run.identification_id,
            scm_id=scm.scm_id,
            counterfactual_run_id=run.run_id,
            epistemic_status=run.epistemic_status,
            epistemic_disclaimer=self._provenance.build_disclaimer(f"Stage 8 {run.run_type} run '{run.run_id}'"),
            summary=(
                f"Counterfactual/intervention reliability audit ({run.run_type} '{run.run_id}'): "
                f"overall_status={status.value}, extrapolation_detected={run.diagnostics.extrapolation_detected}."
            ),
            findings=findings,
            uncertainty_decomposition=decomp,
            counterfactual_reliability=cf_payload,
            warnings=warnings,
            limitations=[
                "Model-generated counterfactuals are NEVER observed facts.",
                "Individual counterfactuals require stronger untestable assumptions than population-level interventions.",
            ],
            diagnostics=self._diagnostics.build(findings, signals),
            thresholds_used=request.thresholds,
            configuration=cfg,
            provenance=self._provenance.build_lineage(
                evaluation_type=ReliabilityEvaluationType.COUNTERFACTUAL_RELIABILITY.value,
                dataset_ids=[run.dataset_id],
                identification_id=run.identification_id,
                scm_id=scm.scm_id,
                counterfactual_run_id=run.run_id,
                config_hash=self._provenance.hash_config(cfg),
            ),
            random_seed=run.random_seed,
            library_versions=self._metadata.get_library_versions(),
            execution_duration_ms=round((time.perf_counter() - started) * 1000.0, 2),
        )
        return self._results.save(record)

    def evaluate_distribution_shift(
        self,
        request: DistributionShiftRequest,
        *,
        ref_df: pd.DataFrame,
        eval_df: pd.DataFrame,
        predictive_service: PredictiveIntelligenceService,
    ) -> ReliabilityResultRecord:
        started = time.perf_counter()
        val = self._validator.validate_distribution_shift_pair(
            ref_df,
            eval_df,
            feature_columns=request.feature_columns,
            target_column=request.target_column,
        )
        if not val.valid:
            raise ReliabilityRefusedError(val.refusal_reason or "Distribution shift evaluation refused.", details=val.model_dump(mode="json"))

        model_meta, model_pipeline = (
            self._load_pipeline(predictive_service, request.model_id)
            if request.model_id
            else (None, None)
        )
        shift_payload, findings, warnings = self._shift.evaluate(
            ref_df=ref_df,
            eval_df=eval_df,
            reference_dataset_id=request.reference_dataset_id,
            evaluation_dataset_id=request.evaluation_dataset_id,
            feature_columns=request.feature_columns,
            target_column=request.target_column,
            model_meta=model_meta,
            model_pipeline=model_pipeline,
            n_psi_bins=request.n_psi_bins,
            thresholds=request.thresholds,
        )
        warnings = list(val.warnings) + warnings
        status, signals = self._gates.evaluate_gate(findings)

        decomp = self._decomp.build(
            {
                UncertaintyComponentType.DISTRIBUTION_SHIFT: UncertaintyComponentEntry(
                    component=UncertaintyComponentType.DISTRIBUTION_SHIFT,
                    evaluated=True,
                    available=True,
                    quantified_or_qualitative="quantified",
                    method_used=ReliabilityMethodId.DISTRIBUTION_SHIFT_EVALUATOR.value,
                    available_evidence=f"Ref '{request.reference_dataset_id}' (n={len(ref_df)}) vs Eval '{request.evaluation_dataset_id}' (n={len(eval_df)}).",
                    result_summary=f"max PSI={shift_payload['max_psi']}, max categorical TVD={shift_payload['max_categorical_tvd']}, concept_drift_evaluated={shift_payload['concept_drift']['evaluated']}.",
                    numeric_estimate=shift_payload["max_psi"],
                    limitations=[
                        "Distribution similarity does NOT prove causal transportability.",
                        "Unlabeled evaluation data cannot detect concept drift.",
                    ],
                ),
                UncertaintyComponentType.DATA: UncertaintyComponentEntry(
                    component=UncertaintyComponentType.DATA,
                    evaluated=True,
                    available=True,
                    quantified_or_qualitative="quantified",
                    method_used="missingness_delta_audit",
                    available_evidence="Per-feature missing rate comparison.",
                    result_summary=f"Max missingness rate delta={shift_payload['max_missing_rate_delta']}.",
                    numeric_estimate=shift_payload["max_missing_rate_delta"],
                ),
            }
        )

        dataset_ids = [request.reference_dataset_id, request.evaluation_dataset_id]
        cfg = request.model_dump(mode="json")
        record = ReliabilityResultRecord(
            reliability_id=f"rel-{uuid.uuid4().hex[:8]}",
            evaluation_type=ReliabilityEvaluationType.DISTRIBUTION_SHIFT,
            methods_used=[
                ReliabilityMethodId.DISTRIBUTION_SHIFT_EVALUATOR,
                ReliabilityMethodId.INTEGRATED_RELIABILITY_GATE,
            ],
            overall_status=status,
            gate_decision_rule=self._gates.DECISION_RULE_DESCRIPTION,
            dataset_ids=dataset_ids,
            model_id=request.model_id,
            epistemic_status=EpistemicStatus.ASSOCIATIONAL_ONLY,
            epistemic_disclaimer=self._provenance.build_disclaimer(
                f"distribution shift '{request.reference_dataset_id}' -> '{request.evaluation_dataset_id}'",
                is_predictive_only=True,
            ),
            summary=(
                f"Distribution shift audit ({request.reference_dataset_id} -> {request.evaluation_dataset_id}): "
                f"max PSI={shift_payload['max_psi']:.3f}, max TVD={shift_payload['max_categorical_tvd']:.3f}, "
                f"overall_status={status.value}."
            ),
            findings=findings,
            uncertainty_decomposition=decomp,
            distribution_shift=shift_payload,
            warnings=warnings,
            limitations=[
                "Low covariate shift does NOT establish causal transportability.",
                "Models are NOT automatically retrained and datasets are NOT mutated.",
            ],
            diagnostics=self._diagnostics.build(findings, signals),
            thresholds_used=request.thresholds,
            configuration=cfg,
            provenance=self._provenance.build_lineage(
                evaluation_type=ReliabilityEvaluationType.DISTRIBUTION_SHIFT.value,
                dataset_ids=dataset_ids,
                model_id=request.model_id,
                config_hash=self._provenance.hash_config(cfg),
            ),
            library_versions=self._metadata.get_library_versions(),
            execution_duration_ms=round((time.perf_counter() - started) * 1000.0, 2),
        )
        return self._results.save(record)

    def evaluate_integrated(
        self,
        request: IntegratedReliabilityRequest,
        *,
        predictive_service: PredictiveIntelligenceService,
        identification_service: CausalIdentificationService,
        estimation_service: CausalEffectEstimationService,
        counterfactual_service: CounterfactualInterventionService,
        dataframe_loader: Any,
    ) -> ReliabilityResultRecord:
        """Execute integrated multi-stage reliability evaluation without collapsing unlike uncertainties."""
        started = time.perf_counter()
        all_findings: list[ReliabilityFinding] = []
        all_warnings: list[str] = []
        methods_used: list[ReliabilityMethodId] = []
        dataset_ids: set[str] = set()
        decomp_overrides: dict[UncertaintyComponentType, UncertaintyComponentEntry] = {}

        pred_metrics: dict[str, Any] | None = None
        cal_metrics: dict[str, Any] | None = None
        pred_unc: dict[str, Any] | None = None
        causal_rel: dict[str, Any] | None = None
        scm_rel: dict[str, Any] | None = None
        cf_rel: dict[str, Any] | None = None
        shift_rel: dict[str, Any] | None = None

        # 1. Predictive reliability + uncertainty
        if request.model_id:
            meta, pipeline = self._load_pipeline(predictive_service, request.model_id)
            dataset_ids.add(meta.dataset_id)
            df_m = dataframe_loader(meta.dataset_id, meta.dataset_version)
            pm, cm, pf, pw = self._predictive.evaluate(
                pipeline=pipeline,
                meta=meta,
                df=df_m,
                is_external_eval_dataset=False,
                n_bins=10,
                nominal_coverage=request.confidence_level,
                thresholds=request.thresholds,
            )
            pred_metrics, cal_metrics = pm, cm
            all_findings.extend(pf)
            all_warnings.extend(pw)
            methods_used.append(
                ReliabilityMethodId.CLASSIFICATION_CALIBRATION_DIAGNOSTICS
                if meta.task_type == PredictiveTaskType.CLASSIFICATION
                else ReliabilityMethodId.REGRESSION_INTERVAL_CALIBRATION
            )

            pu, uf, uw = self._uncertainty_eval.evaluate(
                pipeline=pipeline,
                meta=meta,
                df=df_m,
                n_bootstrap=request.n_bootstrap,
                confidence_level=request.confidence_level,
                random_seed=request.random_seed,
                thresholds=request.thresholds,
            )
            pred_unc = pu
            all_findings.extend(uf)
            all_warnings.extend(uw)
            methods_used.append(ReliabilityMethodId.PREDICTIVE_UNCERTAINTY_QUANTIFICATION)
            decomp_overrides[UncertaintyComponentType.STATISTICAL] = UncertaintyComponentEntry(
                component=UncertaintyComponentType.STATISTICAL,
                evaluated=True,
                available=pu["epistemic_uncertainty"]["available"],
                quantified_or_qualitative="quantified" if pu["epistemic_uncertainty"]["available"] else "unavailable",
                method_used=pu["epistemic_uncertainty"]["method"],
                available_evidence=f"Predictive model '{meta.model_id}' bootstrap B={pu['n_bootstrap_valid']}.",
                result_summary=f"Predictive bootstrap epistemic std={pu['epistemic_uncertainty']['bootstrap_mean_std']}.",
                numeric_estimate=pu["epistemic_uncertainty"]["bootstrap_mean_std"],
            )
            decomp_overrides[UncertaintyComponentType.MODEL] = UncertaintyComponentEntry(
                component=UncertaintyComponentType.MODEL,
                evaluated=True,
                available=True,
                quantified_or_qualitative="quantified" if pu["epistemic_uncertainty"]["ensemble_disagreement_available"] else "qualitative",
                method_used=meta.algorithm.value,
                available_evidence=f"Model '{meta.model_id}' ({meta.algorithm.value}).",
                result_summary="Model-family uncertainty audited; predictive accuracy never implies causal validity.",
                numeric_estimate=pu["epistemic_uncertainty"]["ensemble_disagreement_std"],
            )
            decomp_overrides[UncertaintyComponentType.DATA] = UncertaintyComponentEntry(
                component=UncertaintyComponentType.DATA,
                evaluated=True,
                available=pu["aleatoric_uncertainty"]["available"],
                quantified_or_qualitative="quantified" if pu["aleatoric_uncertainty"]["available"] else "unavailable",
                method_used=pu["aleatoric_uncertainty"]["method"],
                available_evidence=f"Held-out test split n={pu['n_test']}.",
                result_summary=f"Aleatoric variability proxy={pu['aleatoric_uncertainty']['estimate']}.",
                numeric_estimate=pu["aleatoric_uncertainty"]["estimate"],
            )

        # 2. Causal identification & estimation reliability
        resolved_id_id = request.identification_id
        if request.estimation_id or request.identification_id:
            est = estimation_service.get_result(request.estimation_id) if request.estimation_id else None
            resolved_id_id = request.identification_id or (est.identification_id if est else None)
            ident = None
            if resolved_id_id:
                try:
                    ident = identification_service.get_result(resolved_id_id)
                except Exception:
                    ident = None
            if ident:
                dataset_ids.add(ident.dataset_id)
            if est:
                dataset_ids.add(est.dataset_id)
            cr, cf, cw = self._causal.evaluate(
                identification=ident,
                estimation=est,
                thresholds=request.thresholds,
            )
            causal_rel = cr
            all_findings.extend(cf)
            all_warnings.extend(cw)
            methods_used.append(ReliabilityMethodId.CAUSAL_EFFECT_RELIABILITY_AUDIT)
            decomp_overrides[UncertaintyComponentType.IDENTIFICATION] = UncertaintyComponentEntry(
                component=UncertaintyComponentType.IDENTIFICATION,
                evaluated=True,
                available=ident is not None,
                quantified_or_qualitative="qualitative" if ident else "unavailable",
                method_used=ident.method.value if ident else None,
                available_evidence=f"Stage 6 identification '{resolved_id_id}'.",
                result_summary=(
                    f"Identifiable={ident.is_identifiable}, unmeasured_confounding_possible={ident.unmeasured_confounding_possible}."
                    if ident
                    else "Identification record unavailable."
                ),
            )
            decomp_overrides[UncertaintyComponentType.METHODOLOGICAL] = UncertaintyComponentEntry(
                component=UncertaintyComponentType.METHODOLOGICAL,
                evaluated=True,
                available=True,
                quantified_or_qualitative="qualitative",
                method_used=est.estimator.value if est else (ident.method.value if ident else "causal_audit"),
                available_evidence="Stage 6/7 causal estimator specification.",
                result_summary="Causal estimates depend on functional-form and identification assumptions.",
            )

        # 3. SCM reliability
        if request.scm_id:
            scm = counterfactual_service.get_scm(request.scm_id)
            dataset_ids.add(scm.dataset_id)
            df_scm = dataframe_loader(scm.dataset_id, scm.dataset_version)
            sr, sf, sw = self._scm.evaluate(scm, df_scm, request.thresholds)
            scm_rel = sr
            all_findings.extend(sf)
            all_warnings.extend(sw)
            methods_used.append(ReliabilityMethodId.SCM_STRUCTURAL_RELIABILITY_AUDIT)
            decomp_overrides[UncertaintyComponentType.STRUCTURAL] = UncertaintyComponentEntry(
                component=UncertaintyComponentType.STRUCTURAL,
                evaluated=True,
                available=True,
                quantified_or_qualitative="quantified",
                method_used=ReliabilityMethodId.SCM_STRUCTURAL_RELIABILITY_AUDIT.value,
                available_evidence=f"SCM '{scm.scm_id}' linear ANM diagnostics.",
                result_summary=f"mean R^2={sr['mean_r_squared']}, max_reproduction_error={sr['max_mean_reproduction_error']}.",
                numeric_estimate=sr["mean_r_squared"],
            )

        # 4. Counterfactual / intervention reliability
        if request.run_id:
            run = counterfactual_service.get_run(request.run_id)
            scm_run = counterfactual_service.get_scm(run.scm_id)
            dataset_ids.add(run.dataset_id)
            cfr, cff, cfw = self._counterfactual.evaluate(run, scm_run, request.thresholds)
            cf_rel = cfr
            all_findings.extend(cff)
            all_warnings.extend(cfw)
            methods_used.append(ReliabilityMethodId.COUNTERFACTUAL_RELIABILITY_AUDIT)
            if UncertaintyComponentType.STRUCTURAL not in decomp_overrides:
                decomp_overrides[UncertaintyComponentType.STRUCTURAL] = UncertaintyComponentEntry(
                    component=UncertaintyComponentType.STRUCTURAL,
                    evaluated=True,
                    available=True,
                    quantified_or_qualitative="qualitative",
                    method_used=ReliabilityMethodId.COUNTERFACTUAL_RELIABILITY_AUDIT.value,
                    available_evidence=f"Stage 8 {run.run_type} run '{run.run_id}'.",
                    result_summary=f"Extrapolation detected={run.diagnostics.extrapolation_detected}.",
                )

        # 5. Distribution shift
        if request.reference_dataset_id and request.evaluation_dataset_id:
            ref_df = dataframe_loader(request.reference_dataset_id, "raw")
            eval_df = dataframe_loader(request.evaluation_dataset_id, "raw")
            dataset_ids.update([request.reference_dataset_id, request.evaluation_dataset_id])
            m_meta, m_pipe = (
                self._load_pipeline(predictive_service, request.model_id)
                if request.model_id
                else (None, None)
            )
            sh_r, sh_f, sh_w = self._shift.evaluate(
                ref_df=ref_df,
                eval_df=eval_df,
                reference_dataset_id=request.reference_dataset_id,
                evaluation_dataset_id=request.evaluation_dataset_id,
                feature_columns=None,
                target_column=m_meta.target_column if m_meta else None,
                model_meta=m_meta,
                model_pipeline=m_pipe,
                n_psi_bins=10,
                thresholds=request.thresholds,
            )
            shift_rel = sh_r
            all_findings.extend(sh_f)
            all_warnings.extend(sh_w)
            methods_used.append(ReliabilityMethodId.DISTRIBUTION_SHIFT_EVALUATOR)
            decomp_overrides[UncertaintyComponentType.DISTRIBUTION_SHIFT] = UncertaintyComponentEntry(
                component=UncertaintyComponentType.DISTRIBUTION_SHIFT,
                evaluated=True,
                available=True,
                quantified_or_qualitative="quantified",
                method_used=ReliabilityMethodId.DISTRIBUTION_SHIFT_EVALUATOR.value,
                available_evidence=f"'{request.reference_dataset_id}' vs '{request.evaluation_dataset_id}'.",
                result_summary=f"max PSI={sh_r['max_psi']}, max TVD={sh_r['max_categorical_tvd']}.",
                numeric_estimate=sh_r["max_psi"],
            )

        methods_used.append(ReliabilityMethodId.INTEGRATED_RELIABILITY_GATE)
        status, signals = self._gates.evaluate_gate(all_findings)
        decomp = self._decomp.build(decomp_overrides)

        has_causal = any([request.identification_id, request.estimation_id, request.scm_id, request.run_id])
        ep_status = (
            EpistemicStatus.ASSOCIATIONAL_ONLY
            if not has_causal
            else (
                EpistemicStatus.ABSTAINED
                if status in (ReliabilityGateStatus.UNRELIABLE, ReliabilityGateStatus.INSUFFICIENT_EVIDENCE)
                else EpistemicStatus.CAUSAL_ESTIMATED_UNVERIFIED
            )
        )

        cfg = request.model_dump(mode="json")
        record = ReliabilityResultRecord(
            reliability_id=f"rel-{uuid.uuid4().hex[:8]}",
            evaluation_type=ReliabilityEvaluationType.INTEGRATED_RELIABILITY,
            methods_used=methods_used,
            overall_status=status,
            gate_decision_rule=self._gates.DECISION_RULE_DESCRIPTION,
            dataset_ids=sorted(dataset_ids),
            model_id=request.model_id,
            identification_id=resolved_id_id,
            estimation_id=request.estimation_id,
            scm_id=request.scm_id,
            counterfactual_run_id=request.run_id,
            epistemic_status=ep_status,
            epistemic_disclaimer=self._provenance.build_disclaimer(
                "integrated multi-stage reliability evaluation", is_predictive_only=not has_causal
            ),
            summary=(
                f"Integrated Stage 10 reliability evaluation across {len(all_findings)} finding(s): "
                f"overall_status={status.value} (critical failures={sum(1 for f in all_findings if f.severity == 'critical')})."
            ),
            findings=all_findings,
            uncertainty_decomposition=decomp,
            predictive_metrics=pred_metrics,
            calibration_metrics=cal_metrics,
            predictive_uncertainty=pred_unc,
            causal_reliability=causal_rel,
            scm_reliability=scm_rel,
            counterfactual_reliability=cf_rel,
            distribution_shift=shift_rel,
            warnings=all_warnings,
            limitations=[
                "Individual dimensions are preserved separately; no hidden weighted score is used.",
                "Strong predictive metrics NEVER override causal identification, positivity, or structural failures.",
                "Stage 11 Evidence Check and Stage 13 full abstention workflow remain unimplemented.",
            ],
            diagnostics=self._diagnostics.build(
                all_findings,
                signals,
                expected_dimensions=self._diagnostics.ALL_CORE_DIMENSIONS,
            ),
            thresholds_used=request.thresholds,
            configuration=cfg,
            provenance=self._provenance.build_lineage(
                evaluation_type=ReliabilityEvaluationType.INTEGRATED_RELIABILITY.value,
                dataset_ids=sorted(dataset_ids),
                model_id=request.model_id,
                identification_id=resolved_id_id,
                estimation_id=request.estimation_id,
                scm_id=request.scm_id,
                counterfactual_run_id=request.run_id,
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
    ) -> list[ReliabilitySummary]:
        return self._results.list_summaries(
            evaluation_type=evaluation_type,
            overall_status=overall_status,
        )

    def get_result(self, reliability_id: str) -> ReliabilityResultRecord:
        return self._results.get(reliability_id)

    def get_diagnostics(self, reliability_id: str) -> ReliabilityDiagnosticsReport:
        return self._results.get(reliability_id).diagnostics
