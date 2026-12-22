"""Stage 7: Causal Effect Estimation Service orchestrating all independent estimation components."""

from __future__ import annotations

import time
import uuid
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from cif.causal_estimation.estimator_registry import EstimatorRegistry
from cif.causal_estimation.interface import CausalEstimationInterface
from cif.causal_estimation.metadata_manager import EstimationMetadataManager
from cif.causal_estimation.result_manager import EstimationResultManager
from cif.causal_estimation.uncertainty_service import UncertaintyAssessmentService
from cif.causal_estimation.validator import EstimationValidator
from cif.core.exceptions import (
    CausalEstimationExecutionError,
    CausalEstimationRefusedError,
    CausalEstimationValidationError,
)
from cif.domain_adapters import DomainAdapterRegistry
from cif.schemas.causal import CausalEstimationRequest, EstimandType
from cif.schemas.causal_discovery import CandidateCausalGraph
from cif.schemas.causal_estimation import (
    EstimationComparisonReport,
    EstimationConfig,
    EstimationDiagnosticsReport,
    EstimationResultRecord,
    EstimationStatus,
    EstimationValidationReport,
    EstimatorDescriptor,
)
from cif.schemas.causal_identification import IdentificationResultRecord
from cif.schemas.common import EpistemicStatus, ImplementationStatus, MissingDataPolicy
from cif.schemas.dataset import DatasetMetadata


class CausalEffectEstimationService(CausalEstimationInterface):
    """Production Stage 7 Causal Effect Estimation Engine built from independent components."""

    module_id = "causal_estimation"
    display_name = "Causal Effect Estimation Engine"
    stage_numbers = [7]
    implementation_status = ImplementationStatus.IMPLEMENTED
    algorithmic_capabilities_implemented = True
    planned_phase = "Phase 5"

    def __init__(self, storage_dir: Path) -> None:
        self.estimator_registry = EstimatorRegistry()
        self.validator = EstimationValidator()
        self.uncertainty_service = UncertaintyAssessmentService()
        self.metadata_manager = EstimationMetadataManager()
        self.result_manager = EstimationResultManager(storage_dir=storage_dir)

    def list_estimators(self) -> list[EstimatorDescriptor]:
        return self.estimator_registry.list_estimators()

    def validate_config(
        self,
        config: EstimationConfig,
        identification: IdentificationResultRecord,
        df: pd.DataFrame,
        *,
        graph: CandidateCausalGraph | None = None,
        dataset_meta: DatasetMetadata | None = None,
        domain_registry: DomainAdapterRegistry | None = None,
    ) -> EstimationValidationReport:
        return self.validator.validate(
            config,
            identification,
            df,
            graph=graph,
            dataset_meta=dataset_meta,
            domain_registry=domain_registry,
        )

    def run_estimation(
        self,
        config: EstimationConfig,
        identification: IdentificationResultRecord,
        df: pd.DataFrame,
        *,
        schema_hash: str | None = None,
        graph: CandidateCausalGraph | None = None,
        dataset_meta: DatasetMetadata | None = None,
        domain_registry: DomainAdapterRegistry | None = None,
    ) -> EstimationResultRecord:
        started = time.perf_counter()
        val_report = self.validator.validate(
            config,
            identification,
            df,
            graph=graph,
            dataset_meta=dataset_meta,
            domain_registry=domain_registry,
        )

        if not val_report.valid:
            if not identification.is_identifiable or val_report.refusal_reason:
                raise CausalEstimationRefusedError(
                    val_report.refusal_reason or "Causal effect was not identified in Stage 6.",
                    details=val_report.model_dump(mode="json"),
                )
            detail_summary = " | ".join(val_report.errors)
            msg = (
                f"Causal effect estimation configuration failed validation: {detail_summary}"
                if detail_summary
                else "Causal effect estimation configuration failed validation."
            )
            raise CausalEstimationValidationError(
                msg,
                details=val_report.model_dump(mode="json"),
            )

        runner = self.estimator_registry.get_runner(config.estimator)
        descriptor = runner.descriptor
        adj_vars = list(val_report.adjustment_variables)
        treatment = identification.treatment
        outcome = identification.outcome
        required_cols = [treatment, outcome, *adj_vars]

        sub_raw = df[required_cols].copy()
        rows_dropped = 0
        if config.missing_data_policy == MissingDataPolicy.COMPLETE_CASE_EXPLICIT:
            clean_df = sub_raw.dropna().reset_index(drop=True)
            rows_dropped = int(len(sub_raw) - len(clean_df))
            preproc_note = (
                f"Explicit complete_case_explicit policy applied on {required_cols}: "
                f"{rows_dropped} row(s) with missing values excluded; no silent imputation performed."
            )
        else:
            clean_df = sub_raw.reset_index(drop=True)
            preproc_note = (
                f"No rows dropped under missing_data_policy='{config.missing_data_policy.value}'; "
                "no silent imputation or silent categorical encoding performed."
            )

        try:
            exec_out = runner.estimate(
                clean_df,
                treatment,
                outcome,
                adj_vars,
                config,
                self.uncertainty_service,
            )
        except Exception as exc:
            raise CausalEstimationExecutionError(
                f"Estimator '{descriptor.display_name}' encountered an execution error: {exc}",
                details={"estimator": config.estimator.value, "error_type": exc.__class__.__name__},
            ) from exc

        t_arr = clean_df[treatment].to_numpy(dtype=float)
        is_binary_t = sorted(float(v) for v in np.unique(t_arr)) == [0.0, 1.0]
        X_df = clean_df[adj_vars] if adj_vars else pd.DataFrame(index=clean_df.index)

        if is_binary_t and len(adj_vars) > 0:
            balance_metrics, max_before, max_after, bal_ok = self.uncertainty_service.compute_covariate_balance(
                X_df,
                t_arr,
                weights_after=exec_out.weights_for_balance,
                matched_treated_idx=exec_out.matched_treated_idx,
                matched_control_idx=exec_out.matched_control_idx,
            )
        else:
            balance_metrics, max_before, max_after, bal_ok = [], None, None, None

        diag_warnings = list(val_report.warnings) + list(exec_out.warnings)
        if bal_ok is False and max_after is not None:
            diag_warnings.append(
                f"Residual post-adjustment covariate imbalance detected (max |SMD|={max_after:.3f} > 0.10)."
            )

        diagnostics = EstimationDiagnosticsReport(
            sample_size=int(len(clean_df)),
            rows_dropped_for_missing=rows_dropped,
            treated_count=val_report.treated_count,
            control_count=val_report.control_count,
            effective_sample_size=exec_out.effective_sample_size,
            model_specification=exec_out.model_specification,
            model_converged=exec_out.model_converged,
            convergence_notes=exec_out.convergence_notes,
            propensity_overlap=exec_out.propensity_overlap,
            weight_diagnostics=exec_out.weight_diagnostics,
            matching_diagnostics=exec_out.matching_diagnostics,
            covariate_balance=balance_metrics,
            max_abs_smd_before=max_before,
            max_abs_smd_after=max_after,
            balance_adequate=bal_ok,
            diagnostic_warnings=diag_warnings,
        )

        uncertainty_breakdown = self.uncertainty_service.build_uncertainty_breakdown(
            identification,
            descriptor,
            config,
            sample_size=int(len(clean_df)),
            rows_dropped=rows_dropped,
            overlap=exec_out.propensity_overlap,
            weights=exec_out.weight_diagnostics,
            matching=exec_out.matching_diagnostics,
            max_smd_after=max_after,
        )

        if exec_out.positivity_refusal_reason is not None:
            status = EstimationStatus.REFUSED_POSITIVITY_VIOLATION
            refusal_reason = exec_out.positivity_refusal_reason
            ate_final = self.uncertainty_service.build_unavailable_effect(
                EstimandType.ATE, config.confidence_level, refusal_reason
            )
            att_final = self.uncertainty_service.build_unavailable_effect(
                EstimandType.ATT, config.confidence_level, refusal_reason
            )
        else:
            status = EstimationStatus.ESTIMATED_UNDER_ASSUMPTIONS
            refusal_reason = None
            ate_final = exec_out.ate
            att_final = exec_out.att

        selection_reason = (
            config.estimator_selection_rationale.strip()
            or f"Explicitly requested by researcher: {descriptor.display_name} ({descriptor.family}) "
            f"for Stage 6 backdoor adjustment set [{', '.join(adj_vars) or 'empty'}]."
        )

        assumptions = self.metadata_manager.build_assumptions(identification, descriptor)
        config_hash = self.metadata_manager.compute_config_hash(config, identification, adj_vars)
        lib_versions = self.metadata_manager.get_library_versions()
        duration_ms = round((time.perf_counter() - started) * 1000.0, 2)

        record = EstimationResultRecord(
            estimation_id=f"cest-{uuid.uuid4().hex[:8]}",
            identification_id=identification.identification_id,
            dataset_id=identification.dataset_id,
            dataset_version=identification.dataset_version,
            schema_hash=schema_hash or identification.schema_hash,
            graph_id=identification.graph_id,
            graph_structure_type=identification.graph_structure_type,
            graph_is_fully_directed=identification.graph_is_fully_directed,
            graph_is_validated_causal_model=False,
            graph_validation_status=identification.graph_validation_status,
            treatment=treatment,
            outcome=outcome,
            identification_method=identification.method,
            adjustment_set=adj_vars,
            estimator=config.estimator,
            estimator_display_name=descriptor.display_name,
            estimator_version=f"cif-phase5/{lib_versions.get('scikit-learn', 'unknown')}",
            estimator_selection_reason=selection_reason,
            estimator_parameters=exec_out.model_specification,
            status=status,
            refusal_reason=refusal_reason,
            ate=ate_final,
            att=att_final,
            diagnostics=diagnostics,
            uncertainty_breakdown=uncertainty_breakdown,
            causal_effect_identified=identification.is_identifiable,
            study_design=identification.study_design,
            causal_sufficiency_assumed=identification.causal_sufficiency_assumed,
            unmeasured_confounding_possible=identification.unmeasured_confounding_possible,
            consistency_and_positivity_assumed=identification.consistency_and_positivity_assumed,
            conditional_exchangeability_assumed=identification.conditional_exchangeability_assumed,
            measurement_limitations=list(identification.measurement_limitations),
            selection_bias_warning=identification.selection_bias_warning,
            assumptions=assumptions,
            limitations=list(descriptor.known_limitations),
            warnings=diag_warnings,
            preprocessing_note=preproc_note,
            random_seed=config.random_seed,
            config=config,
            config_hash=config_hash,
            library_versions=lib_versions,
            execution_duration_ms=duration_ms,
            epistemic_status=(
                EpistemicStatus.CAUSAL_ESTIMATED_UNVERIFIED
                if status == EstimationStatus.ESTIMATED_UNDER_ASSUMPTIONS
                else EpistemicStatus.ABSTAINED
            ),
            epistemic_disclaimer=self.metadata_manager.build_epistemic_disclaimer(
                identification, descriptor, status
            ),
        )

        return self.result_manager.save_result(record)

    def get_result(self, estimation_id: str) -> EstimationResultRecord:
        return self.result_manager.get_result(estimation_id)

    def list_results(self) -> list[EstimationResultRecord]:
        return self.result_manager.list_results()

    def get_diagnostics(self, estimation_id: str) -> EstimationDiagnosticsReport:
        return self.result_manager.get_result(estimation_id).diagnostics

    def compare_results(self, estimation_ids: list[str]) -> EstimationComparisonReport:
        return self.result_manager.compare_results(estimation_ids)

    def estimate_effect(
        self,
        request: CausalEstimationRequest,
        identified_estimand: dict[str, Any],
        estimator_name: str = "doubly_robust_aipw",
    ) -> dict[str, Any]:
        """Legacy Phase 1 interface method reporting required Stage 7 API pathway."""
        if not identified_estimand.get("is_identifiable", False):
            raise CausalEstimationRefusedError(
                "Refusing causal effect estimation: supplied estimand is not marked identifiable."
            )
        return {
            "request_id": request.request_id,
            "estimator": estimator_name,
            "status": "use_run_estimation_with_dataset_and_identification_id",
        }

    def execute(self, payload: dict[str, Any]) -> dict[str, Any]:
        """Module metadata entrypoint; use /api/v1/causal-estimation/* endpoints for effect estimation."""
        return {
            "module_id": self.module_id,
            "status": self.implementation_status.value,
            "estimators_registered": [e.estimator_id.value for e in self.list_estimators()],
            "results_stored": len(self.list_results()),
            "endpoint": "/api/v1/causal-estimation/run",
        }
