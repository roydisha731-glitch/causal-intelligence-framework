"""Stage 8: Counterfactual and Intervention Service orchestrating all 11 modular components."""

from __future__ import annotations

import time
import uuid
from pathlib import Path
from typing import TYPE_CHECKING, Any

import pandas as pd

from cif.causal_discovery.graph_validator import CausalGraphValidator
from cif.core.exceptions import (
    CounterfactualExecutionError,
    CounterfactualRefusedError,
    CounterfactualValidationError,
    ResourceNotFoundError,
)
from cif.counterfactual_engine.counterfactual_engine import StructuralCounterfactualEngine
from cif.counterfactual_engine.diagnostics import CounterfactualDiagnosticsEngine
from cif.counterfactual_engine.interface import CounterfactualEngineInterface
from cif.counterfactual_engine.intervention_engine import InterventionEngine
from cif.counterfactual_engine.metadata_manager import CounterfactualMetadataManager
from cif.counterfactual_engine.provenance import CounterfactualProvenanceBuilder
from cif.counterfactual_engine.registry import SCMMethodRegistry
from cif.counterfactual_engine.result_manager import CounterfactualResultManager
from cif.counterfactual_engine.scm_builder import FittedSCM, SCMBuilder
from cif.counterfactual_engine.uncertainty import CounterfactualUncertaintyEstimator
from cif.counterfactual_engine.validator import CounterfactualValidator
from cif.domain_adapters import DomainAdapterRegistry
from cif.schemas.causal import CausalGraphMetadata, TreatmentVariable
from cif.schemas.causal_discovery import CandidateCausalGraph
from cif.schemas.causal_identification import IdentificationResultRecord
from cif.schemas.common import EpistemicStatus, ImplementationStatus
from cif.schemas.counterfactual import (
    CounterfactualExecutionStatus,
    CounterfactualRequest,
    CounterfactualResultRecord,
    CounterfactualRunSummary,
    InterventionComparisonReport,
    InterventionDiagnosticsReport,
    InterventionRequest,
    InterventionResultRecord,
    InterventionValidationReport,
    SCMConfig,
    SCMDiagnosticsReport,
    SCMMethodDescriptor,
    SCMModelRecord,
    SCMValidationReport,
    StructuralEquationSpec,
)
from cif.schemas.dataset import DatasetMetadata

if TYPE_CHECKING:
    from cif.causal_discovery.service import CausalDiscoveryService
    from cif.causal_identification.service import CausalIdentificationService


class CounterfactualInterventionService(CounterfactualEngineInterface):
    """Production Stage 8 Counterfactual and Intervention Engine built from modular components."""

    module_id = "counterfactual_engine"
    display_name = "Counterfactual and Intervention Engine"
    stage_numbers = [8]
    implementation_status = ImplementationStatus.IMPLEMENTED
    algorithmic_capabilities_implemented = True
    planned_phase = "Phase 6"

    def __init__(self, storage_dir: Path) -> None:
        self.method_registry = SCMMethodRegistry()
        self.graph_validator = CausalGraphValidator()
        self.diagnostics_engine = CounterfactualDiagnosticsEngine()
        self.validator = CounterfactualValidator(
            method_registry=self.method_registry,
            graph_validator=self.graph_validator,
            diagnostics=self.diagnostics_engine,
        )
        self.scm_builder = SCMBuilder()
        self.intervention_engine = InterventionEngine()
        self.counterfactual_engine = StructuralCounterfactualEngine()
        self.uncertainty_estimator = CounterfactualUncertaintyEstimator()
        self.metadata_manager = CounterfactualMetadataManager()
        self.provenance_builder = CounterfactualProvenanceBuilder()
        self.result_manager = CounterfactualResultManager(storage_dir=storage_dir)

    def list_methods(self) -> list[SCMMethodDescriptor]:
        return self.method_registry.list_methods()

    @staticmethod
    def _resolve_graph(
        config: SCMConfig,
        discovery_service: CausalDiscoveryService | None = None,
    ) -> CandidateCausalGraph:
        if config.inline_graph is not None:
            return config.inline_graph
        if config.graph_id and discovery_service is not None:
            return discovery_service.get_graph(config.graph_id)
        raise ResourceNotFoundError("CandidateCausalGraph", config.graph_id or "none")

    @staticmethod
    def _resolve_identification(
        identification_id: str | None,
        identification_service: CausalIdentificationService | None = None,
    ) -> IdentificationResultRecord | None:
        if not identification_id:
            return None
        if identification_service is None:
            raise ResourceNotFoundError("IdentificationResult", identification_id)
        return identification_service.get_result(identification_id)

    def validate_scm_config(
        self,
        config: SCMConfig,
        df: pd.DataFrame,
        dataset_meta: DatasetMetadata,
        *,
        discovery_service: CausalDiscoveryService | None = None,
        identification_service: CausalIdentificationService | None = None,
        domain_registry: DomainAdapterRegistry | None = None,
    ) -> SCMValidationReport:
        graph = self._resolve_graph(config, discovery_service=discovery_service)
        identification = self._resolve_identification(
            config.identification_id, identification_service=identification_service
        )
        return self.validator.validate_scm_config(
            config,
            graph,
            df,
            dataset_meta,
            identification=identification,
            domain_registry=domain_registry,
        )

    def fit_scm(
        self,
        config: SCMConfig,
        df: pd.DataFrame,
        dataset_meta: DatasetMetadata,
        *,
        schema_hash: str | None = None,
        discovery_service: CausalDiscoveryService | None = None,
        identification_service: CausalIdentificationService | None = None,
        domain_registry: DomainAdapterRegistry | None = None,
    ) -> SCMModelRecord:
        started = time.perf_counter()
        graph = self._resolve_graph(config, discovery_service=discovery_service)
        identification = self._resolve_identification(
            config.identification_id, identification_service=identification_service
        )
        val_report = self.validator.validate_scm_config(
            config,
            graph,
            df,
            dataset_meta,
            identification=identification,
            domain_registry=domain_registry,
        )

        if not val_report.valid:
            if val_report.refusal_reason:
                raise CounterfactualRefusedError(
                    val_report.refusal_reason,
                    details=val_report.model_dump(mode="json"),
                )
            detail_summary = " | ".join(val_report.errors)
            msg = (
                f"SCM configuration failed validation: {detail_summary}"
                if detail_summary
                else "SCM configuration failed validation."
            )
            raise CounterfactualValidationError(
                msg,
                details=val_report.model_dump(mode="json"),
            )

        descriptor = self.method_registry.get_method(config.method)
        assert descriptor is not None

        try:
            dg, topo, equations, clean_df, rows_dropped = self.scm_builder.fit_equations(
                graph, df, config
            )
        except Exception as exc:
            raise CounterfactualExecutionError(
                f"Failed to fit structural equations: {exc}",
                details={"error_type": exc.__class__.__name__},
            ) from exc

        scm_diag = self.diagnostics_engine.build_scm_diagnostics(
            equations,
            sample_size=int(len(clean_df)),
            rows_dropped=rows_dropped,
        )
        assumptions = self.provenance_builder.build_scm_assumptions(config, graph, descriptor)
        config_hash = self.metadata_manager.compute_scm_config_hash(config, graph)
        lib_versions = self.metadata_manager.get_library_versions()
        duration_ms = round((time.perf_counter() - started) * 1000.0, 2)

        scm_id = f"scm-{uuid.uuid4().hex[:8]}"
        research_mode = not config.graph_independently_validated
        default_scm_prefix = (
            "Mixed Linear-Logistic SCM"
            if config.method.value == "mixed_linear_logistic"
            else "Linear ANM SCM"
        )
        record = SCMModelRecord(
            scm_id=scm_id,
            scm_name=config.scm_name or f"{default_scm_prefix} ({graph.graph_id})",
            dataset_id=config.dataset_id,
            dataset_version=config.dataset_version,
            schema_hash=schema_hash,
            graph_id=graph.graph_id,
            graph_name=graph.name,
            graph_structure_type=graph.structure_type,
            graph_is_fully_directed=True,
            graph_independently_validated=config.graph_independently_validated,
            identification_id=identification.identification_id if identification else None,
            identification_compatible=identification.is_identifiable if identification else None,
            method=config.method,
            method_display_name=descriptor.display_name,
            topological_order=topo,
            equations=[equations[v].to_spec() for v in topo],
            diagnostics=scm_diag,
            study_design=config.study_design,
            causal_sufficiency_assumed=True,
            unmeasured_confounding_possible=(config.study_design.value != "experimental_rct"),
            research_mode_unverified=research_mode,
            assumptions=assumptions,
            limitations=list(descriptor.known_limitations),
            warnings=list(val_report.warnings) + list(scm_diag.collinearity_warnings),
            config=config,
            config_hash=config_hash,
            random_seed=config.random_seed,
            library_versions=lib_versions,
            execution_duration_ms=duration_ms,
            epistemic_status=EpistemicStatus.CAUSAL_HYPOTHESIZED,
            epistemic_disclaimer=self.provenance_builder.build_scm_disclaimer(config, graph),
        )

        fitted = FittedSCM(
            record=record,
            graph=dg,
            topological_order=topo,
            equations=equations,
            fitted_df=clean_df,
        )
        saved = self.result_manager.save_scm(fitted)
        return saved.record

    def list_scms(self) -> list[SCMModelRecord]:
        return self.result_manager.list_scms()

    def get_scm(self, scm_id: str) -> SCMModelRecord:
        return self.result_manager.get_scm_record(scm_id)

    def get_scm_equations(self, scm_id: str) -> list[StructuralEquationSpec]:
        return self.result_manager.get_scm_record(scm_id).equations

    def validate_intervention(
        self,
        request: InterventionRequest,
        dataset_meta: DatasetMetadata,
        *,
        domain_registry: DomainAdapterRegistry | None = None,
    ) -> InterventionValidationReport:
        fitted = self.result_manager.get_fitted_scm(request.scm_id)
        return self.validator.validate_intervention(
            request,
            fitted.graph,
            fitted.equations,
            dataset_meta,
            domain_registry=domain_registry,
            scm_method=fitted.record.method,
        )

    def run_intervention(
        self,
        request: InterventionRequest,
        dataset_meta: DatasetMetadata,
        *,
        domain_registry: DomainAdapterRegistry | None = None,
        identification_service: CausalIdentificationService | None = None,
    ) -> InterventionResultRecord:
        started = time.perf_counter()
        fitted = self.result_manager.get_fitted_scm(request.scm_id)
        val = self.validator.validate_intervention(
            request,
            fitted.graph,
            fitted.equations,
            dataset_meta,
            domain_registry=domain_registry,
            scm_method=fitted.record.method,
        )
        if not val.valid:
            if val.refusal_reason:
                raise CounterfactualRefusedError(val.refusal_reason, details=val.model_dump(mode="json"))
            raise CounterfactualValidationError(
                "Intervention request failed validation.", details=val.model_dump(mode="json")
            )

        prop = self.intervention_engine.execute(
            fitted,
            request.interventions,
            request.target_outcome,
            reference_interventions=request.reference_interventions,
        )
        diag = self.diagnostics_engine.build_intervention_diagnostics(
            fitted.graph,
            fitted.equations,
            request.interventions,
            n_samples_propagated=prop.n_samples,
        )
        uncertainty = self.uncertainty_estimator.estimate_intervention_uncertainty(
            fitted,
            request.interventions,
            request.target_outcome,
            reference_interventions=request.reference_interventions,
            confidence_level=request.confidence_level,
            random_seed=request.random_seed,
            diagnostics=diag,
        )

        ident = (
            self._resolve_identification(fitted.record.identification_id, identification_service)
            if fitted.record.identification_id and identification_service
            else None
        )
        scenario_label = request.scenario_name or (
            "do(" + ", ".join(f"{k}={v}" for k, v in request.interventions.items()) + ")"
        )
        run_id = f"cint-{uuid.uuid4().hex[:8]}"
        duration_ms = round((time.perf_counter() - started) * 1000.0, 2)

        record = InterventionResultRecord(
            run_id=run_id,
            scm_id=fitted.record.scm_id,
            dataset_id=fitted.record.dataset_id,
            dataset_version=fitted.record.dataset_version,
            schema_hash=fitted.record.schema_hash,
            graph_id=fitted.record.graph_id,
            graph_structure_type=fitted.record.graph_structure_type,
            graph_independently_validated=fitted.record.graph_independently_validated,
            identification_id=fitted.record.identification_id,
            scenario_name=scenario_label,
            interventions={k: float(v) for k, v in request.interventions.items()},
            reference_interventions=(
                {k: float(v) for k, v in request.reference_interventions.items()}
                if request.reference_interventions is not None
                else None
            ),
            target_outcome=request.target_outcome,
            baseline_outcome_mean=prop.baseline_outcome_mean,
            baseline_outcome_std=prop.baseline_outcome_std,
            intervened_outcome_mean=prop.intervened_outcome_mean,
            intervened_outcome_std=prop.intervened_outcome_std,
            outcome_difference=prop.outcome_difference,
            all_variable_means_baseline=prop.all_variable_means_baseline,
            all_variable_means_intervened=prop.all_variable_means_intervened,
            affected_descendants=diag.affected_descendants,
            status=CounterfactualExecutionStatus.COMPLETED_UNDER_ASSUMPTIONS,
            uncertainty=uncertainty,
            diagnostics=diag,
            study_design=fitted.record.study_design,
            research_mode_unverified=fitted.record.research_mode_unverified,
            assumptions=list(fitted.record.assumptions),
            limitations=list(fitted.record.limitations),
            warnings=list(val.warnings),
            provenance=self.provenance_builder.build_run_provenance(
                fitted.record,
                run_type="intervention",
                target_outcome=request.target_outcome,
                interventions={k: float(v) for k, v in request.interventions.items()},
                identification=ident,
                extra={"reference_interventions": request.reference_interventions},
            ),
            random_seed=request.random_seed,
            library_versions=self.metadata_manager.get_library_versions(),
            execution_duration_ms=duration_ms,
            epistemic_status=EpistemicStatus.CAUSAL_ESTIMATED_UNVERIFIED,
            epistemic_disclaimer=self.provenance_builder.build_intervention_disclaimer(fitted.record),
        )
        return self.result_manager.save_intervention(record)

    def run_counterfactual(
        self,
        request: CounterfactualRequest,
        dataset_meta: DatasetMetadata,
        *,
        domain_registry: DomainAdapterRegistry | None = None,
        identification_service: CausalIdentificationService | None = None,
    ) -> CounterfactualResultRecord:
        started = time.perf_counter()
        fitted = self.result_manager.get_fitted_scm(request.scm_id)

        # Resolve factual observation from explicit dict or dataset row index (never invent missing values!)
        if request.factual_observation is not None:
            factual_obs = {k: float(v) for k, v in request.factual_observation.items()}
            factual_source = "explicit_observation"
        else:
            assert request.dataset_row_index is not None
            if request.dataset_row_index >= len(fitted.fitted_df):
                raise CounterfactualValidationError(
                    f"dataset_row_index {request.dataset_row_index} is out of bounds for fitted dataset "
                    f"(n={len(fitted.fitted_df)})."
                )
            row = fitted.fitted_df.iloc[request.dataset_row_index]
            factual_obs = {col: float(row[col]) for col in fitted.topological_order}
            factual_source = f"dataset_row_index:{request.dataset_row_index}"

        val = self.validator.validate_counterfactual(
            request,
            fitted.graph,
            fitted.equations,
            dataset_meta,
            factual_obs,
            domain_registry=domain_registry,
            scm_method=fitted.record.method,
        )
        if not val.valid:
            if val.refusal_reason:
                raise CounterfactualRefusedError(val.refusal_reason, details=val.model_dump(mode="json"))
            raise CounterfactualValidationError(
                "Individual counterfactual request failed validation.", details=val.model_dump(mode="json")
            )

        cf_out = self.counterfactual_engine.execute(
            fitted,
            factual_obs,
            request.interventions,
            request.target_outcome,
        )
        diag = self.diagnostics_engine.build_intervention_diagnostics(
            fitted.graph,
            fitted.equations,
            request.interventions,
            n_samples_propagated=1,
        )
        uncertainty = self.uncertainty_estimator.estimate_counterfactual_uncertainty(
            fitted,
            factual_obs,
            request.interventions,
            request.target_outcome,
            confidence_level=request.confidence_level,
            random_seed=request.random_seed,
            diagnostics=diag,
        )

        ident = (
            self._resolve_identification(fitted.record.identification_id, identification_service)
            if fitted.record.identification_id and identification_service
            else None
        )
        run_id = f"ccf-{uuid.uuid4().hex[:8]}"
        duration_ms = round((time.perf_counter() - started) * 1000.0, 2)

        record = CounterfactualResultRecord(
            run_id=run_id,
            scm_id=fitted.record.scm_id,
            dataset_id=fitted.record.dataset_id,
            dataset_version=fitted.record.dataset_version,
            schema_hash=fitted.record.schema_hash,
            graph_id=fitted.record.graph_id,
            graph_structure_type=fitted.record.graph_structure_type,
            graph_independently_validated=fitted.record.graph_independently_validated,
            identification_id=fitted.record.identification_id,
            target_outcome=request.target_outcome,
            factual_inputs={k: round(float(v), 6) for k, v in factual_obs.items()},
            factual_observed_outcome=cf_out.factual_observed_outcome,
            interventions={k: float(v) for k, v in request.interventions.items()},
            abduction=cf_out.abduction,
            counterfactual_values=cf_out.counterfactual_values,
            counterfactual_outcome=cf_out.counterfactual_outcome,
            individual_difference=cf_out.individual_difference,
            affected_descendants=diag.affected_descendants,
            status=CounterfactualExecutionStatus.COMPLETED_UNDER_ASSUMPTIONS,
            uncertainty=uncertainty,
            diagnostics=diag,
            study_design=fitted.record.study_design,
            research_mode_unverified=fitted.record.research_mode_unverified,
            assumptions=list(fitted.record.assumptions),
            limitations=list(fitted.record.limitations),
            warnings=list(val.warnings),
            provenance=self.provenance_builder.build_run_provenance(
                fitted.record,
                run_type="counterfactual",
                target_outcome=request.target_outcome,
                interventions={k: float(v) for k, v in request.interventions.items()},
                identification=ident,
                extra={"factual_source": factual_source, "abduction_method": cf_out.abduction.abduction_method},
            ),
            random_seed=request.random_seed,
            library_versions=self.metadata_manager.get_library_versions(),
            execution_duration_ms=duration_ms,
            epistemic_status=EpistemicStatus.CAUSAL_ESTIMATED_UNVERIFIED,
            epistemic_disclaimer=self.provenance_builder.build_counterfactual_disclaimer(fitted.record),
        )
        return self.result_manager.save_counterfactual(record)

    def get_run(self, run_id: str) -> InterventionResultRecord | CounterfactualResultRecord:
        return self.result_manager.get_run(run_id)

    def list_runs(self) -> list[CounterfactualRunSummary]:
        return self.result_manager.list_runs()

    def get_diagnostics(self, run_id: str) -> InterventionDiagnosticsReport | SCMDiagnosticsReport:
        return self.result_manager.get_diagnostics(run_id)

    def compare_interventions(self, run_ids: list[str]) -> InterventionComparisonReport:
        return self.result_manager.compare_interventions(run_ids)

    def simulate_intervention(
        self,
        graph: CausalGraphMetadata,
        treatment: TreatmentVariable,
        unit_context: dict[str, Any],
    ) -> dict[str, Any]:
        """Legacy Phase 1 interface method pointing to the fitted SCM endpoints."""
        return {
            "graph_id": graph.graph_id,
            "treatment": treatment.name,
            "status": "use_api_v1_counterfactual_scm_and_intervention_endpoints",
        }

    def execute(self, payload: dict[str, Any]) -> dict[str, Any]:
        """Module metadata entrypoint."""
        return {
            "module_id": self.module_id,
            "status": self.implementation_status.value,
            "methods_registered": [m.method_id.value for m in self.list_methods()],
            "scms_fitted": len(self.list_scms()),
            "runs_stored": len(self.list_runs()),
            "endpoint": "/api/v1/counterfactual/scm/fit",
        }
