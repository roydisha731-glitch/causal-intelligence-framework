"""Versioned FastAPI endpoints for Stage 8: Counterfactual and Intervention Engine."""

from __future__ import annotations

from fastapi import APIRouter, Depends, status

from cif.api.v1.deps import get_registry
from cif.core.registry import CIFRegistry
from cif.schemas.counterfactual import (
    CounterfactualRequest,
    CounterfactualResultRecord,
    CounterfactualRunSummary,
    InterventionComparisonReport,
    InterventionComparisonRequest,
    InterventionDiagnosticsReport,
    InterventionRequest,
    InterventionResultRecord,
    InterventionValidationReport,
    SCMConfig,
    SCMDiagnosticsReport,
    SCMMethodDescriptor,
    SCMModelRecord,
    SCMRuntimeState,
    SCMRuntimeStatus,
    SCMValidationReport,
    StructuralEquationSpec,
)

router = APIRouter(prefix="/counterfactual", tags=["Counterfactual & Intervention Engine (Stage 8)"])


def _attach_runtime_state(
    record: SCMModelRecord,
    registry: CIFRegistry,
) -> SCMModelRecord:
    """Attach read-only runtime executability & ownership audit without mutating persisted SCM files."""
    in_mem = registry.counterfactual_service.result_manager.has_in_memory_state(record.scm_id)
    dataset_exists = record.dataset_id in registry.datasets
    ownership_warnings: list[str] = []

    if not dataset_exists:
        ownership_warnings.append(
            f"SCM '{record.scm_id}' references dataset '{record.dataset_id}', which is not currently registered."
        )

    graph_rec = registry.causal_discovery_service.result_manager.graphs_by_id.get(record.graph_id)
    graph_ownership_valid = True
    if graph_rec is not None and graph_rec.dataset_id and graph_rec.dataset_id != record.dataset_id:
        graph_ownership_valid = False
        ownership_warnings.append(
            f"Historical SCM '{record.scm_id}' recorded dataset '{record.dataset_id}', but its graph "
            f"'{record.graph_id}' belongs to dataset '{graph_rec.dataset_id}'."
        )

    if in_mem:
        state = SCMRuntimeState(
            status=SCMRuntimeStatus.EXECUTABLE_IN_MEMORY,
            executable=True,
            has_in_memory_residual_state=True,
            requires_refit=False,
            status_label="Executable (in-memory residual state active)",
            reason=(
                f"SCM '{record.scm_id}' was fitted in the current session with active in-memory residual "
                "and exogenous state for do-interventions and Abduction-Action-Prediction counterfactuals."
            ),
            dataset_ownership_valid=dataset_exists,
            graph_ownership_valid=graph_ownership_valid,
            ownership_warnings=ownership_warnings,
        )
    else:
        state = SCMRuntimeState(
            status=SCMRuntimeStatus.HISTORICAL_READ_ONLY_NEEDS_REFIT,
            executable=False,
            has_in_memory_residual_state=False,
            requires_refit=True,
            status_label="Historical audit artifact (refit required)",
            reason=(
                f"Persisted SCM '{record.scm_id}' is preserved for read-only audit/inspection, but has no "
                "in-memory residual/exogenous state from the current session. Validate a fully directed DAG "
                "and refit an audited SCM before running population interventions or individual counterfactuals."
            ),
            dataset_ownership_valid=dataset_exists,
            graph_ownership_valid=graph_ownership_valid,
            ownership_warnings=ownership_warnings,
        )

    return record.model_copy(update={"runtime_state": state})


@router.get(
    "/methods",
    response_model=list[SCMMethodDescriptor],
    summary="List supported Structural Causal Model (SCM) families, assumptions, and limitations",
)
def list_scm_methods(
    registry: CIFRegistry = Depends(get_registry),
) -> list[SCMMethodDescriptor]:
    return registry.counterfactual_service.list_methods()


@router.post(
    "/scm/validate",
    response_model=SCMValidationReport,
    summary="Validate an SCM configuration against DAG acyclicity, dataset columns, and eligibility rules",
)
def validate_scm_config(
    config: SCMConfig,
    registry: CIFRegistry = Depends(get_registry),
) -> SCMValidationReport:
    dataset_meta = registry.get_dataset_metadata(config.dataset_id)
    df, _, _ = registry.get_dataframe(config.dataset_id, config.dataset_version)
    return registry.counterfactual_service.validate_scm_config(
        config,
        df,
        dataset_meta,
        discovery_service=registry.causal_discovery_service,
        identification_service=registry.causal_identification_service,
        domain_registry=registry.domains,
    )


@router.post(
    "/scm/fit",
    response_model=SCMModelRecord,
    status_code=status.HTTP_201_CREATED,
    summary="Construct and fit a Structural Causal Model X_i = f_i(PA_i, U_i) and persist immutable metadata",
)
def fit_scm(
    config: SCMConfig,
    registry: CIFRegistry = Depends(get_registry),
) -> SCMModelRecord:
    dataset_meta = registry.get_dataset_metadata(config.dataset_id)
    df, _, _ = registry.get_dataframe(config.dataset_id, config.dataset_version)
    schema_hash = (
        dataset_meta.provenance.extra_metadata.get("sha256_checksum")
        or dataset_meta.provenance.config_hash
        if dataset_meta.provenance
        else None
    )
    record = registry.counterfactual_service.fit_scm(
        config,
        df,
        dataset_meta,
        schema_hash=schema_hash,
        discovery_service=registry.causal_discovery_service,
        identification_service=registry.causal_identification_service,
        domain_registry=registry.domains,
    )
    return _attach_runtime_state(record, registry)


@router.get(
    "/scm",
    response_model=list[SCMModelRecord],
    summary="List all fitted Structural Causal Models",
)
def list_scms(
    registry: CIFRegistry = Depends(get_registry),
) -> list[SCMModelRecord]:
    return [_attach_runtime_state(rec, registry) for rec in registry.counterfactual_service.list_scms()]


@router.get(
    "/scm/{scm_id}",
    response_model=SCMModelRecord,
    summary="Retrieve metadata and diagnostics for a fitted Structural Causal Model",
)
def get_scm_metadata(
    scm_id: str,
    registry: CIFRegistry = Depends(get_registry),
) -> SCMModelRecord:
    return _attach_runtime_state(registry.counterfactual_service.get_scm(scm_id), registry)


@router.get(
    "/scm/{scm_id}/equations",
    response_model=list[StructuralEquationSpec],
    summary="Inspect fitted structural equations X_i = f_i(PA_i, U_i) for an SCM",
)
def get_scm_equations(
    scm_id: str,
    registry: CIFRegistry = Depends(get_registry),
) -> list[StructuralEquationSpec]:
    return registry.counterfactual_service.get_scm_equations(scm_id)


@router.post(
    "/interventions/validate",
    response_model=InterventionValidationReport,
    summary="Validate a do-operator intervention against SCM nodes, domain constraints, and empirical support",
)
def validate_intervention(
    request: InterventionRequest,
    registry: CIFRegistry = Depends(get_registry),
) -> InterventionValidationReport:
    scm = registry.counterfactual_service.get_scm(request.scm_id)
    dataset_meta = registry.get_dataset_metadata(scm.dataset_id)
    return registry.counterfactual_service.validate_intervention(
        request,
        dataset_meta,
        domain_registry=registry.domains,
    )


@router.post(
    "/interventions/run",
    response_model=InterventionResultRecord,
    status_code=status.HTTP_201_CREATED,
    summary="Execute a population do-operator intervention do(X = x) over a fitted SCM",
)
def run_intervention(
    request: InterventionRequest,
    registry: CIFRegistry = Depends(get_registry),
) -> InterventionResultRecord:
    scm = registry.counterfactual_service.get_scm(request.scm_id)
    dataset_meta = registry.get_dataset_metadata(scm.dataset_id)
    return registry.counterfactual_service.run_intervention(
        request,
        dataset_meta,
        domain_registry=registry.domains,
        identification_service=registry.causal_identification_service,
    )


@router.post(
    "/counterfactuals/run",
    response_model=CounterfactualResultRecord,
    status_code=status.HTTP_201_CREATED,
    summary="Execute an individual counterfactual via Pearl's Abduction-Action-Prediction workflow",
)
def run_individual_counterfactual(
    request: CounterfactualRequest,
    registry: CIFRegistry = Depends(get_registry),
) -> CounterfactualResultRecord:
    scm = registry.counterfactual_service.get_scm(request.scm_id)
    dataset_meta = registry.get_dataset_metadata(scm.dataset_id)
    return registry.counterfactual_service.run_counterfactual(
        request,
        dataset_meta,
        domain_registry=registry.domains,
        identification_service=registry.causal_identification_service,
    )


@router.get(
    "/runs",
    response_model=list[CounterfactualRunSummary],
    summary="List all prior intervention and individual counterfactual runs",
)
def list_counterfactual_runs(
    registry: CIFRegistry = Depends(get_registry),
) -> list[CounterfactualRunSummary]:
    return registry.counterfactual_service.list_runs()


@router.get(
    "/runs/{run_id}",
    response_model=InterventionResultRecord | CounterfactualResultRecord,
    summary="Retrieve a specific intervention or individual counterfactual run by ID",
)
def get_counterfactual_run(
    run_id: str,
    registry: CIFRegistry = Depends(get_registry),
) -> InterventionResultRecord | CounterfactualResultRecord:
    return registry.counterfactual_service.get_run(run_id)


@router.get(
    "/runs/{run_id}/diagnostics",
    response_model=InterventionDiagnosticsReport | SCMDiagnosticsReport,
    summary="Retrieve diagnostics for an intervention run, counterfactual run, or fitted SCM",
)
def get_counterfactual_diagnostics(
    run_id: str,
    registry: CIFRegistry = Depends(get_registry),
) -> InterventionDiagnosticsReport | SCMDiagnosticsReport:
    return registry.counterfactual_service.get_diagnostics(run_id)


@router.post(
    "/interventions/compare",
    response_model=InterventionComparisonReport,
    summary="Compare two or more do-operator intervention scenarios",
)
def compare_interventions(
    payload: InterventionComparisonRequest,
    registry: CIFRegistry = Depends(get_registry),
) -> InterventionComparisonReport:
    return registry.counterfactual_service.compare_interventions(payload.run_ids)
