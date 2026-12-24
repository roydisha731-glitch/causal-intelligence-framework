"""Versioned FastAPI endpoints for Stages 4 & 5: Causal Knowledge and Discovery Engine."""

from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, status

from cif.api.v1.deps import get_registry
from cif.core.exceptions import ResourceNotFoundError
from cif.core.registry import CIFRegistry
from cif.security import Principal, SecurityService, WorkspaceRegistryPool, get_current_principal, get_security_service
from cif.security.guards import filter_visible_items, guard_demo_execution, register_if_reviewer_sandbox
from cif.schemas.causal_discovery import (
    CandidateCausalGraph,
    DiscoveryAlgorithmDescriptor,
    DiscoveryComparisonReport,
    DiscoveryComparisonRequest,
    DiscoveryConfig,
    DiscoveryConfigRecord,
    DiscoveryJobStatus,
    DiscoveryResultRecord,
    DiscoveryValidationReport,
    GraphValidationReport,
    GraphValidationRequest,
)

router = APIRouter(prefix="/causal-discovery", tags=["Causal Knowledge & Discovery"])


@router.get(
    "/algorithms",
    response_model=list[DiscoveryAlgorithmDescriptor],
    summary="List registered causal discovery algorithms with assumptions, data requirements, and limitations",
)
def list_discovery_algorithms(
    registry: CIFRegistry = Depends(get_registry),
) -> list[DiscoveryAlgorithmDescriptor]:
    return registry.causal_discovery_service.list_algorithms()


@router.post(
    "/validate",
    response_model=DiscoveryValidationReport,
    summary="Validate dataset eligibility, variables, missingness, and domain constraints prior to discovery",
)
def validate_discovery_config(
    config: DiscoveryConfig,
    registry: CIFRegistry = Depends(get_registry),
    principal: Principal = Depends(get_current_principal),
    security: SecurityService = Depends(get_security_service),
) -> DiscoveryValidationReport:
    security.assert_can_read(principal, "dataset", config.dataset_id)
    df, _, _ = registry.get_dataframe(config.dataset_id, config.dataset_version)
    return registry.causal_discovery_service.validate_config(df, config)


@router.get(
    "/configs/{dataset_id}",
    response_model=DiscoveryConfigRecord,
    summary="Retrieve saved causal discovery configuration for a dataset",
)
def get_discovery_config(
    dataset_id: str,
    registry: CIFRegistry = Depends(get_registry),
    principal: Principal = Depends(get_current_principal),
    security: SecurityService = Depends(get_security_service),
) -> DiscoveryConfigRecord:
    security.assert_can_read(principal, "dataset", dataset_id)
    registry.get_dataset_metadata(dataset_id)
    record = registry.causal_discovery_service.get_config(dataset_id)
    if record is None:
        raise ResourceNotFoundError("Causal discovery configuration for dataset", dataset_id)
    return record


@router.put(
    "/configs/{dataset_id}",
    response_model=DiscoveryConfigRecord,
    summary="Save an explicit causal discovery configuration for a dataset",
)
def save_discovery_config(
    dataset_id: str,
    config: DiscoveryConfig,
    registry: CIFRegistry = Depends(get_registry),
) -> DiscoveryConfigRecord:
    registry.get_dataset_metadata(dataset_id)
    if config.dataset_id != dataset_id:
        config = config.model_copy(update={"dataset_id": dataset_id})
    return registry.causal_discovery_service.save_config(config)


@router.post(
    "/run",
    response_model=DiscoveryResultRecord,
    status_code=status.HTTP_201_CREATED,
    summary="Execute causal discovery (PC or GES) and produce a validated candidate causal graph",
)
def run_causal_discovery(
    config: DiscoveryConfig,
    registry: CIFRegistry = Depends(get_registry),
    principal: Principal = Depends(get_current_principal),
    security: SecurityService = Depends(get_security_service),
) -> DiscoveryResultRecord:
    with guard_demo_execution(principal, security, refs=[("dataset", config.dataset_id)]):
        effective_config = config
        if principal.is_user and len(config.selected_variables) > WorkspaceRegistryPool.MAX_USER_DISCOVERY_VARS:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                detail={
                    "error_code": "USER_DISCOVERY_VARIABLE_LIMIT",
                    "message": (
                        f"Registered workspaces allow up to {WorkspaceRegistryPool.MAX_USER_DISCOVERY_VARS} "
                        "selected variables per causal discovery run."
                    ),
                },
            )
        bootstrap_cap = (
            security.sandbox.MAX_REVIEWER_BOOTSTRAP
            if principal.is_reviewer
            else (WorkspaceRegistryPool.MAX_USER_BOOTSTRAP if principal.is_user else None)
        )
        if (
            bootstrap_cap is not None
            and config.stability.enabled
            and config.stability.bootstrap_resamples > bootstrap_cap
        ):
            effective_config = config.model_copy(
                update={
                    "stability": config.stability.model_copy(
                        update={"bootstrap_resamples": bootstrap_cap}
                    )
                }
            )
        metadata = registry.get_dataset_metadata(effective_config.dataset_id)
        df, _, _ = registry.get_dataframe(effective_config.dataset_id, effective_config.dataset_version)
        result, _ = registry.causal_discovery_service.run_discovery(
            df=df,
            dataset_metadata=metadata,
            config=effective_config,
        )
        register_if_reviewer_sandbox(principal, security, "discovery_result", result.result_id, registry=registry)
        register_if_reviewer_sandbox(principal, security, "causal_graph", result.graph_id, registry=registry)
        return result


@router.get(
    "/jobs",
    response_model=list[DiscoveryJobStatus],
    summary="List causal discovery execution job statuses",
)
def list_discovery_jobs(
    registry: CIFRegistry = Depends(get_registry),
    principal: Principal = Depends(get_current_principal),
    security: SecurityService = Depends(get_security_service),
) -> list[DiscoveryJobStatus]:
    jobs = registry.causal_discovery_service.list_jobs()
    return filter_visible_items(principal, security, "dataset", jobs, lambda j: j.dataset_id)


@router.get(
    "/jobs/{job_id}",
    response_model=DiscoveryJobStatus,
    summary="Retrieve status for one causal discovery job",
)
def get_discovery_job(
    job_id: str,
    registry: CIFRegistry = Depends(get_registry),
    principal: Principal = Depends(get_current_principal),
    security: SecurityService = Depends(get_security_service),
) -> DiscoveryJobStatus:
    job = registry.causal_discovery_service.get_job(job_id)
    security.assert_can_read(principal, "dataset", job.dataset_id)
    return job


@router.get(
    "/results",
    response_model=list[DiscoveryResultRecord],
    summary="List all persisted causal discovery results (non-overwriting history)",
)
def list_discovery_results(
    registry: CIFRegistry = Depends(get_registry),
    principal: Principal = Depends(get_current_principal),
    security: SecurityService = Depends(get_security_service),
) -> list[DiscoveryResultRecord]:
    results = registry.causal_discovery_service.list_results()
    if principal.is_admin:
        return results
    return [
        r
        for r in results
        if security.can_read_artifact(principal, "discovery_result", r.result_id)
        or (r.graph_id and security.can_read_artifact(principal, "causal_graph", r.graph_id))
    ]


@router.get(
    "/results/{result_id}",
    response_model=DiscoveryResultRecord,
    summary="Retrieve full discovery result record, assumptions, limitations, and provenance",
)
def get_discovery_result(
    result_id: str,
    registry: CIFRegistry = Depends(get_registry),
    principal: Principal = Depends(get_current_principal),
    security: SecurityService = Depends(get_security_service),
) -> DiscoveryResultRecord:
    # Check authorization BEFORE service lookup to avoid artifact ID-existence probing (H3)
    if not principal.is_admin and not security.can_read_artifact(principal, "discovery_result", result_id):
        # Allow read only if the corresponding graph was explicitly granted visibility
        candidate = registry.causal_discovery_service.result_manager.results.get(result_id)
        graph_ok = (
            candidate is not None
            and candidate.graph_id is not None
            and security.can_read_artifact(principal, "causal_graph", candidate.graph_id)
        )
        if not graph_ok:
            security.assert_can_read(principal, "discovery_result", result_id)
    return registry.causal_discovery_service.get_result(result_id)


@router.get(
    "/graphs/{graph_id}/metadata",
    response_model=DiscoveryResultRecord,
    summary="Retrieve discovery metadata, assumptions, and validation report for a candidate graph",
)
def get_graph_metadata(
    graph_id: str,
    registry: CIFRegistry = Depends(get_registry),
    principal: Principal = Depends(get_current_principal),
    security: SecurityService = Depends(get_security_service),
) -> DiscoveryResultRecord:
    security.assert_can_read(principal, "causal_graph", graph_id)
    return registry.causal_discovery_service.get_by_graph_id(graph_id)


@router.get(
    "/graphs/{graph_id}",
    response_model=CandidateCausalGraph,
    summary="Retrieve standardized candidate causal graph structure (nodes & edges)",
)
def get_graph_structure(
    graph_id: str,
    registry: CIFRegistry = Depends(get_registry),
    principal: Principal = Depends(get_current_principal),
    security: SecurityService = Depends(get_security_service),
) -> CandidateCausalGraph:
    security.assert_can_read(principal, "causal_graph", graph_id)
    return registry.causal_discovery_service.get_graph(graph_id)


@router.post(
    "/graphs/validate",
    response_model=GraphValidationReport,
    summary="Validate a candidate causal graph structure against acyclicity and optional domain constraints",
)
def validate_candidate_graph(
    payload: GraphValidationRequest,
    registry: CIFRegistry = Depends(get_registry),
) -> GraphValidationReport:
    return registry.causal_discovery_service.validate_candidate_graph(
        payload.graph,
        domain_knowledge=payload.domain_knowledge,
    )


@router.post(
    "/compare",
    response_model=DiscoveryComparisonReport,
    summary="Compare two or more causal discovery results for skeleton/orientation agreement",
)
def compare_discovery_results(
    payload: DiscoveryComparisonRequest,
    registry: CIFRegistry = Depends(get_registry),
    principal: Principal = Depends(get_current_principal),
    security: SecurityService = Depends(get_security_service),
) -> DiscoveryComparisonReport:
    refs = [("discovery_result", rid) for rid in payload.result_ids]
    with guard_demo_execution(principal, security, refs=refs):
        return registry.causal_discovery_service.compare_results(payload.result_ids)
