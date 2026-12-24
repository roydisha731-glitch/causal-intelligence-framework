"""Versioned FastAPI endpoints for Stage 6: Causal Identification Engine."""

from __future__ import annotations

from fastapi import APIRouter, Depends, Query, status

from cif.api.v1.deps import get_registry
from cif.causal_estimation.validator import revalidate_identification_for_estimation
from cif.core.registry import CIFRegistry
from cif.security import Principal, SecurityService, get_current_principal, get_security_service
from cif.security.guards import filter_visible_items, guard_demo_execution, register_if_reviewer_sandbox
from cif.schemas.causal_identification import (
    AdjustmentSetCandidate,
    CausalQuery,
    CausalQueryValidationReport,
    IdentificationMethodDescriptor,
    IdentificationResultRecord,
)

router = APIRouter(prefix="/causal-identification", tags=["Causal Identification (Stage 6)"])


def _attach_revalidation(
    record: IdentificationResultRecord,
    registry: CIFRegistry,
) -> IdentificationResultRecord:
    """Attach read-only live revalidation and CPDAG orientation diagnostics without mutating persisted records."""
    dataset_meta = registry.datasets.get(record.dataset_id)
    df = None
    if dataset_meta is not None:
        try:
            df, _, _ = registry.get_dataframe(record.dataset_id, record.dataset_version)
        except Exception:
            df = None
    graph_rec = registry.causal_discovery_service.result_manager.graphs_by_id.get(record.graph_id)
    registered_graph = (
        graph_rec.candidate_graph if graph_rec is not None else record.query.inline_graph
    )
    summary = revalidate_identification_for_estimation(
        record,
        graph=registered_graph,
        dataset_meta=dataset_meta,
        df=df,
        domain_registry=registry.domains,
    )
    updates: dict[str, object] = {"current_revalidation": summary}

    # Read-only hydration of per-orientation & edge-disagreement diagnostics for historical CPDAG records
    cpdag = record.cpdag_orientation_summary
    if (
        cpdag is not None
        and cpdag.has_unresolved_orientations
        and not cpdag.evaluated_orientations
        and registered_graph is not None
        and df is not None
        and record.treatment in df.columns
        and record.outcome in df.columns
    ):
        try:
            enriched, _ = registry.causal_identification_service.adjustment_finder.evaluate_cpdag_backdoor_orientations(
                registered_graph,
                record.treatment,
                record.outcome,
                available_columns=set(df.columns),
                extra_unobserved_confounders=record.query.unobserved_confounders,
                max_orientations=record.query.max_admissible_orientations,
            )
            updates["cpdag_orientation_summary"] = cpdag.model_copy(
                update={
                    "evaluated_orientations": enriched.evaluated_orientations,
                    "unresolved_edge_diagnostics": enriched.unresolved_edge_diagnostics,
                    "disagreement_edges": enriched.disagreement_edges,
                    "constraint_guidance": enriched.constraint_guidance,
                }
            )
        except Exception:
            pass

    return record.model_copy(update=updates)


@router.get(
    "/methods",
    response_model=list[IdentificationMethodDescriptor],
    summary="List registered graphical causal identification methods and assumptions",
)
def list_identification_methods(
    registry: CIFRegistry = Depends(get_registry),
) -> list[IdentificationMethodDescriptor]:
    return registry.causal_identification_service.list_methods()


@router.post(
    "/validate",
    response_model=CausalQueryValidationReport,
    summary="Validate a causal query against dataset support and candidate graph structure",
)
def validate_causal_query(
    query: CausalQuery,
    registry: CIFRegistry = Depends(get_registry),
    principal: Principal = Depends(get_current_principal),
    security: SecurityService = Depends(get_security_service),
) -> CausalQueryValidationReport:
    security.assert_can_read(principal, "dataset", query.dataset_id)
    if query.graph_id:
        security.assert_can_read(principal, "causal_graph", query.graph_id)
    dataset_meta = registry.get_dataset_metadata(query.dataset_id)
    df, _, _ = registry.get_dataframe(query.dataset_id, query.dataset_version)
    return registry.causal_identification_service.validate_query(
        query,
        df,
        dataset_meta,
        discovery_service=registry.causal_discovery_service,
        domain_registry=registry.domains,
    )


@router.post(
    "/run",
    response_model=IdentificationResultRecord,
    status_code=status.HTTP_201_CREATED,
    summary="Execute graphical causal identification (backdoor, frontdoor, IV) and persist provenance",
)
def run_causal_identification(
    query: CausalQuery,
    registry: CIFRegistry = Depends(get_registry),
    principal: Principal = Depends(get_current_principal),
    security: SecurityService = Depends(get_security_service),
) -> IdentificationResultRecord:
    refs: list[tuple[str, str | None]] = [("dataset", query.dataset_id)]
    if query.graph_id:
        refs.append(("causal_graph", query.graph_id))
    with guard_demo_execution(principal, security, refs=refs):
        dataset_meta = registry.get_dataset_metadata(query.dataset_id)
        df, _, _ = registry.get_dataframe(query.dataset_id, query.dataset_version)
        schema_hash = (
            dataset_meta.provenance.extra_metadata.get("sha256_checksum")
            or dataset_meta.provenance.config_hash
            if dataset_meta.provenance
            else None
        )
        record = registry.causal_identification_service.run_identification(
            query,
            df,
            dataset_meta,
            schema_hash=schema_hash,
            discovery_service=registry.causal_discovery_service,
            domain_registry=registry.domains,
        )
        register_if_reviewer_sandbox(principal, security, "identification", record.identification_id, registry=registry)
        return _attach_revalidation(record, registry)


@router.get(
    "/results",
    response_model=list[IdentificationResultRecord],
    summary="List all persisted Stage 6 causal identification results",
)
def list_identification_results(
    dataset_id: str | None = Query(default=None, description="Optional dataset_id filter."),
    graph_id: str | None = Query(default=None, description="Optional graph_id filter."),
    identifiable_only: bool = Query(
        default=False,
        description="If true, return only results where is_identifiable is true.",
    ),
    registry: CIFRegistry = Depends(get_registry),
    principal: Principal = Depends(get_current_principal),
    security: SecurityService = Depends(get_security_service),
) -> list[IdentificationResultRecord]:
    records = registry.causal_identification_service.list_results(
        dataset_id=dataset_id,
        graph_id=graph_id,
        identifiable_only=identifiable_only,
    )
    visible = filter_visible_items(principal, security, "identification", records, lambda r: r.identification_id)
    return [_attach_revalidation(rec, registry) for rec in visible]


@router.get(
    "/results/{identification_id}",
    response_model=IdentificationResultRecord,
    summary="Retrieve a specific Stage 6 causal identification result by ID",
)
def get_identification_result(
    identification_id: str,
    registry: CIFRegistry = Depends(get_registry),
    principal: Principal = Depends(get_current_principal),
    security: SecurityService = Depends(get_security_service),
) -> IdentificationResultRecord:
    security.assert_can_read(principal, "identification", identification_id)
    record = registry.causal_identification_service.get_result(identification_id)
    return _attach_revalidation(record, registry)


@router.get(
    "/results/{identification_id}/adjustment-sets",
    response_model=list[AdjustmentSetCandidate],
    summary="List all valid adjustment sets discovered for a Stage 6 identification result",
)
def list_adjustment_sets(
    identification_id: str,
    registry: CIFRegistry = Depends(get_registry),
    principal: Principal = Depends(get_current_principal),
    security: SecurityService = Depends(get_security_service),
) -> list[AdjustmentSetCandidate]:
    security.assert_can_read(principal, "identification", identification_id)
    return registry.causal_identification_service.get_adjustment_sets(identification_id)
