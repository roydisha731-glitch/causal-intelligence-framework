"""Personal workspace management endpoints for Registered Users (quotas, sample cloning, safe deletion)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from fastapi import APIRouter, Depends, HTTPException, Request, Response, status

from cif.api.v1.deps import get_admin_registry, get_app_settings, get_registry, get_workspace_pool
from cif.core.config import CIFSettings
from cif.core.registry import CIFRegistry
from cif.schemas.ingestion import DatasetUploadResponse
from cif.security import (
    DeleteAccountRequest,
    Principal,
    SecurityService,
    Visibility,
    WorkspaceRegistryPool,
    WorkspaceSummaryResponse,
    get_current_principal,
    get_security_service,
)
from cif.security.guards import sanitize_dataset_metadata

router = APIRouter(prefix="/workspace", tags=["Personal Workspace & Quotas"])


def _require_registered_user_id(principal: Principal) -> str:
    if not principal.is_user or not principal.user_id:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail={
                "error_code": "WORKSPACE_ENDPOINT_USER_ONLY",
                "message": "This endpoint is scoped strictly to self-registered user workspaces.",
            },
        )
    return principal.user_id


@router.get(
    "/summary",
    response_model=WorkspaceSummaryResponse,
    summary="Return current workspace storage/compute quotas and personal artifact counts",
)
def get_workspace_summary(
    principal: Principal = Depends(get_current_principal),
    security: SecurityService = Depends(get_security_service),
    workspace_pool: WorkspaceRegistryPool = Depends(get_workspace_pool),
    admin_registry: CIFRegistry = Depends(get_admin_registry),
) -> WorkspaceSummaryResponse:
    if principal.is_user and principal.user_id:
        return workspace_pool.get_workspace_summary(principal.user_id, principal.role)

    def _count_visible(artifact_type: str, ids: list[str | None]) -> int:
        if principal.is_admin:
            return len(ids)
        return sum(1 for aid in ids if aid and security.can_read_artifact(principal, artifact_type, aid))

    counts = {
        "datasets": _count_visible("dataset", [d.dataset_id for d in admin_registry.datasets.values()]),
        "models": _count_visible("model", [m.model_id for m in admin_registry.predictive_service.list_models()]),
        "discovery_results": _count_visible(
            "discovery_result", [r.result_id for r in admin_registry.causal_discovery_service.list_results()]
        ),
        "identifications": _count_visible(
            "identification", [r.identification_id for r in admin_registry.causal_identification_service.list_results()]
        ),
        "estimations": _count_visible(
            "estimation", [r.estimation_id for r in admin_registry.causal_estimation_service.list_results()]
        ),
        "scms": _count_visible("scm", [s.scm_id for s in admin_registry.counterfactual_service.list_scms()]),
        "counterfactual_runs": _count_visible(
            "counterfactual_run", [r.run_id for r in admin_registry.counterfactual_service.list_runs()]
        ),
        "explanations": _count_visible(
            "explanation", [e.explanation_id for e in admin_registry.explainability_service.list_results()]
        ),
        "reliability_reports": _count_visible(
            "reliability", [r.reliability_id for r in admin_registry.reliability_service.list_results()]
        ),
        "evidence_reports": _count_visible(
            "evidence", [e.evidence_id for e in admin_registry.evidence_service.list_results()]
        ),
        "decisions": _count_visible(
            "decision", [d.decision_id for d in admin_registry.decision_service.list_results()]
        ),
        "recommendations": _count_visible(
            "recommendation", [r.recommendation_id for r in admin_registry.recommendation_service.list_results()]
        ),
        "experiments": _count_visible("experiment", [e.experiment_id for e in admin_registry.experiments.values()]),
    }
    return WorkspaceSummaryResponse(
        user_id=principal.user_id or principal.role.value,
        role=principal.role,
        quota=None,
        counts=counts,
    )


@router.post(
    "/clone-sample/{dataset_id}",
    response_model=DatasetUploadResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Clone an explicitly published public sample dataset into the user's own isolated workspace",
)
def clone_public_sample_dataset(
    dataset_id: str,
    request: Request,
    principal: Principal = Depends(get_current_principal),
    security: SecurityService = Depends(get_security_service),
    admin_registry: CIFRegistry = Depends(get_admin_registry),
    user_registry: CIFRegistry = Depends(get_registry),
    workspace_pool: WorkspaceRegistryPool = Depends(get_workspace_pool),
) -> DatasetUploadResponse:
    user_id = _require_registered_user_id(principal)
    vis = security.get_visibility("dataset", dataset_id)
    if vis.visibility != Visibility.PUBLISHED_PUBLIC or not vis.allow_raw_preview:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail={
                "error_code": "SAMPLE_DATASET_NOT_CLONABLE",
                "message": "Only explicitly published public sample datasets with raw preview enabled may be cloned.",
            },
        )
    if dataset_id not in admin_registry.datasets:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail={"error_code": "SAMPLE_NOT_FOUND", "message": "Published sample dataset was not found."},
        )

    src_meta = admin_registry.get_dataset_metadata(dataset_id)
    raw_bytes: bytes
    filename: str
    raw_path_str = src_meta.source_uri or (src_meta.extra_attributes or {}).get("raw_storage_path")
    if raw_path_str and Path(raw_path_str).is_file():
        raw_path = Path(raw_path_str)
        raw_bytes = raw_path.read_bytes()
        filename = (src_meta.extra_attributes or {}).get("original_filename") or raw_path.name
    elif dataset_id in admin_registry.raw_dataframes:
        df_src = admin_registry.raw_dataframes[dataset_id]
        raw_bytes = df_src.to_csv(index=False).encode("utf-8")
        filename = f"{dataset_id}_sample.csv"
    else:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail={"error_code": "SAMPLE_DATA_UNAVAILABLE", "message": "Sample dataset tabular data is unavailable."},
        )

    workspace_pool.check_upload_quota(user_id, len(raw_bytes))

    response, df = user_registry.ingestion_service.ingest_uploaded_file(
        filename=filename,
        content=raw_bytes,
        domain_type=src_meta.domain.domain_type,
        domain_registry=user_registry.domains,
        dataset_name=f"{src_meta.name} (Workspace Copy)",
        description=f"Cloned from published CIF sample dataset {dataset_id}. {src_meta.description}".strip(),
        missing_data_policy=src_meta.missing_data_policy,
    )
    user_registry.datasets[response.dataset_id] = response.metadata
    user_registry.raw_dataframes[response.dataset_id] = df
    user_registry.dataset_processed_index.setdefault(response.dataset_id, [])
    try:
        user_registry.dataset_intelligence_service.build_and_persist_profile(
            dataset_id=response.dataset_id,
            registry=user_registry,
            version_id="raw",
            trigger_reason="sample_clone",
            persist_new_version=True,
        )
    except Exception:
        pass
    workspace_pool.measure_storage_bytes(user_id)

    security.record_audit(
        request_id=getattr(request.state, "request_id", None),
        actor_id=user_id,
        actor_role=principal.role.value,
        action="workspace.clone_sample",
        resource_type="dataset",
        resource_id=response.dataset_id,
        status_code=201,
        client_ip=security.resolve_client_ip(request),
        outcome="allowed",
        details={"source_sample_id": dataset_id},
    )
    return response.model_copy(
        update={
            "raw_storage_path": f"cif://datasets/{response.dataset_id}",
            "metadata": sanitize_dataset_metadata(response.metadata, principal),
        }
    )


@router.delete(
    "/datasets/{dataset_id}",
    summary="Safely delete a dataset owned by the current Registered User and reclaim workspace quota",
)
def delete_user_dataset(
    dataset_id: str,
    request: Request,
    principal: Principal = Depends(get_current_principal),
    security: SecurityService = Depends(get_security_service),
    workspace_pool: WorkspaceRegistryPool = Depends(get_workspace_pool),
) -> dict[str, Any]:
    user_id = _require_registered_user_id(principal)
    result = workspace_pool.delete_user_dataset(user_id=user_id, dataset_id=dataset_id)
    security.record_audit(
        request_id=getattr(request.state, "request_id", None),
        actor_id=user_id,
        actor_role=principal.role.value,
        action="workspace.delete_dataset",
        resource_type="dataset",
        resource_id=dataset_id,
        status_code=200,
        client_ip=security.resolve_client_ip(request),
        outcome="allowed",
        details={"removed_files": result["removed_files"]},
    )
    return result


@router.delete(
    "/artifacts/{artifact_type}/{artifact_id}",
    summary="Safely delete a personal artifact owned by the current Registered User",
)
def delete_user_artifact(
    artifact_type: str,
    artifact_id: str,
    request: Request,
    principal: Principal = Depends(get_current_principal),
    security: SecurityService = Depends(get_security_service),
    workspace_pool: WorkspaceRegistryPool = Depends(get_workspace_pool),
) -> dict[str, Any]:
    user_id = _require_registered_user_id(principal)
    result = workspace_pool.delete_user_artifact(
        user_id=user_id,
        artifact_type=artifact_type,
        artifact_id=artifact_id,
    )
    security.record_audit(
        request_id=getattr(request.state, "request_id", None),
        actor_id=user_id,
        actor_role=principal.role.value,
        action="workspace.delete_artifact",
        resource_type=artifact_type,
        resource_id=artifact_id,
        status_code=200,
        client_ip=security.resolve_client_ip(request),
        outcome="allowed",
    )
    return result


@router.delete(
    "/account",
    summary="Permanently delete the Registered User's account, revoke all sessions, and purge their isolated workspace",
)
def delete_own_account(
    payload: DeleteAccountRequest,
    request: Request,
    response: Response,
    principal: Principal = Depends(get_current_principal),
    settings: CIFSettings = Depends(get_app_settings),
    security: SecurityService = Depends(get_security_service),
    workspace_pool: WorkspaceRegistryPool = Depends(get_workspace_pool),
) -> dict[str, Any]:
    user_id = _require_registered_user_id(principal)
    if payload.confirm_phrase.strip() != "DELETE MY WORKSPACE":
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail={
                "error_code": "CONFIRMATION_PHRASE_MISMATCH",
                "message": "Type 'DELETE MY WORKSPACE' exactly to confirm permanent account and workspace deletion.",
            },
        )
    if not security.verify_user_password(user_id, payload.current_password):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail={"error_code": "INVALID_PASSWORD", "message": "Current password is incorrect."},
        )

    workspace_pool.purge_user_workspace(user_id)
    security.store.soft_delete_user(user_id)
    response.delete_cookie(key=settings.session_cookie_name, path="/")
    security.record_audit(
        request_id=getattr(request.state, "request_id", None),
        actor_id=user_id,
        actor_role=principal.role.value,
        action="workspace.delete_account",
        resource_type="user",
        resource_id=user_id,
        status_code=200,
        client_ip=security.resolve_client_ip(request),
        outcome="allowed",
    )
    return {"account_deleted": True, "workspace_purged": True}
