"""Dataset ingestion, metadata, preview, quality assessment, and preprocessing endpoints (Phases 1 & 2)."""

from __future__ import annotations

from contextlib import nullcontext
from typing import Any

from fastapi import APIRouter, Depends, File, Form, HTTPException, Query, UploadFile, status

from cif.api.v1.deps import get_registry, get_workspace_pool
from cif.core.exceptions import FileSizeLimitError, ResourceNotFoundError
from cif.core.logging import get_logger
from cif.core.registry import CIFRegistry
from cif.preprocessing import compute_config_hash
from cif.security import Principal, SecurityService, WorkspaceRegistryPool, get_current_principal, get_security_service
from cif.security.guards import filter_visible_items, sanitize_artifact_paths, sanitize_dataset_metadata
from cif.schemas.common import DomainType, MissingDataPolicy
from cif.schemas.dataset import DatasetMetadata
from cif.schemas.dataset_intelligence import (
    AdaptiveValidationRequest,
    AdaptiveValidationSummary,
    DatasetIntelligenceOverrideRequest,
    DatasetIntelligenceProfile,
    DatasetIntelligenceProfileVersionSummary,
    DomainSliceRequest,
    DomainSliceResponse,
    MultiDomainComparisonReport,
)
from cif.schemas.ingestion import (
    DataQualityReport,
    DatasetDetailResponse,
    DatasetPreviewResponse,
    DatasetRecordState,
    DatasetUploadResponse,
    PreprocessingConfig,
    PreprocessingConfigRecord,
    PreprocessingResult,
)

router = APIRouter(prefix="/datasets", tags=["Dataset Management"])
logger = get_logger("api.datasets")


@router.get(
    "",
    response_model=list[DatasetMetadata],
    summary="List all registered datasets",
)
def list_datasets(
    registry: CIFRegistry = Depends(get_registry),
    principal: Principal = Depends(get_current_principal),
    security: SecurityService = Depends(get_security_service),
) -> list[DatasetMetadata]:
    visible = filter_visible_items(
        principal,
        security,
        "dataset",
        registry.datasets.values(),
        lambda ds: ds.dataset_id,
    )
    return [sanitize_dataset_metadata(ds, principal) for ds in visible]


@router.post(
    "/upload",
    response_model=DatasetUploadResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Upload and register a CSV, Excel (.xlsx), or JSON dataset with provenance tracking",
)
async def upload_dataset(
    file: UploadFile = File(..., description="Dataset file (.csv, .xlsx, or .json)."),
    domain_type: DomainType = Form(default=DomainType.HEALTHCARE),
    dataset_name: str | None = Form(default=None),
    description: str = Form(default=""),
    missing_data_policy: MissingDataPolicy = Form(default=MissingDataPolicy.FLAG_AND_PRESERVE),
    treatment_column: str | None = Form(default=None),
    outcome_column: str | None = Form(default=None),
    confounder_columns: str | None = Form(
        default=None,
        description="Optional comma-separated list of confounder column names.",
    ),
    dataset_id: str | None = Form(default=None),
    registry: CIFRegistry = Depends(get_registry),
    principal: Principal = Depends(get_current_principal),
    workspace_pool: WorkspaceRegistryPool = Depends(get_workspace_pool),
) -> DatasetUploadResponse:
    filename = file.filename or "uploaded_dataset"
    max_bytes = registry.ingestion_service.max_upload_size_bytes
    chunks: list[bytes] = []
    total_read = 0
    chunk_size = 1024 * 1024
    while True:
        chunk = await file.read(chunk_size)
        if not chunk:
            break
        total_read += len(chunk)
        if total_read > max_bytes:
            raise FileSizeLimitError(
                f"Uploaded file '{filename}' exceeds maximum allowed size of {max_bytes} bytes.",
                size_bytes=total_read,
                max_size_bytes=max_bytes,
            )
        chunks.append(chunk)
    content = b"".join(chunks)
    if principal.is_user and principal.user_id:
        workspace_pool.check_upload_quota(principal.user_id, len(content))
    parsed_confounders = (
        [c.strip() for c in confounder_columns.split(",") if c.strip()]
        if confounder_columns
        else []
    )

    response, df = registry.ingestion_service.ingest_uploaded_file(
        filename=filename,
        content=content,
        domain_type=domain_type,
        domain_registry=registry.domains,
        dataset_name=dataset_name,
        description=description,
        missing_data_policy=missing_data_policy,
        treatment_column=treatment_column,
        outcome_column=outcome_column,
        confounder_columns=parsed_confounders,
        dataset_id=dataset_id,
    )

    # Register immutable raw dataset and metadata
    registry.datasets[response.dataset_id] = response.metadata
    registry.raw_dataframes[response.dataset_id] = df
    registry.dataset_processed_index.setdefault(response.dataset_id, [])

    # Generate initial versioned Dataset Intelligence Profile (read-only; never alters raw data)
    try:
        registry.dataset_intelligence_service.build_and_persist_profile(
            dataset_id=response.dataset_id,
            registry=registry,
            version_id="raw",
            trigger_reason="dataset_upload",
            persist_new_version=True,
        )
    except Exception as exc:
        logger.warning(
            "Initial Dataset Intelligence Profile generation deferred",
            extra={"dataset_id": response.dataset_id, "error": str(exc)},
        )

    if principal.is_user and principal.user_id:
        workspace_pool.measure_storage_bytes(principal.user_id)

    logger.info(
        "Dataset upload endpoint succeeded",
        extra={"dataset_id": response.dataset_id, "file_format": response.file_format},
    )
    if not principal.is_admin:
        return response.model_copy(
            update={
                "raw_storage_path": f"cif://datasets/{response.dataset_id}",
                "metadata": sanitize_dataset_metadata(response.metadata, principal),
            }
        )
    return response


@router.post(
    "/validate",
    status_code=status.HTTP_200_OK,
    summary="Validate a DatasetMetadata contract against core schemas and domain adapter rules",
)
def validate_dataset_contract(
    dataset: DatasetMetadata,
    register: bool = Query(
        default=False,
        description="If true and validation passes with zero domain issues, register metadata in session store.",
    ),
    registry: CIFRegistry = Depends(get_registry),
    principal: Principal = Depends(get_current_principal),
) -> dict[str, Any]:
    if register and not principal.is_admin:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail={
                "error_code": "INSUFFICIENT_PERMISSIONS",
                "message": "Only Admins may register datasets into the CIF registry.",
            },
        )
    domain_issues: list[str] = []
    if dataset.domain.domain_type.value in registry.domains.registered_domains():
        adapter = registry.domains.get(dataset.domain.domain_type)
        domain_issues = adapter.validate_dataset_metadata(dataset)

    valid = len(domain_issues) == 0
    registered = False
    if register and valid:
        registry.datasets[dataset.dataset_id] = dataset
        registered = True

    return {
        "valid": valid,
        "registered": registered,
        "dataset_id": dataset.dataset_id,
        "feature_count": dataset.feature_count,
        "missing_data_policy": dataset.missing_data_policy.value,
        "domain_issues": domain_issues,
    }


@router.get(
    "/{dataset_id}",
    response_model=DatasetMetadata,
    summary="Fetch a registered dataset metadata contract by ID",
)
def get_dataset(
    dataset_id: str,
    registry: CIFRegistry = Depends(get_registry),
    principal: Principal = Depends(get_current_principal),
    security: SecurityService = Depends(get_security_service),
) -> DatasetMetadata:
    security.assert_can_read(principal, "dataset", dataset_id)
    return sanitize_dataset_metadata(registry.get_dataset_metadata(dataset_id), principal)


@router.get(
    "/{dataset_id}/metadata",
    response_model=DatasetDetailResponse,
    summary="Fetch extended dataset metadata, ingestion provenance, and available processed versions",
)
def get_dataset_metadata_detail(
    dataset_id: str,
    registry: CIFRegistry = Depends(get_registry),
    principal: Principal = Depends(get_current_principal),
    security: SecurityService = Depends(get_security_service),
) -> DatasetDetailResponse:
    security.assert_can_read(principal, "dataset", dataset_id)
    raw_metadata = registry.get_dataset_metadata(dataset_id)
    extras = raw_metadata.extra_attributes
    return DatasetDetailResponse(
        dataset_id=dataset_id,
        metadata=sanitize_dataset_metadata(raw_metadata, principal),
        has_tabular_data=dataset_id in registry.raw_dataframes,
        record_state=DatasetRecordState.OBSERVED_RAW,
        file_format=extras.get("file_format"),
        original_filename=extras.get("original_filename"),
        file_size_bytes=extras.get("file_size_bytes"),
        sha256_checksum=extras.get("sha256_checksum"),
        processed_versions=list(registry.dataset_processed_index.get(dataset_id, [])),
        saved_preprocessing_config=registry.preprocessing_configs.get(dataset_id),
    )


@router.get(
    "/{dataset_id}/preview",
    response_model=DatasetPreviewResponse,
    summary="Preview observed raw or transformed dataset rows with pagination",
)
def preview_dataset(
    dataset_id: str,
    version: str = Query(default="raw", description="'raw' or a processed_dataset_id."),
    offset: int = Query(default=0, ge=0),
    limit: int = Query(default=25, ge=1, le=200),
    registry: CIFRegistry = Depends(get_registry),
    principal: Principal = Depends(get_current_principal),
    security: SecurityService = Depends(get_security_service),
) -> DatasetPreviewResponse:
    security.assert_can_preview(principal, dataset_id)
    metadata = registry.get_dataset_metadata(dataset_id)
    df, record_state, resolved_version = registry.get_dataframe(dataset_id, version)
    return registry.ingestion_service.build_preview(
        dataset_id=dataset_id,
        df=df,
        metadata=metadata,
        version_id=resolved_version,
        record_state=record_state,
        offset=offset,
        limit=limit,
    )


@router.get(
    "/{dataset_id}/quality",
    response_model=DataQualityReport,
    summary="Run read-only data quality assessment and feature profiling without modifying data",
)
def assess_dataset_quality(
    dataset_id: str,
    version: str = Query(default="raw", description="'raw' or a processed_dataset_id."),
    registry: CIFRegistry = Depends(get_registry),
    principal: Principal = Depends(get_current_principal),
    security: SecurityService = Depends(get_security_service),
) -> DataQualityReport:
    security.assert_can_read(principal, "dataset", dataset_id)
    metadata = registry.get_dataset_metadata(dataset_id)
    df, record_state, resolved_version = registry.get_dataframe(dataset_id, version)
    return registry.quality_engine.assess(
        dataset_id=dataset_id,
        df=df,
        metadata=metadata,
        version_id=resolved_version,
        record_state=record_state,
    )


@router.get(
    "/{dataset_id}/preprocessing/config",
    response_model=PreprocessingConfigRecord,
    summary="Retrieve saved preprocessing configuration (or explicit default) for a dataset",
)
def get_preprocessing_config(
    dataset_id: str,
    registry: CIFRegistry = Depends(get_registry),
    principal: Principal = Depends(get_current_principal),
    security: SecurityService = Depends(get_security_service),
) -> PreprocessingConfigRecord:
    security.assert_can_read(principal, "dataset", dataset_id)
    registry.get_dataset_metadata(dataset_id)
    existing = registry.preprocessing_configs.get(dataset_id)
    if existing is not None:
        return existing
    default_cfg = PreprocessingConfig()
    return PreprocessingConfigRecord(
        dataset_id=dataset_id,
        config=default_cfg,
        config_hash=compute_config_hash(default_cfg),
    )


@router.put(
    "/{dataset_id}/preprocessing/config",
    response_model=PreprocessingConfigRecord,
    summary="Validate and save an explicit preprocessing configuration for a dataset",
)
def save_preprocessing_config(
    dataset_id: str,
    config: PreprocessingConfig,
    registry: CIFRegistry = Depends(get_registry),
) -> PreprocessingConfigRecord:
    registry.get_dataset_metadata(dataset_id)
    record = PreprocessingConfigRecord(
        dataset_id=dataset_id,
        config=config,
        config_hash=compute_config_hash(config),
    )
    registry.preprocessing_configs[dataset_id] = record
    return record


@router.post(
    "/{dataset_id}/preprocess",
    response_model=PreprocessingResult,
    status_code=status.HTTP_201_CREATED,
    summary="Execute configured preprocessing on a copy of the raw dataset and preserve a full audit trail",
)
def execute_preprocessing(
    dataset_id: str,
    config: PreprocessingConfig | None = None,
    registry: CIFRegistry = Depends(get_registry),
    principal: Principal = Depends(get_current_principal),
    workspace_pool: WorkspaceRegistryPool = Depends(get_workspace_pool),
) -> PreprocessingResult:
    if principal.is_user and principal.user_id:
        workspace_pool.check_storage_quota(principal.user_id)
    slot = (
        workspace_pool.acquire_user_compute_slot(principal.user_id, operation="datasets.preprocess")
        if principal.is_user and principal.user_id
        else nullcontext()
    )
    with slot:
        metadata = registry.get_dataset_metadata(dataset_id)
        raw_df, _, _ = registry.get_dataframe(dataset_id, "raw")

        resolved_config = config
        if resolved_config is None:
            saved = registry.preprocessing_configs.get(dataset_id)
            resolved_config = saved.config if saved is not None else PreprocessingConfig()
        else:
            registry.preprocessing_configs[dataset_id] = PreprocessingConfigRecord(
                dataset_id=dataset_id,
                config=resolved_config,
                config_hash=compute_config_hash(resolved_config),
            )

        result, processed_df = registry.preprocessing_engine.run_preprocessing(
            source_dataset_id=dataset_id,
            raw_df=raw_df,
            metadata=metadata,
            config=resolved_config,
        )

        registry.processed_dataframes[result.processed_dataset_id] = processed_df
        registry.processed_results[result.processed_dataset_id] = result
        registry.dataset_processed_index.setdefault(dataset_id, []).append(result.processed_dataset_id)
        if principal.is_user and principal.user_id:
            workspace_pool.measure_storage_bytes(principal.user_id)
        return sanitize_artifact_paths(result, principal, logical_uri=f"cif://datasets/{dataset_id}/processed/{result.processed_dataset_id}")


@router.get(
    "/{dataset_id}/processed",
    response_model=list[PreprocessingResult],
    summary="List all transformed preprocessing runs and audit trails for a dataset",
)
def list_processed_versions(
    dataset_id: str,
    registry: CIFRegistry = Depends(get_registry),
    principal: Principal = Depends(get_current_principal),
    security: SecurityService = Depends(get_security_service),
) -> list[PreprocessingResult]:
    security.assert_can_read(principal, "dataset", dataset_id)
    registry.get_dataset_metadata(dataset_id)
    version_ids = registry.dataset_processed_index.get(dataset_id, [])
    return [
        sanitize_artifact_paths(
            registry.processed_results[vid],
            principal,
            logical_uri=f"cif://datasets/{dataset_id}/processed/{vid}",
        )
        for vid in version_ids
        if vid in registry.processed_results
    ]


# ── Dataset-Adaptive Intelligence Engine Endpoints (Phases 1–6) ──────────────


@router.get(
    "/{dataset_id}/intelligence",
    response_model=DatasetIntelligenceProfile,
    summary="Retrieve or compute the Dataset Intelligence Profile (variable roles, multi-domain, 8-workspace orchestration, validation)",
)
def get_dataset_intelligence_profile(
    dataset_id: str,
    version: str = Query(default="raw", description="'raw' or a processed_dataset_id."),
    persist_new_version: bool = Query(
        default=False,
        description="If true, records a fresh versioned snapshot even when no overrides changed.",
    ),
    registry: CIFRegistry = Depends(get_registry),
    principal: Principal = Depends(get_current_principal),
    security: SecurityService = Depends(get_security_service),
) -> DatasetIntelligenceProfile:
    security.assert_can_read(principal, "dataset", dataset_id)
    allow_persist = persist_new_version and principal.is_admin
    return registry.dataset_intelligence_service.build_and_persist_profile(
        dataset_id=dataset_id,
        registry=registry,
        version_id=version,
        trigger_reason="explicit_refresh" if allow_persist else "profile_view",
        persist_new_version=allow_persist,
    )


@router.get(
    "/{dataset_id}/intelligence/versions",
    response_model=list[DatasetIntelligenceProfileVersionSummary],
    summary="List persisted versioned Dataset Intelligence Profile snapshots with provenance",
)
def list_dataset_intelligence_versions(
    dataset_id: str,
    registry: CIFRegistry = Depends(get_registry),
    principal: Principal = Depends(get_current_principal),
    security: SecurityService = Depends(get_security_service),
) -> list[DatasetIntelligenceProfileVersionSummary]:
    security.assert_can_read(principal, "dataset", dataset_id)
    registry.get_dataset_metadata(dataset_id)
    return registry.dataset_intelligence_service.list_profile_versions(dataset_id)


@router.put(
    "/{dataset_id}/intelligence/overrides",
    response_model=DatasetIntelligenceProfile,
    summary="Persist user-confirmed variable type, causal role, leakage, or domain classification overrides",
)
def save_dataset_intelligence_overrides(
    dataset_id: str,
    request: DatasetIntelligenceOverrideRequest,
    version: str = Query(default="raw"),
    registry: CIFRegistry = Depends(get_registry),
) -> DatasetIntelligenceProfile:
    try:
        return registry.dataset_intelligence_service.apply_user_overrides(
            dataset_id=dataset_id,
            request=request,
            registry=registry,
            version_id=version,
        )
    except ValueError as exc:
        raise HTTPException(
            status_code=422,
            detail={"error_code": "INVALID_INTELLIGENCE_OVERRIDE", "message": str(exc)},
        ) from exc


@router.post(
    "/{dataset_id}/intelligence/validate",
    response_model=AdaptiveValidationSummary,
    summary="Run Phase 4 pre-execution Adaptive Scientific Validation without weakening existing refusal safeguards",
)
def validate_dataset_adaptively(
    dataset_id: str,
    request: AdaptiveValidationRequest | None = None,
    registry: CIFRegistry = Depends(get_registry),
    principal: Principal = Depends(get_current_principal),
    security: SecurityService = Depends(get_security_service),
) -> AdaptiveValidationSummary:
    security.assert_can_read(principal, "dataset", dataset_id)
    return registry.dataset_intelligence_service.validate_for_execution(
        dataset_id=dataset_id,
        request=request or AdaptiveValidationRequest(),
        registry=registry,
    )


@router.get(
    "/{dataset_id}/intelligence/domain-comparison",
    response_model=MultiDomainComparisonReport,
    summary="Inspect Phase 3 multi-domain stratum diagnostics, heterogeneity, and anti-pooling safeguards",
)
def compare_dataset_domains(
    dataset_id: str,
    version: str = Query(default="raw"),
    registry: CIFRegistry = Depends(get_registry),
    principal: Principal = Depends(get_current_principal),
    security: SecurityService = Depends(get_security_service),
) -> MultiDomainComparisonReport:
    security.assert_can_read(principal, "dataset", dataset_id)
    return registry.dataset_intelligence_service.compare_domains(
        dataset_id=dataset_id,
        registry=registry,
        version_id=version,
    )


@router.post(
    "/{dataset_id}/intelligence/extract-domain",
    response_model=DomainSliceResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Materialize an immutable, provenance-linked child dataset restricted to one domain stratum",
)
def extract_dataset_domain_slice(
    dataset_id: str,
    request: DomainSliceRequest,
    registry: CIFRegistry = Depends(get_registry),
    principal: Principal = Depends(get_current_principal),
    workspace_pool: WorkspaceRegistryPool = Depends(get_workspace_pool),
) -> DomainSliceResponse:
    if principal.is_user and principal.user_id:
        workspace_pool.check_upload_quota(principal.user_id, 0)
    slot = (
        workspace_pool.acquire_user_compute_slot(principal.user_id, operation="datasets.extract_domain")
        if principal.is_user and principal.user_id
        else nullcontext()
    )
    with slot:
        try:
            res = registry.dataset_intelligence_service.extract_domain_slice(
                dataset_id=dataset_id,
                request=request,
                registry=registry,
            )
            if principal.is_user and principal.user_id:
                workspace_pool.measure_storage_bytes(principal.user_id)
            return sanitize_artifact_paths(res, principal)
        except ValueError as exc:
            raise HTTPException(
                status_code=422,
                detail={"error_code": "INVALID_DOMAIN_SLICE", "message": str(exc)},
            ) from exc
