"""Versioned FastAPI endpoints for Stage 3: Predictive Intelligence Engine."""

from __future__ import annotations

from contextlib import nullcontext

from fastapi import APIRouter, Depends, HTTPException, Query, status

from cif.api.v1.deps import get_registry, get_workspace_pool
from cif.core.exceptions import ResourceNotFoundError
from cif.core.registry import CIFRegistry
from cif.security import Principal, SecurityService, WorkspaceRegistryPool, get_current_principal, get_security_service
from cif.security.guards import filter_visible_items, guard_demo_execution, sanitize_artifact_paths
from cif.schemas.predictive import (
    AlgorithmDescriptor,
    BatchPredictionRequest,
    BatchPredictionResponse,
    ModelEvaluationReport,
    PredictiveConfigRecord,
    PredictiveTaskConfig,
    PredictiveTaskType,
    PredictiveValidationReport,
    SinglePredictionRequest,
    SinglePredictionResponse,
    TrainedModelMetadata,
    TrainingJobStatus,
)

router = APIRouter(prefix="/predictive", tags=["Predictive Intelligence Engine"])


@router.get(
    "/algorithms",
    response_model=list[AlgorithmDescriptor],
    summary="List registered baseline classification and regression algorithms",
)
def list_algorithms(
    task_type: PredictiveTaskType | None = Query(default=None),
    registry: CIFRegistry = Depends(get_registry),
) -> list[AlgorithmDescriptor]:
    return registry.predictive_service.list_algorithms(task_type=task_type)


@router.post(
    "/validate",
    response_model=PredictiveValidationReport,
    summary="Validate dataset, target, features, leakage risks, and task compatibility without mutating data",
)
def validate_predictive_task(
    config: PredictiveTaskConfig,
    registry: CIFRegistry = Depends(get_registry),
    principal: Principal = Depends(get_current_principal),
    security: SecurityService = Depends(get_security_service),
) -> PredictiveValidationReport:
    security.assert_can_read(principal, "dataset", config.dataset_id)
    df, _, _ = registry.get_dataframe(config.dataset_id, config.dataset_version)
    return registry.predictive_service.validate_task(df, config)


@router.get(
    "/configs/{dataset_id}",
    response_model=PredictiveConfigRecord,
    summary="Fetch saved predictive task configuration for a dataset",
)
def get_predictive_config(
    dataset_id: str,
    registry: CIFRegistry = Depends(get_registry),
    principal: Principal = Depends(get_current_principal),
    security: SecurityService = Depends(get_security_service),
) -> PredictiveConfigRecord:
    security.assert_can_read(principal, "dataset", dataset_id)
    registry.get_dataset_metadata(dataset_id)
    record = registry.predictive_service.get_task_config(dataset_id)
    if record is None:
        raise ResourceNotFoundError("Predictive configuration for dataset", dataset_id)
    return record


@router.put(
    "/configs/{dataset_id}",
    response_model=PredictiveConfigRecord,
    summary="Save an explicit predictive task configuration for a dataset",
)
def save_predictive_config(
    dataset_id: str,
    config: PredictiveTaskConfig,
    registry: CIFRegistry = Depends(get_registry),
) -> PredictiveConfigRecord:
    registry.get_dataset_metadata(dataset_id)
    if config.dataset_id != dataset_id:
        config = config.model_copy(update={"dataset_id": dataset_id})
    return registry.predictive_service.save_task_config(config)


@router.post(
    "/train",
    response_model=TrainedModelMetadata,
    status_code=status.HTTP_201_CREATED,
    summary="Train, evaluate, and version-persist an associational predictive model",
)
def train_predictive_model(
    config: PredictiveTaskConfig,
    registry: CIFRegistry = Depends(get_registry),
    principal: Principal = Depends(get_current_principal),
    workspace_pool: WorkspaceRegistryPool = Depends(get_workspace_pool),
) -> TrainedModelMetadata:
    if principal.is_user and principal.user_id:
        workspace_pool.check_model_quota(principal.user_id)
    slot = (
        workspace_pool.acquire_user_compute_slot(principal.user_id, operation="predictive.train")
        if principal.is_user and principal.user_id
        else nullcontext()
    )
    with slot:
        metadata = registry.get_dataset_metadata(config.dataset_id)
        df, _, _ = registry.get_dataframe(config.dataset_id, config.dataset_version)
        trained, _ = registry.predictive_service.train_model(
            df=df,
            dataset_metadata=metadata,
            config=config,
        )
        if principal.is_user and principal.user_id:
            workspace_pool.measure_storage_bytes(principal.user_id)
        return sanitize_artifact_paths(
            trained,
            principal,
            logical_uri=f"cif://models/{trained.model_id}/{trained.model_version}",
        )


@router.get(
    "/jobs",
    response_model=list[TrainingJobStatus],
    summary="List predictive training job statuses",
)
def list_training_jobs(
    registry: CIFRegistry = Depends(get_registry),
    principal: Principal = Depends(get_current_principal),
    security: SecurityService = Depends(get_security_service),
) -> list[TrainingJobStatus]:
    jobs = registry.predictive_service.list_jobs()
    return filter_visible_items(principal, security, "dataset", jobs, lambda j: j.dataset_id)


@router.get(
    "/jobs/{job_id}",
    response_model=TrainingJobStatus,
    summary="Fetch status for a specific training job",
)
def get_training_job(
    job_id: str,
    registry: CIFRegistry = Depends(get_registry),
    principal: Principal = Depends(get_current_principal),
    security: SecurityService = Depends(get_security_service),
) -> TrainingJobStatus:
    job = registry.predictive_service.get_job(job_id)
    security.assert_can_read(principal, "dataset", job.dataset_id)
    return job


@router.get(
    "/models",
    response_model=list[TrainedModelMetadata],
    summary="List all trained predictive models and versions for comparison and history",
)
def list_models(
    registry: CIFRegistry = Depends(get_registry),
    principal: Principal = Depends(get_current_principal),
    security: SecurityService = Depends(get_security_service),
) -> list[TrainedModelMetadata]:
    models = registry.predictive_service.list_models()
    visible = filter_visible_items(principal, security, "model", models, lambda m: m.model_id)
    return [
        sanitize_artifact_paths(m, principal, logical_uri=f"cif://models/{m.model_id}/{m.model_version}")
        for m in visible
    ]


@router.get(
    "/models/{model_id}",
    response_model=TrainedModelMetadata,
    summary="Fetch full metadata, reproducibility config, and provenance for one trained model",
)
def get_model_details(
    model_id: str,
    registry: CIFRegistry = Depends(get_registry),
    principal: Principal = Depends(get_current_principal),
    security: SecurityService = Depends(get_security_service),
) -> TrainedModelMetadata:
    security.assert_can_read(principal, "model", model_id)
    model = registry.predictive_service.get_model(model_id)
    return sanitize_artifact_paths(
        model,
        principal,
        logical_uri=f"cif://models/{model.model_id}/{model.model_version}",
    )


@router.get(
    "/models/{model_id}/evaluation",
    response_model=ModelEvaluationReport,
    summary="Fetch split-separated train/validation/test evaluation metrics and uncertainty readiness",
)
def get_model_evaluation(
    model_id: str,
    registry: CIFRegistry = Depends(get_registry),
    principal: Principal = Depends(get_current_principal),
    security: SecurityService = Depends(get_security_service),
) -> ModelEvaluationReport:
    security.assert_can_read(principal, "model", model_id)
    return registry.predictive_service.get_evaluation(model_id)


@router.post(
    "/models/{model_id}/predict",
    response_model=SinglePredictionResponse,
    summary="Generate a single-record associational prediction (strictly non-causal)",
)
def predict_single_record(
    model_id: str,
    payload: SinglePredictionRequest,
    registry: CIFRegistry = Depends(get_registry),
    principal: Principal = Depends(get_current_principal),
    security: SecurityService = Depends(get_security_service),
) -> SinglePredictionResponse:
    with guard_demo_execution(principal, security, refs=[("model", model_id)]):
        return registry.predictive_service.predict_single(model_id, payload.record)


@router.post(
    "/models/{model_id}/predict/batch",
    response_model=BatchPredictionResponse,
    summary="Generate batch associational predictions (strictly non-causal)",
)
def predict_batch_records(
    model_id: str,
    payload: BatchPredictionRequest,
    registry: CIFRegistry = Depends(get_registry),
    principal: Principal = Depends(get_current_principal),
    workspace_pool: WorkspaceRegistryPool = Depends(get_workspace_pool),
) -> BatchPredictionResponse:
    if principal.is_user and len(payload.records) > 500:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail={
                "error_code": "BATCH_PREDICTION_LIMIT_EXCEEDED",
                "message": "Registered workspaces allow up to 500 records per batch prediction request.",
            },
        )
    slot = (
        workspace_pool.acquire_user_compute_slot(principal.user_id, operation="predictive.batch_predict")
        if principal.is_user and principal.user_id
        else nullcontext()
    )
    with slot:
        return registry.predictive_service.predict_batch(model_id, payload.records)
