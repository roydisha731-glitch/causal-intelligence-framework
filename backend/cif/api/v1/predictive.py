"""Versioned FastAPI endpoints for Stage 3: Predictive Intelligence Engine."""

from __future__ import annotations

from fastapi import APIRouter, Depends, Query, status

from cif.api.v1.deps import get_registry
from cif.core.exceptions import ResourceNotFoundError
from cif.core.registry import CIFRegistry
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
) -> PredictiveValidationReport:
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
) -> PredictiveConfigRecord:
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
) -> TrainedModelMetadata:
    metadata = registry.get_dataset_metadata(config.dataset_id)
    df, _, _ = registry.get_dataframe(config.dataset_id, config.dataset_version)
    trained, _ = registry.predictive_service.train_model(
        df=df,
        dataset_metadata=metadata,
        config=config,
    )
    return trained


@router.get(
    "/jobs",
    response_model=list[TrainingJobStatus],
    summary="List predictive training job statuses",
)
def list_training_jobs(
    registry: CIFRegistry = Depends(get_registry),
) -> list[TrainingJobStatus]:
    return registry.predictive_service.list_jobs()


@router.get(
    "/jobs/{job_id}",
    response_model=TrainingJobStatus,
    summary="Fetch status for a specific training job",
)
def get_training_job(
    job_id: str,
    registry: CIFRegistry = Depends(get_registry),
) -> TrainingJobStatus:
    return registry.predictive_service.get_job(job_id)


@router.get(
    "/models",
    response_model=list[TrainedModelMetadata],
    summary="List all trained predictive models and versions for comparison and history",
)
def list_models(
    registry: CIFRegistry = Depends(get_registry),
) -> list[TrainedModelMetadata]:
    return registry.predictive_service.list_models()


@router.get(
    "/models/{model_id}",
    response_model=TrainedModelMetadata,
    summary="Fetch full metadata, reproducibility config, and provenance for one trained model",
)
def get_model_details(
    model_id: str,
    registry: CIFRegistry = Depends(get_registry),
) -> TrainedModelMetadata:
    return registry.predictive_service.get_model(model_id)


@router.get(
    "/models/{model_id}/evaluation",
    response_model=ModelEvaluationReport,
    summary="Fetch split-separated train/validation/test evaluation metrics and uncertainty readiness",
)
def get_model_evaluation(
    model_id: str,
    registry: CIFRegistry = Depends(get_registry),
) -> ModelEvaluationReport:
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
) -> SinglePredictionResponse:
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
) -> BatchPredictionResponse:
    return registry.predictive_service.predict_batch(model_id, payload.records)
