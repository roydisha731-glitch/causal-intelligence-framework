"""Stage 3: Functional Predictive Intelligence Engine Service (Tasks 1–8).

Orchestrates:
- Task validation (never silently removes features or rows)
- Reproducible train/validation/test splitting
- Leak-free sklearn preprocessing fitted strictly on training data
- Model training across extensible classification & regression baselines
- Split-separated evaluation (train, validation, test)
- Non-overwriting versioned model persistence
- Single & batch inference returning typed `PredictionResult` outputs locked to `associational_only`
"""

from __future__ import annotations

import hashlib
import json
import math
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd
from sklearn.pipeline import Pipeline

from cif.core.exceptions import (
    PredictiveInputValidationError,
    PredictiveTrainingError,
    PredictiveValidationError,
    ResourceNotFoundError,
)
from cif.core.logging import get_logger
from cif.predictive_engine.evaluation import ModelEvaluator
from cif.predictive_engine.interface import PredictiveEngineInterface
from cif.predictive_engine.persistence import ModelArtifactStore
from cif.predictive_engine.registry import (
    PredictiveAlgorithmRegistry,
    create_default_algorithm_registry,
)
from cif.predictive_engine.splitting import build_sklearn_preprocessor, split_dataset
from cif.predictive_engine.validation import (
    PredictiveDataValidator,
    classify_feature_columns,
)
from cif.schemas.common import EpistemicStatus, ImplementationStatus, ProvenanceRecord
from cif.schemas.dataset import DatasetMetadata
from cif.schemas.prediction import PredictionResult
from cif.schemas.predictive import (
    AlgorithmDescriptor,
    BatchPredictionResponse,
    ModelEvaluationReport,
    PipelineImputationMode,
    PredictiveConfigRecord,
    PredictiveTaskConfig,
    PredictiveTaskType,
    PredictiveValidationReport,
    SinglePredictionResponse,
    TrainedModelMetadata,
    TrainingJobStatus,
    TrainingStatus,
)

logger = get_logger("predictive_engine")

UNCERTAINTY_NOTICE = (
    "Associational prediction only (causal_interpretation_allowed=false). "
    "Predicted probabilities are raw estimator outputs and have NOT been calibrated; "
    "full uncertainty quantification is scheduled for Stage 10."
)


def compute_predictive_config_hash(config: PredictiveTaskConfig) -> str:
    canonical = json.dumps(config.model_dump(mode="json"), sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


class PredictiveIntelligenceService(PredictiveEngineInterface):
    """Concrete Phase 3 implementation of Stage 3: Predictive Intelligence Engine."""

    def __init__(
        self,
        models_dir: Path,
        algorithm_registry: PredictiveAlgorithmRegistry | None = None,
    ) -> None:
        self.algorithm_registry = algorithm_registry or create_default_algorithm_registry()
        self.validator = PredictiveDataValidator(self.algorithm_registry)
        self.evaluator = ModelEvaluator()
        self.store = ModelArtifactStore(models_dir)

        self.models: dict[str, TrainedModelMetadata] = {}
        self.pipelines: dict[str, Pipeline] = {}
        self.jobs: dict[str, TrainingJobStatus] = {}
        self.saved_configs: dict[str, PredictiveConfigRecord] = {}
        self._version_counters: dict[str, int] = {}
        self._hydrate_persisted_models()

    def _hydrate_persisted_models(self) -> None:
        """Restore persisted TrainedModelMetadata records from disk across restarts/LRU evictions (M4)."""
        models_dir = self.store.models_dir
        if not models_dir.exists():
            return
        for meta_file in sorted(models_dir.glob("*/v*/metadata.json")):
            try:
                raw = json.loads(meta_file.read_text(encoding="utf-8"))
                meta = TrainedModelMetadata.model_validate(raw)
                # Point artifact_path to the actual local sibling model.joblib so moved/remounted volumes work
                sibling_joblib = meta_file.parent / "model.joblib"
                if sibling_joblib.exists():
                    meta = meta.model_copy(update={"artifact_path": str(sibling_joblib)})
                self.models[meta.model_id] = meta
                series_key = f"{meta.dataset_id}:{meta.target_column}:{meta.algorithm.value}"
                ver_num = 1
                if meta.model_version.startswith("v") and meta.model_version[1:].isdigit():
                    ver_num = int(meta.model_version[1:])
                if ver_num > self._version_counters.get(series_key, 0):
                    self._version_counters[series_key] = ver_num
            except Exception as exc:
                logger.warning(
                    "Skipping unreadable persisted predictive model metadata",
                    extra={"path": str(meta_file), "error": str(exc)},
                )

    @property
    def module_id(self) -> str:
        return "predictive_engine"

    @property
    def display_name(self) -> str:
        return "Predictive Intelligence Engine"

    @property
    def stage_numbers(self) -> list[int]:
        return [3]

    @property
    def implementation_status(self) -> ImplementationStatus:
        return ImplementationStatus.IMPLEMENTED

    @property
    def planned_phase(self) -> str:
        return "Phase 3"

    def list_algorithms(
        self, task_type: PredictiveTaskType | None = None
    ) -> list[AlgorithmDescriptor]:
        return self.algorithm_registry.list_algorithms(task_type=task_type)

    def save_task_config(self, config: PredictiveTaskConfig) -> PredictiveConfigRecord:
        record = PredictiveConfigRecord(
            dataset_id=config.dataset_id,
            config=config,
            config_hash=compute_predictive_config_hash(config),
        )
        self.saved_configs[config.dataset_id] = record
        return record

    def get_task_config(self, dataset_id: str) -> PredictiveConfigRecord | None:
        return self.saved_configs.get(dataset_id)

    def validate_task(
        self, df: pd.DataFrame, config: PredictiveTaskConfig
    ) -> PredictiveValidationReport:
        return self.validator.validate(df, config)

    def _next_model_version(self, series_key: str) -> str:
        current = self._version_counters.get(series_key, 0) + 1
        self._version_counters[series_key] = current
        return f"v{current}"

    def train_model(
        self,
        *,
        df: pd.DataFrame,
        dataset_metadata: DatasetMetadata,
        config: PredictiveTaskConfig,
    ) -> tuple[TrainedModelMetadata, TrainingJobStatus]:
        """Validate, split, fit leak-free sklearn pipeline on train only, evaluate, and persist."""
        job_id = f"job-{uuid.uuid4().hex[:8]}"
        started_at = datetime.now(timezone.utc)
        job = TrainingJobStatus(
            job_id=job_id,
            status=TrainingStatus.RUNNING,
            dataset_id=config.dataset_id,
            algorithm=config.algorithm,
            task_type=config.task_type,
            started_at=started_at,
        )
        self.jobs[job_id] = job

        try:
            validation = self.validator.validate(df, config)
            if not validation.valid:
                raise PredictiveValidationError(
                    "Dataset or task configuration failed pre-training validation: "
                    + " | ".join(validation.errors),
                    details=validation.model_dump(mode="json"),
                )

            algo_spec = self.algorithm_registry.get(config.algorithm)
            estimator = self.algorithm_registry.build_estimator(
                config.algorithm,
                hyperparameters=config.hyperparameters,
                random_seed=config.split.random_seed,
            )

            numeric_features, categorical_features, _ = classify_feature_columns(
                df, config.feature_columns
            )
            feature_dtypes = {col: str(df[col].dtype) for col in config.feature_columns}

            splits = split_dataset(
                df,
                feature_columns=config.feature_columns,
                target_column=config.target_column,
                task_type=config.task_type,
                split_config=config.split,
            )

            preprocessor = build_sklearn_preprocessor(
                numeric_features=numeric_features,
                categorical_features=categorical_features,
                prep_config=config.preprocessing,
            )
            pipeline = Pipeline(
                steps=[
                    ("preprocessor", preprocessor),
                    ("estimator", estimator),
                ]
            )

            t0 = time.perf_counter()
            # Strict leakage prevention: fit preprocessor + estimator on training split ONLY.
            pipeline.fit(splits.X_train, splits.y_train)
            duration_ms = round((time.perf_counter() - t0) * 1000.0, 2)

            class_labels: list[str] | None = None
            if config.task_type == PredictiveTaskType.CLASSIFICATION:
                class_labels = [str(c) for c in pipeline.classes_]

            series_key = f"{config.dataset_id}:{config.target_column}:{config.algorithm.value}"
            model_version = self._next_model_version(series_key)
            model_id = f"mdl-{uuid.uuid4().hex[:8]}"
            config_hash = compute_predictive_config_hash(config)

            evaluation = self.evaluator.evaluate(
                model_id=model_id,
                model_version=model_version,
                pipeline=pipeline,
                config=config,
                splits=splits,
                supports_probabilities=algo_spec.supports_probabilities,
                class_labels=class_labels,
                validation_warnings=validation.warnings,
            )

            artifact_path = str(self.store.artifact_dir(model_id, model_version) / "model.joblib")
            provenance = ProvenanceRecord(
                source_id=f"{config.dataset_id}:{config.dataset_version}",
                config_hash=config_hash,
                assumptions_preserved=list(dataset_metadata.provenance.assumptions_preserved),
                audit_notes=[
                    f"Trained associational {algo_spec.display_name} ({model_version}) on {splits.summary.train_rows} training rows.",
                    f"Preprocessing fitted strictly on training split (random_seed={config.split.random_seed}).",
                    "Epistemic guardrail: associational_only (causal_interpretation_allowed=False).",
                ],
                extra_metadata={
                    "job_id": job_id,
                    "dataset_version": config.dataset_version,
                    "model_version": model_version,
                    "random_seed": config.split.random_seed,
                    "algorithm": config.algorithm.value,
                },
            )

            model_meta = TrainedModelMetadata(
                model_id=model_id,
                model_version=model_version,
                model_name=(
                    config.model_name.strip()
                    if config.model_name and config.model_name.strip()
                    else f"{algo_spec.display_name} ({config.target_column}) {model_version}"
                ),
                dataset_id=config.dataset_id,
                dataset_version=config.dataset_version,
                domain_type=dataset_metadata.domain.domain_type,
                task_type=config.task_type,
                algorithm=config.algorithm,
                algorithm_display_name=algo_spec.display_name,
                target_column=config.target_column,
                feature_columns=list(config.feature_columns),
                feature_dtypes=feature_dtypes,
                numeric_features=numeric_features,
                categorical_features=categorical_features,
                class_labels=class_labels,
                supports_probabilities=algo_spec.supports_probabilities,
                config=config,
                config_hash=config_hash,
                split_summary=splits.summary,
                preprocessing_fitted_on="train_split_only",
                artifact_path=artifact_path,
                training_duration_ms=duration_ms,
                evaluation=evaluation,
                validation_warnings=validation.warnings,
                provenance=provenance,
            )

            # Persist artifact & sidecar metadata without overwriting any prior versions
            saved_path = self.store.save(
                model_id=model_id,
                model_version=model_version,
                pipeline=pipeline,
                metadata=model_meta,
            )
            model_meta.artifact_path = str(saved_path)

            self.models[model_id] = model_meta
            self.pipelines[model_id] = pipeline
            self.save_task_config(config)

            job.status = TrainingStatus.COMPLETED
            job.model_id = model_id
            job.model_version = model_version
            job.completed_at = datetime.now(timezone.utc)

            logger.info(
                "Predictive model trained and persisted",
                extra={
                    "module_id": self.module_id,
                    "model_id": model_id,
                    "algorithm": config.algorithm.value,
                    "task_type": config.task_type.value,
                },
            )
            return model_meta, job

        except (PredictiveValidationError, PredictiveTrainingError) as exc:
            job.status = TrainingStatus.FAILED
            job.completed_at = datetime.now(timezone.utc)
            job.error_message = exc.message
            raise
        except Exception as exc:
            job.status = TrainingStatus.FAILED
            job.completed_at = datetime.now(timezone.utc)
            job.error_message = str(exc)
            raise PredictiveTrainingError(
                f"Model training failed for '{config.algorithm.value}': {exc}",
                details={"job_id": job_id, "algorithm": config.algorithm.value},
            ) from exc

    def list_models(self) -> list[TrainedModelMetadata]:
        return list(self.models.values())

    def get_model(self, model_id: str) -> TrainedModelMetadata:
        meta = self.models.get(model_id)
        if meta is None:
            raise ResourceNotFoundError("Predictive model", model_id)
        return meta

    def get_evaluation(self, model_id: str) -> ModelEvaluationReport:
        return self.get_model(model_id).evaluation

    def list_jobs(self) -> list[TrainingJobStatus]:
        return list(self.jobs.values())

    def get_job(self, job_id: str) -> TrainingJobStatus:
        job = self.jobs.get(job_id)
        if job is None:
            raise ResourceNotFoundError("Training job", job_id)
        return job

    def _get_pipeline(self, model_id: str) -> tuple[TrainedModelMetadata, Pipeline]:
        meta = self.get_model(model_id)
        pipeline = self.pipelines.get(model_id)
        if pipeline is None:
            pipeline = self.store.load_pipeline(meta.artifact_path)
            self.pipelines[model_id] = pipeline
        return meta, pipeline

    def _validate_and_frame_records(
        self, meta: TrainedModelMetadata, records: list[dict[str, Any]]
    ) -> pd.DataFrame:
        if not records:
            raise PredictiveInputValidationError("At least one input record is required for prediction.")

        required_cols = meta.feature_columns
        numeric_set = set(meta.numeric_features)
        allow_num_null = meta.config.preprocessing.numeric_imputation != PipelineImputationMode.NONE
        allow_cat_null = (
            meta.config.preprocessing.categorical_imputation != PipelineImputationMode.NONE
        )

        normalized_rows: list[dict[str, Any]] = []
        for idx, rec in enumerate(records):
            if not isinstance(rec, dict):
                raise PredictiveInputValidationError(f"Record at index {idx} must be a JSON object.")

            missing_keys = [c for c in required_cols if c not in rec]
            if missing_keys:
                raise PredictiveInputValidationError(
                    f"Record at index {idx} is missing required feature(s): {', '.join(missing_keys)}.",
                    details={"record_index": idx, "missing_features": missing_keys},
                )

            row: dict[str, Any] = {}
            for col in required_cols:
                raw_val = rec[col]
                is_missing = raw_val is None or (isinstance(raw_val, str) and raw_val.strip() == "")
                if col in numeric_set:
                    if is_missing:
                        if not allow_num_null:
                            raise PredictiveInputValidationError(
                                f"Record {idx} has missing value for numeric feature '{col}', "
                                "and this model was trained without numeric imputation.",
                                details={"record_index": idx, "feature": col},
                            )
                        row[col] = float("nan")
                    else:
                        if isinstance(raw_val, bool):
                            raise PredictiveInputValidationError(
                                f"Record {idx} feature '{col}' expects a numeric value, got boolean.",
                                details={"record_index": idx, "feature": col},
                            )
                        try:
                            num_val = float(raw_val)
                        except (TypeError, ValueError) as exc:
                            raise PredictiveInputValidationError(
                                f"Record {idx} feature '{col}' expects a numeric value, got '{raw_val}'.",
                                details={"record_index": idx, "feature": col, "value": str(raw_val)},
                            ) from exc
                        if not math.isfinite(num_val):
                            raise PredictiveInputValidationError(
                                f"Record {idx} feature '{col}' must be a finite number.",
                                details={"record_index": idx, "feature": col},
                            )
                        row[col] = num_val
                else:
                    if is_missing:
                        if not allow_cat_null:
                            raise PredictiveInputValidationError(
                                f"Record {idx} has missing value for categorical feature '{col}', "
                                "and this model was trained without categorical imputation.",
                                details={"record_index": idx, "feature": col},
                            )
                        row[col] = None
                    else:
                        row[col] = str(raw_val)

            normalized_rows.append(row)

        return pd.DataFrame(normalized_rows, columns=required_cols)

    def predict(self, model_id: str, records: list[dict[str, Any]]) -> list[PredictionResult]:
        meta, pipeline = self._get_pipeline(model_id)
        input_df = self._validate_and_frame_records(meta, records)

        preds = pipeline.predict(input_df)
        proba_matrix: Any = None
        if meta.supports_probabilities and hasattr(pipeline, "predict_proba"):
            proba_matrix = pipeline.predict_proba(input_df)

        results: list[PredictionResult] = []
        for idx in range(len(input_df)):
            raw_pred = preds[idx]
            point_estimate: float | str
            if meta.task_type == PredictiveTaskType.REGRESSION:
                point_estimate = round(float(raw_pred), 6)
            else:
                point_estimate = str(raw_pred)

            probabilities: dict[str, float] | None = None
            if proba_matrix is not None and meta.class_labels:
                probabilities = {
                    label: round(float(proba_matrix[idx][c_idx]), 6)
                    for c_idx, label in enumerate(meta.class_labels)
                }

            warnings = [
                "Associational prediction only: do not interpret predicted values or probabilities as causal effects.",
                "Uncertainty quantification is not yet implemented (Stage 10).",
            ]
            if probabilities is not None:
                warnings.append(
                    "Classifier probabilities are uncalibrated raw scores (calibration_status='unverified')."
                )

            results.append(
                PredictionResult(
                    prediction_id=f"pred-{uuid.uuid4().hex[:8]}",
                    model_id=meta.model_id,
                    dataset_id=meta.dataset_id,
                    target_variable=meta.target_column,
                    epistemic_status=EpistemicStatus.ASSOCIATIONAL_ONLY,
                    causal_interpretation_allowed=False,
                    point_estimate=point_estimate,
                    predicted_probabilities=probabilities,
                    calibration_status="unverified",
                    uncertainty=None,
                    warnings=warnings,
                    provenance=ProvenanceRecord(
                        source_id=f"{meta.model_id}:{meta.model_version}",
                        config_hash=meta.config_hash,
                        assumptions_preserved=list(meta.provenance.assumptions_preserved),
                        audit_notes=[
                            f"Associational inference generated by {meta.algorithm_display_name} ({meta.model_version})."
                        ],
                        extra_metadata={
                            "model_version": meta.model_version,
                            "algorithm": meta.algorithm.value,
                            "task_type": meta.task_type.value,
                            "probabilities_calibrated": False,
                        },
                    ),
                    extra_metadata={
                        "model_version": meta.model_version,
                        "record_index": idx,
                    },
                )
            )

        return results

    def predict_single(
        self, model_id: str, record: dict[str, Any]
    ) -> SinglePredictionResponse:
        meta = self.get_model(model_id)
        preds = self.predict(model_id, [record])
        return SinglePredictionResponse(
            prediction=preds[0],
            model_version=meta.model_version,
            algorithm=meta.algorithm,
            task_type=meta.task_type,
            probabilities_calibrated=False,
            uncertainty_notice=UNCERTAINTY_NOTICE,
        )

    def predict_batch(
        self, model_id: str, records: list[dict[str, Any]]
    ) -> BatchPredictionResponse:
        meta = self.get_model(model_id)
        preds = self.predict(model_id, records)
        return BatchPredictionResponse(
            model_id=meta.model_id,
            model_version=meta.model_version,
            algorithm=meta.algorithm,
            task_type=meta.task_type,
            count=len(preds),
            predictions=preds,
            probabilities_calibrated=False,
            uncertainty_notice=UNCERTAINTY_NOTICE,
        )

    # Concrete implementation of PredictiveEngineInterface abstract method
    def train_associational_model(
        self,
        dataset: DatasetMetadata,
        target_variable: str,
        random_seed: int = 42,
    ) -> dict[str, Any]:
        raise PredictiveValidationError(
            "Use POST /api/v1/predictive/train or PredictiveIntelligenceService.train_model() "
            "with an explicit PredictiveTaskConfig specifying task_type, features, and algorithm."
        )

    def execute(self, payload: dict[str, Any]) -> dict[str, Any]:
        raise PredictiveValidationError(
            "Use POST /api/v1/predictive/train with a typed PredictiveTaskConfig payload."
        )
