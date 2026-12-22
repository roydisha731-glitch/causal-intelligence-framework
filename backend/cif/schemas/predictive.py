"""Phase 3 Pydantic v2 contracts for the Predictive Intelligence Engine (Stage 3).

Strict scientific guardrails:
- All predictive evaluations and predictions remain locked to `EpistemicStatus.ASSOCIATIONAL_ONLY`
  and `causal_interpretation_allowed = False`.
- Classifier probabilities are explicitly flagged as uncalibrated (`probabilities_calibrated = False`)
  and never presented as causal certainty.
- Train, validation, and test metrics are always reported separately.
"""

from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from cif.schemas.common import DomainType, EpistemicStatus, ProvenanceRecord
from cif.schemas.prediction import PredictionResult


class PredictiveTaskType(str, Enum):
    """Supported supervised predictive modeling tasks."""

    CLASSIFICATION = "classification"
    REGRESSION = "regression"


class PredictiveAlgorithmId(str, Enum):
    """Registered baseline supervised learning algorithms."""

    LOGISTIC_REGRESSION = "logistic_regression"
    DECISION_TREE_CLASSIFIER = "decision_tree_classifier"
    RANDOM_FOREST_CLASSIFIER = "random_forest_classifier"
    GRADIENT_BOOSTING_CLASSIFIER = "gradient_boosting_classifier"
    LINEAR_REGRESSION = "linear_regression"
    DECISION_TREE_REGRESSOR = "decision_tree_regressor"
    RANDOM_FOREST_REGRESSOR = "random_forest_regressor"
    GRADIENT_BOOSTING_REGRESSOR = "gradient_boosting_regressor"


class TrainingStatus(str, Enum):
    """Lifecycle status of a predictive training job."""

    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"


class PipelineImputationMode(str, Enum):
    """Explicit train-split-only imputation options inside sklearn pipelines."""

    NONE = "none"
    MEAN = "mean"
    MEDIAN = "median"
    MOST_FREQUENT = "most_frequent"
    CONSTANT_MISSING = "constant_missing"


class PipelineScalingMode(str, Enum):
    """Explicit train-split-only scaling options inside sklearn pipelines."""

    NONE = "none"
    STANDARD = "standard"
    MINMAX = "minmax"


class SplitConfig(BaseModel):
    """Reproducible train/validation/test split configuration."""

    model_config = ConfigDict(extra="forbid")

    test_size: float = Field(default=0.2, ge=0.05, le=0.5)
    validation_size: float = Field(
        default=0.15,
        ge=0.0,
        le=0.4,
        description="Fraction of total dataset allocated to validation split (0.0 disables validation split).",
    )
    random_seed: int = Field(default=42, ge=0)
    stratify: bool = Field(
        default=True,
        description="Stratify splits by class label for classification tasks when feasible.",
    )

    @model_validator(mode="after")
    def validate_split_proportions(self) -> SplitConfig:
        if self.test_size + self.validation_size >= 0.85:
            raise ValueError(
                "Combined test_size + validation_size must be strictly less than 0.85 to preserve training data."
            )
        return self


class PipelinePreprocessingConfig(BaseModel):
    """Explicit sklearn ColumnTransformer preprocessing fitted strictly on training data."""

    model_config = ConfigDict(extra="forbid")

    numeric_imputation: Literal[
        PipelineImputationMode.NONE,
        PipelineImputationMode.MEAN,
        PipelineImputationMode.MEDIAN,
    ] = Field(
        default=PipelineImputationMode.NONE,
        description="Default 'none' ensures missing values are never silently imputed unless explicitly configured.",
    )
    categorical_imputation: Literal[
        PipelineImputationMode.NONE,
        PipelineImputationMode.MOST_FREQUENT,
        PipelineImputationMode.CONSTANT_MISSING,
    ] = Field(
        default=PipelineImputationMode.NONE,
        description="Default 'none' ensures missing categories are never silently replaced.",
    )
    numeric_scaling: PipelineScalingMode = Field(default=PipelineScalingMode.STANDARD)
    categorical_encoding: Literal["one_hot"] = Field(default="one_hot")


class PredictiveTaskConfig(BaseModel):
    """Complete explicit configuration for training a predictive baseline model."""

    model_config = ConfigDict(extra="forbid")

    dataset_id: str = Field(..., min_length=1)
    dataset_version: str = Field(
        default="raw",
        min_length=1,
        description="'raw' or a processed_dataset_id produced by Stage 2.",
    )
    task_type: PredictiveTaskType
    target_column: str = Field(..., min_length=1)
    feature_columns: list[str] = Field(..., min_length=1)
    algorithm: PredictiveAlgorithmId
    hyperparameters: dict[str, Any] = Field(default_factory=dict)
    split: SplitConfig = Field(default_factory=SplitConfig)
    preprocessing: PipelinePreprocessingConfig = Field(
        default_factory=PipelinePreprocessingConfig
    )
    model_name: str | None = Field(default=None)
    notes: str = Field(default="")

    @model_validator(mode="after")
    def validate_columns_distinct(self) -> PredictiveTaskConfig:
        if len(set(self.feature_columns)) != len(self.feature_columns):
            raise ValueError("Duplicate feature column names are not permitted in feature_columns.")
        if self.target_column in self.feature_columns:
            raise ValueError(
                f"Target column '{self.target_column}' cannot also appear in feature_columns (direct target leakage)."
            )
        return self


class PredictiveConfigRecord(BaseModel):
    """Saved predictive task configuration bound to a dataset."""

    model_config = ConfigDict(extra="forbid")

    dataset_id: str
    config: PredictiveTaskConfig
    config_hash: str = Field(..., min_length=64, max_length=64)
    updated_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))


class AlgorithmDescriptor(BaseModel):
    """Metadata describing a registered predictive algorithm."""

    model_config = ConfigDict(extra="forbid")

    algorithm_id: PredictiveAlgorithmId
    display_name: str
    task_type: PredictiveTaskType
    supports_probabilities: bool
    default_hyperparameters: dict[str, Any]
    description: str


class PredictiveValidationReport(BaseModel):
    """Pre-training dataset and task validation report (never silently mutates or drops rows)."""

    model_config = ConfigDict(extra="forbid")

    valid: bool
    dataset_id: str
    dataset_version: str
    task_type: PredictiveTaskType
    target_column: str
    feature_columns: list[str]
    row_count: int = Field(..., ge=0)
    errors: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    missing_value_summary: dict[str, int] = Field(default_factory=dict)
    constant_features: list[str] = Field(default_factory=list)
    target_leakage_risks: list[str] = Field(default_factory=list)
    unsupported_features: list[str] = Field(default_factory=list)
    inferred_class_labels: list[str] | None = None


class ClassificationSplitMetrics(BaseModel):
    """Classification metrics for one specific split (train, validation, or test)."""

    model_config = ConfigDict(extra="forbid")

    split_name: Literal["train", "validation", "test"]
    sample_count: int = Field(..., ge=1)
    accuracy: float = Field(..., ge=0.0, le=1.0)
    precision: float = Field(..., ge=0.0, le=1.0)
    recall: float = Field(..., ge=0.0, le=1.0)
    f1_score: float = Field(..., ge=0.0, le=1.0)
    roc_auc: float | None = Field(default=None, ge=0.0, le=1.0)
    roc_auc_unavailable_reason: str | None = None
    confusion_matrix: list[list[int]]
    class_labels: list[str]


class RegressionPoint(BaseModel):
    """Single actual vs. predicted evaluation point for regression diagnostics."""

    model_config = ConfigDict(extra="forbid")

    actual: float
    predicted: float
    residual: float


class RegressionSplitMetrics(BaseModel):
    """Regression metrics for one specific split (train, validation, or test)."""

    model_config = ConfigDict(extra="forbid")

    split_name: Literal["train", "validation", "test"]
    sample_count: int = Field(..., ge=1)
    mae: float = Field(..., ge=0.0)
    mse: float = Field(..., ge=0.0)
    rmse: float = Field(..., ge=0.0)
    r2: float | None = None
    r2_unavailable_reason: str | None = None
    actual_vs_predicted: list[RegressionPoint] = Field(default_factory=list)


class UncertaintyReadinessSummary(BaseModel):
    """Transparent Phase 3 uncertainty & reliability readiness status (Task 8)."""

    model_config = ConfigDict(extra="forbid")

    probabilities_supported: bool
    calibration_evaluated: Literal[False] = False
    uncertainty_estimation_implemented: Literal[False] = False
    status_notice: str = Field(
        default=(
            "Full uncertainty quantification and probability calibration are NOT yet implemented "
            "(scheduled for Stage 10). Classifier probabilities represent raw model scores only "
            "and must not be interpreted as calibrated confidence or causal certainty."
        )
    )
    evaluation_config: dict[str, Any] = Field(default_factory=dict)
    dataset_limitations: list[str] = Field(default_factory=list)
    model_limitations: list[str] = Field(default_factory=list)


class ModelEvaluationReport(BaseModel):
    """Comprehensive split-separated evaluation report locked to associational_only status."""

    model_config = ConfigDict(extra="forbid")

    model_id: str
    model_version: str
    task_type: PredictiveTaskType
    algorithm: PredictiveAlgorithmId
    epistemic_status: Literal[EpistemicStatus.ASSOCIATIONAL_ONLY] = (
        EpistemicStatus.ASSOCIATIONAL_ONLY
    )
    causal_interpretation_allowed: Literal[False] = False
    classification_metrics: dict[str, ClassificationSplitMetrics] | None = None
    regression_metrics: dict[str, RegressionSplitMetrics] | None = None
    unavailable_metrics: dict[str, str] = Field(default_factory=dict)
    uncertainty_readiness: UncertaintyReadinessSummary
    evaluated_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))


class SplitSummary(BaseModel):
    """Exact record of row counts and settings for train/validation/test splits."""

    model_config = ConfigDict(extra="forbid")

    total_rows: int = Field(..., ge=1)
    train_rows: int = Field(..., ge=1)
    validation_rows: int = Field(..., ge=0)
    test_rows: int = Field(..., ge=1)
    test_size_requested: float
    validation_size_requested: float
    random_seed: int
    stratified: bool


class TrainedModelMetadata(BaseModel):
    """Complete versioned artifact metadata and reproducibility record for a trained model."""

    model_config = ConfigDict(extra="forbid")

    model_id: str
    model_version: str
    model_name: str
    dataset_id: str
    dataset_version: str
    domain_type: DomainType
    task_type: PredictiveTaskType
    algorithm: PredictiveAlgorithmId
    algorithm_display_name: str
    target_column: str
    feature_columns: list[str]
    feature_dtypes: dict[str, str]
    numeric_features: list[str]
    categorical_features: list[str]
    class_labels: list[str] | None = None
    supports_probabilities: bool
    config: PredictiveTaskConfig
    config_hash: str = Field(..., min_length=64, max_length=64)
    split_summary: SplitSummary
    preprocessing_fitted_on: Literal["train_split_only"] = "train_split_only"
    artifact_path: str
    training_duration_ms: float = Field(..., ge=0.0)
    epistemic_status: Literal[EpistemicStatus.ASSOCIATIONAL_ONLY] = (
        EpistemicStatus.ASSOCIATIONAL_ONLY
    )
    causal_interpretation_allowed: Literal[False] = False
    evaluation: ModelEvaluationReport
    validation_warnings: list[str] = Field(default_factory=list)
    trained_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    provenance: ProvenanceRecord


class TrainingJobStatus(BaseModel):
    """Status tracker for predictive training runs."""

    model_config = ConfigDict(extra="forbid")

    job_id: str
    status: TrainingStatus
    model_id: str | None = None
    model_version: str | None = None
    dataset_id: str
    algorithm: PredictiveAlgorithmId
    task_type: PredictiveTaskType
    started_at: datetime
    completed_at: datetime | None = None
    error_message: str | None = None


class SinglePredictionRequest(BaseModel):
    """Payload requesting a single-record associational prediction."""

    model_config = ConfigDict(extra="forbid")

    record: dict[str, Any] = Field(..., min_length=1)


class BatchPredictionRequest(BaseModel):
    """Payload requesting batch associational predictions."""

    model_config = ConfigDict(extra="forbid")

    records: list[dict[str, Any]] = Field(..., min_length=1, max_length=5000)


class SinglePredictionResponse(BaseModel):
    """Single-record inference response preserving model version and non-causal/uncalibrated disclaimers."""

    model_config = ConfigDict(extra="forbid")

    prediction: PredictionResult
    model_version: str
    algorithm: PredictiveAlgorithmId
    task_type: PredictiveTaskType
    probabilities_calibrated: Literal[False] = False
    uncertainty_notice: str


class BatchPredictionResponse(BaseModel):
    """Batch inference response preserving model version and non-causal/uncalibrated disclaimers."""

    model_config = ConfigDict(extra="forbid")

    model_id: str
    model_version: str
    algorithm: PredictiveAlgorithmId
    task_type: PredictiveTaskType
    count: int = Field(..., ge=1)
    predictions: list[PredictionResult]
    probabilities_calibrated: Literal[False] = False
    uncertainty_notice: str
