"""Phase 2 Pydantic v2 contracts for data ingestion, quality profiling, and auditable preprocessing.

Strictly additive alongside Phase 1 contracts:
- Distinguishes observed raw data (`observed_raw`) from transformed data (`transformed_processed`).
- Records every preprocessing parameter, affected column, and row/column/cell delta.
- Preserves declared treatment, outcome, and confounder roles end-to-end.
"""

from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from cif.schemas.common import ProvenanceRecord
from cif.schemas.dataset import DatasetMetadata, FeatureDataType, FeatureRole


class DatasetRecordState(str, Enum):
    """Explicit epistemic distinction between untouched raw observations and transformed outputs."""

    OBSERVED_RAW = "observed_raw"
    TRANSFORMED_PROCESSED = "transformed_processed"


class DatasetUploadResponse(BaseModel):
    """Response contract returned after validating, saving, and profiling an uploaded dataset file."""

    model_config = ConfigDict(extra="forbid")

    dataset_id: str = Field(..., min_length=1)
    metadata: DatasetMetadata
    file_format: Literal["csv", "xlsx", "json"]
    original_filename: str = Field(..., min_length=1)
    file_size_bytes: int = Field(..., ge=1)
    sha256_checksum: str = Field(..., min_length=64, max_length=64)
    raw_storage_path: str = Field(..., min_length=1)
    record_state: Literal[DatasetRecordState.OBSERVED_RAW] = DatasetRecordState.OBSERVED_RAW
    domain_issues: list[str] = Field(default_factory=list)
    provenance: ProvenanceRecord


class DatasetPreviewResponse(BaseModel):
    """Paginated tabular preview preserving null values without fabrication."""

    model_config = ConfigDict(extra="forbid")

    dataset_id: str = Field(..., min_length=1)
    version_id: str = Field(default="raw", description="'raw' or a processed_dataset_id.")
    record_state: DatasetRecordState
    total_rows: int = Field(..., ge=0)
    total_columns: int = Field(..., ge=0)
    offset: int = Field(..., ge=0)
    limit: int = Field(..., ge=1)
    columns: list[str]
    column_roles: dict[str, FeatureRole] = Field(default_factory=dict)
    rows: list[dict[str, Any]]


class NumericFeatureProfile(BaseModel):
    """Descriptive summary statistics for a numerical feature."""

    model_config = ConfigDict(extra="forbid")

    count: int = Field(..., ge=0)
    missing_count: int = Field(..., ge=0)
    missing_rate: float = Field(..., ge=0.0, le=1.0)
    mean: float | None = None
    std: float | None = None
    min: float | None = None
    q25: float | None = None
    median: float | None = None
    q75: float | None = None
    max: float | None = None
    zero_count: int = Field(default=0, ge=0)
    negative_count: int = Field(default=0, ge=0)


class CategoryFrequency(BaseModel):
    """Observed frequency entry for categorical/discrete values."""

    model_config = ConfigDict(extra="forbid")

    value: str
    count: int = Field(..., ge=0)
    share: float = Field(..., ge=0.0, le=1.0)


class CategoricalFeatureProfile(BaseModel):
    """Frequency and cardinality profile for categorical, binary, or text features."""

    model_config = ConfigDict(extra="forbid")

    count: int = Field(..., ge=0)
    missing_count: int = Field(..., ge=0)
    missing_rate: float = Field(..., ge=0.0, le=1.0)
    unique_count: int = Field(..., ge=0)
    top_values: list[CategoryFrequency] = Field(default_factory=list)


class FeatureQualityProfile(BaseModel):
    """Per-column data quality audit and descriptive profile."""

    model_config = ConfigDict(extra="forbid")

    name: str = Field(..., min_length=1)
    detected_data_type: FeatureDataType
    role: FeatureRole = Field(default=FeatureRole.UNASSIGNED)
    non_null_count: int = Field(..., ge=0)
    missing_count: int = Field(..., ge=0)
    missing_rate: float = Field(..., ge=0.0, le=1.0)
    unique_count: int = Field(..., ge=0)
    is_constant: bool = False
    invalid_type_count: int = Field(
        default=0,
        ge=0,
        description="Count of non-null entries inconsistent with dominant column type (e.g., text in numeric column).",
    )
    invalid_examples: list[str] = Field(default_factory=list)
    numeric_stats: NumericFeatureProfile | None = None
    categorical_stats: CategoricalFeatureProfile | None = None
    warnings: list[str] = Field(default_factory=list)


class DataQualityReport(BaseModel):
    """Read-only Stage 2 quality audit report (never modifies raw data)."""

    model_config = ConfigDict(extra="forbid")

    dataset_id: str = Field(..., min_length=1)
    version_id: str = Field(default="raw")
    record_state: DatasetRecordState
    row_count: int = Field(..., ge=0)
    column_count: int = Field(..., ge=0)
    total_missing_cells: int = Field(..., ge=0)
    overall_missing_rate: float = Field(..., ge=0.0, le=1.0)
    duplicate_row_count: int = Field(..., ge=0)
    duplicate_row_rate: float = Field(..., ge=0.0, le=1.0)
    constant_columns: list[str] = Field(default_factory=list)
    invalid_type_columns: dict[str, int] = Field(default_factory=dict)
    feature_profiles: list[FeatureQualityProfile] = Field(default_factory=list)
    quality_warnings: list[str] = Field(default_factory=list)
    raw_data_modified: Literal[False] = False
    generated_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    provenance: ProvenanceRecord


class MissingValueStrategy(str, Enum):
    """Explicitly configured missing-value handling operations."""

    PRESERVE_ONLY = "preserve_only"
    FLAG_AND_PRESERVE = "flag_and_preserve"
    DROP_ROWS_WITH_MISSING = "drop_rows_with_missing"
    MEAN_IMPUTE_EXPLICIT = "mean_impute_explicit"
    MEDIAN_IMPUTE_EXPLICIT = "median_impute_explicit"
    MODE_IMPUTE_EXPLICIT = "mode_impute_explicit"
    CONSTANT_IMPUTE_EXPLICIT = "constant_impute_explicit"


class ScalingStrategy(str, Enum):
    """Explicit numerical scaling operations."""

    NONE = "none"
    STANDARD_ZSCORE = "standard_zscore"
    MINMAX = "minmax"
    ROBUST_IQR = "robust_iqr"


class EncodingStrategy(str, Enum):
    """Explicit categorical encoding operations."""

    NONE = "none"
    ONE_HOT = "one_hot"
    ORDINAL_EXPLICIT = "ordinal_explicit"


class DuplicateStrategy(str, Enum):
    """Explicit duplicate-row handling operations."""

    KEEP_ALL = "keep_all"
    DROP_EXACT_DUPLICATES = "drop_exact_duplicates"


class MissingValueConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    strategy: MissingValueStrategy = Field(default=MissingValueStrategy.FLAG_AND_PRESERVE)
    columns: list[str] | None = Field(
        default=None,
        description="Optional column subset; None applies to all eligible columns.",
    )
    fill_value: Any = Field(
        default=None,
        description="Required when strategy == 'constant_impute_explicit'.",
    )
    add_missing_indicators: bool = Field(
        default=True,
        description="Adds '<column>__is_missing' flags before any imputation so observed missingness is never lost.",
    )


class ScalingConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    strategy: ScalingStrategy = Field(default=ScalingStrategy.NONE)
    columns: list[str] | None = Field(
        default=None,
        description="Optional numeric column subset; None applies to eligible non-binary numeric covariates.",
    )


class EncodingConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    strategy: EncodingStrategy = Field(default=EncodingStrategy.NONE)
    columns: list[str] | None = Field(
        default=None,
        description="Optional categorical column subset; None applies to all categorical/ordinal string columns.",
    )
    drop_first: bool = Field(default=False, description="Optional reference-level drop for one-hot encoding.")


class DuplicateConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    strategy: DuplicateStrategy = Field(default=DuplicateStrategy.KEEP_ALL)
    subset: list[str] | None = Field(
        default=None,
        description="Optional column subset for duplicate comparison; None compares full rows.",
    )


class FeatureSelectionConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    include_columns: list[str] | None = Field(
        default=None,
        description="Optional explicit allowlist of columns to retain.",
    )
    exclude_columns: list[str] = Field(
        default_factory=list,
        description="Optional list of columns to exclude.",
    )
    drop_constant_columns: bool = Field(
        default=False,
        description="If True, drops columns with <= 1 distinct non-null value (respecting preserve_causal_roles).",
    )
    preserve_causal_roles: bool = Field(
        default=True,
        description="Protects declared treatment, outcome, and confounder columns from accidental removal.",
    )


class PreprocessingConfig(BaseModel):
    """Complete explicit configuration for Stage 2 preprocessing execution."""

    model_config = ConfigDict(extra="forbid")

    duplicates: DuplicateConfig = Field(default_factory=DuplicateConfig)
    feature_selection: FeatureSelectionConfig = Field(default_factory=FeatureSelectionConfig)
    missing_values: MissingValueConfig = Field(default_factory=MissingValueConfig)
    scaling: ScalingConfig = Field(default_factory=ScalingConfig)
    encoding: EncodingConfig = Field(default_factory=EncodingConfig)
    notes: str = Field(default="", description="Optional researcher rationale for this preprocessing configuration.")


class PreprocessingConfigRecord(BaseModel):
    """Saved preprocessing configuration bound to a dataset with deterministic config hash."""

    model_config = ConfigDict(extra="forbid")

    dataset_id: str = Field(..., min_length=1)
    config: PreprocessingConfig
    config_hash: str = Field(..., min_length=64, max_length=64)
    updated_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))


class TransformationStepAudit(BaseModel):
    """Audit record capturing parameters and exact impact of one preprocessing step."""

    model_config = ConfigDict(extra="forbid")

    step_name: str
    operation: str
    parameters: dict[str, Any] = Field(default_factory=dict)
    affected_columns: list[str] = Field(default_factory=list)
    rows_before: int = Field(..., ge=0)
    rows_after: int = Field(..., ge=0)
    columns_before: int = Field(..., ge=0)
    columns_after: int = Field(..., ge=0)
    cells_modified: int = Field(default=0, ge=0)
    summary: str
    warnings: list[str] = Field(default_factory=list)


class PreprocessingResult(BaseModel):
    """Complete output and audit trail of a Stage 2 preprocessing run."""

    model_config = ConfigDict(extra="forbid")

    processed_dataset_id: str = Field(..., min_length=1)
    source_dataset_id: str = Field(..., min_length=1)
    record_state: Literal[DatasetRecordState.TRANSFORMED_PROCESSED] = (
        DatasetRecordState.TRANSFORMED_PROCESSED
    )
    raw_dataset_preserved: Literal[True] = True
    config: PreprocessingConfig
    config_hash: str = Field(..., min_length=64, max_length=64)
    rows_before: int = Field(..., ge=0)
    rows_after: int = Field(..., ge=0)
    columns_before: int = Field(..., ge=0)
    columns_after: int = Field(..., ge=0)
    output_columns: list[str] = Field(default_factory=list)
    preserved_causal_roles: dict[str, list[str]] = Field(default_factory=dict)
    steps_audit: list[TransformationStepAudit] = Field(default_factory=list)
    output_storage_path: str = Field(..., min_length=1)
    warnings: list[str] = Field(default_factory=list)
    executed_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    provenance: ProvenanceRecord


class DatasetDetailResponse(BaseModel):
    """Detailed dataset metadata response including ingestion provenance and processed versions."""

    model_config = ConfigDict(extra="forbid")

    dataset_id: str
    metadata: DatasetMetadata
    has_tabular_data: bool
    record_state: DatasetRecordState = DatasetRecordState.OBSERVED_RAW
    file_format: str | None = None
    original_filename: str | None = None
    file_size_bytes: int | None = None
    sha256_checksum: str | None = None
    processed_versions: list[str] = Field(default_factory=list)
    saved_preprocessing_config: PreprocessingConfigRecord | None = None
