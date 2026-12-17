"""Domain identification, feature metadata, and dataset metadata contracts."""

from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, model_validator

from cif.schemas.common import DomainType, MissingDataPolicy, ProvenanceRecord


class DecisionStakes(str, Enum):
    """Risk tier for decisions informed by CIF outputs."""

    LOW = "low"
    MODERATE = "moderate"
    HIGH = "high"
    CRITICAL = "critical"


class FeatureDataType(str, Enum):
    """Typed measurement scale for a dataset feature."""

    BINARY = "binary"
    CATEGORICAL = "categorical"
    ORDINAL = "ordinal"
    CONTINUOUS = "continuous"
    COUNT = "count"
    DATETIME = "datetime"
    TEXT = "text"
    IDENTIFIER = "identifier"


class FeatureRole(str, Enum):
    """Structural role of a feature in predictive and causal workflows."""

    TREATMENT = "treatment"
    OUTCOME = "outcome"
    CONFOUNDER = "confounder"
    MEDIATOR = "mediator"
    INSTRUMENT = "instrument"
    COLLIDER = "collider"
    EFFECT_MODIFIER = "effect_modifier"
    COVARIATE = "covariate"
    IDENTIFIER = "identifier"
    UNASSIGNED = "unassigned"


class MissingnessMechanism(str, Enum):
    """Hypothesized statistical mechanism behind missing values."""

    MCAR = "mcar"
    MAR = "mar"
    MNAR = "mnar"
    UNKNOWN = "unknown"


class DomainIdentification(BaseModel):
    """Metadata describing the operational domain and governance context."""

    model_config = ConfigDict(extra="forbid")

    domain_type: DomainType = Field(..., description="Canonical domain classification.")
    subdomain: str | None = Field(
        default=None,
        description="Optional domain specialization (e.g., 'critical_care', 'higher_education', 'credit_underwriting').",
    )
    adapter_id: str = Field(..., min_length=1, description="Registered domain adapter identifier.")
    decision_stakes: DecisionStakes = Field(
        default=DecisionStakes.HIGH,
        description="Risk tier governing evidence thresholds and human-review requirements.",
    )
    regulatory_context: list[str] = Field(
        default_factory=list,
        description="Applicable governance, ethical, or regulatory standards.",
    )
    domain_constraints: list[str] = Field(
        default_factory=list,
        description="Domain-specific operational or intervention feasibility constraints.",
    )


class FeatureMetadata(BaseModel):
    """Typed schema describing a single variable in a dataset."""

    model_config = ConfigDict(extra="forbid")

    name: str = Field(..., min_length=1, description="Column or variable name.")
    data_type: FeatureDataType = Field(..., description="Measurement data type.")
    role: FeatureRole = Field(default=FeatureRole.UNASSIGNED, description="Declared structural/causal role.")
    description: str = Field(default="", description="Human-readable variable definition.")
    unit: str | None = Field(default=None, description="Physical, financial, or measurement unit.")
    missing_rate: float = Field(
        default=0.0,
        ge=0.0,
        le=1.0,
        description="Observed fraction of missing records in [0.0, 1.0]. Never silently masked.",
    )
    missingness_mechanism: MissingnessMechanism = Field(
        default=MissingnessMechanism.UNKNOWN,
        description="Hypothesized missing-data mechanism (MCAR/MAR/MNAR/unknown).",
    )
    valid_range: tuple[float, float] | None = Field(
        default=None,
        description="Optional inclusive [min, max] validity bounds for numeric variables.",
    )
    allowed_categories: list[str] | None = Field(
        default=None,
        description="Optional exhaustive list of valid categories for categorical/binary variables.",
    )
    sensitive_attribute: bool = Field(
        default=False,
        description="Indicates protected or equity-sensitive attribute requiring fairness auditing.",
    )

    @model_validator(mode="after")
    def validate_numeric_bounds(self) -> FeatureMetadata:
        if self.valid_range is not None and self.valid_range[0] > self.valid_range[1]:
            raise ValueError("valid_range lower bound must be less than or equal to upper bound.")
        return self


class DatasetMetadata(BaseModel):
    """Comprehensive typed contract for registering and auditing a dataset."""

    model_config = ConfigDict(extra="forbid")

    dataset_id: str = Field(..., min_length=1, description="Unique dataset identifier.")
    name: str = Field(..., min_length=1, description="Human-readable dataset name.")
    version: str = Field(default="1.0.0", min_length=1, description="Dataset schema/snapshot version.")
    description: str = Field(default="", description="Summary of dataset scope and collection context.")
    domain: DomainIdentification = Field(..., description="Domain context for this dataset.")
    source_uri: str = Field(..., min_length=1, description="Immutable source path or URI.")
    record_count: int | None = Field(
        default=None,
        ge=0,
        description="Observed row count (None if metadata is declared prior to ingestion).",
    )
    features: list[FeatureMetadata] = Field(
        ...,
        min_length=1,
        description="Typed variable declarations for all dataset columns.",
    )
    missing_data_policy: MissingDataPolicy = Field(
        default=MissingDataPolicy.FLAG_AND_PRESERVE,
        description="Explicit missing-data policy. Silent imputation is prohibited.",
    )
    schema_hash: str | None = Field(default=None, description="Deterministic hash of feature schema.")
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    provenance: ProvenanceRecord = Field(..., description="Lineage and governance provenance.")
    extra_attributes: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def validate_unique_features(self) -> DatasetMetadata:
        names = [feature.name for feature in self.features]
        duplicates = sorted({n for n in names if names.count(n) > 1})
        if duplicates:
            raise ValueError(f"Duplicate feature names are not allowed: {', '.join(duplicates)}")
        return self

    @property
    def feature_count(self) -> int:
        return len(self.features)
