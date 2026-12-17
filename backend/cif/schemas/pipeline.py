"""Pipeline architecture metadata, experiment registration, and API response schemas."""

from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from cif.schemas.common import DomainType, ImplementationStatus, MissingDataPolicy


class PipelineBranch(str, Enum):
    """Architectural branch to which a CIF stage belongs."""

    INPUT_PREPROCESSING = "input_preprocessing"
    PREDICTIVE_BRANCH = "predictive_branch"
    CAUSAL_BRANCH = "causal_branch"
    INTEGRATION_EVALUATION = "integration_evaluation"
    DECISION_OUTPUT = "decision_output"
    FEEDBACK_MONITORING = "feedback_monitoring"


class PipelineStageDescriptor(BaseModel):
    """Descriptor for one of the 15 canonical stages in the CIF architecture."""

    model_config = ConfigDict(extra="forbid")

    stage_number: int = Field(..., ge=1, le=15)
    stage_id: str = Field(..., min_length=1)
    name: str = Field(..., min_length=1)
    backend_module: str = Field(..., min_length=1)
    branch: PipelineBranch
    status: ImplementationStatus = Field(default=ImplementationStatus.INTERFACE_ONLY)
    algorithmic_capabilities_implemented: bool = Field(
        default=False,
        description="Explicitly False in Phase 1 so the UI never overstates algorithmic readiness.",
    )
    description: str = Field(..., min_length=1)
    inputs: list[str] = Field(default_factory=list)
    outputs: list[str] = Field(default_factory=list)
    upstream_stages: list[int] = Field(default_factory=list)
    downstream_stages: list[int] = Field(default_factory=list)
    feedback_targets: list[int] = Field(
        default_factory=list,
        description="Explicit feedback loop destinations (e.g., Stage 15 -> Stage 2).",
    )
    planned_phase: str = Field(..., description="Target development phase for algorithmic implementation.")


class ExperimentStatus(str, Enum):
    """Honest execution status for registered experiments in Phase 1."""

    CONFIGURED = "configured"
    REGISTERED = "registered"
    NOT_EXECUTED = "not_executed"


class ExperimentCreateRequest(BaseModel):
    """Request payload to register a reproducible experiment configuration (no execution in Phase 1)."""

    model_config = ConfigDict(extra="forbid")

    name: str = Field(..., min_length=3, max_length=160)
    domain: DomainType
    dataset_id: str | None = Field(default=None, description="Optional registered dataset ID.")
    config_path: str = Field(
        default="experiments/configs/experiment_template.yaml",
        min_length=1,
    )
    random_seed: int = Field(default=42, ge=0)
    missing_data_policy: MissingDataPolicy = Field(default=MissingDataPolicy.FLAG_AND_PRESERVE)
    hypothesis: str = Field(..., min_length=5, description="Research hypothesis or causal question.")
    notes: str = Field(default="")


class ExperimentRecord(BaseModel):
    """Registered experiment configuration record (never contains fabricated results)."""

    model_config = ConfigDict(extra="forbid")

    experiment_id: str = Field(..., min_length=1)
    name: str
    domain: DomainType
    dataset_id: str | None = None
    status: ExperimentStatus = Field(default=ExperimentStatus.NOT_EXECUTED)
    config_path: str
    random_seed: int
    missing_data_policy: MissingDataPolicy
    hypothesis: str
    notes: str = ""
    results_available: bool = Field(
        default=False,
        description="Explicitly False until Phase 2+ empirical execution pipelines run.",
    )
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))


class DomainAdapterSummary(BaseModel):
    """Serializable summary of a registered domain adapter."""

    model_config = ConfigDict(extra="forbid")

    domain_type: DomainType
    adapter_id: str
    display_name: str
    description: str
    decision_stakes: str
    regulatory_context: list[str]
    domain_constraints: list[str]
    default_assumptions: list[dict[str, Any]]
    prohibited_interventions: list[str]
    implementation_status: ImplementationStatus


class HealthResponse(BaseModel):
    """Standardized health-check response."""

    model_config = ConfigDict(extra="forbid")

    status: str = Field(default="ok")
    service: str
    version: str
    api_version: str
    environment: str
    phase: str = Field(default="Phase 1 - Research Foundation")
    timestamp: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    pipeline_stages_registered: int
    backend_modules_registered: int
    domains_registered: list[str]
    algorithms_implemented_count: int = Field(
        default=0,
        description="Honest count of implemented causal/ML algorithms in the current phase.",
    )


class ErrorResponse(BaseModel):
    """Consistent structured API error response."""

    model_config = ConfigDict(extra="forbid")

    error_code: str
    message: str
    details: Any = None
    request_id: str | None = None
    timestamp: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
