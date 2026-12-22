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
    """Descriptor for one of the 6 core operational stages in the redesigned CIF architecture."""

    model_config = ConfigDict(extra="forbid")

    stage_number: int = Field(..., ge=1, le=6)
    stage_id: str = Field(..., min_length=1)
    name: str = Field(..., min_length=1)
    backend_module: str = Field(..., min_length=1)
    backend_modules: list[str] = Field(
        default_factory=list,
        description="All underlying independent backend packages orchestrated by this operational stage.",
    )
    branch: PipelineBranch
    status: ImplementationStatus = Field(default=ImplementationStatus.IMPLEMENTED)
    algorithmic_capabilities_implemented: bool = Field(
        default=True,
        description="Honest indicator of whether algorithmic capabilities are implemented for this stage.",
    )
    description: str = Field(..., min_length=1)
    internal_operations: list[str] = Field(
        default_factory=list,
        description="Consolidated and standalone internal operations powered by this stage.",
    )
    connected_workspaces: list[str] = Field(
        default_factory=list,
        description="CIF capability workspace IDs powered by this stage.",
    )
    mandatory_safeguards: list[str] = Field(
        default_factory=list,
        description="Non-negotiable scientific safeguards enforced during execution of this stage.",
    )
    legacy_stage_numbers: list[int] = Field(
        default_factory=list,
        description="Historical 15-stage numbers mapped into this 6-stage operational unit for full backward traceability.",
    )
    inputs: list[str] = Field(default_factory=list)
    outputs: list[str] = Field(default_factory=list)
    upstream_stages: list[int] = Field(default_factory=list)
    downstream_stages: list[int] = Field(default_factory=list)
    feedback_targets: list[int] = Field(
        default_factory=list,
        description="Explicit feedback loop destinations (Stage 6 -> Stage 1).",
    )
    planned_phase: str = Field(..., description="Target development phase for algorithmic implementation.")


class StageExecutionStatus(str, Enum):
    """Honest dependency-aware execution status for a 6-stage operational node."""

    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    REUSED = "reused"
    FAILED = "failed"
    BLOCKED = "blocked"
    SKIPPED = "skipped"


class WorkspaceStageMapping(BaseModel):
    """Authoritative mapping between one of the 8 CIF capability workspaces and the 6 operational stages."""

    model_config = ConfigDict(extra="forbid")

    workspace_number: int = Field(..., ge=1, le=8)
    workspace_id: str
    workspace_name: str
    required_stages: list[int] = Field(default_factory=list)
    optional_reused_stages: list[int] = Field(default_factory=list)
    primary_stage: int = Field(..., ge=1, le=6)
    legacy_stage_numbers: list[int] = Field(default_factory=list)
    description: str


class DatasetStageStatusRecord(BaseModel):
    """Live dependency-aware state of one operational stage for a specific dataset."""

    model_config = ConfigDict(extra="forbid")

    stage_number: int = Field(..., ge=1, le=6)
    stage_id: str
    stage_name: str
    status: StageExecutionStatus
    reusable_artifact_ids: list[str] = Field(default_factory=list)
    latest_artifact_id: str | None = None
    upstream_invalidated: bool = False
    invalidation_reason: str | None = None
    blocking_reasons: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    detail: str = ""


class DatasetPipelineStatus(BaseModel):
    """Complete live 6-stage dependency status for a dataset, including reuse & invalidation state."""

    model_config = ConfigDict(extra="forbid")

    dataset_id: str
    dataset_name: str
    dataset_version: str = "raw"
    schema_hash: str | None = None
    multi_domain_detected: bool = False
    domain_column: str | None = None
    stages: list[DatasetStageStatusRecord] = Field(default_factory=list)
    workspace_readiness: dict[str, StageExecutionStatus] = Field(default_factory=dict)
    evaluated_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))


class StageExecutionRequest(BaseModel):
    """Request to execute or reuse a single operational stage with dependency resolution."""

    model_config = ConfigDict(extra="forbid")

    dataset_id: str = Field(..., min_length=1)
    dataset_version: str = Field(default="raw")
    force_rerun: bool = Field(
        default=False,
        description="If False, reuses valid non-invalidated upstream and target artifacts.",
    )
    allow_pooled_multidomain: bool = Field(
        default=False,
        description="Must remain False unless cross-domain pooling is explicitly justified.",
    )
    # Optional stage-specific execution payloads (passed directly to existing validated engines)
    predictive_config: dict[str, Any] | None = None
    discovery_config: dict[str, Any] | None = None
    identification_query: dict[str, Any] | None = None
    estimation_config: dict[str, Any] | None = None
    scm_config: dict[str, Any] | None = None


class WorkspaceExecutionRequest(StageExecutionRequest):
    """Workspace-triggered execution request running only stages required by that workspace."""

    pass


class StageExecutionStepResult(BaseModel):
    """Recorded outcome for a single stage inside a dependency-aware pipeline run."""

    model_config = ConfigDict(extra="forbid")

    stage_number: int = Field(..., ge=1, le=6)
    stage_id: str
    stage_name: str
    status: StageExecutionStatus
    reused_existing_artifact: bool = False
    artifact_id: str | None = None
    upstream_invalidated: bool = False
    reason: str = ""
    blocking_reasons: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    duration_ms: float = 0.0


class PipelineExecutionRun(BaseModel):
    """Persisted audit record for a stage-level or workspace-triggered 6-stage pipeline execution."""

    model_config = ConfigDict(extra="forbid")

    run_id: str
    trigger_type: str = Field(..., description="'stage' or 'workspace'.")
    target_stage: int | None = None
    target_workspace: str | None = None
    dataset_id: str
    dataset_version: str = "raw"
    required_stages: list[int] = Field(default_factory=list)
    overall_status: StageExecutionStatus
    steps: list[StageExecutionStepResult] = Field(default_factory=list)
    reused_stages: list[int] = Field(default_factory=list)
    executed_stages: list[int] = Field(default_factory=list)
    blocked_stages: list[int] = Field(default_factory=list)
    skipped_stages: list[int] = Field(default_factory=list)
    refusal_safeguards_enforced: bool = True
    started_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    completed_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))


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
    phase: str = Field(default="6-Stage Operational Causal Intelligence Platform")
    timestamp: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    pipeline_stages_registered: int
    pipeline_stages_implemented_count: int = Field(
        default=0,
        description="Honest count of canonical 6 operational CIF pipeline stages currently implemented.",
    )
    legacy_stages_mapped: int = Field(
        default=15,
        description="Total legacy 15-stage units consolidated into the 6 operational stages with full provenance.",
    )
    backend_modules_registered: int
    domains_registered: list[str]
    algorithms_implemented_count: int = Field(
        default=0,
        description="Honest total count of registered implemented ML/causal algorithms, identification criteria, and estimators.",
    )
    implemented_algorithms_by_stage: dict[str, int] = Field(
        default_factory=dict,
        description="Per-stage breakdown of implemented algorithms/criteria/estimators.",
    )


class ErrorResponse(BaseModel):
    """Consistent structured API error response."""

    model_config = ConfigDict(extra="forbid")

    error_code: str
    message: str
    details: Any = None
    request_id: str | None = None
    timestamp: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
