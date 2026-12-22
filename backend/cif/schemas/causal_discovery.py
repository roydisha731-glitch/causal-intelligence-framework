"""Phase 4 Pydantic v2 contracts for the Causal Knowledge and Discovery Engine (Stages 4 & 5).

Strict scientific guardrails:
- Every discovered structure is locked to `EpistemicStatus.CAUSAL_HYPOTHESIZED` and
  `is_validated_causal_model = False` (candidate causal graph, never a proven causal model).
- User-supplied domain knowledge is stored separately from algorithm-generated edges and
  tagged with explicit `EdgeOrigin`.
- Partially directed CPDAGs and unresolved orientations are represented faithfully without
  forcing arbitrary edge directions.
- Bootstrap stability frequencies are explicitly distinguished from causal probabilities.
"""

from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from cif.schemas.common import (
    CausalAssumption,
    DomainType,
    EpistemicStatus,
    MissingDataPolicy,
    ProvenanceRecord,
)
from cif.schemas.dataset import FeatureDataType, FeatureRole


class DiscoveryAlgorithmId(str, Enum):
    """Supported causal structure discovery algorithms."""

    PC = "pc"
    GES = "ges"


class PCIndependenceTest(str, Enum):
    """Explicit conditional independence test choices for the PC algorithm."""

    FISHERZ = "fisherz"
    CHISQ = "chisq"
    GSQ = "gsq"


class GESScoreFunction(str, Enum):
    """Explicit score functions for the GES algorithm."""

    LOCAL_SCORE_BIC = "local_score_BIC"
    LOCAL_SCORE_BIC_FROM_COV = "local_score_BIC_from_cov"
    LOCAL_SCORE_BDEU = "local_score_BDeu"


class DiscoveryJobState(str, Enum):
    """Lifecycle status of a causal discovery execution."""

    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"


class GraphStructureType(str, Enum):
    """Structural classification of a candidate causal graph."""

    DAG = "dag"
    CPDAG_PARTIALLY_DIRECTED = "cpdag_partially_directed"
    UNDIRECTED = "undirected"
    CYCLIC_INVALID = "cyclic_invalid"


class StandardEdgeType(str, Enum):
    """Supported candidate graph edge types."""

    DIRECTED = "directed"
    UNDIRECTED = "undirected"
    PARTIALLY_DIRECTED = "partially_directed"
    UNRESOLVED = "unresolved"


class EdgeOrigin(str, Enum):
    """Distinguishes domain assumptions from empirically discovered candidates."""

    USER_DOMAIN_KNOWLEDGE = "user_domain_knowledge"
    ALGORITHM_CANDIDATE = "algorithm_candidate"
    ALGORITHM_CONSTRAINED = "algorithm_constrained"


class EdgeOrientationStatus(str, Enum):
    """Explicit orientation resolution status for an edge."""

    DIRECTED = "directed"
    UNDIRECTED_EQUIVALENCE = "undirected_equivalence"
    PARTIALLY_DIRECTED = "partially_directed"
    UNRESOLVED_BIDIRECTED = "unresolved_bidirected"


class DirectedEdgeSpec(BaseModel):
    """User-specified required or forbidden directed edge constraint."""

    model_config = ConfigDict(extra="forbid")

    source: str = Field(..., min_length=1)
    target: str = Field(..., min_length=1)
    rationale: str = Field(default="", description="Domain justification for this edge constraint.")


class TemporalTier(BaseModel):
    """Temporal ordering tier: variables in higher tiers cannot cause variables in lower tiers."""

    model_config = ConfigDict(extra="forbid")

    tier: int = Field(..., ge=0, description="Non-negative temporal index (0 = earliest).")
    variables: list[str] = Field(..., min_length=1)
    description: str = Field(default="")


class DomainKnowledgeConstraints(BaseModel):
    """User-supplied domain knowledge and assumptions stored separately from algorithm outputs."""

    model_config = ConfigDict(extra="forbid")

    required_edges: list[DirectedEdgeSpec] = Field(default_factory=list)
    forbidden_edges: list[DirectedEdgeSpec] = Field(default_factory=list)
    temporal_tiers: list[TemporalTier] = Field(default_factory=list)
    variable_roles: dict[str, FeatureRole] = Field(default_factory=dict)
    known_domain_constraints: list[str] = Field(default_factory=list)
    potential_confounders: list[str] = Field(default_factory=list)
    suspected_latent_confounders: list[str] = Field(default_factory=list)
    background_assumptions: list[str] = Field(default_factory=list)


class DiscoveryStabilityConfig(BaseModel):
    """Optional, configurable bootstrap stability assessment settings (Task 7)."""

    model_config = ConfigDict(extra="forbid")

    enabled: bool = Field(
        default=False,
        description="Disabled by default because repeated resampling is computationally intensive.",
    )
    bootstrap_resamples: int = Field(default=10, ge=2, le=50)
    sample_fraction: float = Field(default=0.8, ge=0.5, le=1.0)
    random_seed: int = Field(default=42, ge=0)


class DiscoveryConfig(BaseModel):
    """Explicit, reproducible configuration for a causal discovery execution."""

    model_config = ConfigDict(extra="forbid")

    dataset_id: str = Field(..., min_length=1)
    dataset_version: str = Field(default="raw", min_length=1)
    selected_variables: list[str] = Field(..., min_length=2)
    algorithm: DiscoveryAlgorithmId = Field(default=DiscoveryAlgorithmId.PC)
    alpha: float = Field(
        default=0.05,
        gt=0.0,
        lt=0.5,
        description="Significance level for PC conditional independence tests.",
    )
    independence_test: PCIndependenceTest = Field(
        default=PCIndependenceTest.FISHERZ,
        description="Conditional independence test for PC.",
    )
    score_function: GESScoreFunction = Field(
        default=GESScoreFunction.LOCAL_SCORE_BIC,
        description="Score function for GES.",
    )
    max_parents: int | None = Field(
        default=None,
        ge=1,
        le=20,
        description="Optional maximum parent count stopping criterion for GES search.",
    )
    missing_data_policy: MissingDataPolicy = Field(
        default=MissingDataPolicy.FAIL_ON_MISSING,
        description="Explicit missing-data policy. Silent row/column deletion is strictly prohibited.",
    )
    random_seed: int = Field(default=42, ge=0)
    domain_knowledge: DomainKnowledgeConstraints = Field(
        default_factory=DomainKnowledgeConstraints
    )
    stability: DiscoveryStabilityConfig = Field(default_factory=DiscoveryStabilityConfig)
    graph_name: str | None = Field(default=None)
    notes: str = Field(default="")

    @model_validator(mode="after")
    def check_unique_selected_variables(self) -> DiscoveryConfig:
        if len(set(self.selected_variables)) != len(self.selected_variables):
            raise ValueError("Duplicate variables are not allowed in selected_variables.")
        return self


class DiscoveryConfigRecord(BaseModel):
    """Saved discovery configuration bound to a dataset with deterministic config hash."""

    model_config = ConfigDict(extra="forbid")

    dataset_id: str
    config: DiscoveryConfig
    config_hash: str = Field(..., min_length=64, max_length=64)
    updated_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))


class DiscoveryAlgorithmDescriptor(BaseModel):
    """Complete scientific documentation of a registered causal discovery algorithm."""

    model_config = ConfigDict(extra="forbid")

    algorithm_id: DiscoveryAlgorithmId
    display_name: str
    paradigm: Literal["constraint_based", "score_based"]
    library_name: str
    library_version: str
    method_details: str
    statistical_assumptions: list[str]
    data_requirements: list[str]
    supported_variable_types: list[str]
    known_limitations: list[str]
    reproducibility_notes: str
    default_parameters: dict[str, Any]


class DiscoveryValidationReport(BaseModel):
    """Pre-discovery dataset, variable, and domain-constraint validation report."""

    model_config = ConfigDict(extra="forbid")

    valid: bool
    dataset_id: str
    dataset_version: str
    algorithm: DiscoveryAlgorithmId
    selected_variables: list[str]
    row_count: int = Field(..., ge=0)
    errors: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    missing_value_summary: dict[str, int] = Field(default_factory=dict)
    constant_variables: list[str] = Field(default_factory=list)
    unsupported_variables: list[str] = Field(default_factory=list)
    constraint_conflicts: list[str] = Field(default_factory=list)
    sample_size_warnings: list[str] = Field(default_factory=list)


class CandidateGraphNode(BaseModel):
    """Standardized node in a candidate causal graph (Task 5)."""

    model_config = ConfigDict(extra="forbid")

    node_id: str = Field(..., min_length=1)
    feature_name: str = Field(..., min_length=1)
    data_type: FeatureDataType = Field(default=FeatureDataType.CONTINUOUS)
    variable_role: FeatureRole = Field(default=FeatureRole.UNASSIGNED)
    source_dataset: str = Field(..., min_length=1)
    domain_type: DomainType = Field(default=DomainType.GENERAL)
    temporal_tier: int | None = None
    is_latent: bool = False
    domain_metadata: dict[str, Any] = Field(default_factory=dict)


class CandidateGraphEdge(BaseModel):
    """Standardized edge distinguishing domain knowledge, candidate edges, and orientation state."""

    model_config = ConfigDict(extra="forbid")

    edge_id: str = Field(..., min_length=1)
    source: str = Field(..., min_length=1)
    target: str = Field(..., min_length=1)
    edge_type: StandardEdgeType
    discovery_method: str = Field(..., min_length=1)
    origin: EdgeOrigin
    orientation_status: EdgeOrientationStatus
    stability_frequency: float | None = Field(
        default=None,
        ge=0.0,
        le=1.0,
        description="Empirical bootstrap resample frequency ONLY when stability analysis was run. Not a causal probability.",
    )
    supporting_metadata: dict[str, Any] = Field(default_factory=dict)


class CandidateCausalGraph(BaseModel):
    """Candidate causal structure (DAG, CPDAG, or undirected) explicitly tagged as hypothesized."""

    model_config = ConfigDict(extra="forbid")

    graph_id: str = Field(..., min_length=1)
    name: str = Field(..., min_length=1)
    dataset_id: str = Field(..., min_length=1)
    dataset_version: str = Field(default="raw")
    domain_type: DomainType = Field(default=DomainType.GENERAL)
    structure_type: GraphStructureType
    epistemic_status: Literal[EpistemicStatus.CAUSAL_HYPOTHESIZED] = (
        EpistemicStatus.CAUSAL_HYPOTHESIZED
    )
    is_validated_causal_model: Literal[False] = False
    nodes: list[CandidateGraphNode]
    edges: list[CandidateGraphEdge]
    directed_edge_count: int = Field(default=0, ge=0)
    undirected_edge_count: int = Field(default=0, ge=0)
    partially_directed_edge_count: int = Field(default=0, ge=0)
    unresolved_edge_count: int = Field(default=0, ge=0)
    user_specified_edge_count: int = Field(default=0, ge=0)
    algorithm_candidate_edge_count: int = Field(default=0, ge=0)


class GraphValidationReport(BaseModel):
    """Structural validation report distinguishing valid DAGs, valid CPDAGs, and invalid graphs."""

    model_config = ConfigDict(extra="forbid")

    valid: bool
    structure_type: GraphStructureType
    is_dag: bool
    is_partially_directed: bool
    has_cycles: bool
    cycle_paths: list[list[str]] = Field(default_factory=list)
    invalid_node_references: list[str] = Field(default_factory=list)
    duplicate_edges: list[str] = Field(default_factory=list)
    self_loops: list[str] = Field(default_factory=list)
    constraint_violations: list[str] = Field(default_factory=list)
    errors: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)


class GraphValidationRequest(BaseModel):
    """Request payload for validating a candidate causal graph with optional domain constraints."""

    model_config = ConfigDict(extra="forbid")

    graph: CandidateCausalGraph
    domain_knowledge: DomainKnowledgeConstraints | None = None


class EdgeStabilitySummary(BaseModel):
    """Bootstrap edge frequency entry explicitly distinguished from causal probability."""

    model_config = ConfigDict(extra="forbid")

    edge_key: str
    source: str
    target: str
    edge_type: StandardEdgeType
    resample_frequency: float = Field(..., ge=0.0, le=1.0)
    resamples_present: int = Field(..., ge=0)
    total_resamples: int = Field(..., ge=1)
    interpretation_note: str = Field(
        default=(
            "Empirical frequency across bootstrap resamples under identical assumptions; "
            "edge stability does NOT establish causal truth or causal probability."
        )
    )


class DiscoveryResultRecord(BaseModel):
    """Immutable, non-overwriting record of one causal discovery run with full provenance."""

    model_config = ConfigDict(extra="forbid")

    result_id: str = Field(..., min_length=1)
    graph_id: str = Field(..., min_length=1)
    dataset_id: str = Field(..., min_length=1)
    dataset_version: str = Field(default="raw")
    schema_hash: str | None = None
    selected_variables: list[str]
    algorithm: DiscoveryAlgorithmId
    algorithm_display_name: str
    library_versions: dict[str, str] = Field(default_factory=dict)
    parameters: dict[str, Any] = Field(default_factory=dict)
    random_seed: int
    preprocessing_note: str
    config: DiscoveryConfig
    config_hash: str = Field(..., min_length=64, max_length=64)
    user_domain_knowledge: DomainKnowledgeConstraints
    candidate_graph: CandidateCausalGraph
    graph_validation: GraphValidationReport
    assumptions: list[CausalAssumption] = Field(default_factory=list)
    limitations: list[str] = Field(default_factory=list)
    validation_warnings: list[str] = Field(default_factory=list)
    stability_results: list[EdgeStabilitySummary] | None = None
    stability_disclaimer: str | None = None
    execution_duration_ms: float = Field(..., ge=0.0)
    executed_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    provenance: ProvenanceRecord
    epistemic_disclaimer: str = Field(
        default=(
            "Candidate causal structure only (not a validated causal model). Observational data alone "
            "cannot prove causality; discovered edges depend on untestable assumptions such as causal "
            "sufficiency, Markov condition, and faithfulness."
        )
    )


class DiscoveryJobStatus(BaseModel):
    """Status tracker for causal discovery runs."""

    model_config = ConfigDict(extra="forbid")

    job_id: str
    status: DiscoveryJobState
    result_id: str | None = None
    graph_id: str | None = None
    dataset_id: str
    algorithm: DiscoveryAlgorithmId
    started_at: datetime
    completed_at: datetime | None = None
    error_message: str | None = None


class DiscoveryComparisonRequest(BaseModel):
    """Request to compare two or more discovery results."""

    model_config = ConfigDict(extra="forbid")

    result_ids: list[str] = Field(..., min_length=2)


class DiscoveryComparisonReport(BaseModel):
    """Structured agreement and disagreement summary across discovery results."""

    model_config = ConfigDict(extra="forbid")

    result_ids: list[str]
    algorithms_compared: dict[str, str]
    shared_variables: list[str]
    shared_skeleton_edges: list[str]
    shared_directed_edges: list[str]
    unique_edges_by_result: dict[str, list[str]]
    orientation_disagreements: list[dict[str, Any]]
    skeleton_jaccard_similarity: float = Field(..., ge=0.0, le=1.0)
    directed_jaccard_similarity: float = Field(..., ge=0.0, le=1.0)
    interpretation_note: str = Field(
        default=(
            "Agreement across algorithms or seeds reflects statistical stability under shared "
            "observational assumptions and does NOT establish causal truth."
        )
    )
