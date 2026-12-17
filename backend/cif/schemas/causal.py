"""Causal variable declarations, structural graph metadata, and estimation request contracts."""

from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, model_validator

from cif.schemas.common import (
    CausalAssumption,
    EpistemicStatus,
    MissingDataPolicy,
    ProvenanceRecord,
)
from cif.schemas.dataset import DomainIdentification


class VariableSupportType(str, Enum):
    """Support type for treatment or outcome variables."""

    BINARY = "binary"
    CATEGORICAL = "categorical"
    CONTINUOUS = "continuous"
    TIME_TO_EVENT = "time_to_event"


class ConfounderSource(str, Enum):
    """Origin of a confounder declaration."""

    DOMAIN_EXPERT = "domain_expert"
    LITERATURE = "literature"
    DISCOVERY_ALGORITHM = "discovery_algorithm"
    HYBRID = "hybrid"


class CausalEdgeType(str, Enum):
    """Types of edges represented in a causal graph or partial ancestral graph."""

    DIRECTED = "directed"
    BIDIRECTED_CONFOUNDED = "bidirected_confounded"
    UNDIRECTED_MARKOV = "undirected_markov"


class EstimandType(str, Enum):
    """Target causal estimand."""

    ATE = "ATE"
    ATT = "ATT"
    ATC = "ATC"
    CATE = "CATE"
    ITE = "ITE"
    NDE = "NDE"
    NIE = "NIE"


class TreatmentVariable(BaseModel):
    """Declaration of a manipulable treatment or intervention variable."""

    model_config = ConfigDict(extra="forbid")

    name: str = Field(..., min_length=1, description="Feature name representing the treatment/intervention.")
    variable_type: VariableSupportType = Field(..., description="Support type of the treatment.")
    control_value: Any = Field(..., description="Baseline/reference treatment value (e.g., 0 or 'standard_care').")
    intervention_values: list[Any] = Field(
        ...,
        min_length=1,
        description="One or more candidate intervention values to evaluate against control.",
    )
    feasible_bounds: tuple[float, float] | None = Field(
        default=None,
        description="Optional domain-feasible range for continuous interventions.",
    )
    manipulability_note: str = Field(
        ...,
        min_length=1,
        description="Justification that this variable corresponds to a well-defined, feasible intervention (SUTVA/consistency).",
    )
    description: str = Field(default="", description="Detailed definition of the treatment.")


class OutcomeVariable(BaseModel):
    """Declaration of the target outcome variable for causal or predictive analysis."""

    model_config = ConfigDict(extra="forbid")

    name: str = Field(..., min_length=1, description="Feature name representing the outcome.")
    variable_type: VariableSupportType = Field(..., description="Support type of the outcome.")
    unit: str | None = Field(default=None, description="Measurement unit of the outcome.")
    measurement_horizon: str | None = Field(
        default=None,
        description="Temporal horizon over which outcome is measured (e.g., '30_days', '1_semester').",
    )
    desirable_direction: str = Field(
        default="higher_is_better",
        pattern="^(higher_is_better|lower_is_better|context_dependent)$",
        description="Normative direction for decision evaluation.",
    )
    description: str = Field(default="", description="Detailed definition of the outcome.")


class ConfounderDeclaration(BaseModel):
    """Explicit declaration of observed or hypothesized unobserved confounders."""

    model_config = ConfigDict(extra="forbid")

    variable_names: list[str] = Field(
        ...,
        min_length=1,
        description="Names of confounding variables affecting both treatment and outcome.",
    )
    justification: str = Field(
        ...,
        min_length=1,
        description="Domain or structural justification for why these variables are confounders.",
    )
    source: ConfounderSource = Field(..., description="Provenance source of this confounder declaration.")
    observed: bool = Field(
        default=True,
        description="False indicates a known/hypothesized unobserved confounder requiring sensitivity analysis or IV/front-door methods.",
    )
    proxy_variables: list[str] = Field(
        default_factory=list,
        description="Observed proxy variables when observed=False.",
    )


class CausalEdge(BaseModel):
    """Single structural edge within a Causal Graph / Structural Causal Model."""

    model_config = ConfigDict(extra="forbid")

    source: str = Field(..., min_length=1)
    target: str = Field(..., min_length=1)
    edge_type: CausalEdgeType = Field(default=CausalEdgeType.DIRECTED)
    confidence: float | None = Field(
        default=None,
        ge=0.0,
        le=1.0,
        description="Optional structural confidence score (e.g., bootstrap stability); None if expert-asserted.",
    )
    provenance_source: str = Field(
        default="domain_expert",
        description="Origin of the edge (e.g., 'domain_expert', 'pc_algorithm', 'literature').",
    )
    assumption_ref: str | None = Field(default=None, description="Link to a CausalAssumption ID.")

    @model_validator(mode="after")
    def prevent_self_loop(self) -> CausalEdge:
        if self.source == self.target:
            raise ValueError(f"Self-loop detected on node '{self.source}'. Causal DAGs prohibit self-loops.")
        return self


class CausalGraphMetadata(BaseModel):
    """Typed representation of a Causal Graph / Structural Causal Model (Stage 5)."""

    model_config = ConfigDict(extra="forbid")

    graph_id: str = Field(..., min_length=1)
    name: str = Field(..., min_length=1)
    dataset_id: str = Field(..., min_length=1)
    domain: DomainIdentification
    nodes: list[str] = Field(..., min_length=2, description="All observed and latent variable nodes in the graph.")
    latent_nodes: list[str] = Field(
        default_factory=list,
        description="Subset of nodes explicitly declared as unobserved/latent.",
    )
    edges: list[CausalEdge] = Field(default_factory=list)
    is_dag: bool = Field(default=True, description="Whether directed edges form a verified Directed Acyclic Graph.")
    epistemic_status: EpistemicStatus = Field(
        default=EpistemicStatus.CAUSAL_HYPOTHESIZED,
        description="Epistemic maturity of the causal graph.",
    )
    assumptions: list[CausalAssumption] = Field(
        default_factory=list,
        description="Explicit structural assumptions (e.g., Markov condition, faithfulness, causal sufficiency).",
    )
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    provenance: ProvenanceRecord

    @model_validator(mode="after")
    def validate_graph_integrity(self) -> CausalGraphMetadata:
        node_set = set(self.nodes)
        if len(node_set) != len(self.nodes):
            raise ValueError("Causal graph nodes must be unique.")

        unknown_latent = [n for n in self.latent_nodes if n not in node_set]
        if unknown_latent:
            raise ValueError(f"Latent nodes must be declared in nodes: {', '.join(unknown_latent)}")

        for edge in self.edges:
            if edge.source not in node_set or edge.target not in node_set:
                raise ValueError(
                    f"Edge ({edge.source} -> {edge.target}) references node(s) not declared in graph nodes."
                )
        return self


class CausalEstimationRequest(BaseModel):
    """Typed contract requesting causal identification and effect estimation (Stages 6-7)."""

    model_config = ConfigDict(extra="forbid")

    request_id: str = Field(..., min_length=1)
    dataset_id: str = Field(..., min_length=1)
    graph_id: str | None = Field(
        default=None,
        description="Reference to a registered CausalGraphMetadata artifact.",
    )
    domain: DomainIdentification
    treatment: TreatmentVariable
    outcome: OutcomeVariable
    confounders: list[ConfounderDeclaration] = Field(
        default_factory=list,
        description="Explicit observed and unobserved confounder declarations.",
    )
    estimand_type: EstimandType = Field(default=EstimandType.ATE)
    target_subpopulation: dict[str, Any] | None = Field(
        default=None,
        description="Optional conditioning criteria for CATE/ATT subpopulation estimation.",
    )
    required_assumptions: list[CausalAssumption] = Field(
        default_factory=list,
        description="Assumptions that must be documented and preserved through estimation.",
    )
    missing_data_policy: MissingDataPolicy = Field(
        default=MissingDataPolicy.FLAG_AND_PRESERVE,
        description="Explicit missing-data policy. Silent replacement is disallowed.",
    )
    significance_level: float = Field(default=0.05, gt=0.0, lt=0.5)
    random_seed: int = Field(default=42, ge=0)
    provenance: ProvenanceRecord

    @model_validator(mode="after")
    def validate_variable_separation(self) -> CausalEstimationRequest:
        if self.treatment.name == self.outcome.name:
            raise ValueError("Treatment and outcome variables must be distinct.")

        confounder_names = {
            name for decl in self.confounders for name in decl.variable_names
        }
        if self.treatment.name in confounder_names:
            raise ValueError(f"Treatment variable '{self.treatment.name}' cannot also be declared as a confounder.")
        if self.outcome.name in confounder_names:
            raise ValueError(f"Outcome variable '{self.outcome.name}' cannot also be declared as a confounder.")
        return self
