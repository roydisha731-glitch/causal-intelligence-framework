"""Shared enums, epistemic markers, missing-data policies, and provenance contracts.

These primitives enforce CIF's core scientific invariants across every module:
1. Statistical association is never equated with causation.
2. Missing or invalid data is never silently replaced.
3. Causal assumptions and execution provenance are preserved end-to-end.
"""

from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field


class DomainType(str, Enum):
    """Supported application domains plus an extensible general/custom slot."""

    HEALTHCARE = "healthcare"
    EDUCATION = "education"
    FINANCE = "finance"
    BUSINESS = "business"
    GENERAL = "general"


class EpistemicStatus(str, Enum):
    """Explicit epistemic classification of any analytical output.

    Prevents downstream modules or decision-makers from mistaking
    correlational predictions for verified causal effects.
    """

    ASSOCIATIONAL_ONLY = "associational_only"
    CAUSAL_HYPOTHESIZED = "causal_hypothesized"
    CAUSAL_IDENTIFIED = "causal_identified"
    CAUSAL_ESTIMATED_UNVERIFIED = "causal_estimated_unverified"
    CAUSAL_ROBUST = "causal_robust"
    ABSTAINED = "abstained"


class ImplementationStatus(str, Enum):
    """Honest lifecycle status of each CIF pipeline module."""

    NOT_IMPLEMENTED = "not_implemented"
    INTERFACE_ONLY = "interface_only"
    SCAFFOLDED = "scaffolded"
    IN_DEVELOPMENT = "in_development"
    IMPLEMENTED = "implemented"
    VALIDATED = "validated"


class MissingDataPolicy(str, Enum):
    """Explicit missing-data handling policies.

    Silent imputation is intentionally excluded from this enumeration.
    """

    FAIL_ON_MISSING = "fail_on_missing"
    FLAG_AND_PRESERVE = "flag_and_preserve"
    COMPLETE_CASE_EXPLICIT = "complete_case_explicit"
    EXPLICIT_MODEL_BASED = "explicit_model_based"


class AssumptionStatus(str, Enum):
    """Verification state of a declared causal or statistical assumption."""

    DECLARED_UNTESTED = "declared_untested"
    PARTIALLY_TESTED = "partially_tested"
    SUPPORTED = "supported"
    VIOLATED = "violated"
    UNTESTABLE_BY_DATA = "untestable_by_data"


class CausalAssumption(BaseModel):
    """Explicit record of an assumption required for causal identification or estimation."""

    model_config = ConfigDict(extra="forbid")

    assumption_id: str = Field(..., min_length=1, description="Unique identifier for the assumption.")
    name: str = Field(..., min_length=1, description="Short name (e.g., 'Conditional Ignorability', 'Positivity').")
    description: str = Field(..., min_length=1, description="Formal or domain-specific statement of the assumption.")
    status: AssumptionStatus = Field(
        default=AssumptionStatus.DECLARED_UNTESTED,
        description="Current verification status of the assumption.",
    )
    testable: bool = Field(
        default=False,
        description="Whether this assumption can be empirically falsified or bounded from observed data.",
    )
    verification_method: str | None = Field(
        default=None,
        description="Diagnostic or sensitivity method used to assess this assumption, if applicable.",
    )


class ProvenanceRecord(BaseModel):
    """Audit trail preserving data lineage, configuration, and assumptions."""

    model_config = ConfigDict(extra="forbid")

    source_id: str = Field(..., min_length=1, description="Identifier of the originating dataset, module, or actor.")
    created_at: datetime = Field(
        default_factory=lambda: datetime.now(timezone.utc),
        description="UTC timestamp when this record was created.",
    )
    software_version: str = Field(default="0.1.0-phase1", description="CIF software version.")
    config_hash: str | None = Field(default=None, description="Reproducible SHA-256 hash of configuration.")
    assumptions_preserved: list[str] = Field(
        default_factory=list,
        description="IDs of causal or statistical assumptions propagated into this artifact.",
    )
    audit_notes: list[str] = Field(
        default_factory=list,
        description="Human- or system-generated audit trail notes.",
    )
    extra_metadata: dict[str, Any] = Field(
        default_factory=dict,
        description="Optional structured provenance fields.",
    )
