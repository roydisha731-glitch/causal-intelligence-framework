"""Abstract DomainAdapter interface keeping core CIF modules strictly domain-agnostic."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

from cif.schemas.common import CausalAssumption, DomainType, ImplementationStatus
from cif.schemas.dataset import DatasetMetadata, DecisionStakes, DomainIdentification
from cif.schemas.pipeline import DomainAdapterSummary


class DomainAdapter(ABC):
    """Contract that every domain adapter (healthcare, education, finance, business, or future domains) must implement."""

    @property
    @abstractmethod
    def domain_type(self) -> DomainType:
        """Canonical DomainType served by this adapter."""

    @property
    @abstractmethod
    def adapter_id(self) -> str:
        """Unique adapter identifier."""

    @property
    @abstractmethod
    def display_name(self) -> str:
        """Human-readable domain label."""

    @property
    @abstractmethod
    def description(self) -> str:
        """Scope of causal decision science tasks in this domain."""

    @property
    @abstractmethod
    def decision_stakes(self) -> DecisionStakes:
        """Default risk tier for decisions in this domain."""

    @property
    def implementation_status(self) -> ImplementationStatus:
        return ImplementationStatus.SCAFFOLDED

    @abstractmethod
    def get_regulatory_context(self) -> list[str]:
        """Return applicable governance, ethical, and regulatory frameworks."""

    @abstractmethod
    def get_domain_constraints(self) -> list[str]:
        """Return operational or domain feasibility constraints."""

    @abstractmethod
    def get_default_assumptions(self) -> list[CausalAssumption]:
        """Return baseline causal assumptions typically declared in this domain."""

    @abstractmethod
    def get_prohibited_interventions(self) -> list[str]:
        """Return immutable, protected, or unethical variables that cannot be treated as interventions."""

    def get_domain_identification(self, subdomain: str | None = None) -> DomainIdentification:
        """Construct a typed DomainIdentification contract from this adapter."""
        return DomainIdentification(
            domain_type=self.domain_type,
            subdomain=subdomain,
            adapter_id=self.adapter_id,
            decision_stakes=self.decision_stakes,
            regulatory_context=self.get_regulatory_context(),
            domain_constraints=self.get_domain_constraints(),
        )

    def validate_dataset_metadata(self, dataset: DatasetMetadata) -> list[str]:
        """Run domain-specific validation checks against a DatasetMetadata schema.

        Returns a list of violation or warning messages (empty list means clean pass).
        """
        issues: list[str] = []
        if dataset.domain.domain_type != self.domain_type:
            issues.append(
                f"Dataset domain '{dataset.domain.domain_type.value}' does not match adapter '{self.domain_type.value}'."
            )
        prohibited = {item.lower() for item in self.get_prohibited_interventions()}
        for feature in dataset.features:
            if feature.role.value == "treatment" and feature.name.lower() in prohibited:
                issues.append(
                    f"Feature '{feature.name}' is marked as a prohibited intervention in domain '{self.domain_type.value}'."
                )
        return issues

    def to_summary(self) -> DomainAdapterSummary:
        """Serialize adapter metadata for API responses and research dashboard inspection."""
        return DomainAdapterSummary(
            domain_type=self.domain_type,
            adapter_id=self.adapter_id,
            display_name=self.display_name,
            description=self.description,
            decision_stakes=self.decision_stakes.value,
            regulatory_context=self.get_regulatory_context(),
            domain_constraints=self.get_domain_constraints(),
            default_assumptions=[a.model_dump() for a in self.get_default_assumptions()],
            prohibited_interventions=self.get_prohibited_interventions(),
            implementation_status=self.implementation_status,
        )

    def map_external_schema(self, raw_schema: dict[str, Any]) -> dict[str, Any]:
        """Optional hook for Phase 2+ external schema ingestion mapping."""
        return {"adapter_id": self.adapter_id, "mapped": False, "source_keys": sorted(raw_schema.keys())}
