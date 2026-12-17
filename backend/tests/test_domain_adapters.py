"""Tests for the multi-domain adapter interface, built-in adapters, and extensibility."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from cif.core.exceptions import DomainAdapterNotFoundError
from cif.domain_adapters import (
    DomainAdapter,
    DomainAdapterRegistry,
    create_default_domain_registry,
)
from cif.schemas import (
    AssumptionStatus,
    CausalAssumption,
    DatasetMetadata,
    DecisionStakes,
    DomainType,
    FeatureDataType,
    FeatureMetadata,
    FeatureRole,
    ProvenanceRecord,
)


def test_default_registry_contains_all_four_target_domains() -> None:
    registry = create_default_domain_registry()
    domains = set(registry.registered_domains())
    assert domains == {"healthcare", "education", "finance", "business"}

    for domain_name in domains:
        adapter = registry.get(domain_name)
        assert isinstance(adapter, DomainAdapter)
        summary = adapter.to_summary()
        assert len(summary.regulatory_context) >= 1
        assert len(summary.default_assumptions) >= 1
        assert len(summary.prohibited_interventions) >= 1


def test_domain_adapter_flags_prohibited_intervention_variables() -> None:
    registry = create_default_domain_registry()
    hc_adapter = registry.get(DomainType.HEALTHCARE)

    dataset = DatasetMetadata(
        dataset_id="ds-prohibited-01",
        name="Invalid Treatment Audit",
        domain=hc_adapter.get_domain_identification(),
        source_uri="data/raw/clinical_schema.json",
        features=[
            FeatureMetadata(name="age", data_type=FeatureDataType.CONTINUOUS, role=FeatureRole.TREATMENT),
            FeatureMetadata(name="outcome_score", data_type=FeatureDataType.CONTINUOUS, role=FeatureRole.OUTCOME),
        ],
        provenance=ProvenanceRecord(source_id="domain-adapter-test"),
    )
    issues = hc_adapter.validate_dataset_metadata(dataset)
    assert len(issues) == 1
    assert "prohibited intervention" in issues[0].lower()


def test_domain_registry_extensibility_without_modifying_core() -> None:
    class GeneralResearchDomainAdapter(DomainAdapter):
        @property
        def domain_type(self) -> DomainType:
            return DomainType.GENERAL

        @property
        def adapter_id(self) -> str:
            return "cif.domain_adapters.general_custom"

        @property
        def display_name(self) -> str:
            return "General Scientific Benchmark"

        @property
        def description(self) -> str:
            return "Domain-neutral adapter for cross-domain synthetic benchmarks."

        @property
        def decision_stakes(self) -> DecisionStakes:
            return DecisionStakes.LOW

        def get_regulatory_context(self) -> list[str]:
            return ["Open scientific reproducibility standards"]

        def get_domain_constraints(self) -> list[str]:
            return ["Preserve random seeds and explicit assumption manifests."]

        def get_default_assumptions(self) -> list[CausalAssumption]:
            return [
                CausalAssumption(
                    assumption_id="gen-1",
                    name="Explicit DGP Specification",
                    description="Benchmark assumptions are documented explicitly.",
                    status=AssumptionStatus.DECLARED_UNTESTED,
                )
            ]

        def get_prohibited_interventions(self) -> list[str]:
            return ["immutable_id"]

    registry = DomainAdapterRegistry()
    registry.register(GeneralResearchDomainAdapter())
    resolved = registry.get(DomainType.GENERAL)
    assert resolved.adapter_id == "cif.domain_adapters.general_custom"

    with pytest.raises(DomainAdapterNotFoundError):
        registry.get("unknown_domain")


def test_domains_api_endpoints(client: TestClient) -> None:
    list_resp = client.get("/api/v1/domains")
    assert list_resp.status_code == 200
    items = list_resp.json()
    assert len(items) == 4
    assert {item["domain_type"] for item in items} == {"healthcare", "education", "finance", "business"}

    finance_resp = client.get("/api/v1/domains/finance")
    assert finance_resp.status_code == 200
    assert finance_resp.json()["adapter_id"] == "cif.domain_adapters.finance"
