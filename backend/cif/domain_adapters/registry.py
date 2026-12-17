"""Registry for dynamically resolving and extending multi-domain adapters."""

from __future__ import annotations

from cif.core.exceptions import DomainAdapterNotFoundError
from cif.domain_adapters.base import DomainAdapter
from cif.domain_adapters.business import BusinessDomainAdapter
from cif.domain_adapters.education import EducationDomainAdapter
from cif.domain_adapters.finance import FinanceDomainAdapter
from cif.domain_adapters.healthcare import HealthcareDomainAdapter
from cif.schemas.common import DomainType


class DomainAdapterRegistry:
    """Thread-safe registry decoupling core CIF logic from domain-specific adapters."""

    def __init__(self) -> None:
        self._adapters: dict[DomainType, DomainAdapter] = {}

    def register(self, adapter: DomainAdapter) -> None:
        """Register or replace an adapter for its DomainType."""
        self._adapters[adapter.domain_type] = adapter

    def get(self, domain_type: DomainType | str) -> DomainAdapter:
        """Look up an adapter by DomainType enum or string value."""
        try:
            key = domain_type if isinstance(domain_type, DomainType) else DomainType(domain_type.lower())
        except ValueError as exc:
            raise DomainAdapterNotFoundError(str(domain_type)) from exc
        adapter = self._adapters.get(key)
        if adapter is None:
            raise DomainAdapterNotFoundError(key.value)
        return adapter

    def list_adapters(self) -> list[DomainAdapter]:
        """Return all registered domain adapters in deterministic order."""
        return list(self._adapters.values())

    def registered_domains(self) -> list[str]:
        """Return string identifiers of all registered domains."""
        return [domain.value for domain in self._adapters]


def create_default_domain_registry() -> DomainAdapterRegistry:
    """Create the default multi-domain registry for healthcare, education, finance, and business."""
    registry = DomainAdapterRegistry()
    registry.register(HealthcareDomainAdapter())
    registry.register(EducationDomainAdapter())
    registry.register(FinanceDomainAdapter())
    registry.register(BusinessDomainAdapter())
    return registry
