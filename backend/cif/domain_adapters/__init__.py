"""Multi-domain adapter layer for CIF."""

from cif.domain_adapters.base import DomainAdapter
from cif.domain_adapters.business import BusinessDomainAdapter
from cif.domain_adapters.education import EducationDomainAdapter
from cif.domain_adapters.finance import FinanceDomainAdapter
from cif.domain_adapters.healthcare import HealthcareDomainAdapter
from cif.domain_adapters.registry import DomainAdapterRegistry, create_default_domain_registry

__all__ = [
    "BusinessDomainAdapter",
    "DomainAdapter",
    "DomainAdapterRegistry",
    "EducationDomainAdapter",
    "FinanceDomainAdapter",
    "HealthcareDomainAdapter",
    "create_default_domain_registry",
]
