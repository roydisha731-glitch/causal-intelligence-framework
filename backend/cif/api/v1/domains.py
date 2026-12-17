"""Multi-domain adapter endpoints."""

from __future__ import annotations

from fastapi import APIRouter, Depends

from cif.api.v1.deps import get_registry
from cif.core.registry import CIFRegistry
from cif.schemas.pipeline import DomainAdapterSummary

router = APIRouter(prefix="/domains", tags=["Domain Adapters"])


@router.get(
    "",
    response_model=list[DomainAdapterSummary],
    summary="List all registered domain adapters (healthcare, education, finance, business)",
)
def list_domains(registry: CIFRegistry = Depends(get_registry)) -> list[DomainAdapterSummary]:
    return [adapter.to_summary() for adapter in registry.domains.list_adapters()]


@router.get(
    "/{domain_type}",
    response_model=DomainAdapterSummary,
    summary="Retrieve metadata, regulatory context, and default assumptions for one domain adapter",
)
def get_domain(
    domain_type: str,
    registry: CIFRegistry = Depends(get_registry),
) -> DomainAdapterSummary:
    adapter = registry.domains.get(domain_type)
    return adapter.to_summary()
