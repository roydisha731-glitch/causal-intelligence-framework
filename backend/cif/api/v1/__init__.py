"""API v1 router aggregation."""

from fastapi import APIRouter

from cif.api.v1 import contracts, datasets, domains, experiments, health, pipeline

api_v1_router = APIRouter(prefix="/api/v1")
api_v1_router.include_router(health.router)
api_v1_router.include_router(pipeline.router)
api_v1_router.include_router(domains.router)
api_v1_router.include_router(datasets.router)
api_v1_router.include_router(experiments.router)
api_v1_router.include_router(contracts.router)

__all__ = ["api_v1_router"]
