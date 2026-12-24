"""API v1 router aggregation."""

from fastapi import APIRouter

from cif.api.v1 import (
    abstention,
    admin,
    auth,
    causal_discovery,
    causal_estimation,
    causal_identification,
    contracts,
    counterfactual,
    datasets,
    decisions,
    domains,
    evidence,
    experiments,
    explainability,
    health,
    monitoring,
    pipeline,
    predictive,
    public,
    recommendations,
    reliability,
    workspace,
)

api_v1_router = APIRouter(prefix="/api/v1")
api_v1_router.include_router(health.router)
api_v1_router.include_router(auth.router)
api_v1_router.include_router(admin.router)
api_v1_router.include_router(public.router)
api_v1_router.include_router(workspace.router)
api_v1_router.include_router(pipeline.router)
api_v1_router.include_router(domains.router)
api_v1_router.include_router(datasets.router)
api_v1_router.include_router(predictive.router)
api_v1_router.include_router(causal_discovery.router)
api_v1_router.include_router(causal_identification.router)
api_v1_router.include_router(causal_estimation.router)
api_v1_router.include_router(counterfactual.router)
api_v1_router.include_router(explainability.router)
api_v1_router.include_router(reliability.router)
api_v1_router.include_router(evidence.router)
api_v1_router.include_router(decisions.router)
api_v1_router.include_router(abstention.router)
api_v1_router.include_router(recommendations.router)
api_v1_router.include_router(monitoring.router)
api_v1_router.include_router(experiments.router)
api_v1_router.include_router(contracts.router)

__all__ = ["api_v1_router"]
