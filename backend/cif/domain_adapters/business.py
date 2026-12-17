"""Business operations domain adapter interface implementation."""

from __future__ import annotations

from cif.domain_adapters.base import DomainAdapter
from cif.schemas.common import AssumptionStatus, CausalAssumption, DomainType
from cif.schemas.dataset import DecisionStakes


class BusinessDomainAdapter(DomainAdapter):
    """Adapter encapsulating operational interventions, pricing/retention uplift, and experimentation governance."""

    @property
    def domain_type(self) -> DomainType:
        return DomainType.BUSINESS

    @property
    def adapter_id(self) -> str:
        return "cif.domain_adapters.business"

    @property
    def display_name(self) -> str:
        return "Business Operations & Strategic Interventions"

    @property
    def description(self) -> str:
        return (
            "Supports causal uplift modeling, pricing and retention interventions, supply-chain policy decisions, "
            "and observational-plus-experimental causal evaluation across enterprise operations."
        )

    @property
    def decision_stakes(self) -> DecisionStakes:
        return DecisionStakes.MODERATE

    def get_regulatory_context(self) -> list[str]:
        return [
            "GDPR / CCPA data minimization and consent governance",
            "Enterprise experimentation and decision auditability standards",
        ]

    def get_domain_constraints(self) -> list[str]:
        return [
            "Prevent conflating churn-prediction risk scores with causal retention uplift.",
            "Account for seasonality, budget cannibalization, and marketplace network effects.",
            "Validate observational uplift estimates against randomized holdouts where feasible.",
        ]

    def get_default_assumptions(self) -> list[CausalAssumption]:
        return [
            CausalAssumption(
                assumption_id="biz-sutva",
                name="No Marketplace Interference / Cannibalization",
                description="Unit-level interventions do not distort comparator unit outcomes through shared capacity.",
                status=AssumptionStatus.DECLARED_UNTESTED,
                testable=False,
            ),
            CausalAssumption(
                assumption_id="biz-targeting",
                name="Historical Targeting Policy Observability",
                description="Prior marketing, pricing, or operational targeting rules are logged as covariates.",
                status=AssumptionStatus.DECLARED_UNTESTED,
                testable=True,
                verification_method="Propensity balance & placebo intervention refutation (Phase 4)",
            ),
        ]

    def get_prohibited_interventions(self) -> list[str]:
        return ["protected_demographic_group", "customer_age_group", "geographic_redline_proxy"]
