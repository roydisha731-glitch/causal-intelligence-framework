"""Finance domain adapter interface implementation."""

from __future__ import annotations

from cif.domain_adapters.base import DomainAdapter
from cif.schemas.common import AssumptionStatus, CausalAssumption, DomainType
from cif.schemas.dataset import DecisionStakes


class FinanceDomainAdapter(DomainAdapter):
    """Adapter encapsulating model risk management, fair lending, and counterfactual recourse requirements."""

    @property
    def domain_type(self) -> DomainType:
        return DomainType.FINANCE

    @property
    def adapter_id(self) -> str:
        return "cif.domain_adapters.finance"

    @property
    def display_name(self) -> str:
        return "Finance & Credit / Policy Risk"

    @property
    def description(self) -> str:
        return (
            "Supports causal credit policy evaluation, interest-rate and restructuring intervention analysis, "
            "regime-shift reliability auditing, and actionable counterfactual recourse under regulatory oversight."
        )

    @property
    def decision_stakes(self) -> DecisionStakes:
        return DecisionStakes.HIGH

    def get_regulatory_context(self) -> list[str]:
        return [
            "Federal Reserve SR 11-7 Model Risk Management",
            "Equal Credit Opportunity Act (ECOA) / Fair Lending compliance",
            "Explainable adverse action notice & counterfactual recourse standards",
        ]

    def get_domain_constraints(self) -> list[str]:
        return [
            "Separate associational default probability from causal impact of credit terms or restructuring.",
            "Monitor macroeconomic regime shifts and covariate drift continuously.",
            "Enforce fair-lending prohibitions on protected attributes and proxy variables.",
        ]

    def get_default_assumptions(self) -> list[CausalAssumption]:
        return [
            CausalAssumption(
                assumption_id="fin-stationarity",
                name="Macroeconomic Regime Stability",
                description="Structural mechanisms remain stable across estimation and deployment horizons, or drift triggers abstention.",
                status=AssumptionStatus.DECLARED_UNTESTED,
                testable=True,
                verification_method="Temporal out-of-time stability & drift monitoring (Phase 5)",
            ),
            CausalAssumption(
                assumption_id="fin-selection",
                name="Underwriting Selection Transparency",
                description="Historical approval policies are documented to address sample selection / reject inference.",
                status=AssumptionStatus.DECLARED_UNTESTED,
                testable=False,
            ),
        ]

    def get_prohibited_interventions(self) -> list[str]:
        return ["race", "gender", "marital_status", "religion", "national_origin", "age"]
