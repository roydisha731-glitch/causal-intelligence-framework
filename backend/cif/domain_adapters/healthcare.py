"""Healthcare domain adapter interface implementation."""

from __future__ import annotations

from cif.domain_adapters.base import DomainAdapter
from cif.schemas.common import AssumptionStatus, CausalAssumption, DomainType
from cif.schemas.dataset import DecisionStakes


class HealthcareDomainAdapter(DomainAdapter):
    """Adapter encapsulating clinical governance, ethical constraints, and baseline causal assumptions."""

    @property
    def domain_type(self) -> DomainType:
        return DomainType.HEALTHCARE

    @property
    def adapter_id(self) -> str:
        return "cif.domain_adapters.healthcare"

    @property
    def display_name(self) -> str:
        return "Healthcare & Clinical Decision Science"

    @property
    def description(self) -> str:
        return (
            "Supports observational and interventional clinical decision science, treatment effect heterogeneity, "
            "confounding-by-indication auditing, and safe clinical abstention under high uncertainty."
        )

    @property
    def decision_stakes(self) -> DecisionStakes:
        return DecisionStakes.CRITICAL

    def get_regulatory_context(self) -> list[str]:
        return [
            "HIPAA / De-identification and patient privacy governance",
            "FDA Clinical Decision Support (CDS) transparency guidelines",
            "Institutional Review Board (IRB) compliance for interventional research",
        ]

    def get_domain_constraints(self) -> list[str]:
        return [
            "Mandatory human clinician review before any treatment recommendation.",
            "Explicit accounting for confounding by indication and immortal-time bias.",
            "Strict abstention required under positivity/overlap violations or unmeasured severity confounding.",
        ]

    def get_default_assumptions(self) -> list[CausalAssumption]:
        return [
            CausalAssumption(
                assumption_id="hc-sutva",
                name="SUTVA / Clinical Consistency",
                description="Well-defined clinical intervention versions with no cross-patient interference.",
                status=AssumptionStatus.DECLARED_UNTESTED,
                testable=False,
            ),
            CausalAssumption(
                assumption_id="hc-ignorability",
                name="No Unmeasured Confounding by Indication",
                description="Baseline clinical severity and prescribing factors are sufficiently measured or bounded.",
                status=AssumptionStatus.DECLARED_UNTESTED,
                testable=False,
                verification_method="Rosenbaum sensitivity analysis / E-value bounds (Phase 4)",
            ),
            CausalAssumption(
                assumption_id="hc-positivity",
                name="Clinical Positivity / Common Support",
                description="Every eligible patient stratum has non-zero probability of receiving comparator treatments.",
                status=AssumptionStatus.DECLARED_UNTESTED,
                testable=True,
                verification_method="Propensity score overlap diagnostics (Phase 4)",
            ),
        ]

    def get_prohibited_interventions(self) -> list[str]:
        return ["age", "biological_sex", "race", "ethnicity", "genetic_ancestry"]
