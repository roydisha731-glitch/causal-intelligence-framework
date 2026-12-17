"""Education domain adapter interface implementation."""

from __future__ import annotations

from cif.domain_adapters.base import DomainAdapter
from cif.schemas.common import AssumptionStatus, CausalAssumption, DomainType
from cif.schemas.dataset import DecisionStakes


class EducationDomainAdapter(DomainAdapter):
    """Adapter encapsulating educational equity, hierarchical clustering, and policy evaluation constraints."""

    @property
    def domain_type(self) -> DomainType:
        return DomainType.EDUCATION

    @property
    def adapter_id(self) -> str:
        return "cif.domain_adapters.education"

    @property
    def display_name(self) -> str:
        return "Education & Learning Interventions"

    @property
    def description(self) -> str:
        return (
            "Supports causal evaluation of pedagogical interventions, tutoring programs, early-warning retention "
            "policies, and equitable resource allocation across classrooms and institutions."
        )

    @property
    def decision_stakes(self) -> DecisionStakes:
        return DecisionStakes.HIGH

    def get_regulatory_context(self) -> list[str]:
        return [
            "FERPA student educational record privacy protections",
            "Educational equity and algorithmic non-discrimination governance",
        ]

    def get_domain_constraints(self) -> list[str]:
        return [
            "Account for classroom/school-level clustering and peer spillover (partial interference).",
            "Distinguish predictive dropout risk scores from causal intervention effectiveness.",
            "Audit heterogeneous effects across equity-sensitive student subgroups.",
        ]

    def get_default_assumptions(self) -> list[CausalAssumption]:
        return [
            CausalAssumption(
                assumption_id="edu-interference",
                name="Cluster-Level Interference Specification",
                description="Peer spillover within classrooms or cohorts is explicitly modeled or bounded.",
                status=AssumptionStatus.DECLARED_UNTESTED,
                testable=False,
            ),
            CausalAssumption(
                assumption_id="edu-selection",
                name="Selection-on-Observables / Program Uptake",
                description="Student self-selection and advisor assignment mechanisms are captured in baseline covariates.",
                status=AssumptionStatus.DECLARED_UNTESTED,
                testable=False,
                verification_method="Negative-control outcome and placebo refutation (Phase 4)",
            ),
        ]

    def get_prohibited_interventions(self) -> list[str]:
        return ["student_race", "gender", "socioeconomic_background", "disability_status", "first_language"]
