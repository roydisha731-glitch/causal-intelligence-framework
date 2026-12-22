"""Registry of supported Phase 5 graphical causal identification criteria."""

from __future__ import annotations

import networkx as nx

from cif.schemas.causal import EstimandType
from cif.schemas.causal_identification import (
    IdentificationMethodDescriptor,
    IdentificationMethodId,
)


class IdentificationAlgorithmRegistry:
    """Extensible registry documenting graphical identification methods, assumptions, and limits."""

    def __init__(self) -> None:
        nx_version = getattr(nx, "__version__", "unknown")
        self._methods: dict[IdentificationMethodId, IdentificationMethodDescriptor] = {
            IdentificationMethodId.BACKDOOR: IdentificationMethodDescriptor(
                method_id=IdentificationMethodId.BACKDOOR,
                display_name="Backdoor Criterion (Covariate Adjustment)",
                criterion_summary=(
                    "Identifies P(Y | do(T=t)) = sum_z P(Y | T=t, Z=z) P(Z=z) when an observed "
                    "adjustment set Z contains no descendants of T and blocks every non-causal "
                    "backdoor path between T and Y."
                ),
                graphical_requirements=[
                    "Fully directed DAG (or explicit verification across admissible CPDAG orientations).",
                    "No variable in adjustment set Z is a descendant of treatment T.",
                    "Z d-separates T and Y in the mutilated graph G_underline_T (outgoing edges from T removed).",
                    "All variables in Z must be observed in the supplied dataset.",
                ],
                statistical_assumptions=[
                    "Causal Sufficiency (no unmeasured confounders between T and Y outside Z).",
                    "Conditional Exchangeability / Ignorability: Y(t) _||_ T | Z.",
                    "Consistency / SUTVA (well-defined intervention with no interference).",
                    "Positivity / Overlap: 0 < P(T=t | Z=z) < 1 for all z with P(Z=z) > 0.",
                    "Supplied causal graph correctly specifies absence of omitted edges and edge directions.",
                ],
                known_limitations=[
                    "Cannot identify causal effects when an unmeasured confounder directly affects both T and Y.",
                    "Conditioning on a collider or descendant of a collider opens spurious bias paths (M-bias).",
                    "Conditioning on a mediator or descendant of T blocks causal pathways or induces post-treatment bias.",
                    "Partially directed CPDAGs with unresolved orientations on T-Y paths cannot be silently forced into a DAG.",
                ],
                supports_cpdag_analysis=True,
                supported_estimands=[EstimandType.ATE, EstimandType.ATT],
                library_name="networkx",
                library_version=nx_version,
            ),
            IdentificationMethodId.FRONTDOOR: IdentificationMethodDescriptor(
                method_id=IdentificationMethodId.FRONTDOOR,
                display_name="Frontdoor Criterion (Mediator-Based Identification)",
                criterion_summary=(
                    "Identifies P(Y | do(T=t)) via an observed mediator set M even under unmeasured "
                    "T-Y confounding when M intercepts all directed paths from T to Y, has no unblocked "
                    "backdoor path from T to M, and all backdoor paths from M to Y are blocked by T."
                ),
                graphical_requirements=[
                    "Fully directed DAG containing at least one observed mediator M between T and Y.",
                    "M intercepts every directed causal path from T to Y.",
                    "No unblocked backdoor path exists from T to M (empty set blocks T-M backdoor paths).",
                    "Treatment T blocks every backdoor path from M to Y.",
                ],
                statistical_assumptions=[
                    "Exhaustive mediation: no direct causal edge T -> Y bypassing M.",
                    "No unmeasured confounding between T and M, and no unmeasured confounding between M and Y.",
                    "Consistency / SUTVA and strict positivity for both P(M | T) and P(T | M).",
                ],
                known_limitations=[
                    "Violated immediately if any direct effect T -> Y exists outside M.",
                    "Rarely satisfied cleanly in complex observational datasets without strong domain knowledge.",
                    "Stage 7 Phase 5 estimators require backdoor adjustment sets; frontdoor structural estimation is not yet wired in Phase 5.",
                ],
                supports_cpdag_analysis=False,
                supported_estimands=[EstimandType.ATE],
                library_name="networkx",
                library_version=nx_version,
            ),
            IdentificationMethodId.INSTRUMENTAL_VARIABLE: IdentificationMethodDescriptor(
                method_id=IdentificationMethodId.INSTRUMENTAL_VARIABLE,
                display_name="Instrumental Variable (IV) Eligibility Assessment",
                criterion_summary=(
                    "Assesses whether candidate instrument Z satisfies graphical relevance, exclusion "
                    "restriction, and exchangeability relative to T and Y under the supplied DAG."
                ),
                graphical_requirements=[
                    "Relevance: Z is d-connected to treatment T (typically Z -> T).",
                    "Exclusion restriction: Z has no directed path to Y except through T (Z _||_ Y in G_underline_T).",
                    "Independence: Z shares no open confounding path with Y (Z _||_ Y when incoming edges to T are cut).",
                ],
                statistical_assumptions=[
                    "Relevance must also hold empirically (non-weak first-stage association; F-statistic check).",
                    "Exclusion restriction (untestable in general): Z affects Y solely through T.",
                    "Exchangeability: no unmeasured common causes of Z and Y.",
                    "Point identification of LATE/ATE requires an additional untestable assumption: Monotonicity (no defiers) or homogeneous treatment effects.",
                ],
                known_limitations=[
                    "Graphical IV eligibility alone does NOT guarantee point identification of population ATE without monotonicity or linearity.",
                    "Weak instruments severely inflate variance and finite-sample bias.",
                    "2SLS/IV effect estimation is not implemented in Stage 7 Phase 5; Stage 6 provides formal IV eligibility auditing.",
                ],
                supports_cpdag_analysis=False,
                supported_estimands=[EstimandType.ATE],
                library_name="networkx",
                library_version=nx_version,
            ),
        }

    def list_methods(self) -> list[IdentificationMethodDescriptor]:
        return list(self._methods.values())

    def get_method(self, method_id: IdentificationMethodId) -> IdentificationMethodDescriptor | None:
        return self._methods.get(method_id)

    def count(self) -> int:
        return len(self._methods)
