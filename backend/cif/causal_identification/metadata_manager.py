"""Identification Metadata, Assumptions & Provenance Manager (Stage 6)."""

from __future__ import annotations

import hashlib
import importlib.metadata
import json

from cif.schemas.causal_discovery import CandidateCausalGraph, GraphStructureType
from cif.schemas.causal_identification import (
    CausalQuery,
    IdentificationMethodId,
    StudyDesignType,
)
from cif.schemas.common import AssumptionStatus, CausalAssumption


class IdentificationMetadataManager:
    """Builds standardized assumptions, library provenance, and scientific integrity metadata."""

    @staticmethod
    def get_library_versions() -> dict[str, str]:
        versions: dict[str, str] = {}
        for pkg in ("networkx", "pandas", "numpy", "scipy", "pydantic"):
            try:
                versions[pkg] = importlib.metadata.version(pkg)
            except importlib.metadata.PackageNotFoundError:
                versions[pkg] = "not_installed"
        return versions

    @staticmethod
    def compute_config_hash(query: CausalQuery, graph: CandidateCausalGraph) -> str:
        payload = {
            "query": query.model_dump(mode="json", exclude={"inline_graph"}),
            "graph_id": graph.graph_id,
            "graph_structure_type": graph.structure_type.value,
            "nodes": sorted(n.node_id for n in graph.nodes),
            "edges": sorted(
                f"{e.source}|{e.edge_type.value}|{e.target}|{e.origin.value}"
                for e in graph.edges
            ),
        }
        serialized = json.dumps(payload, sort_keys=True)
        return hashlib.sha256(serialized.encode("utf-8")).hexdigest()

    @staticmethod
    def build_assumptions(
        query: CausalQuery,
        graph: CandidateCausalGraph,
        recommended_adjustment_set: list[str] | None,
    ) -> list[CausalAssumption]:
        assumptions: list[CausalAssumption] = [
            CausalAssumption(
                assumption_id="id-graph-validity",
                name="Structural Graph Specification",
                description=(
                    f"Assumes candidate graph '{graph.graph_id}' ({graph.structure_type.value}) "
                    "accurately encodes causal directionality and omitted edges. A discovered graph "
                    "is NOT automatically a validated causal model."
                ),
                status=AssumptionStatus.DECLARED_UNTESTED,
                testable=False,
            ),
            CausalAssumption(
                assumption_id="id-sutva-consistency",
                name="Consistency & SUTVA (No Interference)",
                description=(
                    f"Well-defined intervention on '{query.treatment}' with no hidden treatment versions "
                    "and no cross-unit interference."
                ),
                status=AssumptionStatus.DECLARED_UNTESTED,
                testable=False,
            ),
            CausalAssumption(
                assumption_id="id-positivity",
                name="Positivity / Common Support",
                description=(
                    f"Every covariate stratum in the adjustment set has positive probability of receiving "
                    f"both treated and control levels of '{query.treatment}'."
                ),
                status=AssumptionStatus.DECLARED_UNTESTED,
                testable=True,
            ),
        ]

        if query.method == IdentificationMethodId.BACKDOOR:
            adj_str = ", ".join(recommended_adjustment_set) if recommended_adjustment_set else "empty set"
            assumptions.append(
                CausalAssumption(
                    assumption_id="id-backdoor-exchangeability",
                    name="Conditional Exchangeability (No Unmeasured Confounding)",
                    description=(
                        f"Assumes potential outcomes of '{query.outcome}' are independent of '{query.treatment}' "
                        f"conditional on [{adj_str}] (Causal Sufficiency relative to backdoor paths)."
                    ),
                    status=AssumptionStatus.DECLARED_UNTESTED,
                    testable=False,
                )
            )
        elif query.method == IdentificationMethodId.FRONTDOOR:
            assumptions.append(
                CausalAssumption(
                    assumption_id="id-frontdoor-mediation",
                    name="Exhaustive Mediation & Unconfounded Frontdoor Stages",
                    description=(
                        f"Assumes no direct effect '{query.treatment} -> {query.outcome}' outside the mediator set, "
                        "no unmeasured T-M confounding, and no unmeasured M-Y confounding."
                    ),
                    status=AssumptionStatus.DECLARED_UNTESTED,
                    testable=False,
                )
            )
        elif query.method == IdentificationMethodId.INSTRUMENTAL_VARIABLE:
            assumptions.append(
                CausalAssumption(
                    assumption_id="id-iv-exclusion-monotonicity",
                    name="IV Exclusion Restriction, Independence & Monotonicity",
                    description=(
                        "Assumes candidate instrument affects outcome solely through treatment, shares no "
                        "unmeasured confounders with outcome, and satisfies monotonicity (LATE) or homogeneity (ATE)."
                    ),
                    status=AssumptionStatus.DECLARED_UNTESTED,
                    testable=False,
                )
            )

        if query.study_design == StudyDesignType.OBSERVATIONAL:
            assumptions.append(
                CausalAssumption(
                    assumption_id="id-selection-bias",
                    name="Absence of Unmodeled Selection Bias",
                    description=(
                        "Observational sampling may introduce selection bias or collider conditioning not "
                        "represented in the candidate graph."
                    ),
                    status=AssumptionStatus.DECLARED_UNTESTED,
                    testable=False,
                )
            )

        return assumptions

    @staticmethod
    def build_epistemic_disclaimer(
        graph: CandidateCausalGraph,
        query: CausalQuery,
        is_identifiable: bool,
    ) -> str:
        design_label = (
            "observational"
            if query.study_design == StudyDesignType.OBSERVATIONAL
            else query.study_design.value
        )
        graph_state = (
            "fully directed candidate DAG"
            if graph.structure_type == GraphStructureType.DAG
            else f"partially directed / non-DAG candidate structure ({graph.structure_type.value})"
        )
        if is_identifiable:
            return (
                f"Identification holds ONLY conditionally under the supplied {graph_state} "
                f"('{graph.graph_id}', not a proven SCM) and untestable {design_label} assumptions "
                "(consistency, positivity, conditional exchangeability / causal sufficiency). "
                "Statistical identification does not prove that the underlying graph is true."
            )
        return (
            f"Causal effect of '{query.treatment}' on '{query.outcome}' is NOT established as identifiable "
            f"under '{graph.graph_id}' ({graph.structure_type.value}) using method '{query.method.value}'. "
            "Downstream causal effect estimation must refuse to produce an estimate for this result."
        )
