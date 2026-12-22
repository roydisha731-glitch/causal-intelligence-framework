"""Extensible registry and concrete runners for PC and GES causal discovery algorithms (Tasks 1 & 2).

Uses the established `causal-learn` library for both:
- PC Algorithm (constraint-based conditional independence testing, skeleton discovery, orientation)
- GES Algorithm (score-based forward/backward equivalence search)

Every registered algorithm explicitly documents its statistical assumptions, data requirements,
supported variable types, scoring/CI methods, known limitations, and reproducibility settings.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from importlib.metadata import PackageNotFoundError, version as pkg_version
from typing import Any

import numpy as np
from causallearn.graph.GraphNode import GraphNode
from causallearn.search.ConstraintBased.PC import pc
from causallearn.search.ScoreBased.GES import ges
from causallearn.utils.PCUtils.BackgroundKnowledge import BackgroundKnowledge

from cif.core.exceptions import (
    CausalDiscoveryExecutionError,
    CausalDiscoveryValidationError,
)
from cif.schemas.causal_discovery import (
    DiscoveryAlgorithmDescriptor,
    DiscoveryAlgorithmId,
    DiscoveryConfig,
    DomainKnowledgeConstraints,
)


def get_causal_learn_version() -> str:
    try:
        return pkg_version("causal-learn")
    except PackageNotFoundError:
        return "unknown"


@dataclass
class RawDiscoveryOutput:
    """Raw adjacency matrix returned by a discovery algorithm prior to standardized graph assembly."""

    algorithm_id: DiscoveryAlgorithmId
    variables: list[str]
    adjacency_matrix: np.ndarray  # causal-learn GeneralGraph convention (-1 tail, 1 arrow, 2 circle)
    method_label: str
    parameters_used: dict[str, Any]
    algorithm_notes: list[str]


class DiscoveryAlgorithmRunner(ABC):
    """Typed abstract interface every causal discovery algorithm implementation must fulfill."""

    @property
    @abstractmethod
    def algorithm_id(self) -> DiscoveryAlgorithmId:
        """Canonical algorithm identifier."""

    @abstractmethod
    def describe(self) -> DiscoveryAlgorithmDescriptor:
        """Return complete scientific documentation, assumptions, and limitations."""

    @abstractmethod
    def run(
        self,
        data_matrix: np.ndarray,
        variables: list[str],
        config: DiscoveryConfig,
    ) -> RawDiscoveryOutput:
        """Execute structure search and return raw adjacency matrix without forcing arbitrary orientations."""


def _build_pc_background_knowledge(
    variables: list[str],
    domain_knowledge: DomainKnowledgeConstraints,
) -> BackgroundKnowledge | None:
    """Translate user-supplied forbidden, required, and temporal-tier constraints into causal-learn BackgroundKnowledge."""
    has_constraints = bool(
        domain_knowledge.forbidden_edges
        or domain_knowledge.required_edges
        or domain_knowledge.temporal_tiers
    )
    if not has_constraints:
        return None

    # causal-learn PC names internal nodes X1..Xp matching column order unless node_names provided
    nodes = {var: GraphNode(var) for var in variables}
    bk = BackgroundKnowledge()

    for edge in domain_knowledge.forbidden_edges:
        if edge.source in nodes and edge.target in nodes:
            bk.add_forbidden_by_node(nodes[edge.source], nodes[edge.target])

    for edge in domain_knowledge.required_edges:
        if edge.source in nodes and edge.target in nodes:
            bk.add_required_by_node(nodes[edge.source], nodes[edge.target])

    for tier_spec in domain_knowledge.temporal_tiers:
        for var in tier_spec.variables:
            if var in nodes:
                bk.add_node_to_tier(nodes[var], tier_spec.tier)

    return bk


class PCAlgorithmRunner(DiscoveryAlgorithmRunner):
    """Constraint-based PC Algorithm wrapper around `causallearn.search.ConstraintBased.PC.pc`."""

    @property
    def algorithm_id(self) -> DiscoveryAlgorithmId:
        return DiscoveryAlgorithmId.PC

    def describe(self) -> DiscoveryAlgorithmDescriptor:
        return DiscoveryAlgorithmDescriptor(
            algorithm_id=DiscoveryAlgorithmId.PC,
            display_name="PC Algorithm (Constraint-Based)",
            paradigm="constraint_based",
            library_name="causal-learn",
            library_version=get_causal_learn_version(),
            method_details=(
                "Conditional independence testing (fisherz for continuous Gaussian data; "
                "chisq or gsq for discrete integer/binary data), undirected skeleton discovery, "
                "v-structure identification, and Meek orientation rules yielding a CPDAG."
            ),
            statistical_assumptions=[
                "Causal Sufficiency: no unmeasured common causes (latent confounders) among selected variables.",
                "Causal Markov Condition: every variable is conditionally independent of its non-descendants given its parents.",
                "Faithfulness: all observed conditional independencies reflect d-separation in the true DAG.",
                "Parametric CI test assumptions (e.g., linear-Gaussian distribution for Fisher's Z; adequate cell counts for Chi-square/G-square).",
                "No selection bias and i.i.d. observations.",
            ],
            data_requirements=[
                "Complete numeric observations (no NaNs or +/-inf); missingness must be handled explicitly prior to execution.",
                "At least 2 non-constant variables; recommended sample size n >= max(50, 10 * p).",
                "fisherz requires continuous numeric features; chisq/gsq require discrete integer-valued features.",
            ],
            supported_variable_types=[
                "continuous (fisherz)",
                "binary / discrete integer (chisq, gsq)",
            ],
            known_limitations=[
                "Outputs a Markov Equivalence Class (CPDAG); undirected edges reflect fundamentally unidentifiable orientations from observational data alone.",
                "Sensitive to sample size, significance threshold alpha, and non-linear/non-Gaussian relationships under Fisher's Z.",
                "Violations of causal sufficiency (latent confounding) can induce spurious directed or bidirected edges.",
                "Cannot prove causal direction without interventional evidence or verified domain knowledge.",
            ],
            reproducibility_notes=(
                "Deterministic for a fixed dataset, variable ordering, alpha, CI test, and stable=True; "
                "bootstrap stability resamples use explicit random_seed."
            ),
            default_parameters={
                "alpha": 0.05,
                "independence_test": "fisherz",
                "stable": True,
                "uc_rule": 0,
                "uc_priority": 2,
            },
        )

    def run(
        self,
        data_matrix: np.ndarray,
        variables: list[str],
        config: DiscoveryConfig,
    ) -> RawDiscoveryOutput:
        bk = _build_pc_background_knowledge(variables, config.domain_knowledge)
        indep_test = config.independence_test.value
        try:
            cg = pc(
                data_matrix,
                alpha=config.alpha,
                indep_test=indep_test,
                stable=True,
                uc_rule=0,
                uc_priority=2,
                background_knowledge=bk,
                show_progress=False,
                node_names=variables,
            )
            adj = np.array(cg.G.graph, dtype=int)
        except Exception as exc:
            raise CausalDiscoveryExecutionError(
                f"PC algorithm execution failed with indep_test='{indep_test}': {exc}",
                details={
                    "algorithm": "pc",
                    "independence_test": indep_test,
                    "alpha": config.alpha,
                },
            ) from exc

        notes = [
            f"Executed causal-learn PC (stable=True, indep_test='{indep_test}', alpha={config.alpha}).",
            "Output represents a Markov Equivalence Class (CPDAG); undirected edges remain intentionally unoriented.",
        ]
        if bk is not None:
            notes.append("User-supplied BackgroundKnowledge constraints were provided to PC orientation.")

        return RawDiscoveryOutput(
            algorithm_id=DiscoveryAlgorithmId.PC,
            variables=list(variables),
            adjacency_matrix=adj,
            method_label=f"pc ({indep_test}, alpha={config.alpha})",
            parameters_used={
                "alpha": config.alpha,
                "independence_test": indep_test,
                "stable": True,
                "uc_rule": 0,
                "uc_priority": 2,
            },
            algorithm_notes=notes,
        )


class GESAlgorithmRunner(DiscoveryAlgorithmRunner):
    """Score-based Greedy Equivalence Search wrapper around `causallearn.search.ScoreBased.GES.ges`."""

    @property
    def algorithm_id(self) -> DiscoveryAlgorithmId:
        return DiscoveryAlgorithmId.GES

    def describe(self) -> DiscoveryAlgorithmDescriptor:
        return DiscoveryAlgorithmDescriptor(
            algorithm_id=DiscoveryAlgorithmId.GES,
            display_name="GES Algorithm (Score-Based)",
            paradigm="score_based",
            library_name="causal-learn",
            library_version=get_causal_learn_version(),
            method_details=(
                "Two-phase Greedy Equivalence Search (forward edge addition followed by backward "
                "edge deletion) optimizing a decomposable score (BIC for continuous Gaussian data, "
                "BDeu for discrete integer data) over Markov Equivalence Classes (CPDAGs)."
            ),
            statistical_assumptions=[
                "Causal Sufficiency: no unmeasured confounders among observed variables.",
                "Causal Markov Condition and Faithfulness (asymptotic consistency of BIC/BDeu).",
                "Linear-Gaussian structural equations under local_score_BIC / local_score_BIC_from_cov; multinomial discrete data under local_score_BDeu.",
                "No selection bias and i.i.d. observations.",
            ],
            data_requirements=[
                "Complete numeric observations (no NaNs or +/-inf); missingness must be handled explicitly.",
                "At least 2 non-constant variables; recommended sample size n >= max(50, 10 * p).",
                "local_score_BIC / local_score_BIC_from_cov require continuous numeric features; local_score_BDeu requires discrete integer features.",
            ],
            supported_variable_types=[
                "continuous (local_score_BIC, local_score_BIC_from_cov)",
                "binary / discrete integer (local_score_BDeu)",
            ],
            known_limitations=[
                "Greedy search over CPDAGs may reach local optima on finite or misspecified samples.",
                "causal-learn GES does not natively accept BackgroundKnowledge during search; forbidden/temporal constraints are audited and enforced transparently during candidate graph assembly, and user required edges are tagged separately as user_domain_knowledge.",
                "Outputs a Markov Equivalence Class (CPDAG), not a proven causal DAG.",
            ],
            reproducibility_notes=(
                "Deterministic for a fixed dataset, variable order, score_function, and max_parents; "
                "bootstrap stability resamples use explicit random_seed."
            ),
            default_parameters={
                "score_function": "local_score_BIC",
                "max_parents": None,
            },
        )

    def run(
        self,
        data_matrix: np.ndarray,
        variables: list[str],
        config: DiscoveryConfig,
    ) -> RawDiscoveryOutput:
        score_func = config.score_function.value
        try:
            record = ges(
                data_matrix,
                score_func=score_func,
                maxP=config.max_parents,
                node_names=variables,
            )
            adj = np.array(record["G"].graph, dtype=int)
        except Exception as exc:
            raise CausalDiscoveryExecutionError(
                f"GES algorithm execution failed with score_func='{score_func}': {exc}",
                details={
                    "algorithm": "ges",
                    "score_function": score_func,
                    "max_parents": config.max_parents,
                },
            ) from exc

        notes = [
            f"Executed causal-learn GES (score_func='{score_func}', maxP={config.max_parents}).",
            "Output represents a score-optimal Markov Equivalence Class (CPDAG).",
        ]
        if (
            config.domain_knowledge.forbidden_edges
            or config.domain_knowledge.required_edges
            or config.domain_knowledge.temporal_tiers
        ):
            notes.append(
                "Domain knowledge constraints were applied transparently during candidate graph assembly "
                "with user-specified edges distinguished from GES empirical candidates."
            )

        return RawDiscoveryOutput(
            algorithm_id=DiscoveryAlgorithmId.GES,
            variables=list(variables),
            adjacency_matrix=adj,
            method_label=f"ges ({score_func})",
            parameters_used={
                "score_function": score_func,
                "max_parents": config.max_parents,
            },
            algorithm_notes=notes,
        )


class CausalDiscoveryAlgorithmRegistry:
    """Extensible registry mapping DiscoveryAlgorithmId -> DiscoveryAlgorithmRunner."""

    def __init__(self) -> None:
        self._runners: dict[DiscoveryAlgorithmId, DiscoveryAlgorithmRunner] = {}

    def register(self, runner: DiscoveryAlgorithmRunner) -> None:
        self._runners[runner.algorithm_id] = runner

    def get(self, algorithm_id: DiscoveryAlgorithmId) -> DiscoveryAlgorithmRunner:
        runner = self._runners.get(algorithm_id)
        if runner is None:
            raise CausalDiscoveryValidationError(
                f"Causal discovery algorithm '{algorithm_id.value}' is not registered."
            )
        return runner

    def list_algorithms(self) -> list[DiscoveryAlgorithmDescriptor]:
        return [runner.describe() for runner in self._runners.values()]


def create_default_discovery_algorithm_registry() -> CausalDiscoveryAlgorithmRegistry:
    registry = CausalDiscoveryAlgorithmRegistry()
    registry.register(PCAlgorithmRunner())
    registry.register(GESAlgorithmRunner())
    return registry
