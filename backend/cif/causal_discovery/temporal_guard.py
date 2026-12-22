"""Shared temporal-ordering and impossible causal-direction safeguards for Stages 6, 7, and 8.

Audits candidate causal graphs and causal queries without silently reversing, orienting,
or deleting edges. Contradictory graphs are explicitly rejected with actionable guidance
to supply temporal_tiers and forbidden_edges in Stage 4 Causal Discovery.
"""

from __future__ import annotations

import networkx as nx

from cif.domain_adapters import DomainAdapterRegistry
from cif.schemas.causal_discovery import CandidateCausalGraph, StandardEdgeType
from cif.schemas.dataset import DatasetMetadata, FeatureRole

_BASELINE_PREFIXES = ("baseline_", "pre_", "initial_", "prior_", "birth_")
_TREATMENT_TOKENS = ("treatment", "intervention", "exposure", "medication", "therapy")
_POST_PROCESS_TOKENS = ("adherence", "compliance", "followup", "follow_up", "post_")
_POST_OUTCOME_TOKENS = (
    "readmission",
    "recovery",
    "outcome",
    "mortality",
    "death",
    "discharge",
    "relapse",
)


def _is_baseline_named(name: str) -> bool:
    return name.lower().startswith(_BASELINE_PREFIXES)


def _is_treatment_named(name: str) -> bool:
    low = name.lower()
    return any(tok in low for tok in _TREATMENT_TOKENS)


def _is_post_process_named(name: str) -> bool:
    low = name.lower()
    return any(tok in low for tok in _POST_PROCESS_TOKENS)


def _is_post_outcome_named(name: str) -> bool:
    low = name.lower()
    return any(tok in low for tok in _POST_OUTCOME_TOKENS)


def get_prohibited_immutable_variables(
    dataset_meta: DatasetMetadata,
    domain_registry: DomainAdapterRegistry | None,
) -> set[str]:
    if domain_registry is None:
        return set()
    try:
        adapter = domain_registry.get(dataset_meta.domain.domain_type)
        return {p.lower() for p in adapter.get_prohibited_interventions()}
    except Exception:
        return set()


def audit_graph_temporal_contradictions(
    graph: CandidateCausalGraph,
    dataset_meta: DatasetMetadata,
    *,
    domain_registry: DomainAdapterRegistry | None = None,
) -> list[str]:
    """Return a list of impossible causal directions / temporal contradictions in `graph`."""
    contradictions: list[str] = []
    node_by_id = {n.node_id: n for n in graph.nodes}
    feature_role_map = {f.name: f.role for f in dataset_meta.features}
    prohibited_immutable = get_prohibited_immutable_variables(dataset_meta, domain_registry)

    for edge in graph.edges:
        if edge.edge_type != StandardEdgeType.DIRECTED:
            continue
        src, tgt = edge.source, edge.target
        src_node = node_by_id.get(src)
        tgt_node = node_by_id.get(tgt)

        # 1. Explicit temporal_tier violation
        if (
            src_node is not None
            and tgt_node is not None
            and src_node.temporal_tier is not None
            and tgt_node.temporal_tier is not None
            and src_node.temporal_tier > tgt_node.temporal_tier
        ):
            contradictions.append(
                f"Directed edge '{src} -> {tgt}' violates declared temporal tiers "
                f"(tier {src_node.temporal_tier} -> tier {tgt_node.temporal_tier})."
            )

        # 2. Immutable / protected baseline attribute modeled as a causal effect
        if tgt.lower() in prohibited_immutable and src.lower() not in prohibited_immutable:
            contradictions.append(
                f"Directed edge '{src} -> {tgt}' models immutable baseline attribute '{tgt}' "
                f"as a causal effect of '{src}', which is domain-contradictory."
            )

        # 3. Declared FeatureRole causal reversals
        src_role = (
            src_node.variable_role
            if (src_node is not None and src_node.variable_role != FeatureRole.UNASSIGNED)
            else feature_role_map.get(src, FeatureRole.UNASSIGNED)
        )
        tgt_role = (
            tgt_node.variable_role
            if (tgt_node is not None and tgt_node.variable_role != FeatureRole.UNASSIGNED)
            else feature_role_map.get(tgt, FeatureRole.UNASSIGNED)
        )
        if src_role == FeatureRole.OUTCOME and tgt_role in (
            FeatureRole.TREATMENT,
            FeatureRole.CONFOUNDER,
            FeatureRole.INSTRUMENT,
            FeatureRole.MEDIATOR,
        ):
            contradictions.append(
                f"Directed edge '{src} -> {tgt}' reverses declared causal roles "
                f"({src_role.value} -> {tgt_role.value})."
            )
        if src_role == FeatureRole.MEDIATOR and tgt_role in (
            FeatureRole.TREATMENT,
            FeatureRole.CONFOUNDER,
        ):
            contradictions.append(
                f"Directed edge '{src} -> {tgt}' reverses declared causal roles "
                f"({src_role.value} -> {tgt_role.value})."
            )

        # 4. Baseline covariate receiving edge from treatment, post-treatment process, or outcome
        if _is_baseline_named(tgt) and (
            _is_treatment_named(src) or _is_post_process_named(src) or _is_post_outcome_named(src)
        ):
            contradictions.append(
                f"Directed edge '{src} -> {tgt}' points from a treatment/post-treatment/outcome variable "
                f"into baseline covariate '{tgt}' (temporal contradiction)."
            )

        # 5. Post-treatment process or outcome pointing back into treatment assignment
        if _is_treatment_named(tgt) and (
            _is_post_process_named(src) or _is_post_outcome_named(src)
        ):
            contradictions.append(
                f"Directed edge '{src} -> {tgt}' points from post-treatment/outcome variable '{src}' "
                f"into treatment variable '{tgt}' (temporal contradiction)."
            )

    return contradictions


def audit_query_temporal_plausibility(
    treatment: str,
    outcome: str,
    graph: CandidateCausalGraph,
    dataset_meta: DatasetMetadata,
    *,
    domain_registry: DomainAdapterRegistry | None = None,
) -> list[str]:
    """Audit whether the queried treatment -> outcome pair violates immutable or temporal ordering rules."""
    errors: list[str] = []
    node_by_id = {n.node_id: n for n in graph.nodes}
    prohibited_immutable = get_prohibited_immutable_variables(dataset_meta, domain_registry)

    if treatment.lower() in prohibited_immutable:
        errors.append(
            f"Treatment variable '{treatment}' is an immutable/prohibited intervention attribute in domain "
            f"'{dataset_meta.domain.domain_type.value}' and cannot be used as a manipulable causal treatment."
        )

    if outcome.lower() in prohibited_immutable:
        errors.append(
            f"Outcome variable '{outcome}' is an immutable baseline attribute in domain "
            f"'{dataset_meta.domain.domain_type.value}' and cannot be a causal effect of '{treatment}'."
        )

    t_node = node_by_id.get(treatment)
    y_node = node_by_id.get(outcome)
    if (
        t_node is not None
        and y_node is not None
        and t_node.temporal_tier is not None
        and y_node.temporal_tier is not None
        and t_node.temporal_tier > y_node.temporal_tier
    ):
        errors.append(
            f"Causal query '{treatment} -> {outcome}' violates declared temporal tiers "
            f"(treatment tier {t_node.temporal_tier} > outcome tier {y_node.temporal_tier})."
        )

    if _is_baseline_named(outcome) and (
        _is_treatment_named(treatment)
        or _is_post_process_named(treatment)
        or _is_post_outcome_named(treatment)
    ):
        errors.append(
            f"Causal query '{treatment} -> {outcome}' asks for the effect of a treatment/post-treatment "
            f"variable on baseline covariate '{outcome}' (temporal contradiction)."
        )

    return errors


def audit_adjustment_set_validity(
    treatment: str,
    outcome: str,
    adjustment_variables: list[str],
    graph: CandidateCausalGraph | None = None,
    dataset_meta: DatasetMetadata | None = None,
) -> list[str]:
    """Audit whether `adjustment_variables` is scientifically valid for total-effect estimation.

    Rejects:
    - Treatment variable included in its own adjustment set
    - Outcome variable included in the adjustment set
    - Graphical descendants of treatment (post-treatment mediators or outcomes)
    - Variables with declared role `treatment`, `mediator`, or `outcome`
    - Variables in a strictly later explicit temporal tier than treatment
    - Temporally downstream post-treatment/outcome-named variables used as baseline confounders
    """
    errors: list[str] = []
    if not adjustment_variables:
        return errors

    node_by_id = {n.node_id: n for n in graph.nodes} if graph is not None else {}
    feature_role_map = (
        {f.name: f.role for f in dataset_meta.features} if dataset_meta is not None else {}
    )

    descendants_of_treatment: set[str] = set()
    if graph is not None:
        dg = nx.DiGraph()
        for n in graph.nodes:
            dg.add_node(n.node_id)
        for edge in graph.edges:
            if edge.edge_type == StandardEdgeType.DIRECTED:
                dg.add_edge(edge.source, edge.target)
        if treatment in dg:
            descendants_of_treatment = set(nx.descendants(dg, treatment))

    t_node = node_by_id.get(treatment)
    t_tier = t_node.temporal_tier if t_node is not None else None

    for var in adjustment_variables:
        if var == treatment:
            errors.append(
                f"Invalid adjustment set: treatment variable '{treatment}' must not be included "
                "in its own adjustment set."
            )
            continue

        if var == outcome:
            errors.append(
                f"Invalid adjustment set: outcome variable '{outcome}' must not be included "
                "in the adjustment set."
            )
            continue

        if var in descendants_of_treatment:
            errors.append(
                f"Invalid adjustment set: '{var}' is a graphical descendant of treatment '{treatment}' "
                "(post-treatment mediator or outcome) and must not be conditioned on when estimating "
                "the total causal effect."
            )
            continue

        v_node = node_by_id.get(var)
        v_tier = v_node.temporal_tier if v_node is not None else None
        if t_tier is not None and v_tier is not None and v_tier > t_tier:
            errors.append(
                f"Invalid adjustment set: '{var}' (temporal tier {v_tier}) is temporally downstream "
                f"of treatment '{treatment}' (tier {t_tier}) and cannot be used as a pre-treatment confounder."
            )
            continue

        v_role = (
            v_node.variable_role
            if (v_node is not None and v_node.variable_role != FeatureRole.UNASSIGNED)
            else feature_role_map.get(var, FeatureRole.UNASSIGNED)
        )
        if v_role in (FeatureRole.MEDIATOR, FeatureRole.OUTCOME, FeatureRole.TREATMENT):
            errors.append(
                f"Invalid adjustment set: '{var}' has declared role '{v_role.value}' and must not "
                "be adjusted for as a baseline confounder when estimating the total effect."
            )
            continue

        if _is_post_process_named(var) or _is_post_outcome_named(var):
            errors.append(
                f"Invalid adjustment set: '{var}' is a post-treatment / outcome variable and must not "
                f"be adjusted for as a baseline confounder for '{treatment} -> {outcome}'."
            )
            continue

        if _is_baseline_named(treatment) and _is_treatment_named(var):
            errors.append(
                f"Invalid adjustment set: '{var}' is a treatment/intervention variable temporally "
                f"downstream of baseline variable '{treatment}' and cannot be used as a baseline confounder."
            )

    return errors
