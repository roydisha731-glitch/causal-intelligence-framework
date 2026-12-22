"""Graphical Adjustment Set Finder & Identification Engine (Stage 6).

Implements exact Pearl graphical criteria on NetworkX DiGraphs:
- Backdoor Criterion (via nx.is_d_separator on mutilated graph G_underline_T)
- Minimal and multiple valid backdoor adjustment set enumeration
- Frontdoor Criterion (3-condition graphical verification)
- Instrumental Variable (IV) graphical eligibility assessment
- Explicit CPDAG admissible-orientation analysis without silent orientation mutation
"""

from __future__ import annotations

from itertools import combinations, product

import networkx as nx

from cif.schemas.causal_discovery import (
    CandidateCausalGraph,
    StandardEdgeType,
)
from cif.schemas.causal_identification import (
    AdjustmentSetCandidate,
    CPDAGAdmissibleOrientation,
    CPDAGOrientationSummary,
    CPDAGUnresolvedEdgeDiagnostic,
    FrontdoorCandidate,
    IdentificationMethodId,
    InstrumentalVariableAssessment,
)


class AdjustmentSetFinder:
    """Exact graphical identification algorithms built on NetworkX 3.x d-separation."""

    MAX_ENUMERATION_CANDIDATES = 14
    MAX_VALID_SETS_RETURNED = 12

    @staticmethod
    def build_directed_graph(
        graph: CandidateCausalGraph,
        *,
        extra_unobserved_confounders: list[str] | None = None,
        treatment: str | None = None,
        outcome: str | None = None,
    ) -> tuple[nx.DiGraph, set[str], list[tuple[str, str]]]:
        """Extract directed DiGraph, latent node set, and list of unresolved/undirected edges."""
        dg = nx.DiGraph()
        latent_nodes: set[str] = set()
        for node in graph.nodes:
            dg.add_node(node.node_id)
            if node.is_latent:
                latent_nodes.add(node.node_id)

        unresolved_edges: list[tuple[str, str]] = []
        for idx, edge in enumerate(graph.edges):
            if edge.edge_type == StandardEdgeType.DIRECTED:
                dg.add_edge(edge.source, edge.target)
            elif edge.edge_type == StandardEdgeType.UNRESOLVED:
                # Represent bidirected/unresolved confounding edge u <-> v via explicit latent U -> u, U -> v
                latent_id = f"__latent_bidirected_{idx}_{edge.source}_{edge.target}"
                dg.add_node(latent_id)
                dg.add_edge(latent_id, edge.source)
                dg.add_edge(latent_id, edge.target)
                latent_nodes.add(latent_id)
                unresolved_edges.append((edge.source, edge.target))
            else:
                unresolved_edges.append((edge.source, edge.target))

        # Explicitly encode user-declared unobserved confounders U -> T and U -> Y so backdoor never ignores them
        if extra_unobserved_confounders and treatment and outcome:
            for u_name in extra_unobserved_confounders:
                u_id = u_name if u_name in dg.nodes else f"__unobserved_{u_name}"
                dg.add_node(u_id)
                latent_nodes.add(u_id)
                dg.add_edge(u_id, treatment)
                dg.add_edge(u_id, outcome)

        return dg, latent_nodes, unresolved_edges

    @staticmethod
    def identify_confounders(dg: nx.DiGraph, treatment: str, outcome: str, latent_nodes: set[str]) -> list[str]:
        """Identify observed common ancestors of treatment and outcome (canonical graphical confounders)."""
        if treatment not in dg.nodes or outcome not in dg.nodes:
            return []
        anc_t = nx.ancestors(dg, treatment)
        anc_y = nx.ancestors(dg, outcome)
        desc_t = nx.descendants(dg, treatment)
        common = (anc_t & anc_y) - {treatment, outcome} - desc_t - latent_nodes
        return sorted(common)

    @staticmethod
    def _mutilate_outgoing(dg: nx.DiGraph, nodes: set[str]) -> nx.DiGraph:
        """Return G_underline_X (graph with all outgoing edges from X removed)."""
        g_mut = dg.copy()
        for n in nodes:
            if n in g_mut:
                out_edges = list(g_mut.out_edges(n))
                g_mut.remove_edges_from(out_edges)
        return g_mut

    @staticmethod
    def _mutilate_incoming(dg: nx.DiGraph, nodes: set[str]) -> nx.DiGraph:
        """Return G_overline_X (graph with all incoming edges into X removed)."""
        g_mut = dg.copy()
        for n in nodes:
            if n in g_mut:
                in_edges = list(g_mut.in_edges(n))
                g_mut.remove_edges_from(in_edges)
        return g_mut

    def satisfies_backdoor(
        self,
        dg: nx.DiGraph,
        treatment: str,
        outcome: str,
        adjustment_set: set[str],
        latent_nodes: set[str],
    ) -> tuple[bool, bool, bool]:
        """Check Pearl's exact backdoor criterion for adjustment_set.

        Returns: (is_valid, blocks_all_backdoor_paths, contains_descendants_of_treatment).
        """
        if treatment in adjustment_set or outcome in adjustment_set:
            return False, False, False
        if adjustment_set & latent_nodes:
            return False, False, False

        desc_t = nx.descendants(dg, treatment)
        contains_desc = bool(adjustment_set & desc_t)
        if contains_desc:
            return False, False, True

        g_under_t = self._mutilate_outgoing(dg, {treatment})
        blocks_backdoor = bool(nx.is_d_separator(g_under_t, {treatment}, {outcome}, adjustment_set))
        return blocks_backdoor, blocks_backdoor, False

    def find_backdoor_adjustment_sets(
        self,
        dg: nx.DiGraph,
        treatment: str,
        outcome: str,
        *,
        latent_nodes: set[str],
        available_columns: set[str],
    ) -> list[AdjustmentSetCandidate]:
        """Enumerate valid (including minimal) backdoor adjustment sets over observed columns."""
        if not nx.is_directed_acyclic_graph(dg):
            return []

        desc_t = nx.descendants(dg, treatment)
        candidate_pool = sorted(
            n
            for n in dg.nodes
            if n not in {treatment, outcome}
            and n not in desc_t
            and n not in latent_nodes
            and n in available_columns
        )

        valid_sets: list[frozenset[str]] = []

        # Always test canonical sets first: empty set, parents(T), common ancestors (confounders), full non-descendants
        canonical_seeds: list[set[str]] = [
            set(),
            {p for p in dg.predecessors(treatment) if p in candidate_pool},
            set(self.identify_confounders(dg, treatment, outcome, latent_nodes)) & set(candidate_pool),
            set(candidate_pool),
        ]

        checked: set[frozenset[str]] = set()
        for seed in canonical_seeds:
            fs = frozenset(seed)
            if fs in checked:
                continue
            checked.add(fs)
            ok, _, _ = self.satisfies_backdoor(dg, treatment, outcome, set(fs), latent_nodes)
            if ok:
                valid_sets.append(fs)

        # Exhaustive subset search when candidate pool is tractable to find all minimal & multiple valid sets
        search_pool = candidate_pool[: self.MAX_ENUMERATION_CANDIDATES]
        for size in range(0, len(search_pool) + 1):
            for combo in combinations(search_pool, size):
                fs = frozenset(combo)
                if fs in checked:
                    continue
                checked.add(fs)
                ok, _, _ = self.satisfies_backdoor(dg, treatment, outcome, set(fs), latent_nodes)
                if ok:
                    valid_sets.append(fs)
                if len(valid_sets) >= self.MAX_VALID_SETS_RETURNED * 4:
                    break
            if len(valid_sets) >= self.MAX_VALID_SETS_RETURNED * 4:
                break

        if not valid_sets:
            return []

        # Mark minimal sets (no strict subset is also a valid adjustment set)
        unique_sets = sorted(set(valid_sets), key=lambda s: (len(s), sorted(s)))
        candidates: list[AdjustmentSetCandidate] = []
        for s in unique_sets:
            is_min = not any(other < s for other in unique_sets)
            vars_sorted = sorted(s)
            if not vars_sorted:
                explanation = (
                    f"Empty adjustment set satisfies the backdoor criterion: no open backdoor paths "
                    f"exist between '{treatment}' and '{outcome}' in the supplied DAG."
                )
            else:
                explanation = (
                    f"Adjusting for [{', '.join(vars_sorted)}] blocks all backdoor paths between "
                    f"'{treatment}' and '{outcome}' without conditioning on descendants of '{treatment}'."
                )
            candidates.append(
                AdjustmentSetCandidate(
                    variables=vars_sorted,
                    is_minimal=is_min,
                    criterion=IdentificationMethodId.BACKDOOR,
                    blocks_all_backdoor_paths=True,
                    contains_descendants_of_treatment=False,
                    explanation=explanation,
                )
            )

        # Prioritize minimal sets first, then smallest non-minimal sets up to cap
        candidates.sort(key=lambda c: (not c.is_minimal, len(c.variables), c.variables))
        return candidates[: self.MAX_VALID_SETS_RETURNED]

    def find_frontdoor_candidates(
        self,
        dg: nx.DiGraph,
        treatment: str,
        outcome: str,
        *,
        latent_nodes: set[str],
        available_columns: set[str],
    ) -> list[FrontdoorCandidate]:
        """Evaluate Pearl's 3-condition frontdoor criterion on candidate observed mediator sets."""
        if not nx.is_directed_acyclic_graph(dg):
            return []

        directed_paths = list(nx.all_simple_paths(dg, treatment, outcome))
        if not directed_paths:
            return []

        # Direct edge T -> Y makes frontdoor impossible since no mediator intercepts a direct edge
        if dg.has_edge(treatment, outcome):
            return [
                FrontdoorCandidate(
                    mediators=[],
                    intercepts_all_directed_paths=False,
                    no_unblocked_treatment_mediator_backdoor=False,
                    treatment_blocks_mediator_outcome_backdoor=False,
                    satisfies_frontdoor=False,
                    explanation=(
                        f"Direct edge '{treatment} -> {outcome}' exists; no observed mediator set can "
                        "intercept all directed causal paths from treatment to outcome."
                    ),
                )
            ]

        interior_nodes = sorted(
            {
                node
                for p in directed_paths
                for node in p[1:-1]
                if node not in latent_nodes and node in available_columns
            }
        )
        if not interior_nodes:
            return []

        g_under_t = self._mutilate_outgoing(dg, {treatment})
        candidates: list[FrontdoorCandidate] = []
        search_pool = interior_nodes[: min(len(interior_nodes), 8)]

        for size in range(1, len(search_pool) + 1):
            for combo in combinations(search_pool, size):
                m_set = set(combo)
                # Condition 1: M intercepts all directed paths from T to Y
                intercepts = all(any(node in m_set for node in p[1:-1]) for p in directed_paths)
                if not intercepts:
                    continue

                # Condition 2: No unblocked backdoor path from T to M (empty set d-separates T and M in G_underline_T)
                cond2 = bool(nx.is_d_separator(g_under_t, {treatment}, m_set, set()))

                # Condition 3: All backdoor paths from M to Y are blocked by T (T d-separates M and Y in G_underline_M)
                g_under_m = self._mutilate_outgoing(dg, m_set)
                cond3 = bool(nx.is_d_separator(g_under_m, m_set, {outcome}, {treatment}))

                satisfies = intercepts and cond2 and cond3
                m_list = sorted(m_set)
                if satisfies:
                    expl = (
                        f"Mediator set [{', '.join(m_list)}] satisfies all 3 frontdoor conditions: "
                        f"intercepts all directed '{treatment} -> {outcome}' paths, has no open backdoor "
                        f"path from '{treatment}', and '{treatment}' blocks all backdoor paths to '{outcome}'."
                    )
                else:
                    failed_parts = []
                    if not cond2:
                        failed_parts.append(f"unblocked backdoor path between '{treatment}' and mediator(s)")
                    if not cond3:
                        failed_parts.append(f"'{treatment}' does not block all backdoor paths to '{outcome}'")
                    expl = f"Mediator set [{', '.join(m_list)}] fails frontdoor: {'; '.join(failed_parts)}."

                candidates.append(
                    FrontdoorCandidate(
                        mediators=m_list,
                        intercepts_all_directed_paths=intercepts,
                        no_unblocked_treatment_mediator_backdoor=cond2,
                        treatment_blocks_mediator_outcome_backdoor=cond3,
                        satisfies_frontdoor=satisfies,
                        explanation=expl,
                    )
                )

        candidates.sort(key=lambda c: (not c.satisfies_frontdoor, len(c.mediators), c.mediators))
        return candidates[:8]

    def assess_instrumental_variables(
        self,
        dg: nx.DiGraph,
        treatment: str,
        outcome: str,
        *,
        candidate_instruments: list[str],
        latent_nodes: set[str],
        available_columns: set[str],
    ) -> list[InstrumentalVariableAssessment]:
        """Screen candidate variables against graphical IV relevance, exclusion, and independence."""
        if not nx.is_directed_acyclic_graph(dg):
            return []

        desc_t = nx.descendants(dg, treatment)
        if candidate_instruments:
            pool = candidate_instruments
        else:
            pool = sorted(
                n
                for n in dg.nodes
                if n not in {treatment, outcome}
                and n not in desc_t
                and n not in latent_nodes
                and n in available_columns
            )

        g_under_t = self._mutilate_outgoing(dg, {treatment})
        g_over_t = self._mutilate_incoming(dg, {treatment})
        g_no_t_edges = self._mutilate_outgoing(g_over_t, {treatment})

        assessments: list[InstrumentalVariableAssessment] = []
        for inst in pool:
            if inst not in dg.nodes or inst in {treatment, outcome}:
                continue

            # 1. Relevance: Z is d-connected to T in G (not d-separated by empty set)
            relevance = not bool(nx.is_d_separator(dg, {inst}, {treatment}, set()))

            # 2. Exclusion restriction: no directed path from Z to Y bypassing T
            dg_without_t = dg.copy()
            dg_without_t.remove_node(treatment)
            has_bypass_directed_path = nx.has_path(dg_without_t, inst, outcome) if (inst in dg_without_t and outcome in dg_without_t) else False
            exclusion = not has_bypass_directed_path and bool(
                nx.is_d_separator(g_under_t, {inst}, {outcome}, set())
            )

            # 3. Exchangeability / Independence: Z shares no open confounding path with Y when T is severed
            independence = bool(nx.is_d_separator(g_no_t_edges, {inst}, {outcome}, set()))

            eligible = relevance and exclusion and independence
            warnings: list[str] = []
            if not relevance:
                warnings.append(f"'{inst}' is not graphically connected to treatment '{treatment}' (fails relevance).")
            if not exclusion:
                warnings.append(
                    f"'{inst}' has an open path to outcome '{outcome}' not mediated by '{treatment}' (violates exclusion restriction)."
                )
            if not independence:
                warnings.append(
                    f"'{inst}' shares a confounding path with outcome '{outcome}' (violates IV exchangeability)."
                )
            if inst not in available_columns:
                warnings.append(f"'{inst}' is not present in dataset columns.")

            explanation = (
                f"'{inst}' satisfies graphical IV relevance, exclusion, and independence in the supplied DAG; "
                "empirical first-stage strength and untestable monotonicity/homogeneity assumptions remain required."
                if eligible
                else f"'{inst}' does NOT satisfy graphical IV criteria under the supplied DAG."
            )

            assessments.append(
                InstrumentalVariableAssessment(
                    instrument=inst,
                    relevance_graph_supported=relevance,
                    exclusion_graph_supported=exclusion,
                    independence_graph_supported=independence,
                    eligible_under_graph=eligible,
                    untestable_assumptions=[
                        "Exclusion restriction cannot be proven from observational data alone.",
                        "No unmeasured confounding between instrument and outcome.",
                        "Monotonicity (no defiers) for Local Average Treatment Effect (LATE) or treatment effect homogeneity for ATE.",
                    ],
                    warnings=warnings,
                    explanation=explanation,
                )
            )

        assessments.sort(key=lambda a: (not a.eligible_under_graph, a.instrument))
        return assessments

    def evaluate_cpdag_backdoor_orientations(
        self,
        graph: CandidateCausalGraph,
        treatment: str,
        outcome: str,
        *,
        available_columns: set[str],
        extra_unobserved_confounders: list[str] | None = None,
        max_orientations: int = 32,
    ) -> tuple[CPDAGOrientationSummary, list[AdjustmentSetCandidate]]:
        """Explicitly analyze unresolved edges in a CPDAG without silently mutating the graph.

        If evaluate is invoked, enumerates acyclic orientations of undirected edges (up to
        max_orientations) and returns ONLY adjustment sets valid across EVERY admissible orientation.
        """
        base_dg, latent_nodes, unresolved_edges = self.build_directed_graph(
            graph,
            extra_unobserved_confounders=extra_unobserved_confounders,
            treatment=treatment,
            outcome=outcome,
        )

        # Only undirected / partially_directed edges need orientation enumeration
        orientable_edges = [
            (e.source, e.target)
            for e in graph.edges
            if e.edge_type in (StandardEdgeType.UNDIRECTED, StandardEdgeType.PARTIALLY_DIRECTED)
        ]

        if not orientable_edges:
            return (
                CPDAGOrientationSummary(
                    has_unresolved_orientations=len(unresolved_edges) > 0,
                    unresolved_edge_count=len(unresolved_edges),
                    orientations_evaluated=0,
                    orientations_truncated=False,
                    all_orientations_identifiable=False,
                    invariant_adjustment_sets=[],
                    explanation="No orientable undirected edges to enumerate.",
                ),
                [],
            )

        total_combinations = 2 ** len(orientable_edges)
        truncated = total_combinations > max_orientations
        admissible_records: list[tuple[tuple[int, ...], nx.DiGraph]] = []

        for idx, dirs in enumerate(product([0, 1], repeat=len(orientable_edges))):
            if idx >= max_orientations:
                break
            candidate_dg = base_dg.copy()
            for (u, v), direction in zip(orientable_edges, dirs):
                if direction == 0:
                    candidate_dg.add_edge(u, v)
                else:
                    candidate_dg.add_edge(v, u)
            if nx.is_directed_acyclic_graph(candidate_dg):
                admissible_records.append((dirs, candidate_dg))

        if not admissible_records:
            return (
                CPDAGOrientationSummary(
                    has_unresolved_orientations=True,
                    unresolved_edge_count=len(orientable_edges),
                    orientations_evaluated=0,
                    orientations_truncated=truncated,
                    all_orientations_identifiable=False,
                    invariant_adjustment_sets=[],
                    explanation="No acyclic DAG extensions were found among evaluated orientations.",
                ),
                [],
            )

        edge_keys = [f"{u} -- {v}" for (u, v) in orientable_edges]
        per_dag_sets: list[set[frozenset[str]]] = []
        evaluated_orientations: list[CPDAGAdmissibleOrientation] = []
        all_identifiable = True

        ref_dirs = admissible_records[0][0]
        ref_edge_map = {
            edge_keys[i]: (
                f"{orientable_edges[i][0]} -> {orientable_edges[i][1]}"
                if ref_dirs[i] == 0
                else f"{orientable_edges[i][1]} -> {orientable_edges[i][0]}"
            )
            for i in range(len(orientable_edges))
        }

        for o_idx, (dirs, dag) in enumerate(admissible_records, start=1):
            sets_for_dag = self.find_backdoor_adjustment_sets(
                dag,
                treatment,
                outcome,
                latent_nodes=latent_nodes,
                available_columns=available_columns,
            )
            valid_fsets = {frozenset(c.variables) for c in sets_for_dag}
            if not sets_for_dag:
                all_identifiable = False
            per_dag_sets.append(valid_fsets)

            oriented_edges_list: list[str] = []
            edge_dir_map: dict[str, str] = {}
            diffs: list[str] = []
            for e_i, ((u, v), d_val) in enumerate(zip(orientable_edges, dirs)):
                ek = edge_keys[e_i]
                dir_str = f"{u} -> {v}" if d_val == 0 else f"{v} -> {u}"
                oriented_edges_list.append(dir_str)
                edge_dir_map[ek] = dir_str
                if o_idx > 1 and dir_str != ref_edge_map[ek]:
                    diffs.append(f"{ek}: {dir_str} (vs {ref_edge_map[ek]} in O1)")

            valid_lists = [sorted(s) for s in sorted(valid_fsets, key=lambda s: (len(s), sorted(s)))]
            minimal_lists = [c.variables for c in sets_for_dag if c.is_minimal]

            if sets_for_dag:
                formatted_sets = ", ".join(
                    ("∅ (empty set)" if len(vs) == 0 else f"[{', '.join(vs)}]")
                    for vs in valid_lists[:4]
                )
                o_expl = (
                    f"Backdoor-identifiable with {len(valid_lists)} valid adjustment set(s): "
                    f"{formatted_sets}{'...' if len(valid_lists) > 4 else ''}."
                )
            elif extra_unobserved_confounders or latent_nodes:
                o_expl = (
                    f"Not backdoor-identifiable: unmeasured confounding path(s) between '{treatment}' "
                    f"and '{outcome}' remain open regardless of observed covariate adjustment."
                )
            else:
                o_expl = (
                    f"Not backdoor-identifiable under this orientation for '{treatment} -> {outcome}'."
                )

            evaluated_orientations.append(
                CPDAGAdmissibleOrientation(
                    orientation_id=f"O{o_idx}",
                    oriented_edges=oriented_edges_list,
                    edge_directions=edge_dir_map,
                    differences_from_reference=diffs,
                    is_identifiable=len(sets_for_dag) > 0,
                    valid_adjustment_sets=valid_lists,
                    minimal_adjustment_sets=minimal_lists,
                    explanation=o_expl,
                )
            )

        invariant = set.intersection(*per_dag_sets) if per_dag_sets else set()
        invariant_sorted = sorted(invariant, key=lambda s: (len(s), sorted(s)))

        # Edge-by-edge disagreement sensitivity analysis across matched orientation pairs
        dir_to_idx = {dirs: i for i, (dirs, _) in enumerate(admissible_records)}
        unresolved_edge_diagnostics: list[CPDAGUnresolvedEdgeDiagnostic] = []
        disagreement_edges: list[str] = []
        constraint_guidance: list[str] = []

        for e_i, (u, v) in enumerate(orientable_edges):
            ek = edge_keys[e_i]
            affected_pairs: list[str] = []
            causes_adj_disagreement = False
            causes_id_disagreement = False

            fwd_sets_union: set[frozenset[str]] = set()
            rev_sets_union: set[frozenset[str]] = set()
            for idx_rec, (dirs, _) in enumerate(admissible_records):
                if dirs[e_i] == 0:
                    fwd_sets_union |= per_dag_sets[idx_rec]
                else:
                    rev_sets_union |= per_dag_sets[idx_rec]

            seen_pairs: set[tuple[int, int]] = set()
            for idx_a, (dirs_a, _) in enumerate(admissible_records):
                flipped = list(dirs_a)
                flipped[e_i] = 1 - dirs_a[e_i]
                flipped_t = tuple(flipped)
                idx_b = dir_to_idx.get(flipped_t)
                if idx_b is None:
                    continue
                pair_key = (min(idx_a, idx_b), max(idx_a, idx_b))
                if pair_key in seen_pairs:
                    continue
                seen_pairs.add(pair_key)
                if per_dag_sets[idx_a] != per_dag_sets[idx_b]:
                    causes_adj_disagreement = True
                    affected_pairs.append(f"O{pair_key[0] + 1} vs O{pair_key[1] + 1}")
                if bool(per_dag_sets[idx_a]) != bool(per_dag_sets[idx_b]):
                    causes_id_disagreement = True

            # Fallback when acyclicity prevents exact single-edge flip pairs
            if not seen_pairs and fwd_sets_union != rev_sets_union:
                causes_adj_disagreement = True
                if bool(fwd_sets_union) != bool(rev_sets_union):
                    causes_id_disagreement = True

            fwd_lists = [sorted(s) for s in sorted(fwd_sets_union, key=lambda s: (len(s), sorted(s)))]
            rev_lists = [sorted(s) for s in sorted(rev_sets_union, key=lambda s: (len(s), sorted(s)))]

            if causes_adj_disagreement:
                disagreement_edges.append(ek)
                pair_text = (
                    f" across matched orientation pair(s) {', '.join(affected_pairs)}"
                    if affected_pairs
                    else ""
                )
                e_expl = (
                    f"Flipping '{ek}' between '{u} -> {v}' and '{v} -> {u}' changes the valid "
                    f"backdoor adjustment set(s){pair_text}"
                    + (" and changes identifiability status." if causes_id_disagreement else ".")
                )
                guidance = (
                    f"Document scientifically justified temporal ordering (temporal_tiers) or a "
                    f"domain forbidden/required edge constraint between '{u}' and '{v}' in Stage 4 "
                    f"Causal Discovery if subject-matter knowledge establishes whether '{u}' precedes "
                    f"'{v}' or '{v}' precedes '{u}'."
                )
                constraint_guidance.append(guidance)
            else:
                if not any(per_dag_sets) and (extra_unobserved_confounders or latent_nodes):
                    e_expl = (
                        f"Orienting '{ek}' does NOT change adjustment sets for '{treatment} -> {outcome}': "
                        "all evaluated orientations are blocked by declared/latent unobserved confounding."
                    )
                elif invariant_sorted:
                    e_expl = (
                        f"Orienting '{ek}' does NOT alter the invariant backdoor adjustment set(s) "
                        f"for '{treatment} -> {outcome}'."
                    )
                else:
                    e_expl = (
                        f"Orienting '{ek}' alone does not cause adjustment-set disagreement for "
                        f"'{treatment} -> {outcome}' across the evaluated orientations."
                    )
                guidance = (
                    f"Optional: if domain knowledge establishes temporal ordering between '{u}' and "
                    f"'{v}', document it via temporal_tiers or forbidden_edges in Stage 4 for a more "
                    f"complete graph (though '{ek}' is not driving adjustment-set disagreement for "
                    f"'{treatment} -> {outcome}')."
                )

            unresolved_edge_diagnostics.append(
                CPDAGUnresolvedEdgeDiagnostic(
                    edge_key=ek,
                    node_a=u,
                    node_b=v,
                    causes_adjustment_disagreement=causes_adj_disagreement,
                    causes_identifiability_disagreement=causes_id_disagreement,
                    affected_orientation_pairs=affected_pairs,
                    adjustment_sets_when_forward=fwd_lists[: self.MAX_VALID_SETS_RETURNED],
                    adjustment_sets_when_reverse=rev_lists[: self.MAX_VALID_SETS_RETURNED],
                    explanation=e_expl,
                    suggested_constraint_guidance=guidance,
                )
            )

        if not any(per_dag_sets) and (extra_unobserved_confounders or latent_nodes):
            constraint_guidance.append(
                "All admissible orientations were blocked by declared/latent unobserved confounder(s). "
                "Orienting undirected edges alone cannot resolve unmeasured confounding; verify whether "
                "those confounders are measured, or evaluate Frontdoor / Instrumental Variable criteria."
            )
        elif not constraint_guidance and not invariant_sorted:
            constraint_guidance.append(
                "Supply documented temporal_tiers or forbidden/required edge constraints in Stage 4 "
                "Causal Discovery to resolve remaining CPDAG orientations before re-running Stage 6."
            )

        invariant_candidates = [
            AdjustmentSetCandidate(
                variables=sorted(s),
                is_minimal=not any(other < s for other in invariant_sorted),
                criterion=IdentificationMethodId.BACKDOOR,
                blocks_all_backdoor_paths=True,
                contains_descendants_of_treatment=False,
                explanation=(
                    f"Adjustment set [{', '.join(sorted(s)) or 'empty'}] satisfies the backdoor criterion "
                    f"across all {len(admissible_records)} evaluated acyclic CPDAG orientation(s)."
                ),
            )
            for s in invariant_sorted[: self.MAX_VALID_SETS_RETURNED]
        ]

        if truncated:
            explanation = (
                f"Evaluated {len(admissible_records)} acyclic extensions out of {total_combinations} possible "
                f"orientations (truncated at {max_orientations}). Because not all orientations were exhausted, "
                "CPDAG identification remains incomplete without additional orientation knowledge."
            )
        elif invariant_candidates and all_identifiable:
            explanation = (
                f"Evaluated all {len(admissible_records)} acyclic CPDAG orientation(s); found "
                f"{len(invariant_candidates)} adjustment set(s) valid across EVERY admissible orientation."
            )
        elif disagreement_edges:
            explanation = (
                f"Evaluated {len(admissible_records)} acyclic CPDAG orientation(s); no single adjustment set "
                f"is invariant across all admissible orientations because unresolved edge(s) "
                f"[{', '.join(disagreement_edges)}] alter the valid adjustment sets. Additional documented "
                "domain/temporal orientation constraints are required before causal effect estimation."
            )
        elif not any(per_dag_sets) and (extra_unobserved_confounders or latent_nodes):
            explanation = (
                f"Evaluated {len(admissible_records)} acyclic CPDAG orientation(s); none are backdoor-identifiable "
                "because declared/latent unobserved confounder(s) leave open backdoor paths across all orientations. "
                "No invariant adjustment set exists."
            )
        else:
            explanation = (
                f"Evaluated {len(admissible_records)} acyclic CPDAG orientation(s); no single adjustment set "
                "is invariant across all admissible orientations. Additional domain orientation constraints "
                "are required before causal effect estimation."
            )

        return (
            CPDAGOrientationSummary(
                has_unresolved_orientations=True,
                unresolved_edge_count=len(orientable_edges),
                orientations_evaluated=len(admissible_records),
                orientations_truncated=truncated,
                all_orientations_identifiable=all_identifiable and not truncated and len(invariant_candidates) > 0,
                invariant_adjustment_sets=[c.variables for c in invariant_candidates],
                explanation=explanation,
                evaluated_orientations=evaluated_orientations,
                unresolved_edge_diagnostics=unresolved_edge_diagnostics,
                disagreement_edges=disagreement_edges,
                constraint_guidance=constraint_guidance,
            ),
            [] if truncated else invariant_candidates,
        )
