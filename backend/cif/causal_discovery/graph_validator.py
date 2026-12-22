"""Candidate Causal Graph Structural Validator (Task 6).

Validates node references, duplicate edges, self-loops, directed cycles, and
user constraint compliance while cleanly distinguishing valid DAGs from valid
partially directed graphs (CPDAGs). Never rejects a valid CPDAG solely because
it contains unresolved/undirected edges.
"""

from __future__ import annotations

import networkx as nx

from cif.schemas.causal_discovery import (
    CandidateCausalGraph,
    DomainKnowledgeConstraints,
    GraphStructureType,
    GraphValidationReport,
    StandardEdgeType,
)


class CausalGraphValidator:
    """Validates candidate causal graphs (DAGs, CPDAGs, and undirected skeletons)."""

    def validate(
        self,
        graph: CandidateCausalGraph,
        domain_knowledge: DomainKnowledgeConstraints | None = None,
    ) -> GraphValidationReport:
        errors: list[str] = []
        warnings: list[str] = []
        invalid_node_refs: list[str] = []
        duplicate_edges: list[str] = []
        self_loops: list[str] = []
        constraint_violations: list[str] = []

        node_ids = [n.node_id for n in graph.nodes]
        node_set = set(node_ids)
        if len(node_set) != len(node_ids):
            errors.append("Graph contains duplicate node IDs.")

        seen_directed: set[tuple[str, str]] = set()
        seen_undirected: set[tuple[str, str]] = set()
        directed_graph = nx.DiGraph()
        directed_graph.add_nodes_from(node_ids)

        has_undirected_or_partial = False

        for edge in graph.edges:
            if edge.source not in node_set or edge.target not in node_set:
                ref = f"{edge.source} -> {edge.target}"
                invalid_node_refs.append(ref)
                errors.append(f"Edge '{ref}' references node(s) not declared in graph.nodes.")
                continue

            if edge.source == edge.target:
                loop = f"{edge.source} -> {edge.target}"
                self_loops.append(loop)
                errors.append(f"Self-loop detected on node '{edge.source}'.")
                continue

            if edge.edge_type == StandardEdgeType.DIRECTED:
                key = (edge.source, edge.target)
                if key in seen_directed:
                    dup = f"{edge.source} -> {edge.target}"
                    duplicate_edges.append(dup)
                    errors.append(f"Duplicate directed edge '{dup}'.")
                else:
                    seen_directed.add(key)
                    directed_graph.add_edge(edge.source, edge.target)
            else:
                has_undirected_or_partial = True
                pair = tuple(sorted((edge.source, edge.target)))
                if pair in seen_undirected:
                    dup = f"{pair[0]} -- {pair[1]}"
                    duplicate_edges.append(dup)
                    errors.append(f"Duplicate undirected/unresolved edge '{dup}'.")
                else:
                    seen_undirected.add(pair)

        # Cycle detection strictly on directed edges
        cycles = list(nx.simple_cycles(directed_graph))
        has_cycles = len(cycles) > 0
        if has_cycles:
            for cyc in cycles[:5]:
                errors.append(
                    f"Directed cycle detected: {' -> '.join(cyc + [cyc[0]])}."
                )

        # Verify compliance against optional DomainKnowledgeConstraints
        if domain_knowledge is not None:
            for req in domain_knowledge.required_edges:
                if (req.source, req.target) not in seen_directed:
                    msg = f"Required edge '{req.source} -> {req.target}' is missing from candidate graph."
                    constraint_violations.append(msg)
                    errors.append(msg)

            for forb in domain_knowledge.forbidden_edges:
                if (forb.source, forb.target) in seen_directed:
                    msg = f"Forbidden edge '{forb.source} -> {forb.target}' is present in candidate graph."
                    constraint_violations.append(msg)
                    errors.append(msg)

            var_to_tier = {
                var: t.tier for t in domain_knowledge.temporal_tiers for var in t.variables
            }
            for src, tgt in seen_directed:
                if src in var_to_tier and tgt in var_to_tier and var_to_tier[src] > var_to_tier[tgt]:
                    msg = (
                        f"Directed edge '{src} -> {tgt}' violates temporal ordering "
                        f"(tier {var_to_tier[src]} -> tier {var_to_tier[tgt]})."
                    )
                    constraint_violations.append(msg)
                    errors.append(msg)

        if has_cycles:
            structure_type = GraphStructureType.CYCLIC_INVALID
            is_dag = False
            is_partially_directed = False
        elif not has_undirected_or_partial:
            structure_type = GraphStructureType.DAG
            is_dag = True
            is_partially_directed = False
        elif len(seen_directed) == 0:
            structure_type = GraphStructureType.UNDIRECTED
            is_dag = False
            is_partially_directed = True
            warnings.append(
                "Candidate graph is fully undirected (Markov equivalence skeleton); "
                "domain knowledge or interventional data is required to orient edges."
            )
        else:
            structure_type = GraphStructureType.CPDAG_PARTIALLY_DIRECTED
            is_dag = False
            is_partially_directed = True
            warnings.append(
                "Candidate graph is partially directed (CPDAG) containing unresolved edge orientations. "
                "This is valid for observational causal discovery; do not force arbitrary orientations."
            )

        if len(graph.edges) == 0:
            warnings.append(
                "Candidate graph contains zero edges (all selected variables tested conditionally independent or filtered)."
            )

        return GraphValidationReport(
            valid=len(errors) == 0,
            structure_type=structure_type,
            is_dag=is_dag,
            is_partially_directed=is_partially_directed,
            has_cycles=has_cycles,
            cycle_paths=cycles[:10],
            invalid_node_references=invalid_node_refs,
            duplicate_edges=duplicate_edges,
            self_loops=self_loops,
            constraint_violations=constraint_violations,
            errors=errors,
            warnings=warnings,
        )
