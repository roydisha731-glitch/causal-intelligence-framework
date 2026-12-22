"""Causal Pathway Analyzer for Stage 4/5 Graphs and Stage 8 Linear Additive-Noise SCMs."""

from __future__ import annotations

from typing import Any

import networkx as nx

from cif.schemas.causal_discovery import CandidateCausalGraph, StandardEdgeType
from cif.schemas.counterfactual import SCMModelRecord
from cif.schemas.explainability import CausalPathwayItem


class CausalPathwayAnalyzer:
    """Enumerates directed, confounding, and ambiguous pathways and computes linear SCM path contributions."""

    @staticmethod
    def build_graph_views(graph: CandidateCausalGraph) -> tuple[nx.DiGraph, nx.Graph, list[tuple[str, str]]]:
        dg = nx.DiGraph()
        ug = nx.Graph()
        unresolved_edges: list[tuple[str, str]] = []
        for n in graph.nodes:
            dg.add_node(n.node_id)
            ug.add_node(n.node_id)
        for e in graph.edges:
            ug.add_edge(e.source, e.target, edge_type=e.edge_type.value)
            if e.edge_type == StandardEdgeType.DIRECTED:
                dg.add_edge(e.source, e.target)
            else:
                unresolved_edges.append((e.source, e.target))
        return dg, ug, unresolved_edges

    def inspect_graph_structure(
        self,
        graph: CandidateCausalGraph,
        *,
        treatment: str | None = None,
        outcome: str | None = None,
        max_paths: int = 20,
    ) -> tuple[dict[str, Any], list[CausalPathwayItem]]:
        dg, ug, unresolved = self.build_graph_views(graph)
        node_summaries: dict[str, dict[str, Any]] = {}
        for n in sorted(dg.nodes):
            node_summaries[n] = {
                "direct_parents": sorted(dg.predecessors(n)),
                "direct_children": sorted(dg.successors(n)),
                "ancestors": sorted(nx.ancestors(dg, n)),
                "descendants": sorted(nx.descendants(dg, n)),
            }

        pathways: list[CausalPathwayItem] = []
        confounding_paths: list[str] = []
        directed_count = 0
        ambiguous_count = 0

        if treatment and outcome and treatment in dg.nodes and outcome in dg.nodes:
            # 1. Strictly directed causal paths (only traversing confirmed directed edges!)
            for idx, path in enumerate(nx.all_simple_paths(dg, treatment, outcome)):
                if idx >= max_paths:
                    break
                directed_count += 1
                ptype = "direct" if len(path) == 2 else "indirect_mediated"
                pathways.append(
                    CausalPathwayItem(
                        path_id=f"dir-{idx + 1}",
                        nodes=list(path),
                        path_display=" -> ".join(path),
                        pathway_type=ptype,
                        is_fully_directed=True,
                        note="Direct edge in candidate graph." if ptype == "direct" else "Directed mediated candidate path.",
                    )
                )

            # 2. Undirected / backdoor paths via skeleton graph
            for idx, upath in enumerate(nx.all_simple_paths(ug, treatment, outcome)):
                if idx >= max_paths * 2:
                    break
                # Skip if already recorded as fully directed T -> ... -> Y
                is_strictly_directed = all(dg.has_edge(upath[k], upath[k + 1]) for k in range(len(upath) - 1))
                if is_strictly_directed:
                    continue

                has_unresolved = any(
                    ug.edges[upath[k], upath[k + 1]].get("edge_type") != StandardEdgeType.DIRECTED.value
                    for k in range(len(upath) - 1)
                )
                if has_unresolved:
                    ambiguous_count += 1
                    display = " -- ".join(upath)
                    pathways.append(
                        CausalPathwayItem(
                            path_id=f"amb-{ambiguous_count}",
                            nodes=list(upath),
                            path_display=display,
                            pathway_type="undirected_ambiguous",
                            is_fully_directed=False,
                            note="Contains undirected/unresolved CPDAG edge(s); orientation is NOT assumed.",
                        )
                    )
                elif dg.has_edge(upath[1], upath[0]):
                    # Backdoor path entering treatment (X <- ... -> Y)
                    parts = []
                    for k in range(len(upath) - 1):
                        arrow = " -> " if dg.has_edge(upath[k], upath[k + 1]) else " <- "
                        parts.append(upath[k] + arrow)
                    display = "".join(parts) + upath[-1]
                    confounding_paths.append(display)
                    pathways.append(
                        CausalPathwayItem(
                            path_id=f"conf-{len(confounding_paths)}",
                            nodes=list(upath),
                            path_display=display,
                            pathway_type="confounding_backdoor",
                            is_fully_directed=True,
                            note="Non-causal backdoor/confounding path entering treatment.",
                        )
                    )

        breakdown = {
            "graph_id": graph.graph_id,
            "graph_structure_type": graph.structure_type.value,
            "is_validated_causal_model": False,
            "unresolved_edge_count": len(unresolved),
            "node_relationships": node_summaries,
            "directed_pathway_count": directed_count,
            "confounding_pathway_count": len(confounding_paths),
            "ambiguous_cpdag_pathway_count": ambiguous_count,
            "visualization_nodes": [{"id": n.node_id, "role": n.variable_role.value} for n in graph.nodes],
            "visualization_edges": [
                {"source": e.source, "target": e.target, "edge_type": e.edge_type.value} for e in graph.edges
            ],
        }
        return breakdown, pathways

    @staticmethod
    def decompose_scm_pathways(
        scm: SCMModelRecord,
        treatment: str,
        outcome: str,
        *,
        max_paths: int = 20,
    ) -> tuple[list[CausalPathwayItem], float, float, float]:
        """Compute exact linear pathway products prod(beta_e) for every directed path T -> ... -> Y."""
        dg = nx.DiGraph()
        eq_map = {eq.variable: eq for eq in scm.equations}
        for eq in scm.equations:
            dg.add_node(eq.variable)
            for p, coef in eq.coefficients.items():
                dg.add_edge(p, eq.variable, weight=float(coef))

        pathways: list[CausalPathwayItem] = []
        direct_effect = 0.0
        indirect_effect = 0.0

        for idx, path in enumerate(nx.all_simple_paths(dg, treatment, outcome)):
            if idx >= max_paths:
                break
            coefs = [float(dg.edges[path[k], path[k + 1]]["weight"]) for k in range(len(path) - 1)]
            prod = 1.0
            for c in coefs:
                prod *= c
            is_direct = len(path) == 2
            if is_direct:
                direct_effect += prod
            else:
                indirect_effect += prod

            pathways.append(
                CausalPathwayItem(
                    path_id=f"scm-path-{idx + 1}",
                    nodes=list(path),
                    path_display=" -> ".join(path),
                    pathway_type="direct" if is_direct else "indirect_mediated",
                    edge_coefficients=[round(c, 6) for c in coefs],
                    path_contribution=round(prod, 6),
                    is_fully_directed=True,
                    note=(
                        f"Direct linear coefficient beta_{{{outcome},{treatment}}} = {prod:.4f}."
                        if is_direct
                        else f"Mediated path product ({' * '.join(f'{c:.4f}' for c in coefs)}) = {prod:.4f}."
                    ),
                )
            )

        total_effect = direct_effect + indirect_effect
        return pathways, round(total_effect, 6), round(direct_effect, 6), round(indirect_effect, 6)
