"""Standardized Candidate Causal Graph Builder (Task 5).

Translates raw `causal-learn` adjacency matrices into CIF's standardized CandidateCausalGraph:
- Preserves undirected and partially directed/unresolved orientations honestly.
- Separates user-specified required edges (`EdgeOrigin.USER_DOMAIN_KNOWLEDGE`) from
  algorithm-generated candidate edges (`EdgeOrigin.ALGORITHM_CANDIDATE`).
- Enforces forbidden and temporal-tier constraints transparently with audit metadata.
"""

from __future__ import annotations

import uuid
from typing import Any

from cif.causal_discovery.algorithm_registry import RawDiscoveryOutput
from cif.schemas.causal_discovery import (
    CandidateCausalGraph,
    CandidateGraphEdge,
    CandidateGraphNode,
    DiscoveryConfig,
    EdgeOrientationStatus,
    EdgeOrigin,
    GraphStructureType,
    StandardEdgeType,
)
from cif.schemas.dataset import DatasetMetadata, FeatureDataType, FeatureRole


class CausalGraphBuilder:
    """Constructs standardized CandidateCausalGraph artifacts from raw discovery matrices."""

    def build(
        self,
        *,
        raw_output: RawDiscoveryOutput,
        dataset_metadata: DatasetMetadata,
        config: DiscoveryConfig,
        stability_map: dict[tuple[str, str, str], float] | None = None,
        graph_id: str | None = None,
    ) -> CandidateCausalGraph:
        resolved_graph_id = graph_id or f"cg-{uuid.uuid4().hex[:8]}"
        dk = config.domain_knowledge

        feature_lookup = {f.name: f for f in dataset_metadata.features}
        var_to_tier: dict[str, int] = {
            var: tier.tier for tier in dk.temporal_tiers for var in tier.variables
        }

        nodes: list[CandidateGraphNode] = []
        for var in raw_output.variables:
            feat = feature_lookup.get(var)
            role = dk.variable_roles.get(
                var,
                feat.role if feat is not None else FeatureRole.UNASSIGNED,
            )
            if var in dk.potential_confounders and role == FeatureRole.UNASSIGNED:
                role = FeatureRole.CONFOUNDER

            nodes.append(
                CandidateGraphNode(
                    node_id=var,
                    feature_name=var,
                    data_type=feat.data_type if feat is not None else FeatureDataType.CONTINUOUS,
                    variable_role=role,
                    source_dataset=config.dataset_id,
                    domain_type=dataset_metadata.domain.domain_type,
                    temporal_tier=var_to_tier.get(var),
                    is_latent=False,
                    domain_metadata={
                        "adapter_id": dataset_metadata.domain.adapter_id,
                        "decision_stakes": dataset_metadata.domain.decision_stakes.value,
                        "dataset_version": config.dataset_version,
                    },
                )
            )

        required_lookup = {(e.source, e.target): e.rationale for e in dk.required_edges}
        forbidden_set = {(e.source, e.target) for e in dk.forbidden_edges}

        adj = raw_output.adjacency_matrix
        variables = raw_output.variables
        n = len(variables)

        edges: list[CandidateGraphEdge] = []
        handled_required: set[tuple[str, str]] = set()
        edge_counter = 0

        def _is_temporally_forbidden(src: str, tgt: str) -> bool:
            return src in var_to_tier and tgt in var_to_tier and var_to_tier[src] > var_to_tier[tgt]

        def _lookup_stability(src: str, tgt: str, etype: StandardEdgeType) -> float | None:
            if not stability_map:
                return None
            if etype in (StandardEdgeType.UNDIRECTED, StandardEdgeType.UNRESOLVED):
                a, b = sorted((src, tgt))
                return stability_map.get((a, b, etype.value))
            return stability_map.get((src, tgt, etype.value))

        for i in range(n):
            for j in range(i + 1, n):
                u = variables[i]
                v = variables[j]
                # causal-learn GeneralGraph convention:
                # adj[j, i] == 1 and adj[i, j] == -1 => u -> v
                # adj[i, j] == 1 and adj[j, i] == -1 => v -> u
                # adj[i, j] == -1 and adj[j, i] == -1 => u --- v (undirected)
                # adj[i, j] == 1 and adj[j, i] == 1 => u <-> v (unresolved bidirected)
                # 2 denotes circle endpoint (partially directed o-> or o-o)
                a_ij = int(adj[i, j])
                a_ji = int(adj[j, i])
                if a_ij == 0 and a_ji == 0:
                    continue

                edge_spec = self._decode_pair(
                    u=u,
                    v=v,
                    a_ij=a_ij,
                    a_ji=a_ji,
                    forbidden_set=forbidden_set,
                    is_temporally_forbidden=_is_temporally_forbidden,
                )
                if edge_spec is None:
                    continue

                src, tgt, edge_type, orientation_status, constrained_note = edge_spec
                edge_counter += 1

                is_user_req = edge_type == StandardEdgeType.DIRECTED and (src, tgt) in required_lookup
                if is_user_req:
                    handled_required.add((src, tgt))
                    origin = EdgeOrigin.USER_DOMAIN_KNOWLEDGE
                    discovery_method = f"user_domain_knowledge (also present in {raw_output.method_label})"
                    meta: dict[str, Any] = {
                        "user_rationale": required_lookup[(src, tgt)],
                        "empirically_present": True,
                    }
                elif constrained_note:
                    origin = EdgeOrigin.ALGORITHM_CONSTRAINED
                    discovery_method = raw_output.method_label
                    meta = {"constraint_note": constrained_note}
                else:
                    origin = EdgeOrigin.ALGORITHM_CANDIDATE
                    discovery_method = raw_output.method_label
                    meta = {"raw_endpoints": [a_ij, a_ji]}

                edges.append(
                    CandidateGraphEdge(
                        edge_id=f"e-{edge_counter}",
                        source=src,
                        target=tgt,
                        edge_type=edge_type,
                        discovery_method=discovery_method,
                        origin=origin,
                        orientation_status=orientation_status,
                        stability_frequency=_lookup_stability(src, tgt, edge_type),
                        supporting_metadata=meta,
                    )
                )

        # Attach any user-specified required edges not already emitted by algorithm search
        for (src, tgt), rationale in required_lookup.items():
            if (src, tgt) in handled_required:
                continue
            edge_counter += 1
            edges.append(
                CandidateGraphEdge(
                    edge_id=f"e-{edge_counter}",
                    source=src,
                    target=tgt,
                    edge_type=StandardEdgeType.DIRECTED,
                    discovery_method="user_domain_knowledge",
                    origin=EdgeOrigin.USER_DOMAIN_KNOWLEDGE,
                    orientation_status=EdgeOrientationStatus.DIRECTED,
                    stability_frequency=None,
                    supporting_metadata={
                        "user_rationale": rationale,
                        "empirically_present": False,
                        "note": "Specified by domain expert; not independently emitted by algorithm search.",
                    },
                )
            )

        directed_cnt = sum(1 for e in edges if e.edge_type == StandardEdgeType.DIRECTED)
        undirected_cnt = sum(1 for e in edges if e.edge_type == StandardEdgeType.UNDIRECTED)
        partial_cnt = sum(1 for e in edges if e.edge_type == StandardEdgeType.PARTIALLY_DIRECTED)
        unresolved_cnt = sum(1 for e in edges if e.edge_type == StandardEdgeType.UNRESOLVED)
        user_cnt = sum(1 for e in edges if e.origin == EdgeOrigin.USER_DOMAIN_KNOWLEDGE)
        algo_cnt = len(edges) - user_cnt

        if undirected_cnt == 0 and partial_cnt == 0 and unresolved_cnt == 0:
            structure_type = GraphStructureType.DAG
        elif directed_cnt == 0 and partial_cnt == 0 and unresolved_cnt == 0:
            structure_type = GraphStructureType.UNDIRECTED
        else:
            structure_type = GraphStructureType.CPDAG_PARTIALLY_DIRECTED

        return CandidateCausalGraph(
            graph_id=resolved_graph_id,
            name=(
                config.graph_name.strip()
                if config.graph_name and config.graph_name.strip()
                else f"Candidate {config.algorithm.value.upper()} Graph ({config.dataset_id})"
            ),
            dataset_id=config.dataset_id,
            dataset_version=config.dataset_version,
            domain_type=dataset_metadata.domain.domain_type,
            structure_type=structure_type,
            nodes=nodes,
            edges=edges,
            directed_edge_count=directed_cnt,
            undirected_edge_count=undirected_cnt,
            partially_directed_edge_count=partial_cnt,
            unresolved_edge_count=unresolved_cnt,
            user_specified_edge_count=user_cnt,
            algorithm_candidate_edge_count=algo_cnt,
        )

    @staticmethod
    def _decode_pair(
        *,
        u: str,
        v: str,
        a_ij: int,
        a_ji: int,
        forbidden_set: set[tuple[str, str]],
        is_temporally_forbidden: Any,
    ) -> tuple[str, str, StandardEdgeType, EdgeOrientationStatus, str | None] | None:
        u_to_v_blocked = (u, v) in forbidden_set or is_temporally_forbidden(u, v)
        v_to_u_blocked = (v, u) in forbidden_set or is_temporally_forbidden(v, u)

        # u -> v
        if a_ji == 1 and a_ij == -1:
            if u_to_v_blocked:
                return None
            return (u, v, StandardEdgeType.DIRECTED, EdgeOrientationStatus.DIRECTED, None)

        # v -> u
        if a_ij == 1 and a_ji == -1:
            if v_to_u_blocked:
                return None
            return (v, u, StandardEdgeType.DIRECTED, EdgeOrientationStatus.DIRECTED, None)

        # Undirected u --- v (Markov equivalence)
        if a_ij == -1 and a_ji == -1:
            if u_to_v_blocked and v_to_u_blocked:
                return None
            if u_to_v_blocked and not v_to_u_blocked:
                return (
                    v,
                    u,
                    StandardEdgeType.DIRECTED,
                    EdgeOrientationStatus.DIRECTED,
                    f"Oriented {v} -> {u} because {u} -> {v} is forbidden/temporally disallowed.",
                )
            if v_to_u_blocked and not u_to_v_blocked:
                return (
                    u,
                    v,
                    StandardEdgeType.DIRECTED,
                    EdgeOrientationStatus.DIRECTED,
                    f"Oriented {u} -> {v} because {v} -> {u} is forbidden/temporally disallowed.",
                )
            return (
                u,
                v,
                StandardEdgeType.UNDIRECTED,
                EdgeOrientationStatus.UNDIRECTED_EQUIVALENCE,
                None,
            )

        # Bidirected / unresolved u <-> v
        if a_ij == 1 and a_ji == 1:
            if u_to_v_blocked and v_to_u_blocked:
                return None
            return (
                u,
                v,
                StandardEdgeType.UNRESOLVED,
                EdgeOrientationStatus.UNRESOLVED_BIDIRECTED,
                None,
            )

        # Partially directed (circle endpoints 2)
        if a_ji == 1 and a_ij == 2:
            if u_to_v_blocked:
                return None
            return (
                u,
                v,
                StandardEdgeType.PARTIALLY_DIRECTED,
                EdgeOrientationStatus.PARTIALLY_DIRECTED,
                None,
            )
        if a_ij == 1 and a_ji == 2:
            if v_to_u_blocked:
                return None
            return (
                v,
                u,
                StandardEdgeType.PARTIALLY_DIRECTED,
                EdgeOrientationStatus.PARTIALLY_DIRECTED,
                None,
            )

        # Circle-circle or other unresolved pattern
        if u_to_v_blocked and v_to_u_blocked:
            return None
        return (
            u,
            v,
            StandardEdgeType.PARTIALLY_DIRECTED,
            EdgeOrientationStatus.PARTIALLY_DIRECTED,
            None,
        )
