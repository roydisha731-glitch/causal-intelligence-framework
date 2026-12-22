"""Structural Causal Model (SCM) Builder.

Constructs a DAG-consistent Linear Additive-Noise SCM in topological order,
fitting X_i = f_i(PA_i, U_i) for every observed node while preserving exact
residuals and parent-graph consistency.
"""

from __future__ import annotations

from dataclasses import dataclass

import networkx as nx
import numpy as np
import pandas as pd

from cif.counterfactual_engine.structural_equations import (
    LinearAdditiveNoiseEquation,
    LogisticBinaryStructuralEquation,
    StructuralEquationModel,
)
from cif.schemas.causal_discovery import CandidateCausalGraph, StandardEdgeType
from cif.schemas.common import MissingDataPolicy
from cif.schemas.counterfactual import SCMConfig, SCMMethodId, SCMModelRecord


@dataclass
class FittedSCM:
    """In-memory executable SCM bundle paired with its immutable SCMModelRecord."""

    record: SCMModelRecord
    graph: nx.DiGraph
    topological_order: list[str]
    equations: dict[str, StructuralEquationModel]
    fitted_df: pd.DataFrame


class SCMBuilder:
    """Builds and fits structural equations in topological order from a validated DAG and dataset."""

    @staticmethod
    def build_dag(graph: CandidateCausalGraph) -> tuple[nx.DiGraph, list[str]]:
        dg = nx.DiGraph()
        for node in graph.nodes:
            if not node.is_latent:
                dg.add_node(node.node_id)
        for edge in graph.edges:
            if edge.edge_type == StandardEdgeType.DIRECTED:
                dg.add_edge(edge.source, edge.target)
        topo = list(nx.topological_sort(dg))
        return dg, topo

    @staticmethod
    def _is_binary_series(series: pd.Series) -> bool:
        vals = series.dropna().to_numpy(dtype=float)
        if len(vals) == 0:
            return False
        uniq = sorted(float(v) for v in np.unique(vals))
        return uniq == [0.0, 1.0]

    def fit_equations(
        self,
        graph: CandidateCausalGraph,
        df: pd.DataFrame,
        config: SCMConfig,
    ) -> tuple[nx.DiGraph, list[str], dict[str, StructuralEquationModel], pd.DataFrame, int]:
        dg, topo = self.build_dag(graph)
        sub_raw = df[topo].copy()

        rows_dropped = 0
        if config.missing_data_policy == MissingDataPolicy.COMPLETE_CASE_EXPLICIT:
            clean_df = sub_raw.dropna().reset_index(drop=True)
            rows_dropped = int(len(sub_raw) - len(clean_df))
        else:
            clean_df = sub_raw.reset_index(drop=True)

        equations: dict[str, StructuralEquationModel] = {}
        for var in topo:
            parents = sorted(dg.predecessors(var))
            if config.method == SCMMethodId.MIXED_LINEAR_LOGISTIC and self._is_binary_series(clean_df[var]):
                eq: StructuralEquationModel = LogisticBinaryStructuralEquation(variable=var, parents=parents)
            else:
                eq = LinearAdditiveNoiseEquation(variable=var, parents=parents)
            eq.fit(clean_df)
            equations[var] = eq

        return dg, topo, equations, clean_df, rows_dropped
