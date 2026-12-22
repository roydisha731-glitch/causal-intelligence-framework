"""Graph and CPDAG Admissible-Orientation Robustness Evaluator (Stage 11, Section 11).

Consumes Stage 4/5 CandidateCausalGraph and Stage 6 AdjustmentSetFinder:
- Evaluates admissible acyclic DAG extensions of unresolved CPDAG edges up to safe limits
- Checks how valid backdoor adjustment sets (and optional linear-adjustment ATEs) vary across orientations
- NEVER forces an unresolved edge orientation or invents latent variables
- Reports explicit truncated/incomplete status when enumeration exceeds `max_orientations`
"""

from __future__ import annotations

from itertools import product
from typing import Any

import networkx as nx
import numpy as np
import pandas as pd
import statsmodels.api as sm

from cif.causal_identification.adjustment_finder import AdjustmentSetFinder
from cif.schemas.causal_discovery import CandidateCausalGraph, GraphStructureType
from cif.schemas.evidence import (
    EvidenceFinding,
    EvidenceStatus,
    GraphRobustnessRequest,
)


class GraphRobustnessEvaluator:
    """Evaluates causal adjustment-set and effect sensitivity across admissible CPDAG orientations."""

    def __init__(self, adjustment_finder: AdjustmentSetFinder | None = None) -> None:
        self._finder = adjustment_finder or AdjustmentSetFinder()

    @staticmethod
    def _quick_linear_ate(df: pd.DataFrame, treatment: str, outcome: str, adj: list[str]) -> float | None:
        cols = [treatment, outcome, *adj]
        sub = df[cols].dropna()
        if len(sub) < 15:
            return None
        try:
            X = sm.add_constant(sub[[treatment, *adj]].astype(float), has_constant="add")
            y = sub[outcome].astype(float)
            fit = sm.OLS(y, X).fit()
            val = float(fit.params[treatment])
            return round(val, 6) if np.isfinite(val) else None
        except Exception:
            return None

    def evaluate(
        self,
        request: GraphRobustnessRequest,
        graph: CandidateCausalGraph,
        df: pd.DataFrame,
    ) -> tuple[dict[str, Any], EvidenceFinding, list[str]]:
        dg_base, latent_nodes, unresolved = self._finder.build_directed_graph(graph)
        available_cols = set(df.columns)
        warnings: list[str] = []

        if request.treatment not in dg_base.nodes or request.outcome not in dg_base.nodes:
            finding = EvidenceFinding(
                dimension="graph_robustness",
                test_or_method="graph_cpdag_orientation_robustness",
                input_artifact_references=[graph.graph_id],
                status=EvidenceStatus.NOT_EVALUABLE,
                severity="warning",
                interpretation=(
                    f"Treatment '{request.treatment}' or outcome '{request.outcome}' is not present in graph '{graph.graph_id}'."
                ),
            )
            return {"graph_id": graph.graph_id, "error": "missing_nodes"}, finding, warnings

        n_unresolved = len(unresolved)
        total_combos = 2 ** n_unresolved if n_unresolved <= 20 else (2 ** 20)
        truncated = (n_unresolved > 20) or (total_combos > request.max_orientations)

        orientations_evaluated: list[dict[str, Any]] = []
        unique_adj_sets: set[tuple[str, ...]] = set()
        implied_ates: list[float] = []
        identifiable_count = 0

        if n_unresolved == 0:
            # Fully directed graph: evaluate single DAG directly (still mark unvalidated candidate caveats)
            if nx.is_directed_acyclic_graph(dg_base):
                cands = self._finder.find_backdoor_adjustment_sets(
                    dg_base,
                    request.treatment,
                    request.outcome,
                    latent_nodes=latent_nodes,
                    available_columns=available_cols,
                )
                is_id = len(cands) > 0
                if is_id:
                    identifiable_count = 1
                rec_set = sorted(cands[0].variables) if cands else None
                if rec_set is not None:
                    unique_adj_sets.add(tuple(rec_set))
                ate = (
                    self._quick_linear_ate(df, request.treatment, request.outcome, rec_set)
                    if (is_id and rec_set is not None and request.reestimate_effects)
                    else None
                )
                if ate is not None:
                    implied_ates.append(ate)
                orientations_evaluated.append(
                    {
                        "orientation_index": 0,
                        "edge_orientations": [],
                        "is_identifiable": is_id,
                        "minimal_adjustment_set": rec_set,
                        "implied_linear_ate": ate,
                    }
                )
        else:
            # Enumerate admissible acyclic orientations up to max_orientations
            checked = 0
            for combo in product((0, 1), repeat=min(n_unresolved, 20)):
                if checked >= request.max_orientations:
                    truncated = True
                    break
                cand_dg = dg_base.copy()
                edge_labels: list[str] = []
                for (u, v), direction in zip(unresolved[:20], combo):
                    if direction == 0:
                        cand_dg.add_edge(u, v)
                        edge_labels.append(f"{u} -> {v}")
                    else:
                        cand_dg.add_edge(v, u)
                        edge_labels.append(f"{v} -> {u}")
                if not nx.is_directed_acyclic_graph(cand_dg):
                    continue
                checked += 1
                cands = self._finder.find_backdoor_adjustment_sets(
                    cand_dg,
                    request.treatment,
                    request.outcome,
                    latent_nodes=latent_nodes,
                    available_columns=available_cols,
                )
                is_id = len(cands) > 0
                if is_id:
                    identifiable_count += 1
                rec_set = sorted(cands[0].variables) if cands else None
                if rec_set is not None:
                    unique_adj_sets.add(tuple(rec_set))
                ate = (
                    self._quick_linear_ate(df, request.treatment, request.outcome, rec_set)
                    if (is_id and rec_set is not None and request.reestimate_effects)
                    else None
                )
                if ate is not None:
                    implied_ates.append(ate)
                orientations_evaluated.append(
                    {
                        "orientation_index": checked,
                        "edge_orientations": edge_labels,
                        "is_identifiable": is_id,
                        "minimal_adjustment_set": rec_set,
                        "implied_linear_ate": ate,
                    }
                )

        sign_flip = len({int(np.sign(a)) for a in implied_ates if a != 0.0}) > 1
        ate_range = [round(min(implied_ates), 6), round(max(implied_ates), 6)] if implied_ates else None
        unique_conclusion = (
            n_unresolved == 0
            or (
                not truncated
                and len(orientations_evaluated) > 0
                and identifiable_count == len(orientations_evaluated)
                and len(unique_adj_sets) == 1
            )
        )

        if truncated:
            warnings.append(
                f"CPDAG orientation search reached safe limit (max_orientations={request.max_orientations}) with "
                f"{n_unresolved} unresolved edge(s); evaluation is INCOMPLETE and cannot rule out conflicting orientations."
            )

        if len(orientations_evaluated) == 0:
            status = EvidenceStatus.NOT_EVALUABLE
            severity = "critical"
            interp = f"Graph '{graph.graph_id}' yielded zero admissible acyclic DAG orientations."
        elif sign_flip:
            status = EvidenceStatus.CONTRADICTORY_EVIDENCE
            severity = "critical"
            interp = (
                f"Admissible CPDAG orientations imply opposite-sign causal effects (ATE range {ate_range}); "
                "graph does NOT identify a unique causal conclusion."
            )
        elif truncated:
            status = EvidenceStatus.INSUFFICIENT_EVIDENCE
            severity = "warning"
            interp = (
                f"Evaluated {len(orientations_evaluated)} admissible orientation(s) before reaching safe truncation limit; "
                "exhaustive orientation robustness is incomplete."
            )
        elif n_unresolved > 0 and (identifiable_count < len(orientations_evaluated) or len(unique_adj_sets) > 1):
            status = EvidenceStatus.SENSITIVE_TO_ASSUMPTIONS
            severity = "warning"
            interp = (
                f"CPDAG has {n_unresolved} unresolved edge(s): across {len(orientations_evaluated)} admissible "
                f"orientations, {identifiable_count} are identifiable with {len(unique_adj_sets)} distinct adjustment "
                f"set(s) (ATE range={ate_range}). Unresolved orientations alter the causal conclusion."
            )
        else:
            status = EvidenceStatus.SUPPORTS_WITH_CAVEATS
            severity = "info"
            interp = (
                f"Adjustment set is invariant across all {len(orientations_evaluated)} evaluated admissible "
                f"orientation(s) (unique_sets={len(unique_adj_sets)}, ATE range={ate_range}). "
                "Caveat: candidate graph is NOT a validated causal model and remains dependent on causal sufficiency, "
                "Markov, and faithfulness assumptions."
            )

        payload: dict[str, Any] = {
            "graph_id": graph.graph_id,
            "graph_structure_type": graph.structure_type.value,
            "is_validated_causal_model": False,
            "unresolved_edge_count": n_unresolved,
            "admissible_orientations_evaluated": len(orientations_evaluated),
            "enumeration_truncated": truncated,
            "identifiable_orientations_count": identifiable_count,
            "distinct_adjustment_sets_count": len(unique_adj_sets),
            "unique_conclusion_identified": unique_conclusion,
            "implied_ate_range": ate_range,
            "sign_flip_across_orientations": sign_flip,
            "orientations": orientations_evaluated,
            "graph_assumptions_note": (
                "Conclusions remain conditional on causal sufficiency (no unmeasured confounders), Markov, and "
                "faithfulness assumptions. Unresolved CPDAG edges are NEVER silently forced into one DAG."
            ),
        }
        finding = EvidenceFinding(
            dimension="graph_robustness",
            test_or_method="graph_cpdag_orientation_robustness",
            input_artifact_references=[graph.graph_id],
            status=status,
            result={
                "unresolved_edge_count": n_unresolved,
                "orientations_evaluated": len(orientations_evaluated),
                "truncated": truncated,
                "unique_conclusion": unique_conclusion,
                "implied_ate_range": ate_range,
            },
            evidence={"distinct_adjustment_sets": [list(s) for s in sorted(unique_adj_sets)]},
            assumptions=["Causal sufficiency, Markov condition, and faithfulness on the candidate graph."],
            limitations=[
                "Candidate discovered graphs are NEVER validated causal models.",
                "Does not invent or test omitted latent variables.",
            ],
            severity=severity,
            interpretation=interp,
        )
        return payload, finding, warnings
