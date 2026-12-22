"""Transparent Multi-Criteria Decision Analysis (MCDA) & Weight Sensitivity Engine (Stage 12, Section 5.5).

Supports configurable weights across:
- expected_benefit (higher better)
- financial_cost (lower better)
- safety (higher better)
- feasibility (higher better)
- equity (higher better)
- operational_complexity (lower better)
- uncertainty (lower SE better)

Reports every criterion's exact contribution and runs weight sensitivity perturbations.
Never hides value judgments or claims rankings are universally optimal.
"""

from __future__ import annotations

from typing import Any

from cif.schemas.decision_intelligence import (
    EvaluatedOptionResult,
    InterventionOptionSpec,
    UtilitySpec,
    WeightSensitivityEntry,
)

CRITERION_DIRECTIONS: dict[str, str] = {
    "expected_benefit": "maximize",
    "financial_cost": "minimize",
    "safety": "maximize",
    "feasibility": "maximize",
    "equity": "maximize",
    "operational_complexity": "minimize",
    "uncertainty": "minimize",
}


class MCDAAnalyzer:
    """Computes transparent normalized MCDA scores, per-criterion contributions, and weight sensitivity."""

    @staticmethod
    def _raw_matrix(
        options: list[InterventionOptionSpec],
        evaluated: list[EvaluatedOptionResult],
    ) -> dict[str, dict[str, float | None]]:
        spec_by_id = {o.option_id: o for o in options}
        raw: dict[str, dict[str, float | None]] = {}
        for ev in evaluated:
            sp = spec_by_id[ev.option_id]
            raw[ev.option_id] = {
                "expected_benefit": ev.oriented_benefit,
                "financial_cost": ev.total_cost,
                "safety": sp.safety_score,
                "feasibility": sp.feasibility_score,
                "equity": sp.equity_score,
                "operational_complexity": sp.operational_complexity_score,
                "uncertainty": ev.effect_standard_error,
            }
        return raw

    @staticmethod
    def _normalize_column(
        values: dict[str, float | None],
        direction: str,
        method: str,
    ) -> dict[str, float | None]:
        present = [v for v in values.values() if v is not None]
        if not present:
            return {k: None for k in values}
        lo, hi = min(present), max(present)
        span = hi - lo
        out: dict[str, float | None] = {}
        for opt_id, val in values.items():
            if val is None:
                out[opt_id] = None
            elif method == "none":
                out[opt_id] = float(val) if direction == "maximize" else -float(val)
            else:
                if span <= 1e-12:
                    out[opt_id] = 1.0
                else:
                    norm = (val - lo) / span
                    out[opt_id] = round(norm if direction == "maximize" else (1.0 - norm), 6)
        return out

    def evaluate_mcda(
        self,
        options: list[InterventionOptionSpec],
        evaluated: list[EvaluatedOptionResult],
        utility: UtilitySpec,
    ) -> tuple[dict[str, float | None], dict[str, dict[str, float]], list[WeightSensitivityEntry], dict[str, Any]]:
        weights = {k: float(v) for k, v in utility.mcda_weights.items() if k in CRITERION_DIRECTIONS and v > 0}
        if not weights:
            return (
                {e.option_id: None for e in evaluated},
                {e.option_id: {} for e in evaluated},
                [],
                {
                    "mcda_executed": False,
                    "reason": "No explicit mcda_weights provided; CIF never silently invents MCDA stakeholder weights.",
                    "supported_criteria": list(CRITERION_DIRECTIONS.keys()),
                },
            )

        total_w = sum(weights.values())
        norm_weights = {k: w / total_w for k, w in weights.items()}
        raw = self._raw_matrix(options, evaluated)

        norm_by_crit: dict[str, dict[str, float | None]] = {}
        excluded_criteria: list[str] = []
        active_criteria: list[str] = []
        for crit in norm_weights:
            col = {opt_id: raw[opt_id].get(crit) for opt_id in raw}
            if all(v is None for v in col.values()):
                excluded_criteria.append(crit)
                continue
            active_criteria.append(crit)
            norm_by_crit[crit] = self._normalize_column(col, CRITERION_DIRECTIONS[crit], utility.normalization_method)

        if not active_criteria:
            return (
                {e.option_id: None for e in evaluated},
                {e.option_id: {} for e in evaluated},
                [],
                {
                    "mcda_executed": False,
                    "reason": "None of the weighted MCDA criteria had available data across options.",
                    "excluded_criteria": excluded_criteria,
                },
            )

        def _score_with_weights(w_map: dict[str, float]) -> tuple[dict[str, float | None], dict[str, dict[str, float]]]:
            scores: dict[str, float | None] = {}
            contribs: dict[str, dict[str, float]] = {}
            for ev in evaluated:
                oid = ev.option_id
                c_map: dict[str, float] = {}
                avail_w = 0.0
                weighted_sum = 0.0
                for crit in active_criteria:
                    nv = norm_by_crit[crit].get(oid)
                    if nv is not None and crit in w_map:
                        avail_w += w_map[crit]
                        term = w_map[crit] * nv
                        c_map[crit] = round(term, 6)
                        weighted_sum += term
                if avail_w > 0:
                    scores[oid] = round(weighted_sum / avail_w, 6)
                    # Normalize contributions to match final score scale
                    contribs[oid] = {k: round(v / avail_w, 6) for k, v in c_map.items()}
                else:
                    scores[oid] = None
                    contribs[oid] = {}
            return scores, contribs

        base_scores, base_contribs = _score_with_weights(norm_weights)
        base_ranking = [
            oid
            for oid, sc in sorted(
                ((oid, sc) for oid, sc in base_scores.items() if sc is not None),
                key=lambda x: x[1],
                reverse=True,
            )
        ]
        base_top = base_ranking[0] if base_ranking else None

        # Weight sensitivity analysis: +50% bump on each active criterion one-at-a-time + equal weights
        sensitivity_entries: list[WeightSensitivityEntry] = []
        if len(active_criteria) >= 2:
            scenarios: list[tuple[str, dict[str, float]]] = []
            eq_w = {c: 1.0 / len(active_criteria) for c in active_criteria}
            scenarios.append(("equal_weights_reference", eq_w))
            for crit in active_criteria:
                bumped = dict(norm_weights)
                bumped[crit] = bumped[crit] * 1.5
                s_tot = sum(bumped[c] for c in active_criteria)
                scenarios.append(
                    (
                        f"increase_{crit}_weight_50pct",
                        {c: round(bumped[c] / s_tot, 4) for c in active_criteria},
                    )
                )

            for scen_name, w_scen in scenarios:
                sc_map, _ = _score_with_weights(w_scen)
                rank_ord = [
                    oid
                    for oid, sc in sorted(
                        ((oid, sc) for oid, sc in sc_map.items() if sc is not None),
                        key=lambda x: x[1],
                        reverse=True,
                    )
                ]
                top_id = rank_ord[0] if rank_ord else None
                sensitivity_entries.append(
                    WeightSensitivityEntry(
                        scenario_name=scen_name,
                        perturbed_weights=w_scen,
                        top_option_id=top_id,
                        ranking_order=rank_ord,
                        rank_changed_from_baseline=(top_id != base_top),
                    )
                )

        summary: dict[str, Any] = {
            "mcda_executed": True,
            "normalization_method": utility.normalization_method,
            "normalized_weights": {k: round(v, 4) for k, v in norm_weights.items()},
            "active_criteria": active_criteria,
            "excluded_criteria_no_data": excluded_criteria,
            "criterion_directions": {c: CRITERION_DIRECTIONS[c] for c in active_criteria},
            "ranking_sensitive_to_weights": any(s.rank_changed_from_baseline for s in sensitivity_entries),
            "objectivity_disclaimer": (
                "MCDA rankings reflect explicit user-defined value judgments and normalization choices; "
                "they are NOT objective or universally optimal."
            ),
        }
        return base_scores, base_contribs, sensitivity_entries, summary
