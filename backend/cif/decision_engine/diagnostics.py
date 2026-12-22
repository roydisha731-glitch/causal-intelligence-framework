"""Diagnostics builder for Stage 12 Decision Intelligence artifacts."""

from __future__ import annotations

from cif.schemas.decision_intelligence import (
    DecisionDiagnosticsReport,
    EvaluatedOptionResult,
    WeightSensitivityEntry,
)


class DecisionDiagnosticsBuilder:
    """Summarizes feasibility, missing data, extrapolation, applicability, and weight sensitivity."""

    @staticmethod
    def build(
        evaluated_options: list[EvaluatedOptionResult],
        weight_sensitivity: list[WeightSensitivityEntry],
        upstream_warnings: list[str],
    ) -> DecisionDiagnosticsReport:
        feasible_cnt = sum(1 for o in evaluated_options if o.feasible)
        infeasible_cnt = len(evaluated_options) - feasible_cnt
        missing_costs = [o.option_id for o in evaluated_options if not o.is_baseline and o.total_cost is None]
        missing_causal = [o.option_id for o in evaluated_options if not o.is_baseline and o.estimated_effect is None]
        extrap = [o.option_id for o in evaluated_options if o.extrapolation_detected]
        pop_mismatch = [o.option_id for o in evaluated_options if not o.population_applicable]
        sensitive_w = any(w.rank_changed_from_baseline for w in weight_sensitivity)

        notes: list[str] = []
        if missing_costs:
            notes.append(f"Explicit costs unavailable for option(s): {', '.join(missing_costs)} (not fabricated).")
        if missing_causal:
            notes.append(f"Causal effect estimates missing for option(s): {', '.join(missing_causal)}.")
        if sensitive_w:
            notes.append("Top-ranked option changed under weight sensitivity perturbations.")
        if feasible_cnt == 0:
            notes.append("Decision problem is infeasible under declared constraints.")

        return DecisionDiagnosticsReport(
            feasible_options_count=feasible_cnt,
            infeasible_options_count=infeasible_cnt,
            missing_cost_options=missing_costs,
            missing_causal_evidence_options=missing_causal,
            extrapolation_flagged_options=extrap,
            population_mismatch_options=pop_mismatch,
            ranking_sensitive_to_weights=sensitive_w,
            upstream_warnings_propagated=upstream_warnings,
            quality_notes=notes,
        )
