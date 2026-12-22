"""Decision Risk Assessment summarizing downside CI risk, harm exposure, extrapolation, and applicability."""

from __future__ import annotations

from typing import Any

from cif.schemas.decision_intelligence import DecisionProblemRequest, EvaluatedOptionResult


class RiskAssessor:
    """Evaluates explicit risk indicators without collapsing them into an arbitrary risk score."""

    @staticmethod
    def assess(
        options: list[EvaluatedOptionResult],
        request: DecisionProblemRequest,
    ) -> dict[str, Any]:
        downside_risk_options: list[str] = []
        high_harm_options: list[str] = []
        extrapolation_options: list[str] = []
        population_mismatch_options: list[str] = []

        for opt in options:
            if opt.is_baseline:
                continue
            if opt.utility_ci_lower is not None and opt.utility_ci_lower < 0.0:
                downside_risk_options.append(opt.option_id)
            if (
                request.constraints.max_acceptable_harm is not None
                and opt.expected_harm is not None
                and opt.expected_harm > request.constraints.max_acceptable_harm
            ):
                high_harm_options.append(opt.option_id)
            if opt.extrapolation_detected:
                extrapolation_options.append(opt.option_id)
            if not opt.population_applicable:
                population_mismatch_options.append(opt.option_id)

        return {
            "downside_utility_ci_below_zero_options": downside_risk_options,
            "harm_threshold_exceeded_options": high_harm_options,
            "extrapolation_risk_options": extrapolation_options,
            "population_mismatch_options": population_mismatch_options,
            "risk_aversion_penalty_applied": request.utility.risk_aversion_penalty,
            "risk_disclaimer": (
                "Downside intervals reflect statistical estimation uncertainty only and do NOT capture "
                "unmeasured confounding or structural graph misspecification."
            ),
        }
