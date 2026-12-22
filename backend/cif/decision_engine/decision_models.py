"""Internal typed extraction helpers bridging Stage 7 estimation and Stage 8 intervention/counterfactual artifacts."""

from __future__ import annotations

from dataclasses import dataclass, field

from cif.causal_estimation.service import CausalEffectEstimationService
from cif.counterfactual_engine.service import CounterfactualInterventionService
from cif.schemas.causal_estimation import EstimationStatus
from cif.schemas.counterfactual import CounterfactualResultRecord, InterventionResultRecord
from cif.schemas.decision_intelligence import (
    InterventionOptionSpec,
    OutcomeDirection,
)


@dataclass
class ExtractedCausalOptionEvidence:
    """Extracted causal quantities for a single decision option from Stage 7/8 artifacts."""

    expected_outcome: float | None = None
    baseline_outcome: float | None = None
    estimated_effect: float | None = None
    oriented_benefit: float | None = None
    effect_estimand: str | None = None
    effect_se: float | None = None
    ci_lower: float | None = None
    ci_upper: float | None = None
    extrapolation_detected: bool = False
    support_warnings: list[str] = field(default_factory=list)
    source_artifact_ids: list[str] = field(default_factory=list)
    assumptions: list[str] = field(default_factory=list)


def extract_option_causal_evidence(
    option: InterventionOptionSpec,
    *,
    desired_direction: OutcomeDirection,
    estimation_service: CausalEffectEstimationService,
    counterfactual_service: CounterfactualInterventionService,
) -> ExtractedCausalOptionEvidence:
    """Extract causal effect and uncertainty strictly from persisted Stage 7/8 artifacts (never fabricated)."""
    ev = ExtractedCausalOptionEvidence()
    sign = 1.0 if desired_direction == OutcomeDirection.MAXIMIZE else -1.0

    if option.is_baseline:
        ev.baseline_outcome = option.baseline_outcome_reference
        ev.expected_outcome = option.baseline_outcome_reference
        ev.estimated_effect = 0.0
        ev.oriented_benefit = 0.0
        ev.effect_estimand = "baseline_no_intervention_reference"
        ev.effect_se = 0.0
        ev.ci_lower = 0.0
        ev.ci_upper = 0.0
        ev.assumptions.append("Baseline/no-intervention option serves as reference (effect = 0.0 relative to status quo).")
        return ev

    # Prefer Stage 8 intervention/counterfactual artifact when explicitly linked
    if option.counterfactual_run_id:
        run = counterfactual_service.get_run(option.counterfactual_run_id)
        ev.source_artifact_ids.append(run.run_id)
        if isinstance(run, InterventionResultRecord):
            ev.baseline_outcome = round(float(run.baseline_outcome_mean), 6)
            ev.expected_outcome = round(float(run.intervened_outcome_mean), 6)
            ev.estimated_effect = round(float(run.outcome_difference), 6)
            ev.oriented_benefit = round(sign * float(run.outcome_difference), 6)
            ev.effect_estimand = f"do({run.interventions}) population intervention difference"
            ev.effect_se = (
                round(float(run.uncertainty.standard_error), 6)
                if run.uncertainty.standard_error is not None
                else None
            )
            ev.ci_lower = (
                round(float(run.uncertainty.ci_lower), 6)
                if run.uncertainty.ci_lower is not None
                else None
            )
            ev.ci_upper = (
                round(float(run.uncertainty.ci_upper), 6)
                if run.uncertainty.ci_upper is not None
                else None
            )
            ev.extrapolation_detected = bool(run.diagnostics.extrapolation_detected)
            if ev.extrapolation_detected:
                ev.support_warnings.append(
                    f"Stage 8 intervention '{run.run_id}' flagged out-of-range extrapolation beyond observed support."
                )
            ev.assumptions.extend([a.description for a in run.assumptions[:4]])
        elif isinstance(run, CounterfactualResultRecord):
            ev.baseline_outcome = round(float(run.factual_observed_outcome), 6)
            ev.expected_outcome = round(float(run.counterfactual_outcome), 6)
            ev.estimated_effect = round(float(run.individual_difference), 6)
            ev.oriented_benefit = round(sign * float(run.individual_difference), 6)
            ev.effect_estimand = f"Individual counterfactual difference under do({run.interventions})"
            ev.effect_se = (
                round(float(run.uncertainty.standard_error), 6)
                if run.uncertainty.standard_error is not None
                else None
            )
            ev.ci_lower = (
                round(float(run.uncertainty.ci_lower), 6)
                if run.uncertainty.ci_lower is not None
                else None
            )
            ev.ci_upper = (
                round(float(run.uncertainty.ci_upper), 6)
                if run.uncertainty.ci_upper is not None
                else None
            )
            ev.extrapolation_detected = bool(run.diagnostics.extrapolation_detected)
            ev.support_warnings.append(
                "Counterfactual artifact represents an individual unit under linear SCM abduction, "
                "not a population average treatment effect."
            )
            ev.assumptions.extend([a.description for a in run.assumptions[:4]])

    # Also consume Stage 7 causal effect estimation artifact when linked
    if option.estimation_id:
        est = estimation_service.get_result(option.estimation_id)
        ev.source_artifact_ids.append(est.estimation_id)
        if est.status != EstimationStatus.ESTIMATED_UNDER_ASSUMPTIONS:
            ev.support_warnings.append(
                f"Stage 7 estimation '{est.estimation_id}' did not complete cleanly (status={est.status.value})."
            )
        else:
            use_att = option.estimand_preference == "att" and est.att.supported and est.att.estimate is not None
            qty = est.att if use_att else est.ate
            if ev.estimated_effect is None and qty.estimate is not None:
                ev.estimated_effect = round(float(qty.estimate), 6)
                ev.oriented_benefit = round(sign * float(qty.estimate), 6)
                ev.effect_estimand = f"{'ATT' if use_att else 'ATE'} ({est.estimator.value})"
                ev.effect_se = round(float(qty.standard_error), 6) if qty.standard_error is not None else None
                ev.ci_lower = round(float(qty.ci_lower), 6) if qty.ci_lower is not None else None
                ev.ci_upper = round(float(qty.ci_upper), 6) if qty.ci_upper is not None else None
                if option.baseline_outcome_reference is not None:
                    ev.baseline_outcome = option.baseline_outcome_reference
                    ev.expected_outcome = round(option.baseline_outcome_reference + float(qty.estimate), 6)
            if est.diagnostics.propensity_overlap.positivity_adequate is False:
                ev.extrapolation_detected = True
                ev.support_warnings.append(
                    f"Stage 7 estimation '{est.estimation_id}' reported a positivity/overlap violation."
                )
            ev.assumptions.extend([a.description for a in est.assumptions[:4]])

    if not option.population_matches_source_study:
        ev.support_warnings.append(
            "Target decision population differs from source study cohort; external validity / transportability is unverified."
        )

    return ev
