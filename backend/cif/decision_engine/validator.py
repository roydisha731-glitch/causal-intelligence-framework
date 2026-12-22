"""Pre-evaluation validation for Stage 12 Decision Intelligence problems."""

from __future__ import annotations

from cif.causal_estimation.service import CausalEffectEstimationService
from cif.causal_identification.service import CausalIdentificationService
from cif.counterfactual_engine.service import CounterfactualInterventionService
from cif.domain_adapters import DomainAdapterRegistry
from cif.evidence_check.service import EvidenceCheckService
from cif.reliability.service import ReliabilityService
from cif.schemas.decision_intelligence import (
    CostSourceType,
    DecisionProblemRequest,
    DecisionValidationReport,
    OptimizationObjective,
)


class DecisionValidator:
    """Validates decision specifications, upstream artifact references, costs, and domain safety constraints."""

    def validate(
        self,
        request: DecisionProblemRequest,
        *,
        domain_registry: DomainAdapterRegistry,
        identification_service: CausalIdentificationService,
        estimation_service: CausalEffectEstimationService,
        counterfactual_service: CounterfactualInterventionService,
        reliability_service: ReliabilityService,
        evidence_service: EvidenceCheckService,
    ) -> DecisionValidationReport:
        errors: list[str] = []
        warnings: list[str] = []
        missing_info: list[str] = []
        domain_flags: list[str] = []

        # 1. Domain adapter compatibility & prohibited interventions check
        adapter = domain_registry.get(request.domain_type)
        prohibited = {p.lower() for p in adapter.get_prohibited_interventions()}
        prohibited |= {p.lower() for p in request.constraints.custom_prohibited_interventions}

        baseline_options = [o for o in request.options if o.is_baseline]
        if len(baseline_options) == 0:
            warnings.append(
                "No explicit baseline/no-intervention option marked (is_baseline=True); "
                "incremental comparisons require a clearly identified baseline alternative."
            )
        elif len(baseline_options) > 1:
            errors.append("At most one option may be marked is_baseline=True.")

        # 2. Check categorical outcome compatibility
        if request.outcome_type == "categorical":
            errors.append(
                "Unsupported outcome_type='categorical': current Stage 7/8 causal estimators and "
                "linear/cost-benefit utility functions require numeric or binary (0/1) outcomes."
            )

        # 3. Validate upstream references if provided
        if request.identification_id:
            try:
                ident = identification_service.get_result(request.identification_id)
                if not ident.is_identifiable:
                    warnings.append(
                        f"Referenced Stage 6 identification '{ident.identification_id}' is NOT identifiable "
                        f"(status={ident.status.value}); Stage 13 abstention will block recommendations."
                    )
            except Exception as exc:
                errors.append(f"Invalid identification_id '{request.identification_id}': {exc}")

        if request.reliability_id:
            try:
                rel = reliability_service.get_result(request.reliability_id)
                if rel.overall_status.value == "unreliable":
                    warnings.append(
                        f"Referenced Stage 10 reliability '{rel.reliability_id}' has status='unreliable'."
                    )
            except Exception as exc:
                errors.append(f"Invalid reliability_id '{request.reliability_id}': {exc}")

        if request.evidence_id:
            try:
                ev = evidence_service.get_result(request.evidence_id)
                if ev.overall_status.value == "contradictory_evidence":
                    warnings.append(
                        f"Referenced Stage 11 evidence '{ev.evidence_id}' has status='contradictory_evidence'."
                    )
            except Exception as exc:
                errors.append(f"Invalid evidence_id '{request.evidence_id}': {exc}")

        # 4. Option-level checks (artifacts, domain prohibitions, missing costs, population match)
        for opt in request.options:
            if opt.intervention_variable and opt.intervention_variable.lower() in prohibited:
                domain_flags.append(
                    f"Option '{opt.option_id}' targets prohibited intervention variable "
                    f"'{opt.intervention_variable}' under domain '{request.domain_type.value}'."
                )

            if opt.estimation_id:
                try:
                    estimation_service.get_result(opt.estimation_id)
                except Exception as exc:
                    errors.append(
                        f"Option '{opt.option_id}' references missing estimation_id '{opt.estimation_id}': {exc}"
                    )

            if opt.counterfactual_run_id:
                try:
                    counterfactual_service.get_run(opt.counterfactual_run_id)
                except Exception as exc:
                    errors.append(
                        f"Option '{opt.option_id}' references missing counterfactual_run_id "
                        f"'{opt.counterfactual_run_id}': {exc}"
                    )

            if not opt.is_baseline and not opt.estimation_id and not opt.counterfactual_run_id:
                missing_info.append(
                    f"Option '{opt.option_id}' has neither a Stage 7 estimation_id nor a Stage 8 counterfactual_run_id."
                )

            has_cost = opt.direct_cost is not None or opt.indirect_cost is not None
            if has_cost and opt.cost_source == CostSourceType.UNAVAILABLE:
                warnings.append(
                    f"Option '{opt.option_id}' supplies numerical cost without cost_source provenance; "
                    "please specify measured, user_supplied_estimate, or hypothetical_assumption."
                )
            if not has_cost and not opt.is_baseline:
                if (
                    request.utility.require_explicit_costs
                    or request.utility.utility_type == "cost_benefit"
                    or request.optimization_objective
                    == OptimizationObjective.MINIMIZE_EXPECTED_COST_UNDER_BENEFIT_CONSTRAINT
                ):
                    missing_info.append(
                        f"Option '{opt.option_id}' is missing explicit cost data required for "
                        f"{request.utility.utility_type}/{request.optimization_objective.value}."
                    )

            if not opt.population_matches_source_study:
                warnings.append(
                    f"Option '{opt.option_id}' flagged population_matches_source_study=False "
                    "(transportability/applicability assumption unverified)."
                )

        # 5. MCDA weights sanity
        if request.utility.utility_type == "mcda" and not request.utility.mcda_weights:
            missing_info.append(
                "MCDA utility_type selected without explicit utility.mcda_weights; "
                "CIF will not silently fabricate stakeholder weights."
            )
        if any(w < 0 for w in request.utility.mcda_weights.values()):
            errors.append("All utility.mcda_weights must be non-negative.")

        valid = len(errors) == 0
        eligible = valid and len(domain_flags) == 0
        return DecisionValidationReport(
            valid=valid,
            eligible=eligible,
            errors=errors,
            warnings=warnings,
            missing_information=missing_info,
            domain_constraint_flags=domain_flags,
        )
