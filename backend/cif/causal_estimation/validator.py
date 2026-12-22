"""Pre-Estimation Validator for Stage 7 Causal Effect Estimation."""

from __future__ import annotations

import numpy as np
import pandas as pd

from cif.causal_discovery.graph_validator import CausalGraphValidator
from cif.causal_discovery.temporal_guard import (
    audit_adjustment_set_validity,
    audit_graph_temporal_contradictions,
    audit_query_temporal_plausibility,
    get_prohibited_immutable_variables,
)
from cif.domain_adapters import DomainAdapterRegistry
from cif.schemas.causal_discovery import CandidateCausalGraph
from cif.schemas.causal_estimation import (
    EstimationConfig,
    EstimationValidationReport,
    EstimatorId,
)
from cif.schemas.causal_identification import (
    IdentificationMethodId,
    IdentificationResultRecord,
    IdentificationRevalidationSummary,
    Stage7EligibilityStatus,
)
from cif.schemas.common import MissingDataPolicy
from cif.schemas.dataset import DatasetMetadata

_ELIGIBILITY_LABELS: dict[Stage7EligibilityStatus, str] = {
    Stage7EligibilityStatus.VALIDATED_AND_ELIGIBLE: "Validated and eligible",
    Stage7EligibilityStatus.REQUIRES_REVALIDATION: "Requires revalidation",
    Stage7EligibilityStatus.REJECTED_TEMPORAL_VIOLATION: "Rejected: temporal violation",
    Stage7EligibilityStatus.REJECTED_INVALID_ADJUSTMENT_SET: "Rejected: invalid adjustment set",
    Stage7EligibilityStatus.REJECTED_DATASET_GRAPH_MISMATCH: "Rejected: dataset/graph mismatch",
    Stage7EligibilityStatus.REJECTED_NOT_IDENTIFIABLE: "Not identifiable",
    Stage7EligibilityStatus.REJECTED_UNSUPPORTED_METHOD: "Unsupported identification method",
}


def revalidate_identification_for_estimation(
    identification: IdentificationResultRecord,
    *,
    graph: CandidateCausalGraph | None = None,
    dataset_meta: DatasetMetadata | None = None,
    df: pd.DataFrame | None = None,
    domain_registry: DomainAdapterRegistry | None = None,
    adjustment_variables: list[str] | None = None,
) -> IdentificationRevalidationSummary:
    """Read-only live revalidation of a Stage 6 identification record against current CIF rules.

    Never mutates stored historical records on disk; evaluates dataset/graph ownership,
    temporal ordering, domain immutability, adjustment-set validity, and Stage 6 status.
    """
    ownership_violations: list[str] = []
    temporal_violations: list[str] = []
    adjustment_set_violations: list[str] = []
    graph_ambiguity_reasons: list[str] = []
    identification_failure_reasons: list[str] = []
    estimator_incompatibility_reasons: list[str] = []
    other_reasons: list[str] = []

    effective_graph = graph if graph is not None else identification.query.inline_graph

    # Capture graph ambiguity separately (partially directed CPDAG / undirected edges)
    if not identification.graph_is_fully_directed or (
        identification.cpdag_orientation_summary is not None
        and identification.cpdag_orientation_summary.has_unresolved_orientations
    ):
        if (
            identification.cpdag_orientation_summary is not None
            and identification.cpdag_orientation_summary.explanation
        ):
            graph_ambiguity_reasons.append(identification.cpdag_orientation_summary.explanation)
        else:
            graph_ambiguity_reasons.append(
                f"Candidate graph '{identification.graph_id}' is not a fully directed DAG "
                f"(structure='{identification.graph_structure_type.value}'); CIF does not silently orient unresolved edges."
            )

    # 1. Dataset and graph ownership verification
    if dataset_meta is None:
        ownership_violations.append(
            f"Dataset '{identification.dataset_id}' referenced by identification "
            f"'{identification.identification_id}' is not registered in the current session."
        )
    elif dataset_meta.dataset_id != identification.dataset_id:
        ownership_violations.append(
            f"Identification '{identification.identification_id}' belongs to dataset "
            f"'{identification.dataset_id}', which does not match resolved dataset '{dataset_meta.dataset_id}'."
        )

    if effective_graph is not None:
        if effective_graph.dataset_id and effective_graph.dataset_id != identification.dataset_id:
            ownership_violations.append(
                f"Stage 6 identification '{identification.identification_id}' references candidate graph "
                f"'{effective_graph.graph_id}' belonging to dataset '{effective_graph.dataset_id}', "
                f"which does not match identification dataset '{identification.dataset_id}'."
            )
        graph_val = CausalGraphValidator().validate(effective_graph)
        if not graph_val.valid or graph_val.has_cycles:
            temporal_violations.append(
                f"Candidate graph '{effective_graph.graph_id}' failed structural validation: "
                + ("; ".join(graph_val.errors) if graph_val.errors else "graph contains directed cycles.")
            )

    # 2. Temporal-ordering & domain-immutability guard (applied to ALL historical records)
    if dataset_meta is not None:
        if effective_graph is not None:
            graph_temporal = audit_graph_temporal_contradictions(
                effective_graph, dataset_meta, domain_registry=domain_registry
            )
            if graph_temporal:
                temporal_violations.append(
                    f"Candidate graph '{effective_graph.graph_id}' violates temporal/domain ordering: "
                    + " ".join(graph_temporal)
                )
            query_temporal = audit_query_temporal_plausibility(
                identification.treatment,
                identification.outcome,
                effective_graph,
                dataset_meta,
                domain_registry=domain_registry,
            )
            temporal_violations.extend(query_temporal)
        else:
            prohibited = get_prohibited_immutable_variables(dataset_meta, domain_registry)
            if identification.outcome.lower() in prohibited:
                temporal_violations.append(
                    f"Outcome variable '{identification.outcome}' is an immutable baseline attribute in "
                    f"domain '{dataset_meta.domain.domain_type.value}' and cannot be a causal effect."
                )
            if identification.treatment.lower() in prohibited:
                temporal_violations.append(
                    f"Treatment variable '{identification.treatment}' is a prohibited/immutable attribute "
                    f"in domain '{dataset_meta.domain.domain_type.value}'."
                )

    # 3. Adjustment-set validity audit (treatment exclusion, no mediators/post-treatment/outcomes)
    adj_to_check = (
        list(dict.fromkeys(adjustment_variables))
        if adjustment_variables is not None
        else list(identification.recommended_adjustment_set or [])
    )
    if identification.method == IdentificationMethodId.BACKDOOR and (
        identification.is_identifiable or adjustment_variables is not None
    ):
        adj_issues = audit_adjustment_set_validity(
            identification.treatment,
            identification.outcome,
            adj_to_check,
            graph=effective_graph,
            dataset_meta=dataset_meta,
        )
        adjustment_set_violations.extend(adj_issues)

        if adjustment_variables is not None:
            valid_sets = {frozenset(s.variables) for s in identification.valid_adjustment_sets}
            if valid_sets and frozenset(adj_to_check) not in valid_sets:
                adjustment_set_violations.append(
                    f"Specified adjustment_variables {adj_to_check} is not among the Stage 6 verified "
                    "backdoor adjustment sets for this identification result."
                )

        if df is not None:
            missing_adj = [c for c in adj_to_check if c not in df.columns]
            if missing_adj:
                adjustment_set_violations.append(
                    f"Adjustment variable(s) missing from dataset '{identification.dataset_id}': "
                    f"{', '.join(missing_adj)}."
                )

    # 4. Missing graph prevents revalidation against current temporal rules
    missing_graph_reason: str | None = None
    if effective_graph is None:
        missing_graph_reason = (
            f"Candidate graph '{identification.graph_id}' could not be resolved to revalidate "
            "temporal ordering and adjustment-set validity under current CIF safeguards. "
            "Re-run Causal Discovery and Stage 6 Causal Identification."
        )

    # 5. Stage 6 identification outcome & method compatibility
    if not identification.is_identifiable:
        msg = (
            f"Stage 6 identification '{identification.identification_id}' did NOT identify the causal effect "
            f"(status='{identification.status.value}'). CIF refuses to estimate an unidentified causal effect; "
            "changing the Stage 7 estimator cannot resolve an unidentified causal query."
        )
        identification_failure_reasons.append(msg)
        other_reasons.append(msg)
        for expl in identification.failure_explanations:
            if expl and expl not in graph_ambiguity_reasons and expl not in identification_failure_reasons:
                identification_failure_reasons.append(expl)
                other_reasons.append(expl)
    if identification.method != IdentificationMethodId.BACKDOOR:
        method_label = (
            "Frontdoor criterion"
            if identification.method == IdentificationMethodId.FRONTDOOR
            else "Instrumental Variable (2SLS)"
            if identification.method == IdentificationMethodId.INSTRUMENTAL_VARIABLE
            else identification.method.value
        )
        msg = (
            f"Identification '{identification.identification_id}' used {method_label} "
            f"(method='{identification.method.value}'). The current Stage 7 implementation supports "
            "backdoor covariate adjustment only; frontdoor and 2SLS IV structural estimators are not yet implemented."
        )
        estimator_incompatibility_reasons.append(msg)
        other_reasons.append(msg)

    # Determine canonical primary status
    if ownership_violations:
        status = Stage7EligibilityStatus.REJECTED_DATASET_GRAPH_MISMATCH
    elif temporal_violations:
        status = Stage7EligibilityStatus.REJECTED_TEMPORAL_VIOLATION
    elif adjustment_set_violations:
        status = Stage7EligibilityStatus.REJECTED_INVALID_ADJUSTMENT_SET
    elif missing_graph_reason is not None:
        status = Stage7EligibilityStatus.REQUIRES_REVALIDATION
    elif not identification.is_identifiable:
        status = Stage7EligibilityStatus.REJECTED_NOT_IDENTIFIABLE
    elif identification.method != IdentificationMethodId.BACKDOOR:
        status = Stage7EligibilityStatus.REJECTED_UNSUPPORTED_METHOD
    else:
        status = Stage7EligibilityStatus.VALIDATED_AND_ELIGIBLE

    all_reasons: list[str] = [
        *ownership_violations,
        *temporal_violations,
        *adjustment_set_violations,
    ]
    if missing_graph_reason is not None:
        all_reasons.append(missing_graph_reason)
    for g_reason in graph_ambiguity_reasons:
        if not identification.is_identifiable and g_reason not in all_reasons:
            all_reasons.append(g_reason)
    for o_reason in other_reasons:
        if o_reason not in all_reasons:
            all_reasons.append(o_reason)

    return IdentificationRevalidationSummary(
        eligibility_status=status,
        eligible_for_estimation=(status == Stage7EligibilityStatus.VALIDATED_AND_ELIGIBLE),
        status_label=_ELIGIBILITY_LABELS[status],
        reasons=all_reasons,
        temporal_violations=temporal_violations,
        adjustment_set_violations=adjustment_set_violations,
        ownership_violations=ownership_violations,
        graph_ambiguity_reasons=graph_ambiguity_reasons,
        identification_failure_reasons=identification_failure_reasons,
        estimator_incompatibility_reasons=estimator_incompatibility_reasons,
        validated_against_current_rules=True,
    )


class EstimationValidator:
    """Validates estimation configurations strictly conditioned on Stage 6 identification."""

    MIN_TOTAL_ROWS = 20
    MIN_GROUP_ROWS = 5

    def validate(
        self,
        config: EstimationConfig,
        identification: IdentificationResultRecord,
        df: pd.DataFrame,
        *,
        graph: CandidateCausalGraph | None = None,
        dataset_meta: DatasetMetadata | None = None,
        domain_registry: DomainAdapterRegistry | None = None,
    ) -> EstimationValidationReport:
        errors: list[str] = []
        warnings: list[str] = []
        refusal_reason: str | None = None

        effective_graph = graph if graph is not None else identification.query.inline_graph
        adj_vars = (
            list(dict.fromkeys(config.adjustment_variables))
            if config.adjustment_variables is not None
            else list(identification.recommended_adjustment_set or [])
        )

        # 0. Revalidate identification record against current ownership, temporal, and adjustment rules
        reval = revalidate_identification_for_estimation(
            identification,
            graph=effective_graph,
            dataset_meta=dataset_meta,
            df=df,
            domain_registry=domain_registry,
            adjustment_variables=config.adjustment_variables,
        )
        eligibility_status = reval.eligibility_status

        if not reval.eligible_for_estimation:
            errors.extend(reval.reasons)
            refusal_reason = reval.reasons[0] if reval.reasons else reval.status_label

        treatment = identification.treatment
        outcome = identification.outcome
        required_cols = [treatment, outcome, *adj_vars]
        missing_cols = [c for c in required_cols if c not in df.columns]
        if missing_cols:
            msg = f"Required column(s) missing from dataset: {', '.join(missing_cols)}."
            if msg not in errors:
                errors.append(msg)

        if errors:
            return EstimationValidationReport(
                valid=False,
                can_proceed=False,
                identification_id=identification.identification_id,
                estimator=config.estimator,
                eligibility_status=eligibility_status,
                refusal_reason=refusal_reason or errors[0],
                adjustment_variables=adj_vars,
                errors=errors,
                warnings=warnings,
            )

        sub = df[required_cols]

        # 3. Validate numeric dtypes (no silent categorical encoding)
        for col in required_cols:
            if not pd.api.types.is_numeric_dtype(sub[col]):
                errors.append(
                    f"Column '{col}' has non-numeric dtype '{sub[col].dtype}'. "
                    "Explicitly encode categorical variables in Stage 2 preprocessing before estimation."
                )

        # 4. Explicit missing-data policy check (never silently drop)
        missing_summary = {col: int(sub[col].isna().sum()) for col in required_cols if int(sub[col].isna().sum()) > 0}
        total_missing_rows = int(sub.isna().any(axis=1).sum())
        if total_missing_rows > 0:
            if config.missing_data_policy in (
                MissingDataPolicy.FAIL_ON_MISSING,
                MissingDataPolicy.FLAG_AND_PRESERVE,
            ):
                errors.append(
                    f"Dataset contains {total_missing_rows} row(s) with missing values across selected columns "
                    f"({missing_summary}) under missing_data_policy='{config.missing_data_policy.value}'. "
                    "Handle missingness explicitly in Stage 2 preprocessing or select 'complete_case_explicit'."
                )
            elif config.missing_data_policy == MissingDataPolicy.COMPLETE_CASE_EXPLICIT:
                warnings.append(
                    f"Explicit complete-case policy will drop {total_missing_rows} row(s) with missing values "
                    "(recorded in provenance and diagnostics)."
                )
            else:
                errors.append(
                    f"Unsupported missing_data_policy '{config.missing_data_policy.value}' for direct estimation."
                )

        clean_sub = sub.dropna()
        if not errors:
            # Check inf values
            for col in required_cols:
                vals = clean_sub[col].to_numpy(dtype=float)
                if not np.all(np.isfinite(vals)):
                    errors.append(f"Column '{col}' contains non-finite (+/-inf) values.")

        sample_size = int(len(clean_sub))
        if sample_size < self.MIN_TOTAL_ROWS:
            errors.append(
                f"Usable sample size ({sample_size}) is below the minimum required ({self.MIN_TOTAL_ROWS})."
            )

        treated_count: int | None = None
        control_count: int | None = None
        if not errors:
            t_vals = clean_sub[treatment].to_numpy(dtype=float)
            unique_t = sorted(float(v) for v in np.unique(t_vals))
            is_binary_01 = unique_t == [0.0, 1.0]

            binary_required_estimators = {
                EstimatorId.OUTCOME_REGRESSION_G_COMPUTATION,
                EstimatorId.IPTW,
                EstimatorId.PROPENSITY_SCORE_MATCHING,
                EstimatorId.DOUBLY_ROBUST_AIPW,
            }
            if config.estimator in binary_required_estimators and not is_binary_01:
                if len(unique_t) == 2:
                    errors.append(
                        f"Treatment variable '{treatment}' has 2 unique values {unique_t}, which are not 0/1. "
                        f"Estimator '{config.estimator.value}' requires explicit binary 0/1 encoding; "
                        "CIF will NOT silently recode treatment values. Apply an explicit, documented 0/1 mapping "
                        "in Stage 2 preprocessing before binary effect estimation."
                    )
                else:
                    errors.append(
                        f"Estimator '{config.estimator.value}' requires binary 0/1 treatment values, "
                        f"but Stage 6 identification '{identification.identification_id}' specifies treatment "
                        f"variable '{treatment}' with {len(unique_t)} unique values (sample: {unique_t[:8]}). "
                        "CIF will NOT silently round, threshold, or binarize treatment values. "
                        "If you intended a binary treatment column, re-run Stage 6 Causal Identification selecting "
                        f"the correct binary 0/1 column; if '{treatment}' is genuinely continuous, use "
                        "'linear_adjustment' (linear per-unit marginal effect under linearity)."
                    )
            elif is_binary_01:
                treated_count = int(np.sum(t_vals == 1.0))
                control_count = int(np.sum(t_vals == 0.0))
                if treated_count < self.MIN_GROUP_ROWS or control_count < self.MIN_GROUP_ROWS:
                    errors.append(
                        f"Insufficient treatment/control group sizes (treated={treated_count}, control={control_count}); "
                        f"at least {self.MIN_GROUP_ROWS} observations per arm are required."
                    )
            else:
                if len(unique_t) < 2:
                    errors.append(f"Treatment variable '{treatment}' is constant after missing-value filtering.")
                else:
                    warnings.append(
                        f"Continuous/multi-valued treatment detected ({len(unique_t)} unique values); "
                        "linear_adjustment estimates the linear per-unit marginal effect under linearity."
                    )

            # Check constant outcome
            y_vals = clean_sub[outcome].to_numpy(dtype=float)
            if np.std(y_vals) < 1e-12:
                errors.append(f"Outcome variable '{outcome}' has zero variance.")

            # Check propensity-based estimators with empty adjustment set
            if config.estimator in (EstimatorId.IPTW, EstimatorId.PROPENSITY_SCORE_MATCHING) and len(adj_vars) == 0:
                warnings.append(
                    f"Adjustment set is empty; '{config.estimator.value}' will estimate a constant marginal "
                    "propensity score (unadjusted contrast)."
                )

            if config.propensity_clip_min >= config.propensity_clip_max:
                errors.append("propensity_clip_min must be strictly smaller than propensity_clip_max.")

        return EstimationValidationReport(
            valid=len(errors) == 0,
            can_proceed=len(errors) == 0,
            identification_id=identification.identification_id,
            estimator=config.estimator,
            eligibility_status=eligibility_status,
            refusal_reason=refusal_reason if errors else None,
            sample_size=sample_size,
            treated_count=treated_count,
            control_count=control_count,
            adjustment_variables=adj_vars,
            missing_value_summary=missing_summary,
            errors=errors,
            warnings=warnings,
        )
