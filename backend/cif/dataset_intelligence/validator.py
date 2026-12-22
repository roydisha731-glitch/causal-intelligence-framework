"""Phase 4: Adaptive Scientific Validation Engine.

Evaluates six pre-execution scientific validation gates for a dataset and its associated
graphs, identifications, estimators, or SCMs:
1. Data compatibility (sample size, missingness, invalid types, constants, multi-domain pooling).
2. Variable roles and measurement types (no silent categorical coercion, treatment/outcome clarity).
3. Temporal ordering (reuses CIF's authoritative `audit_graph_temporal_contradictions`).
4. Graph and dataset ownership (verifies graph/identification/SCM dataset & graph provenance).
5. Identification assumptions (reuses Stage 6/7 live identification validity without weakening guards).
6. Estimator & SCM eligibility (binary 0/1 vs continuous treatment compatibility, DAG vs CPDAG check).

Strict invariant: NEVER weakens any existing Stage 1–15 refusal safeguard.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import pandas as pd

from cif.causal_discovery.temporal_guard import (
    audit_graph_temporal_contradictions,
    audit_query_temporal_plausibility,
)
from cif.schemas.causal_discovery import GraphStructureType
from cif.schemas.dataset import DatasetMetadata
from cif.schemas.dataset_intelligence import (
    AdaptiveMeasurementType,
    AdaptiveValidationCheck,
    AdaptiveValidationRequest,
    AdaptiveValidationSummary,
    AdaptiveVariableRole,
    DataQualitySnapshot,
    DomainDetectionSummary,
    ValidationCheckStatus,
    VariableIntelligenceProfile,
)

if TYPE_CHECKING:
    from cif.core.registry import CIFRegistry


def run_adaptive_scientific_validation(
    *,
    dataset_id: str,
    version_id: str,
    df: pd.DataFrame,
    metadata: DatasetMetadata,
    quality: DataQualitySnapshot,
    domain_summary: DomainDetectionSummary,
    variables: list[VariableIntelligenceProfile],
    registry: CIFRegistry,
    request: AdaptiveValidationRequest | None = None,
) -> AdaptiveValidationSummary:
    """Execute Phase 4 pre-execution scientific validation across all 6 gates."""
    req = request or AdaptiveValidationRequest(version_id=version_id)
    checks: list[AdaptiveValidationCheck] = []
    limitations: list[str] = []
    uncertainty_notes: list[str] = []

    var_by_name = {v.name: v for v in variables}

    # ── Gate 1: Data compatibility ──────────────────────────────────────────
    g1_block: list[str] = []
    g1_warn: list[str] = []
    if quality.row_count < 10:
        g1_block.append(f"Dataset has only {quality.row_count} rows (<10 minimum for reproducible analysis).")
    if quality.invalid_type_columns:
        g1_warn.append(
            f"Mixed/invalid entries detected in {len(quality.invalid_type_columns)} column(s): "
            f"{', '.join(quality.invalid_type_columns.keys())}."
        )
    if quality.total_missing_cells > 0:
        g1_warn.append(
            f"{quality.total_missing_cells} missing cell(s) ({quality.overall_missing_rate * 100:.2f}%). "
            "CIF never silently imputes; choose an explicit Stage 2 missing-data strategy."
        )
    if quality.constant_columns:
        g1_warn.append(f"Constant zero-variance column(s): {', '.join(quality.constant_columns)}.")
    if domain_summary.multi_domain_detected:
        g1_warn.append(
            f"Multi-domain table ({domain_summary.domain_column}: {', '.join(domain_summary.domain_values)}). "
            "Pooling heterogeneous domains is blocked by default for causal modeling; analyze domain slices separately."
        )
        limitations.append(
            "Pooled cross-domain analysis is not scientifically equivalent to domain-specific causal inference."
        )

    checks.append(
        AdaptiveValidationCheck(
            check_id="data_compatibility",
            check_name="Data Compatibility & Quality",
            status=(
                ValidationCheckStatus.BLOCKED
                if g1_block
                else (ValidationCheckStatus.WARNING if g1_warn else ValidationCheckStatus.PASS)
            ),
            plain_language_summary=(
                "Dataset cannot be modeled yet due to critical data constraints."
                if g1_block
                else (
                    "Data is readable, with quality or multi-domain conditions to review before causal modeling."
                    if g1_warn
                    else "Dataset passes baseline size, completeness, and consistency checks."
                )
            ),
            researcher_detail=(
                f"n={quality.row_count}, p={quality.column_count}, missing={quality.overall_missing_rate * 100:.2f}%, "
                f"duplicates={quality.duplicate_row_count}, constants={len(quality.constant_columns)}, "
                f"multi_domain={domain_summary.multi_domain_detected}."
            ),
            blocking_reasons=g1_block,
            warnings=g1_warn,
        )
    )

    # ── Gate 2: Variable roles & measurement types ──────────────────────────
    g2_block: list[str] = []
    g2_warn: list[str] = []
    treatments = [v for v in variables if v.effective_role == AdaptiveVariableRole.TREATMENT]
    outcomes = [v for v in variables if v.effective_role in (AdaptiveVariableRole.OUTCOME, AdaptiveVariableRole.TARGET)]
    categorical_non_id = [
        v.name
        for v in variables
        if not v.is_numeric_native
        and v.effective_role not in (AdaptiveVariableRole.IDENTIFIER, AdaptiveVariableRole.DOMAIN_STRATIFIER)
        and not v.is_constant
    ]
    unconfirmed_roles = [v.name for v in variables if not v.user_confirmed and v.role_uncertainty.value == "high"]

    if categorical_non_id:
        g2_warn.append(
            f"Non-numeric categorical/text/temporal variable(s) ({', '.join(categorical_non_id[:6])}) "
            "are preserved without silent numeric conversion; Stage 4 discovery and Stage 8 SCM require numeric variables or explicit Stage 2 encoding."
        )
    if not treatments:
        g2_warn.append("No candidate treatment/intervention column confirmed yet.")
    if not outcomes:
        g2_warn.append("No candidate outcome/target column confirmed yet.")
    if unconfirmed_roles:
        uncertainty_notes.append(
            f"{len(unconfirmed_roles)} column(s) have high role uncertainty ({', '.join(unconfirmed_roles[:5])}) and should be user-confirmed."
        )

    if req.treatment and req.treatment not in var_by_name:
        g2_block.append(f"Requested treatment '{req.treatment}' does not exist in dataset '{dataset_id}'.")
    if req.outcome and req.outcome not in var_by_name:
        g2_block.append(f"Requested outcome '{req.outcome}' does not exist in dataset '{dataset_id}'.")
    if req.treatment and req.outcome and req.treatment == req.outcome:
        g2_block.append("Treatment and outcome cannot be the same variable.")

    checks.append(
        AdaptiveValidationCheck(
            check_id="variable_roles_and_types",
            check_name="Variable Roles & Measurement Types",
            status=(
                ValidationCheckStatus.BLOCKED
                if g2_block
                else (ValidationCheckStatus.WARNING if g2_warn else ValidationCheckStatus.PASS)
            ),
            plain_language_summary=(
                "Requested variable configuration is invalid."
                if g2_block
                else (
                    "Variable types are profiled without silent conversion; confirm treatment/outcome roles before causal runs."
                    if g2_warn
                    else "Variable measurement types and candidate structural roles are well-defined."
                )
            ),
            researcher_detail=(
                f"treatments={[v.name for v in treatments]}, outcomes={[v.name for v in outcomes]}, "
                f"non_numeric_active={categorical_non_id}, user_confirmed={sum(1 for v in variables if v.user_confirmed)}/{len(variables)}."
            ),
            blocking_reasons=g2_block,
            warnings=g2_warn,
        )
    )

    # Resolve relevant artifacts for dataset
    ds_discoveries = [
        r for r in registry.causal_discovery_service.list_results() if r.dataset_id == dataset_id
    ]
    selected_graph = None
    graph_owner_dataset_id: str | None = None
    if req.graph_id:
        for r in registry.causal_discovery_service.list_results():
            if r.candidate_graph.graph_id == req.graph_id:
                selected_graph = r.candidate_graph
                graph_owner_dataset_id = r.dataset_id
                break
    elif ds_discoveries:
        selected_graph = ds_discoveries[0].candidate_graph
        graph_owner_dataset_id = ds_discoveries[0].dataset_id

    selected_ident = None
    if req.identification_id:
        for r in registry.causal_identification_service.list_results():
            if r.identification_id == req.identification_id:
                selected_ident = r
                break
    else:
        ds_idents = [
            r for r in registry.causal_identification_service.list_results() if r.dataset_id == dataset_id
        ]
        if ds_idents:
            selected_ident = ds_idents[0]

    selected_scm = None
    if req.scm_id:
        for s in registry.counterfactual_service.list_scms():
            if s.scm_id == req.scm_id:
                selected_scm = s
                break

    # ── Gate 3: Temporal ordering ───────────────────────────────────────────
    g3_block: list[str] = []
    g3_warn: list[str] = []
    if selected_graph is not None:
        contradictions = audit_graph_temporal_contradictions(
            selected_graph, metadata, domain_registry=registry.domains
        )
        if contradictions:
            g3_block.extend(contradictions)
        if req.treatment and req.outcome:
            q_issues = audit_query_temporal_plausibility(
                req.treatment,
                req.outcome,
                selected_graph,
                metadata,
                domain_registry=registry.domains,
            )
            g3_block.extend(q_issues)
    else:
        post_vars = [v.name for v in variables if v.post_treatment_risk]
        if post_vars:
            g3_warn.append(
                f"Detected post-treatment/mediator candidate(s): {', '.join(post_vars)}. "
                "Assign explicit temporal tiers in Stage 4 so post-treatment variables cannot point into baseline covariates or treatment."
            )
        if not quality.temporal_columns:
            g3_warn.append(
                "No explicit timestamp column detected; supply temporal_tiers in Stage 4 Causal Discovery."
            )

    checks.append(
        AdaptiveValidationCheck(
            check_id="temporal_ordering",
            check_name="Temporal Ordering & Directionality",
            status=(
                ValidationCheckStatus.BLOCKED
                if g3_block
                else (ValidationCheckStatus.WARNING if g3_warn else ValidationCheckStatus.PASS)
            ),
            plain_language_summary=(
                "A causal graph or query violates time order and is blocked from downstream estimation."
                if g3_block
                else (
                    "No temporal contradiction found yet, but time order must be explicitly constrained during graph discovery."
                    if g3_warn
                    else "Graph and variable temporal ordering checks passed."
                )
            ),
            researcher_detail=(
                f"Audited graph={selected_graph.graph_id if selected_graph else 'none'}; "
                f"temporal_columns={quality.temporal_columns}; contradictions={len(g3_block)}."
            ),
            blocking_reasons=g3_block,
            warnings=g3_warn,
        )
    )

    # ── Gate 4: Graph & dataset ownership ───────────────────────────────────
    g4_block: list[str] = []
    g4_warn: list[str] = []
    if req.graph_id and selected_graph is None:
        g4_block.append(f"Requested graph '{req.graph_id}' was not found in discovery registry.")
    elif selected_graph is not None and graph_owner_dataset_id != dataset_id:
        g4_block.append(
            f"Graph '{selected_graph.graph_id}' belongs to dataset '{graph_owner_dataset_id}', not '{dataset_id}'."
        )
    if selected_ident is not None and selected_ident.dataset_id != dataset_id:
        g4_block.append(
            f"Identification '{selected_ident.identification_id}' belongs to dataset '{selected_ident.dataset_id}', not '{dataset_id}'."
        )
    if selected_ident is not None and selected_graph is not None and selected_ident.graph_id != selected_graph.graph_id:
        g4_warn.append(
            f"Latest identification '{selected_ident.identification_id}' references graph '{selected_ident.graph_id}', "
            f"whereas active graph is '{selected_graph.graph_id}'."
        )
    if selected_scm is not None:
        if selected_scm.dataset_id != dataset_id:
            g4_block.append(
                f"SCM '{selected_scm.scm_id}' belongs to dataset '{selected_scm.dataset_id}', not '{dataset_id}'."
            )
        if not registry.counterfactual_service.result_manager.has_in_memory_state(selected_scm.scm_id):
            g4_block.append(
                f"Historical SCM '{selected_scm.scm_id}' has no in-memory residual/exogenous state and must be refit before execution."
            )

    if selected_graph is None and not g4_block:
        g4_warn.append(f"No discovered causal graph is registered yet for dataset '{dataset_id}'.")

    checks.append(
        AdaptiveValidationCheck(
            check_id="graph_dataset_ownership",
            check_name="Graph, SCM & Dataset Ownership",
            status=(
                ValidationCheckStatus.BLOCKED
                if g4_block
                else (ValidationCheckStatus.WARNING if g4_warn else ValidationCheckStatus.PASS)
            ),
            plain_language_summary=(
                "Ownership mismatch or non-executable historical artifact detected."
                if g4_block
                else (
                    "No cross-dataset ownership conflict found; run Stage 4 discovery on this dataset to create a linked graph."
                    if g4_warn
                    else "Dataset, causal graph, identification, and SCM ownership records are aligned."
                )
            ),
            researcher_detail=(
                f"dataset_id={dataset_id}, graph_id={selected_graph.graph_id if selected_graph else 'none'}, "
                f"identification_id={selected_ident.identification_id if selected_ident else 'none'}, "
                f"scm_id={selected_scm.scm_id if selected_scm else 'none'}."
            ),
            blocking_reasons=g4_block,
            warnings=g4_warn,
        )
    )

    # ── Gate 5: Identification assumptions ──────────────────────────────────
    g5_block: list[str] = []
    g5_warn: list[str] = []
    if selected_ident is None:
        g5_warn.append(
            "No Stage 6 Causal Identification result exists for this dataset yet. "
            "Stage 7 effect estimation remains strictly blocked until a causal effect is formally identified."
        )
    else:
        if not selected_ident.is_identifiable:
            g5_block.append(
                f"Stage 6 result '{selected_ident.identification_id}' ({selected_ident.treatment} -> {selected_ident.outcome}) "
                f"is NOT identifiable (status='{selected_ident.status.value}')."
            )
        elif selected_ident.method.value != "backdoor":
            g5_warn.append(
                f"Stage 6 result '{selected_ident.identification_id}' used method '{selected_ident.method.value}'; "
                "current Stage 7 estimators support backdoor adjustment only."
            )
        if selected_ident.graph_structure_type == GraphStructureType.CPDAG_PARTIALLY_DIRECTED:
            g5_warn.append(
                f"Graph '{selected_ident.graph_id}' is a partially directed CPDAG; identification requires invariant adjustment across all admissible DAG orientations."
            )
    limitations.append(
        "Graphical identification from observational data remains conditional on causal sufficiency (no unmeasured confounding) and correct graph specification."
    )

    checks.append(
        AdaptiveValidationCheck(
            check_id="identification_assumptions",
            check_name="Causal Identification Assumptions",
            status=(
                ValidationCheckStatus.BLOCKED
                if g5_block
                else (ValidationCheckStatus.WARNING if g5_warn else ValidationCheckStatus.PASS)
            ),
            plain_language_summary=(
                "Causal effect is not currently identified; effect estimation remains refused."
                if g5_block
                else (
                    "Causal identification has not yet been completed or carries structural caveats."
                    if g5_warn
                    else "A Stage 6 backdoor identification result is available under declared assumptions."
                )
            ),
            researcher_detail=(
                f"latest_identification={selected_ident.identification_id if selected_ident else 'none'}, "
                f"status={selected_ident.status.value if selected_ident else 'missing'}."
            ),
            blocking_reasons=g5_block,
            warnings=g5_warn,
        )
    )

    # ── Gate 6: Estimator & SCM eligibility ─────────────────────────────────
    g6_block: list[str] = []
    g6_warn: list[str] = []
    active_treatment_name = req.treatment or (selected_ident.treatment if selected_ident else (treatments[0].name if treatments else None))
    active_treatment_var = var_by_name.get(active_treatment_name) if active_treatment_name else None

    if active_treatment_var is not None:
        if active_treatment_var.is_binary_01_numeric:
            if req.estimator and req.estimator == "linear_adjustment":
                g6_warn.append(
                    f"Treatment '{active_treatment_var.name}' is binary 0/1; AIPW, G-Computation, IPTW, and PSM are also supported."
                )
        elif active_treatment_var.is_numeric_native:
            binary_only = {"doubly_robust_aipw", "outcome_regression_g_computation", "iptw", "propensity_score_matching"}
            if req.estimator in binary_only:
                g6_block.append(
                    f"Estimator '{req.estimator}' requires binary 0/1 treatment values, but '{active_treatment_var.name}' is continuous/count numeric. "
                    "Use 'linear_adjustment' for continuous treatment without silently thresholding."
                )
            else:
                g6_warn.append(
                    f"Candidate treatment '{active_treatment_var.name}' is continuous ({active_treatment_var.effective_measurement_type.value}): "
                    "only 'linear_adjustment' is eligible in Stage 7; binary-only estimators (AIPW/G-Comp/IPTW/PSM) remain refused."
                )
        else:
            g6_block.append(
                f"Candidate treatment '{active_treatment_var.name}' is non-numeric ({active_treatment_var.raw_dtype}); "
                "Stage 7 estimators require explicit numeric 0/1 or continuous encoding."
            )

    if selected_graph is not None and selected_graph.structure_type != GraphStructureType.DAG:
        g6_warn.append(
            f"Graph '{selected_graph.graph_id}' is '{selected_graph.structure_type.value}'; Stage 8 SCM fitting requires a fully directed DAG."
        )

    binary_vars = [v.name for v in variables if v.is_binary_01_numeric]
    if binary_vars:
        g6_warn.append(
            f"Dataset contains binary 0/1 variable(s) ({', '.join(binary_vars[:5])}): "
            "prefer 'mixed_linear_logistic' over 'linear_additive_noise' for Stage 8 SCM fitting."
        )

    checks.append(
        AdaptiveValidationCheck(
            check_id="estimator_eligibility",
            check_name="Estimator & SCM Compatibility",
            status=(
                ValidationCheckStatus.BLOCKED
                if g6_block
                else (ValidationCheckStatus.WARNING if g6_warn else ValidationCheckStatus.PASS)
            ),
            plain_language_summary=(
                "Selected estimator or treatment data type is incompatible and will be refused."
                if g6_block
                else (
                    "Only estimators matching your treatment and variable data types are eligible."
                    if g6_warn
                    else "Treatment type and available estimators/SCM families are compatible."
                )
            ),
            researcher_detail=(
                f"active_treatment={active_treatment_name}, is_binary_01={active_treatment_var.is_binary_01_numeric if active_treatment_var else None}, "
                f"requested_estimator={req.estimator or 'auto'}, binary_columns={binary_vars}."
            ),
            blocking_reasons=g6_block,
            warnings=g6_warn,
        )
    )

    # Aggregate overall status
    any_blocked = any(c.status == ValidationCheckStatus.BLOCKED for c in checks)
    any_warning = any(c.status == ValidationCheckStatus.WARNING for c in checks)
    overall = (
        ValidationCheckStatus.BLOCKED
        if any_blocked
        else (ValidationCheckStatus.WARNING if any_warning else ValidationCheckStatus.PASS)
    )
    uncertainty_notes.append(
        "Automated role and domain classifications are empirical hypotheses with explicit confidence/uncertainty; user confirmation is recommended."
    )

    return AdaptiveValidationSummary(
        dataset_id=dataset_id,
        version_id=version_id,
        target_workspace=req.target_workspace,
        overall_status=overall,
        can_execute_safely=not any_blocked,
        checks=checks,
        limitations=limitations,
        uncertainty_notes=uncertainty_notes,
        refusal_safeguards_intact=True,
    )
