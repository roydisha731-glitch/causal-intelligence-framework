"""Phase 2: Adaptive Workflow Orchestrator across all 8 CIF capability workspaces.

Produces dataset-specific, real-artifact-grounded guidance (both plain-language summaries for
ordinary viewers and expandable researcher diagnostics) for:
1. Data Intelligence
2. Predictive and Causal Intelligence
3. Causal Discovery and Identification
4. Effect Estimation and Counterfactual Analysis
5. Explainability and Reliability
6. Evidence and Robustness
7. Decision Intelligence and Recommendations
8. Monitoring and Human Feedback

Strict scientific invariants:
- Grounded strictly in real observed dataset characteristics and existing registry artifacts.
- Never fabricates metrics, scores, or unsupported causal claims.
- Preserves all CIF refusal safeguards (CPDAG refusal, non-identifiability refusal, no silent encoding).
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from cif.schemas.causal_discovery import GraphStructureType
from cif.schemas.dataset import DatasetMetadata
from cif.schemas.dataset_intelligence import (
    AdaptiveMeasurementType,
    AdaptiveVariableRole,
    AdaptiveWorkspaceRecommendation,
    DataQualitySnapshot,
    DomainDetectionSummary,
    LeakageAndTemporalAlert,
    VariableIntelligenceProfile,
    WorkspaceReadinessStatus,
)

if TYPE_CHECKING:
    from cif.core.registry import CIFRegistry


def build_workspace_recommendations(
    *,
    dataset_id: str,
    metadata: DatasetMetadata,
    quality: DataQualitySnapshot,
    domain_summary: DomainDetectionSummary,
    variables: list[VariableIntelligenceProfile],
    alerts: list[LeakageAndTemporalAlert],
    registry: CIFRegistry,
) -> list[AdaptiveWorkspaceRecommendation]:
    """Generate adaptive recommendations for all 8 CIF capability workspaces."""
    numeric_modeling_vars = [
        v.name
        for v in variables
        if v.is_numeric_native
        and not v.is_constant
        and v.effective_role not in (AdaptiveVariableRole.IDENTIFIER, AdaptiveVariableRole.DOMAIN_STRATIFIER)
    ]
    categorical_vars = [
        v.name
        for v in variables
        if v.effective_measurement_type in (AdaptiveMeasurementType.CATEGORICAL, AdaptiveMeasurementType.ORDINAL)
        and v.effective_role not in (AdaptiveVariableRole.IDENTIFIER, AdaptiveVariableRole.DOMAIN_STRATIFIER)
    ]
    binary_01_vars = [v.name for v in variables if v.is_binary_01_numeric]
    treatments = [v for v in variables if v.effective_role == AdaptiveVariableRole.TREATMENT]
    outcomes = [
        v for v in variables if v.effective_role in (AdaptiveVariableRole.OUTCOME, AdaptiveVariableRole.TARGET)
    ]
    post_treatment_vars = [v.name for v in variables if v.post_treatment_risk]
    leakage_vars = [v.name for v in variables if v.target_leakage_risk]
    baseline_confounders = [v.name for v in variables if v.effective_role == AdaptiveVariableRole.CONFOUNDER]

    # Real artifacts for this dataset from registry
    ds_models = [m for m in registry.predictive_service.list_models() if m.dataset_id == dataset_id]
    ds_discoveries = [r for r in registry.causal_discovery_service.list_results() if r.dataset_id == dataset_id]
    ds_dags = [r for r in ds_discoveries if r.candidate_graph.structure_type == GraphStructureType.DAG]
    ds_idents = [r for r in registry.causal_identification_service.list_results() if r.dataset_id == dataset_id]
    ds_valid_backdoor_idents = [
        r for r in ds_idents if r.is_identifiable and r.method.value == "backdoor"
    ]
    ds_estimations = [r for r in registry.causal_estimation_service.list_results() if r.dataset_id == dataset_id]
    ds_scms = [s for s in registry.counterfactual_service.list_scms() if s.dataset_id == dataset_id]
    ds_exec_scms = [
        s for s in ds_scms if registry.counterfactual_service.result_manager.has_in_memory_state(s.scm_id)
    ]
    ds_reliabilities = [
        r for r in registry.reliability_service.list_results() if getattr(r, "dataset_id", None) == dataset_id
    ]
    ds_evidences = [
        r for r in registry.evidence_service.list_results() if getattr(r, "dataset_id", None) == dataset_id
    ]
    ds_decisions = [
        r for r in registry.decision_service.list_results()
        if any(e.estimation_id == getattr(r, "estimation_id", None) for e in ds_estimations)
    ]
    ds_alerts = [a for a in registry.monitoring_service.list_alerts()]

    # ── 1. Data Intelligence ────────────────────────────────────────────────
    w1_warnings: list[str] = []
    if quality.total_missing_cells > 0:
        w1_warnings.append(
            f"{quality.total_missing_cells} missing cell(s) ({quality.overall_missing_rate * 100:.1f}%) require explicit Stage 2 policy."
        )
    if quality.constant_columns:
        w1_warnings.append(f"Constant column(s) to exclude: {', '.join(quality.constant_columns)}.")
    if quality.duplicate_row_count > 0:
        w1_warnings.append(f"{quality.duplicate_row_count} exact duplicate row(s) detected.")
    if domain_summary.multi_domain_detected:
        w1_warnings.append(
            f"Multi-domain dataset ({domain_summary.domain_column}): extract domain-specific slices before causal analysis."
        )
    if categorical_vars:
        w1_warnings.append(
            f"Categorical/ordinal columns ({', '.join(categorical_vars[:5])}) are preserved raw; apply explicit encoding in Stage 2 if needed for numeric discovery."
        )

    w1_status = (
        WorkspaceReadinessStatus.CAUTION
        if (w1_warnings or quality.invalid_type_columns)
        else WorkspaceReadinessStatus.READY
    )
    w1 = AdaptiveWorkspaceRecommendation(
        workspace_number=1,
        workspace_id="data_intelligence",
        workspace_name="Data Intelligence",
        nav_page_id="data_intelligence",
        readiness=w1_status,
        plain_language_summary=(
            f"Dataset has {quality.row_count} rows and {quality.column_count} columns. "
            + (
                "Review flagged quality, categorical encoding, or multi-domain slicing steps before causal modeling."
                if w1_warnings
                else "Data quality is clean and ready for downstream modeling."
            )
        ),
        recommended_action=(
            "Extract a single-domain slice in the Multi-Domain panel before causal analysis."
            if domain_summary.multi_domain_detected
            else (
                "Review variable roles, confirm overrides, and configure explicit Stage 2 preprocessing."
                if w1_warnings
                else "Confirm inferred variable roles and proceed to Predictive or Causal Discovery."
            )
        ),
        compatible_methods=["Data Quality Profiling", "Explicit Stage 2 Preprocessing", "Domain Slice Extraction"]
        if domain_summary.multi_domain_detected
        else ["Data Quality Profiling", "Explicit Stage 2 Preprocessing"],
        incompatible_or_blocked_methods=["Silent categorical-to-numeric coercion (prohibited)", "Silent missing-value imputation (prohibited)"],
        prerequisites=[],
        warnings=w1_warnings,
        assumptions=["Raw uploaded data remains immutable; all transformations create versioned processed snapshots."],
        researcher_diagnostics={
            "row_count": quality.row_count,
            "column_count": quality.column_count,
            "missing_cells": quality.total_missing_cells,
            "duplicate_rows": quality.duplicate_row_count,
            "constant_columns": quality.constant_columns,
            "categorical_columns": categorical_vars,
            "identifier_columns": quality.identifier_columns,
            "multi_domain_detected": domain_summary.multi_domain_detected,
        },
    )

    # ── 2. Predictive & Causal Intelligence (Stage 3 Predictive) ────────────
    pred_compat: list[str] = []
    pred_blocked: list[str] = []
    pred_warnings: list[str] = []
    primary_outcome = outcomes[0] if outcomes else None
    if primary_outcome is not None:
        if primary_outcome.effective_measurement_type in (AdaptiveMeasurementType.BINARY, AdaptiveMeasurementType.CATEGORICAL, AdaptiveMeasurementType.ORDINAL):
            pred_compat = ["Logistic Regression", "Random Forest Classifier", "Gradient Boosting Classifier"]
            pred_blocked = ["OLS / Ridge Regression (classification target)"]
        elif primary_outcome.is_numeric_native:
            pred_compat = ["Linear / Ridge Regression", "Random Forest Regressor", "Gradient Boosting Regressor"]
            pred_blocked = ["Classifiers (continuous numeric target)"]
        else:
            pred_blocked = ["Numeric regressors (non-numeric target)"]
    else:
        pred_compat = ["Classification (for binary/categorical targets)", "Regression (for continuous targets)"]
        pred_warnings.append("Confirm a target column to narrow eligible predictive task types.")

    if leakage_vars:
        pred_warnings.append(
            f"Exclude potential leakage/post-treatment column(s) from baseline predictors: {', '.join(leakage_vars[:5])}."
        )
    if quality.identifier_columns:
        pred_warnings.append(f"Exclude identifier column(s) from features: {', '.join(quality.identifier_columns)}.")
    if domain_summary.multi_domain_detected:
        pred_warnings.append(
            "Cross-domain pooling can inflate predictive performance via domain shortcuts; evaluate per domain."
        )

    w2_status = (
        WorkspaceReadinessStatus.BLOCKED
        if quality.row_count < 10
        else (WorkspaceReadinessStatus.CAUTION if pred_warnings else WorkspaceReadinessStatus.READY)
    )
    w2 = AdaptiveWorkspaceRecommendation(
        workspace_number=2,
        workspace_id="predictive_intelligence",
        workspace_name="Predictive and Causal Intelligence",
        nav_page_id="predictive_causal",
        readiness=w2_status,
        plain_language_summary=(
            f"Ready for associational baseline modeling ({len(ds_models)} model(s) trained on this dataset). "
            + (
                f"Detected target '{primary_outcome.name}' ({primary_outcome.effective_measurement_type.value})."
                if primary_outcome
                else "Select a target variable to train an associational baseline."
            )
        ),
        recommended_action=(
            f"Train an associational baseline predicting '{primary_outcome.name}' using pre-treatment features only (excluding leakage and IDs)."
            if primary_outcome
            else "Confirm a target variable and train a split-evaluated associational baseline."
        ),
        compatible_methods=pred_compat,
        incompatible_or_blocked_methods=pred_blocked,
        prerequisites=["At least 10 rows with non-missing target values."],
        warnings=pred_warnings,
        assumptions=[
            "Predictive models are strictly associational_only and never establish causal effects.",
            "Train-only preprocessing prevents train/test data leakage.",
        ],
        researcher_diagnostics={
            "trained_models_for_dataset": len(ds_models),
            "candidate_targets": [o.name for o in outcomes],
            "leakage_risk_columns": leakage_vars,
            "excluded_identifiers": quality.identifier_columns,
        },
    )

    # ── 3. Causal Discovery & Identification (Stages 4–6) ───────────────────
    disc_compat: list[str] = []
    disc_blocked: list[str] = []
    disc_warnings: list[str] = []

    if len(numeric_modeling_vars) >= 2:
        disc_compat.append("PC Algorithm (Fisher-Z for continuous/mixed numeric)")
        disc_compat.append("GES Score-Based Search (BIC / local_score_BIC)")
        if all(v.effective_measurement_type in (AdaptiveMeasurementType.BINARY, AdaptiveMeasurementType.COUNT) for v in variables if v.name in numeric_modeling_vars):
            disc_compat.append("PC Chi-Square / G-Square & GES BDeu (discrete integer variables)")
        else:
            disc_blocked.append("PC Chi-Square/G-Square & GES BDeu (requires integer-valued discrete variables)")
    else:
        disc_blocked.append("PC / GES Discovery (fewer than 2 non-constant numeric variables)")

    if categorical_vars:
        disc_warnings.append(
            f"Exclude raw categorical columns ({', '.join(categorical_vars[:5])}) from PC/GES or explicitly encode them in Stage 2."
        )
    if domain_summary.multi_domain_detected:
        disc_warnings.append(
            f"Do NOT run causal discovery on pooled multi-domain rows ({domain_summary.domain_column}); extract a domain slice first."
        )
    if post_treatment_vars or baseline_confounders:
        disc_warnings.append(
            f"Supply explicit temporal_tiers (Tier 0 baseline: {baseline_confounders[:4]}; Tier 1 treatment: {[t.name for t in treatments]}; "
            f"Tier 2 post-treatment: {post_treatment_vars[:3]}; Tier 3 outcomes: {[o.name for o in outcomes[:3]]}) to prevent impossible causal reversals."
        )

    w3_status = (
        WorkspaceReadinessStatus.BLOCKED
        if len(numeric_modeling_vars) < 2
        else (
            WorkspaceReadinessStatus.CAUTION
            if (domain_summary.multi_domain_detected or disc_warnings)
            else WorkspaceReadinessStatus.READY
        )
    )
    w3 = AdaptiveWorkspaceRecommendation(
        workspace_number=3,
        workspace_id="causal_discovery_identification",
        workspace_name="Causal Discovery and Identification",
        nav_page_id="causal_discovery_identification",
        readiness=w3_status,
        plain_language_summary=(
            f"{len(numeric_modeling_vars)} numeric modeling variable(s) are eligible for structure discovery "
            f"({len(ds_discoveries)} graph(s), {len(ds_idents)} Stage 6 identification run(s) recorded). "
            + (
                "Extract a single domain first so causal edges are not distorted by cross-domain pooling."
                if domain_summary.multi_domain_detected
                else "Provide temporal ordering constraints so discovered graphs respect time order."
            )
        ),
        recommended_action=(
            "Extract a single domain slice, then run Stage 4 discovery with temporal tiers and Stage 6 backdoor identification."
            if domain_summary.multi_domain_detected
            else "Run Stage 4 discovery on numeric variables with temporal tiers, then run Stage 6 identification."
        ),
        compatible_methods=disc_compat,
        incompatible_or_blocked_methods=disc_blocked,
        prerequisites=[
            "At least 2 non-constant numeric variables with complete data or explicit complete_case_explicit policy.",
            "Documented temporal tiers or forbidden edges to orient ambiguous CPDAG edges.",
        ],
        warnings=disc_warnings,
        assumptions=[
            "Causal discovery outputs are candidate graphs (DAG/CPDAG), never proven truth.",
            "Unresolved CPDAG edges are never silently oriented.",
        ],
        researcher_diagnostics={
            "eligible_numeric_variables": numeric_modeling_vars,
            "excluded_categorical_variables": categorical_vars,
            "existing_graphs": len(ds_discoveries),
            "existing_dags": len(ds_dags),
            "existing_identifications": len(ds_idents),
            "valid_backdoor_identifications": len(ds_valid_backdoor_idents),
            "suggested_temporal_tiers": {
                "tier_0_baseline": baseline_confounders,
                "tier_1_treatment": [t.name for t in treatments],
                "tier_2_post_treatment": post_treatment_vars,
                "tier_3_outcome": [o.name for o in outcomes],
            },
        },
    )

    # ── 4. Effect Estimation & Counterfactual Analysis (Stages 7–8) ─────────
    est_compat: list[str] = []
    est_blocked: list[str] = []
    est_warnings: list[str] = []
    primary_treatment = treatments[0] if treatments else None

    if primary_treatment is not None:
        if primary_treatment.is_binary_01_numeric:
            est_compat.extend(["Doubly Robust AIPW", "G-Computation", "Stabilized IPTW", "Propensity Score Matching", "Linear Adjustment (HC3)"])
        elif primary_treatment.is_numeric_native:
            est_compat.append("Linear Adjustment (HC3) — continuous treatment")
            est_blocked.extend(["Doubly Robust AIPW (binary 0/1 treatment only)", "G-Computation (binary 0/1 only)", "IPTW (binary 0/1 only)", "PSM (binary 0/1 only)"])
        else:
            est_blocked.append(f"All Stage 7 estimators ('{primary_treatment.name}' is non-numeric)")
    else:
        est_warnings.append("Confirm a treatment variable to determine binary vs. continuous estimator compatibility.")

    if binary_01_vars:
        est_compat.append("Stage 8 SCM: Mixed Linear + Logistic (recommended for binary 0/1 nodes)")
        est_warnings.append(
            f"Binary variable(s) detected ({', '.join(binary_01_vars[:5])}): use 'mixed_linear_logistic' for Stage 8 SCM fitting."
        )
    else:
        est_compat.append("Stage 8 SCM: Linear Additive-Noise (continuous DAG)")

    if not ds_valid_backdoor_idents:
        est_warnings.append(
            "Stage 7 Effect Estimation is currently blocked: no verified Stage 6 backdoor identification exists for this dataset."
        )
    if not ds_dags:
        est_warnings.append(
            "Stage 8 SCM fitting requires a fully directed DAG; CPDAGs with unresolved edges are refused."
        )
    if ds_scms and not ds_exec_scms:
        est_warnings.append(
            f"{len(ds_scms)} historical SCM(s) exist on disk without in-memory residual state; refit a DAG before running interventions/counterfactuals."
        )

    w4_status = (
        WorkspaceReadinessStatus.BLOCKED
        if (not ds_valid_backdoor_idents and not ds_dags)
        else (WorkspaceReadinessStatus.CAUTION if est_warnings else WorkspaceReadinessStatus.READY)
    )
    w4 = AdaptiveWorkspaceRecommendation(
        workspace_number=4,
        workspace_id="effect_counterfactuals",
        workspace_name="Effect Estimation and Counterfactual Analysis",
        nav_page_id="effect_counterfactuals",
        readiness=w4_status,
        plain_language_summary=(
            f"Stage 7 has {len(ds_valid_backdoor_idents)} backdoor-identified query(ies) and {len(ds_estimations)} saved estimate(s); "
            f"Stage 8 has {len(ds_exec_scms)} executable SCM(s) ({len(ds_scms)} total)."
        ),
        recommended_action=(
            "Complete Stage 4 DAG discovery and Stage 6 backdoor identification before running Stage 7 estimation or Stage 8 SCM fitting."
            if (not ds_valid_backdoor_idents and not ds_dags)
            else (
                "Run an eligible Stage 7 estimator on your verified Stage 6 identification, or fit/inspect an SCM on a validated DAG."
            )
        ),
        compatible_methods=est_compat,
        incompatible_or_blocked_methods=est_blocked,
        prerequisites=[
            "Stage 7: Verified, temporally valid Stage 6 backdoor identification + matching treatment type.",
            "Stage 8: Fully directed DAG + active in-memory residual state for execution.",
        ],
        warnings=est_warnings,
        assumptions=[
            "SUTVA, positivity/overlap, and conditional exchangeability given the validated backdoor set.",
            "Stage 8 SCMs distinguish population do(X=x) interventions from individual Abduction-Action-Prediction counterfactuals.",
        ],
        researcher_diagnostics={
            "primary_treatment": primary_treatment.name if primary_treatment else None,
            "treatment_is_binary_01": primary_treatment.is_binary_01_numeric if primary_treatment else None,
            "valid_backdoor_identifications": len(ds_valid_backdoor_idents),
            "estimations": len(ds_estimations),
            "total_scms": len(ds_scms),
            "executable_scms": len(ds_exec_scms),
        },
    )

    # ── 5. Explainability & Reliability (Stages 9–10) ───────────────────────
    has_any_upstream = bool(ds_models or ds_estimations or ds_exec_scms)
    exp_compat: list[str] = []
    if ds_models:
        exp_compat.extend(["Predictive Permutation / Coefficient / Tree / SHAP Attribution (associational_only)", "Calibration (ECE/Brier/Platt/Isotonic)"])
    if ds_estimations:
        exp_compat.extend(["Causal Effect & Overlap Reliability Audit", "7-Way Uncertainty Decomposition"])
    if ds_exec_scms:
        exp_compat.extend(["SCM Pathway & Mediation Decomposition", "Intervention & Counterfactual Explanation"])
    if not exp_compat:
        exp_compat = ["Distribution Shift Monitoring (requires reference vs. comparison dataset)"]

    w5 = AdaptiveWorkspaceRecommendation(
        workspace_number=5,
        workspace_id="explainability_reliability",
        workspace_name="Explainability and Reliability",
        nav_page_id="explainability_reliability",
        readiness=WorkspaceReadinessStatus.READY if has_any_upstream else WorkspaceReadinessStatus.CAUTION,
        plain_language_summary=(
            f"Available artifacts to explain/audit: {len(ds_models)} predictive model(s), {len(ds_estimations)} causal estimate(s), "
            f"{len(ds_exec_scms)} live SCM(s), {len(ds_reliabilities)} reliability run(s)."
        ),
        recommended_action=(
            "Run dual-lens explainability (keeping predictive attributions separate from causal pathways) and 7-way reliability auditing."
            if has_any_upstream
            else "Train a predictive baseline or run a causal estimation/SCM first to unlock full explainability and reliability diagnostics."
        ),
        compatible_methods=exp_compat,
        incompatible_or_blocked_methods=["Treating SHAP / feature importance as causal effect (prohibited)"],
        prerequisites=["At least one trained model, causal estimate, or executable SCM for this dataset."],
        warnings=(
            []
            if has_any_upstream
            else ["No trained models, causal estimates, or executable SCMs exist yet for this dataset."]
        ),
        assumptions=["Predictive attributions are strictly tagged associational_only and never conflated with causal pathways."],
        researcher_diagnostics={
            "models": len(ds_models),
            "estimations": len(ds_estimations),
            "executable_scms": len(ds_exec_scms),
            "reliability_runs": len(ds_reliabilities),
        },
    )

    # ── 6. Evidence & Robustness (Stage 11) ─────────────────────────────────
    ev_compat: list[str] = []
    ev_warnings: list[str] = []
    if ds_estimations:
        ev_compat = [
            "Placebo Treatment & Random Common Cause Refutation",
            "Subsample / Bootstrap Stability",
            "Cinelli-Hazlett Partial R² & E-Value Unmeasured Confounding Sensitivity",
            "Alternative Adjustment-Set & Estimator Specification Checks",
        ]
        if any(r.treatment in binary_01_vars for r in ds_estimations):
            ev_compat.append("Rosenbaum Matched Bounds (binary treatment)")
    else:
        ev_warnings.append("Run at least one verified Stage 7 causal effect estimation before running Stage 11 refutation and sensitivity checks.")

    w6 = AdaptiveWorkspaceRecommendation(
        workspace_number=6,
        workspace_id="evidence_robustness",
        workspace_name="Evidence and Robustness",
        nav_page_id="evidence_robustness",
        readiness=WorkspaceReadinessStatus.READY if ds_estimations else WorkspaceReadinessStatus.BLOCKED,
        plain_language_summary=(
            f"{len(ds_estimations)} causal estimate(s) available for refutation and unmeasured-confounding stress tests ({len(ds_evidences)} check(s) completed)."
            if ds_estimations
            else "Blocked until a Stage 7 causal effect estimate exists for this dataset."
        ),
        recommended_action=(
            "Run placebo refutation and E-value / partial-R² sensitivity checks to test how fragile the estimate is to hidden confounding."
            if ds_estimations
            else "Complete Stages 4–7 first to produce an identified causal estimate to stress-test."
        ),
        compatible_methods=ev_compat,
        incompatible_or_blocked_methods=["Evidence checks on purely predictive models (causal estimate required)"],
        prerequisites=["At least one completed Stage 7 EstimationResultRecord for this dataset."],
        warnings=ev_warnings,
        assumptions=["Passing refutation tests strengthens evidence but never proves the absence of unmeasured confounding."],
        researcher_diagnostics={
            "eligible_estimations": len(ds_estimations),
            "completed_evidence_checks": len(ds_evidences),
        },
    )

    # ── 7. Decision Intelligence & Recommendations (Stages 12–14) ───────────
    dec_ready = bool(ds_estimations and (ds_evidences or ds_reliabilities))
    dec_warnings: list[str] = []
    if not ds_estimations:
        dec_warnings.append("No validated causal effect estimate exists yet; decision optimization and recommendations must abstain.")
    elif not ds_evidences:
        dec_warnings.append("Stage 11 Evidence & Robustness checks have not been run; abstention gates may flag insufficient robustness.")
    if domain_summary.multi_domain_detected:
        dec_warnings.append("Do not issue pooled multi-domain recommendations; optimize per domain under domain-specific stakes and governance.")

    w7 = AdaptiveWorkspaceRecommendation(
        workspace_number=7,
        workspace_id="decision_recommendations",
        workspace_name="Decision Intelligence and Recommendations",
        nav_page_id="decision_recommendations",
        readiness=(
            WorkspaceReadinessStatus.READY
            if dec_ready
            else (WorkspaceReadinessStatus.CAUTION if ds_estimations else WorkspaceReadinessStatus.BLOCKED)
        ),
        plain_language_summary=(
            f"Decision utility, mandatory abstention gates, and evidence-linked recommendations ({len(ds_decisions)} decision run(s)) for domain '{domain_summary.detected_domain.value}'."
        ),
        recommended_action=(
            "Compare candidate interventions under explicit costs/constraints and run mandatory abstention gates before issuing recommendations."
            if ds_estimations
            else "Complete causal estimation and robustness testing before evaluating decisions."
        ),
        compatible_methods=["Cost-Benefit & MCDA Utility Evaluation", "Mandatory Abstention Safety Gates", "Evidence-Linked Recommendations"],
        incompatible_or_blocked_methods=["Action recommendations from unvalidated or purely associational predictions (blocked by abstention gates)"],
        prerequisites=["Validated Stage 7 causal estimate; Stage 10 reliability & Stage 11 evidence recommended for non-abstention."],
        warnings=dec_warnings,
        assumptions=[
            f"Domain governance stakes: {metadata.domain.decision_stakes.value}.",
            "Mandatory abstention triggers whenever evidence sufficiency or reliability gates fail.",
        ],
        researcher_diagnostics={
            "domain_stakes": metadata.domain.decision_stakes.value,
            "regulatory_context": metadata.domain.regulatory_context,
            "estimations": len(ds_estimations),
            "evidence_checks": len(ds_evidences),
            "decisions": len(ds_decisions),
        },
    )

    # ── 8. Monitoring & Human Feedback (Stage 15) ───────────────────────────
    mon_warnings: list[str] = []
    if not quality.temporal_columns:
        mon_warnings.append("No timestamp column detected; drift monitoring relies on versioned dataset snapshots.")
    if domain_summary.multi_domain_detected:
        mon_warnings.append("Monitor distribution shift separately per domain stratum to avoid masking stratum-specific drift.")

    w8 = AdaptiveWorkspaceRecommendation(
        workspace_number=8,
        workspace_id="monitoring_feedback",
        workspace_name="Monitoring and Human Feedback",
        nav_page_id="monitoring_feedback",
        readiness=WorkspaceReadinessStatus.READY if not mon_warnings else WorkspaceReadinessStatus.CAUTION,
        plain_language_summary=(
            f"Monitor dataset schema changes, covariate/outcome drift, and human domain feedback ({len(ds_alerts)} active alert(s) system-wide)."
        ),
        recommended_action="Record human reviewer feedback on inferred variable roles and register new snapshots to trigger drift reassessment.",
        compatible_methods=["Schema & Distribution Drift Monitoring", "Outcome Feedback Logging", "Human-in-the-Loop Reassessment"],
        incompatible_or_blocked_methods=[],
        prerequisites=["Baseline dataset profile (this versioned profile serves as the reference schema)."],
        warnings=mon_warnings,
        assumptions=["Human domain expert feedback feeds back into Stage 2/4 assumptions and triggers reassessment."],
        researcher_diagnostics={
            "temporal_columns": quality.temporal_columns,
            "schema_hash": metadata.schema_hash,
            "system_monitoring_alerts": len(ds_alerts),
        },
    )

    return [w1, w2, w3, w4, w5, w6, w7, w8]
