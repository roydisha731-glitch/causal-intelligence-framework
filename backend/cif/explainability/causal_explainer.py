"""Causal Explainability Orchestrator (Stage 9).

Explains:
- Stage 4/5 Candidate Causal Graphs (parents, children, ancestors, descendants, directed/confounding/ambiguous pathways)
- Stage 6 Causal Identification results (identifiability reasoning & adjustment-set role)
- Stage 7 Causal Effect Estimation results (ATE/ATT, diagnostics, assumptions, and why causal effect != feature importance)
- Stage 8 SCM Pathway Decompositions & Mediation Analyses (linear ANM direct/indirect pathways with strict mediation guards)

Never recomputes Stage 7 estimators and never silently converts CPDAGs into directed DAGs.
"""

from __future__ import annotations

import time
import uuid

from cif.core.exceptions import ExplainabilityRefusedError
from cif.explainability.diagnostics import ExplainabilityDiagnosticsEngine
from cif.explainability.mediation_analyzer import MediationAnalyzer
from cif.explainability.metadata_manager import ExplainabilityMetadataManager
from cif.explainability.pathway_analyzer import CausalPathwayAnalyzer
from cif.explainability.provenance import ExplainabilityProvenanceBuilder
from cif.explainability.registry import ExplainabilityMethodRegistry
from cif.explainability.uncertainty import ExplainabilityUncertaintyBuilder
from cif.explainability.validator import ExplainabilityValidator
from cif.schemas.causal_discovery import CandidateCausalGraph
from cif.schemas.causal_estimation import EstimationResultRecord
from cif.schemas.causal_identification import IdentificationResultRecord
from cif.schemas.common import AssumptionStatus, CausalAssumption, EpistemicStatus
from cif.schemas.counterfactual import SCMModelRecord
from cif.schemas.explainability import (
    CausalEffectExplanationRequest,
    CausalGraphExplanationRequest,
    CausalIdentificationExplanationRequest,
    CausalMediationExplanationRequest,
    CausalPathwayExplanationRequest,
    ExplainabilityMethodId,
    ExplanationDiagnosticsReport,
    ExplanationResultRecord,
    ExplanationStatus,
    ExplanationType,
)


class CausalExplainer:
    """Produces assumption-transparent explanations for Stage 4-8 causal artifacts."""

    def __init__(
        self,
        registry: ExplainabilityMethodRegistry,
        validator: ExplainabilityValidator,
        pathway_analyzer: CausalPathwayAnalyzer,
        mediation_analyzer: MediationAnalyzer,
        diagnostics: ExplainabilityDiagnosticsEngine,
        uncertainty: ExplainabilityUncertaintyBuilder,
        provenance: ExplainabilityProvenanceBuilder,
        metadata: ExplainabilityMetadataManager,
    ) -> None:
        self._registry = registry
        self._validator = validator
        self._pathways = pathway_analyzer
        self._mediation = mediation_analyzer
        self._diagnostics = diagnostics
        self._uncertainty = uncertainty
        self._provenance = provenance
        self._metadata = metadata

    def explain_graph(
        self,
        request: CausalGraphExplanationRequest,
        graph: CandidateCausalGraph,
        *,
        dataset_schema_hash: str | None = None,
    ) -> ExplanationResultRecord:
        started = time.perf_counter()
        val = self._validator.validate_graph_explanation(graph, request.treatment, request.outcome)
        if not val.valid:
            raise ExplainabilityRefusedError(
                val.refusal_reason or "Causal graph explanation refused.",
                details=val.model_dump(mode="json"),
            )

        descriptor = self._registry.get_method(ExplainabilityMethodId.CAUSAL_GRAPH_STRUCTURE)
        assert descriptor is not None
        breakdown, pathways = self._pathways.inspect_graph_structure(
            graph,
            treatment=request.treatment,
            outcome=request.outcome,
            max_paths=request.max_paths,
        )
        diag = self._diagnostics.build_graph_diagnostics(
            graph,
            quality_notes=[
                f"Inspected {len(graph.nodes)} nodes and {len(graph.edges)} edges "
                f"(structure_type={graph.structure_type.value})."
            ],
        )
        unc = self._uncertainty.for_causal(
            descriptor,
            statistical_note="Graph topology depends on finite-sample conditional independence tests or score search in Stage 4.",
            model_note="Alternative discovery algorithms or significance levels can yield different candidate graphs.",
            identification_note=(
                "Graph inspection alone does NOT identify causal effects; run Stage 6 Causal Identification."
            ),
            structural_note=(
                f"Graph has {diag.graph_unresolved_edge_count} unresolved/undirected edge(s) preserved honestly without forced orientation."
            ),
            data_limitations=[
                "Observational discovery cannot rule out latent confounders, selection bias, or measurement error."
            ],
        )

        warnings = list(val.warnings)
        status = (
            ExplanationStatus.QUALIFIED_WITH_WARNINGS
            if warnings
            else ExplanationStatus.COMPLETED_UNDER_ASSUMPTIONS
        )

        if request.treatment and request.outcome:
            summary = (
                f"Candidate graph '{graph.name}' ({graph.structure_type.value}): found "
                f"{breakdown['directed_pathway_count']} directed pathway(s), "
                f"{breakdown['confounding_pathway_count']} confounding backdoor pathway(s), and "
                f"{breakdown['ambiguous_cpdag_pathway_count']} unresolved CPDAG pathway(s) between "
                f"'{request.treatment}' and '{request.outcome}'."
            )
        else:
            summary = (
                f"Candidate graph '{graph.name}' ({graph.structure_type.value}) structural summary: "
                f"{len(graph.nodes)} nodes, {len(graph.edges)} edges "
                f"({diag.graph_unresolved_edge_count} unresolved/undirected)."
            )

        return ExplanationResultRecord(
            explanation_id=f"exp-{uuid.uuid4().hex[:8]}",
            explanation_type=ExplanationType.CAUSAL_GRAPH,
            method=ExplainabilityMethodId.CAUSAL_GRAPH_STRUCTURE,
            method_display_name=descriptor.display_name,
            status=status,
            dataset_id=graph.dataset_id,
            dataset_schema_hash=dataset_schema_hash,
            graph_id=graph.graph_id,
            graph_structure_type=graph.structure_type,
            is_causal_claim=True,
            epistemic_status=EpistemicStatus.CAUSAL_HYPOTHESIZED,
            epistemic_disclaimer=self._provenance.causal_disclaimer(
                f"candidate graph '{graph.graph_id}'", validated=graph.is_validated_causal_model
            ),
            summary=summary,
            pathways=pathways,
            structured_breakdown=breakdown,
            assumptions=[
                CausalAssumption(
                    assumption_id=f"graph-exp-{i + 1}",
                    name=f"Graph Structure Assumption {i + 1}",
                    description=txt,
                    status=AssumptionStatus.DECLARED_UNTESTED,
                    testable=False,
                )
                for i, txt in enumerate(descriptor.assumptions)
            ],
            warnings=warnings,
            limitations=list(descriptor.limitations),
            diagnostics=diag,
            uncertainty=unc,
            provenance=self._provenance.build_lineage(
                explanation_type=ExplanationType.CAUSAL_GRAPH.value,
                method=ExplainabilityMethodId.CAUSAL_GRAPH_STRUCTURE.value,
                dataset_id=graph.dataset_id,
                dataset_schema_hash=dataset_schema_hash,
                graph_id=graph.graph_id,
                extra={"treatment": request.treatment, "outcome": request.outcome},
            ),
            library_versions=self._metadata.get_library_versions(),
            execution_duration_ms=round((time.perf_counter() - started) * 1000.0, 2),
        )

    def explain_identification(
        self,
        request: CausalIdentificationExplanationRequest,
        id_result: IdentificationResultRecord,
    ) -> ExplanationResultRecord:
        started = time.perf_counter()
        descriptor = self._registry.get_method(ExplainabilityMethodId.IDENTIFICATION_EXPLANATION)
        assert descriptor is not None

        adj_sets = [
            {
                "variables": s.variables,
                "is_minimal": s.is_minimal,
                "blocks_all_backdoor_paths": s.blocks_all_backdoor_paths,
                "contains_descendants_of_treatment": s.contains_descendants_of_treatment,
                "explanation": s.explanation,
            }
            for s in id_result.valid_adjustment_sets
        ]
        frontdoor_items = [c.model_dump(mode="json") for c in id_result.frontdoor_candidates]
        iv_items = [iv.model_dump(mode="json") for iv in id_result.iv_assessments]

        if id_result.is_identifiable:
            rec_adj = id_result.recommended_adjustment_set
            adj_desc = (
                f"recommended adjustment set {rec_adj}"
                if rec_adj is not None
                else "graphical identification criterion satisfied"
            )
            summary = (
                f"Stage 6 query '{id_result.treatment} -> {id_result.outcome}' ({id_result.estimand_type.value}) "
                f"is IDENTIFIABLE via {id_result.method.value} under declared graph assumptions ({adj_desc})."
            )
            ep_status = EpistemicStatus.CAUSAL_IDENTIFIED
        else:
            reason = (
                id_result.failure_explanations[0]
                if id_result.failure_explanations
                else f"Identification status: {id_result.status.value}."
            )
            summary = (
                f"Stage 6 query '{id_result.treatment} -> {id_result.outcome}' is NOT identifiable via "
                f"{id_result.method.value} ({id_result.status.value}): {reason}"
            )
            ep_status = EpistemicStatus.ABSTAINED

        unresolved_count = (
            id_result.cpdag_orientation_summary.unresolved_edge_count
            if id_result.cpdag_orientation_summary
            else 0
        )
        assumption_gaps: list[str] = []
        if id_result.unmeasured_confounding_possible:
            assumption_gaps.append("Unmeasured confounding remains possible and cannot be ruled out by the graph alone.")
        if not id_result.graph_is_fully_directed:
            assumption_gaps.append(
                f"Source graph is partially directed ({unresolved_count} unresolved edge(s)); "
                "orientation uncertainty directly affects identifiability."
            )
        if not id_result.is_identifiable:
            assumption_gaps.extend(id_result.failure_explanations)

        diag = ExplanationDiagnosticsReport(
            graph_unresolved_edge_count=unresolved_count,
            assumption_gaps=assumption_gaps,
            quality_notes=[
                f"Evaluated Stage 6 identification artifact '{id_result.identification_id}' without altering its graph or verdict."
            ],
        )
        unc = self._uncertainty.for_causal(
            descriptor,
            statistical_note="Graphical identification is exact given the assumed graph; it does not estimate finite-sample variance.",
            model_note="Nonparametric graphical identification does not specify functional form; functional-form choices occur in Stage 7.",
            identification_note=(
                f"Identification status is '{id_result.status.value}'. Validity hinges on graph correctness, "
                f"causal_sufficiency_assumed={id_result.causal_sufficiency_assumed}, and conditional exchangeability."
            ),
            structural_note=(
                "Graph is a candidate causal structure (not an independently validated causal model)."
            ),
            data_limitations=list(id_result.measurement_limitations) + [id_result.selection_bias_warning],
        )

        warnings = list(id_result.warnings)
        if not id_result.is_identifiable:
            warnings.append("Query is NOT identifiable under the supplied graph; downstream effect estimation must abstain.")

        return ExplanationResultRecord(
            explanation_id=f"exp-{uuid.uuid4().hex[:8]}",
            explanation_type=ExplanationType.CAUSAL_IDENTIFICATION,
            method=ExplainabilityMethodId.IDENTIFICATION_EXPLANATION,
            method_display_name=descriptor.display_name,
            status=(
                ExplanationStatus.QUALIFIED_WITH_WARNINGS
                if warnings
                else ExplanationStatus.COMPLETED_UNDER_ASSUMPTIONS
            ),
            dataset_id=id_result.dataset_id,
            dataset_schema_hash=id_result.schema_hash,
            graph_id=id_result.graph_id,
            graph_structure_type=id_result.graph_structure_type,
            identification_id=id_result.identification_id,
            is_causal_claim=True,
            epistemic_status=ep_status,
            epistemic_disclaimer=self._provenance.causal_disclaimer(
                f"Stage 6 identification '{id_result.identification_id}'", validated=False
            ),
            summary=summary,
            structured_breakdown={
                "treatment": id_result.treatment,
                "outcome": id_result.outcome,
                "estimand_type": id_result.estimand_type.value,
                "identification_method": id_result.method.value,
                "identification_status": id_result.status.value,
                "is_identifiable": id_result.is_identifiable,
                "identified_confounders": id_result.identified_confounders,
                "recommended_adjustment_set": id_result.recommended_adjustment_set,
                "valid_adjustment_sets": adj_sets,
                "adjustment_set_role": (
                    "Conditioning on the adjustment set blocks all non-causal backdoor paths between treatment and outcome "
                    "without conditioning on descendants of treatment (avoiding collider bias and post-treatment bias)."
                    if id_result.is_identifiable
                    else "No valid adjustment set was established under the supplied graph and criterion."
                ),
                "frontdoor_candidates": frontdoor_items,
                "iv_assessments": iv_items,
                "cpdag_orientation_summary": (
                    id_result.cpdag_orientation_summary.model_dump(mode="json")
                    if id_result.cpdag_orientation_summary
                    else None
                ),
                "failure_explanations": id_result.failure_explanations,
                "study_design": id_result.study_design.value,
            },
            assumptions=list(id_result.identification_assumptions),
            warnings=warnings,
            limitations=list(descriptor.limitations),
            diagnostics=diag,
            uncertainty=unc,
            provenance=self._provenance.build_lineage(
                explanation_type=ExplanationType.CAUSAL_IDENTIFICATION.value,
                method=ExplainabilityMethodId.IDENTIFICATION_EXPLANATION.value,
                dataset_id=id_result.dataset_id,
                dataset_schema_hash=id_result.schema_hash,
                graph_id=id_result.graph_id,
                identification_id=id_result.identification_id,
            ),
            library_versions=self._metadata.get_library_versions(),
            execution_duration_ms=round((time.perf_counter() - started) * 1000.0, 2),
        )

    def explain_effect(
        self,
        request: CausalEffectExplanationRequest,
        est_result: EstimationResultRecord,
    ) -> ExplanationResultRecord:
        """Explains a Stage 7 causal effect artifact WITHOUT recomputing any Stage 7 estimator."""
        started = time.perf_counter()
        descriptor = self._registry.get_method(ExplainabilityMethodId.EFFECT_ESTIMATION_EXPLANATION)
        assert descriptor is not None

        ate = est_result.ate
        att = est_result.att
        d = est_result.diagnostics

        ate_str = (
            f"ATE = {ate.estimate:.4f} (95% CI [{ate.ci_lower:.4f}, {ate.ci_upper:.4f}], SE={ate.standard_error:.4f})"
            if ate.estimate is not None and ate.ci_lower is not None and ate.ci_upper is not None and ate.standard_error is not None
            else f"ATE = {ate.estimate}" if ate.estimate is not None else f"ATE unavailable ({ate.unavailable_reason})"
        )
        att_str = (
            f"ATT = {att.estimate:.4f}" if att.supported and att.estimate is not None else "ATT not supported/computed"
        )

        summary = (
            f"Stage 7 causal effect explanation for '{est_result.treatment} -> {est_result.outcome}' via "
            f"{est_result.estimator_display_name} adjusting for {est_result.adjustment_set or ['(empty set)']}: "
            f"{ate_str}; {att_str}. Status: {est_result.status.value}."
        )

        assumption_gaps: list[str] = []
        if est_result.unmeasured_confounding_possible:
            assumption_gaps.append("Unmeasured confounding may bias the estimated causal effect.")
        if d.propensity_overlap.applicable and d.propensity_overlap.positivity_adequate is False:
            assumption_gaps.append("Propensity score overlap / positivity diagnostics flagged inadequacy.")
        if d.balance_adequate is False:
            assumption_gaps.append("Post-adjustment covariate balance (SMD) remained above threshold.")
        if d.weight_diagnostics.applicable and d.weight_diagnostics.weights_stable is False:
            assumption_gaps.append("Inverse probability weight diagnostics flagged extreme weights or low ESS.")

        diag = ExplanationDiagnosticsReport(
            assumption_gaps=assumption_gaps,
            quality_notes=[
                f"Consumed persisted Stage 7 artifact '{est_result.estimation_id}' directly (zero estimator recomputation).",
                f"Sample size={d.sample_size}, effective_sample_size={d.effective_sample_size}, "
                f"max_abs_smd_before={d.max_abs_smd_before}, max_abs_smd_after={d.max_abs_smd_after}.",
            ],
        )

        ub = est_result.uncertainty_breakdown
        unc = self._uncertainty.for_causal(
            descriptor,
            statistical_note=f"{ub.statistical_uncertainty_note} {ub.narrow_ci_caveat}",
            model_note=ub.model_uncertainty_note,
            identification_note=ub.identification_uncertainty_note,
            structural_note="Stage 7 estimates population average treatment effects under backdoor adjustment; it does not specify individual-level SCM noise equations.",
            data_limitations=list(ub.data_limitations) + list(est_result.measurement_limitations),
        )

        warnings = list(est_result.warnings) + list(d.diagnostic_warnings)
        return ExplanationResultRecord(
            explanation_id=f"exp-{uuid.uuid4().hex[:8]}",
            explanation_type=ExplanationType.CAUSAL_EFFECT,
            method=ExplainabilityMethodId.EFFECT_ESTIMATION_EXPLANATION,
            method_display_name=descriptor.display_name,
            status=(
                ExplanationStatus.QUALIFIED_WITH_WARNINGS
                if warnings
                else ExplanationStatus.COMPLETED_UNDER_ASSUMPTIONS
            ),
            dataset_id=est_result.dataset_id,
            dataset_schema_hash=est_result.schema_hash,
            graph_id=est_result.graph_id,
            graph_structure_type=est_result.graph_structure_type,
            identification_id=est_result.identification_id,
            estimation_id=est_result.estimation_id,
            is_causal_claim=True,
            epistemic_status=est_result.epistemic_status,
            epistemic_disclaimer=self._provenance.causal_disclaimer(
                f"Stage 7 effect estimation '{est_result.estimation_id}'", validated=False
            ),
            summary=summary,
            structured_breakdown={
                "treatment": est_result.treatment,
                "outcome": est_result.outcome,
                "estimator": est_result.estimator.value,
                "estimator_display_name": est_result.estimator_display_name,
                "estimator_selection_reason": est_result.estimator_selection_reason,
                "identification_method": est_result.identification_method.value,
                "adjustment_set": est_result.adjustment_set,
                "adjustment_set_role": (
                    "Variables included to adjust for confounding between treatment and outcome under the Stage 6 identification strategy."
                ),
                "ate": ate.model_dump(mode="json"),
                "att": att.model_dump(mode="json"),
                "estimation_status": est_result.status.value,
                "diagnostics_summary": {
                    "sample_size": d.sample_size,
                    "treated_count": d.treated_count,
                    "control_count": d.control_count,
                    "effective_sample_size": d.effective_sample_size,
                    "positivity_adequate": d.propensity_overlap.positivity_adequate,
                    "balance_adequate": d.balance_adequate,
                    "max_abs_smd_before": d.max_abs_smd_before,
                    "max_abs_smd_after": d.max_abs_smd_after,
                    "weights_stable": d.weight_diagnostics.weights_stable,
                },
                "why_not_predictive_feature_importance": (
                    "This Stage 7 causal effect targets E[Y(1) - Y(0)] under an explicit causal graph, backdoor "
                    "adjustment set, positivity, and exchangeability assumptions. Predictive feature importance (Stage 3 "
                    "SHAP/permutation) only measures how much a predictive model uses a feature to reduce prediction error "
                    "under observational correlations and can be large for non-causal proxies or small for true causes."
                ),
                "study_design": est_result.study_design.value,
                "unmeasured_confounding_possible": est_result.unmeasured_confounding_possible,
                "selection_bias_warning": est_result.selection_bias_warning,
            },
            assumptions=list(est_result.assumptions),
            warnings=warnings,
            limitations=list(est_result.limitations) + list(descriptor.limitations),
            diagnostics=diag,
            uncertainty=unc,
            provenance=self._provenance.build_lineage(
                explanation_type=ExplanationType.CAUSAL_EFFECT.value,
                method=ExplainabilityMethodId.EFFECT_ESTIMATION_EXPLANATION.value,
                dataset_id=est_result.dataset_id,
                dataset_schema_hash=est_result.schema_hash,
                graph_id=est_result.graph_id,
                identification_id=est_result.identification_id,
                estimation_id=est_result.estimation_id,
            ),
            random_seed=est_result.random_seed,
            library_versions=self._metadata.get_library_versions(),
            execution_duration_ms=round((time.perf_counter() - started) * 1000.0, 2),
        )

    def explain_pathways(
        self,
        request: CausalPathwayExplanationRequest,
        scm: SCMModelRecord,
    ) -> ExplanationResultRecord:
        started = time.perf_counter()
        val = self._validator.validate_scm_pathway_or_mediation(
            ExplanationType.CAUSAL_PATHWAYS,
            ExplainabilityMethodId.SCM_PATHWAY_DECOMPOSITION,
            scm,
            request.treatment,
            request.outcome,
        )
        if not val.valid:
            raise ExplainabilityRefusedError(
                val.refusal_reason or "SCM pathway explanation refused.",
                details=val.model_dump(mode="json"),
            )

        descriptor = self._registry.get_method(ExplainabilityMethodId.SCM_PATHWAY_DECOMPOSITION)
        assert descriptor is not None
        pathways, total_eff, direct_eff, indirect_eff = self._pathways.decompose_scm_pathways(
            scm, request.treatment, request.outcome, max_paths=request.max_paths
        )

        warnings = list(val.warnings)
        if not pathways:
            warnings.append(
                f"No directed pathway exists from '{request.treatment}' to '{request.outcome}' in SCM '{scm.scm_id}' "
                "(structural total effect = 0.0)."
            )

        diag = ExplanationDiagnosticsReport(
            assumption_gaps=[
                "Pathway products rely on linear additive-noise structural equations (no nonlinearities or treatment-mediator interactions)."
            ]
            + (["Source SCM is unverified research-mode."] if scm.research_mode_unverified else []),
            quality_notes=[
                f"Decomposed {len(pathways)} directed pathway(s) in linear ANM '{scm.scm_id}': "
                f"direct={direct_eff}, indirect={indirect_eff}, total={total_eff}."
            ],
        )
        unc = self._uncertainty.for_causal(
            descriptor,
            statistical_note="Path products multiply OLS-fitted edge coefficients; estimation error compounds across longer paths.",
            model_note="Assumes linear additive-noise functional forms with zero interaction terms across every edge along each path.",
            identification_note=(
                f"Linked Stage 6 identification: {scm.identification_id or 'none'}. "
                "Pathway algebraic sums do not prove causal identification."
            ),
            structural_note=f"Mean equation R^2 across fitted SCM equations: {scm.diagnostics.mean_r_squared}.",
        )

        summary = (
            f"Linear SCM '{scm.scm_id}' pathway decomposition ({request.treatment} -> {request.outcome}): "
            f"total={total_eff:.4f} (direct={direct_eff:.4f}, indirect={indirect_eff:.4f}) across "
            f"{len(pathways)} directed pathway(s)."
        )

        return ExplanationResultRecord(
            explanation_id=f"exp-{uuid.uuid4().hex[:8]}",
            explanation_type=ExplanationType.CAUSAL_PATHWAYS,
            method=ExplainabilityMethodId.SCM_PATHWAY_DECOMPOSITION,
            method_display_name=descriptor.display_name,
            status=(
                ExplanationStatus.QUALIFIED_WITH_WARNINGS
                if warnings
                else ExplanationStatus.COMPLETED_UNDER_ASSUMPTIONS
            ),
            dataset_id=scm.dataset_id,
            dataset_schema_hash=scm.schema_hash,
            graph_id=scm.graph_id,
            graph_structure_type=scm.graph_structure_type,
            identification_id=scm.identification_id,
            scm_id=scm.scm_id,
            is_causal_claim=True,
            epistemic_status=scm.epistemic_status,
            epistemic_disclaimer=self._provenance.causal_disclaimer(
                f"linear SCM pathway decomposition '{scm.scm_id}'", validated=scm.graph_independently_validated
            ),
            summary=summary,
            pathways=pathways,
            structured_breakdown={
                "treatment": request.treatment,
                "outcome": request.outcome,
                "total_effect_linear_scm": total_eff,
                "direct_effect_linear_scm": direct_eff,
                "indirect_effect_linear_scm": indirect_eff,
                "pathway_count": len(pathways),
                "scm_equations_involved": [
                    {
                        "variable": eq.variable,
                        "equation_display": eq.formula_display,
                        "r_squared": eq.r_squared,
                    }
                    for eq in scm.equations
                    if any(eq.variable in p.nodes[1:] for p in pathways)
                ],
            },
            assumptions=list(scm.assumptions),
            warnings=warnings,
            limitations=list(descriptor.limitations),
            diagnostics=diag,
            uncertainty=unc,
            provenance=self._provenance.build_lineage(
                explanation_type=ExplanationType.CAUSAL_PATHWAYS.value,
                method=ExplainabilityMethodId.SCM_PATHWAY_DECOMPOSITION.value,
                dataset_id=scm.dataset_id,
                dataset_schema_hash=scm.schema_hash,
                graph_id=scm.graph_id,
                identification_id=scm.identification_id,
                scm_id=scm.scm_id,
            ),
            random_seed=scm.random_seed,
            library_versions=self._metadata.get_library_versions(),
            execution_duration_ms=round((time.perf_counter() - started) * 1000.0, 2),
        )

    def explain_mediation(
        self,
        request: CausalMediationExplanationRequest,
        scm: SCMModelRecord,
        identification: IdentificationResultRecord | None = None,
    ) -> ExplanationResultRecord:
        started = time.perf_counter()
        val = self._validator.validate_scm_pathway_or_mediation(
            ExplanationType.CAUSAL_MEDIATION,
            ExplainabilityMethodId.SCM_MEDIATION_ANALYSIS,
            scm,
            request.treatment,
            request.outcome,
            mediators=request.mediators,
        )
        if not val.valid:
            raise ExplainabilityRefusedError(
                val.refusal_reason or "Causal mediation explanation refused.",
                details=val.model_dump(mode="json"),
            )

        descriptor = self._registry.get_method(ExplainabilityMethodId.SCM_MEDIATION_ANALYSIS)
        assert descriptor is not None
        pathways, breakdown, med_warnings = self._mediation.analyze(
            scm,
            request.treatment,
            request.outcome,
            requested_mediators=request.mediators,
            identification=identification,
            assume_sequential_ignorability=request.assume_sequential_ignorability,
        )

        warnings = list(val.warnings) + med_warnings
        classification = breakdown["mediation_classification"]
        is_identified = classification == "causally_identified_under_sequential_ignorability"

        diag = ExplanationDiagnosticsReport(
            assumption_gaps=[
                w
                for w in med_warnings
                if "Sequential ignorability" in w or "No verified Stage 6" in w or "Multiple serial mediators" in w
            ],
            quality_notes=[
                f"Mediation classification: {classification}.",
                f"Direct={breakdown['direct_effect_linear_scm']}, "
                f"Indirect={breakdown['total_indirect_effect_linear_scm']}, "
                f"Total={breakdown['total_effect_linear_scm']}.",
            ],
        )
        unc = self._uncertainty.for_causal(
            descriptor,
            statistical_note="Mediated products multiply fitted SCM coefficients; finite-sample error compounds across edges.",
            model_note="Assumes additive linearity without treatment-mediator interaction terms.",
            identification_note=(
                "Requires sequential ignorability (no unmeasured T-M, M-Y, or treatment-induced M-Y confounders), "
                "which is untestable from observational data alone."
            ),
            structural_note=(
                "Multi-mediator serial pathways do not have a unique additive per-mediator decomposition."
                if breakdown["multi_mediator_non_unique_decomposition"]
                else "Single-layer or parallel linear mediators decomposed algebraically under the fitted SCM."
            ),
        )

        summary = (
            f"SCM mediation analysis ({request.treatment} -> {request.outcome}) classified as "
            f"'{classification}': direct={breakdown['direct_effect_linear_scm']:.4f}, "
            f"indirect={breakdown['total_indirect_effect_linear_scm']:.4f}, "
            f"total={breakdown['total_effect_linear_scm']:.4f}."
        )

        return ExplanationResultRecord(
            explanation_id=f"exp-{uuid.uuid4().hex[:8]}",
            explanation_type=ExplanationType.CAUSAL_MEDIATION,
            method=ExplainabilityMethodId.SCM_MEDIATION_ANALYSIS,
            method_display_name=descriptor.display_name,
            status=(
                ExplanationStatus.QUALIFIED_WITH_WARNINGS
                if warnings
                else ExplanationStatus.COMPLETED_UNDER_ASSUMPTIONS
            ),
            dataset_id=scm.dataset_id,
            dataset_schema_hash=scm.schema_hash,
            graph_id=scm.graph_id,
            graph_structure_type=scm.graph_structure_type,
            identification_id=identification.identification_id if identification else scm.identification_id,
            scm_id=scm.scm_id,
            is_causal_claim=True,
            epistemic_status=(
                EpistemicStatus.CAUSAL_ESTIMATED_UNVERIFIED
                if is_identified
                else EpistemicStatus.CAUSAL_HYPOTHESIZED
            ),
            epistemic_disclaimer=self._provenance.causal_disclaimer(
                f"mediation analysis on SCM '{scm.scm_id}'", validated=False
            ),
            summary=summary,
            pathways=pathways,
            structured_breakdown=breakdown,
            assumptions=list(scm.assumptions)
            + [
                CausalAssumption(
                    assumption_id="mediation-seq-ign",
                    name="Sequential Ignorability (Mediation)",
                    description=(
                        "No unmeasured treatment-mediator, mediator-outcome, or treatment-induced mediator-outcome confounders."
                    ),
                    status=(
                        AssumptionStatus.DECLARED_UNTESTED
                        if request.assume_sequential_ignorability
                        else AssumptionStatus.UNTESTABLE_BY_DATA
                    ),
                    testable=False,
                )
            ],
            warnings=warnings,
            limitations=list(descriptor.limitations),
            diagnostics=diag,
            uncertainty=unc,
            provenance=self._provenance.build_lineage(
                explanation_type=ExplanationType.CAUSAL_MEDIATION.value,
                method=ExplainabilityMethodId.SCM_MEDIATION_ANALYSIS.value,
                dataset_id=scm.dataset_id,
                dataset_schema_hash=scm.schema_hash,
                graph_id=scm.graph_id,
                identification_id=identification.identification_id if identification else scm.identification_id,
                scm_id=scm.scm_id,
                extra={"assume_sequential_ignorability": request.assume_sequential_ignorability},
            ),
            random_seed=scm.random_seed,
            library_versions=self._metadata.get_library_versions(),
            execution_duration_ms=round((time.perf_counter() - started) * 1000.0, 2),
        )
