"""Stage 6: Causal Identification Service orchestrating all independent identification components."""

from __future__ import annotations

import time
import uuid
from pathlib import Path
from typing import TYPE_CHECKING, Any

import pandas as pd

from cif.causal_discovery.graph_validator import CausalGraphValidator
from cif.causal_identification.adjustment_finder import AdjustmentSetFinder
from cif.causal_identification.algorithm_registry import IdentificationAlgorithmRegistry
from cif.causal_identification.interface import CausalIdentificationInterface
from cif.causal_identification.metadata_manager import IdentificationMetadataManager
from cif.causal_identification.query_manager import CausalQueryManager
from cif.causal_identification.result_manager import IdentificationResultManager
from cif.causal_identification.validator import CausalIdentificationValidator
from cif.core.exceptions import CausalIdentificationValidationError
from cif.domain_adapters import DomainAdapterRegistry
from cif.schemas.causal import CausalEstimationRequest, CausalGraphMetadata
from cif.schemas.causal_discovery import (
    CandidateCausalGraph,
    CandidateGraphEdge,
    CandidateGraphNode,
    EdgeOrientationStatus,
    EdgeOrigin,
    GraphStructureType,
    StandardEdgeType,
)
from cif.schemas.causal_identification import (
    AdjustmentSetCandidate,
    CausalQuery,
    CausalQueryValidationReport,
    CPDAGOrientationSummary,
    FrontdoorCandidate,
    IdentificationMethodDescriptor,
    IdentificationMethodId,
    IdentificationResultRecord,
    IdentificationStatus,
    InstrumentalVariableAssessment,
    StudyDesignType,
)
from cif.schemas.common import EpistemicStatus, ImplementationStatus
from cif.schemas.dataset import DatasetMetadata, FeatureDataType, FeatureRole

if TYPE_CHECKING:
    from cif.causal_discovery.service import CausalDiscoveryService


class CausalIdentificationService(CausalIdentificationInterface):
    """Production Stage 6 Causal Identification Engine built from independent components."""

    module_id = "causal_identification"
    display_name = "Causal Identification Engine"
    stage_numbers = [6]
    implementation_status = ImplementationStatus.IMPLEMENTED
    algorithmic_capabilities_implemented = True
    planned_phase = "Phase 5"

    def __init__(self, storage_dir: Path) -> None:
        self.algorithm_registry = IdentificationAlgorithmRegistry()
        self.query_manager = CausalQueryManager()
        self.graph_validator = CausalGraphValidator()
        self.validator = CausalIdentificationValidator(
            algorithm_registry=self.algorithm_registry,
            graph_validator=self.graph_validator,
        )
        self.adjustment_finder = AdjustmentSetFinder()
        self.metadata_manager = IdentificationMetadataManager()
        self.result_manager = IdentificationResultManager(storage_dir=storage_dir)

    def list_methods(self) -> list[IdentificationMethodDescriptor]:
        return self.algorithm_registry.list_methods()

    def validate_query(
        self,
        query: CausalQuery,
        df: pd.DataFrame,
        dataset_meta: DatasetMetadata,
        discovery_service: CausalDiscoveryService | None = None,
        domain_registry: DomainAdapterRegistry | None = None,
    ) -> CausalQueryValidationReport:
        normalized = self.query_manager.normalize_query(query)
        graph = self.query_manager.resolve_graph(normalized, discovery_service=discovery_service)
        return self.validator.validate(
            normalized,
            graph,
            df,
            dataset_meta,
            domain_registry=domain_registry,
        )

    def run_identification(
        self,
        query: CausalQuery,
        df: pd.DataFrame,
        dataset_meta: DatasetMetadata,
        *,
        schema_hash: str | None = None,
        discovery_service: CausalDiscoveryService | None = None,
        domain_registry: DomainAdapterRegistry | None = None,
    ) -> IdentificationResultRecord:
        started = time.perf_counter()
        normalized = self.query_manager.normalize_query(query)
        graph = self.query_manager.resolve_graph(normalized, discovery_service=discovery_service)
        val_report = self.validator.validate(
            normalized,
            graph,
            df,
            dataset_meta,
            domain_registry=domain_registry,
        )

        if not val_report.valid:
            detail_summary = " | ".join(val_report.errors)
            msg = (
                f"Causal identification query failed validation: {detail_summary}"
                if detail_summary
                else "Causal identification query failed validation."
            )
            raise CausalIdentificationValidationError(
                msg,
                details=val_report.model_dump(mode="json"),
            )

        self.query_manager.record_query(normalized)
        graph_val = self.graph_validator.validate(graph)
        available_cols = set(df.columns)

        dg, latent_nodes, unresolved_edges = self.adjustment_finder.build_directed_graph(
            graph,
            extra_unobserved_confounders=normalized.unobserved_confounders,
            treatment=normalized.treatment,
            outcome=normalized.outcome,
        )

        is_fully_directed = (
            graph_val.structure_type == GraphStructureType.DAG
            and len(unresolved_edges) == 0
        )

        warnings: list[str] = list(val_report.warnings) + list(val_report.sample_size_warnings)
        failure_explanations: list[str] = []
        valid_adjustment_sets: list[AdjustmentSetCandidate] = []
        frontdoor_candidates: list[FrontdoorCandidate] = []
        iv_assessments: list[InstrumentalVariableAssessment] = []
        cpdag_summary: CPDAGOrientationSummary | None = None
        recommended_adjustment_set: list[str] | None = None
        identified_confounders = self.adjustment_finder.identify_confounders(
            dg, normalized.treatment, normalized.outcome, latent_nodes
        )

        # Case 1: Partially directed CPDAG or unresolved edges
        if not is_fully_directed:
            if normalized.method == IdentificationMethodId.BACKDOOR and normalized.evaluate_admissible_cpdag_orientations:
                cpdag_summary, invariant_sets = self.adjustment_finder.evaluate_cpdag_backdoor_orientations(
                    graph,
                    normalized.treatment,
                    normalized.outcome,
                    available_columns=available_cols,
                    extra_unobserved_confounders=normalized.unobserved_confounders,
                    max_orientations=normalized.max_admissible_orientations,
                )
                valid_adjustment_sets = invariant_sets
                if cpdag_summary.all_orientations_identifiable and valid_adjustment_sets:
                    status = IdentificationStatus.IDENTIFIABLE_UNDER_ASSUMPTIONS
                    is_identifiable = True
                    recommended_adjustment_set = valid_adjustment_sets[0].variables
                    warnings.append(
                        "Identification succeeded only because the adjustment set is invariant across all "
                        f"{cpdag_summary.orientations_evaluated} admissible DAG orientations of the CPDAG."
                    )
                else:
                    status = IdentificationStatus.INSUFFICIENT_GRAPH_INFORMATION
                    is_identifiable = False
                    failure_explanations.append(cpdag_summary.explanation)
            else:
                cpdag_summary = CPDAGOrientationSummary(
                    has_unresolved_orientations=True,
                    unresolved_edge_count=len(unresolved_edges),
                    orientations_evaluated=0,
                    orientations_truncated=False,
                    all_orientations_identifiable=False,
                    invariant_adjustment_sets=[],
                    explanation=(
                        f"Graph '{graph.graph_id}' contains {len(unresolved_edges)} undirected/unresolved edge(s) "
                        f"(structure={graph_val.structure_type.value}). CIF refuses to silently convert a CPDAG "
                        "into a DAG. Provide domain orientation constraints in Stage 4 or enable explicit "
                        "evaluate_admissible_cpdag_orientations for backdoor invariance analysis."
                    ),
                )
                status = IdentificationStatus.INSUFFICIENT_GRAPH_INFORMATION
                is_identifiable = False
                failure_explanations.append(cpdag_summary.explanation)

        # Case 2: Fully directed DAG — evaluate requested criterion
        elif normalized.method == IdentificationMethodId.BACKDOOR:
            valid_adjustment_sets = self.adjustment_finder.find_backdoor_adjustment_sets(
                dg,
                normalized.treatment,
                normalized.outcome,
                latent_nodes=latent_nodes,
                available_columns=available_cols,
            )
            if valid_adjustment_sets:
                status = IdentificationStatus.IDENTIFIABLE_UNDER_ASSUMPTIONS
                is_identifiable = True
                recommended_adjustment_set = valid_adjustment_sets[0].variables
            else:
                status = IdentificationStatus.NOT_IDENTIFIABLE
                is_identifiable = False
                if normalized.unobserved_confounders or latent_nodes:
                    failure_explanations.append(
                        f"No observed adjustment set satisfies the backdoor criterion between '{normalized.treatment}' "
                        f"and '{normalized.outcome}' because unmeasured confounding path(s) remain open."
                    )
                else:
                    failure_explanations.append(
                        f"No valid backdoor adjustment set was found among observed dataset columns for "
                        f"'{normalized.treatment}' -> '{normalized.outcome}' in graph '{graph.graph_id}'."
                    )

        elif normalized.method == IdentificationMethodId.FRONTDOOR:
            frontdoor_candidates = self.adjustment_finder.find_frontdoor_candidates(
                dg,
                normalized.treatment,
                normalized.outcome,
                latent_nodes=latent_nodes,
                available_columns=available_cols,
            )
            valid_fd = [c for c in frontdoor_candidates if c.satisfies_frontdoor]
            if valid_fd:
                status = IdentificationStatus.IDENTIFIABLE_UNDER_ASSUMPTIONS
                is_identifiable = True
                recommended_adjustment_set = valid_fd[0].mediators
                warnings.append(
                    "Frontdoor identification is graphically verified via mediator set "
                    f"[{', '.join(valid_fd[0].mediators)}]. Note: Phase 5 Stage 7 baseline estimators "
                    "estimate backdoor adjustment estimands only; frontdoor structural estimators are not yet implemented."
                )
            else:
                status = IdentificationStatus.NOT_IDENTIFIABLE
                is_identifiable = False
                if frontdoor_candidates:
                    failure_explanations.append(frontdoor_candidates[0].explanation)
                else:
                    failure_explanations.append(
                        f"No observed mediator set between '{normalized.treatment}' and '{normalized.outcome}' "
                        "satisfies Pearl's frontdoor criterion in the supplied DAG."
                    )

        elif normalized.method == IdentificationMethodId.INSTRUMENTAL_VARIABLE:
            iv_assessments = self.adjustment_finder.assess_instrumental_variables(
                dg,
                normalized.treatment,
                normalized.outcome,
                candidate_instruments=normalized.candidate_instruments,
                latent_nodes=latent_nodes,
                available_columns=available_cols,
            )
            eligible_ivs = [a for a in iv_assessments if a.eligible_under_graph]
            if eligible_ivs:
                status = IdentificationStatus.IDENTIFIABLE_UNDER_ASSUMPTIONS
                is_identifiable = True
                recommended_adjustment_set = [a.instrument for a in eligible_ivs[:1]]
                warnings.append(
                    f"Candidate instrument(s) [{', '.join(a.instrument for a in eligible_ivs)}] satisfy "
                    "graphical IV eligibility (relevance, exclusion, independence). Point identification of "
                    "LATE/ATE additionally requires untestable monotonicity or effect homogeneity, and "
                    "empirical first-stage relevance testing. Note: 2SLS IV estimation is not wired in Phase 5 Stage 7."
                )
            else:
                status = IdentificationStatus.NOT_IDENTIFIABLE
                is_identifiable = False
                failure_explanations.append(
                    f"No candidate variable satisfied graphical IV criteria (relevance, exclusion, independence) "
                    f"for '{normalized.treatment}' -> '{normalized.outcome}' under graph '{graph.graph_id}'."
                )
        else:
            status = IdentificationStatus.UNSUPPORTED_IDENTIFICATION_METHOD
            is_identifiable = False
            failure_explanations.append(f"Identification method '{normalized.method}' is unsupported.")

        assumptions = self.metadata_manager.build_assumptions(
            normalized, graph, recommended_adjustment_set
        )
        config_hash = self.metadata_manager.compute_config_hash(normalized, graph)
        duration_ms = round((time.perf_counter() - started) * 1000.0, 2)

        causal_sufficiency_assumed = normalized.method == IdentificationMethodId.BACKDOOR and not bool(
            normalized.unobserved_confounders or latent_nodes
        )
        unmeasured_possible = (
            normalized.study_design != StudyDesignType.EXPERIMENTAL_RCT
            or bool(normalized.unobserved_confounders)
            or bool(latent_nodes)
        )
        selection_warning = (
            "Observational dataset: selection bias and unmodeled sample inclusion mechanisms may distort estimates."
            if normalized.study_design == StudyDesignType.OBSERVATIONAL
            else f"Declared study design '{normalized.study_design.value}': attrition or post-randomization selection bias should still be audited."
        )

        record = IdentificationResultRecord(
            identification_id=f"cid-{uuid.uuid4().hex[:8]}",
            dataset_id=normalized.dataset_id,
            dataset_version=normalized.dataset_version,
            schema_hash=schema_hash,
            graph_id=graph.graph_id,
            graph_name=graph.name,
            graph_structure_type=graph_val.structure_type,
            graph_is_fully_directed=is_fully_directed,
            graph_is_validated_causal_model=False,
            graph_validation_status=graph_val.valid,
            treatment=normalized.treatment,
            outcome=normalized.outcome,
            estimand_type=normalized.estimand_type,
            method=normalized.method,
            status=status,
            is_identifiable=is_identifiable,
            identified_confounders=identified_confounders,
            recommended_adjustment_set=recommended_adjustment_set,
            valid_adjustment_sets=valid_adjustment_sets,
            frontdoor_candidates=frontdoor_candidates,
            iv_assessments=iv_assessments,
            cpdag_orientation_summary=cpdag_summary,
            study_design=normalized.study_design,
            causal_sufficiency_assumed=causal_sufficiency_assumed,
            unmeasured_confounding_possible=unmeasured_possible,
            consistency_and_positivity_assumed=True,
            conditional_exchangeability_assumed=(normalized.method == IdentificationMethodId.BACKDOOR),
            measurement_limitations=list(normalized.measurement_limitations)
            or [
                "Assumes treatment, outcome, and adjustment variables are measured without differential measurement error."
            ],
            selection_bias_warning=selection_warning,
            identification_assumptions=assumptions,
            warnings=warnings,
            failure_explanations=failure_explanations,
            query=normalized,
            config_hash=config_hash,
            sample_size=int(len(df)),
            library_versions=self.metadata_manager.get_library_versions(),
            execution_duration_ms=duration_ms,
            epistemic_status=(
                EpistemicStatus.CAUSAL_IDENTIFIED
                if is_identifiable
                else EpistemicStatus.CAUSAL_HYPOTHESIZED
            ),
            epistemic_disclaimer=self.metadata_manager.build_epistemic_disclaimer(
                graph, normalized, is_identifiable
            ),
        )

        return self.result_manager.save_result(record)

    def get_result(self, identification_id: str) -> IdentificationResultRecord:
        return self.result_manager.get_result(identification_id)

    def list_results(
        self,
        *,
        dataset_id: str | None = None,
        graph_id: str | None = None,
        identifiable_only: bool = False,
    ) -> list[IdentificationResultRecord]:
        return self.result_manager.list_results(
            dataset_id=dataset_id,
            graph_id=graph_id,
            identifiable_only=identifiable_only,
        )

    def get_adjustment_sets(self, identification_id: str) -> list[AdjustmentSetCandidate]:
        return self.result_manager.get_result(identification_id).valid_adjustment_sets

    def identify_estimand(
        self,
        graph: CausalGraphMetadata,
        request: CausalEstimationRequest,
    ) -> dict[str, Any]:
        """Legacy Phase 1 interface adapter bridging CausalGraphMetadata + CausalEstimationRequest."""
        candidate_nodes = [
            CandidateGraphNode(
                node_id=n,
                feature_name=n,
                data_type=FeatureDataType.CONTINUOUS,
                variable_role=FeatureRole.UNASSIGNED,
                source_dataset=graph.dataset_id,
                domain_type=graph.domain.domain_type,
                is_latent=(n in graph.latent_nodes),
            )
            for n in graph.nodes
        ]
        candidate_edges = [
            CandidateGraphEdge(
                edge_id=f"e-{idx}",
                source=e.source,
                target=e.target,
                edge_type=(
                    StandardEdgeType.DIRECTED
                    if e.edge_type.value == "directed"
                    else StandardEdgeType.UNRESOLVED
                    if e.edge_type.value == "bidirected_confounded"
                    else StandardEdgeType.UNDIRECTED
                ),
                discovery_method=e.provenance_source,
                origin=EdgeOrigin.USER_DOMAIN_KNOWLEDGE,
                orientation_status=(
                    EdgeOrientationStatus.DIRECTED
                    if e.edge_type.value == "directed"
                    else EdgeOrientationStatus.UNDIRECTED_EQUIVALENCE
                ),
            )
            for idx, e in enumerate(graph.edges)
        ]
        cand = CandidateCausalGraph(
            graph_id=graph.graph_id,
            name=graph.name,
            dataset_id=graph.dataset_id,
            domain_type=graph.domain.domain_type,
            structure_type=GraphStructureType.DAG if graph.is_dag else GraphStructureType.CPDAG_PARTIALLY_DIRECTED,
            nodes=candidate_nodes,
            edges=candidate_edges,
            directed_edge_count=sum(1 for e in candidate_edges if e.edge_type == StandardEdgeType.DIRECTED),
            undirected_edge_count=sum(1 for e in candidate_edges if e.edge_type == StandardEdgeType.UNDIRECTED),
            unresolved_edge_count=sum(1 for e in candidate_edges if e.edge_type == StandardEdgeType.UNRESOLVED),
        )
        dg, latent_nodes, _ = self.adjustment_finder.build_directed_graph(cand)
        sets = self.adjustment_finder.find_backdoor_adjustment_sets(
            dg,
            request.treatment.name,
            request.outcome.name,
            latent_nodes=latent_nodes,
            available_columns={n for n in graph.nodes if n not in graph.latent_nodes},
        )
        return {
            "graph_id": graph.graph_id,
            "treatment": request.treatment.name,
            "outcome": request.outcome.name,
            "is_identifiable": len(sets) > 0,
            "valid_adjustment_sets": [s.model_dump(mode="json") for s in sets],
        }

    def execute(self, payload: dict[str, Any]) -> dict[str, Any]:
        """Module metadata entrypoint; use /api/v1/causal-identification/* endpoints for query execution."""
        return {
            "module_id": self.module_id,
            "status": self.implementation_status.value,
            "methods_registered": [m.method_id.value for m in self.list_methods()],
            "results_stored": len(self.list_results()),
            "endpoint": "/api/v1/causal-identification/run",
        }
