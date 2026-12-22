"""Causal Query & Graph Pre-Identification Validator (Section 4)."""

from __future__ import annotations

import pandas as pd

from cif.causal_discovery.graph_validator import CausalGraphValidator
from cif.causal_discovery.temporal_guard import (
    audit_graph_temporal_contradictions,
    audit_query_temporal_plausibility,
)
from cif.causal_identification.algorithm_registry import IdentificationAlgorithmRegistry
from cif.causal_identification.query_manager import CausalQueryManager
from cif.domain_adapters import DomainAdapterRegistry
from cif.schemas.causal_discovery import CandidateCausalGraph, GraphStructureType
from cif.schemas.causal_identification import (
    CausalQuery,
    CausalQueryValidationReport,
    IdentificationMethodId,
)
from cif.schemas.dataset import DatasetMetadata


class CausalIdentificationValidator:
    """Validates causal queries against dataset metadata, tabular support, and graph structure."""

    MIN_RECOMMENDED_ROWS = 50
    MIN_HARD_ROWS = 10

    def __init__(
        self,
        algorithm_registry: IdentificationAlgorithmRegistry | None = None,
        graph_validator: CausalGraphValidator | None = None,
    ) -> None:
        self._registry = algorithm_registry or IdentificationAlgorithmRegistry()
        self._graph_validator = graph_validator or CausalGraphValidator()

    def validate(
        self,
        query: CausalQuery,
        graph: CandidateCausalGraph,
        df: pd.DataFrame,
        dataset_meta: DatasetMetadata,
        *,
        domain_registry: DomainAdapterRegistry | None = None,
    ) -> CausalQueryValidationReport:
        errors: list[str] = []
        warnings: list[str] = []
        sample_size_warnings: list[str] = []

        if query.treatment == query.outcome:
            errors.append(
                f"Treatment and outcome variables must be distinct (both set to '{query.treatment}')."
            )

        if self._registry.get_method(query.method) is None:
            errors.append(f"Unsupported identification method '{query.method}'.")

        # Validate dataset existence/rows
        row_count = int(len(df))
        if row_count == 0:
            errors.append("Selected dataset contains zero rows.")
        elif row_count < self.MIN_HARD_ROWS:
            errors.append(
                f"Dataset has only {row_count} rows; at least {self.MIN_HARD_ROWS} observations are required."
            )
        elif row_count < self.MIN_RECOMMENDED_ROWS:
            sample_size_warnings.append(
                f"Small sample size ({row_count} rows; recommended >= {self.MIN_RECOMMENDED_ROWS}). "
                "Downstream effect estimates may have wide confidence intervals and unstable overlap."
            )

        # Validate treatment & outcome presence in dataset
        if query.treatment not in df.columns:
            errors.append(f"Treatment variable '{query.treatment}' does not exist in dataset '{query.dataset_id}'.")
        if query.outcome not in df.columns:
            errors.append(f"Outcome variable '{query.outcome}' does not exist in dataset '{query.dataset_id}'.")

        # Validate graph-to-dataset association (reject cross-dataset mismatches)
        if graph.dataset_id and graph.dataset_id != query.dataset_id:
            errors.append(
                f"Candidate graph '{graph.graph_id}' belongs to dataset '{graph.dataset_id}', "
                f"which does not match queried dataset '{query.dataset_id}'. "
                "Select a candidate causal graph discovered on the queried dataset."
            )
        if (
            graph.dataset_version
            and query.dataset_version
            and graph.dataset_version != query.dataset_version
        ):
            warnings.append(
                f"Candidate graph '{graph.graph_id}' was discovered on dataset_version='{graph.dataset_version}', "
                f"whereas the causal query targets dataset_version='{query.dataset_version}'."
            )

        # Validate graph nodes & structural validity
        node_names = {n.node_id for n in graph.nodes}
        if query.treatment not in node_names:
            errors.append(
                f"Treatment variable '{query.treatment}' is not a node in candidate graph '{graph.graph_id}'."
            )
        if query.outcome not in node_names:
            errors.append(
                f"Outcome variable '{query.outcome}' is not a node in candidate graph '{graph.graph_id}'."
            )

        graph_val = self._graph_validator.validate(graph)
        if not graph_val.valid:
            errors.append(
                f"Candidate graph '{graph.graph_id}' failed structural validation: "
                + "; ".join(graph_val.errors)
            )
        if graph_val.has_cycles:
            errors.append(
                "Candidate graph contains directed cycles and cannot be used for DAG causal identification."
            )

        # Reject temporal-ordering contradictions and impossible causal directions
        temporal_contradictions = audit_graph_temporal_contradictions(
            graph, dataset_meta, domain_registry=domain_registry
        )
        if temporal_contradictions:
            errors.append(
                f"Candidate graph '{graph.graph_id}' contains {len(temporal_contradictions)} temporal/domain "
                "contradiction(s): "
                + " ".join(temporal_contradictions)
                + " Supply explicit temporal_tiers / forbidden_edges in Stage 4 Causal Discovery before running Stage 6 identification."
            )

        query_temporal_errors = audit_query_temporal_plausibility(
            query.treatment,
            query.outcome,
            graph,
            dataset_meta,
            domain_registry=domain_registry,
        )
        errors.extend(query_temporal_errors)

        # Check graph-dataset compatibility for observed nodes
        missing_graph_cols = [n.node_id for n in graph.nodes if not n.is_latent and n.node_id not in df.columns]
        if missing_graph_cols:
            warnings.append(
                f"Graph declares observed node(s) absent from dataset '{query.dataset_id}': "
                f"{', '.join(missing_graph_cols)}. They cannot be used in an empirical adjustment set."
            )

        # Check orientation completeness (CPDAG / undirected warning — never silently convert)
        if graph_val.structure_type in (
            GraphStructureType.CPDAG_PARTIALLY_DIRECTED,
            GraphStructureType.UNDIRECTED,
        ):
            warnings.append(
                f"Candidate graph '{graph.graph_id}' is partially directed / undirected ({graph_val.structure_type.value}). "
                "CIF will NOT silently orient undirected edges into a DAG."
            )

        # Validate candidate instruments when IV is selected or provided
        for inst in query.candidate_instruments:
            if inst not in node_names:
                errors.append(f"Candidate instrument '{inst}' is not a node in graph '{graph.graph_id}'.")
            if inst in (query.treatment, query.outcome):
                errors.append(f"Candidate instrument '{inst}' cannot be the treatment or outcome variable.")
            if inst not in df.columns:
                warnings.append(f"Candidate instrument '{inst}' is not present in dataset '{query.dataset_id}'.")

        # Validate variable support and roles
        t_summary = CausalQueryManager.summarize_variable_support(df, query.treatment, dataset_meta)
        y_summary = CausalQueryManager.summarize_variable_support(df, query.outcome, dataset_meta)

        if t_summary.get("present_in_dataset"):
            if not t_summary.get("is_numeric"):
                errors.append(
                    f"Treatment variable '{query.treatment}' has non-numeric dtype '{t_summary.get('dtype')}'. "
                    "Explicitly encode treatment to numeric (e.g., 0/1) in Stage 2 preprocessing before causal analysis."
                )
            elif int(t_summary.get("unique_values", 0)) < 2:
                errors.append(
                    f"Treatment variable '{query.treatment}' is constant (fewer than 2 distinct values); "
                    "causal contrast cannot be identified or estimated."
                )
            if t_summary.get("declared_role") == "outcome":
                warnings.append(
                    f"Variable '{query.treatment}' was registered with role 'outcome' in dataset metadata, "
                    "but is queried as treatment."
                )

        if y_summary.get("present_in_dataset"):
            if not y_summary.get("is_numeric"):
                errors.append(
                    f"Outcome variable '{query.outcome}' has non-numeric dtype '{y_summary.get('dtype')}'. "
                    "Explicitly encode outcome to numeric in Stage 2 preprocessing before causal analysis."
                )
            elif int(y_summary.get("unique_values", 0)) < 2:
                warnings.append(
                    f"Outcome variable '{query.outcome}' has fewer than 2 distinct non-null values."
                )
            if y_summary.get("declared_role") == "treatment":
                warnings.append(
                    f"Variable '{query.outcome}' was registered with role 'treatment' in dataset metadata, "
                    "but is queried as outcome."
                )

        if query.method == IdentificationMethodId.INSTRUMENTAL_VARIABLE and not query.candidate_instruments:
            warnings.append(
                "No candidate_instruments were explicitly specified; CIF will screen non-treatment/non-outcome "
                "graph nodes for graphical IV eligibility."
            )

        if query.unobserved_confounders:
            warnings.append(
                f"Declared unobserved confounder(s): {', '.join(query.unobserved_confounders)}. "
                "Backdoor identification cannot adjust for unobserved variables; consider frontdoor or IV eligibility."
            )

        return CausalQueryValidationReport(
            valid=len(errors) == 0,
            dataset_id=query.dataset_id,
            dataset_version=query.dataset_version,
            graph_id=graph.graph_id,
            treatment=query.treatment,
            outcome=query.outcome,
            method=query.method,
            graph_structure_type=graph_val.structure_type,
            dataset_row_count=row_count,
            treatment_support_summary=t_summary,
            outcome_support_summary=y_summary,
            errors=errors,
            warnings=warnings,
            sample_size_warnings=sample_size_warnings,
        )
