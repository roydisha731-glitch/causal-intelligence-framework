"""Stage 4 & 5: Orchestrating CausalDiscoveryService combining all 6 independent components.

Components orchestrated:
1. CausalDiscoveryAlgorithmRegistry (PC, GES via causal-learn)
2. CausalDiscoveryValidator (dataset, missingness, variable types, domain constraints)
3. CausalGraphBuilder (standardized DAG/CPDAG/unresolved candidate graph)
4. CausalGraphValidator (structural & constraint validation)
5. CausalDiscoveryMetadataManager (assumptions, limitations, provenance, config hashes)
6. CausalDiscoveryResultManager (non-overwriting persistence, jobs, comparison)
"""

from __future__ import annotations

import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from cif.causal_discovery.algorithm_registry import (
    CausalDiscoveryAlgorithmRegistry,
    create_default_discovery_algorithm_registry,
)
from cif.causal_discovery.graph_builder import CausalGraphBuilder
from cif.causal_discovery.graph_validator import CausalGraphValidator
from cif.causal_discovery.interface import CausalDiscoveryInterface
from cif.causal_discovery.metadata_manager import (
    CausalDiscoveryMetadataManager,
    compute_discovery_config_hash,
)
from cif.causal_discovery.result_manager import CausalDiscoveryResultManager
from cif.causal_discovery.validator import CausalDiscoveryValidator
from cif.core.exceptions import (
    CausalDiscoveryExecutionError,
    CausalDiscoveryValidationError,
)
from cif.core.logging import get_logger
from cif.schemas.causal import CausalGraphMetadata
from cif.schemas.causal_discovery import (
    CandidateCausalGraph,
    DiscoveryAlgorithmDescriptor,
    DiscoveryComparisonReport,
    DiscoveryConfig,
    DiscoveryConfigRecord,
    DiscoveryJobState,
    DiscoveryJobStatus,
    DiscoveryResultRecord,
    DiscoveryValidationReport,
    DomainKnowledgeConstraints,
    EdgeStabilitySummary,
    GraphValidationReport,
    StandardEdgeType,
)
from cif.schemas.common import ImplementationStatus, MissingDataPolicy
from cif.schemas.dataset import DatasetMetadata

logger = get_logger("causal_discovery")

STABILITY_DISCLAIMER = (
    "Bootstrap edge frequencies measure empirical structural stability across resampled datasets "
    "under shared assumptions. High stability does NOT establish causal truth or causal probability."
)


class CausalDiscoveryService(CausalDiscoveryInterface):
    """Concrete Phase 4 implementation of Stages 4 & 5: Causal Knowledge, Discovery, and Candidate Graphs."""

    def __init__(
        self,
        storage_dir: Path,
        algorithm_registry: CausalDiscoveryAlgorithmRegistry | None = None,
    ) -> None:
        self.algorithm_registry = (
            algorithm_registry or create_default_discovery_algorithm_registry()
        )
        self.validator = CausalDiscoveryValidator(self.algorithm_registry)
        self.graph_builder = CausalGraphBuilder()
        self.graph_validator = CausalGraphValidator()
        self.metadata_manager = CausalDiscoveryMetadataManager()
        self.result_manager = CausalDiscoveryResultManager(storage_dir)

    @property
    def module_id(self) -> str:
        return "causal_discovery"

    @property
    def display_name(self) -> str:
        return "Causal Knowledge, Discovery & Candidate Graph"

    @property
    def stage_numbers(self) -> list[int]:
        return [4, 5]

    @property
    def implementation_status(self) -> ImplementationStatus:
        return ImplementationStatus.IMPLEMENTED

    @property
    def planned_phase(self) -> str:
        return "Phase 4"

    def list_algorithms(self) -> list[DiscoveryAlgorithmDescriptor]:
        return self.algorithm_registry.list_algorithms()

    def validate_config(
        self, df: pd.DataFrame, config: DiscoveryConfig
    ) -> DiscoveryValidationReport:
        return self.validator.validate(df, config)

    def save_config(self, config: DiscoveryConfig) -> DiscoveryConfigRecord:
        record = DiscoveryConfigRecord(
            dataset_id=config.dataset_id,
            config=config,
            config_hash=compute_discovery_config_hash(config),
        )
        return self.result_manager.save_config(record)

    def get_config(self, dataset_id: str) -> DiscoveryConfigRecord | None:
        return self.result_manager.get_config(dataset_id)

    def validate_candidate_graph(
        self,
        graph: CandidateCausalGraph,
        domain_knowledge: DomainKnowledgeConstraints | None = None,
    ) -> GraphValidationReport:
        return self.graph_validator.validate(graph, domain_knowledge=domain_knowledge)

    def run_discovery(
        self,
        *,
        df: pd.DataFrame,
        dataset_metadata: DatasetMetadata,
        config: DiscoveryConfig,
    ) -> tuple[DiscoveryResultRecord, DiscoveryJobStatus]:
        """Validate data & constraints, execute PC/GES, optionally assess bootstrap stability, and persist."""
        job_id = f"cdjob-{uuid.uuid4().hex[:8]}"
        job = DiscoveryJobStatus(
            job_id=job_id,
            status=DiscoveryJobState.RUNNING,
            dataset_id=config.dataset_id,
            algorithm=config.algorithm,
            started_at=datetime.now(timezone.utc),
        )
        self.result_manager.register_job(job)

        try:
            validation = self.validator.validate(df, config)
            if not validation.valid:
                raise CausalDiscoveryValidationError(
                    "Causal discovery validation failed: " + " | ".join(validation.errors),
                    details=validation.model_dump(mode="json"),
                )

            runner = self.algorithm_registry.get(config.algorithm)
            descriptor = runner.describe()

            sub_df = df[config.selected_variables].copy()
            preprocessing_note = "Observed matrix used verbatim with zero rows modified."
            if validation.missing_value_summary and config.missing_data_policy == MissingDataPolicy.COMPLETE_CASE_EXPLICIT:
                orig_n = len(sub_df)
                sub_df = sub_df.dropna()
                preprocessing_note = (
                    f"Explicit complete_case_explicit applied on analysis copy: "
                    f"{len(sub_df)}/{orig_n} complete rows analyzed (raw dataset untouched)."
                )

            data_matrix = sub_df.to_numpy(dtype=float)

            t0 = time.perf_counter()
            raw_output = runner.run(data_matrix, list(config.selected_variables), config)

            # Optional configurable bootstrap stability assessment (Task 7)
            stability_summaries: list[EdgeStabilitySummary] | None = None
            stability_map: dict[tuple[str, str, str], float] | None = None
            stability_disclaimer: str | None = None
            if config.stability.enabled:
                stability_summaries, stability_map = self._run_bootstrap_stability(
                    runner=runner,
                    data_matrix=data_matrix,
                    dataset_metadata=dataset_metadata,
                    config=config,
                )
                stability_disclaimer = STABILITY_DISCLAIMER

            duration_ms = round((time.perf_counter() - t0) * 1000.0, 2)

            result_id = f"cdres-{uuid.uuid4().hex[:8]}"
            graph_id = f"cg-{uuid.uuid4().hex[:8]}"

            candidate_graph = self.graph_builder.build(
                raw_output=raw_output,
                dataset_metadata=dataset_metadata,
                config=config,
                stability_map=stability_map,
                graph_id=graph_id,
            )
            graph_validation = self.graph_validator.validate(
                candidate_graph, domain_knowledge=config.domain_knowledge
            )
            if not graph_validation.valid and graph_validation.has_cycles:
                candidate_graph.structure_type = graph_validation.structure_type

            config_hash = compute_discovery_config_hash(config)
            library_versions = self.metadata_manager.collect_library_versions()
            assumptions = self.metadata_manager.build_assumptions(
                algorithm_descriptor=descriptor,
                config=config,
            )
            limitations = self.metadata_manager.build_limitations(
                algorithm_descriptor=descriptor,
                sample_size_warnings=validation.sample_size_warnings,
                config=config,
            )
            provenance = self.metadata_manager.build_provenance(
                result_id=result_id,
                graph_id=graph_id,
                dataset_metadata=dataset_metadata,
                config=config,
                config_hash=config_hash,
                library_versions=library_versions,
                assumptions=assumptions,
                algorithm_notes=raw_output.algorithm_notes,
            )

            result = DiscoveryResultRecord(
                result_id=result_id,
                graph_id=graph_id,
                dataset_id=config.dataset_id,
                dataset_version=config.dataset_version,
                schema_hash=dataset_metadata.schema_hash,
                selected_variables=list(config.selected_variables),
                algorithm=config.algorithm,
                algorithm_display_name=descriptor.display_name,
                library_versions=library_versions,
                parameters=raw_output.parameters_used,
                random_seed=config.random_seed,
                preprocessing_note=preprocessing_note,
                config=config,
                config_hash=config_hash,
                user_domain_knowledge=config.domain_knowledge,
                candidate_graph=candidate_graph,
                graph_validation=graph_validation,
                assumptions=assumptions,
                limitations=limitations,
                validation_warnings=validation.warnings,
                stability_results=stability_summaries,
                stability_disclaimer=stability_disclaimer,
                execution_duration_ms=duration_ms,
                provenance=provenance,
            )

            self.result_manager.save_result(result)
            self.save_config(config)

            job.status = DiscoveryJobState.COMPLETED
            job.result_id = result_id
            job.graph_id = graph_id
            job.completed_at = datetime.now(timezone.utc)

            logger.info(
                "Causal discovery completed",
                extra={
                    "module_id": self.module_id,
                    "result_id": result_id,
                    "graph_id": graph_id,
                    "algorithm": config.algorithm.value,
                },
            )
            return result, job

        except (CausalDiscoveryValidationError, CausalDiscoveryExecutionError) as exc:
            job.status = DiscoveryJobState.FAILED
            job.completed_at = datetime.now(timezone.utc)
            job.error_message = exc.message
            raise
        except Exception as exc:
            job.status = DiscoveryJobState.FAILED
            job.completed_at = datetime.now(timezone.utc)
            job.error_message = str(exc)
            raise CausalDiscoveryExecutionError(
                f"Causal discovery failed unexpectedly: {exc}",
                details={"job_id": job_id, "algorithm": config.algorithm.value},
            ) from exc

    def _run_bootstrap_stability(
        self,
        *,
        runner: Any,
        data_matrix: np.ndarray,
        dataset_metadata: DatasetMetadata,
        config: DiscoveryConfig,
    ) -> tuple[list[EdgeStabilitySummary], dict[tuple[str, str, str], float]]:
        rng = np.random.default_rng(config.stability.random_seed)
        n_rows = data_matrix.shape[0]
        n_resamples = config.stability.bootstrap_resamples
        sample_size = max(10, int(round(n_rows * config.stability.sample_fraction)))

        counts: dict[tuple[str, str, str], int] = {}
        successful_runs = 0

        for _ in range(n_resamples):
            idx = rng.choice(n_rows, size=sample_size, replace=True)
            boot_mat = data_matrix[idx]
            # Skip degenerate resamples where any selected column became constant
            if np.any(np.std(boot_mat, axis=0) == 0):
                continue
            try:
                boot_raw = runner.run(boot_mat, list(config.selected_variables), config)
                boot_graph = self.graph_builder.build(
                    raw_output=boot_raw,
                    dataset_metadata=dataset_metadata,
                    config=config,
                )
            except Exception:
                continue

            successful_runs += 1
            seen_this_run: set[tuple[str, str, str]] = set()
            for edge in boot_graph.edges:
                if edge.edge_type in (StandardEdgeType.UNDIRECTED, StandardEdgeType.UNRESOLVED):
                    a, b = sorted((edge.source, edge.target))
                    key = (a, b, edge.edge_type.value)
                else:
                    key = (edge.source, edge.target, edge.edge_type.value)
                seen_this_run.add(key)

            for key in seen_this_run:
                counts[key] = counts.get(key, 0) + 1

        denom = max(successful_runs, 1)
        stability_map: dict[tuple[str, str, str], float] = {}
        summaries: list[EdgeStabilitySummary] = []

        for (src, tgt, etype_str), count in sorted(
            counts.items(), key=lambda kv: (-kv[1], kv[0])
        ):
            freq = round(count / denom, 4)
            stability_map[(src, tgt, etype_str)] = freq
            etype = StandardEdgeType(etype_str)
            connector = "->" if etype == StandardEdgeType.DIRECTED else "--"
            summaries.append(
                EdgeStabilitySummary(
                    edge_key=f"{src} {connector} {tgt} ({etype.value})",
                    source=src,
                    target=tgt,
                    edge_type=etype,
                    resample_frequency=freq,
                    resamples_present=count,
                    total_resamples=denom,
                )
            )

        return summaries, stability_map

    def list_results(self) -> list[DiscoveryResultRecord]:
        return self.result_manager.list_results()

    def get_result(self, result_id: str) -> DiscoveryResultRecord:
        return self.result_manager.get_result(result_id)

    def get_by_graph_id(self, graph_id: str) -> DiscoveryResultRecord:
        return self.result_manager.get_by_graph_id(graph_id)

    def get_graph(self, graph_id: str) -> CandidateCausalGraph:
        return self.result_manager.get_graph(graph_id)

    def list_jobs(self) -> list[DiscoveryJobStatus]:
        return self.result_manager.list_jobs()

    def get_job(self, job_id: str) -> DiscoveryJobStatus:
        return self.result_manager.get_job(job_id)

    def compare_results(self, result_ids: list[str]) -> DiscoveryComparisonReport:
        return self.result_manager.compare_results(result_ids)

    # Concrete implementations of CausalDiscoveryInterface abstract methods
    def discover_structure(
        self,
        dataset: DatasetMetadata,
        prior_graph: CausalGraphMetadata | None = None,
        algorithm: str = "pc",
    ) -> CausalGraphMetadata:
        raise CausalDiscoveryValidationError(
            "Use POST /api/v1/causal-discovery/run or CausalDiscoveryService.run_discovery() "
            "with a loaded DataFrame and explicit DiscoveryConfig."
        )

    def validate_scm(self, graph: CausalGraphMetadata) -> dict[str, Any]:
        import networkx as nx

        g = nx.DiGraph()
        g.add_nodes_from(graph.nodes)
        for edge in graph.edges:
            if edge.edge_type.value == "directed":
                g.add_edge(edge.source, edge.target)
        cycles = list(nx.simple_cycles(g))
        return {
            "graph_id": graph.graph_id,
            "valid": len(cycles) == 0,
            "is_dag": len(cycles) == 0,
            "cycles": cycles,
        }

    def execute(self, payload: dict[str, Any]) -> dict[str, Any]:
        raise CausalDiscoveryValidationError(
            "Use POST /api/v1/causal-discovery/run with an explicit DiscoveryConfig payload."
        )
