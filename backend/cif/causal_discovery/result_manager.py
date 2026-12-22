"""Non-overwriting result persistence, job tracking, and multi-run comparison manager (Tasks 1, 7 & 11)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from cif.core.exceptions import (
    CausalDiscoveryValidationError,
    ResourceNotFoundError,
)
from cif.core.logging import get_logger
from cif.schemas.causal_discovery import (
    CandidateCausalGraph,
    DiscoveryComparisonReport,
    DiscoveryConfigRecord,
    DiscoveryJobStatus,
    DiscoveryResultRecord,
    StandardEdgeType,
)

logger = get_logger("causal_discovery.result_manager")


class CausalDiscoveryResultManager:
    """Stores immutable discovery results on disk & memory, tracks jobs, and compares candidate graphs."""

    def __init__(self, storage_dir: Path) -> None:
        self.storage_dir = storage_dir
        self.results: dict[str, DiscoveryResultRecord] = {}
        self.graphs_by_id: dict[str, DiscoveryResultRecord] = {}
        self.jobs: dict[str, DiscoveryJobStatus] = {}
        self.saved_configs: dict[str, DiscoveryConfigRecord] = {}
        self._load_existing_results()

    def _load_existing_results(self) -> None:
        """Read-only hydration of previously persisted discovery runs without altering disk artifacts."""
        if not self.storage_dir.exists():
            return

        loaded: list[DiscoveryResultRecord] = []
        for result_file in sorted(self.storage_dir.glob("*/result.json")):
            try:
                raw = json.loads(result_file.read_text(encoding="utf-8"))
                record = DiscoveryResultRecord.model_validate(raw)
                loaded.append(record)
            except Exception as exc:
                logger.warning(
                    "Skipping unreadable persisted discovery result",
                    extra={"path": str(result_file), "error": str(exc)},
                )

        loaded.sort(key=lambda r: (r.executed_at, r.result_id))
        for record in loaded:
            self.results[record.result_id] = record
            self.graphs_by_id[record.graph_id] = record

    def save_config(self, record: DiscoveryConfigRecord) -> DiscoveryConfigRecord:
        self.saved_configs[record.dataset_id] = record
        return record

    def get_config(self, dataset_id: str) -> DiscoveryConfigRecord | None:
        return self.saved_configs.get(dataset_id)

    def register_job(self, job: DiscoveryJobStatus) -> None:
        self.jobs[job.job_id] = job

    def list_jobs(self) -> list[DiscoveryJobStatus]:
        return list(self.jobs.values())

    def get_job(self, job_id: str) -> DiscoveryJobStatus:
        job = self.jobs.get(job_id)
        if job is None:
            raise ResourceNotFoundError("Causal discovery job", job_id)
        return job

    def save_result(self, result: DiscoveryResultRecord) -> Path:
        """Persist discovery result immutably without ever overwriting prior results."""
        result_dir = self.storage_dir / result.result_id
        result_file = result_dir / "result.json"
        if result_file.exists():
            raise CausalDiscoveryValidationError(
                f"Discovery result '{result.result_id}' already exists and cannot be overwritten."
            )

        result_dir.mkdir(parents=True, exist_ok=True)
        result_file.write_text(
            json.dumps(result.model_dump(mode="json"), indent=2),
            encoding="utf-8",
        )
        self.results[result.result_id] = result
        self.graphs_by_id[result.graph_id] = result
        return result_file

    def list_results(self) -> list[DiscoveryResultRecord]:
        return list(self.results.values())

    def get_result(self, result_id: str) -> DiscoveryResultRecord:
        record = self.results.get(result_id)
        if record is None:
            raise ResourceNotFoundError("Causal discovery result", result_id)
        return record

    def get_by_graph_id(self, graph_id: str) -> DiscoveryResultRecord:
        record = self.graphs_by_id.get(graph_id)
        if record is None:
            raise ResourceNotFoundError("Candidate causal graph", graph_id)
        return record

    def get_graph(self, graph_id: str) -> CandidateCausalGraph:
        return self.get_by_graph_id(graph_id).candidate_graph

    def compare_results(self, result_ids: list[str]) -> DiscoveryComparisonReport:
        """Compare skeleton agreement, directed edge agreement, and orientation disagreements across runs."""
        if len(set(result_ids)) < 2:
            raise CausalDiscoveryValidationError(
                "At least 2 distinct discovery result_ids are required for comparison."
            )

        records = [self.get_result(rid) for rid in result_ids]
        algorithms_compared = {r.result_id: r.algorithm.value for r in records}

        var_sets = [set(r.selected_variables) for r in records]
        shared_vars = sorted(set.intersection(*var_sets))

        skeleton_sets: dict[str, set[str]] = {}
        directed_sets: dict[str, set[str]] = {}
        pair_orientation: dict[str, dict[str, str]] = {}

        for rec in records:
            skel: set[str] = set()
            dirs: set[str] = set()
            for edge in rec.candidate_graph.edges:
                a, b = sorted((edge.source, edge.target))
                skel_key = f"{a} -- {b}"
                skel.add(skel_key)
                if edge.edge_type == StandardEdgeType.DIRECTED:
                    dir_key = f"{edge.source} -> {edge.target}"
                    dirs.add(dir_key)
                    orient_label = dir_key
                else:
                    orient_label = f"{a} {edge.edge_type.value} {b}"
                pair_orientation.setdefault(skel_key, {})[rec.result_id] = orient_label
            skeleton_sets[rec.result_id] = skel
            directed_sets[rec.result_id] = dirs

        skel_union = set.union(*skeleton_sets.values()) if skeleton_sets else set()
        skel_inter = set.intersection(*skeleton_sets.values()) if skeleton_sets else set()
        dir_union = set.union(*directed_sets.values()) if directed_sets else set()
        dir_inter = set.intersection(*directed_sets.values()) if directed_sets else set()

        skel_jaccard = round(len(skel_inter) / len(skel_union), 6) if skel_union else 1.0
        dir_jaccard = round(len(dir_inter) / len(dir_union), 6) if dir_union else 1.0

        unique_by_result: dict[str, list[str]] = {}
        for rid, skel in skeleton_sets.items():
            others = set.union(*(v for k, v in skeleton_sets.items() if k != rid))
            unique_by_result[rid] = sorted(skel - others)

        orientation_disagreements: list[dict[str, Any]] = []
        for skel_key in sorted(skel_inter):
            orient_map = pair_orientation.get(skel_key, {})
            if len(set(orient_map.values())) > 1:
                orientation_disagreements.append(
                    {
                        "pair": skel_key,
                        "orientations_by_result": orient_map,
                    }
                )

        return DiscoveryComparisonReport(
            result_ids=list(result_ids),
            algorithms_compared=algorithms_compared,
            shared_variables=shared_vars,
            shared_skeleton_edges=sorted(skel_inter),
            shared_directed_edges=sorted(dir_inter),
            unique_edges_by_result=unique_by_result,
            orientation_disagreements=orientation_disagreements,
            skeleton_jaccard_similarity=skel_jaccard,
            directed_jaccard_similarity=dir_jaccard,
        )
