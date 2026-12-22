"""Dependency-Aware 6-Stage Operational Pipeline Orchestrator.

Powers all 8 CIF capability workspaces through 6 core operational stages:
  Stage 1: Data Intelligence (Legacy Stages 1–2 + Dataset Intelligence Engine)
  Stage 2: Predictive Intelligence (Legacy Stage 3)
  Stage 3: Causal Discovery (Legacy Stages 4–5)
  Stage 4: Causal Identification (Legacy Stage 6)
  Stage 5: Causal Estimation & Counterfactuals (Legacy Stages 7–8)
  Stage 6: Decision, Evidence & Monitoring (Legacy Stages 9–15, feedback -> Stage 1)

Key invariants:
- Reuses valid, dataset-owned, non-invalidated upstream artifacts rather than re-running blindly.
- Invalidates downstream results whenever upstream inputs (dataset version, graph, identification) change.
- Never bypasses failed identification to produce a causal estimate.
- Never automatically converts an unresolved CPDAG into a DAG.
- Blocks cross-domain pooling by default unless explicitly justified.
- Preserves all historical artifacts as read-only audit records.
"""

from __future__ import annotations

import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING

from cif.causal_discovery.temporal_guard import (
    audit_graph_temporal_contradictions,
    audit_query_temporal_plausibility,
)
from cif.schemas.causal_discovery import DiscoveryConfig, GraphStructureType
from cif.schemas.causal_estimation import EstimationConfig
from cif.schemas.causal_identification import CausalQuery
from cif.schemas.counterfactual import SCMConfig
from cif.schemas.pipeline import (
    DatasetPipelineStatus,
    DatasetStageStatusRecord,
    PipelineExecutionRun,
    StageExecutionRequest,
    StageExecutionStatus,
    StageExecutionStepResult,
    WorkspaceExecutionRequest,
    WorkspaceStageMapping,
)
from cif.schemas.predictive import PredictiveTaskConfig

if TYPE_CHECKING:
    from cif.core.registry import CIFRegistry


def build_workspace_stage_mappings() -> list[WorkspaceStageMapping]:
    """Return authoritative mappings from all 8 CIF workspaces to the 6 operational stages."""
    return [
        WorkspaceStageMapping(
            workspace_number=1,
            workspace_id="data_intelligence",
            workspace_name="Data Intelligence",
            required_stages=[1],
            optional_reused_stages=[],
            primary_stage=1,
            legacy_stage_numbers=[1, 2],
            description="Dataset ingestion, schema/type profiling, quality auditing, multi-domain detection, and explicit preprocessing.",
        ),
        WorkspaceStageMapping(
            workspace_number=2,
            workspace_id="predictive_causal",
            workspace_name="Predictive and Causal Intelligence",
            required_stages=[1, 2],
            optional_reused_stages=[],
            primary_stage=2,
            legacy_stage_numbers=[3],
            description="Associational classification/regression baselines strictly separated from causal claims.",
        ),
        WorkspaceStageMapping(
            workspace_number=3,
            workspace_id="causal_discovery_identification",
            workspace_name="Causal Discovery and Identification",
            required_stages=[1, 3, 4],
            optional_reused_stages=[],
            primary_stage=4,
            legacy_stage_numbers=[4, 5, 6],
            description="Structure search with temporal/domain constraints, CPDAG ambiguity handling, and formal identifiability checks.",
        ),
        WorkspaceStageMapping(
            workspace_number=4,
            workspace_id="effect_counterfactuals",
            workspace_name="Effect Estimation and Counterfactual Analysis",
            required_stages=[1, 3, 4, 5],
            optional_reused_stages=[],
            primary_stage=5,
            legacy_stage_numbers=[7, 8],
            description="Identified treatment-effect estimation (ATE/ATT), DAG-only SCM fitting, do-interventions, and individual counterfactuals.",
        ),
        WorkspaceStageMapping(
            workspace_number=5,
            workspace_id="explainability_reliability",
            workspace_name="Explainability and Reliability",
            required_stages=[1, 6],
            optional_reused_stages=[2, 3, 4, 5],
            primary_stage=6,
            legacy_stage_numbers=[9, 10],
            description="Separated predictive vs. causal attributions, probability calibration, 7-way uncertainty decomposition, and shift diagnostics.",
        ),
        WorkspaceStageMapping(
            workspace_number=6,
            workspace_id="evidence_robustness",
            workspace_name="Evidence and Robustness",
            required_stages=[1, 3, 4, 5, 6],
            optional_reused_stages=[],
            primary_stage=6,
            legacy_stage_numbers=[11],
            description="Placebo/common-cause refutation, E-values, partial-R² sensitivity, Rosenbaum bounds, and specification checks.",
        ),
        WorkspaceStageMapping(
            workspace_number=7,
            workspace_id="decision_recommendations",
            workspace_name="Decision Intelligence and Recommendations",
            required_stages=[1, 3, 4, 5, 6],
            optional_reused_stages=[],
            primary_stage=6,
            legacy_stage_numbers=[12, 13, 14],
            description="Utility/cost-benefit/MCDA evaluation, mandatory deterministic abstention gates, and evidence-linked recommendations.",
        ),
        WorkspaceStageMapping(
            workspace_number=8,
            workspace_id="monitoring_feedback",
            workspace_name="Monitoring and Human Feedback",
            required_stages=[1, 6],
            optional_reused_stages=[5],
            primary_stage=6,
            legacy_stage_numbers=[15],
            description="Immutable human review logging, post-decision outcome/drift monitoring, and controlled Stage 6 -> Stage 1 feedback.",
        ),
    ]


# Dependency graph for stage-level execution (minimal required upstream closure)
_STAGE_DEPENDENCIES: dict[int, list[int]] = {
    1: [],
    2: [1],
    3: [1],
    4: [1, 3],
    5: [1, 3, 4],
    6: [1],
}


class PipelineOrchestratorService:
    """Dependency-aware 6-stage operational pipeline orchestrator."""

    def __init__(self, storage_dir: Path) -> None:
        self.storage_dir = storage_dir
        self.storage_dir.mkdir(parents=True, exist_ok=True)
        self.workspace_mappings: list[WorkspaceStageMapping] = build_workspace_stage_mappings()
        self._workspace_by_id: dict[str, WorkspaceStageMapping] = {
            w.workspace_id: w for w in self.workspace_mappings
        }

    def list_workspace_mappings(self) -> list[WorkspaceStageMapping]:
        return list(self.workspace_mappings)

    def get_workspace_mapping(self, workspace_id: str) -> WorkspaceStageMapping:
        mapping = self._workspace_by_id.get(workspace_id)
        if mapping is None:
            raise ValueError(
                f"Unknown workspace_id '{workspace_id}'. Valid workspaces: {sorted(self._workspace_by_id.keys())}."
            )
        return mapping

    def list_runs(self, dataset_id: str | None = None) -> list[PipelineExecutionRun]:
        runs: list[PipelineExecutionRun] = []
        for fpath in sorted(self.storage_dir.glob("prun-*.json"), reverse=True):
            try:
                run = PipelineExecutionRun.model_validate_json(fpath.read_text(encoding="utf-8"))
                if dataset_id is None or run.dataset_id == dataset_id:
                    runs.append(run)
            except Exception:
                continue
        runs.sort(key=lambda r: r.completed_at, reverse=True)
        return runs

    def _save_run(self, run: PipelineExecutionRun) -> None:
        out_path = self.storage_dir / f"{run.run_id}.json"
        out_path.write_text(run.model_dump_json(indent=2), encoding="utf-8")

    def inspect_dataset_pipeline_status(
        self,
        *,
        dataset_id: str,
        registry: CIFRegistry,
        dataset_version: str = "raw",
    ) -> DatasetPipelineStatus:
        """Inspect live 6-stage state, reusable artifacts, invalidations, and refusal gates for `dataset_id`."""
        meta = registry.get_dataset_metadata(dataset_id)
        stage_defs = {s.stage_number: s for s in registry.stages}

        # Stage 1: Data Intelligence
        has_raw = dataset_id in registry.raw_dataframes
        multi_domain = False
        domain_col: str | None = None
        s1_warnings: list[str] = []
        s1_blocking: list[str] = []
        latest_profile_id: str | None = None

        if has_raw:
            profile = registry.dataset_intelligence_service.build_and_persist_profile(
                dataset_id=dataset_id,
                registry=registry,
                version_id=dataset_version,
                trigger_reason="pipeline_status_check",
                persist_new_version=False,
            )
            latest_profile_id = profile.profile_id
            multi_domain = profile.domain_detection.multi_domain_detected
            domain_col = profile.domain_detection.domain_column
            if multi_domain and profile.domain_detection.pooling_risk_warning:
                s1_warnings.append(profile.domain_detection.pooling_risk_warning)
            s1_status = StageExecutionStatus.COMPLETED
            s1_detail = (
                f"Dataset '{meta.name}' profiled (v{profile.profile_version}, "
                f"{profile.quality_summary.row_count}x{profile.quality_summary.column_count})."
            )
        else:
            s1_status = StageExecutionStatus.BLOCKED
            s1_blocking.append(
                f"Dataset '{dataset_id}' has metadata only (no tabular observations loaded)."
            )
            s1_detail = "Upload tabular CSV, Excel, or JSON data to complete Stage 1."

        stage1 = DatasetStageStatusRecord(
            stage_number=1,
            stage_id=stage_defs[1].stage_id,
            stage_name=stage_defs[1].name,
            status=s1_status,
            reusable_artifact_ids=[latest_profile_id] if latest_profile_id else [dataset_id],
            latest_artifact_id=latest_profile_id or dataset_id,
            blocking_reasons=s1_blocking,
            warnings=s1_warnings,
            detail=s1_detail,
        )

        # Stage 2: Predictive Intelligence (parallel branch from Stage 1)
        ds_models = sorted(
            [m for m in registry.predictive_service.list_models() if m.dataset_id == dataset_id],
            key=lambda m: m.trained_at,
            reverse=True,
        )
        matching_models = [m for m in ds_models if m.dataset_version == dataset_version]
        s2_invalidated = bool(ds_models and not matching_models)
        s2_inv_reason = (
            f"Existing predictive model(s) were trained on dataset_version='{ds_models[0].dataset_version}', "
            f"not '{dataset_version}'."
            if s2_invalidated
            else None
        )
        s2_status = (
            StageExecutionStatus.BLOCKED
            if not has_raw
            else (StageExecutionStatus.COMPLETED if matching_models else StageExecutionStatus.PENDING)
        )
        stage2 = DatasetStageStatusRecord(
            stage_number=2,
            stage_id=stage_defs[2].stage_id,
            stage_name=stage_defs[2].name,
            status=s2_status,
            reusable_artifact_ids=[m.model_id for m in matching_models],
            latest_artifact_id=matching_models[0].model_id if matching_models else None,
            upstream_invalidated=s2_invalidated,
            invalidation_reason=s2_inv_reason,
            blocking_reasons=list(s1_blocking) if not has_raw else [],
            warnings=[s2_inv_reason] if s2_inv_reason else [],
            detail=(
                f"{len(matching_models)} associational predictive model(s) available for version '{dataset_version}'."
                if matching_models
                else "Ready to train associational baseline (parallel to causal stages)."
            ),
        )

        # Stage 3: Causal Discovery (Discovery + Graph Construction/Validation)
        ds_discoveries = sorted(
            [r for r in registry.causal_discovery_service.list_results() if r.dataset_id == dataset_id],
            key=lambda r: r.executed_at,
            reverse=True,
        )
        matching_discoveries = [r for r in ds_discoveries if r.dataset_version == dataset_version]
        latest_disc = matching_discoveries[0] if matching_discoveries else None
        s3_invalidated = bool(ds_discoveries and not matching_discoveries)
        s3_inv_reason = (
            f"Existing candidate graph(s) were discovered on version '{ds_discoveries[0].dataset_version}', "
            f"not '{dataset_version}'."
            if s3_invalidated
            else None
        )
        s3_blocking: list[str] = []
        s3_warnings: list[str] = []
        latest_graph_temporally_valid = False
        latest_graph_is_dag = False

        if not has_raw:
            s3_blocking.extend(s1_blocking)
            s3_status = StageExecutionStatus.BLOCKED
            s3_detail = "Blocked until tabular data is available in Stage 1."
        elif latest_disc is not None:
            graph = latest_disc.candidate_graph
            contradictions = audit_graph_temporal_contradictions(
                graph, meta, domain_registry=registry.domains
            )
            latest_graph_is_dag = graph.structure_type == GraphStructureType.DAG
            if contradictions:
                s3_blocking.extend(contradictions)
                s3_status = StageExecutionStatus.BLOCKED
                s3_detail = (
                    f"Latest candidate graph '{graph.graph_id}' has {len(contradictions)} temporal contradiction(s) "
                    "and cannot be reused for causal identification or SCM fitting."
                )
            else:
                latest_graph_temporally_valid = True
                s3_status = StageExecutionStatus.COMPLETED
                if not latest_graph_is_dag:
                    s3_warnings.append(
                        f"Graph '{graph.graph_id}' is a partially directed CPDAG ({graph.structure_type.value}); "
                        "CIF never silently orients unresolved edges."
                    )
                s3_detail = f"Candidate graph '{graph.graph_id}' ({graph.structure_type.value}) ready."
        else:
            if multi_domain:
                s3_warnings.append(
                    f"Multi-domain table ('{domain_col}'): extract a single-domain slice before causal discovery."
                )
            s3_status = StageExecutionStatus.PENDING
            s3_detail = "No candidate causal graph discovered yet for this dataset version."

        stage3 = DatasetStageStatusRecord(
            stage_number=3,
            stage_id=stage_defs[3].stage_id,
            stage_name=stage_defs[3].name,
            status=s3_status,
            reusable_artifact_ids=(
                [latest_disc.candidate_graph.graph_id]
                if (latest_disc is not None and latest_graph_temporally_valid)
                else []
            ),
            latest_artifact_id=latest_disc.candidate_graph.graph_id if latest_disc else None,
            upstream_invalidated=s3_invalidated,
            invalidation_reason=s3_inv_reason,
            blocking_reasons=s3_blocking,
            warnings=s3_warnings,
            detail=s3_detail,
        )

        # Stage 4: Causal Identification (strictly tied to dataset + active graph + temporal validity)
        ds_idents = sorted(
            [r for r in registry.causal_identification_service.list_results() if r.dataset_id == dataset_id],
            key=lambda r: r.executed_at,
            reverse=True,
        )
        active_graph_id = latest_disc.candidate_graph.graph_id if latest_disc else None
        aligned_idents = [
            r for r in ds_idents if active_graph_id is not None and r.graph_id == active_graph_id
        ]
        s4_invalidated = bool(ds_idents and active_graph_id is not None and not aligned_idents)
        s4_inv_reason = (
            f"Historical identification '{ds_idents[0].identification_id}' belongs to graph '{ds_idents[0].graph_id}', "
            f"which is superseded by latest graph '{active_graph_id}'."
            if s4_invalidated
            else None
        )
        s4_blocking: list[str] = []
        s4_warnings: list[str] = []
        reusable_ident_ids: list[str] = []

        if s3_status == StageExecutionStatus.BLOCKED:
            s4_status = StageExecutionStatus.BLOCKED
            s4_blocking.append("Upstream Stage 3 candidate graph is blocked (temporal contradiction or missing data).")
            s4_detail = "Blocked by Stage 3 graph validation failure."
        elif latest_disc is None:
            s4_status = StageExecutionStatus.PENDING
            s4_detail = "Awaiting Stage 3 candidate causal graph."
        elif not aligned_idents:
            s4_status = StageExecutionStatus.PENDING
            if s4_inv_reason:
                s4_warnings.append(s4_inv_reason)
            s4_detail = f"Run Stage 4 Causal Identification on graph '{active_graph_id}'."
        else:
            # Revalidate aligned identifications against current temporal guard & identifiability
            valid_ident_found = None
            for ident in aligned_idents:
                q_issues = audit_query_temporal_plausibility(
                    ident.treatment,
                    ident.outcome,
                    latest_disc.candidate_graph,
                    meta,
                    domain_registry=registry.domains,
                )
                if ident.is_identifiable and not q_issues:
                    reusable_ident_ids.append(ident.identification_id)
                    if valid_ident_found is None:
                        valid_ident_found = ident
                elif q_issues:
                    s4_blocking.extend(q_issues)

            latest_ident = aligned_idents[0]
            if valid_ident_found is not None:
                s4_status = StageExecutionStatus.COMPLETED
                if valid_ident_found.method.value != "backdoor":
                    s4_warnings.append(
                        f"Identification '{valid_ident_found.identification_id}' used '{valid_ident_found.method.value}'; "
                        "Stage 5 effect estimation currently supports backdoor adjustment only."
                    )
                s4_detail = (
                    f"Verified Stage 4 identification '{valid_ident_found.identification_id}' "
                    f"({valid_ident_found.treatment} -> {valid_ident_found.outcome} via {valid_ident_found.method.value})."
                )
            else:
                s4_status = StageExecutionStatus.BLOCKED
                if not s4_blocking:
                    s4_blocking.append(
                        f"Latest identification '{latest_ident.identification_id}' ({latest_ident.treatment} -> {latest_ident.outcome}) "
                        f"was refused / not identifiable (status='{latest_ident.status.value}'). Stage 5 estimation remains blocked."
                    )
                s4_detail = "Identification refused or temporally invalid; downstream estimation is blocked."

        stage4 = DatasetStageStatusRecord(
            stage_number=4,
            stage_id=stage_defs[4].stage_id,
            stage_name=stage_defs[4].name,
            status=s4_status,
            reusable_artifact_ids=reusable_ident_ids,
            latest_artifact_id=aligned_idents[0].identification_id if aligned_idents else None,
            upstream_invalidated=s4_invalidated,
            invalidation_reason=s4_inv_reason,
            blocking_reasons=s4_blocking,
            warnings=s4_warnings,
            detail=s4_detail,
        )

        # Stage 5: Causal Estimation & Counterfactuals (requires valid Stage 4 for Estimation, DAG for SCM)
        ds_estimations = sorted(
            [r for r in registry.causal_estimation_service.list_results() if r.dataset_id == dataset_id],
            key=lambda r: r.executed_at,
            reverse=True,
        )
        valid_estimations = [
            e for e in ds_estimations if e.identification_id in set(reusable_ident_ids)
        ]
        ds_scms = [s for s in registry.counterfactual_service.list_scms() if s.dataset_id == dataset_id]
        exec_scms = [
            s
            for s in ds_scms
            if registry.counterfactual_service.result_manager.has_in_memory_state(s.scm_id)
            and (active_graph_id is None or s.graph_id == active_graph_id)
        ]

        s5_invalidated = bool(
            (ds_estimations and not valid_estimations)
            or (ds_scms and not exec_scms)
        )
        s5_inv_reasons: list[str] = []
        if ds_estimations and not valid_estimations:
            s5_inv_reasons.append(
                "Existing historical effect estimate(s) reference an invalidated or unverified Stage 4 identification."
            )
        if ds_scms and not exec_scms:
            s5_inv_reasons.append(
                "Historical SCM(s) lack in-memory residual state or belong to a superseded graph; refit on a valid DAG before execution."
            )

        s5_blocking: list[str] = []
        s5_warnings: list[str] = list(s5_inv_reasons)
        reusable_s5 = [e.estimation_id for e in valid_estimations] + [s.scm_id for s in exec_scms]

        if s4_status == StageExecutionStatus.BLOCKED:
            s5_status = StageExecutionStatus.BLOCKED
            s5_blocking.append(
                "Stage 5 effect estimation is strictly blocked because Stage 4 Causal Identification did not succeed."
            )
            s5_detail = "Refused: cannot estimate causal effects without verified Stage 4 identification."
        elif reusable_s5:
            s5_status = StageExecutionStatus.COMPLETED
            s5_detail = f"{len(valid_estimations)} valid effect estimate(s) and {len(exec_scms)} executable SCM(s) available."
        elif s4_status == StageExecutionStatus.COMPLETED:
            s5_status = StageExecutionStatus.PENDING
            if not latest_graph_is_dag:
                s5_warnings.append(
                    "Active graph is a CPDAG: SCM fitting remains refused until a validated DAG orientation is supplied."
                )
            s5_detail = "Ready for Stage 5 effect estimation on verified Stage 4 identification."
        else:
            s5_status = StageExecutionStatus.PENDING
            s5_detail = "Awaiting verified Stage 4 identification (for estimation) or validated DAG (for SCM)."

        stage5 = DatasetStageStatusRecord(
            stage_number=5,
            stage_id=stage_defs[5].stage_id,
            stage_name=stage_defs[5].name,
            status=s5_status,
            reusable_artifact_ids=reusable_s5,
            latest_artifact_id=reusable_s5[0] if reusable_s5 else None,
            upstream_invalidated=s5_invalidated,
            invalidation_reason=" ".join(s5_inv_reasons) if s5_inv_reasons else None,
            blocking_reasons=s5_blocking,
            warnings=s5_warnings,
            detail=s5_detail,
        )

        # Stage 6: Decision, Evidence & Monitoring
        valid_est_ids = {e.estimation_id for e in valid_estimations}
        ds_evidence = [
            r for r in registry.evidence_service.list_results() if getattr(r, "dataset_id", None) == dataset_id
        ]
        ds_reliability = [
            r for r in registry.reliability_service.list_results() if getattr(r, "dataset_id", None) == dataset_id
        ]
        ds_decisions = [
            r for r in registry.decision_service.list_results() if getattr(r, "estimation_id", None) in valid_est_ids
        ]
        reusable_s6 = (
            [r.evidence_id for r in ds_evidence]
            + [r.reliability_id for r in ds_reliability]
            + [r.decision_id for r in ds_decisions]
        )

        s6_warnings: list[str] = []
        if not valid_estimations and not matching_models:
            s6_status = StageExecutionStatus.PENDING
            s6_warnings.append(
                "No validated Stage 5 causal estimate or Stage 2 predictive model exists yet; decision recommendations must abstain."
            )
            s6_detail = "Awaiting upstream Stage 2 or Stage 5 artifacts."
        elif reusable_s6:
            s6_status = StageExecutionStatus.COMPLETED
            s6_detail = (
                f"{len(ds_reliability)} reliability audit(s), {len(ds_evidence)} evidence check(s), "
                f"and {len(ds_decisions)} decision record(s) linked to this dataset."
            )
        else:
            s6_status = StageExecutionStatus.PENDING
            s6_detail = "Ready for explainability, reliability, evidence stress-testing, decision evaluation, and monitoring."

        stage6 = DatasetStageStatusRecord(
            stage_number=6,
            stage_id=stage_defs[6].stage_id,
            stage_name=stage_defs[6].name,
            status=s6_status,
            reusable_artifact_ids=reusable_s6,
            latest_artifact_id=reusable_s6[0] if reusable_s6 else None,
            warnings=s6_warnings,
            detail=s6_detail,
        )

        stages = [stage1, stage2, stage3, stage4, stage5, stage6]
        by_num = {s.stage_number: s for s in stages}

        # Derive readiness per workspace strictly from its required stages
        workspace_readiness: dict[str, StageExecutionStatus] = {}
        for ws in self.workspace_mappings:
            req_statuses = [by_num[n].status for n in ws.required_stages]
            if any(st == StageExecutionStatus.BLOCKED for st in req_statuses):
                workspace_readiness[ws.workspace_id] = StageExecutionStatus.BLOCKED
            elif all(st in (StageExecutionStatus.COMPLETED, StageExecutionStatus.REUSED) for st in req_statuses):
                workspace_readiness[ws.workspace_id] = StageExecutionStatus.COMPLETED
            else:
                workspace_readiness[ws.workspace_id] = StageExecutionStatus.PENDING

        return DatasetPipelineStatus(
            dataset_id=dataset_id,
            dataset_name=meta.name,
            dataset_version=dataset_version,
            schema_hash=meta.schema_hash,
            multi_domain_detected=multi_domain,
            domain_column=domain_col,
            stages=stages,
            workspace_readiness=workspace_readiness,
        )

    def execute_stage(
        self,
        *,
        stage_number: int,
        request: StageExecutionRequest,
        registry: CIFRegistry,
    ) -> PipelineExecutionRun:
        """Execute a single operational stage with dependency-aware upstream reuse & refusal guards."""
        if stage_number not in _STAGE_DEPENDENCIES:
            raise ValueError(f"Invalid operational stage_number '{stage_number}'. Must be 1..6.")
        required = sorted(set(_STAGE_DEPENDENCIES[stage_number] + [stage_number]))
        return self._run_stages(
            trigger_type="stage",
            target_stage=stage_number,
            target_workspace=None,
            required_stages=required,
            request=request,
            registry=registry,
        )

    def execute_workspace(
        self,
        *,
        workspace_id: str,
        request: WorkspaceExecutionRequest,
        registry: CIFRegistry,
    ) -> PipelineExecutionRun:
        """Execute ONLY the operational stages required by `workspace_id`, reusing valid upstream artifacts."""
        ws = self.get_workspace_mapping(workspace_id)
        return self._run_stages(
            trigger_type="workspace",
            target_stage=ws.primary_stage,
            target_workspace=ws.workspace_id,
            required_stages=list(ws.required_stages),
            request=request,
            registry=registry,
        )

    def _run_stages(
        self,
        *,
        trigger_type: str,
        target_stage: int | None,
        target_workspace: str | None,
        required_stages: list[int],
        request: StageExecutionRequest,
        registry: CIFRegistry,
    ) -> PipelineExecutionRun:
        started_at = datetime.now(timezone.utc)
        run_id = f"prun-{uuid.uuid4().hex[:8]}"
        stage_defs = {s.stage_number: s for s in registry.stages}
        live_status = self.inspect_dataset_pipeline_status(
            dataset_id=request.dataset_id,
            registry=registry,
            dataset_version=request.dataset_version,
        )
        live_by_num = {s.stage_number: s for s in live_status.stages}
        required_set = set(required_stages)

        steps: list[StageExecutionStepResult] = []
        upstream_halted_reason: str | None = None
        active_graph_id: str | None = live_by_num[3].latest_artifact_id
        active_ident_id: str | None = (
            live_by_num[4].reusable_artifact_ids[0] if live_by_num[4].reusable_artifact_ids else None
        )

        for num in range(1, 7):
            sdef = stage_defs[num]
            t0 = time.perf_counter()

            # Non-required stages are explicitly SKIPPED (dependency-aware execution!)
            if num not in required_set:
                steps.append(
                    StageExecutionStepResult(
                        stage_number=num,
                        stage_id=sdef.stage_id,
                        stage_name=sdef.name,
                        status=StageExecutionStatus.SKIPPED,
                        reason=f"Not required by {trigger_type} target '{target_workspace or target_stage}'.",
                    )
                )
                continue

            # If an upstream required stage blocked or failed, halt downstream stages cleanly
            if upstream_halted_reason is not None:
                steps.append(
                    StageExecutionStepResult(
                        stage_number=num,
                        stage_id=sdef.stage_id,
                        stage_name=sdef.name,
                        status=StageExecutionStatus.BLOCKED,
                        reason=f"Blocked by upstream dependency: {upstream_halted_reason}",
                        blocking_reasons=[upstream_halted_reason],
                    )
                )
                continue

            cur = live_by_num[num]

            # Multi-domain anti-pooling guard for causal stages (3, 4, 5)
            if (
                num in (3, 4, 5)
                and live_status.multi_domain_detected
                and not request.allow_pooled_multidomain
            ):
                reason = (
                    f"Multi-domain anti-pooling safeguard active on column '{live_status.domain_column}': "
                    "extract a single-domain slice in Stage 1 or explicitly set allow_pooled_multidomain=True with domain-aware justification."
                )
                upstream_halted_reason = reason
                steps.append(
                    StageExecutionStepResult(
                        stage_number=num,
                        stage_id=sdef.stage_id,
                        stage_name=sdef.name,
                        status=StageExecutionStatus.BLOCKED,
                        reason=reason,
                        blocking_reasons=[reason],
                        duration_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                    )
                )
                continue

            # ── Stage 1: Data Intelligence ──────────────────────────────────
            if num == 1:
                if cur.status == StageExecutionStatus.BLOCKED:
                    reason = "; ".join(cur.blocking_reasons) or "Dataset lacks tabular data."
                    upstream_halted_reason = reason
                    steps.append(
                        StageExecutionStepResult(
                            stage_number=1,
                            stage_id=sdef.stage_id,
                            stage_name=sdef.name,
                            status=StageExecutionStatus.BLOCKED,
                            reason=reason,
                            blocking_reasons=cur.blocking_reasons,
                            duration_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                        )
                    )
                elif not request.force_rerun and cur.latest_artifact_id:
                    steps.append(
                        StageExecutionStepResult(
                            stage_number=1,
                            stage_id=sdef.stage_id,
                            stage_name=sdef.name,
                            status=StageExecutionStatus.REUSED,
                            reused_existing_artifact=True,
                            artifact_id=cur.latest_artifact_id,
                            reason="Reused valid Stage 1 Dataset Intelligence Profile.",
                            warnings=cur.warnings,
                            duration_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                        )
                    )
                else:
                    prof = registry.dataset_intelligence_service.build_and_persist_profile(
                        dataset_id=request.dataset_id,
                        registry=registry,
                        version_id=request.dataset_version,
                        trigger_reason="pipeline_stage1_execution",
                        persist_new_version=True,
                    )
                    steps.append(
                        StageExecutionStepResult(
                            stage_number=1,
                            stage_id=sdef.stage_id,
                            stage_name=sdef.name,
                            status=StageExecutionStatus.COMPLETED,
                            artifact_id=prof.profile_id,
                            reason=f"Generated Dataset Intelligence Profile v{prof.profile_version}.",
                            warnings=cur.warnings,
                            duration_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                        )
                    )
                continue

            # ── Stage 2: Predictive Intelligence ────────────────────────────
            if num == 2:
                if request.predictive_config is not None:
                    try:
                        cfg = PredictiveTaskConfig.model_validate(
                            {
                                **request.predictive_config,
                                "dataset_id": request.dataset_id,
                                "dataset_version": request.dataset_version,
                            }
                        )
                        df, _, _resolved_ver = registry.get_dataframe(request.dataset_id, request.dataset_version)
                        meta = registry.get_dataset_metadata(request.dataset_id)
                        trained, _job = registry.predictive_service.train_model(
                            df=df,
                            dataset_metadata=meta,
                            config=cfg,
                        )
                        steps.append(
                            StageExecutionStepResult(
                                stage_number=2,
                                stage_id=sdef.stage_id,
                                stage_name=sdef.name,
                                status=StageExecutionStatus.COMPLETED,
                                artifact_id=trained.model_id,
                                reason=f"Trained associational predictive model '{trained.model_id}'.",
                                duration_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                            )
                        )
                    except Exception as exc:
                        reason = f"Predictive training failed: {exc}"
                        upstream_halted_reason = reason
                        steps.append(
                            StageExecutionStepResult(
                                stage_number=2,
                                stage_id=sdef.stage_id,
                                stage_name=sdef.name,
                                status=StageExecutionStatus.FAILED,
                                reason=reason,
                                blocking_reasons=[reason],
                                duration_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                            )
                        )
                elif not request.force_rerun and cur.reusable_artifact_ids:
                    steps.append(
                        StageExecutionStepResult(
                            stage_number=2,
                            stage_id=sdef.stage_id,
                            stage_name=sdef.name,
                            status=StageExecutionStatus.REUSED,
                            reused_existing_artifact=True,
                            artifact_id=cur.reusable_artifact_ids[0],
                            reason=f"Reused valid predictive model '{cur.reusable_artifact_ids[0]}'.",
                            duration_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                        )
                    )
                else:
                    reason = "No reusable predictive model exists for this dataset version; supply predictive_config to train."
                    upstream_halted_reason = reason
                    steps.append(
                        StageExecutionStepResult(
                            stage_number=2,
                            stage_id=sdef.stage_id,
                            stage_name=sdef.name,
                            status=StageExecutionStatus.BLOCKED,
                            upstream_invalidated=cur.upstream_invalidated,
                            reason=reason,
                            blocking_reasons=[reason],
                            duration_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                        )
                    )
                continue

            # ── Stage 3: Causal Discovery ───────────────────────────────────
            if num == 3:
                if request.discovery_config is not None:
                    try:
                        dcfg = DiscoveryConfig.model_validate(
                            {
                                **request.discovery_config,
                                "dataset_id": request.dataset_id,
                                "dataset_version": request.dataset_version,
                            }
                        )
                        df, _, _ = registry.get_dataframe(request.dataset_id, request.dataset_version)
                        meta = registry.get_dataset_metadata(request.dataset_id)
                        dres, _job = registry.causal_discovery_service.run_discovery(
                            df=df,
                            dataset_metadata=meta,
                            config=dcfg,
                        )
                        active_graph_id = dres.candidate_graph.graph_id
                        # Re-check temporal contradictions on the newly discovered graph
                        contradictions = audit_graph_temporal_contradictions(
                            dres.candidate_graph, meta, domain_registry=registry.domains
                        )
                        if contradictions:
                            reason = "; ".join(contradictions)
                            upstream_halted_reason = reason
                            steps.append(
                                StageExecutionStepResult(
                                    stage_number=3,
                                    stage_id=sdef.stage_id,
                                    stage_name=sdef.name,
                                    status=StageExecutionStatus.BLOCKED,
                                    artifact_id=active_graph_id,
                                    reason=f"Discovered graph '{active_graph_id}' failed temporal guard: {reason}",
                                    blocking_reasons=contradictions,
                                    duration_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                                )
                            )
                        else:
                            # Fresh discovery invalidates any previous Stage 4 identification on older graphs
                            active_ident_id = None
                            steps.append(
                                StageExecutionStepResult(
                                    stage_number=3,
                                    stage_id=sdef.stage_id,
                                    stage_name=sdef.name,
                                    status=StageExecutionStatus.COMPLETED,
                                    artifact_id=active_graph_id,
                                    reason=f"Discovered candidate graph '{active_graph_id}' ({dres.candidate_graph.structure_type.value}).",
                                    warnings=(
                                        ["CPDAG contains unresolved edges; CIF never silently orients them."]
                                        if dres.candidate_graph.structure_type != GraphStructureType.DAG
                                        else []
                                    ),
                                    duration_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                                )
                            )
                    except Exception as exc:
                        reason = f"Causal discovery failed: {exc}"
                        upstream_halted_reason = reason
                        steps.append(
                            StageExecutionStepResult(
                                stage_number=3,
                                stage_id=sdef.stage_id,
                                stage_name=sdef.name,
                                status=StageExecutionStatus.FAILED,
                                reason=reason,
                                blocking_reasons=[reason],
                                duration_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                            )
                        )
                elif not request.force_rerun and cur.reusable_artifact_ids:
                    active_graph_id = cur.reusable_artifact_ids[0]
                    steps.append(
                        StageExecutionStepResult(
                            stage_number=3,
                            stage_id=sdef.stage_id,
                            stage_name=sdef.name,
                            status=StageExecutionStatus.REUSED,
                            reused_existing_artifact=True,
                            artifact_id=active_graph_id,
                            reason=f"Reused temporally valid candidate graph '{active_graph_id}'.",
                            warnings=cur.warnings,
                            duration_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                        )
                    )
                else:
                    reason = (
                        "; ".join(cur.blocking_reasons)
                        if cur.blocking_reasons
                        else "No valid candidate causal graph exists for this dataset; supply discovery_config."
                    )
                    upstream_halted_reason = reason
                    steps.append(
                        StageExecutionStepResult(
                            stage_number=3,
                            stage_id=sdef.stage_id,
                            stage_name=sdef.name,
                            status=StageExecutionStatus.BLOCKED,
                            upstream_invalidated=cur.upstream_invalidated,
                            reason=reason,
                            blocking_reasons=[reason],
                            duration_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                        )
                    )
                continue

            # ── Stage 4: Causal Identification ──────────────────────────────
            if num == 4:
                if request.identification_query is not None:
                    try:
                        q_payload = {
                            **request.identification_query,
                            "dataset_id": request.dataset_id,
                            "dataset_version": request.dataset_version,
                            "graph_id": request.identification_query.get("graph_id") or active_graph_id,
                        }
                        query = CausalQuery.model_validate(q_payload)
                        graph_rec = next(
                            (
                                r
                                for r in registry.causal_discovery_service.list_results()
                                if r.candidate_graph.graph_id == query.graph_id
                            ),
                            None,
                        )
                        if graph_rec is None or graph_rec.dataset_id != request.dataset_id:
                            raise ValueError(
                                f"Graph '{query.graph_id}' does not belong to dataset '{request.dataset_id}'."
                            )
                        df, _, _ = registry.get_dataframe(request.dataset_id, request.dataset_version)
                        meta = registry.get_dataset_metadata(request.dataset_id)
                        ires = registry.causal_identification_service.run_identification(
                            query,
                            df,
                            meta,
                            schema_hash=meta.schema_hash,
                            discovery_service=registry.causal_discovery_service,
                            domain_registry=registry.domains,
                        )
                        if not ires.is_identifiable:
                            reason = (
                                f"Identification '{ires.identification_id}' refused: query {ires.treatment} -> {ires.outcome} "
                                f"is NOT identifiable (status='{ires.status.value}'). Stage 5 remains strictly blocked."
                            )
                            upstream_halted_reason = reason
                            steps.append(
                                StageExecutionStepResult(
                                    stage_number=4,
                                    stage_id=sdef.stage_id,
                                    stage_name=sdef.name,
                                    status=StageExecutionStatus.BLOCKED,
                                    artifact_id=ires.identification_id,
                                    reason=reason,
                                    blocking_reasons=ires.failure_explanations or [reason],
                                    duration_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                                )
                            )
                        else:
                            active_ident_id = ires.identification_id
                            steps.append(
                                StageExecutionStepResult(
                                    stage_number=4,
                                    stage_id=sdef.stage_id,
                                    stage_name=sdef.name,
                                    status=StageExecutionStatus.COMPLETED,
                                    artifact_id=ires.identification_id,
                                    reason=f"Identified {ires.treatment} -> {ires.outcome} via {ires.method.value}.",
                                    warnings=ires.warnings,
                                    duration_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                                )
                            )
                    except Exception as exc:
                        reason = f"Causal identification failed or refused: {exc}"
                        upstream_halted_reason = reason
                        steps.append(
                            StageExecutionStepResult(
                                stage_number=4,
                                stage_id=sdef.stage_id,
                                stage_name=sdef.name,
                                status=StageExecutionStatus.BLOCKED,
                                reason=reason,
                                blocking_reasons=[reason],
                                duration_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                            )
                        )
                elif not request.force_rerun and active_ident_id is not None:
                    steps.append(
                        StageExecutionStepResult(
                            stage_number=4,
                            stage_id=sdef.stage_id,
                            stage_name=sdef.name,
                            status=StageExecutionStatus.REUSED,
                            reused_existing_artifact=True,
                            artifact_id=active_ident_id,
                            reason=f"Reused verified Stage 4 identification '{active_ident_id}' on graph '{active_graph_id}'.",
                            warnings=cur.warnings,
                            duration_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                        )
                    )
                else:
                    reason = (
                        "; ".join(cur.blocking_reasons)
                        if cur.blocking_reasons
                        else "No verified Stage 4 identification exists for the active graph; supply identification_query."
                    )
                    upstream_halted_reason = reason
                    steps.append(
                        StageExecutionStepResult(
                            stage_number=4,
                            stage_id=sdef.stage_id,
                            stage_name=sdef.name,
                            status=StageExecutionStatus.BLOCKED,
                            upstream_invalidated=cur.upstream_invalidated,
                            reason=reason,
                            blocking_reasons=[reason],
                            duration_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                        )
                    )
                continue

            # ── Stage 5: Causal Estimation & Counterfactuals ────────────────
            if num == 5:
                if request.estimation_config is not None:
                    if active_ident_id is None:
                        reason = "Cannot execute Stage 5 effect estimation without a verified Stage 4 identification."
                        upstream_halted_reason = reason
                        steps.append(
                            StageExecutionStepResult(
                                stage_number=5,
                                stage_id=sdef.stage_id,
                                stage_name=sdef.name,
                                status=StageExecutionStatus.BLOCKED,
                                reason=reason,
                                blocking_reasons=[reason],
                                duration_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                            )
                        )
                        continue
                    try:
                        ecfg = EstimationConfig.model_validate(
                            {
                                **request.estimation_config,
                                "identification_id": request.estimation_config.get("identification_id") or active_ident_id,
                            }
                        )
                        ident_rec = registry.causal_identification_service.get_result(ecfg.identification_id)
                        graph_rec = registry.causal_discovery_service.get_graph(ident_rec.graph_id)
                        df, _, _ = registry.get_dataframe(ident_rec.dataset_id, ident_rec.dataset_version)
                        meta = registry.get_dataset_metadata(ident_rec.dataset_id)
                        eres = registry.causal_estimation_service.run_estimation(
                            ecfg,
                            ident_rec,
                            df,
                            schema_hash=meta.schema_hash,
                            graph=graph_rec,
                            dataset_meta=meta,
                            domain_registry=registry.domains,
                        )
                        steps.append(
                            StageExecutionStepResult(
                                stage_number=5,
                                stage_id=sdef.stage_id,
                                stage_name=sdef.name,
                                status=StageExecutionStatus.COMPLETED,
                                artifact_id=eres.estimation_id,
                                reason=f"Estimated causal effect '{eres.estimation_id}' via {eres.estimator.value}.",
                                warnings=eres.warnings,
                                duration_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                            )
                        )
                    except Exception as exc:
                        reason = f"Causal estimation refused or failed: {exc}"
                        upstream_halted_reason = reason
                        steps.append(
                            StageExecutionStepResult(
                                stage_number=5,
                                stage_id=sdef.stage_id,
                                stage_name=sdef.name,
                                status=StageExecutionStatus.BLOCKED,
                                reason=reason,
                                blocking_reasons=[reason],
                                duration_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                            )
                        )
                elif request.scm_config is not None:
                    try:
                        scfg = SCMConfig.model_validate(
                            {
                                **request.scm_config,
                                "dataset_id": request.dataset_id,
                                "dataset_version": request.dataset_version,
                                "graph_id": request.scm_config.get("graph_id") or active_graph_id,
                            }
                        )
                        graph_obj = registry.causal_discovery_service.get_graph(scfg.graph_id)
                        df, _, _ = registry.get_dataframe(request.dataset_id, request.dataset_version)
                        meta = registry.get_dataset_metadata(request.dataset_id)
                        ident_obj = (
                            registry.causal_identification_service.get_result(scfg.identification_id)
                            if scfg.identification_id
                            else None
                        )
                        scm_rec = registry.counterfactual_service.fit_scm(
                            scfg,
                            df,
                            meta,
                            schema_hash=meta.schema_hash,
                            discovery_service=registry.causal_discovery_service,
                            identification_service=registry.causal_identification_service,
                            domain_registry=registry.domains,
                        )
                        steps.append(
                            StageExecutionStepResult(
                                stage_number=5,
                                stage_id=sdef.stage_id,
                                stage_name=sdef.name,
                                status=StageExecutionStatus.COMPLETED,
                                artifact_id=scm_rec.scm_id,
                                reason=f"Fit executable SCM '{scm_rec.scm_id}' on DAG '{scfg.graph_id}'.",
                                warnings=scm_rec.warnings,
                                duration_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                            )
                        )
                    except Exception as exc:
                        reason = f"SCM fitting refused or failed: {exc}"
                        upstream_halted_reason = reason
                        steps.append(
                            StageExecutionStepResult(
                                stage_number=5,
                                stage_id=sdef.stage_id,
                                stage_name=sdef.name,
                                status=StageExecutionStatus.BLOCKED,
                                reason=reason,
                                blocking_reasons=[reason],
                                duration_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                            )
                        )
                elif not request.force_rerun and cur.reusable_artifact_ids:
                    steps.append(
                        StageExecutionStepResult(
                            stage_number=5,
                            stage_id=sdef.stage_id,
                            stage_name=sdef.name,
                            status=StageExecutionStatus.REUSED,
                            reused_existing_artifact=True,
                            artifact_id=cur.reusable_artifact_ids[0],
                            reason=f"Reused valid Stage 5 artifact '{cur.reusable_artifact_ids[0]}'.",
                            warnings=cur.warnings,
                            duration_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                        )
                    )
                else:
                    reason = (
                        "; ".join(cur.blocking_reasons)
                        if cur.blocking_reasons
                        else "No valid Stage 5 estimate or executable SCM exists; supply estimation_config or scm_config."
                    )
                    upstream_halted_reason = reason
                    steps.append(
                        StageExecutionStepResult(
                            stage_number=5,
                            stage_id=sdef.stage_id,
                            stage_name=sdef.name,
                            status=StageExecutionStatus.BLOCKED,
                            upstream_invalidated=cur.upstream_invalidated,
                            reason=reason,
                            blocking_reasons=[reason],
                            duration_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                        )
                    )
                continue

            # ── Stage 6: Decision, Evidence & Monitoring ────────────────────
            if num == 6:
                if cur.reusable_artifact_ids and not request.force_rerun:
                    steps.append(
                        StageExecutionStepResult(
                            stage_number=6,
                            stage_id=sdef.stage_id,
                            stage_name=sdef.name,
                            status=StageExecutionStatus.REUSED,
                            reused_existing_artifact=True,
                            artifact_id=cur.reusable_artifact_ids[0],
                            reason=f"Reused valid Stage 6 audit/evidence artifact '{cur.reusable_artifact_ids[0]}'.",
                            warnings=cur.warnings,
                            duration_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                        )
                    )
                else:
                    # Verify upstream readiness without bypassing abstention or fabricating recommendations
                    refreshed = self.inspect_dataset_pipeline_status(
                        dataset_id=request.dataset_id,
                        registry=registry,
                        dataset_version=request.dataset_version,
                    )
                    s5_now = refreshed.stages[4]
                    s2_now = refreshed.stages[1]
                    if target_workspace in ("evidence_robustness", "decision_recommendations") and not s5_now.reusable_artifact_ids:
                        reason = (
                            "Stage 6 Evidence/Decision execution blocked: requires a validated Stage 5 causal estimate. "
                            "Mandatory abstention safeguard prevents recommendations without causal evidence."
                        )
                        upstream_halted_reason = reason
                        steps.append(
                            StageExecutionStepResult(
                                stage_number=6,
                                stage_id=sdef.stage_id,
                                stage_name=sdef.name,
                                status=StageExecutionStatus.BLOCKED,
                                reason=reason,
                                blocking_reasons=[reason],
                                duration_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                            )
                        )
                    else:
                        ready_note = (
                            f"Stage 6 ready for workspace '{target_workspace or 'stage_6'}' "
                            f"(upstream predictive={len(s2_now.reusable_artifact_ids)}, causal={len(s5_now.reusable_artifact_ids)})."
                        )
                        steps.append(
                            StageExecutionStepResult(
                                stage_number=6,
                                stage_id=sdef.stage_id,
                                stage_name=sdef.name,
                                status=StageExecutionStatus.COMPLETED,
                                artifact_id=s5_now.latest_artifact_id or s2_now.latest_artifact_id or request.dataset_id,
                                reason=ready_note,
                                warnings=cur.warnings,
                                duration_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                            )
                        )

        reused_stages = [s.stage_number for s in steps if s.status == StageExecutionStatus.REUSED]
        executed_stages = [s.stage_number for s in steps if s.status == StageExecutionStatus.COMPLETED]
        blocked_stages = [s.stage_number for s in steps if s.status == StageExecutionStatus.BLOCKED]
        failed_stages = [s.stage_number for s in steps if s.status == StageExecutionStatus.FAILED]
        skipped_stages = [s.stage_number for s in steps if s.status == StageExecutionStatus.SKIPPED]

        if failed_stages:
            overall = StageExecutionStatus.FAILED
        elif blocked_stages:
            overall = StageExecutionStatus.BLOCKED
        elif executed_stages:
            overall = StageExecutionStatus.COMPLETED
        else:
            overall = StageExecutionStatus.REUSED

        run = PipelineExecutionRun(
            run_id=run_id,
            trigger_type=trigger_type,
            target_stage=target_stage,
            target_workspace=target_workspace,
            dataset_id=request.dataset_id,
            dataset_version=request.dataset_version,
            required_stages=list(required_stages),
            overall_status=overall,
            steps=steps,
            reused_stages=reused_stages,
            executed_stages=executed_stages,
            blocked_stages=blocked_stages,
            skipped_stages=skipped_stages,
            refusal_safeguards_enforced=True,
            started_at=started_at,
            completed_at=datetime.now(timezone.utc),
        )
        self._save_run(run)
        return run
