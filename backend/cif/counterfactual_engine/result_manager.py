"""Immutable Persistence & Scenario Comparison Manager for Stage 8 Counterfactual Engine.

Persists every SCM fit, intervention, and individual counterfactual immutably under:
    experiments/runs/counterfactual/<run_id>/result.json
Never overwrites previous runs.
"""

from __future__ import annotations

import json
from pathlib import Path

from cif.core.exceptions import CounterfactualValidationError, ResourceNotFoundError
from cif.core.logging import get_logger
from cif.counterfactual_engine.scm_builder import FittedSCM
from cif.schemas.counterfactual import (
    CounterfactualResultRecord,
    CounterfactualRunSummary,
    CounterfactualRunType,
    InterventionComparisonItem,
    InterventionComparisonReport,
    InterventionDiagnosticsReport,
    InterventionResultRecord,
    SCMDiagnosticsReport,
    SCMModelRecord,
)

logger = get_logger("counterfactual_engine.result_manager")


class CounterfactualResultManager:
    """Stores fitted SCMs and immutable run artifacts without overwriting earlier results."""

    def __init__(self, storage_dir: Path) -> None:
        self.storage_dir = storage_dir
        self.storage_dir.mkdir(parents=True, exist_ok=True)
        self._scms: dict[str, FittedSCM] = {}
        self._persisted_scms: dict[str, SCMModelRecord] = {}
        self._runs: dict[str, InterventionResultRecord | CounterfactualResultRecord] = {}
        self._load_existing_records()

    def _load_existing_records(self) -> None:
        """Read-only hydration of persisted SCM metadata and run records without altering disk files."""
        if not self.storage_dir.exists():
            return

        scms_loaded: list[SCMModelRecord] = []
        runs_loaded: list[InterventionResultRecord | CounterfactualResultRecord] = []
        for result_file in sorted(self.storage_dir.glob("*/result.json")):
            try:
                raw = json.loads(result_file.read_text(encoding="utf-8"))
                if "scm_id" in raw and "equations" in raw and "run_id" not in raw:
                    rec = SCMModelRecord.model_validate(raw)
                    if not rec.storage_path:
                        rec = rec.model_copy(update={"storage_path": str(result_file.as_posix())})
                    scms_loaded.append(rec)
                elif raw.get("run_type") == "intervention":
                    rec_i = InterventionResultRecord.model_validate(raw)
                    if not rec_i.storage_path:
                        rec_i = rec_i.model_copy(update={"storage_path": str(result_file.as_posix())})
                    runs_loaded.append(rec_i)
                elif raw.get("run_type") == "counterfactual":
                    rec_c = CounterfactualResultRecord.model_validate(raw)
                    if not rec_c.storage_path:
                        rec_c = rec_c.model_copy(update={"storage_path": str(result_file.as_posix())})
                    runs_loaded.append(rec_c)
            except Exception as exc:
                logger.warning(
                    "Skipping unreadable persisted counterfactual artifact",
                    extra={"path": str(result_file), "error": str(exc)},
                )

        scms_loaded.sort(key=lambda r: (r.executed_at, r.scm_id))
        for rec in scms_loaded:
            self._persisted_scms[rec.scm_id] = rec

        runs_loaded.sort(key=lambda r: (r.executed_at, r.run_id))
        for run in runs_loaded:
            self._runs[run.run_id] = run

    def _write_immutable(self, run_id: str, payload: dict) -> Path:
        run_dir = self.storage_dir / run_id
        run_dir.mkdir(parents=True, exist_ok=False)
        target_file = run_dir / "result.json"
        target_file.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return target_file

    def save_scm(self, fitted_scm: FittedSCM) -> FittedSCM:
        scm_id = fitted_scm.record.scm_id
        target = self._write_immutable(scm_id, fitted_scm.record.model_dump(mode="json"))
        updated_record = fitted_scm.record.model_copy(
            update={"storage_path": str(target.as_posix())}
        )
        # Re-write with finalized storage_path inside the newly created immutable directory
        target.write_text(json.dumps(updated_record.model_dump(mode="json"), indent=2), encoding="utf-8")
        fitted_scm.record = updated_record
        self._scms[scm_id] = fitted_scm
        self._persisted_scms[scm_id] = updated_record
        return fitted_scm

    def has_in_memory_state(self, scm_id: str) -> bool:
        """Return True iff `scm_id` has active in-memory residual/exogenous state for execution."""
        return scm_id in self._scms

    def get_fitted_scm(self, scm_id: str) -> FittedSCM:
        scm = self._scms.get(scm_id)
        if scm is None:
            if scm_id in self._persisted_scms:
                raise CounterfactualValidationError(
                    f"Persisted SCM '{scm_id}' is available for read-only audit/inspection, "
                    "but was created in a prior session without in-memory residual state. "
                    "Validate the graph and refit an audited SCM in the current session before running interventions."
                )
            raise ResourceNotFoundError("SCM", scm_id)
        return scm

    def get_scm_record(self, scm_id: str) -> SCMModelRecord:
        if scm_id in self._scms:
            return self._scms[scm_id].record
        if scm_id in self._persisted_scms:
            return self._persisted_scms[scm_id]
        raise ResourceNotFoundError("SCM", scm_id)

    def list_scms(self) -> list[SCMModelRecord]:
        combined: dict[str, SCMModelRecord] = dict(self._persisted_scms)
        for scm_id, fitted in self._scms.items():
            combined[scm_id] = fitted.record
        items = list(combined.values())
        items.sort(key=lambda r: (r.executed_at, r.scm_id))
        return items

    def save_intervention(self, record: InterventionResultRecord) -> InterventionResultRecord:
        target = self._write_immutable(record.run_id, record.model_dump(mode="json"))
        saved = record.model_copy(update={"storage_path": str(target.as_posix())})
        target.write_text(json.dumps(saved.model_dump(mode="json"), indent=2), encoding="utf-8")
        self._runs[saved.run_id] = saved
        return saved

    def save_counterfactual(self, record: CounterfactualResultRecord) -> CounterfactualResultRecord:
        target = self._write_immutable(record.run_id, record.model_dump(mode="json"))
        saved = record.model_copy(update={"storage_path": str(target.as_posix())})
        target.write_text(json.dumps(saved.model_dump(mode="json"), indent=2), encoding="utf-8")
        self._runs[saved.run_id] = saved
        return saved

    def get_run(self, run_id: str) -> InterventionResultRecord | CounterfactualResultRecord:
        rec = self._runs.get(run_id)
        if rec is None:
            raise ResourceNotFoundError("CounterfactualRun", run_id)
        return rec

    def get_diagnostics(self, run_id: str) -> InterventionDiagnosticsReport | SCMDiagnosticsReport:
        if run_id in self._runs:
            return self._runs[run_id].diagnostics
        if run_id in self._scms:
            return self._scms[run_id].record.diagnostics
        if run_id in self._persisted_scms:
            return self._persisted_scms[run_id].diagnostics
        raise ResourceNotFoundError("CounterfactualRunOrSCM", run_id)

    def list_runs(self) -> list[CounterfactualRunSummary]:
        summaries: list[CounterfactualRunSummary] = []
        for rec in self._runs.values():
            if isinstance(rec, InterventionResultRecord):
                summaries.append(
                    CounterfactualRunSummary(
                        run_id=rec.run_id,
                        run_type=CounterfactualRunType.INTERVENTION,
                        scm_id=rec.scm_id,
                        dataset_id=rec.dataset_id,
                        graph_id=rec.graph_id,
                        target_outcome=rec.target_outcome,
                        interventions=rec.interventions,
                        status=rec.status,
                        effect_summary=rec.outcome_difference,
                        extrapolation_detected=rec.diagnostics.extrapolation_detected,
                        executed_at=rec.executed_at,
                    )
                )
            else:
                summaries.append(
                    CounterfactualRunSummary(
                        run_id=rec.run_id,
                        run_type=CounterfactualRunType.COUNTERFACTUAL,
                        scm_id=rec.scm_id,
                        dataset_id=rec.dataset_id,
                        graph_id=rec.graph_id,
                        target_outcome=rec.target_outcome,
                        interventions=rec.interventions,
                        status=rec.status,
                        effect_summary=rec.individual_difference,
                        extrapolation_detected=rec.diagnostics.extrapolation_detected,
                        executed_at=rec.executed_at,
                    )
                )
        return summaries

    def compare_interventions(self, run_ids: list[str]) -> InterventionComparisonReport:
        unique_ids = list(dict.fromkeys(run_ids))
        if len(unique_ids) < 2:
            raise CounterfactualValidationError("At least 2 distinct intervention run_ids are required for comparison.")

        records: list[InterventionResultRecord] = []
        for rid in unique_ids:
            rec = self.get_run(rid)
            if not isinstance(rec, InterventionResultRecord):
                raise CounterfactualValidationError(
                    f"Run '{rid}' is an individual counterfactual, not a population intervention scenario. "
                    "Scenario comparison applies to intervention runs only."
                )
            records.append(rec)

        scm_ids = {r.scm_id for r in records}
        outcomes = {r.target_outcome for r in records}
        same_ctx = len(scm_ids) == 1 and len(outcomes) == 1

        items = [
            InterventionComparisonItem(
                run_id=r.run_id,
                scm_id=r.scm_id,
                scenario_name=r.scenario_name,
                target_outcome=r.target_outcome,
                interventions=r.interventions,
                baseline_outcome_mean=r.baseline_outcome_mean,
                intervened_outcome_mean=r.intervened_outcome_mean,
                outcome_difference=r.outcome_difference,
                standard_error=r.uncertainty.standard_error,
                ci_lower=r.uncertainty.ci_lower,
                ci_upper=r.uncertainty.ci_upper,
                extrapolation_detected=r.diagnostics.extrapolation_detected,
            )
            for r in records
        ]

        means = [it.intervened_outcome_mean for it in items]
        best_item = max(items, key=lambda it: it.intervened_outcome_mean)
        note = (
            "Scenario comparison reflects model-implied differences under the fitted SCM structural assumptions "
            "(linearity, additive noise, modularity, causal sufficiency). It does NOT constitute an experimentally "
            "validated policy ranking."
        )
        if not same_ctx:
            note += " Warning: compared scenarios come from different SCMs or target outcomes."

        return InterventionComparisonReport(
            run_ids=unique_ids,
            same_scm_and_outcome=same_ctx,
            target_outcome=next(iter(outcomes)) if len(outcomes) == 1 else None,
            items=items,
            best_scenario_run_id=best_item.run_id,
            outcome_range=(round(min(means), 6), round(max(means), 6)),
            interpretation_note=note,
        )
