"""Immutable Persistence Manager for Stage 10 Reliability Artifacts.

Stores every evaluation under:
    experiments/runs/reliability/<reliability_id>/result.json
Never overwrites prior artifacts.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

from cif.core.exceptions import ReliabilityExecutionError, ResourceNotFoundError
from cif.schemas.reliability import ReliabilityResultRecord, ReliabilitySummary

logger = logging.getLogger(__name__)


class ReliabilityResultManager:
    """Persists immutable Stage 10 reliability records and serves history queries."""

    def __init__(self, base_dir: Path) -> None:
        self._base_dir = Path(base_dir)
        self._base_dir.mkdir(parents=True, exist_ok=True)
        self._cache: dict[str, ReliabilityResultRecord] = {}
        self._load_existing()

    def _load_existing(self) -> None:
        if not self._base_dir.exists():
            return
        for child in sorted(self._base_dir.iterdir()):
            if not child.is_dir():
                continue
            artifact = child / "result.json"
            if not artifact.is_file():
                continue
            try:
                data = json.loads(artifact.read_text(encoding="utf-8"))
                rec = ReliabilityResultRecord.model_validate(data)
                self._cache[rec.reliability_id] = rec
            except Exception as exc:  # pragma: no cover - defensive load
                logger.warning("Skipping unreadable reliability artifact %s: %s", artifact, exc)

    def save(self, record: ReliabilityResultRecord) -> ReliabilityResultRecord:
        run_dir = self._base_dir / record.reliability_id
        try:
            run_dir.mkdir(parents=True, exist_ok=False)
        except FileExistsError as exc:
            raise ReliabilityExecutionError(
                f"Reliability artifact '{record.reliability_id}' already exists; overwriting is prohibited."
            ) from exc

        target = run_dir / "result.json"
        persisted = record.model_copy(update={"storage_path": str(target)})
        target.write_text(
            json.dumps(persisted.model_dump(mode="json"), indent=2),
            encoding="utf-8",
        )
        self._cache[persisted.reliability_id] = persisted
        return persisted

    def get(self, reliability_id: str) -> ReliabilityResultRecord:
        rec = self._cache.get(reliability_id)
        if rec is None:
            raise ResourceNotFoundError("Reliability evaluation", reliability_id)
        return rec

    def list_summaries(
        self,
        *,
        evaluation_type: str | None = None,
        overall_status: str | None = None,
    ) -> list[ReliabilitySummary]:
        items: list[ReliabilitySummary] = []
        for rec in sorted(self._cache.values(), key=lambda r: r.evaluated_at, reverse=True):
            if evaluation_type and rec.evaluation_type.value != evaluation_type:
                continue
            if overall_status and rec.overall_status.value != overall_status:
                continue
            source_id = (
                rec.counterfactual_run_id
                or rec.scm_id
                or rec.estimation_id
                or rec.identification_id
                or rec.model_id
                or (rec.dataset_ids[0] if rec.dataset_ids else None)
            )
            items.append(
                ReliabilitySummary(
                    reliability_id=rec.reliability_id,
                    evaluation_type=rec.evaluation_type,
                    overall_status=rec.overall_status,
                    epistemic_status=rec.epistemic_status,
                    source_artifact_id=source_id,
                    critical_failure_count=rec.diagnostics.critical_failure_count,
                    warning_count=rec.diagnostics.warning_count,
                    summary=rec.summary,
                    evaluated_at=rec.evaluated_at,
                )
            )
        return items
