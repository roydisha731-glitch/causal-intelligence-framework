"""Immutable Persistence Manager for Stage 11 Evidence & Robustness Artifacts.

Stores every evaluation under:
    experiments/runs/evidence/<evidence_id>/result.json
Never overwrites prior artifacts.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

from cif.core.exceptions import EvidenceExecutionError, ResourceNotFoundError
from cif.schemas.evidence import EvidenceResultRecord, EvidenceSummary

logger = logging.getLogger(__name__)


class EvidenceResultManager:
    """Persists immutable Stage 11 evidence artifacts and serves historical queries."""

    def __init__(self, base_dir: Path) -> None:
        self._base_dir = Path(base_dir)
        self._base_dir.mkdir(parents=True, exist_ok=True)
        self._cache: dict[str, EvidenceResultRecord] = {}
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
                rec = EvidenceResultRecord.model_validate(data)
                self._cache[rec.evidence_id] = rec
            except Exception as exc:  # pragma: no cover
                logger.warning("Skipping unreadable evidence artifact %s: %s", artifact, exc)

    def save(self, record: EvidenceResultRecord) -> EvidenceResultRecord:
        run_dir = self._base_dir / record.evidence_id
        try:
            run_dir.mkdir(parents=True, exist_ok=False)
        except FileExistsError as exc:
            raise EvidenceExecutionError(
                f"Evidence artifact '{record.evidence_id}' already exists; overwriting is prohibited."
            ) from exc

        target = run_dir / "result.json"
        persisted = record.model_copy(update={"storage_path": str(target)})
        target.write_text(
            json.dumps(persisted.model_dump(mode="json"), indent=2),
            encoding="utf-8",
        )
        self._cache[persisted.evidence_id] = persisted
        return persisted

    def get(self, evidence_id: str) -> EvidenceResultRecord:
        rec = self._cache.get(evidence_id)
        if rec is None:
            raise ResourceNotFoundError("Evidence evaluation", evidence_id)
        return rec

    def list_summaries(
        self,
        *,
        evaluation_type: str | None = None,
        overall_status: str | None = None,
    ) -> list[EvidenceSummary]:
        items: list[EvidenceSummary] = []
        for rec in sorted(self._cache.values(), key=lambda r: r.evaluated_at, reverse=True):
            if evaluation_type and rec.evaluation_type.value != evaluation_type:
                continue
            if overall_status and rec.overall_status.value != overall_status:
                continue
            source_id = (
                (rec.estimation_ids[0] if rec.estimation_ids else None)
                or rec.identification_id
                or rec.graph_id
                or rec.reliability_id
                or (rec.dataset_ids[0] if rec.dataset_ids else None)
            )
            items.append(
                EvidenceSummary(
                    evidence_id=rec.evidence_id,
                    evaluation_type=rec.evaluation_type,
                    overall_status=rec.overall_status,
                    epistemic_status=rec.epistemic_status,
                    source_artifact_id=source_id,
                    failed_test_count=len(rec.diagnostics.failed_tests),
                    warning_count=rec.diagnostics.warning_count,
                    summary=rec.summary,
                    evaluated_at=rec.evaluated_at,
                )
            )
        return items
