"""Immutable Persistence Manager for Stage 9 Explainability Artifacts.

Stores every explanation under:
    experiments/runs/explainability/<explanation_id>/result.json
Never overwrites prior explanation artifacts.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

from cif.core.exceptions import ExplainabilityExecutionError, ResourceNotFoundError
from cif.schemas.explainability import ExplanationResultRecord, ExplanationSummary

logger = logging.getLogger(__name__)


class ExplainabilityResultManager:
    """Writes immutable Stage 9 explanation artifacts and serves history queries."""

    def __init__(self, base_dir: Path) -> None:
        self._base_dir = Path(base_dir)
        self._base_dir.mkdir(parents=True, exist_ok=True)
        self._cache: dict[str, ExplanationResultRecord] = {}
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
                rec = ExplanationResultRecord.model_validate(data)
                self._cache[rec.explanation_id] = rec
            except Exception as exc:  # pragma: no cover - defensive load of corrupted external files
                logger.warning("Skipping unreadable explanation artifact %s: %s", artifact, exc)

    def save(self, record: ExplanationResultRecord) -> ExplanationResultRecord:
        run_dir = self._base_dir / record.explanation_id
        try:
            run_dir.mkdir(parents=True, exist_ok=False)
        except FileExistsError as exc:
            raise ExplainabilityExecutionError(
                f"Explanation artifact '{record.explanation_id}' already exists; overwriting is prohibited."
            ) from exc

        target = run_dir / "result.json"
        persisted = record.model_copy(update={"storage_path": str(target)})
        target.write_text(
            json.dumps(persisted.model_dump(mode="json"), indent=2),
            encoding="utf-8",
        )
        self._cache[persisted.explanation_id] = persisted
        return persisted

    def get(self, explanation_id: str) -> ExplanationResultRecord:
        rec = self._cache.get(explanation_id)
        if rec is None:
            raise ResourceNotFoundError("Explanation", explanation_id)
        return rec

    def list_summaries(
        self,
        *,
        explanation_type: str | None = None,
        dataset_id: str | None = None,
    ) -> list[ExplanationSummary]:
        items: list[ExplanationSummary] = []
        for rec in sorted(self._cache.values(), key=lambda r: r.executed_at, reverse=True):
            if explanation_type and rec.explanation_type.value != explanation_type:
                continue
            if dataset_id and rec.dataset_id != dataset_id:
                continue
            source_id = (
                rec.counterfactual_run_id
                or rec.scm_id
                or rec.estimation_id
                or rec.identification_id
                or rec.model_id
                or rec.graph_id
            )
            items.append(
                ExplanationSummary(
                    explanation_id=rec.explanation_id,
                    explanation_type=rec.explanation_type,
                    method=rec.method,
                    status=rec.status,
                    is_causal_claim=rec.is_causal_claim,
                    epistemic_status=rec.epistemic_status,
                    dataset_id=rec.dataset_id,
                    source_artifact_id=source_id,
                    summary=rec.summary,
                    executed_at=rec.executed_at,
                )
            )
        return items
