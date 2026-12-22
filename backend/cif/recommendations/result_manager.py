"""Immutable Disk Persistence Manager for Stage 14 Recommendations.

Stores write-once artifacts at:
`experiments/runs/recommendations/<recommendation_id>/result.json`
Never mutates or overwrites original recommendations (outdated status is tracked via Stage 15 overlay).
"""

from __future__ import annotations

import json
from pathlib import Path

from cif.core.exceptions import ResourceNotFoundError
from cif.schemas.recommendations import RecommendationResultRecord


class RecommendationResultManager:
    """Persists and retrieves immutable Stage 14 recommendations."""

    def __init__(self, storage_dir: Path) -> None:
        self.storage_dir = storage_dir
        self.storage_dir.mkdir(parents=True, exist_ok=True)
        self._records: dict[str, RecommendationResultRecord] = {}

    def save(self, record: RecommendationResultRecord) -> RecommendationResultRecord:
        run_dir = self.storage_dir / record.recommendation_id
        run_dir.mkdir(parents=True, exist_ok=False)
        out_path = run_dir / "result.json"
        persisted = record.model_copy(update={"storage_path": str(out_path)})
        out_path.write_text(
            json.dumps(persisted.model_dump(mode="json"), indent=2, sort_keys=True),
            encoding="utf-8",
        )
        self._records[persisted.recommendation_id] = persisted
        return persisted

    def get(self, recommendation_id: str) -> RecommendationResultRecord:
        if recommendation_id in self._records:
            return self._records[recommendation_id]
        path = self.storage_dir / recommendation_id / "result.json"
        if path.exists():
            rec = RecommendationResultRecord.model_validate_json(path.read_text(encoding="utf-8"))
            self._records[recommendation_id] = rec
            return rec
        raise ResourceNotFoundError("Decision recommendation", recommendation_id)

    def list_all(self) -> list[RecommendationResultRecord]:
        if self.storage_dir.exists():
            for child in self.storage_dir.iterdir():
                res_file = child / "result.json"
                if child.is_dir() and res_file.exists() and child.name not in self._records:
                    try:
                        self._records[child.name] = RecommendationResultRecord.model_validate_json(
                            res_file.read_text(encoding="utf-8")
                        )
                    except Exception:
                        continue
        return sorted(self._records.values(), key=lambda r: r.generated_at, reverse=True)
