"""Immutable Disk Persistence Manager for Stage 12 Decision Intelligence artifacts.

Stores write-once artifacts at:
`experiments/runs/decisions/<decision_id>/result.json`
"""

from __future__ import annotations

import json
from pathlib import Path

from cif.core.exceptions import ResourceNotFoundError
from cif.schemas.decision_intelligence import DecisionResultRecord


class DecisionResultManager:
    """Persists and retrieves immutable Stage 12 decision records without overwriting prior runs."""

    def __init__(self, storage_dir: Path) -> None:
        self.storage_dir = storage_dir
        self.storage_dir.mkdir(parents=True, exist_ok=True)
        self._records: dict[str, DecisionResultRecord] = {}

    def save(self, record: DecisionResultRecord) -> DecisionResultRecord:
        run_dir = self.storage_dir / record.decision_id
        run_dir.mkdir(parents=True, exist_ok=False)
        out_path = run_dir / "result.json"
        persisted = record.model_copy(update={"storage_path": str(out_path)})
        out_path.write_text(
            json.dumps(persisted.model_dump(mode="json"), indent=2, sort_keys=True),
            encoding="utf-8",
        )
        self._records[persisted.decision_id] = persisted
        return persisted

    def get(self, decision_id: str) -> DecisionResultRecord:
        if decision_id in self._records:
            return self._records[decision_id]
        path = self.storage_dir / decision_id / "result.json"
        if path.exists():
            rec = DecisionResultRecord.model_validate_json(path.read_text(encoding="utf-8"))
            self._records[decision_id] = rec
            return rec
        raise ResourceNotFoundError("Decision evaluation", decision_id)

    def list_all(self) -> list[DecisionResultRecord]:
        if self.storage_dir.exists():
            for child in self.storage_dir.iterdir():
                res_file = child / "result.json"
                if child.is_dir() and res_file.exists() and child.name not in self._records:
                    try:
                        self._records[child.name] = DecisionResultRecord.model_validate_json(
                            res_file.read_text(encoding="utf-8")
                        )
                    except Exception:
                        continue
        return sorted(self._records.values(), key=lambda r: r.evaluated_at, reverse=True)
