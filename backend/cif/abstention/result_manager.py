"""Immutable Disk Persistence Manager for Stage 13 Abstention artifacts.

Stores write-once artifacts at:
`experiments/runs/abstention/<abstention_id>/result.json`
"""

from __future__ import annotations

import json
from pathlib import Path

from cif.core.exceptions import ResourceNotFoundError
from cif.schemas.abstention import AbstentionResultRecord


class AbstentionResultManager:
    """Persists and retrieves immutable Stage 13 abstention evaluations."""

    def __init__(self, storage_dir: Path) -> None:
        self.storage_dir = storage_dir
        self.storage_dir.mkdir(parents=True, exist_ok=True)
        self._records: dict[str, AbstentionResultRecord] = {}

    def save(self, record: AbstentionResultRecord) -> AbstentionResultRecord:
        run_dir = self.storage_dir / record.abstention_id
        run_dir.mkdir(parents=True, exist_ok=False)
        out_path = run_dir / "result.json"
        persisted = record.model_copy(update={"storage_path": str(out_path)})
        out_path.write_text(
            json.dumps(persisted.model_dump(mode="json"), indent=2, sort_keys=True),
            encoding="utf-8",
        )
        self._records[persisted.abstention_id] = persisted
        return persisted

    def get(self, abstention_id: str) -> AbstentionResultRecord:
        if abstention_id in self._records:
            return self._records[abstention_id]
        path = self.storage_dir / abstention_id / "result.json"
        if path.exists():
            rec = AbstentionResultRecord.model_validate_json(path.read_text(encoding="utf-8"))
            self._records[abstention_id] = rec
            return rec
        raise ResourceNotFoundError("Abstention evaluation", abstention_id)

    def list_all(self) -> list[AbstentionResultRecord]:
        if self.storage_dir.exists():
            for child in self.storage_dir.iterdir():
                res_file = child / "result.json"
                if child.is_dir() and res_file.exists() and child.name not in self._records:
                    try:
                        self._records[child.name] = AbstentionResultRecord.model_validate_json(
                            res_file.read_text(encoding="utf-8")
                        )
                    except Exception:
                        continue
        return sorted(self._records.values(), key=lambda r: r.evaluated_at, reverse=True)
