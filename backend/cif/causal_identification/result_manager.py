"""Non-overwriting persistence manager for Stage 6 Causal Identification results."""

from __future__ import annotations

import json
from pathlib import Path

from cif.core.exceptions import ResourceNotFoundError
from cif.core.logging import get_logger
from cif.schemas.causal_identification import IdentificationResultRecord

logger = get_logger("causal_identification.result_manager")


class IdentificationResultManager:
    """Stores and retrieves Stage 6 identification artifacts without ever overwriting prior runs."""

    def __init__(self, storage_dir: Path) -> None:
        self.storage_dir = storage_dir
        self.storage_dir.mkdir(parents=True, exist_ok=True)
        self._results: dict[str, IdentificationResultRecord] = {}
        self._load_existing_results()

    def _load_existing_results(self) -> None:
        """Read-only hydration of persisted Stage 6 identification results from storage_dir."""
        if not self.storage_dir.exists():
            return

        loaded: list[IdentificationResultRecord] = []
        for result_file in sorted(self.storage_dir.glob("*/result.json")):
            try:
                raw = json.loads(result_file.read_text(encoding="utf-8"))
                record = IdentificationResultRecord.model_validate(raw)
                if not record.storage_path:
                    record = record.model_copy(
                        update={"storage_path": str(result_file.as_posix())}
                    )
                loaded.append(record)
            except Exception as exc:
                logger.warning(
                    "Skipping unreadable persisted identification result",
                    extra={"path": str(result_file), "error": str(exc)},
                )

        loaded.sort(key=lambda r: (r.executed_at, r.identification_id))
        for record in loaded:
            self._results[record.identification_id] = record

    def save_result(self, result: IdentificationResultRecord) -> IdentificationResultRecord:
        run_dir = self.storage_dir / result.identification_id
        run_dir.mkdir(parents=True, exist_ok=False)
        target_file = run_dir / "result.json"

        saved = result.model_copy(
            update={"storage_path": str(target_file.as_posix())}
        )
        target_file.write_text(
            json.dumps(saved.model_dump(mode="json"), indent=2),
            encoding="utf-8",
        )
        self._results[saved.identification_id] = saved
        return saved

    def get_result(self, identification_id: str) -> IdentificationResultRecord:
        result = self._results.get(identification_id)
        if result is None:
            raise ResourceNotFoundError("IdentificationResult", identification_id)
        return result

    def list_results(
        self,
        *,
        dataset_id: str | None = None,
        graph_id: str | None = None,
        identifiable_only: bool = False,
    ) -> list[IdentificationResultRecord]:
        items = list(self._results.values())
        if dataset_id is not None:
            items = [r for r in items if r.dataset_id == dataset_id]
        if graph_id is not None:
            items = [r for r in items if r.graph_id == graph_id]
        if identifiable_only:
            items = [r for r in items if r.is_identifiable]
        items.sort(key=lambda r: (r.executed_at, r.identification_id))
        return items
