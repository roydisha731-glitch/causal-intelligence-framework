"""Versioned, non-overwriting model artifact persistence store (Task 5).

Stores trained scikit-learn pipelines and provenance JSON sidecars separately from
raw (`data/raw`) and processed (`data/processed`) datasets.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib

from cif.core.exceptions import ModelVersionConflictError, ResourceNotFoundError
from cif.schemas.predictive import TrainedModelMetadata


class ModelArtifactStore:
    """Persists versioned predictive models on disk without overwriting existing versions."""

    def __init__(self, models_dir: Path) -> None:
        self.models_dir = models_dir

    def artifact_dir(self, model_id: str, model_version: str) -> Path:
        return self.models_dir / model_id / model_version

    def save(
        self,
        *,
        model_id: str,
        model_version: str,
        pipeline: Any,
        metadata: TrainedModelMetadata,
    ) -> Path:
        target_dir = self.artifact_dir(model_id, model_version)
        model_file = target_dir / "model.joblib"
        meta_file = target_dir / "metadata.json"

        if model_file.exists() or meta_file.exists():
            raise ModelVersionConflictError(model_id, model_version)

        target_dir.mkdir(parents=True, exist_ok=True)
        joblib.dump(pipeline, model_file)
        meta_file.write_text(
            json.dumps(metadata.model_dump(mode="json"), indent=2),
            encoding="utf-8",
        )
        return model_file

    def load_pipeline(self, artifact_path: str) -> Any:
        path = Path(artifact_path)
        if not path.exists():
            raise ResourceNotFoundError("Model artifact file", artifact_path)
        return joblib.load(path)
