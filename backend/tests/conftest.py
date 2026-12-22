"""Shared Pytest fixtures for CIF backend tests."""

from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from cif.core.config import CIFSettings
from cif.core.registry import create_default_registry
from cif.main import create_app


@pytest.fixture
def client(tmp_path: Path) -> TestClient:
    """Create a fresh isolated FastAPI TestClient per test with temporary raw/processed storage."""
    settings = CIFSettings.from_yaml_and_env()
    registry = create_default_registry(
        raw_storage_dir=tmp_path / "raw",
        processed_storage_dir=tmp_path / "processed",
        models_storage_dir=tmp_path / "models",
        discovery_storage_dir=tmp_path / "causal_discovery",
        identification_storage_dir=tmp_path / "causal_identification",
        estimation_storage_dir=tmp_path / "causal_estimation",
        counterfactual_storage_dir=tmp_path / "counterfactual",
        explainability_storage_dir=tmp_path / "explainability",
        reliability_storage_dir=tmp_path / "reliability",
        evidence_storage_dir=tmp_path / "evidence",
        decisions_storage_dir=tmp_path / "decisions",
        abstention_storage_dir=tmp_path / "abstention",
        recommendations_storage_dir=tmp_path / "recommendations",
        monitoring_storage_dir=tmp_path / "monitoring",
        max_upload_size_bytes=settings.max_upload_size_bytes,
        allowed_upload_extensions=settings.allowed_upload_extensions,
    )
    app = create_app(settings=settings, registry=registry)
    return TestClient(app)
