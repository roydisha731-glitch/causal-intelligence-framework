"""Shared Pytest fixtures for CIF backend tests."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from cif.core.config import CIFSettings
from cif.core.registry import create_default_registry
from cif.main import create_app


@pytest.fixture
def client() -> TestClient:
    """Create a fresh isolated FastAPI TestClient per test."""
    settings = CIFSettings.from_yaml_and_env()
    registry = create_default_registry()
    app = create_app(settings=settings, registry=registry)
    return TestClient(app)
