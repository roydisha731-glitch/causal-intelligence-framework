"""Software & library version metadata manager for Stage 11 Evidence & Robustness runs."""

from __future__ import annotations

import importlib.metadata
import platform


class EvidenceMetadataManager:
    """Captures exact software versions for reproducible Stage 11 provenance."""

    @staticmethod
    def get_library_versions() -> dict[str, str]:
        versions: dict[str, str] = {"python": platform.python_version()}
        for pkg in ("numpy", "pandas", "scipy", "scikit-learn", "statsmodels", "networkx", "pydantic"):
            try:
                versions[pkg] = importlib.metadata.version(pkg)
            except importlib.metadata.PackageNotFoundError:
                versions[pkg] = "not_installed"
        return versions
