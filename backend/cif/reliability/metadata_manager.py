"""Software & library version metadata manager for Stage 10 Reliability runs."""

from __future__ import annotations

import importlib.metadata
import platform


class ReliabilityMetadataManager:
    """Captures exact runtime library versions for Stage 10 reproducibility."""

    @staticmethod
    def get_library_versions() -> dict[str, str]:
        versions: dict[str, str] = {"python": platform.python_version()}
        for pkg in ("numpy", "pandas", "scipy", "scikit-learn", "statsmodels", "networkx", "pydantic"):
            try:
                versions[pkg] = importlib.metadata.version(pkg)
            except importlib.metadata.PackageNotFoundError:
                versions[pkg] = "not_installed"
        return versions
