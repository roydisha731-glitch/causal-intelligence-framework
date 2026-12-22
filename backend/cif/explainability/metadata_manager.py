"""Metadata & Software Version Manager for Stage 9 Explainability."""

from __future__ import annotations

import importlib.metadata


class ExplainabilityMetadataManager:
    """Collects software and scientific library versions for explanation provenance."""

    @staticmethod
    def get_library_versions() -> dict[str, str]:
        versions: dict[str, str] = {}
        for pkg in ("scikit-learn", "numpy", "pandas", "scipy", "networkx", "statsmodels", "shap"):
            try:
                versions[pkg] = importlib.metadata.version(pkg)
            except importlib.metadata.PackageNotFoundError:
                versions[pkg] = "not_installed"
        return versions
