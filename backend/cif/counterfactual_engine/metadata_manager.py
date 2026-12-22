"""Metadata & Reproducibility Hash Manager for Stage 8 SCMs and Runs."""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
from typing import Any

from cif.schemas.causal_discovery import CandidateCausalGraph
from cif.schemas.counterfactual import SCMConfig


class CounterfactualMetadataManager:
    """Computes library versions and deterministic SHA-256 configuration hashes."""

    @staticmethod
    def get_library_versions() -> dict[str, str]:
        versions: dict[str, str] = {}
        for pkg in ("numpy", "pandas", "scipy", "statsmodels", "networkx", "pydantic"):
            try:
                versions[pkg] = importlib.metadata.version(pkg)
            except importlib.metadata.PackageNotFoundError:
                versions[pkg] = "not_installed"
        return versions

    @staticmethod
    def compute_scm_config_hash(config: SCMConfig, graph: CandidateCausalGraph) -> str:
        payload: dict[str, Any] = {
            "config": config.model_dump(mode="json", exclude={"inline_graph"}),
            "graph_id": graph.graph_id,
            "nodes": sorted(n.node_id for n in graph.nodes),
            "edges": sorted(f"{e.source}|{e.edge_type.value}|{e.target}" for e in graph.edges),
        }
        return hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()
