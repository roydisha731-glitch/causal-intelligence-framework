"""Reproducibility metadata, assumptions, and provenance manager for Stage 4/5 (Tasks 10 & 11)."""

from __future__ import annotations

import hashlib
import json
from importlib.metadata import PackageNotFoundError, version as pkg_version
from typing import Any

from cif.schemas.causal_discovery import (
    DiscoveryAlgorithmDescriptor,
    DiscoveryConfig,
)
from cif.schemas.common import AssumptionStatus, CausalAssumption, ProvenanceRecord
from cif.schemas.dataset import DatasetMetadata


def _safe_pkg_version(name: str) -> str:
    try:
        return pkg_version(name)
    except PackageNotFoundError:
        return "not_installed"


def compute_discovery_config_hash(config: DiscoveryConfig) -> str:
    """Return deterministic SHA-256 hash of a DiscoveryConfig."""
    canonical = json.dumps(config.model_dump(mode="json"), sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


class CausalDiscoveryMetadataManager:
    """Assembles library versions, explicit causal assumptions, limitations, and provenance records."""

    def collect_library_versions(self) -> dict[str, str]:
        return {
            "causal-learn": _safe_pkg_version("causal-learn"),
            "networkx": _safe_pkg_version("networkx"),
            "numpy": _safe_pkg_version("numpy"),
            "scipy": _safe_pkg_version("scipy"),
            "pandas": _safe_pkg_version("pandas"),
        }

    def build_assumptions(
        self,
        *,
        algorithm_descriptor: DiscoveryAlgorithmDescriptor,
        config: DiscoveryConfig,
    ) -> list[CausalAssumption]:
        """Document mandatory scientific assumptions (Causal Sufficiency, Markov, Faithfulness, etc.)."""
        assumptions: list[CausalAssumption] = [
            CausalAssumption(
                assumption_id="cd-causal-sufficiency",
                name="Causal Sufficiency (No Unmeasured Confounding)",
                description=(
                    "Assumes no unobserved common causes influence two or more selected variables. "
                    + (
                        f"WARNING: User declared suspected latent confounders: {', '.join(config.domain_knowledge.suspected_latent_confounders)}."
                        if config.domain_knowledge.suspected_latent_confounders
                        else "Untestable from observational data alone."
                    )
                ),
                status=(
                    AssumptionStatus.VIOLATED
                    if config.domain_knowledge.suspected_latent_confounders
                    else AssumptionStatus.UNTESTABLE_BY_DATA
                ),
                testable=False,
            ),
            CausalAssumption(
                assumption_id="cd-markov",
                name="Causal Markov Condition",
                description=(
                    "Every variable is conditionally independent of its non-descendants given its causal parents."
                ),
                status=AssumptionStatus.DECLARED_UNTESTED,
                testable=False,
            ),
            CausalAssumption(
                assumption_id="cd-faithfulness",
                name="Causal Faithfulness",
                description=(
                    "Observed conditional independencies reflect structural d-separation rather than "
                    "exact parameter cancellations."
                ),
                status=AssumptionStatus.UNTESTABLE_BY_DATA,
                testable=False,
            ),
            CausalAssumption(
                assumption_id="cd-selection-measurement",
                name="No Selection Bias & Measurement Validity",
                description=(
                    "Assumes i.i.d. sampling without collider selection bias and accurately measured observed variables."
                ),
                status=AssumptionStatus.DECLARED_UNTESTED,
                testable=False,
            ),
        ]

        for idx, alg_assumption in enumerate(algorithm_descriptor.statistical_assumptions, start=1):
            assumptions.append(
                CausalAssumption(
                    assumption_id=f"cd-{config.algorithm.value}-alg-{idx}",
                    name=f"{algorithm_descriptor.display_name} Assumption {idx}",
                    description=alg_assumption,
                    status=AssumptionStatus.DECLARED_UNTESTED,
                    testable=False,
                )
            )

        for idx, user_assumption in enumerate(config.domain_knowledge.background_assumptions, start=1):
            assumptions.append(
                CausalAssumption(
                    assumption_id=f"cd-user-bg-{idx}",
                    name=f"Researcher Background Assumption {idx}",
                    description=user_assumption,
                    status=AssumptionStatus.DECLARED_UNTESTED,
                    testable=False,
                )
            )

        return assumptions

    def build_limitations(
        self,
        *,
        algorithm_descriptor: DiscoveryAlgorithmDescriptor,
        sample_size_warnings: list[str],
        config: DiscoveryConfig,
    ) -> list[str]:
        limitations = list(algorithm_descriptor.known_limitations)
        limitations.append(
            "Observational causal discovery identifies candidate Markov equivalence structures only; "
            "it does not establish causal validity without domain verification or interventional evidence."
        )
        if config.domain_knowledge.suspected_latent_confounders:
            limitations.append(
                f"Suspected latent confounders ({', '.join(config.domain_knowledge.suspected_latent_confounders)}) "
                "violate the causal sufficiency assumption of PC/GES."
            )
        limitations.extend(sample_size_warnings)
        return limitations

    def build_provenance(
        self,
        *,
        result_id: str,
        graph_id: str,
        dataset_metadata: DatasetMetadata,
        config: DiscoveryConfig,
        config_hash: str,
        library_versions: dict[str, str],
        assumptions: list[CausalAssumption],
        algorithm_notes: list[str],
    ) -> ProvenanceRecord:
        return ProvenanceRecord(
            source_id=f"{config.dataset_id}:{config.dataset_version}",
            config_hash=config_hash,
            assumptions_preserved=list(dataset_metadata.provenance.assumptions_preserved)
            + [a.assumption_id for a in assumptions],
            audit_notes=[
                f"Causal discovery run '{result_id}' produced candidate graph '{graph_id}' using '{config.algorithm.value}'.",
                "User-specified domain constraints are stored separately from algorithm-generated edges.",
                *algorithm_notes,
            ],
            extra_metadata={
                "result_id": result_id,
                "graph_id": graph_id,
                "schema_hash": dataset_metadata.schema_hash,
                "random_seed": config.random_seed,
                "library_versions": library_versions,
            },
        )
