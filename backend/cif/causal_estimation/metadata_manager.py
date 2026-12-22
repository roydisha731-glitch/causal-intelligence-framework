"""Stage 7 Estimation Metadata, Provenance & Scientific Integrity Manager."""

from __future__ import annotations

import hashlib
import importlib.metadata
import json

from cif.schemas.causal_estimation import (
    EstimationConfig,
    EstimationStatus,
    EstimatorDescriptor,
)
from cif.schemas.causal_identification import IdentificationResultRecord, StudyDesignType
from cif.schemas.common import AssumptionStatus, CausalAssumption


class EstimationMetadataManager:
    """Builds provenance hashes, library versions, assumptions, and epistemic disclaimers."""

    @staticmethod
    def get_library_versions() -> dict[str, str]:
        versions: dict[str, str] = {}
        for pkg in ("numpy", "pandas", "scipy", "statsmodels", "scikit-learn", "networkx"):
            try:
                versions[pkg] = importlib.metadata.version(pkg)
            except importlib.metadata.PackageNotFoundError:
                versions[pkg] = "not_installed"
        return versions

    @staticmethod
    def compute_config_hash(
        config: EstimationConfig,
        identification: IdentificationResultRecord,
        adjustment_set: list[str],
    ) -> str:
        payload = {
            "config": config.model_dump(mode="json"),
            "identification_id": identification.identification_id,
            "identification_config_hash": identification.config_hash,
            "adjustment_set": adjustment_set,
        }
        return hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()

    @staticmethod
    def build_assumptions(
        identification: IdentificationResultRecord,
        descriptor: EstimatorDescriptor,
    ) -> list[CausalAssumption]:
        assumptions = list(identification.identification_assumptions)
        for idx, text in enumerate(descriptor.statistical_assumptions):
            assumptions.append(
                CausalAssumption(
                    assumption_id=f"est-{descriptor.estimator_id.value}-{idx + 1}",
                    name=f"{descriptor.display_name} Assumption {idx + 1}",
                    description=text,
                    status=AssumptionStatus.DECLARED_UNTESTED,
                    testable=False,
                )
            )
        return assumptions

    @staticmethod
    def build_epistemic_disclaimer(
        identification: IdentificationResultRecord,
        descriptor: EstimatorDescriptor,
        status: EstimationStatus,
    ) -> str:
        if status != EstimationStatus.ESTIMATED_UNDER_ASSUMPTIONS:
            return (
                f"CIF refused to produce a causal estimate (status='{status.value}'). "
                "No fabricated causal effect has been returned."
            )

        if identification.study_design == StudyDesignType.EXPERIMENTAL_RCT:
            design_note = "Declared experimental/RCT study design (still subject to attrition, compliance, and model specification assumptions)."
        else:
            design_note = (
                "Observational/non-experimental dataset: this estimate is NOT experimentally established. "
                "A statistically significant estimate or narrow confidence interval does NOT prove causality "
                "or validate identification assumptions."
            )

        return (
            f"Estimated using '{descriptor.display_name}' conditioned on Stage 6 identification "
            f"'{identification.identification_id}' and candidate graph '{identification.graph_id}' "
            f"({identification.graph_structure_type.value}, not a proven SCM). {design_note}"
        )
