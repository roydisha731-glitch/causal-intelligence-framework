"""Stage 6: Causal Identification module."""

from cif.causal_identification.adjustment_finder import AdjustmentSetFinder
from cif.causal_identification.algorithm_registry import IdentificationAlgorithmRegistry
from cif.causal_identification.interface import CausalIdentificationInterface
from cif.causal_identification.metadata_manager import IdentificationMetadataManager
from cif.causal_identification.placeholder import PlaceholderCausalIdentification
from cif.causal_identification.query_manager import CausalQueryManager
from cif.causal_identification.result_manager import IdentificationResultManager
from cif.causal_identification.service import CausalIdentificationService
from cif.causal_identification.validator import CausalIdentificationValidator

__all__ = [
    "AdjustmentSetFinder",
    "CausalIdentificationInterface",
    "CausalIdentificationService",
    "CausalIdentificationValidator",
    "CausalQueryManager",
    "IdentificationAlgorithmRegistry",
    "IdentificationMetadataManager",
    "IdentificationResultManager",
    "PlaceholderCausalIdentification",
]
