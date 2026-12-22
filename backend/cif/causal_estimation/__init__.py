"""Stage 7: Causal Effect Estimation module."""

from cif.causal_estimation.estimator_registry import (
    CausalEstimatorRunner,
    DoublyRobustAIPWEstimator,
    EstimatorRegistry,
    IPTWEstimator,
    LinearAdjustmentEstimator,
    OutcomeRegressionGComputationEstimator,
    PropensityScoreMatchingEstimator,
)
from cif.causal_estimation.interface import CausalEstimationInterface
from cif.causal_estimation.metadata_manager import EstimationMetadataManager
from cif.causal_estimation.placeholder import PlaceholderCausalEstimation
from cif.causal_estimation.result_manager import EstimationResultManager
from cif.causal_estimation.service import CausalEffectEstimationService
from cif.causal_estimation.uncertainty_service import UncertaintyAssessmentService
from cif.causal_estimation.validator import EstimationValidator

__all__ = [
    "CausalEffectEstimationService",
    "CausalEstimationInterface",
    "CausalEstimatorRunner",
    "DoublyRobustAIPWEstimator",
    "EstimationMetadataManager",
    "EstimationResultManager",
    "EstimationValidator",
    "EstimatorRegistry",
    "IPTWEstimator",
    "LinearAdjustmentEstimator",
    "OutcomeRegressionGComputationEstimator",
    "PlaceholderCausalEstimation",
    "PropensityScoreMatchingEstimator",
    "UncertaintyAssessmentService",
]
