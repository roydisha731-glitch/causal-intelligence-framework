"""Extensible algorithm registry for Stage 3: Predictive Intelligence Engine."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable

from sklearn.ensemble import (
    GradientBoostingClassifier,
    GradientBoostingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

from cif.core.exceptions import PredictiveValidationError
from cif.schemas.predictive import (
    AlgorithmDescriptor,
    PredictiveAlgorithmId,
    PredictiveTaskType,
)


@dataclass(frozen=True)
class RegisteredAlgorithm:
    """Extensible registration record for a supervised predictive estimator."""

    algorithm_id: PredictiveAlgorithmId
    display_name: str
    task_type: PredictiveTaskType
    supports_probabilities: bool
    default_hyperparameters: dict[str, Any]
    allowed_hyperparameters: frozenset[str]
    accepts_random_state: bool
    description: str
    factory: Callable[..., Any]

    def to_descriptor(self) -> AlgorithmDescriptor:
        return AlgorithmDescriptor(
            algorithm_id=self.algorithm_id,
            display_name=self.display_name,
            task_type=self.task_type,
            supports_probabilities=self.supports_probabilities,
            default_hyperparameters=dict(self.default_hyperparameters),
            description=self.description,
        )


class PredictiveAlgorithmRegistry:
    """Extensible registry mapping algorithm IDs to typed scikit-learn estimator factories."""

    def __init__(self) -> None:
        self._algorithms: dict[PredictiveAlgorithmId, RegisteredAlgorithm] = {}

    def register(self, spec: RegisteredAlgorithm) -> None:
        self._algorithms[spec.algorithm_id] = spec

    def get(self, algorithm_id: PredictiveAlgorithmId) -> RegisteredAlgorithm:
        spec = self._algorithms.get(algorithm_id)
        if spec is None:
            raise PredictiveValidationError(
                f"Algorithm '{algorithm_id.value}' is not registered in the predictive engine."
            )
        return spec

    def list_algorithms(
        self, task_type: PredictiveTaskType | None = None
    ) -> list[AlgorithmDescriptor]:
        items = self._algorithms.values()
        if task_type is not None:
            items = [a for a in items if a.task_type == task_type]
        return [a.to_descriptor() for a in items]

    def build_estimator(
        self,
        algorithm_id: PredictiveAlgorithmId,
        *,
        hyperparameters: dict[str, Any],
        random_seed: int,
    ) -> Any:
        spec = self.get(algorithm_id)
        unknown = sorted(set(hyperparameters.keys()) - spec.allowed_hyperparameters)
        if unknown:
            raise PredictiveValidationError(
                f"Unsupported hyperparameter(s) for '{algorithm_id.value}': {', '.join(unknown)}.",
                details={
                    "algorithm": algorithm_id.value,
                    "unknown_hyperparameters": unknown,
                    "allowed_hyperparameters": sorted(spec.allowed_hyperparameters),
                },
            )
        params = dict(spec.default_hyperparameters)
        params.update(hyperparameters)
        if spec.accepts_random_state and "random_state" not in params:
            params["random_state"] = random_seed
        try:
            return spec.factory(**params)
        except Exception as exc:
            raise PredictiveValidationError(
                f"Invalid hyperparameters for '{algorithm_id.value}': {exc}",
                details={"algorithm": algorithm_id.value, "params": params},
            ) from exc


def create_default_algorithm_registry() -> PredictiveAlgorithmRegistry:
    """Register all 8 Phase 3 baseline classification and regression algorithms."""
    registry = PredictiveAlgorithmRegistry()

    # Classification baselines
    registry.register(
        RegisteredAlgorithm(
            algorithm_id=PredictiveAlgorithmId.LOGISTIC_REGRESSION,
            display_name="Logistic Regression",
            task_type=PredictiveTaskType.CLASSIFICATION,
            supports_probabilities=True,
            default_hyperparameters={"max_iter": 1000},
            allowed_hyperparameters=frozenset({"C", "alpha", "max_iter", "class_weight", "fit_intercept"}),
            accepts_random_state=True,
            description="Linear log-odds associational classifier with L2 regularization.",
            factory=LogisticRegression,
        )
    )
    registry.register(
        RegisteredAlgorithm(
            algorithm_id=PredictiveAlgorithmId.DECISION_TREE_CLASSIFIER,
            display_name="Decision Tree Classifier",
            task_type=PredictiveTaskType.CLASSIFICATION,
            supports_probabilities=True,
            default_hyperparameters={"max_depth": 6, "min_samples_split": 2, "min_samples_leaf": 1},
            allowed_hyperparameters=frozenset(
                {"max_depth", "min_samples_split", "min_samples_leaf", "criterion", "class_weight"}
            ),
            accepts_random_state=True,
            description="Non-linear recursive partitioning classifier for tabular associations.",
            factory=DecisionTreeClassifier,
        )
    )
    registry.register(
        RegisteredAlgorithm(
            algorithm_id=PredictiveAlgorithmId.RANDOM_FOREST_CLASSIFIER,
            display_name="Random Forest Classifier",
            task_type=PredictiveTaskType.CLASSIFICATION,
            supports_probabilities=True,
            default_hyperparameters={"n_estimators": 100, "max_depth": None, "min_samples_split": 2},
            allowed_hyperparameters=frozenset(
                {"n_estimators", "max_depth", "min_samples_split", "min_samples_leaf", "class_weight"}
            ),
            accepts_random_state=True,
            description="Bagged ensemble of decision trees reducing variance on tabular classification.",
            factory=RandomForestClassifier,
        )
    )
    registry.register(
        RegisteredAlgorithm(
            algorithm_id=PredictiveAlgorithmId.GRADIENT_BOOSTING_CLASSIFIER,
            display_name="Gradient Boosting Classifier",
            task_type=PredictiveTaskType.CLASSIFICATION,
            supports_probabilities=True,
            default_hyperparameters={"n_estimators": 100, "learning_rate": 0.1, "max_depth": 3},
            allowed_hyperparameters=frozenset(
                {"n_estimators", "learning_rate", "max_depth", "subsample", "min_samples_split"}
            ),
            accepts_random_state=True,
            description="Stage-wise additive boosted tree classifier for structured predictive risk modeling.",
            factory=GradientBoostingClassifier,
        )
    )

    # Regression baselines
    registry.register(
        RegisteredAlgorithm(
            algorithm_id=PredictiveAlgorithmId.LINEAR_REGRESSION,
            display_name="Linear Regression",
            task_type=PredictiveTaskType.REGRESSION,
            supports_probabilities=False,
            default_hyperparameters={"fit_intercept": True},
            allowed_hyperparameters=frozenset({"fit_intercept"}),
            accepts_random_state=False,
            description="Ordinary least squares associational regressor.",
            factory=LinearRegression,
        )
    )
    registry.register(
        RegisteredAlgorithm(
            algorithm_id=PredictiveAlgorithmId.DECISION_TREE_REGRESSOR,
            display_name="Decision Tree Regressor",
            task_type=PredictiveTaskType.REGRESSION,
            supports_probabilities=False,
            default_hyperparameters={"max_depth": 6, "min_samples_split": 2, "min_samples_leaf": 1},
            allowed_hyperparameters=frozenset(
                {"max_depth", "min_samples_split", "min_samples_leaf", "criterion"}
            ),
            accepts_random_state=True,
            description="Non-linear tree regressor partitioning continuous outcomes.",
            factory=DecisionTreeRegressor,
        )
    )
    registry.register(
        RegisteredAlgorithm(
            algorithm_id=PredictiveAlgorithmId.RANDOM_FOREST_REGRESSOR,
            display_name="Random Forest Regressor",
            task_type=PredictiveTaskType.REGRESSION,
            supports_probabilities=False,
            default_hyperparameters={"n_estimators": 100, "max_depth": None, "min_samples_split": 2},
            allowed_hyperparameters=frozenset(
                {"n_estimators", "max_depth", "min_samples_split", "min_samples_leaf"}
            ),
            accepts_random_state=True,
            description="Bagged tree ensemble for continuous associational forecasting.",
            factory=RandomForestRegressor,
        )
    )
    registry.register(
        RegisteredAlgorithm(
            algorithm_id=PredictiveAlgorithmId.GRADIENT_BOOSTING_REGRESSOR,
            display_name="Gradient Boosting Regressor",
            task_type=PredictiveTaskType.REGRESSION,
            supports_probabilities=False,
            default_hyperparameters={"n_estimators": 100, "learning_rate": 0.1, "max_depth": 3},
            allowed_hyperparameters=frozenset(
                {"n_estimators", "learning_rate", "max_depth", "subsample", "min_samples_split"}
            ),
            accepts_random_state=True,
            description="Boosted additive decision tree regressor for continuous outcomes.",
            factory=GradientBoostingRegressor,
        )
    )

    return registry
