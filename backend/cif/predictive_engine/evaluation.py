"""Split-separated model evaluation and uncertainty-readiness preparation (Tasks 6 & 8).

Never fabricates scores, clearly reports unavailable metrics, and separates
train, validation, and test performance cleanly.
"""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from typing import Any, Literal

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline

from cif.predictive_engine.splitting import DatasetSplits
from cif.schemas.predictive import (
    ClassificationSplitMetrics,
    ModelEvaluationReport,
    PredictiveAlgorithmId,
    PredictiveTaskConfig,
    PredictiveTaskType,
    RegressionPoint,
    RegressionSplitMetrics,
    UncertaintyReadinessSummary,
)


class UncertaintyHookInterface(ABC):
    """Extensible interface reserved for Stage 10 calibration & uncertainty quantification."""

    @abstractmethod
    def build_readiness_summary(
        self,
        *,
        supports_probabilities: bool,
        config: PredictiveTaskConfig,
        splits: DatasetSplits,
        validation_warnings: list[str],
    ) -> UncertaintyReadinessSummary:
        """Report current uncertainty capabilities and honest limitations."""


class Phase3UncertaintyReadinessHook(UncertaintyHookInterface):
    """Honest Phase 3 implementation disclosing that Stage 10 uncertainty/calibration is pending."""

    def build_readiness_summary(
        self,
        *,
        supports_probabilities: bool,
        config: PredictiveTaskConfig,
        splits: DatasetSplits,
        validation_warnings: list[str],
    ) -> UncertaintyReadinessSummary:
        dataset_limitations: list[str] = list(validation_warnings)
        if splits.summary.total_rows < 100:
            dataset_limitations.append(
                f"Small dataset size ({splits.summary.total_rows} rows) increases variance of evaluation metrics."
            )
        if splits.summary.validation_rows == 0:
            dataset_limitations.append(
                "Validation split disabled (validation_size=0); only train and test metrics are reported."
            )

        model_limitations = [
            "Associational predictor only: model performance does not establish causal validity or interventional reliability.",
            "Conformal prediction intervals and epistemic/aleatoric uncertainty decomposition are scheduled for Stage 10.",
        ]
        if supports_probabilities:
            model_limitations.append(
                "Predicted class probabilities are raw estimator outputs and have NOT been empirically calibrated."
            )
        else:
            model_limitations.append(
                "Selected regression estimator produces point predictions only; prediction intervals are unavailable in Phase 3."
            )

        return UncertaintyReadinessSummary(
            probabilities_supported=supports_probabilities,
            calibration_evaluated=False,
            uncertainty_estimation_implemented=False,
            evaluation_config={
                "split": splits.summary.model_dump(),
                "preprocessing_fitted_on": "train_split_only",
                "task_type": config.task_type.value,
                "algorithm": config.algorithm.value,
            },
            dataset_limitations=dataset_limitations,
            model_limitations=model_limitations,
        )


def _round_metric(val: float) -> float:
    return round(float(val), 6)


class ModelEvaluator:
    """Computes genuine train/validation/test metrics with explicit unavailable-metric explanations."""

    def __init__(self, uncertainty_hook: UncertaintyHookInterface | None = None) -> None:
        self.uncertainty_hook = uncertainty_hook or Phase3UncertaintyReadinessHook()

    def evaluate(
        self,
        *,
        model_id: str,
        model_version: str,
        pipeline: Pipeline,
        config: PredictiveTaskConfig,
        splits: DatasetSplits,
        supports_probabilities: bool,
        class_labels: list[str] | None,
        validation_warnings: list[str],
    ) -> ModelEvaluationReport:
        unavailable_metrics: dict[str, str] = {}
        classification_metrics: dict[str, ClassificationSplitMetrics] | None = None
        regression_metrics: dict[str, RegressionSplitMetrics] | None = None

        eval_pairs: list[tuple[Literal["train", "validation", "test"], pd.DataFrame, pd.Series]] = [
            ("train", splits.X_train, splits.y_train),
        ]
        if splits.X_val is not None and splits.y_val is not None:
            eval_pairs.append(("validation", splits.X_val, splits.y_val))
        eval_pairs.append(("test", splits.X_test, splits.y_test))

        if config.task_type == PredictiveTaskType.CLASSIFICATION:
            classification_metrics = {}
            labels = class_labels or sorted(splits.y_train.astype(str).unique().tolist())
            for split_name, X_split, y_split in eval_pairs:
                split_res = self._evaluate_classification_split(
                    split_name=split_name,
                    pipeline=pipeline,
                    X_split=X_split,
                    y_split=y_split,
                    labels=labels,
                    supports_probabilities=supports_probabilities,
                )
                classification_metrics[split_name] = split_res
                if split_res.roc_auc is None and split_res.roc_auc_unavailable_reason:
                    unavailable_metrics[f"{split_name}.roc_auc"] = (
                        split_res.roc_auc_unavailable_reason
                    )
        else:
            regression_metrics = {}
            for split_name, X_split, y_split in eval_pairs:
                split_res = self._evaluate_regression_split(
                    split_name=split_name,
                    pipeline=pipeline,
                    X_split=X_split,
                    y_split=y_split,
                )
                regression_metrics[split_name] = split_res
                if split_res.r2 is None and split_res.r2_unavailable_reason:
                    unavailable_metrics[f"{split_name}.r2"] = split_res.r2_unavailable_reason

        uncertainty_readiness = self.uncertainty_hook.build_readiness_summary(
            supports_probabilities=supports_probabilities,
            config=config,
            splits=splits,
            validation_warnings=validation_warnings,
        )

        return ModelEvaluationReport(
            model_id=model_id,
            model_version=model_version,
            task_type=config.task_type,
            algorithm=config.algorithm,
            classification_metrics=classification_metrics,
            regression_metrics=regression_metrics,
            unavailable_metrics=unavailable_metrics,
            uncertainty_readiness=uncertainty_readiness,
        )

    @staticmethod
    def _evaluate_classification_split(
        *,
        split_name: Literal["train", "validation", "test"],
        pipeline: Pipeline,
        X_split: pd.DataFrame,
        y_split: pd.Series,
        labels: list[str],
        supports_probabilities: bool,
    ) -> ClassificationSplitMetrics:
        y_true = y_split.astype(str).to_numpy()
        y_pred = pipeline.predict(X_split).astype(str)

        is_binary = len(labels) == 2
        avg_mode = "binary" if is_binary else "weighted"
        pos_label = labels[1] if is_binary else 1

        acc = _round_metric(accuracy_score(y_true, y_pred))
        prec = _round_metric(
            precision_score(
                y_true,
                y_pred,
                labels=labels,
                pos_label=pos_label,
                average=avg_mode,
                zero_division=0,
            )
        )
        rec = _round_metric(
            recall_score(
                y_true,
                y_pred,
                labels=labels,
                pos_label=pos_label,
                average=avg_mode,
                zero_division=0,
            )
        )
        f1 = _round_metric(
            f1_score(
                y_true,
                y_pred,
                labels=labels,
                pos_label=pos_label,
                average=avg_mode,
                zero_division=0,
            )
        )
        cm = confusion_matrix(y_true, y_pred, labels=labels).tolist()

        roc_auc: float | None = None
        roc_reason: str | None = None
        observed_classes = set(y_true.tolist())

        if not supports_probabilities or not hasattr(pipeline, "predict_proba"):
            roc_reason = "Estimator does not expose predict_proba scores."
        elif len(observed_classes) < 2:
            roc_reason = (
                f"Split '{split_name}' contains only {len(observed_classes)} observed class(es); "
                "ROC-AUC requires at least 2 classes present."
            )
        else:
            try:
                proba = pipeline.predict_proba(X_split)
                estimator_classes = [str(c) for c in pipeline.classes_]
                if is_binary and len(estimator_classes) == 2:
                    pos_idx = estimator_classes.index(labels[1])
                    y_bin = (y_true == labels[1]).astype(int)
                    score = float(roc_auc_score(y_bin, proba[:, pos_idx]))
                    if not math.isnan(score):
                        roc_auc = _round_metric(score)
                else:
                    if set(estimator_classes) == observed_classes:
                        score = float(
                            roc_auc_score(
                                y_true,
                                proba,
                                labels=estimator_classes,
                                multi_class="ovr",
                                average="weighted",
                            )
                        )
                        if not math.isnan(score):
                            roc_auc = _round_metric(score)
                    else:
                        roc_reason = (
                            f"Multiclass ROC-AUC unavailable on '{split_name}' split because not all "
                            "trained classes appear in this evaluation split."
                        )
            except Exception as exc:
                roc_reason = f"ROC-AUC unavailable on '{split_name}' split: {exc}"

        return ClassificationSplitMetrics(
            split_name=split_name,
            sample_count=int(len(y_true)),
            accuracy=acc,
            precision=prec,
            recall=rec,
            f1_score=f1,
            roc_auc=roc_auc,
            roc_auc_unavailable_reason=roc_reason,
            confusion_matrix=cm,
            class_labels=labels,
        )

    @staticmethod
    def _evaluate_regression_split(
        *,
        split_name: Literal["train", "validation", "test"],
        pipeline: Pipeline,
        X_split: pd.DataFrame,
        y_split: pd.Series,
    ) -> RegressionSplitMetrics:
        y_true = y_split.to_numpy(dtype=float)
        y_pred = np.asarray(pipeline.predict(X_split), dtype=float)

        mae = _round_metric(mean_absolute_error(y_true, y_pred))
        mse = _round_metric(mean_squared_error(y_true, y_pred))
        rmse = _round_metric(math.sqrt(mse))

        r2: float | None = None
        r2_reason: str | None = None
        if len(y_true) < 2:
            r2_reason = f"R-squared requires at least 2 samples in '{split_name}' split."
        elif float(np.var(y_true)) == 0.0:
            r2_reason = f"R-squared is undefined because '{split_name}' target values have zero variance."
        else:
            r2_val = float(r2_score(y_true, y_pred))
            if math.isnan(r2_val) or math.isinf(r2_val):
                r2_reason = f"R-squared evaluated to a non-finite value on '{split_name}' split."
            else:
                r2 = _round_metric(r2_val)

        # Cap serialized diagnostic points at 200 real observations for clean UI rendering
        max_points = min(len(y_true), 200)
        points = [
            RegressionPoint(
                actual=round(float(y_true[i]), 6),
                predicted=round(float(y_pred[i]), 6),
                residual=round(float(y_true[i] - y_pred[i]), 6),
            )
            for i in range(max_points)
        ]

        return RegressionSplitMetrics(
            split_name=split_name,
            sample_count=int(len(y_true)),
            mae=mae,
            mse=mse,
            rmse=rmse,
            r2=r2,
            r2_unavailable_reason=r2_reason,
            actual_vs_predicted=points,
        )
