"""Predictive Reliability Evaluator for Stage 3 Classification and Regression Models (Stage 10, Section 5)."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import mean_absolute_error, root_mean_squared_error
from sklearn.pipeline import Pipeline

from cif.predictive_engine.splitting import split_dataset
from cif.reliability.calibration import CalibrationEvaluator
from cif.schemas.predictive import PredictiveTaskType, TrainedModelMetadata
from cif.schemas.reliability import (
    CalibrationMethodOption,
    ReliabilityFinding,
    ReliabilityGateStatus,
    ReliabilityThresholds,
)


class PredictiveReliabilityEvaluator:
    """Evaluates predictive reliability for classification (calibration + discrimination) and regression (interval coverage + residuals)."""

    def __init__(self, calibration: CalibrationEvaluator | None = None) -> None:
        self._calibration = calibration or CalibrationEvaluator()

    def evaluate(
        self,
        *,
        pipeline: Pipeline,
        meta: TrainedModelMetadata,
        df: pd.DataFrame,
        is_external_eval_dataset: bool,
        n_bins: int,
        nominal_coverage: float,
        thresholds: ReliabilityThresholds,
    ) -> tuple[dict[str, Any], dict[str, Any] | None, list[ReliabilityFinding], list[str]]:
        warnings: list[str] = []
        findings: list[ReliabilityFinding] = []

        if is_external_eval_dataset:
            X_eval = df[meta.feature_columns]
            y_eval = df[meta.target_column]
            X_cal, y_cal = None, None
            eval_split_label = "external_evaluation_dataset"
        else:
            splits = split_dataset(
                df,
                feature_columns=meta.feature_columns,
                target_column=meta.target_column,
                task_type=meta.task_type,
                split_config=meta.config.split,
            )
            X_eval, y_eval = splits.X_test, splits.y_test
            X_cal, y_cal = splits.X_val, splits.y_val
            eval_split_label = "held_out_test_split"

        if meta.task_type == PredictiveTaskType.CLASSIFICATION:
            return self._evaluate_classification(
                pipeline=pipeline,
                meta=meta,
                X_eval=X_eval,
                y_eval=y_eval,
                X_cal=X_cal,
                y_cal=y_cal,
                eval_split_label=eval_split_label,
                n_bins=n_bins,
                thresholds=thresholds,
            )

        return self._evaluate_regression(
            pipeline=pipeline,
            meta=meta,
            X_eval=X_eval,
            y_eval=y_eval,
            X_cal=X_cal,
            y_cal=y_cal,
            eval_split_label=eval_split_label,
            nominal_coverage=nominal_coverage,
            thresholds=thresholds,
        )

    def _evaluate_classification(
        self,
        *,
        pipeline: Pipeline,
        meta: TrainedModelMetadata,
        X_eval: pd.DataFrame,
        y_eval: pd.Series,
        X_cal: pd.DataFrame | None,
        y_cal: pd.Series | None,
        eval_split_label: str,
        n_bins: int,
        thresholds: ReliabilityThresholds,
    ) -> tuple[dict[str, Any], dict[str, Any] | None, list[ReliabilityFinding], list[str]]:
        warnings: list[str] = []
        findings: list[ReliabilityFinding] = []
        y_pred = pipeline.predict(X_eval)
        acc = round(float(np.mean(np.asarray(y_pred) == np.asarray(y_eval))), 6)

        cal_payload: dict[str, Any] | None = None
        if meta.supports_probabilities and hasattr(pipeline, "predict_proba"):
            probs = pipeline.predict_proba(X_eval)
            classes = list(pipeline.classes_)
            if len(classes) == 2:
                pos_cls = classes[1]
                y_eval_bin = (np.asarray(y_eval) == pos_cls).astype(int)
                y_cal_bin = (np.asarray(y_cal) == pos_cls).astype(int) if y_cal is not None and len(y_cal) > 0 else None
                p_cal = pipeline.predict_proba(X_cal)[:, 1] if X_cal is not None and len(X_cal) > 0 else None
                cal_payload, cal_findings, cal_warnings = self._calibration.run_calibration(
                    y_cal_bin=y_cal_bin,
                    p_cal=p_cal,
                    y_eval_bin=y_eval_bin,
                    p_eval=probs[:, 1],
                    method=CalibrationMethodOption.NONE_EVALUATE_ONLY,
                    n_bins=n_bins,
                    thresholds=thresholds,
                )
                findings.extend(cal_findings)
                warnings.extend(cal_warnings)
            else:
                cls_to_idx = {c: i for i, c in enumerate(classes)}
                y_idx = np.array([cls_to_idx[v] for v in y_eval], dtype=int)
                mc = self._calibration.evaluate_multiclass_top_label(y_idx, probs, n_bins=n_bins)
                cal_payload = {"raw_calibration": mc, "recalibrated_calibration": None}
                ece = mc["ece"]
                status = (
                    ReliabilityGateStatus.INSUFFICIENT_EVIDENCE
                    if len(y_idx) < thresholds.min_calibration_samples
                    else ReliabilityGateStatus.UNRELIABLE
                    if ece > thresholds.max_ece_caveat
                    else ReliabilityGateStatus.RELIABLE_WITH_CAVEATS
                    if ece > thresholds.max_ece_reliable
                    else ReliabilityGateStatus.RELIABLE_WITHIN_EVALUATED_SCOPE
                )
                findings.append(
                    ReliabilityFinding(
                        dimension="predictive_calibration",
                        status=status,
                        evidence={"top_label_ece": ece, "brier_score": mc["brier_score"], "sample_size": len(y_idx)},
                        threshold_or_criterion=f"ECE <= {thresholds.max_ece_reliable} (reliable), <= {thresholds.max_ece_caveat} (caveat)",
                        reason=f"Multiclass top-label ECE={ece:.4f}, log_loss={mc['log_loss']:.4f}.",
                        severity="critical" if status == ReliabilityGateStatus.UNRELIABLE else ("warning" if status != ReliabilityGateStatus.RELIABLE_WITHIN_EVALUATED_SCOPE else "info"),
                        limitations=["Top-label multiclass ECE does not guarantee class-wise calibration."],
                    )
                )
        else:
            warnings.append("Model does not support predicted probabilities; calibration diagnostics unavailable.")
            findings.append(
                ReliabilityFinding(
                    dimension="predictive_calibration",
                    status=ReliabilityGateStatus.NOT_EVALUABLE,
                    evidence={"supports_probabilities": False},
                    threshold_or_criterion="Probabilistic outputs required for calibration evaluation",
                    reason="Classifier does not expose predict_proba; calibration cannot be assessed.",
                    severity="warning",
                )
            )

        pred_metrics = {
            "task_type": "classification",
            "evaluation_split": eval_split_label,
            "sample_size": int(len(y_eval)),
            "accuracy": acc,
            "class_labels": [str(c) for c in (meta.class_labels or [])],
            "brier_score": cal_payload["raw_calibration"]["brier_score"] if cal_payload else None,
            "log_loss": cal_payload["raw_calibration"]["log_loss"] if cal_payload else None,
            "ece": cal_payload["raw_calibration"]["ece"] if cal_payload else None,
            "mce": cal_payload["raw_calibration"]["mce"] if cal_payload else None,
            "roc_auc": cal_payload["raw_calibration"]["roc_auc"] if cal_payload else None,
            "causal_disclaimer": "Predictive accuracy and calibration are strictly associational and NEVER establish causality.",
        }
        return pred_metrics, cal_payload, findings, warnings

    def _evaluate_regression(
        self,
        *,
        pipeline: Pipeline,
        meta: TrainedModelMetadata,
        X_eval: pd.DataFrame,
        y_eval: pd.Series,
        X_cal: pd.DataFrame | None,
        y_cal: pd.Series | None,
        eval_split_label: str,
        nominal_coverage: float,
        thresholds: ReliabilityThresholds,
    ) -> tuple[dict[str, Any], dict[str, Any] | None, list[ReliabilityFinding], list[str]]:
        warnings: list[str] = []
        y_true = np.asarray(y_eval, dtype=float)
        y_pred = np.asarray(pipeline.predict(X_eval), dtype=float)
        residuals = y_true - y_pred
        abs_res = np.abs(residuals)
        n_eval = len(y_true)

        mae = round(float(mean_absolute_error(y_true, y_pred)), 6)
        rmse = round(float(root_mean_squared_error(y_true, y_pred)), 6)

        # Split-conformal prediction interval radius using held-out validation split when available
        alpha = 1.0 - nominal_coverage
        same_split_warning = False
        if X_cal is not None and y_cal is not None and len(y_cal) >= 15:
            cal_res = np.abs(np.asarray(y_cal, dtype=float) - np.asarray(pipeline.predict(X_cal), dtype=float))
            n_cal = len(cal_res)
            q_level = min(1.0, float(np.ceil((n_cal + 1) * (1.0 - alpha)) / n_cal))
            half_width = float(np.quantile(cal_res, q_level))
            interval_source = "split_conformal_validation_residuals"
        else:
            same_split_warning = True
            q_level = min(1.0, 1.0 - alpha)
            half_width = float(np.quantile(abs_res, q_level))
            interval_source = "same_split_empirical_residuals_warning"
            warnings.append(
                "No separate validation split was available for split-conformal calibration; "
                "interval radius was estimated on the evaluation split itself (in-sample optimistic coverage)."
            )

        lower = y_pred - half_width
        upper = y_pred + half_width
        covered = (y_true >= lower) & (y_true <= upper)
        empirical_coverage = round(float(np.mean(covered)), 6)
        coverage_gap = round(abs(empirical_coverage - nominal_coverage), 6)
        avg_width = round(float(2.0 * half_width), 6)

        # Residual distribution diagnostics
        res_skew = round(float(stats.skew(residuals)), 4) if n_eval >= 8 else None
        res_kurt = round(float(stats.kurtosis(residuals)), 4) if n_eval >= 8 else None
        # Simple heteroscedasticity check: Spearman corr between |y_pred| and |residuals|
        het_corr: float | None = None
        if n_eval >= 15 and float(np.std(y_pred)) > 1e-8 and float(np.std(abs_res)) > 1e-8:
            rho, _ = stats.spearmanr(y_pred, abs_res)
            if np.isfinite(rho):
                het_corr = round(float(rho), 4)
                if abs(het_corr) >= 0.35:
                    warnings.append(
                        f"Heteroscedastic residuals detected (Spearman |y_pred| vs |residual| r={het_corr}); "
                        "constant-width intervals may under-cover in high-variance regions."
                    )

        if n_eval < 20:
            status = ReliabilityGateStatus.INSUFFICIENT_EVIDENCE
            severity = "warning"
            reason = f"Small evaluation split (n={n_eval} < 20); interval coverage ({empirical_coverage:.3f}) is unstable."
        elif coverage_gap > thresholds.interval_coverage_tolerance * 2.0:
            status = ReliabilityGateStatus.UNRELIABLE
            severity = "critical"
            reason = (
                f"Prediction interval coverage ({empirical_coverage:.3f}) deviates severely from nominal "
                f"{nominal_coverage:.3f} (gap={coverage_gap:.3f} > {thresholds.interval_coverage_tolerance * 2.0:.3f})."
            )
        elif coverage_gap > thresholds.interval_coverage_tolerance or same_split_warning or len(warnings) > 0:
            status = ReliabilityGateStatus.RELIABLE_WITH_CAVEATS
            severity = "warning"
            reason = (
                f"Regression interval coverage={empirical_coverage:.3f} vs nominal={nominal_coverage:.3f} "
                f"(gap={coverage_gap:.3f}, avg_width={avg_width:.4f}) with caveats."
            )
        else:
            status = ReliabilityGateStatus.RELIABLE_WITHIN_EVALUATED_SCOPE
            severity = "info"
            reason = (
                f"Regression prediction intervals well-calibrated on evaluated split: empirical coverage="
                f"{empirical_coverage:.3f} vs nominal={nominal_coverage:.3f} (gap={coverage_gap:.3f} <= "
                f"{thresholds.interval_coverage_tolerance:.3f})."
            )

        finding = ReliabilityFinding(
            dimension="predictive_reliability",
            status=status,
            evidence={
                "mae": mae,
                "rmse": rmse,
                "nominal_coverage": nominal_coverage,
                "empirical_coverage": empirical_coverage,
                "coverage_gap": coverage_gap,
                "average_interval_width": avg_width,
                "sample_size": n_eval,
                "same_split_warning": same_split_warning,
            },
            threshold_or_criterion=(
                f"|empirical_coverage - nominal| <= {thresholds.interval_coverage_tolerance} (reliable), "
                f"<= {thresholds.interval_coverage_tolerance * 2.0} (caveat)"
            ),
            reason=reason,
            severity=severity,
            limitations=[
                "Marginal split-conformal coverage does not guarantee conditional coverage in sparse feature regions.",
                "Regression accuracy and interval calibration do NOT imply causal validity.",
            ],
        )

        pred_metrics = {
            "task_type": "regression",
            "evaluation_split": eval_split_label,
            "sample_size": n_eval,
            "mae": mae,
            "rmse": rmse,
            "nominal_coverage": nominal_coverage,
            "empirical_coverage": empirical_coverage,
            "coverage_gap": coverage_gap,
            "average_interval_width": avg_width,
            "interval_method": interval_source,
            "same_split_warning": same_split_warning,
            "residual_diagnostics": {
                "mean": round(float(np.mean(residuals)), 6),
                "std": round(float(np.std(residuals, ddof=1)), 6) if n_eval > 1 else 0.0,
                "p05": round(float(np.quantile(residuals, 0.05)), 6),
                "p50": round(float(np.quantile(residuals, 0.50)), 6),
                "p95": round(float(np.quantile(residuals, 0.95)), 6),
                "skewness": res_skew,
                "excess_kurtosis": res_kurt,
                "heteroscedasticity_spearman_r": het_corr,
            },
            "causal_disclaimer": "Regression metrics and interval calibration are strictly associational and NEVER establish causality.",
        }
        return pred_metrics, None, [finding], warnings
