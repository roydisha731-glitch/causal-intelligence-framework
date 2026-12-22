"""Classification Probability Calibration & Reliability Diagram Engine (Stage 10, Section 5).

Supports:
- Brier score, Log loss, Expected Calibration Error (ECE), Maximum Calibration Error (MCE)
- Reliability diagram bins
- Logistic calibration slope & intercept (Cox calibration regression)
- ROC-AUC (when both classes are observed)
- Platt scaling & Isotonic regression recalibration strictly fitted on a held-out calibration split
  and evaluated on an independent test split (with explicit warning if same-split fallback is unavoidable)
"""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score

from cif.schemas.reliability import (
    CalibrationMethodOption,
    ReliabilityDiagramBin,
    ReliabilityFinding,
    ReliabilityGateStatus,
    ReliabilityThresholds,
)


class CalibrationEvaluator:
    """Evaluates classification calibration metrics and performs split-safe recalibration."""

    @staticmethod
    def compute_reliability_diagram(
        y_true_bin: np.ndarray,
        y_prob: np.ndarray,
        n_bins: int = 10,
    ) -> tuple[list[ReliabilityDiagramBin], float, float]:
        """Compute equal-width reliability diagram bins, ECE, and MCE."""
        y_prob_clip = np.clip(np.asarray(y_prob, dtype=float), 0.0, 1.0)
        y_true_arr = np.asarray(y_true_bin, dtype=float)
        n = len(y_true_arr)
        edges = np.linspace(0.0, 1.0, n_bins + 1)

        bins: list[ReliabilityDiagramBin] = []
        ece = 0.0
        mce = 0.0
        for i in range(n_bins):
            lo, hi = float(edges[i]), float(edges[i + 1])
            if i == n_bins - 1:
                mask = (y_prob_clip >= lo) & (y_prob_clip <= hi)
            else:
                mask = (y_prob_clip >= lo) & (y_prob_clip < hi)
            cnt = int(np.sum(mask))
            if cnt > 0:
                mean_p = float(np.mean(y_prob_clip[mask]))
                emp_rate = float(np.mean(y_true_arr[mask]))
                gap = abs(mean_p - emp_rate)
                ece += (cnt / n) * gap
                mce = max(mce, gap)
                bins.append(
                    ReliabilityDiagramBin(
                        bin_index=i,
                        bin_lower=round(lo, 4),
                        bin_upper=round(hi, 4),
                        count=cnt,
                        mean_predicted_probability=round(mean_p, 6),
                        empirical_positive_rate=round(emp_rate, 6),
                        abs_calibration_gap=round(gap, 6),
                    )
                )
            else:
                bins.append(
                    ReliabilityDiagramBin(
                        bin_index=i,
                        bin_lower=round(lo, 4),
                        bin_upper=round(hi, 4),
                        count=0,
                    )
                )
        return bins, round(float(ece), 6), round(float(mce), 6)

    @staticmethod
    def compute_calibration_slope_intercept(
        y_true_bin: np.ndarray,
        y_prob: np.ndarray,
    ) -> tuple[float | None, float | None, str | None]:
        """Fit logistic regression of y on logit(p) to estimate calibration slope (ideal=1) & intercept (ideal=0)."""
        if len(np.unique(y_true_bin)) < 2 or len(y_true_bin) < 20:
            return None, None, "Requires at least 20 samples with both classes present."
        p = np.clip(np.asarray(y_prob, dtype=float), 1e-6, 1.0 - 1e-6)
        logits = np.log(p / (1.0 - p)).reshape(-1, 1)
        if float(np.std(logits)) < 1e-8:
            return None, None, "Predicted probabilities are nearly constant; calibration slope is undefined."
        try:
            lr = LogisticRegression(alpha=1e-6, solver="lbfgs", max_iter=500)
            lr.fit(logits, y_true_bin.astype(int))
            return round(float(lr.coef_[0, 0]), 6), round(float(lr.intercept_[0]), 6), None
        except Exception as exc:  # pragma: no cover
            return None, None, f"Calibration slope fit failed: {exc}"

    def evaluate_binary_probabilities(
        self,
        y_true_bin: np.ndarray,
        y_prob: np.ndarray,
        *,
        n_bins: int = 10,
    ) -> dict[str, Any]:
        y_arr = np.asarray(y_true_bin, dtype=int)
        p_arr = np.clip(np.asarray(y_prob, dtype=float), 1e-6, 1.0 - 1e-6)
        n = len(y_arr)
        pos_rate = float(np.mean(y_arr))
        brier = round(float(brier_score_loss(y_arr, p_arr)), 6)
        ll = round(float(log_loss(y_arr, p_arr, labels=[0, 1])), 6)
        bins, ece, mce = self.compute_reliability_diagram(y_arr, p_arr, n_bins=n_bins)
        slope, intercept, slope_note = self.compute_calibration_slope_intercept(y_arr, p_arr)
        roc_auc: float | None = None
        roc_note: str | None = None
        if len(np.unique(y_arr)) == 2:
            roc_auc = round(float(roc_auc_score(y_arr, p_arr)), 6)
        else:
            roc_note = "ROC-AUC unavailable: only one class observed in evaluation split."

        return {
            "sample_size": n,
            "positive_class_rate": round(pos_rate, 6),
            "minority_class_count": int(min(np.sum(y_arr == 1), np.sum(y_arr == 0))),
            "brier_score": brier,
            "log_loss": ll,
            "ece": ece,
            "mce": mce,
            "n_bins": n_bins,
            "calibration_slope": slope,
            "calibration_intercept": intercept,
            "calibration_slope_note": slope_note,
            "roc_auc": roc_auc,
            "roc_auc_note": roc_note,
            "reliability_diagram": [b.model_dump(mode="json") for b in bins],
            "ece_caveat": (
                "ECE is sensitive to bin count and width and has finite-sample upward bias; "
                "always inspect Brier score, log loss, reliability diagram, and calibration slope jointly."
            ),
        }

    def evaluate_multiclass_top_label(
        self,
        y_true_idx: np.ndarray,
        probs: np.ndarray,
        *,
        n_bins: int = 10,
    ) -> dict[str, Any]:
        """Top-label confidence calibration + multiclass log loss and Brier score."""
        n, k = probs.shape
        probs_clip = np.clip(np.asarray(probs, dtype=float), 1e-6, 1.0 - 1e-6)
        probs_clip = probs_clip / probs_clip.sum(axis=1, keepdims=True)
        y_onehot = np.eye(k)[y_true_idx]
        brier = round(float(np.mean(np.sum((probs_clip - y_onehot) ** 2, axis=1))), 6)
        ll = round(float(log_loss(y_true_idx, probs_clip, labels=list(range(k)))), 6)

        pred_cls = np.argmax(probs_clip, axis=1)
        top_conf = np.max(probs_clip, axis=1)
        correct = (pred_cls == y_true_idx).astype(int)
        bins, ece, mce = self.compute_reliability_diagram(correct, top_conf, n_bins=n_bins)

        class_counts = {str(i): int(np.sum(y_true_idx == i)) for i in range(k)}
        return {
            "sample_size": n,
            "num_classes": k,
            "class_distribution": class_counts,
            "minority_class_count": int(min(class_counts.values())),
            "brier_score": brier,
            "log_loss": ll,
            "ece": ece,
            "mce": mce,
            "n_bins": n_bins,
            "calibration_slope": None,
            "calibration_intercept": None,
            "calibration_slope_note": "Logistic calibration slope reported for binary classification only.",
            "roc_auc": None,
            "roc_auc_note": "Binary ROC-AUC omitted for multiclass top-label calibration summary.",
            "reliability_diagram": [b.model_dump(mode="json") for b in bins],
            "ece_caveat": (
                "Top-label multiclass ECE evaluates maximum-class confidence only and is bin-dependent."
            ),
        }

    def run_calibration(
        self,
        *,
        y_cal_bin: np.ndarray | None,
        p_cal: np.ndarray | None,
        y_eval_bin: np.ndarray,
        p_eval: np.ndarray,
        method: CalibrationMethodOption,
        n_bins: int,
        thresholds: ReliabilityThresholds,
    ) -> tuple[dict[str, Any], list[ReliabilityFinding], list[str]]:
        """Evaluate raw calibration and optionally fit Platt or Isotonic recalibration on held-out calibration data."""
        warnings: list[str] = []
        raw_metrics = self.evaluate_binary_probabilities(y_eval_bin, p_eval, n_bins=n_bins)

        pos_rate = raw_metrics["positive_class_rate"]
        min_count = raw_metrics["minority_class_count"]
        n_eval = raw_metrics["sample_size"]
        if n_eval < thresholds.min_calibration_samples:
            warnings.append(
                f"Small calibration evaluation sample (n={n_eval} < {thresholds.min_calibration_samples}); "
                "ECE and reliability diagram bins are statistically unstable."
            )
        if pos_rate < 0.10 or pos_rate > 0.90 or min_count < 10:
            warnings.append(
                f"Imbalanced class distribution detected (positive_rate={pos_rate:.3f}, minority_count={min_count}); "
                "ECE can appear artificially small while rare-class calibration remains poor."
            )

        recalibrated_metrics: dict[str, Any] | None = None
        same_split_warning = False
        recal_details: dict[str, Any] = {"calibration_method": method.value, "recalibration_applied": False}

        if method != CalibrationMethodOption.NONE_EVALUATE_ONLY:
            # Prefer independent calibration split (validation); warn explicitly if forced to same split
            if y_cal_bin is not None and p_cal is not None and len(y_cal_bin) >= 15 and len(np.unique(y_cal_bin)) == 2:
                fit_y, fit_p = np.asarray(y_cal_bin, dtype=int), np.clip(np.asarray(p_cal, dtype=float), 1e-6, 1.0 - 1e-6)
                recal_details["calibration_fit_split"] = "validation_held_out"
                recal_details["calibration_fit_sample_size"] = int(len(fit_y))
            else:
                fit_y, fit_p = np.asarray(y_eval_bin, dtype=int), np.clip(np.asarray(p_eval, dtype=float), 1e-6, 1.0 - 1e-6)
                same_split_warning = True
                recal_details["calibration_fit_split"] = "same_as_evaluation_split_in_sample_warning"
                recal_details["calibration_fit_sample_size"] = int(len(fit_y))
                warnings.append(
                    "LEAKAGE WARNING: No separate validation split with both classes was available; "
                    "calibration was fitted and evaluated on the SAME observations (optimistic in-sample calibration)."
                )

            if len(np.unique(fit_y)) < 2:
                warnings.append("Recalibration skipped: calibration split contains only one class.")
            elif method == CalibrationMethodOption.PLATT_SCALING:
                fit_logits = np.log(fit_p / (1.0 - fit_p)).reshape(-1, 1)
                eval_p = np.clip(np.asarray(p_eval, dtype=float), 1e-6, 1.0 - 1e-6)
                eval_logits = np.log(eval_p / (1.0 - eval_p)).reshape(-1, 1)
                platt = LogisticRegression(alpha=1e-6, solver="lbfgs", max_iter=500)
                platt.fit(fit_logits, fit_y)
                cal_probs = platt.predict_proba(eval_logits)[:, 1]
                recalibrated_metrics = self.evaluate_binary_probabilities(y_eval_bin, cal_probs, n_bins=n_bins)
                recal_details.update(
                    {
                        "recalibration_applied": True,
                        "platt_slope": round(float(platt.coef_[0, 0]), 6),
                        "platt_intercept": round(float(platt.intercept_[0]), 6),
                    }
                )
            elif method == CalibrationMethodOption.ISOTONIC_REGRESSION:
                if len(fit_y) < 100:
                    warnings.append(
                        f"Isotonic regression fitted on small calibration split (n={len(fit_y)} < 100); "
                        "step-function overfitting risk is elevated."
                    )
                iso = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip")
                iso.fit(fit_p, fit_y)
                cal_probs = iso.predict(np.clip(np.asarray(p_eval, dtype=float), 0.0, 1.0))
                recalibrated_metrics = self.evaluate_binary_probabilities(y_eval_bin, cal_probs, n_bins=n_bins)
                recal_details["recalibration_applied"] = True

        active_ece = recalibrated_metrics["ece"] if recalibrated_metrics else raw_metrics["ece"]
        if n_eval < thresholds.min_calibration_samples:
            status = ReliabilityGateStatus.INSUFFICIENT_EVIDENCE
            severity = "warning"
            reason = (
                f"Evaluation sample size n={n_eval} is below minimum calibration threshold "
                f"({thresholds.min_calibration_samples}); ECE={active_ece:.4f} is unstable."
            )
        elif active_ece > thresholds.max_ece_caveat:
            status = ReliabilityGateStatus.UNRELIABLE
            severity = "critical"
            reason = (
                f"Severe probability miscalibration: ECE={active_ece:.4f} exceeds maximum caveat threshold "
                f"({thresholds.max_ece_caveat:.3f})."
            )
        elif active_ece > thresholds.max_ece_reliable or same_split_warning or len(warnings) > 0:
            status = ReliabilityGateStatus.RELIABLE_WITH_CAVEATS
            severity = "warning"
            reason = (
                f"Calibration evaluated with caveats (ECE={active_ece:.4f}, Brier={raw_metrics['brier_score']:.4f})."
            )
        else:
            status = ReliabilityGateStatus.RELIABLE_WITHIN_EVALUATED_SCOPE
            severity = "info"
            reason = (
                f"Probability calibration within threshold on evaluated split (ECE={active_ece:.4f} <= "
                f"{thresholds.max_ece_reliable:.3f}, Brier={raw_metrics['brier_score']:.4f})."
            )

        finding = ReliabilityFinding(
            dimension="predictive_calibration",
            status=status,
            evidence={
                "raw_ece": raw_metrics["ece"],
                "raw_brier": raw_metrics["brier_score"],
                "raw_log_loss": raw_metrics["log_loss"],
                "recalibrated_ece": recalibrated_metrics["ece"] if recalibrated_metrics else None,
                "sample_size": n_eval,
                "same_split_leakage_warning": same_split_warning,
            },
            threshold_or_criterion=(
                f"ECE <= {thresholds.max_ece_reliable} (reliable), <= {thresholds.max_ece_caveat} (caveat), "
                f"n >= {thresholds.min_calibration_samples}"
            ),
            reason=reason,
            severity=severity,
            limitations=[
                "Calibration is strictly associational and NEVER establishes causal validity.",
                "ECE depends on bin width/count and should be read alongside Brier score and reliability diagram.",
            ],
            recommended_additional_evidence=(
                ["Collect a larger independent calibration/validation sample before operational deployment."]
                if status != ReliabilityGateStatus.RELIABLE_WITHIN_EVALUATED_SCOPE
                else []
            ),
        )

        payload = {
            "raw_calibration": raw_metrics,
            "recalibrated_calibration": recalibrated_metrics,
            "recalibration_details": recal_details,
            "same_split_leakage_warning": same_split_warning,
            "causal_disclaimer": "Probability calibration reflects associational score alignment ONLY and never implies causal validity.",
        }
        return payload, [finding], warnings
