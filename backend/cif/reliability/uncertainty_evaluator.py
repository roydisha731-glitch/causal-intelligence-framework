"""Predictive Uncertainty Evaluator separating Aleatoric and Epistemic Uncertainty (Stage 10, Section 6).

Supports:
- Seeded bootstrap resampling for finite-sample epistemic variability
- Tree-ensemble inter-tree disagreement for Random Forest estimators
- Held-out residual spread (regression) and Shannon predictive entropy (classification) for aleatoric noise
- Explicit 'unavailable' reporting whenever a component cannot be defensibly estimated
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.pipeline import Pipeline

from cif.predictive_engine.splitting import split_dataset
from cif.schemas.predictive import PredictiveAlgorithmId, PredictiveTaskType, TrainedModelMetadata
from cif.schemas.reliability import (
    ReliabilityFinding,
    ReliabilityGateStatus,
    ReliabilityThresholds,
)


class PredictiveUncertaintyEvaluator:
    """Quantifies predictive uncertainty with honest aleatoric/epistemic separation."""

    def evaluate(
        self,
        *,
        pipeline: Pipeline,
        meta: TrainedModelMetadata,
        df: pd.DataFrame,
        n_bootstrap: int,
        confidence_level: float,
        random_seed: int,
        thresholds: ReliabilityThresholds,
    ) -> tuple[dict[str, Any], list[ReliabilityFinding], list[str]]:
        warnings: list[str] = []
        splits = split_dataset(
            df,
            feature_columns=meta.feature_columns,
            target_column=meta.target_column,
            task_type=meta.task_type,
            split_config=meta.config.split,
        )
        X_train, y_train = splits.X_train, splits.y_train
        X_test, y_test = splits.X_test, splits.y_test
        n_train, n_test = len(X_train), len(X_test)
        rng = np.random.default_rng(random_seed)

        # Limited training support warning
        if n_train < 60:
            warnings.append(
                f"Limited training support (n_train={n_train} < 60); epistemic bootstrap uncertainty is elevated."
            )

        # 1. Seeded bootstrap resampling for epistemic estimator uncertainty
        boot_preds: list[np.ndarray] = []
        boot_failures = 0
        for _ in range(n_bootstrap):
            idx = rng.integers(0, n_train, size=n_train)
            Xb = X_train.iloc[idx]
            yb = y_train.iloc[idx]
            if meta.task_type == PredictiveTaskType.CLASSIFICATION and len(np.unique(yb)) < 2:
                boot_failures += 1
                continue
            try:
                cloned = clone(pipeline)
                cloned.fit(Xb, yb)
                if meta.task_type == PredictiveTaskType.CLASSIFICATION and hasattr(cloned, "predict_proba"):
                    probs = cloned.predict_proba(X_test)
                    score = probs[:, 1] if probs.shape[1] == 2 else np.max(probs, axis=1)
                    boot_preds.append(np.asarray(score, dtype=float))
                else:
                    boot_preds.append(np.asarray(cloned.predict(X_test), dtype=float))
            except Exception:
                boot_failures += 1

        epistemic_bootstrap_std: float | None = None
        mean_interval_width: float | None = None
        interval_lower_mean: float | None = None
        interval_upper_mean: float | None = None
        if len(boot_preds) >= 5:
            mat = np.vstack(boot_preds)  # shape (B, n_test)
            per_obs_std = np.std(mat, axis=0, ddof=1)
            epistemic_bootstrap_std = round(float(np.mean(per_obs_std)), 6)
            alpha = 1.0 - confidence_level
            lo_q = np.quantile(mat, alpha / 2.0, axis=0)
            hi_q = np.quantile(mat, 1.0 - alpha / 2.0, axis=0)
            mean_interval_width = round(float(np.mean(hi_q - lo_q)), 6)
            interval_lower_mean = round(float(np.mean(lo_q)), 6)
            interval_upper_mean = round(float(np.mean(hi_q)), 6)
        else:
            warnings.append(
                f"Bootstrap epistemic estimation had insufficient valid resamples ({len(boot_preds)}/{n_bootstrap}); marked unavailable."
            )

        # 2. Ensemble disagreement (only genuinely supported for Random Forest tree ensembles)
        ensemble_disagreement_std: float | None = None
        ensemble_available = False
        estimator = pipeline.steps[-1][1]
        preprocessor = pipeline.named_steps.get("preprocessor")
        if meta.algorithm in (
            PredictiveAlgorithmId.RANDOM_FOREST_CLASSIFIER,
            PredictiveAlgorithmId.RANDOM_FOREST_REGRESSOR,
        ) and hasattr(estimator, "estimators_"):
            try:
                X_trans = preprocessor.transform(X_test) if preprocessor is not None else X_test.to_numpy()
                tree_outs = []
                for tree in estimator.estimators_:
                    if meta.task_type == PredictiveTaskType.CLASSIFICATION and hasattr(tree, "predict_proba"):
                        tp = tree.predict_proba(X_trans)
                        tree_outs.append(tp[:, 1] if tp.shape[1] == 2 else np.max(tp, axis=1))
                    else:
                        tree_outs.append(tree.predict(X_trans))
                tmat = np.vstack(tree_outs)
                ensemble_disagreement_std = round(float(np.mean(np.std(tmat, axis=0, ddof=1))), 6)
                ensemble_available = True
            except Exception:
                ensemble_available = False

        # 3. Aleatoric uncertainty (residual std for regression; predictive Shannon entropy for classification)
        aleatoric_estimate: float | None = None
        aleatoric_method: str | None = None
        aleatoric_available = False
        if meta.task_type == PredictiveTaskType.REGRESSION:
            preds = np.asarray(pipeline.predict(X_test), dtype=float)
            res = np.asarray(y_test, dtype=float) - preds
            if len(res) > 1:
                aleatoric_estimate = round(float(np.std(res, ddof=1)), 6)
                aleatoric_method = "held_out_test_residual_std"
                aleatoric_available = True
        elif meta.supports_probabilities and hasattr(pipeline, "predict_proba"):
            probs = np.clip(pipeline.predict_proba(X_test), 1e-12, 1.0)
            ent = -np.sum(probs * np.log(probs), axis=1)
            max_ent = float(np.log(probs.shape[1])) if probs.shape[1] > 1 else 1.0
            aleatoric_estimate = round(float(np.mean(ent / max_ent)), 6)  # normalized entropy in [0, 1]
            aleatoric_method = "normalized_shannon_predictive_entropy"
            aleatoric_available = True
        else:
            warnings.append(
                "Aleatoric classification probability uncertainty is unavailable because model does not output probabilities."
            )

        # Gate finding
        if epistemic_bootstrap_std is None and not aleatoric_available:
            status = ReliabilityGateStatus.INSUFFICIENT_EVIDENCE
            severity = "warning"
            reason = "Neither epistemic bootstrap uncertainty nor aleatoric noise estimate could be computed."
        elif n_train < 60 or boot_failures > n_bootstrap * 0.2 or not aleatoric_available:
            status = ReliabilityGateStatus.RELIABLE_WITH_CAVEATS
            severity = "warning"
            reason = (
                f"Predictive uncertainty quantified with caveats (epistemic_bootstrap_std={epistemic_bootstrap_std}, "
                f"aleatoric={aleatoric_estimate}, n_train={n_train})."
            )
        else:
            status = ReliabilityGateStatus.RELIABLE_WITHIN_EVALUATED_SCOPE
            severity = "info"
            reason = (
                f"Reproducible predictive uncertainty quantified (seed={random_seed}, B={len(boot_preds)}, "
                f"epistemic_std={epistemic_bootstrap_std}, aleatoric={aleatoric_estimate})."
            )

        finding = ReliabilityFinding(
            dimension="predictive_uncertainty",
            status=status,
            evidence={
                "epistemic_bootstrap_std": epistemic_bootstrap_std,
                "ensemble_disagreement_std": ensemble_disagreement_std,
                "aleatoric_estimate": aleatoric_estimate,
                "valid_bootstrap_replicates": len(boot_preds),
                "n_train": n_train,
                "n_test": n_test,
                "random_seed": random_seed,
            },
            threshold_or_criterion="Reproducible seeded bootstrap (valid replicates >= 5) and adequate training support (n_train >= 60)",
            reason=reason,
            severity=severity,
            limitations=[
                "Bootstrap epistemic variance reflects finite-sample parameter variance within the chosen model family ONLY.",
                "Residual/entropy aleatoric estimates confound true irreducible noise with model misspecification.",
                "Not every model supports exact epistemic/aleatoric decomposition; unavailable methods are explicitly marked.",
            ],
        )

        payload = {
            "task_type": meta.task_type.value,
            "algorithm": meta.algorithm.value,
            "random_seed": random_seed,
            "confidence_level": confidence_level,
            "n_bootstrap_requested": n_bootstrap,
            "n_bootstrap_valid": len(boot_preds),
            "n_train": n_train,
            "n_test": n_test,
            "epistemic_uncertainty": {
                "available": epistemic_bootstrap_std is not None,
                "bootstrap_mean_std": epistemic_bootstrap_std,
                "bootstrap_interval_mean_lower": interval_lower_mean,
                "bootstrap_interval_mean_upper": interval_upper_mean,
                "bootstrap_interval_mean_width": mean_interval_width,
                "ensemble_disagreement_available": ensemble_available,
                "ensemble_disagreement_std": ensemble_disagreement_std,
                "method": "nonparametric_bootstrap_resampling" + (" + rf_tree_disagreement" if ensemble_available else ""),
            },
            "aleatoric_uncertainty": {
                "available": aleatoric_available,
                "estimate": aleatoric_estimate,
                "method": aleatoric_method or "unavailable",
                "note": (
                    "Irreducible outcome variability proxy (confounded with model misspecification if model is biased)."
                    if aleatoric_available
                    else "Unavailable for this estimator configuration."
                ),
            },
            "epistemic_vs_aleatoric_disclaimer": (
                "Epistemic (reducible estimation variance) and aleatoric (outcome variability) proxies are reported "
                "separately and MUST NOT be interpreted as causal uncertainty or out-of-distribution guarantees."
            ),
        }
        return payload, [finding], warnings
