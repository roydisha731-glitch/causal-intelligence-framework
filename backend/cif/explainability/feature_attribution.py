"""Model-Appropriate Predictive Feature Attribution Engine (Stage 9).

Strictly associational model-output attribution methods:
- Permutation Feature Importance (sklearn.inspection.permutation_importance)
- Linear / Logistic Model Coefficients (aggregated to raw input features)
- Tree Impurity Feature Importance (feature_importances_ aggregated to raw input features)
- Exact Interventional Linear SHAP: phi_j(x) = w_j * (x_j - E[X_j])
- Interventional Shapley Sampling (model-agnostic exact-efficiency permutation SHAP)
- Local Linear Prediction Decomposition: baseline + sum(w_j * x_j)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.pipeline import Pipeline

from cif.schemas.explainability import ExplainabilityMethodId, FeatureAttributionItem
from cif.schemas.predictive import PredictiveTaskType, TrainedModelMetadata


@dataclass
class AttributionOutput:
    """Raw structured output of a global or local predictive attribution computation."""

    attributions: list[FeatureAttributionItem]
    baseline_value: float | None = None
    predicted_value: float | None = None
    additivity_error: float | None = None
    reference_summary: dict[str, Any] = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)


class FeatureAttributionEngine:
    """Computes strictly associational feature attributions over Stage 3 sklearn pipelines."""

    @staticmethod
    def _extract_feature_mapping(
        pipeline: Pipeline, raw_features: list[str]
    ) -> list[tuple[str, str]]:
        """Map each transformed ColumnTransformer output column back to its original raw feature."""
        preprocessor = pipeline.named_steps.get("preprocessor")
        if preprocessor is None:
            return [(f, f) for f in raw_features]

        try:
            trans_names = list(preprocessor.get_feature_names_out())
        except Exception:
            return [(f, f) for f in raw_features]

        # Sort raw feature names longest-first so prefix matching maps one-hot columns unambiguously
        sorted_raw = sorted(raw_features, key=len, reverse=True)
        mapping: list[tuple[str, str]] = []
        for tname in trans_names:
            clean = tname.split("__", 1)[1] if "__" in tname else tname
            matched = clean
            for rf in sorted_raw:
                if clean == rf or clean.startswith(f"{rf}_"):
                    matched = rf
                    break
            mapping.append((tname, matched))
        return mapping

    @staticmethod
    def _predict_scalar(pipeline: Pipeline, X: pd.DataFrame, meta: TrainedModelMetadata) -> np.ndarray:
        """Evaluate scalar model output (regression prediction or positive-class probability)."""
        if meta.task_type == PredictiveTaskType.CLASSIFICATION and hasattr(pipeline, "predict_proba"):
            probs = pipeline.predict_proba(X)
            if probs.shape[1] == 2:
                return probs[:, 1].astype(float)
            # Multiclass: probability of top predicted class on row 0 or max-prob class
            return np.max(probs, axis=1).astype(float)
        return np.asarray(pipeline.predict(X), dtype=float)

    @staticmethod
    def _linear_weights_and_intercept(pipeline: Pipeline) -> tuple[np.ndarray, float, str]:
        estimator = pipeline.steps[-1][1]
        coef = np.asarray(estimator.coef_, dtype=float)
        intercept = np.asarray(estimator.intercept_, dtype=float)
        if coef.ndim == 2:
            if coef.shape[0] == 1:
                w = coef[0]
                b = float(intercept[0]) if intercept.ndim > 0 else float(intercept)
                unit_note = "log-odds (binary LogisticRegression linear predictor)"
            else:
                w = coef[0]
                b = float(intercept[0])
                unit_note = "class-0 linear predictor (multiclass LogisticRegression)"
        else:
            w = coef
            b = float(intercept) if intercept.ndim == 0 else float(intercept[0])
            unit_note = "raw regression target units"
        return w, b, unit_note

    @staticmethod
    def _rank_items(
        raw_map: dict[str, float],
        *,
        std_map: dict[str, float] | None = None,
        terms_map: dict[str, list[str]] | None = None,
        unsigned: bool = False,
    ) -> list[FeatureAttributionItem]:
        ordered = sorted(raw_map.items(), key=lambda kv: abs(kv[1]), reverse=True)
        items: list[FeatureAttributionItem] = []
        for idx, (feat, val) in enumerate(ordered, start=1):
            direction = "unsigned" if unsigned else ("positive" if val >= 0 else "negative")
            se = std_map.get(feat) if std_map else None
            items.append(
                FeatureAttributionItem(
                    feature=feat,
                    attribution_value=round(float(val), 6),
                    abs_attribution=round(abs(float(val)), 6),
                    std_error=round(float(se), 6) if se is not None else None,
                    rank=idx,
                    direction=direction,
                    transformed_terms=terms_map.get(feat, []) if terms_map else [],
                )
            )
        return items

    def compute_global(
        self,
        method: ExplainabilityMethodId,
        pipeline: Pipeline,
        meta: TrainedModelMetadata,
        df: pd.DataFrame,
        *,
        n_repeats: int = 10,
        max_background_samples: int = 150,
        random_seed: int = 42,
    ) -> AttributionOutput:
        features = list(meta.feature_columns)
        sub = df[features + [meta.target_column]].dropna(subset=[meta.target_column]).copy()
        if len(sub) > max_background_samples:
            sub = sub.sample(n=max_background_samples, random_state=random_seed).reset_index(drop=True)
        else:
            sub = sub.reset_index(drop=True)

        X = sub[features]
        y = sub[meta.target_column]
        if meta.task_type == PredictiveTaskType.CLASSIFICATION:
            y = y.astype(str)
        else:
            y = y.astype(float)

        ref_summary = {
            "reference_dataset_id": meta.dataset_id,
            "reference_sample_size": int(len(X)),
            "feature_count": len(features),
        }

        if method == ExplainabilityMethodId.PERMUTATION_IMPORTANCE:
            scoring = "accuracy" if meta.task_type == PredictiveTaskType.CLASSIFICATION else "r2"
            perm = permutation_importance(
                pipeline,
                X,
                y,
                scoring=scoring,
                n_repeats=n_repeats,
                random_state=random_seed,
            )
            raw_map = {f: float(perm.importances_mean[i]) for i, f in enumerate(features)}
            std_map = {f: float(perm.importances_std[i]) for i, f in enumerate(features)}
            return AttributionOutput(
                attributions=self._rank_items(raw_map, std_map=std_map),
                reference_summary={**ref_summary, "scoring_metric": scoring, "n_repeats": n_repeats},
                notes=[f"Permutation importance computed as mean drop in '{scoring}' across {n_repeats} repeats."],
            )

        if method == ExplainabilityMethodId.MODEL_COEFFICIENTS:
            w, b, unit_note = self._linear_weights_and_intercept(pipeline)
            mapping = self._extract_feature_mapping(pipeline, features)
            agg: dict[str, float] = {f: 0.0 for f in features}
            terms: dict[str, list[str]] = {f: [] for f in features}
            for coef_val, (tname, rf) in zip(w, mapping):
                agg[rf] = agg.get(rf, 0.0) + float(coef_val)
                terms.setdefault(rf, []).append(f"{tname}={coef_val:.4f}")
            return AttributionOutput(
                attributions=self._rank_items(agg, terms_map=terms),
                baseline_value=round(b, 6),
                reference_summary={**ref_summary, "coefficient_space": unit_note},
                notes=[f"Model coefficients extracted in preprocessed space ({unit_note})."],
            )

        if method == ExplainabilityMethodId.TREE_FEATURE_IMPORTANCE:
            estimator = pipeline.steps[-1][1]
            imps = np.asarray(estimator.feature_importances_, dtype=float)
            mapping = self._extract_feature_mapping(pipeline, features)
            agg = {f: 0.0 for f in features}
            terms = {f: [] for f in features}
            for imp_val, (tname, rf) in zip(imps, mapping):
                agg[rf] = agg.get(rf, 0.0) + float(imp_val)
                terms.setdefault(rf, []).append(f"{tname}={imp_val:.4f}")
            return AttributionOutput(
                attributions=self._rank_items(agg, terms_map=terms, unsigned=True),
                reference_summary=ref_summary,
                notes=["Tree split impurity feature_importances_ aggregated across transformed feature columns."],
            )

        if method == ExplainabilityMethodId.SHAP_LINEAR_EXACT:
            w, b, unit_note = self._linear_weights_and_intercept(pipeline)
            preprocessor = pipeline.named_steps["preprocessor"]
            Z = preprocessor.transform(X)
            if hasattr(Z, "toarray"):
                Z = Z.toarray()
            Z = np.asarray(Z, dtype=float)
            z_mean = np.mean(Z, axis=0)
            shap_mat = (Z - z_mean) * w  # Exact interventional linear SHAP matrix (N x P_trans)
            mapping = self._extract_feature_mapping(pipeline, features)

            # Aggregate transformed columns to raw features per row, then take mean(|phi|)
            per_feat_rows: dict[str, np.ndarray] = {f: np.zeros(len(Z), dtype=float) for f in features}
            for col_idx, (_, rf) in enumerate(mapping):
                per_feat_rows[rf] += shap_mat[:, col_idx]

            agg = {f: float(np.mean(np.abs(arr))) for f, arr in per_feat_rows.items()}
            std_map = {f: float(np.std(np.abs(arr), ddof=1)) if len(arr) > 1 else 0.0 for f, arr in per_feat_rows.items()}
            base_val = float(b + np.dot(w, z_mean))
            return AttributionOutput(
                attributions=self._rank_items(agg, std_map=std_map, unsigned=True),
                baseline_value=round(base_val, 6),
                reference_summary={**ref_summary, "shap_space": unit_note},
                notes=[
                    f"Global mean(|SHAP|) computed via exact closed-form interventional linear SHAP ({unit_note})."
                ],
            )

        if method == ExplainabilityMethodId.SHAP_INTERVENTIONAL_SAMPLING:
            # Estimate global mean(|SHAP|) across up to 25 sampled instances against background X
            sample_n = min(25, len(X))
            rng = np.random.default_rng(random_seed)
            sample_idx = rng.choice(len(X), size=sample_n, replace=False)
            per_feat_abs: dict[str, list[float]] = {f: [] for f in features}
            bg_preds = self._predict_scalar(pipeline, X, meta)
            base_val = float(np.mean(bg_preds))

            for i, ridx in enumerate(sample_idx):
                local_out = self._compute_sampling_shap_single(
                    pipeline, meta, X, X.iloc[ridx : ridx + 1], n_permutations=24, random_seed=random_seed + i
                )
                for item in local_out.attributions:
                    per_feat_abs[item.feature].append(abs(item.attribution_value))

            agg = {f: float(np.mean(vals)) for f, vals in per_feat_abs.items()}
            std_map = {f: float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0 for f, vals in per_feat_abs.items()}
            return AttributionOutput(
                attributions=self._rank_items(agg, std_map=std_map, unsigned=True),
                baseline_value=round(base_val, 6),
                reference_summary={**ref_summary, "explained_instances": sample_n, "permutations_per_instance": 24},
                notes=[
                    f"Global mean(|SHAP|) estimated via interventional Shapley sampling across {sample_n} reference instances."
                ],
            )

        raise ValueError(f"Unsupported global predictive attribution method '{method}'.")

    def _compute_sampling_shap_single(
        self,
        pipeline: Pipeline,
        meta: TrainedModelMetadata,
        X_bg: pd.DataFrame,
        x_row: pd.DataFrame,
        *,
        n_permutations: int,
        random_seed: int,
    ) -> AttributionOutput:
        """Model-agnostic interventional Shapley value sampling with exact efficiency normalization."""
        features = list(meta.feature_columns)
        n_feat = len(features)
        rng = np.random.default_rng(random_seed)
        bg_sample_size = min(40, len(X_bg))
        bg_indices = rng.choice(len(X_bg), size=bg_sample_size, replace=False)
        bg_sub = X_bg.iloc[bg_indices].reset_index(drop=True)

        base_pred = float(np.mean(self._predict_scalar(pipeline, bg_sub, meta)))
        target_pred = float(self._predict_scalar(pipeline, x_row, meta)[0])

        contrib_samples: dict[str, list[float]] = {f: [] for f in features}
        row_values = {f: x_row.iloc[0][f] for f in features}

        for _ in range(n_permutations):
            perm = list(rng.permutation(features))
            cur_df = bg_sub.copy()
            prev_val = base_pred
            for feat in perm:
                cur_df[feat] = row_values[feat]
                new_val = float(np.mean(self._predict_scalar(pipeline, cur_df, meta)))
                contrib_samples[feat].append(new_val - prev_val)
                prev_val = new_val

        raw_phi = {f: float(np.mean(vals)) for f, vals in contrib_samples.items()}
        std_phi = {
            f: float(np.std(vals, ddof=1) / np.sqrt(len(vals))) if len(vals) > 1 else 0.0
            for f, vals in contrib_samples.items()
        }

        # Exact efficiency check: in each full permutation sum(marginal) == f(x) - E[f(X_bg)] identically!
        add_err = abs((base_pred + sum(raw_phi.values())) - target_pred)
        return AttributionOutput(
            attributions=self._rank_items(raw_phi, std_map=std_phi),
            baseline_value=round(base_pred, 6),
            predicted_value=round(target_pred, 6),
            additivity_error=add_err,
            reference_summary={
                "reference_dataset_id": meta.dataset_id,
                "background_sample_size": bg_sample_size,
                "n_permutations": n_permutations,
                "feature_count": n_feat,
            },
            notes=[
                f"Model-agnostic interventional Shapley sampling ({n_permutations} permutations over {bg_sample_size} background rows)."
            ],
        )

    def compute_local(
        self,
        method: ExplainabilityMethodId,
        pipeline: Pipeline,
        meta: TrainedModelMetadata,
        df_bg: pd.DataFrame,
        record: dict[str, Any],
        *,
        max_background_samples: int = 100,
        n_shapley_permutations: int = 64,
        random_seed: int = 42,
    ) -> AttributionOutput:
        features = list(meta.feature_columns)
        bg = df_bg[features].copy()
        if len(bg) > max_background_samples:
            bg = bg.sample(n=max_background_samples, random_state=random_seed).reset_index(drop=True)
        else:
            bg = bg.reset_index(drop=True)

        x_row = pd.DataFrame([{f: record[f] for f in features}])

        if method == ExplainabilityMethodId.SHAP_INTERVENTIONAL_SAMPLING:
            return self._compute_sampling_shap_single(
                pipeline,
                meta,
                bg,
                x_row,
                n_permutations=n_shapley_permutations,
                random_seed=random_seed,
            )

        if method in (
            ExplainabilityMethodId.SHAP_LINEAR_EXACT,
            ExplainabilityMethodId.LOCAL_LINEAR_DECOMPOSITION,
        ):
            w, b, unit_note = self._linear_weights_and_intercept(pipeline)
            preprocessor = pipeline.named_steps["preprocessor"]
            Z_bg = preprocessor.transform(bg)
            z_x = preprocessor.transform(x_row)
            if hasattr(Z_bg, "toarray"):
                Z_bg = Z_bg.toarray()
            if hasattr(z_x, "toarray"):
                z_x = z_x.toarray()
            Z_bg = np.asarray(Z_bg, dtype=float)
            z_vec = np.asarray(z_x, dtype=float)[0]
            mapping = self._extract_feature_mapping(pipeline, features)

            if method == ExplainabilityMethodId.SHAP_LINEAR_EXACT:
                z_ref = np.mean(Z_bg, axis=0)
                contribs = w * (z_vec - z_ref)
                baseline = float(b + np.dot(w, z_ref))
                note = f"Exact closed-form interventional linear SHAP in {unit_note}."
            else:
                contribs = w * z_vec
                baseline = float(b)
                note = f"Exact additive linear prediction decomposition (intercept + w_j * z_j) in {unit_note}."

            pred_linear = float(b + np.dot(w, z_vec))
            agg: dict[str, float] = {f: 0.0 for f in features}
            terms: dict[str, list[str]] = {f: [] for f in features}
            for c_val, (tname, rf) in zip(contribs, mapping):
                agg[rf] = agg.get(rf, 0.0) + float(c_val)
                terms.setdefault(rf, []).append(f"{tname}={c_val:.4f}")

            add_err = abs((baseline + sum(agg.values())) - pred_linear)
            return AttributionOutput(
                attributions=self._rank_items(agg, terms_map=terms),
                baseline_value=round(baseline, 6),
                predicted_value=round(pred_linear, 6),
                additivity_error=add_err,
                reference_summary={
                    "reference_dataset_id": meta.dataset_id,
                    "background_sample_size": int(len(bg)),
                    "output_space": unit_note,
                },
                notes=[note],
            )

        raise ValueError(f"Unsupported local predictive attribution method '{method}'.")
