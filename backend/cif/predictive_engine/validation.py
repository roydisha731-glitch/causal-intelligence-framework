"""Pre-training dataset, target, feature, leakage, and compatibility validator (Task 3).

Strict scientific rule:
Never silently remove features or rows. All missing values, invalid targets,
unsupported feature types, constant features, and leakage risks are reported explicitly.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from cif.predictive_engine.registry import PredictiveAlgorithmRegistry
from cif.schemas.predictive import (
    PipelineImputationMode,
    PredictiveTaskConfig,
    PredictiveTaskType,
    PredictiveValidationReport,
)

_LEAKAGE_TOKENS = ("target", "label", "future", "post_", "after_", "_after", "actual_outcome")


def classify_feature_columns(
    df: pd.DataFrame, feature_columns: list[str]
) -> tuple[list[str], list[str], list[str]]:
    """Partition feature columns into (numeric, categorical, unsupported)."""
    numeric_cols: list[str] = []
    categorical_cols: list[str] = []
    unsupported_cols: list[str] = []

    for col in feature_columns:
        series = df[col]
        if series.dropna().empty:
            unsupported_cols.append(col)
            continue
        if pd.api.types.is_datetime64_any_dtype(series):
            unsupported_cols.append(col)
            continue
        # Detect unhashable nested objects (lists/dicts)
        sample = series.dropna().head(20)
        if any(isinstance(v, (dict, list, set, tuple)) for v in sample):
            unsupported_cols.append(col)
            continue
        if pd.api.types.is_bool_dtype(series):
            categorical_cols.append(col)
        elif pd.api.types.is_numeric_dtype(series):
            numeric_cols.append(col)
        else:
            categorical_cols.append(col)

    return numeric_cols, categorical_cols, unsupported_cols


class PredictiveDataValidator:
    """Validates datasets and predictive task configs without mutating or discarding data."""

    def __init__(self, algorithm_registry: PredictiveAlgorithmRegistry) -> None:
        self.algorithm_registry = algorithm_registry

    def validate(
        self,
        df: pd.DataFrame,
        config: PredictiveTaskConfig,
    ) -> PredictiveValidationReport:
        errors: list[str] = []
        warnings: list[str] = []
        missing_summary: dict[str, int] = {}
        constant_features: list[str] = []
        target_leakage_risks: list[str] = []
        unsupported_features: list[str] = []
        inferred_class_labels: list[str] | None = None

        row_count = int(len(df))
        if row_count == 0 or len(df.columns) == 0:
            errors.append("Dataset is empty (0 rows or 0 columns).")
            return PredictiveValidationReport(
                valid=False,
                dataset_id=config.dataset_id,
                dataset_version=config.dataset_version,
                task_type=config.task_type,
                target_column=config.target_column,
                feature_columns=list(config.feature_columns),
                row_count=row_count,
                errors=errors,
            )

        # 1. Verify algorithm matches task_type
        algo_spec = self.algorithm_registry.get(config.algorithm)
        if algo_spec.task_type != config.task_type:
            errors.append(
                f"Algorithm '{config.algorithm.value}' is registered for '{algo_spec.task_type.value}', "
                f"which is incompatible with selected task_type '{config.task_type.value}'."
            )

        # 2. Verify target & feature columns exist
        available_cols = set(df.columns)
        if config.target_column not in available_cols:
            errors.append(f"Target column '{config.target_column}' does not exist in dataset.")
        missing_feature_cols = [c for c in config.feature_columns if c not in available_cols]
        if missing_feature_cols:
            errors.append(
                f"Feature column(s) not found in dataset: {', '.join(missing_feature_cols)}."
            )

        if errors:
            return PredictiveValidationReport(
                valid=False,
                dataset_id=config.dataset_id,
                dataset_version=config.dataset_version,
                task_type=config.task_type,
                target_column=config.target_column,
                feature_columns=list(config.feature_columns),
                row_count=row_count,
                errors=errors,
            )

        # 3. Minimum sample size check for splitting
        if row_count < 10:
            errors.append(
                f"Dataset has only {row_count} row(s); at least 10 rows are required for reproducible train/test evaluation."
            )

        # 4. Target column validation (never silently drop missing/invalid targets)
        target_series = df[config.target_column]
        target_nulls = int(target_series.isna().sum())
        if target_nulls > 0:
            missing_summary[config.target_column] = target_nulls
            errors.append(
                f"Target column '{config.target_column}' contains {target_nulls} missing value(s). "
                "CIF never silently discards rows with missing targets; address missing targets explicitly in Stage 2."
            )

        if config.task_type == PredictiveTaskType.REGRESSION:
            if not (
                pd.api.types.is_numeric_dtype(target_series)
                and not pd.api.types.is_bool_dtype(target_series)
            ):
                errors.append(
                    f"Regression requires a numeric target column, but '{config.target_column}' has dtype '{target_series.dtype}'."
                )
            else:
                non_null_target = target_series.dropna().to_numpy(dtype=float)
                if len(non_null_target) > 0 and not np.isfinite(non_null_target).all():
                    errors.append(
                        f"Regression target '{config.target_column}' contains non-finite (+/-inf) values."
                    )
                if len(non_null_target) > 0 and float(np.std(non_null_target)) == 0.0:
                    errors.append(
                        f"Regression target '{config.target_column}' is constant (zero variance)."
                    )
        else:
            # Classification target compatibility
            non_null_target = target_series.dropna()
            unique_classes = sorted(non_null_target.astype(str).unique().tolist())
            inferred_class_labels = unique_classes
            if len(unique_classes) < 2:
                errors.append(
                    f"Classification requires at least 2 distinct classes, but '{config.target_column}' has {len(unique_classes)}."
                )
            elif (
                pd.api.types.is_float_dtype(target_series)
                and len(unique_classes) > 20
                and len(unique_classes) / max(len(non_null_target), 1) > 0.5
            ):
                errors.append(
                    f"Target '{config.target_column}' appears continuous ({len(unique_classes)} unique float values). "
                    "Select task_type='regression' or explicitly discretize the target."
                )
            elif len(unique_classes) > 50:
                errors.append(
                    f"Classification target '{config.target_column}' has {len(unique_classes)} classes (> 50 baseline limit)."
                )
            else:
                class_counts = non_null_target.astype(str).value_counts()
                min_count = int(class_counts.min())
                if min_count < 2:
                    if config.split.stratify:
                        errors.append(
                            f"Stratified classification split requires at least 2 samples per class; "
                            f"rarest class '{class_counts.idxmin()}' has only {min_count} sample(s)."
                        )
                    else:
                        warnings.append(
                            f"Class '{class_counts.idxmin()}' has only {min_count} sample(s); evaluation metrics may be unstable."
                        )

        # 5. Feature type, missingness, constant-feature, and leakage inspection
        numeric_cols, categorical_cols, unsupported_features = classify_feature_columns(
            df, config.feature_columns
        )
        for col in unsupported_features:
            errors.append(
                f"Feature '{col}' has an unsupported data type or is entirely missing (dtype='{df[col].dtype}')."
            )

        for col in config.feature_columns:
            series = df[col]
            n_missing = int(series.isna().sum())
            if n_missing > 0:
                missing_summary[col] = n_missing

            non_null = series.dropna()
            if int(non_null.nunique(dropna=True)) <= 1:
                constant_features.append(col)

            # Check numeric non-finite values
            if col in numeric_cols and len(non_null) > 0:
                arr = non_null.to_numpy(dtype=float)
                if not np.isfinite(arr).all():
                    errors.append(
                        f"Numeric feature '{col}' contains non-finite (+/-inf) values."
                    )

            # Target leakage heuristic checks (never silently removes features)
            col_lower = col.lower()
            target_lower = config.target_column.lower()
            if target_lower in col_lower or any(tok in col_lower for tok in _LEAKAGE_TOKENS):
                target_leakage_risks.append(
                    f"Feature '{col}' has a name suggestive of potential target/post-outcome leakage relative to '{config.target_column}'."
                )
            elif target_nulls == 0 and n_missing == 0 and len(non_null) >= 5:
                if col in numeric_cols and pd.api.types.is_numeric_dtype(target_series) and not pd.api.types.is_bool_dtype(target_series):
                    x_arr = series.to_numpy(dtype=float)
                    y_arr = target_series.to_numpy(dtype=float)
                    if np.std(x_arr) > 0 and np.std(y_arr) > 0:
                        corr = abs(float(np.corrcoef(x_arr, y_arr)[0, 1]))
                        if corr >= 0.995:
                            target_leakage_risks.append(
                                f"Feature '{col}' has near-perfect correlation (|r|={corr:.4f}) with target '{config.target_column}'. Inspect for target leakage."
                            )
                elif series.astype(str).equals(target_series.astype(str)):
                    target_leakage_risks.append(
                        f"Feature '{col}' is identical to target '{config.target_column}' (direct leakage)."
                    )

        if constant_features:
            warnings.append(
                f"Constant feature(s) detected (retained untouched): {', '.join(constant_features)}."
            )

        if target_leakage_risks:
            warnings.extend(target_leakage_risks)

        # 6. Explicit missingness compatibility check (no silent imputation!)
        numeric_missing = [c for c in numeric_cols if c in missing_summary]
        if numeric_missing and config.preprocessing.numeric_imputation == PipelineImputationMode.NONE:
            errors.append(
                f"Numeric feature(s) contain missing values ({', '.join(numeric_missing)}) while "
                "preprocessing.numeric_imputation is 'none'. Either preprocess missing values in Stage 2 "
                "or explicitly configure train-only numeric imputation ('mean' or 'median')."
            )

        cat_missing = [c for c in categorical_cols if c in missing_summary]
        if cat_missing and config.preprocessing.categorical_imputation == PipelineImputationMode.NONE:
            errors.append(
                f"Categorical feature(s) contain missing values ({', '.join(cat_missing)}) while "
                "preprocessing.categorical_imputation is 'none'. Either preprocess missing values in Stage 2 "
                "or explicitly configure train-only categorical imputation ('most_frequent' or 'constant_missing')."
            )

        return PredictiveValidationReport(
            valid=len(errors) == 0,
            dataset_id=config.dataset_id,
            dataset_version=config.dataset_version,
            task_type=config.task_type,
            target_column=config.target_column,
            feature_columns=list(config.feature_columns),
            row_count=row_count,
            errors=errors,
            warnings=warnings,
            missing_value_summary=missing_summary,
            constant_features=constant_features,
            target_leakage_risks=target_leakage_risks,
            unsupported_features=unsupported_features,
            inferred_class_labels=inferred_class_labels,
        )
