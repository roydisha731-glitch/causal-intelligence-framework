"""Reproducible train/validation/test splitting and leak-free sklearn preprocessing pipelines (Task 4)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder, StandardScaler

from cif.core.exceptions import PredictiveTrainingError
from cif.schemas.predictive import (
    PipelineImputationMode,
    PipelinePreprocessingConfig,
    PipelineScalingMode,
    PredictiveTaskType,
    SplitConfig,
    SplitSummary,
)


@dataclass
class DatasetSplits:
    """Strictly separated train, optional validation, and test partitions."""

    X_train: pd.DataFrame
    y_train: pd.Series
    X_val: pd.DataFrame | None
    y_val: pd.Series | None
    X_test: pd.DataFrame
    y_test: pd.Series
    summary: SplitSummary


def split_dataset(
    df: pd.DataFrame,
    *,
    feature_columns: list[str],
    target_column: str,
    task_type: PredictiveTaskType,
    split_config: SplitConfig,
) -> DatasetSplits:
    """Perform reproducible train/validation/test split with optional classification stratification."""
    X = df[feature_columns].copy()
    y = df[target_column].copy()

    if task_type == PredictiveTaskType.CLASSIFICATION:
        y = y.astype(str)
    else:
        y = y.astype(float)

    use_stratify = task_type == PredictiveTaskType.CLASSIFICATION and split_config.stratify
    stratify_full = y if use_stratify else None

    try:
        X_train_val, X_test, y_train_val, y_test = train_test_split(
            X,
            y,
            test_size=split_config.test_size,
            random_state=split_config.random_seed,
            stratify=stratify_full,
        )
    except ValueError as exc:
        raise PredictiveTrainingError(
            f"Unable to split dataset with test_size={split_config.test_size}, stratify={use_stratify}: {exc}",
            details={"split_config": split_config.model_dump()},
        ) from exc

    X_val: pd.DataFrame | None = None
    y_val: pd.Series | None = None
    X_train = X_train_val
    y_train = y_train_val

    if split_config.validation_size > 0.0:
        # Express validation_size as fraction of remaining train_val pool
        relative_val_size = split_config.validation_size / (1.0 - split_config.test_size)
        stratify_tv = y_train_val if use_stratify else None
        try:
            X_train, X_val, y_train, y_val = train_test_split(
                X_train_val,
                y_train_val,
                test_size=relative_val_size,
                random_state=split_config.random_seed,
                stratify=stratify_tv,
            )
        except ValueError as exc:
            raise PredictiveTrainingError(
                f"Unable to create validation split (validation_size={split_config.validation_size}, "
                f"stratify={use_stratify}): {exc}",
                details={"split_config": split_config.model_dump()},
            ) from exc

    summary = SplitSummary(
        total_rows=int(len(df)),
        train_rows=int(len(X_train)),
        validation_rows=int(len(X_val)) if X_val is not None else 0,
        test_rows=int(len(X_test)),
        test_size_requested=split_config.test_size,
        validation_size_requested=split_config.validation_size,
        random_seed=split_config.random_seed,
        stratified=use_stratify,
    )

    return DatasetSplits(
        X_train=X_train,
        y_train=y_train,
        X_val=X_val,
        y_val=y_val,
        X_test=X_test,
        y_test=y_test,
        summary=summary,
    )


def build_sklearn_preprocessor(
    *,
    numeric_features: list[str],
    categorical_features: list[str],
    prep_config: PipelinePreprocessingConfig,
) -> ColumnTransformer:
    """Build an unfitted ColumnTransformer to be fitted strictly on training data inside Pipeline."""
    transformers: list[tuple[str, Any, list[str]]] = []

    if numeric_features:
        num_steps: list[tuple[str, Any]] = []
        if prep_config.numeric_imputation == PipelineImputationMode.MEAN:
            num_steps.append(("imputer", SimpleImputer(strategy="mean")))
        elif prep_config.numeric_imputation == PipelineImputationMode.MEDIAN:
            num_steps.append(("imputer", SimpleImputer(strategy="median")))

        if prep_config.numeric_scaling == PipelineScalingMode.STANDARD:
            num_steps.append(("scaler", StandardScaler()))
        elif prep_config.numeric_scaling == PipelineScalingMode.MINMAX:
            num_steps.append(("scaler", MinMaxScaler()))

        if num_steps:
            transformers.append(("numeric", Pipeline(steps=num_steps), numeric_features))
        else:
            transformers.append(("numeric", "passthrough", numeric_features))

    if categorical_features:
        cat_steps: list[tuple[str, Any]] = []
        if prep_config.categorical_imputation == PipelineImputationMode.MOST_FREQUENT:
            cat_steps.append(("imputer", SimpleImputer(strategy="most_frequent")))
        elif prep_config.categorical_imputation == PipelineImputationMode.CONSTANT_MISSING:
            cat_steps.append(
                ("imputer", SimpleImputer(strategy="constant", fill_value="__missing__"))
            )
        cat_steps.append(
            (
                "encoder",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
            )
        )
        transformers.append(("categorical", Pipeline(steps=cat_steps), categorical_features))

    return ColumnTransformer(transformers=transformers, remainder="drop")
