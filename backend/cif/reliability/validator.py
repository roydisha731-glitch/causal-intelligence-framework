"""Pre-Evaluation Input, Artifact, and Eligibility Validator for Stage 10."""

from __future__ import annotations

import pandas as pd

from cif.schemas.predictive import PredictiveTaskType, TrainedModelMetadata
from cif.schemas.reliability import (
    CalibrationMethodOption,
    ReliabilityEvaluationType,
    ReliabilityValidationReport,
)


class ReliabilityValidator:
    """Validates predictive models, evaluation datasets, calibration eligibility, and dataset pairs."""

    @staticmethod
    def validate_predictive_dataset(
        meta: TrainedModelMetadata,
        df: pd.DataFrame,
        *,
        evaluation_type: ReliabilityEvaluationType,
    ) -> ReliabilityValidationReport:
        errors: list[str] = []
        warnings: list[str] = []
        refusal: str | None = None

        if df.empty:
            refusal = "Evaluation dataset is empty; reliability cannot be evaluated."
            errors.append(refusal)
            return ReliabilityValidationReport(
                valid=False,
                eligible=False,
                refusal_reason=refusal,
                evaluation_type=evaluation_type,
                errors=errors,
                warnings=warnings,
            )

        missing_feats = [c for c in meta.feature_columns if c not in df.columns]
        if missing_feats:
            refusal = f"Dataset is missing required model feature column(s): {', '.join(missing_feats)}."
            errors.append(refusal)

        if meta.target_column not in df.columns:
            refusal = f"Dataset is missing required target column '{meta.target_column}' for reliability evaluation."
            errors.append(refusal)
        else:
            y = df[meta.target_column]
            null_count = int(y.isna().sum())
            if null_count > 0:
                refusal = (
                    f"Target column '{meta.target_column}' contains {null_count} missing value(s); "
                    "CIF refuses to silently drop or impute target labels."
                )
                errors.append(refusal)
            elif meta.task_type == PredictiveTaskType.CLASSIFICATION and meta.class_labels:
                observed_labels = {str(v) for v in y.unique()}
                known_labels = set(meta.class_labels)
                unseen = sorted(observed_labels - known_labels)
                if unseen:
                    refusal = (
                        f"Evaluation target contains unseen class label(s) not present during training: {', '.join(unseen)}."
                    )
                    errors.append(refusal)
            elif meta.task_type == PredictiveTaskType.REGRESSION:
                if not pd.api.types.is_numeric_dtype(y):
                    refusal = f"Regression target '{meta.target_column}' is non-numeric ({y.dtype})."
                    errors.append(refusal)

        if len(df) < 30:
            warnings.append(
                f"Small dataset (n={len(df)}); reliability and uncertainty metrics will have high finite-sample variance."
            )

        return ReliabilityValidationReport(
            valid=len(errors) == 0,
            eligible=len(errors) == 0,
            refusal_reason=refusal,
            evaluation_type=evaluation_type,
            errors=errors,
            warnings=warnings,
        )

    @staticmethod
    def validate_calibration_eligibility(
        meta: TrainedModelMetadata,
        calibration_method: CalibrationMethodOption,
    ) -> ReliabilityValidationReport:
        errors: list[str] = []
        warnings: list[str] = []
        refusal: str | None = None

        if meta.task_type != PredictiveTaskType.CLASSIFICATION:
            refusal = (
                f"Probability calibration applies to classification models only; model '{meta.model_id}' "
                f"is a '{meta.task_type.value}' model (use /predictive/evaluate for regression interval calibration)."
            )
            errors.append(refusal)
        elif not meta.supports_probabilities:
            refusal = f"Model '{meta.model_id}' ({meta.algorithm.value}) does not output predicted probabilities."
            errors.append(refusal)
        elif meta.class_labels and len(meta.class_labels) > 2 and calibration_method != CalibrationMethodOption.NONE_EVALUATE_ONLY:
            refusal = (
                f"Recalibration method '{calibration_method.value}' currently supports binary classification only "
                f"(model has {len(meta.class_labels)} classes). Use 'none_evaluate_only' for multiclass top-label diagnostics."
            )
            errors.append(refusal)

        if not errors and meta.split_summary.validation_rows == 0 and calibration_method != CalibrationMethodOption.NONE_EVALUATE_ONLY:
            warnings.append(
                "Model was trained with validation_size=0; recalibration will split the test partition internally "
                "or flag same-split leakage risk."
            )

        return ReliabilityValidationReport(
            valid=len(errors) == 0,
            eligible=len(errors) == 0,
            refusal_reason=refusal,
            evaluation_type=ReliabilityEvaluationType.PREDICTIVE_CALIBRATION,
            errors=errors,
            warnings=warnings,
        )

    @staticmethod
    def validate_distribution_shift_pair(
        ref_df: pd.DataFrame,
        eval_df: pd.DataFrame,
        *,
        feature_columns: list[str] | None = None,
        target_column: str | None = None,
    ) -> ReliabilityValidationReport:
        errors: list[str] = []
        warnings: list[str] = []
        refusal: str | None = None

        if ref_df.empty or eval_df.empty:
            refusal = "Both reference and evaluation datasets must be non-empty for distribution-shift evaluation."
            errors.append(refusal)
        else:
            if feature_columns:
                missing_ref = [c for c in feature_columns if c not in ref_df.columns]
                missing_eval = [c for c in feature_columns if c not in eval_df.columns]
                if missing_ref:
                    refusal = f"Reference dataset missing requested feature(s): {', '.join(missing_ref)}."
                    errors.append(refusal)
                if missing_eval:
                    refusal = f"Evaluation dataset missing requested feature(s): {', '.join(missing_eval)}."
                    errors.append(refusal)
            else:
                shared = sorted(set(ref_df.columns) & set(eval_df.columns))
                if not shared:
                    refusal = "Reference and evaluation datasets share ZERO common columns; shift cannot be computed."
                    errors.append(refusal)

            if target_column:
                if target_column not in ref_df.columns:
                    warnings.append(
                        f"Target '{target_column}' absent from reference dataset; label/prior shift and concept drift unavailable."
                    )
                if target_column not in eval_df.columns:
                    warnings.append(
                        f"Target '{target_column}' absent from evaluation dataset (unlabeled); concept drift CANNOT be established."
                    )
            else:
                warnings.append(
                    "No target_column supplied: evaluating covariate shift ONLY. An unlabeled dataset cannot establish concept drift."
                )

        return ReliabilityValidationReport(
            valid=len(errors) == 0,
            eligible=len(errors) == 0,
            refusal_reason=refusal,
            evaluation_type=ReliabilityEvaluationType.DISTRIBUTION_SHIFT,
            errors=errors,
            warnings=warnings,
        )
