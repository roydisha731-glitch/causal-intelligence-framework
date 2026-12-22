"""Stage 2: Auditable, Non-Destructive Preprocessing Engine.

Executes explicitly configured preprocessing steps on a deep copy of observed raw data:
- Duplicate handling
- Feature selection (with causal role protection for treatment, outcome, confounders)
- Missing-value handling (preserve, indicator flagging, row drop, explicit imputation with indicators)
- Numerical feature scaling (standard z-score, min-max, robust IQR)
- Categorical feature encoding (one-hot, explicit ordinal)

Never overwrites raw data; records exact parameters and step-by-step audit deltas.
"""

from __future__ import annotations

import hashlib
import json
import uuid
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from cif.core.exceptions import UnsupportedPreprocessingOperationError
from cif.core.logging import get_logger
from cif.preprocessing.interface import PreprocessingInterface
from cif.preprocessing.quality import DataQualityEngine
from cif.schemas.common import ImplementationStatus, MissingDataPolicy, ProvenanceRecord
from cif.schemas.dataset import DatasetMetadata, FeatureDataType, FeatureRole
from cif.schemas.ingestion import (
    DatasetRecordState,
    DuplicateStrategy,
    EncodingStrategy,
    MissingValueStrategy,
    PreprocessingConfig,
    PreprocessingResult,
    ScalingStrategy,
    TransformationStepAudit,
)

logger = get_logger("preprocessing")

PROTECTED_CAUSAL_ROLES = {
    FeatureRole.TREATMENT,
    FeatureRole.OUTCOME,
    FeatureRole.CONFOUNDER,
}


def compute_config_hash(config: PreprocessingConfig) -> str:
    """Return a deterministic SHA-256 hash of a PreprocessingConfig."""
    canonical = json.dumps(config.model_dump(mode="json"), sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


class PreprocessingEngine(PreprocessingInterface):
    """Concrete Phase 2 implementation of Stage 2: Data Quality and Preprocessing."""

    def __init__(self, processed_storage_dir: Path) -> None:
        self.processed_storage_dir = processed_storage_dir
        self.quality_engine = DataQualityEngine()

    @property
    def module_id(self) -> str:
        return "preprocessing"

    @property
    def display_name(self) -> str:
        return "Data Quality and Preprocessing"

    @property
    def stage_numbers(self) -> list[int]:
        return [2]

    @property
    def implementation_status(self) -> ImplementationStatus:
        return ImplementationStatus.IMPLEMENTED

    @property
    def planned_phase(self) -> str:
        return "Phase 2"

    def run_preprocessing(
        self,
        *,
        source_dataset_id: str,
        raw_df: pd.DataFrame,
        metadata: DatasetMetadata,
        config: PreprocessingConfig,
    ) -> tuple[PreprocessingResult, pd.DataFrame]:
        """Execute all configured preprocessing steps on a deep copy without mutating `raw_df`."""
        df = raw_df.copy(deep=True)
        rows_start, cols_start = int(len(df)), int(len(df.columns))
        steps_audit: list[TransformationStepAudit] = []
        run_warnings: list[str] = []

        feature_roles: dict[str, FeatureRole] = {f.name: f.role for f in metadata.features}
        feature_types: dict[str, FeatureDataType] = {f.name: f.data_type for f in metadata.features}
        protected_cols = {
            col for col, role in feature_roles.items() if role in PROTECTED_CAUSAL_ROLES
        }

        # Track how original causal columns map to output columns (e.g., if encoded)
        causal_role_tracking: dict[str, list[str]] = {
            "treatment": [c for c, r in feature_roles.items() if r == FeatureRole.TREATMENT],
            "outcome": [c for c, r in feature_roles.items() if r == FeatureRole.OUTCOME],
            "confounder": [c for c, r in feature_roles.items() if r == FeatureRole.CONFOUNDER],
        }

        # ------------------------------------------------------------------
        # Step 1: Duplicate Handling
        # ------------------------------------------------------------------
        df, dup_audit = self._step_duplicates(df, config)
        steps_audit.append(dup_audit)
        run_warnings.extend(dup_audit.warnings)

        # ------------------------------------------------------------------
        # Step 2: Feature Selection
        # ------------------------------------------------------------------
        df, fs_audit = self._step_feature_selection(df, config, protected_cols)
        steps_audit.append(fs_audit)
        run_warnings.extend(fs_audit.warnings)

        # ------------------------------------------------------------------
        # Step 3: Missing-Value Handling
        # ------------------------------------------------------------------
        df, mv_audit = self._step_missing_values(df, config)
        steps_audit.append(mv_audit)
        run_warnings.extend(mv_audit.warnings)

        # ------------------------------------------------------------------
        # Step 4: Numerical Feature Scaling
        # ------------------------------------------------------------------
        df, scale_audit = self._step_scaling(df, config, feature_roles, feature_types)
        steps_audit.append(scale_audit)
        run_warnings.extend(scale_audit.warnings)

        # ------------------------------------------------------------------
        # Step 5: Categorical Feature Encoding
        # ------------------------------------------------------------------
        df, enc_audit, encoded_mapping = self._step_encoding(df, config, feature_roles, feature_types)
        steps_audit.append(enc_audit)
        run_warnings.extend(enc_audit.warnings)

        # Refresh causal role mapping after any selection or encoding
        present_cols = set(df.columns)
        preserved_causal_roles: dict[str, list[str]] = {}
        for role_key, orig_cols in causal_role_tracking.items():
            mapped: list[str] = []
            for c in orig_cols:
                if c in encoded_mapping:
                    mapped.extend(encoded_mapping[c])
                elif c in present_cols:
                    mapped.append(c)
            preserved_causal_roles[role_key] = mapped

        # Persist transformed dataset separately — never overwrite raw data
        processed_id = f"proc-{source_dataset_id}-{uuid.uuid4().hex[:6]}"
        self.processed_storage_dir.mkdir(parents=True, exist_ok=True)
        out_path = self.processed_storage_dir / f"{processed_id}.csv"
        df.to_csv(out_path, index=False)

        config_hash = compute_config_hash(config)
        provenance = ProvenanceRecord(
            source_id=source_dataset_id,
            config_hash=config_hash,
            assumptions_preserved=list(metadata.provenance.assumptions_preserved),
            audit_notes=[
                f"Generated transformed dataset '{processed_id}' from observed raw dataset '{source_dataset_id}'.",
                f"Executed {len(steps_audit)} explicit preprocessing step(s); raw dataset preserved intact.",
            ],
            extra_metadata={
                "record_state": DatasetRecordState.TRANSFORMED_PROCESSED.value,
                "source_dataset_id": source_dataset_id,
                "processed_dataset_id": processed_id,
                "output_storage_path": str(out_path),
            },
        )

        logger.info(
            "Preprocessing run completed",
            extra={
                "module_id": self.module_id,
                "source_dataset_id": source_dataset_id,
                "processed_dataset_id": processed_id,
                "rows_before": rows_start,
                "rows_after": int(len(df)),
            },
        )

        result = PreprocessingResult(
            processed_dataset_id=processed_id,
            source_dataset_id=source_dataset_id,
            record_state=DatasetRecordState.TRANSFORMED_PROCESSED,
            raw_dataset_preserved=True,
            config=config,
            config_hash=config_hash,
            rows_before=rows_start,
            rows_after=int(len(df)),
            columns_before=cols_start,
            columns_after=int(len(df.columns)),
            output_columns=list(df.columns),
            preserved_causal_roles=preserved_causal_roles,
            steps_audit=steps_audit,
            output_storage_path=str(out_path),
            warnings=run_warnings,
            provenance=provenance,
        )
        return result, df

    @staticmethod
    def _validate_columns_exist(df: pd.DataFrame, columns: list[str], step_name: str) -> None:
        missing = [c for c in columns if c not in df.columns]
        if missing:
            raise UnsupportedPreprocessingOperationError(
                f"Step '{step_name}' references unknown column(s): {', '.join(missing)}.",
                details={"step": step_name, "unknown_columns": missing, "available_columns": list(df.columns)},
            )

    def _step_duplicates(
        self, df: pd.DataFrame, config: PreprocessingConfig
    ) -> tuple[pd.DataFrame, TransformationStepAudit]:
        rows_before, cols_before = int(len(df)), int(len(df.columns))
        cfg = config.duplicates
        if cfg.strategy == DuplicateStrategy.KEEP_ALL:
            return df, TransformationStepAudit(
                step_name="duplicates",
                operation=cfg.strategy.value,
                parameters={"subset": cfg.subset},
                affected_columns=cfg.subset or list(df.columns),
                rows_before=rows_before,
                rows_after=rows_before,
                columns_before=cols_before,
                columns_after=cols_before,
                cells_modified=0,
                summary="Kept all rows without deduplication.",
            )

        if cfg.subset is not None:
            self._validate_columns_exist(df, cfg.subset, "duplicates")

        df_out = df.drop_duplicates(subset=cfg.subset, keep="first").reset_index(drop=True)
        removed = rows_before - int(len(df_out))
        return df_out, TransformationStepAudit(
            step_name="duplicates",
            operation=cfg.strategy.value,
            parameters={"subset": cfg.subset, "keep": "first", "rows_removed": removed},
            affected_columns=cfg.subset or list(df.columns),
            rows_before=rows_before,
            rows_after=int(len(df_out)),
            columns_before=cols_before,
            columns_after=int(len(df_out.columns)),
            cells_modified=removed * cols_before,
            summary=f"Removed {removed} exact duplicate row(s) (retaining first occurrence).",
        )

    def _step_feature_selection(
        self,
        df: pd.DataFrame,
        config: PreprocessingConfig,
        protected_cols: set[str],
    ) -> tuple[pd.DataFrame, TransformationStepAudit]:
        rows_before, cols_before = int(len(df)), int(len(df.columns))
        cfg = config.feature_selection
        warnings: list[str] = []

        if cfg.include_columns is not None:
            self._validate_columns_exist(df, cfg.include_columns, "feature_selection.include_columns")
        if cfg.exclude_columns:
            self._validate_columns_exist(df, cfg.exclude_columns, "feature_selection.exclude_columns")

        selected = list(cfg.include_columns) if cfg.include_columns is not None else list(df.columns)
        excluded_set = set(cfg.exclude_columns)

        # Protect declared treatment, outcome, and confounder columns
        if cfg.preserve_causal_roles:
            dropped_protected = [
                c for c in protected_cols if c in df.columns and (c not in selected or c in excluded_set)
            ]
            if dropped_protected:
                raise UnsupportedPreprocessingOperationError(
                    "Causal role protection prevented dropping declared treatment/outcome/confounder "
                    f"column(s): {', '.join(sorted(dropped_protected))}. "
                    "Set preserve_causal_roles=false only if removal is scientifically justified.",
                    details={"protected_columns": sorted(dropped_protected)},
                )

        final_cols = [c for c in selected if c not in excluded_set]

        dropped_constants: list[str] = []
        if cfg.drop_constant_columns:
            kept: list[str] = []
            for c in final_cols:
                is_const = int(df[c].dropna().nunique()) <= 1
                if is_const:
                    if cfg.preserve_causal_roles and c in protected_cols:
                        warnings.append(
                            f"Constant column '{c}' has a protected causal role and was retained."
                        )
                        kept.append(c)
                    else:
                        dropped_constants.append(c)
                else:
                    kept.append(c)
            final_cols = kept

        if not final_cols:
            raise UnsupportedPreprocessingOperationError(
                "Feature selection would remove all columns from the dataset."
            )

        removed_cols = [c for c in df.columns if c not in final_cols]
        df_out = df[final_cols].copy()

        return df_out, TransformationStepAudit(
            step_name="feature_selection",
            operation="feature_selection",
            parameters={
                "include_columns": cfg.include_columns,
                "exclude_columns": cfg.exclude_columns,
                "drop_constant_columns": cfg.drop_constant_columns,
                "preserve_causal_roles": cfg.preserve_causal_roles,
                "dropped_columns": removed_cols,
                "dropped_constant_columns": dropped_constants,
            },
            affected_columns=removed_cols,
            rows_before=rows_before,
            rows_after=int(len(df_out)),
            columns_before=cols_before,
            columns_after=int(len(df_out.columns)),
            cells_modified=0,
            summary=(
                f"Retained {len(final_cols)} column(s); dropped {len(removed_cols)} column(s)."
                if removed_cols
                else "Retained all columns unchanged."
            ),
            warnings=warnings,
        )

    def _step_missing_values(
        self, df: pd.DataFrame, config: PreprocessingConfig
    ) -> tuple[pd.DataFrame, TransformationStepAudit]:
        rows_before, cols_before = int(len(df)), int(len(df.columns))
        cfg = config.missing_values
        warnings: list[str] = []

        target_cols = list(cfg.columns) if cfg.columns is not None else list(df.columns)
        if cfg.columns is not None:
            self._validate_columns_exist(df, target_cols, "missing_values")

        strategy = cfg.strategy
        if strategy == MissingValueStrategy.PRESERVE_ONLY:
            observed_missing = int(df[target_cols].isna().sum().sum()) if target_cols else 0
            return df, TransformationStepAudit(
                step_name="missing_values",
                operation=strategy.value,
                parameters={"target_columns": target_cols, "observed_missing_cells": observed_missing},
                affected_columns=[],
                rows_before=rows_before,
                rows_after=rows_before,
                columns_before=cols_before,
                columns_after=cols_before,
                cells_modified=0,
                summary=f"Preserved all {observed_missing} missing cell(s) without modification.",
            )

        if strategy == MissingValueStrategy.FLAG_AND_PRESERVE:
            added_flags: list[str] = []
            for col in target_cols:
                if df[col].isna().any():
                    flag_col = f"{col}__is_missing"
                    df[flag_col] = df[col].isna().astype(int)
                    added_flags.append(flag_col)
            return df, TransformationStepAudit(
                step_name="missing_values",
                operation=strategy.value,
                parameters={"target_columns": target_cols, "indicator_columns_added": added_flags},
                affected_columns=added_flags,
                rows_before=rows_before,
                rows_after=int(len(df)),
                columns_before=cols_before,
                columns_after=int(len(df.columns)),
                cells_modified=0,
                summary=(
                    f"Added {len(added_flags)} explicit missingness indicator column(s) while preserving raw nulls."
                ),
            )

        if strategy == MissingValueStrategy.DROP_ROWS_WITH_MISSING:
            df_out = df.dropna(subset=target_cols).reset_index(drop=True)
            dropped = rows_before - int(len(df_out))
            if dropped > 0:
                warnings.append(
                    f"Complete-case row drop removed {dropped} row(s). Verify MCAR/selection bias assumptions before causal analysis."
                )
            return df_out, TransformationStepAudit(
                step_name="missing_values",
                operation=strategy.value,
                parameters={"target_columns": target_cols, "rows_dropped": dropped},
                affected_columns=target_cols,
                rows_before=rows_before,
                rows_after=int(len(df_out)),
                columns_before=cols_before,
                columns_after=int(len(df_out.columns)),
                cells_modified=0,
                summary=f"Dropped {dropped} row(s) containing missing values across {len(target_cols)} target column(s).",
                warnings=warnings,
            )

        # Explicit imputation strategies (never silent; optionally adds missing indicators)
        if strategy == MissingValueStrategy.CONSTANT_IMPUTE_EXPLICIT and cfg.fill_value is None:
            raise UnsupportedPreprocessingOperationError(
                "Strategy 'constant_impute_explicit' requires an explicit non-null 'fill_value'."
            )

        imputed_params: dict[str, Any] = {}
        indicator_cols: list[str] = []
        affected_cols: list[str] = []
        cells_modified = 0

        for col in target_cols:
            missing_mask = df[col].isna()
            n_missing = int(missing_mask.sum())
            if n_missing == 0:
                continue

            is_num = pd.api.types.is_numeric_dtype(df[col]) and not pd.api.types.is_bool_dtype(df[col])

            if strategy in (MissingValueStrategy.MEAN_IMPUTE_EXPLICIT, MissingValueStrategy.MEDIAN_IMPUTE_EXPLICIT):
                if not is_num:
                    if cfg.columns is not None:
                        raise UnsupportedPreprocessingOperationError(
                            f"Strategy '{strategy.value}' is not supported for non-numeric column '{col}'.",
                            details={"column": col, "dtype": str(df[col].dtype), "strategy": strategy.value},
                        )
                    warnings.append(
                        f"Skipped '{strategy.value}' on non-numeric column '{col}' ({n_missing} missing preserved)."
                    )
                    continue
                valid_vals = df[col].dropna()
                if len(valid_vals) == 0:
                    warnings.append(f"Column '{col}' is entirely missing; cannot compute {strategy.value}.")
                    continue
                fill_val = (
                    float(valid_vals.mean())
                    if strategy == MissingValueStrategy.MEAN_IMPUTE_EXPLICIT
                    else float(valid_vals.median())
                )
            elif strategy == MissingValueStrategy.MODE_IMPUTE_EXPLICIT:
                modes = df[col].dropna().mode()
                if len(modes) == 0:
                    warnings.append(f"Column '{col}' is entirely missing; cannot compute mode.")
                    continue
                raw_mode = modes.iloc[0]
                fill_val = raw_mode.item() if hasattr(raw_mode, "item") else raw_mode
            else:
                fill_val = cfg.fill_value

            if cfg.add_missing_indicators:
                flag_col = f"{col}__is_missing"
                df[flag_col] = missing_mask.astype(int)
                indicator_cols.append(flag_col)

            df[col] = df[col].fillna(fill_val)
            imputed_params[col] = {"fill_value": fill_val, "cells_imputed": n_missing}
            affected_cols.append(col)
            cells_modified += n_missing

        if cells_modified > 0:
            warnings.append(
                f"Explicitly imputed {cells_modified} cell(s) under '{strategy.value}'. "
                "Downstream causal analyses must account for imputation uncertainty."
            )

        return df, TransformationStepAudit(
            step_name="missing_values",
            operation=strategy.value,
            parameters={
                "add_missing_indicators": cfg.add_missing_indicators,
                "indicator_columns_added": indicator_cols,
                "column_imputations": imputed_params,
            },
            affected_columns=affected_cols,
            rows_before=rows_before,
            rows_after=int(len(df)),
            columns_before=cols_before,
            columns_after=int(len(df.columns)),
            cells_modified=cells_modified,
            summary=(
                f"Explicitly imputed {cells_modified} cell(s) across {len(affected_cols)} column(s) "
                f"using '{strategy.value}'."
            ),
            warnings=warnings,
        )

    def _step_scaling(
        self,
        df: pd.DataFrame,
        config: PreprocessingConfig,
        feature_roles: dict[str, FeatureRole],
        feature_types: dict[str, FeatureDataType],
    ) -> tuple[pd.DataFrame, TransformationStepAudit]:
        rows_before, cols_before = int(len(df)), int(len(df.columns))
        cfg = config.scaling
        warnings: list[str] = []

        if cfg.strategy == ScalingStrategy.NONE:
            return df, TransformationStepAudit(
                step_name="scaling",
                operation=cfg.strategy.value,
                parameters={},
                affected_columns=[],
                rows_before=rows_before,
                rows_after=rows_before,
                columns_before=cols_before,
                columns_after=cols_before,
                cells_modified=0,
                summary="No numerical scaling applied.",
            )

        if cfg.columns is not None:
            self._validate_columns_exist(df, cfg.columns, "scaling")
            target_cols = list(cfg.columns)
        else:
            # Automatically select continuous/count numeric columns, avoiding binary flags, missing indicators, treatment, and outcome by default
            target_cols = [
                col
                for col in df.columns
                if pd.api.types.is_numeric_dtype(df[col])
                and not pd.api.types.is_bool_dtype(df[col])
                and not col.endswith("__is_missing")
                and feature_types.get(col) not in (FeatureDataType.BINARY, FeatureDataType.IDENTIFIER)
                and feature_roles.get(col) not in (FeatureRole.TREATMENT, FeatureRole.OUTCOME, FeatureRole.IDENTIFIER)
            ]

        fitted_params: dict[str, Any] = {}
        affected_cols: list[str] = []
        cells_modified = 0

        for col in target_cols:
            if not (pd.api.types.is_numeric_dtype(df[col]) and not pd.api.types.is_bool_dtype(df[col])):
                raise UnsupportedPreprocessingOperationError(
                    f"Numerical scaling '{cfg.strategy.value}' cannot be applied to non-numeric column '{col}'.",
                    details={"column": col, "dtype": str(df[col].dtype)},
                )
            non_null = df[col].dropna().astype(float)
            if len(non_null) == 0:
                warnings.append(f"Skipped scaling on empty/all-null column '{col}'.")
                continue

            if cfg.strategy == ScalingStrategy.STANDARD_ZSCORE:
                mean_val = float(non_null.mean())
                std_val = float(non_null.std(ddof=0))
                if std_val == 0.0:
                    warnings.append(f"Skipped z-score scaling on zero-variance column '{col}'.")
                    continue
                df[col] = (df[col].astype(float) - mean_val) / std_val
                fitted_params[col] = {"mean": round(mean_val, 6), "std": round(std_val, 6)}
            elif cfg.strategy == ScalingStrategy.MINMAX:
                min_val = float(non_null.min())
                max_val = float(non_null.max())
                span = max_val - min_val
                if span == 0.0:
                    warnings.append(f"Skipped min-max scaling on constant column '{col}'.")
                    continue
                df[col] = (df[col].astype(float) - min_val) / span
                fitted_params[col] = {"min": round(min_val, 6), "max": round(max_val, 6)}
            elif cfg.strategy == ScalingStrategy.ROBUST_IQR:
                med_val = float(non_null.median())
                q25 = float(non_null.quantile(0.25))
                q75 = float(non_null.quantile(0.75))
                iqr = q75 - q25
                if iqr == 0.0:
                    warnings.append(f"Skipped robust IQR scaling on zero-IQR column '{col}'.")
                    continue
                df[col] = (df[col].astype(float) - med_val) / iqr
                fitted_params[col] = {"median": round(med_val, 6), "q25": round(q25, 6), "q75": round(q75, 6), "iqr": round(iqr, 6)}

            affected_cols.append(col)
            cells_modified += int(len(non_null))

        return df, TransformationStepAudit(
            step_name="scaling",
            operation=cfg.strategy.value,
            parameters={"fitted_scalers": fitted_params},
            affected_columns=affected_cols,
            rows_before=rows_before,
            rows_after=int(len(df)),
            columns_before=cols_before,
            columns_after=int(len(df.columns)),
            cells_modified=cells_modified,
            summary=f"Scaled {len(affected_cols)} numeric column(s) using '{cfg.strategy.value}'.",
            warnings=warnings,
        )

    def _step_encoding(
        self,
        df: pd.DataFrame,
        config: PreprocessingConfig,
        feature_roles: dict[str, FeatureRole],
        feature_types: dict[str, FeatureDataType],
    ) -> tuple[pd.DataFrame, TransformationStepAudit, dict[str, list[str]]]:
        rows_before, cols_before = int(len(df)), int(len(df.columns))
        cfg = config.encoding
        warnings: list[str] = []
        encoded_mapping: dict[str, list[str]] = {}

        if cfg.strategy == EncodingStrategy.NONE:
            return (
                df,
                TransformationStepAudit(
                    step_name="encoding",
                    operation=cfg.strategy.value,
                    parameters={},
                    affected_columns=[],
                    rows_before=rows_before,
                    rows_after=rows_before,
                    columns_before=cols_before,
                    columns_after=cols_before,
                    cells_modified=0,
                    summary="No categorical encoding applied.",
                ),
                encoded_mapping,
            )

        if cfg.columns is not None:
            self._validate_columns_exist(df, cfg.columns, "encoding")
            target_cols = list(cfg.columns)
        else:
            target_cols = [
                col
                for col in df.columns
                if not (pd.api.types.is_numeric_dtype(df[col]) and not pd.api.types.is_bool_dtype(df[col]))
                and feature_types.get(col) not in (FeatureDataType.IDENTIFIER, FeatureDataType.DATETIME, FeatureDataType.TEXT)
                and feature_roles.get(col) != FeatureRole.IDENTIFIER
            ]

        encoding_params: dict[str, Any] = {}
        affected_cols: list[str] = []
        cells_modified = 0

        if cfg.strategy == EncodingStrategy.ONE_HOT:
            for col in target_cols:
                if pd.api.types.is_numeric_dtype(df[col]) and not pd.api.types.is_bool_dtype(df[col]) and cfg.columns is None:
                    continue
                categories = sorted(df[col].dropna().astype(str).unique().tolist())
                if len(categories) > 50:
                    raise UnsupportedPreprocessingOperationError(
                        f"One-hot encoding refused for high-cardinality column '{col}' ({len(categories)} categories > 50 limit).",
                        details={"column": col, "unique_categories": len(categories)},
                    )
                dummies = pd.get_dummies(
                    df[col].astype("object"),
                    prefix=col,
                    prefix_sep="__",
                    drop_first=cfg.drop_first,
                    dtype=int,
                )
                # Preserve missingness in dummy columns as NaN where source was null
                if df[col].isna().any():
                    null_mask = df[col].isna()
                    dummies = dummies.astype(float)
                    dummies.loc[null_mask, :] = np.nan

                insert_at = list(df.columns).index(col)
                df = pd.concat(
                    [df.iloc[:, :insert_at], dummies, df.iloc[:, insert_at + 1 :]],
                    axis=1,
                )
                new_cols = list(dummies.columns)
                encoded_mapping[col] = new_cols
                encoding_params[col] = {
                    "categories": categories,
                    "drop_first": cfg.drop_first,
                    "generated_columns": new_cols,
                }
                affected_cols.append(col)
                cells_modified += int(len(df)) * len(new_cols)

        elif cfg.strategy == EncodingStrategy.ORDINAL_EXPLICIT:
            for col in target_cols:
                categories = sorted(df[col].dropna().astype(str).unique().tolist())
                mapping = {cat: idx for idx, cat in enumerate(categories)}
                non_null_mask = df[col].notna()
                encoded_series = pd.Series(np.nan, index=df.index, dtype=float)
                encoded_series.loc[non_null_mask] = (
                    df.loc[non_null_mask, col].astype(str).map(mapping).astype(float)
                )
                df[col] = encoded_series
                encoded_mapping[col] = [col]
                encoding_params[col] = {"category_to_code": mapping}
                affected_cols.append(col)
                cells_modified += int(non_null_mask.sum())

        return (
            df,
            TransformationStepAudit(
                step_name="encoding",
                operation=cfg.strategy.value,
                parameters={"encodings": encoding_params},
                affected_columns=affected_cols,
                rows_before=rows_before,
                rows_after=int(len(df)),
                columns_before=cols_before,
                columns_after=int(len(df.columns)),
                cells_modified=cells_modified,
                summary=f"Encoded {len(affected_cols)} categorical column(s) using '{cfg.strategy.value}'.",
                warnings=warnings,
            ),
            encoded_mapping,
        )

    # Concrete implementations of PreprocessingInterface abstract methods
    def audit_data_quality(self, dataset: DatasetMetadata) -> dict[str, Any]:
        from cif.data_input.service import parse_tabular_bytes

        path = Path(dataset.source_uri)
        if not path.exists():
            raise UnsupportedPreprocessingOperationError(
                f"Cannot audit dataset '{dataset.dataset_id}': raw file '{dataset.source_uri}' not found."
            )
        ext = path.suffix.lower().lstrip(".")
        df = parse_tabular_bytes(path.read_bytes(), ext)
        report = self.quality_engine.assess(
            dataset_id=dataset.dataset_id,
            df=df,
            metadata=dataset,
        )
        return report.model_dump(mode="json")

    def apply_policy(
        self,
        dataset: DatasetMetadata,
        policy: MissingDataPolicy,
        feedback_adjustments: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        from cif.data_input.service import parse_tabular_bytes

        path = Path(dataset.source_uri)
        if not path.exists():
            raise UnsupportedPreprocessingOperationError(
                f"Cannot preprocess dataset '{dataset.dataset_id}': raw file '{dataset.source_uri}' not found."
            )
        ext = path.suffix.lower().lstrip(".")
        df = parse_tabular_bytes(path.read_bytes(), ext)
        mv_strategy = (
            MissingValueStrategy.DROP_ROWS_WITH_MISSING
            if policy == MissingDataPolicy.COMPLETE_CASE_EXPLICIT
            else MissingValueStrategy.FLAG_AND_PRESERVE
        )
        cfg = PreprocessingConfig(
            notes=f"Policy execution for {policy.value}. Feedback: {bool(feedback_adjustments)}",
        )
        cfg.missing_values.strategy = mv_strategy
        result, _ = self.run_preprocessing(
            source_dataset_id=dataset.dataset_id,
            raw_df=df,
            metadata=dataset,
            config=cfg,
        )
        return result.model_dump(mode="json")

    def execute(self, payload: dict[str, Any]) -> dict[str, Any]:
        raise UnsupportedPreprocessingOperationError(
            "Use POST /api/v1/datasets/{dataset_id}/preprocess with an explicit PreprocessingConfig."
        )
