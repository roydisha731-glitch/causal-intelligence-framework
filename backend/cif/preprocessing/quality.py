"""Stage 2: Read-Only Data Quality & Feature Profiling Engine.

Strictly non-mutating: inspects observed (or transformed) tabular data to surface
missing values, duplicate rows, constant columns, invalid/mixed data types, and
numerical/categorical descriptive profiles without altering or discarding records.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd

from cif.data_input.service import detect_feature_data_type
from cif.schemas.common import ProvenanceRecord
from cif.schemas.dataset import DatasetMetadata, FeatureDataType, FeatureRole
from cif.schemas.ingestion import (
    CategoricalFeatureProfile,
    CategoryFrequency,
    DataQualityReport,
    DatasetRecordState,
    FeatureQualityProfile,
    NumericFeatureProfile,
)


def _safe_float(val: Any) -> float | None:
    if val is None:
        return None
    try:
        f = float(val)
    except (TypeError, ValueError):
        return None
    if math.isnan(f) or math.isinf(f):
        return None
    return round(f, 6)


class DataQualityEngine:
    """Stateless, read-only data quality auditor and feature profiler."""

    def assess(
        self,
        *,
        dataset_id: str,
        df: pd.DataFrame,
        metadata: DatasetMetadata,
        version_id: str = "raw",
        record_state: DatasetRecordState = DatasetRecordState.OBSERVED_RAW,
    ) -> DataQualityReport:
        """Compute complete dataset quality report and per-feature profiles without mutating `df`."""
        row_count = int(len(df))
        col_count = int(len(df.columns))
        total_cells = row_count * col_count
        total_missing = int(df.isna().sum().sum()) if total_cells > 0 else 0
        overall_missing_rate = round(total_missing / total_cells, 6) if total_cells > 0 else 0.0

        # Exact duplicate row detection
        duplicate_row_count = int(df.duplicated(keep="first").sum()) if row_count > 0 else 0
        duplicate_row_rate = round(duplicate_row_count / row_count, 6) if row_count > 0 else 0.0

        role_lookup = {f.name: f.role for f in metadata.features}
        constant_columns: list[str] = []
        invalid_type_columns: dict[str, int] = {}
        feature_profiles: list[FeatureQualityProfile] = []
        quality_warnings: list[str] = []

        if duplicate_row_count > 0:
            quality_warnings.append(
                f"Detected {duplicate_row_count} exact duplicate row(s) ({duplicate_row_rate * 100:.2f}%). "
                "Duplicates are preserved in raw data until explicitly handled via preprocessing."
            )

        for col in df.columns:
            series = df[col]
            role = role_lookup.get(col, FeatureRole.UNASSIGNED)
            detected_type = detect_feature_data_type(series, col)

            missing_count = int(series.isna().sum())
            non_null = series.dropna()
            non_null_count = int(len(non_null))
            missing_rate = round(missing_count / row_count, 6) if row_count > 0 else 0.0
            unique_count = int(non_null.nunique(dropna=True))
            is_constant = unique_count <= 1

            col_warnings: list[str] = []
            if is_constant:
                constant_columns.append(col)
                col_warnings.append(
                    f"Column '{col}' has <= 1 distinct non-null value (constant)."
                )
            if missing_count > 0:
                col_warnings.append(
                    f"Contains {missing_count} missing value(s) ({missing_rate * 100:.2f}%)."
                )

            invalid_type_count = 0
            invalid_examples: list[str] = []
            numeric_stats: NumericFeatureProfile | None = None
            categorical_stats: CategoricalFeatureProfile | None = None

            is_native_numeric = pd.api.types.is_numeric_dtype(series) and not pd.api.types.is_bool_dtype(series)

            if is_native_numeric:
                arr = pd.to_numeric(non_null, errors="coerce")
                inf_mask = np.isinf(arr.to_numpy(dtype=float)) if len(arr) > 0 else np.array([], dtype=bool)
                if inf_mask.any():
                    invalid_type_count = int(inf_mask.sum())
                    invalid_examples = [str(v) for v in non_null[inf_mask].head(5).tolist()]
                    invalid_type_columns[col] = invalid_type_count
                    col_warnings.append(
                        f"Contains {invalid_type_count} non-finite (+/-inf) value(s)."
                    )
                finite_vals = arr[~inf_mask] if len(arr) > 0 else arr
                numeric_stats = self._build_numeric_profile(
                    finite_vals,
                    missing_count=missing_count,
                    missing_rate=missing_rate,
                )
                # Also attach categorical frequency breakdown for binary numeric columns (e.g. 0/1)
                if detected_type == FeatureDataType.BINARY:
                    categorical_stats = self._build_categorical_profile(
                        non_null,
                        missing_count=missing_count,
                        missing_rate=missing_rate,
                    )
            elif detected_type in (FeatureDataType.CONTINUOUS, FeatureDataType.COUNT):
                # String/object column whose majority of values are numeric -> detect malformed entries!
                as_str = non_null.astype(str).str.strip()
                coerced = pd.to_numeric(as_str, errors="coerce")
                invalid_mask = coerced.isna()
                invalid_type_count = int(invalid_mask.sum())
                if invalid_type_count > 0:
                    invalid_examples = [str(v) for v in as_str[invalid_mask].head(5).tolist()]
                    invalid_type_columns[col] = invalid_type_count
                    col_warnings.append(
                        f"Mixed/invalid data types: {invalid_type_count} non-numeric entry(ies) "
                        f"found in predominantly numeric column '{col}'."
                    )
                valid_nums = coerced.dropna()
                numeric_stats = self._build_numeric_profile(
                    valid_nums,
                    missing_count=missing_count,
                    missing_rate=missing_rate,
                )
            else:
                categorical_stats = self._build_categorical_profile(
                    non_null,
                    missing_count=missing_count,
                    missing_rate=missing_rate,
                )

            feature_profiles.append(
                FeatureQualityProfile(
                    name=col,
                    detected_data_type=detected_type,
                    role=role,
                    non_null_count=non_null_count,
                    missing_count=missing_count,
                    missing_rate=missing_rate,
                    unique_count=unique_count,
                    is_constant=is_constant,
                    invalid_type_count=invalid_type_count,
                    invalid_examples=invalid_examples,
                    numeric_stats=numeric_stats,
                    categorical_stats=categorical_stats,
                    warnings=col_warnings,
                )
            )

        if constant_columns:
            quality_warnings.append(
                f"Detected {len(constant_columns)} constant column(s): {', '.join(constant_columns)}."
            )
        if invalid_type_columns:
            summary = ", ".join(f"{k} ({v})" for k, v in invalid_type_columns.items())
            quality_warnings.append(
                f"Detected invalid/mixed data types in column(s): {summary}."
            )
        if total_missing > 0:
            quality_warnings.append(
                f"Dataset contains {total_missing} missing cell(s) ({overall_missing_rate * 100:.2f}%). "
                "CIF never silently imputes missing values."
            )

        provenance = ProvenanceRecord(
            source_id=f"quality_audit:{dataset_id}:{version_id}",
            config_hash=metadata.schema_hash,
            assumptions_preserved=list(metadata.provenance.assumptions_preserved),
            audit_notes=[
                f"Read-only data quality assessment completed on '{dataset_id}' (version='{version_id}').",
                "Zero rows or values were modified or discarded.",
            ],
            extra_metadata={"record_state": record_state.value},
        )

        return DataQualityReport(
            dataset_id=dataset_id,
            version_id=version_id,
            record_state=record_state,
            row_count=row_count,
            column_count=col_count,
            total_missing_cells=total_missing,
            overall_missing_rate=overall_missing_rate,
            duplicate_row_count=duplicate_row_count,
            duplicate_row_rate=duplicate_row_rate,
            constant_columns=constant_columns,
            invalid_type_columns=invalid_type_columns,
            feature_profiles=feature_profiles,
            quality_warnings=quality_warnings,
            raw_data_modified=False,
            provenance=provenance,
        )

    @staticmethod
    def _build_numeric_profile(
        numeric_series: pd.Series,
        *,
        missing_count: int,
        missing_rate: float,
    ) -> NumericFeatureProfile:
        count = int(len(numeric_series))
        if count == 0:
            return NumericFeatureProfile(
                count=0,
                missing_count=missing_count,
                missing_rate=missing_rate,
            )

        return NumericFeatureProfile(
            count=count,
            missing_count=missing_count,
            missing_rate=missing_rate,
            mean=_safe_float(numeric_series.mean()),
            std=_safe_float(numeric_series.std(ddof=1)) if count > 1 else 0.0,
            min=_safe_float(numeric_series.min()),
            q25=_safe_float(numeric_series.quantile(0.25)),
            median=_safe_float(numeric_series.median()),
            q75=_safe_float(numeric_series.quantile(0.75)),
            max=_safe_float(numeric_series.max()),
            zero_count=int((numeric_series == 0).sum()),
            negative_count=int((numeric_series < 0).sum()),
        )

    @staticmethod
    def _build_categorical_profile(
        non_null_series: pd.Series,
        *,
        missing_count: int,
        missing_rate: float,
    ) -> CategoricalFeatureProfile:
        count = int(len(non_null_series))
        unique_count = int(non_null_series.nunique(dropna=True))
        top_values: list[CategoryFrequency] = []
        if count > 0:
            vc = non_null_series.astype(str).value_counts().head(10)
            for val, freq in vc.items():
                freq_int = int(freq)
                top_values.append(
                    CategoryFrequency(
                        value=str(val),
                        count=freq_int,
                        share=round(freq_int / count, 6),
                    )
                )
        return CategoricalFeatureProfile(
            count=count,
            missing_count=missing_count,
            missing_rate=missing_rate,
            unique_count=unique_count,
            top_values=top_values,
        )
