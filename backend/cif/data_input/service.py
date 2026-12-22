"""Stage 1: Functional Multi-Source Data Ingestion Service (CSV, Excel, JSON).

Responsibilities:
- File extension and size validation
- Immutable raw file persistence with SHA-256 provenance
- Column and data type detection without altering raw values
- Causal role declaration attachment (treatment, outcome, confounders)
- Domain adapter metadata validation (strictly decoupled from core logic)
- Paginated JSON-safe dataset preview
"""

from __future__ import annotations

import hashlib
import io
import json
import math
import re
import uuid
from pathlib import Path
from typing import Any

import pandas as pd

from cif.core.exceptions import (
    DataIngestionError,
    FileSizeLimitError,
    UnsupportedFileFormatError,
)
from cif.core.logging import get_logger
from cif.data_input.interface import DataInputInterface
from cif.domain_adapters.registry import DomainAdapterRegistry
from cif.schemas.common import (
    DomainType,
    ImplementationStatus,
    MissingDataPolicy,
    ProvenanceRecord,
)
from cif.schemas.dataset import (
    DatasetMetadata,
    FeatureDataType,
    FeatureMetadata,
    FeatureRole,
)
from cif.schemas.ingestion import (
    DatasetPreviewResponse,
    DatasetRecordState,
    DatasetUploadResponse,
)

logger = get_logger("data_input")

SUPPORTED_EXTENSIONS = [".csv", ".xlsx", ".json"]
_SAFE_NAME_RE = re.compile(r"[^A-Za-z0-9._-]+")


def _sanitize_filename(filename: str) -> str:
    base = Path(filename).name
    cleaned = _SAFE_NAME_RE.sub("_", base).strip("._")
    return cleaned or "dataset"


def _to_json_safe(value: Any) -> Any:
    """Convert pandas/numpy scalars safely to JSON primitives while preserving nulls."""
    if value is None:
        return None
    if isinstance(value, (pd.Timestamp,)):
        return None if pd.isna(value) else value.isoformat()
    if isinstance(value, float):
        if math.isnan(value) or math.isinf(value):
            return None
        return value
    try:
        if pd.isna(value):
            return None
    except (TypeError, ValueError):
        pass
    if hasattr(value, "item"):
        return _to_json_safe(value.item())
    return value


def detect_feature_data_type(series: pd.Series, column_name: str) -> FeatureDataType:
    """Infer typed FeatureDataType from observed column values without mutating raw data."""
    non_null = series.dropna()
    if len(non_null) == 0:
        return FeatureDataType.CATEGORICAL

    if pd.api.types.is_bool_dtype(series):
        return FeatureDataType.BINARY

    if pd.api.types.is_datetime64_any_dtype(series):
        return FeatureDataType.DATETIME

    unique_count = int(non_null.nunique(dropna=True))

    if pd.api.types.is_numeric_dtype(series):
        unique_vals = set(non_null.unique().tolist())
        if unique_count <= 2 and unique_vals.issubset({0, 1, 0.0, 1.0}):
            return FeatureDataType.BINARY
        if pd.api.types.is_integer_dtype(series):
            if (
                column_name.lower().endswith("_id") or column_name.lower() == "id"
            ) and unique_count == len(non_null) and len(non_null) >= 5:
                return FeatureDataType.IDENTIFIER
            if int(non_null.min()) >= 0:
                return FeatureDataType.COUNT
        return FeatureDataType.CONTINUOUS

    # Object / string inspection
    as_str = non_null.astype(str).str.strip()
    lower_unique = set(as_str.str.lower().unique().tolist())
    if unique_count <= 2 and lower_unique.issubset(
        {"0", "1", "true", "false", "yes", "no", "y", "n", "t", "f"}
    ):
        return FeatureDataType.BINARY

    # Check if majority of string values are numeric (indicates numeric column with invalid entries)
    coerced_num = pd.to_numeric(as_str, errors="coerce")
    numeric_ratio = float(coerced_num.notna().mean())
    if numeric_ratio >= 0.6 and len(non_null) >= 3:
        return FeatureDataType.CONTINUOUS

    if (
        (column_name.lower().endswith("_id") or column_name.lower() == "id")
        and unique_count == len(non_null)
        and len(non_null) >= 5
    ):
        return FeatureDataType.IDENTIFIER

    avg_len = float(as_str.str.len().mean())
    if avg_len > 60 and unique_count / max(len(non_null), 1) > 0.7:
        return FeatureDataType.TEXT

    return FeatureDataType.CATEGORICAL


def parse_tabular_bytes(content: bytes, file_format: str) -> pd.DataFrame:
    """Parse raw CSV, Excel (.xlsx), or JSON bytes into a DataFrame without altering missingness."""
    try:
        if file_format == "csv":
            df = pd.read_csv(io.BytesIO(content), keep_default_na=True)
        elif file_format == "xlsx":
            df = pd.read_excel(io.BytesIO(content), engine="openpyxl", keep_default_na=True)
        elif file_format == "json":
            decoded = json.loads(content.decode("utf-8"))
            if isinstance(decoded, list):
                df = pd.DataFrame(decoded)
            elif isinstance(decoded, dict):
                if "data" in decoded and isinstance(decoded["data"], list):
                    df = pd.DataFrame(decoded["data"])
                else:
                    df = pd.DataFrame(decoded)
            else:
                raise DataIngestionError(
                    "JSON dataset must be an array of row objects, a column-oriented object, or {'data': [...]}."
                )
        else:
            raise UnsupportedFileFormatError(f"*.{file_format}", SUPPORTED_EXTENSIONS)
    except CIFErrorWrapper:
        raise
    except (UnsupportedFileFormatError, DataIngestionError):
        raise
    except Exception as exc:
        raise DataIngestionError(
            f"Failed to parse {file_format.upper()} file: {exc}",
            details={"file_format": file_format, "error_type": exc.__class__.__name__},
        ) from exc

    if df.empty or len(df.columns) == 0:
        raise DataIngestionError(
            "Uploaded dataset contains zero rows or zero columns.",
            details={"rows": int(len(df)), "columns": int(len(df.columns))},
        )

    # Normalize column names to stripped strings and reject duplicate headers explicitly
    df.columns = [str(col).strip() for col in df.columns]
    if any(col == "" for col in df.columns):
        raise DataIngestionError("Dataset contains one or more empty column headers.")
    if len(set(df.columns)) != len(df.columns):
        raise DataIngestionError("Dataset contains duplicate column headers after parsing.")

    return df


class CIFErrorWrapper(Exception):
    """Internal sentinel (never raised externally)."""


class DataIngestionService(DataInputInterface):
    """Concrete Phase 2 implementation of Stage 1: Multi-Source Data Input."""

    def __init__(
        self,
        raw_storage_dir: Path,
        max_upload_size_bytes: int = 25 * 1024 * 1024,
        allowed_extensions: list[str] | None = None,
    ) -> None:
        self.raw_storage_dir = raw_storage_dir
        self.max_upload_size_bytes = max_upload_size_bytes
        self.allowed_extensions = [
            ext.lower() for ext in (allowed_extensions or SUPPORTED_EXTENSIONS)
        ]

    @property
    def module_id(self) -> str:
        return "data_input"

    @property
    def display_name(self) -> str:
        return "Multi-Source Data Input"

    @property
    def stage_numbers(self) -> list[int]:
        return [1]

    @property
    def implementation_status(self) -> ImplementationStatus:
        return ImplementationStatus.IMPLEMENTED

    @property
    def planned_phase(self) -> str:
        return "Phase 2"

    def validate_upload_file(self, filename: str, content: bytes) -> str:
        """Validate extension and byte length; return normalized file format ('csv'|'xlsx'|'json')."""
        ext = Path(filename).suffix.lower()
        if ext not in self.allowed_extensions:
            raise UnsupportedFileFormatError(filename, self.allowed_extensions)

        size_bytes = len(content)
        if size_bytes == 0:
            raise FileSizeLimitError(
                f"Uploaded file '{filename}' is empty (0 bytes).",
                size_bytes=0,
                max_size_bytes=self.max_upload_size_bytes,
            )
        if size_bytes > self.max_upload_size_bytes:
            raise FileSizeLimitError(
                f"Uploaded file '{filename}' ({size_bytes} bytes) exceeds maximum allowed size "
                f"of {self.max_upload_size_bytes} bytes.",
                size_bytes=size_bytes,
                max_size_bytes=self.max_upload_size_bytes,
            )
        return ext.lstrip(".")

    def ingest_uploaded_file(
        self,
        *,
        filename: str,
        content: bytes,
        domain_type: DomainType,
        domain_registry: DomainAdapterRegistry,
        dataset_name: str | None = None,
        description: str = "",
        missing_data_policy: MissingDataPolicy = MissingDataPolicy.FLAG_AND_PRESERVE,
        treatment_column: str | None = None,
        outcome_column: str | None = None,
        confounder_columns: list[str] | None = None,
        dataset_id: str | None = None,
    ) -> tuple[DatasetUploadResponse, pd.DataFrame]:
        """Validate, persist raw bytes immutably, parse DataFrame, extract metadata, and check domain rules."""
        file_format = self.validate_upload_file(filename, content)
        df = parse_tabular_bytes(content, file_format)

        resolved_id = (dataset_id or f"ds-{uuid.uuid4().hex[:8]}").strip()
        sha256_checksum = hashlib.sha256(content).hexdigest()

        # Persist untouched raw file immutably
        self.raw_storage_dir.mkdir(parents=True, exist_ok=True)
        safe_name = _sanitize_filename(filename)
        raw_path = self.raw_storage_dir / f"{resolved_id}_{safe_name}"
        raw_path.write_bytes(content)

        # Validate declared causal column roles exist in the uploaded table
        columns_set = set(df.columns)
        role_map: dict[str, FeatureRole] = {}
        confounders = [c.strip() for c in (confounder_columns or []) if c.strip()]

        if treatment_column and treatment_column.strip():
            t_col = treatment_column.strip()
            if t_col not in columns_set:
                raise DataIngestionError(
                    f"Declared treatment column '{t_col}' does not exist in uploaded dataset.",
                    details={"available_columns": list(df.columns)},
                )
            role_map[t_col] = FeatureRole.TREATMENT

        if outcome_column and outcome_column.strip():
            y_col = outcome_column.strip()
            if y_col not in columns_set:
                raise DataIngestionError(
                    f"Declared outcome column '{y_col}' does not exist in uploaded dataset.",
                    details={"available_columns": list(df.columns)},
                )
            if role_map.get(y_col) == FeatureRole.TREATMENT:
                raise DataIngestionError("Treatment and outcome columns must be distinct.")
            role_map[y_col] = FeatureRole.OUTCOME

        for conf in confounders:
            if conf not in columns_set:
                raise DataIngestionError(
                    f"Declared confounder column '{conf}' does not exist in uploaded dataset.",
                    details={"available_columns": list(df.columns)},
                )
            if conf in role_map:
                raise DataIngestionError(
                    f"Column '{conf}' cannot simultaneously be declared as confounder and {role_map[conf].value}."
                )
            role_map[conf] = FeatureRole.CONFOUNDER

        # Extract feature metadata without altering raw data
        total_rows = len(df)
        features: list[FeatureMetadata] = []
        schema_signature_parts: list[str] = []

        for col in df.columns:
            series = df[col]
            detected_type = detect_feature_data_type(series, col)
            missing_rate = round(float(series.isna().sum()) / max(total_rows, 1), 6)
            valid_range: tuple[float, float] | None = None
            allowed_categories: list[str] | None = None

            if pd.api.types.is_numeric_dtype(series) and not pd.api.types.is_bool_dtype(series):
                non_null_num = series.dropna()
                if len(non_null_num) > 0:
                    valid_range = (float(non_null_num.min()), float(non_null_num.max()))
            elif detected_type in (FeatureDataType.CATEGORICAL, FeatureDataType.BINARY):
                uniques = [str(v) for v in series.dropna().unique().tolist()]
                if len(uniques) <= 25:
                    allowed_categories = uniques

            features.append(
                FeatureMetadata(
                    name=col,
                    data_type=detected_type,
                    role=role_map.get(col, FeatureRole.UNASSIGNED),
                    missing_rate=missing_rate,
                    valid_range=valid_range,
                    allowed_categories=allowed_categories,
                )
            )
            schema_signature_parts.append(f"{col}:{detected_type.value}")

        schema_hash = hashlib.sha256("|".join(schema_signature_parts).encode("utf-8")).hexdigest()

        adapter = domain_registry.get(domain_type)
        domain_identification = adapter.get_domain_identification()

        provenance = ProvenanceRecord(
            source_id=f"upload:{safe_name}",
            config_hash=sha256_checksum,
            assumptions_preserved=[a.assumption_id for a in adapter.get_default_assumptions()],
            audit_notes=[
                f"Ingested {file_format.upper()} file '{safe_name}' ({len(content)} bytes) as observed raw data.",
                "Raw source file preserved immutably; zero silent transformations performed.",
            ],
            extra_metadata={
                "record_state": DatasetRecordState.OBSERVED_RAW.value,
                "sha256_checksum": sha256_checksum,
                "original_filename": safe_name,
                "file_format": file_format,
                "file_size_bytes": len(content),
            },
        )

        metadata = DatasetMetadata(
            dataset_id=resolved_id,
            name=(dataset_name or Path(safe_name).stem).strip(),
            version="1.0.0",
            description=description.strip()
            or f"Observed raw {file_format.upper()} dataset ingested via CIF Stage 1.",
            domain=domain_identification,
            source_uri=str(raw_path),
            record_count=total_rows,
            features=features,
            missing_data_policy=missing_data_policy,
            schema_hash=schema_hash,
            provenance=provenance,
            extra_attributes={
                "file_format": file_format,
                "original_filename": safe_name,
                "file_size_bytes": len(content),
                "sha256_checksum": sha256_checksum,
                "record_state": DatasetRecordState.OBSERVED_RAW.value,
            },
        )

        domain_issues = adapter.validate_dataset_metadata(metadata)
        if domain_issues:
            metadata.provenance.audit_notes.append(
                f"Domain adapter flagged {len(domain_issues)} governance warning(s)."
            )

        # Persist non-invasive metadata sidecar so dataset provenance survives backend restarts
        meta_path = self.raw_storage_dir / f"{resolved_id}.metadata.json"
        meta_path.write_text(
            json.dumps(metadata.model_dump(mode="json"), indent=2),
            encoding="utf-8",
        )

        logger.info(
            "Dataset uploaded and registered",
            extra={
                "module_id": self.module_id,
                "dataset_id": resolved_id,
                "rows": total_rows,
                "columns": len(df.columns),
            },
        )

        response = DatasetUploadResponse(
            dataset_id=resolved_id,
            metadata=metadata,
            file_format=file_format,  # type: ignore[arg-type]
            original_filename=safe_name,
            file_size_bytes=len(content),
            sha256_checksum=sha256_checksum,
            raw_storage_path=str(raw_path),
            record_state=DatasetRecordState.OBSERVED_RAW,
            domain_issues=domain_issues,
            provenance=provenance,
        )
        return response, df

    def hydrate_persisted_datasets(
        self,
        domain_registry: DomainAdapterRegistry,
        *,
        preferred_domains: dict[str, DomainType] | None = None,
    ) -> tuple[dict[str, DatasetMetadata], dict[str, pd.DataFrame]]:
        """Read-only hydration of persisted raw datasets from raw_storage_dir without modifying disk files."""
        datasets: dict[str, DatasetMetadata] = {}
        frames: dict[str, pd.DataFrame] = {}
        if not self.raw_storage_dir.exists():
            return datasets, frames

        candidates = sorted(
            (
                p
                for p in self.raw_storage_dir.iterdir()
                if p.is_file()
                and not p.name.startswith(".")
                and not p.name.endswith(".metadata.json")
                and p.suffix.lower() in self.allowed_extensions
                and "_" in p.name
            ),
            key=lambda p: (p.stat().st_mtime, p.name),
        )

        for raw_path in candidates:
            dataset_id, orig_name = raw_path.name.split("_", 1)
            if not dataset_id or dataset_id in datasets:
                continue
            try:
                content = raw_path.read_bytes()
                file_format = raw_path.suffix.lower().lstrip(".")
                df = parse_tabular_bytes(content, file_format)
                meta_path = self.raw_storage_dir / f"{dataset_id}.metadata.json"
                if meta_path.exists():
                    metadata = DatasetMetadata.model_validate(
                        json.loads(meta_path.read_text(encoding="utf-8"))
                    )
                else:
                    domain_type = (
                        preferred_domains.get(dataset_id, DomainType.HEALTHCARE)
                        if preferred_domains
                        else DomainType.HEALTHCARE
                    )
                    sha256_checksum = hashlib.sha256(content).hexdigest()
                    total_rows = len(df)
                    features: list[FeatureMetadata] = []
                    schema_signature_parts: list[str] = []
                    for col in df.columns:
                        series = df[col]
                        detected_type = detect_feature_data_type(series, col)
                        missing_rate = round(float(series.isna().sum()) / max(total_rows, 1), 6)
                        valid_range: tuple[float, float] | None = None
                        allowed_categories: list[str] | None = None
                        if pd.api.types.is_numeric_dtype(series) and not pd.api.types.is_bool_dtype(series):
                            non_null_num = series.dropna()
                            if len(non_null_num) > 0:
                                valid_range = (float(non_null_num.min()), float(non_null_num.max()))
                        elif detected_type in (FeatureDataType.CATEGORICAL, FeatureDataType.BINARY):
                            uniques = [str(v) for v in series.dropna().unique().tolist()]
                            if len(uniques) <= 25:
                                allowed_categories = uniques
                        features.append(
                            FeatureMetadata(
                                name=col,
                                data_type=detected_type,
                                role=FeatureRole.UNASSIGNED,
                                missing_rate=missing_rate,
                                valid_range=valid_range,
                                allowed_categories=allowed_categories,
                            )
                        )
                        schema_signature_parts.append(f"{col}:{detected_type.value}")

                    schema_hash = hashlib.sha256(
                        "|".join(schema_signature_parts).encode("utf-8")
                    ).hexdigest()
                    adapter = domain_registry.get(domain_type)
                    provenance = ProvenanceRecord(
                        source_id=f"upload:{orig_name}",
                        config_hash=sha256_checksum,
                        assumptions_preserved=[
                            a.assumption_id for a in adapter.get_default_assumptions()
                        ],
                        audit_notes=[
                            f"Hydrated persisted {file_format.upper()} file '{orig_name}' ({len(content)} bytes) read-only.",
                        ],
                        extra_metadata={
                            "record_state": DatasetRecordState.OBSERVED_RAW.value,
                            "sha256_checksum": sha256_checksum,
                            "original_filename": orig_name,
                            "file_format": file_format,
                            "file_size_bytes": len(content),
                        },
                    )
                    metadata = DatasetMetadata(
                        dataset_id=dataset_id,
                        name=Path(orig_name).stem,
                        version="1.0.0",
                        description=f"Persisted observed raw {file_format.upper()} dataset hydrated read-only.",
                        domain=adapter.get_domain_identification(),
                        source_uri=str(raw_path),
                        record_count=total_rows,
                        features=features,
                        missing_data_policy=MissingDataPolicy.FLAG_AND_PRESERVE,
                        schema_hash=schema_hash,
                        provenance=provenance,
                        extra_attributes={
                            "file_format": file_format,
                            "original_filename": orig_name,
                            "file_size_bytes": len(content),
                            "sha256_checksum": sha256_checksum,
                            "record_state": DatasetRecordState.OBSERVED_RAW.value,
                        },
                    )
                datasets[dataset_id] = metadata
                frames[dataset_id] = df
            except Exception as exc:
                logger.warning(
                    "Skipping unreadable persisted raw dataset",
                    extra={"path": str(raw_path), "error": str(exc)},
                )
        return datasets, frames

    def build_preview(
        self,
        *,
        dataset_id: str,
        df: pd.DataFrame,
        metadata: DatasetMetadata,
        version_id: str = "raw",
        record_state: DatasetRecordState = DatasetRecordState.OBSERVED_RAW,
        offset: int = 0,
        limit: int = 25,
    ) -> DatasetPreviewResponse:
        """Build a paginated, JSON-safe tabular preview preserving nulls accurately."""
        sliced = df.iloc[offset : offset + limit]
        rows: list[dict[str, Any]] = []
        for _, row in sliced.iterrows():
            rows.append({col: _to_json_safe(row[col]) for col in df.columns})

        feature_roles = {f.name: f.role for f in metadata.features}
        column_roles = {
            col: feature_roles.get(col, FeatureRole.UNASSIGNED) for col in df.columns
        }

        return DatasetPreviewResponse(
            dataset_id=dataset_id,
            version_id=version_id,
            record_state=record_state,
            total_rows=int(len(df)),
            total_columns=int(len(df.columns)),
            offset=offset,
            limit=limit,
            columns=list(df.columns),
            column_roles=column_roles,
            rows=rows,
        )

    # Concrete implementations of DataInputInterface abstract methods
    def ingest_metadata(self, source_uri: str, domain_adapter_id: str) -> DatasetMetadata:
        path = Path(source_uri)
        if not path.exists():
            raise DataIngestionError(f"Source file '{source_uri}' does not exist.")
        from cif.domain_adapters import create_default_domain_registry

        registry = create_default_domain_registry()
        matched_domain = DomainType.HEALTHCARE
        for adapter in registry.list_adapters():
            if adapter.adapter_id == domain_adapter_id:
                matched_domain = adapter.domain_type
                break
        response, _ = self.ingest_uploaded_file(
            filename=path.name,
            content=path.read_bytes(),
            domain_type=matched_domain,
            domain_registry=registry,
        )
        return response.metadata

    def validate_source_integrity(self, dataset: DatasetMetadata) -> dict[str, Any]:
        path = Path(dataset.source_uri)
        exists = path.exists()
        expected_checksum = dataset.extra_attributes.get("sha256_checksum")
        actual_checksum = hashlib.sha256(path.read_bytes()).hexdigest() if exists else None
        return {
            "dataset_id": dataset.dataset_id,
            "source_exists": exists,
            "checksum_match": (
                expected_checksum == actual_checksum if expected_checksum and actual_checksum else None
            ),
            "sha256_checksum": actual_checksum,
        }

    def execute(self, payload: dict[str, Any]) -> dict[str, Any]:
        source_uri = payload.get("source_uri")
        domain_adapter_id = payload.get("domain_adapter_id", "cif.domain_adapters.healthcare")
        if not source_uri:
            raise DataIngestionError(
                "Use POST /api/v1/datasets/upload for file ingestion or supply 'source_uri' in payload."
            )
        metadata = self.ingest_metadata(str(source_uri), str(domain_adapter_id))
        return metadata.model_dump(mode="json")
