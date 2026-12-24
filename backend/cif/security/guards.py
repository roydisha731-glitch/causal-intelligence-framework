"""Reusable object-level visibility, path-redaction, and reviewer-sandbox execution guard helpers."""

from __future__ import annotations

from collections.abc import Callable, Iterable
from contextlib import AbstractContextManager, nullcontext
from typing import Any, TypeVar

from cif.schemas.dataset import DatasetMetadata
from cif.security.models import Principal
from cif.security.service import SecurityService

T = TypeVar("T")


def filter_visible_items(
    principal: Principal,
    security: SecurityService,
    artifact_type: str,
    items: Iterable[T],
    id_getter: Callable[[T], str | None],
) -> list[T]:
    """Return only items readable by `principal` under fail-closed artifact visibility rules."""
    if principal.is_admin:
        return list(items)
    result: list[T] = []
    for item in items:
        aid = id_getter(item)
        if aid and security.can_read_artifact(principal, artifact_type, aid):
            result.append(item)
    return result


def sanitize_dataset_metadata(
    metadata: DatasetMetadata,
    principal: Principal,
) -> DatasetMetadata:
    """Redact internal server filesystem paths from DatasetMetadata for non-Admin callers (M1)."""
    if principal.is_admin:
        return metadata
    safe_extras = {
        k: v
        for k, v in (metadata.extra_attributes or {}).items()
        if k not in ("raw_storage_path", "local_path", "file_path", "source_path")
    }
    safe_provenance = metadata.provenance
    if safe_provenance is not None and safe_provenance.extra_metadata:
        cleaned_meta = {
            k: v
            for k, v in safe_provenance.extra_metadata.items()
            if k not in ("raw_storage_path", "local_path", "file_path", "source_path")
        }
        safe_provenance = safe_provenance.model_copy(update={"extra_metadata": cleaned_meta})
    return metadata.model_copy(
        update={
            "source_uri": f"cif://datasets/{metadata.dataset_id}",
            "extra_attributes": safe_extras,
            "provenance": safe_provenance,
        }
    )


_PATH_FIELDS = (
    "storage_path",
    "artifact_path",
    "raw_storage_path",
    "output_storage_path",
    "processed_storage_path",
    "model_path",
    "local_path",
    "file_path",
    "source_path",
)


def _redact_nested_paths(value: Any, *, logical_prefix: str = "cif://artifacts") -> Any:
    if isinstance(value, dict):
        cleaned: dict[str, Any] = {}
        for k, v in value.items():
            if k in _PATH_FIELDS and isinstance(v, str) and v and not v.startswith("cif://"):
                cleaned[k] = f"{logical_prefix}/{k}"
            else:
                cleaned[k] = _redact_nested_paths(v, logical_prefix=logical_prefix)
        return cleaned
    if isinstance(value, list):
        return [_redact_nested_paths(item, logical_prefix=logical_prefix) for item in value]
    return value


def sanitize_artifact_paths(obj: T, principal: Principal, *, logical_uri: str | None = None) -> T:
    """Redact internal server filesystem paths from Pydantic artifact records for non-Admin callers (M2).

    Returns a copied model so internal in-memory registry records keep their true disk paths.
    """
    if principal.is_admin or obj is None:
        return obj
    if isinstance(obj, list):
        return [sanitize_artifact_paths(item, principal) for item in obj]  # type: ignore[return-value]
    if isinstance(obj, dict):
        return _redact_nested_paths(obj, logical_prefix=logical_uri or "cif://artifacts")  # type: ignore[return-value]
    if not hasattr(obj, "model_copy") or not hasattr(type(obj), "model_fields"):
        return obj

    updates: dict[str, Any] = {}
    record_id = (
        getattr(obj, "model_id", None)
        or getattr(obj, "dataset_id", None)
        or getattr(obj, "processed_dataset_id", None)
        or getattr(obj, "result_id", None)
        or getattr(obj, "graph_id", None)
        or getattr(obj, "identification_id", None)
        or getattr(obj, "estimation_id", None)
        or getattr(obj, "scm_id", None)
        or getattr(obj, "run_id", None)
        or getattr(obj, "explanation_id", None)
        or getattr(obj, "reliability_id", None)
        or getattr(obj, "evidence_id", None)
        or getattr(obj, "decision_id", None)
        or getattr(obj, "abstention_id", None)
        or getattr(obj, "recommendation_id", None)
        or getattr(obj, "feedback_id", None)
        or getattr(obj, "event_id", None)
        or "artifact"
    )
    prefix = logical_uri or f"cif://artifacts/{record_id}"
    for field_name in type(obj).model_fields:
        val = getattr(obj, field_name, None)
        if field_name in _PATH_FIELDS and isinstance(val, str) and val:
            updates[field_name] = prefix
        elif field_name == "source_uri" and isinstance(val, str) and val and not val.startswith("cif://"):
            updates[field_name] = f"cif://datasets/{record_id}"
        elif field_name == "provenance" and val is not None:
            if isinstance(val, dict):
                updates[field_name] = _redact_nested_paths(val, logical_prefix=prefix)
            elif hasattr(val, "extra_metadata") and isinstance(val.extra_metadata, dict):
                updates[field_name] = val.model_copy(
                    update={"extra_metadata": _redact_nested_paths(val.extra_metadata, logical_prefix=prefix)}
                )
        elif field_name == "extra_attributes" and isinstance(val, dict):
            updates[field_name] = _redact_nested_paths(val, logical_prefix=prefix)
        elif field_name == "metadata" and hasattr(type(val), "model_fields"):
            updates[field_name] = sanitize_artifact_paths(val, principal)
    return obj.model_copy(update=updates) if updates else obj


def assert_can_read_refs(
    principal: Principal,
    security: SecurityService,
    refs: list[tuple[str, str | None]],
) -> None:
    """Fail-closed visibility check on all referenced artifact IDs before reading or validating (H1/H3)."""
    if principal.is_admin:
        return
    for artifact_type, artifact_id in refs:
        if artifact_id:
            security.assert_can_read(principal, artifact_type, artifact_id)


def guard_demo_execution(
    principal: Principal,
    security: SecurityService,
    *,
    refs: list[tuple[str, str | None]],
) -> AbstractContextManager[None]:
    """Verify upstream artifact eligibility BEFORE service lookups and acquire a reviewer compute slot."""
    if principal.is_admin:
        return nullcontext()
    for artifact_type, artifact_id in refs:
        if artifact_id:
            security.assert_can_execute_demo(principal, artifact_type, artifact_id)
    if principal.is_reviewer and principal.user_id:
        return security.sandbox.acquire_compute_slot(principal.user_id)
    if principal.is_user and principal.user_id and security.workspace_pool is not None:
        return security.workspace_pool.acquire_user_compute_slot(principal.user_id)
    return nullcontext()


def register_if_reviewer_sandbox(
    principal: Principal,
    security: SecurityService,
    artifact_type: str,
    artifact_id: str | None,
    *,
    registry: Any | None = None,
) -> None:
    """Tag a newly generated artifact into the owning Reviewer's isolated sandbox and relocate disk files."""
    if principal.is_reviewer and principal.user_id and artifact_id:
        security.sandbox.register_sandbox_artifact(
            user_id=principal.user_id,
            artifact_type=artifact_type,
            artifact_id=artifact_id,
            registry=registry,
        )
