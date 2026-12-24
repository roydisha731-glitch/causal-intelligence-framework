"""Bounded LRU multi-user WorkspaceRegistryPool providing physical per-user CIFRegistry isolation.

Each Registered User owns an independent physical directory tree under:
  <CIF_DATA_ROOT>/workspaces/users/<user_id>/{data/raw, data/processed, models, experiments/runs/*}

Security invariants:
  - Strict regex validation on user_id and Path.resolve().is_relative_to(...) path-traversal checks.
  - Zero crossover between User A, User B, Reviewer sandboxes, and Admin historical research archives.
  - Enforces per-user storage quotas, dataset/model caps, hourly compute limits, and bounded concurrency.
"""

from __future__ import annotations

import re
import shutil
import threading
import uuid
from collections import OrderedDict
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

from fastapi import HTTPException, status

from cif.core.config import CIFSettings
from cif.core.registry import CIFRegistry, create_default_registry
from cif.security.models import Role, WorkspaceQuotaSummary, WorkspaceSummaryResponse
from cif.security.store import SecurityStore

_SAFE_USER_ID_RE = re.compile(r"^(usr|rev|adm)-[a-f0-9]{8,16}$")
_SAFE_ARTIFACT_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{1,80}$")


class WorkspaceRegistryPool:
    """Thread-safe LRU pool of physically isolated per-user CIFRegistry instances."""

    MAX_USER_BOOTSTRAP = 25
    MAX_USER_RESAMPLES = 30
    MAX_USER_DISCOVERY_VARS = 25

    def __init__(self, *, settings: CIFSettings, store: SecurityStore) -> None:
        self.settings = settings
        self.store = store
        self.base_dir = settings.user_workspaces_dir.resolve()
        self.base_dir.mkdir(parents=True, exist_ok=True)
        self._max_entries = settings.workspace_cache_max_entries
        self._lock = threading.RLock()
        self._pool: OrderedDict[str, CIFRegistry] = OrderedDict()
        self._compute_semaphore = threading.BoundedSemaphore(settings.user_compute_concurrency)

    def _validate_user_root(self, user_id: str) -> Path:
        if not _SAFE_USER_ID_RE.match(user_id):
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail={"error_code": "INVALID_WORKSPACE_ID", "message": "Invalid workspace identifier."},
            )
        candidate = (self.base_dir / user_id).resolve()
        if not candidate.is_relative_to(self.base_dir):
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail={"error_code": "INVALID_WORKSPACE_PATH", "message": "Workspace path violation rejected."},
            )
        return candidate

    @staticmethod
    def _validate_artifact_id(value: str, *, label: str = "artifact_id") -> str:
        cleaned = (value or "").strip()
        if not _SAFE_ARTIFACT_ID_RE.match(cleaned):
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail={
                    "error_code": "INVALID_ARTIFACT_ID",
                    "message": f"Invalid {label}: only alphanumeric characters, hyphens, and underscores are permitted.",
                },
            )
        return cleaned

    @staticmethod
    def _safe_remove_if_contained(path: Path, *, user_root: Path) -> bool:
        try:
            resolved = path.resolve()
        except OSError:
            return False
        if not resolved.is_relative_to(user_root) or resolved == user_root:
            return False
        if resolved.is_dir():
            shutil.rmtree(resolved, ignore_errors=True)
            return True
        if resolved.is_file() or resolved.is_symlink():
            resolved.unlink(missing_ok=True)
            return True
        return False

    @staticmethod
    def _matches_artifact_name(name: str, artifact_id: str) -> bool:
        return (
            name == artifact_id
            or name.startswith(f"{artifact_id}_")
            or name.startswith(f"{artifact_id}.")
            or name.startswith(f"proc-{artifact_id}-")
        )

    def get_user_registry(self, user_id: str) -> CIFRegistry:
        """Return (or lazily hydrate) the isolated CIFRegistry for `user_id`."""
        user_root = self._validate_user_root(user_id)
        with self._lock:
            existing = self._pool.get(user_id)
            if existing is not None:
                self._pool.move_to_end(user_id)
                return existing

            registry = create_default_registry(
                raw_storage_dir=user_root / "data" / "raw",
                processed_storage_dir=user_root / "data" / "processed",
                models_storage_dir=user_root / "models",
                discovery_storage_dir=user_root / "experiments" / "runs" / "causal_discovery",
                identification_storage_dir=user_root / "experiments" / "runs" / "causal_identification",
                estimation_storage_dir=user_root / "experiments" / "runs" / "causal_estimation",
                counterfactual_storage_dir=user_root / "experiments" / "runs" / "counterfactual",
                explainability_storage_dir=user_root / "experiments" / "runs" / "explainability",
                reliability_storage_dir=user_root / "experiments" / "runs" / "reliability",
                evidence_storage_dir=user_root / "experiments" / "runs" / "evidence",
                decisions_storage_dir=user_root / "experiments" / "runs" / "decisions",
                abstention_storage_dir=user_root / "experiments" / "runs" / "abstention",
                recommendations_storage_dir=user_root / "experiments" / "runs" / "recommendations",
                monitoring_storage_dir=user_root / "experiments" / "runs" / "monitoring",
                dataset_intelligence_storage_dir=user_root / "experiments" / "runs" / "dataset_intelligence",
                pipeline_runs_storage_dir=user_root / "experiments" / "runs" / "pipeline_runs",
                experiments_storage_dir=user_root / "experiments" / "runs" / "experiments",
                max_upload_size_bytes=self.settings.user_max_upload_size_bytes,
                allowed_upload_extensions=self.settings.allowed_upload_extensions,
            )
            self._pool[user_id] = registry
            while len(self._pool) > self._max_entries:
                self._pool.popitem(last=False)
            return registry

    def measure_storage_bytes(self, user_id: str) -> int:
        user_root = self._validate_user_root(user_id)
        if not user_root.exists():
            return 0
        total = 0
        for p in user_root.rglob("*"):
            if p.is_file():
                try:
                    total += p.stat().st_size
                except OSError:
                    pass
        self.store.update_storage_used(user_id, total)
        return total

    def get_user_quota_summary(self, user_id: str) -> WorkspaceQuotaSummary:
        row = self.store.get_user_row_by_id(user_id)
        quota_bytes = (
            int(row["storage_quota_bytes"])
            if row is not None and row.get("storage_quota_bytes")
            else self.settings.user_storage_quota_bytes
        )
        reg = self.get_user_registry(user_id)
        used_bytes = self.measure_storage_bytes(user_id)
        runs_last_hr = self.store.count_recent_compute_runs(user_id=user_id, window_minutes=60)
        return WorkspaceQuotaSummary(
            storage_used_bytes=used_bytes,
            storage_quota_bytes=quota_bytes,
            max_upload_size_bytes=self.settings.user_max_upload_size_bytes,
            datasets_count=len(reg.datasets),
            max_datasets=self.settings.user_max_datasets,
            models_count=len(reg.predictive_service.list_models()),
            max_models=self.settings.user_max_models,
            compute_runs_last_hour=runs_last_hr,
            compute_hourly_limit=self.settings.user_compute_hourly_limit,
        )

    def get_workspace_summary(self, user_id: str, role: Role) -> WorkspaceSummaryResponse:
        reg = self.get_user_registry(user_id)
        quota = self.get_user_quota_summary(user_id)
        counts = {
            "datasets": len(reg.datasets),
            "models": len(reg.predictive_service.list_models()),
            "discovery_results": len(reg.causal_discovery_service.list_results()),
            "identifications": len(reg.causal_identification_service.list_results()),
            "estimations": len(reg.causal_estimation_service.list_results()),
            "scms": len(reg.counterfactual_service.list_scms()),
            "counterfactual_runs": len(reg.counterfactual_service.list_runs()),
            "explanations": len(reg.explainability_service.list_results()),
            "reliability_reports": len(reg.reliability_service.list_results()),
            "evidence_reports": len(reg.evidence_service.list_results()),
            "decisions": len(reg.decision_service.list_results()),
            "recommendations": len(reg.recommendation_service.list_results()),
            "experiments": len(reg.experiments),
        }
        return WorkspaceSummaryResponse(user_id=user_id, role=role, quota=quota, counts=counts)

    def check_upload_quota(self, user_id: str, incoming_bytes: int) -> None:
        quota = self.get_user_quota_summary(user_id)
        if incoming_bytes > quota.max_upload_size_bytes:
            raise HTTPException(
                status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
                detail={
                    "error_code": "USER_UPLOAD_SIZE_LIMIT_EXCEEDED",
                    "message": (
                        f"File exceeds the per-upload limit of {self.settings.user_max_upload_size_mb} MB "
                        "for registered workspaces."
                    ),
                },
            )
        if quota.datasets_count >= quota.max_datasets:
            raise HTTPException(
                status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                detail={
                    "error_code": "USER_DATASET_LIMIT_REACHED",
                    "message": (
                        f"Your workspace has reached the maximum of {quota.max_datasets} datasets. "
                        "Delete an older dataset to upload a new one."
                    ),
                },
            )
        if quota.storage_used_bytes + incoming_bytes > quota.storage_quota_bytes:
            raise HTTPException(
                status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
                detail={
                    "error_code": "USER_STORAGE_QUOTA_EXCEEDED",
                    "message": "Uploading this file would exceed your private workspace storage quota.",
                    "details": {
                        "storage_used_bytes": quota.storage_used_bytes,
                        "storage_quota_bytes": quota.storage_quota_bytes,
                    },
                },
            )

    def check_storage_quota(self, user_id: str, incoming_bytes: int = 0) -> None:
        quota = self.get_user_quota_summary(user_id)
        if quota.storage_used_bytes + max(0, int(incoming_bytes)) > quota.storage_quota_bytes:
            raise HTTPException(
                status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
                detail={
                    "error_code": "USER_STORAGE_QUOTA_EXCEEDED",
                    "message": "This operation would exceed your private workspace storage quota.",
                    "details": {
                        "storage_used_bytes": quota.storage_used_bytes,
                        "storage_quota_bytes": quota.storage_quota_bytes,
                    },
                },
            )

    def check_model_quota(self, user_id: str) -> None:
        quota = self.get_user_quota_summary(user_id)
        if quota.models_count >= quota.max_models:
            raise HTTPException(
                status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                detail={
                    "error_code": "USER_MODEL_LIMIT_REACHED",
                    "message": (
                        f"Your workspace has reached the maximum of {quota.max_models} trained models. "
                        "Delete an older model before training another."
                    ),
                },
            )

    @contextmanager
    def acquire_user_compute_slot(self, user_id: str, operation: str = "analysis") -> Iterator[None]:
        recent = self.store.count_recent_compute_runs(user_id=user_id, window_minutes=60)
        if recent >= self.settings.user_compute_hourly_limit:
            raise HTTPException(
                status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                detail={
                    "error_code": "USER_COMPUTE_QUOTA_EXCEEDED",
                    "message": "Hourly compute execution quota reached for your workspace. Please retry shortly.",
                    "details": {"hourly_limit": self.settings.user_compute_hourly_limit},
                },
            )
        acquired = self._compute_semaphore.acquire(blocking=False)
        if not acquired:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail={
                    "error_code": "COMPUTE_WORKER_BUSY",
                    "message": "CIF compute workers are temporarily busy. Please retry in a few seconds.",
                },
            )
        try:
            yield
            self.store.record_compute_usage(
                usage_id=f"cmp-{uuid.uuid4().hex[:12]}",
                user_id=user_id,
                workspace_id=user_id,
                operation=operation,
                status_label="ok",
            )
        finally:
            self._compute_semaphore.release()

    def delete_user_dataset(self, *, user_id: str, dataset_id: str) -> dict[str, Any]:
        safe_id = self._validate_artifact_id(dataset_id, label="dataset_id")
        reg = self.get_user_registry(user_id)
        if safe_id not in reg.datasets:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail={"error_code": "DATASET_NOT_FOUND", "message": "Dataset was not found in your workspace."},
            )
        reg.datasets.pop(safe_id, None)
        reg.raw_dataframes.pop(safe_id, None)
        reg.preprocessing_configs.pop(safe_id, None)
        proc_ids = reg.dataset_processed_index.pop(safe_id, [])
        for pid in proc_ids:
            reg.processed_dataframes.pop(pid, None)
            reg.processed_results.pop(pid, None)

        removed_files = 0
        user_root = self._validate_user_root(user_id)
        for folder in (
            user_root / "data" / "raw",
            user_root / "data" / "processed",
            user_root / "experiments" / "runs" / "dataset_intelligence",
        ):
            if folder.exists():
                for path in list(folder.iterdir()):
                    if self._matches_artifact_name(path.name, safe_id):
                        if self._safe_remove_if_contained(path, user_root=user_root):
                            removed_files += 1

        used_bytes = self.measure_storage_bytes(user_id)
        return {
            "deleted": True,
            "dataset_id": safe_id,
            "removed_files": removed_files,
            "storage_used_bytes": used_bytes,
        }

    def delete_user_artifact(self, *, user_id: str, artifact_type: str, artifact_id: str) -> dict[str, Any]:
        safe_id = self._validate_artifact_id(artifact_id, label="artifact_id")
        reg = self.get_user_registry(user_id)
        removed = False
        user_root = self._validate_user_root(user_id)

        if artifact_type == "model":
            if safe_id in reg.predictive_service.models:
                reg.predictive_service.models.pop(safe_id, None)
                removed = True
            if safe_id in reg.predictive_service.pipelines:
                reg.predictive_service.pipelines.pop(safe_id, None)
                removed = True
            model_dir = user_root / "models" / safe_id
            if model_dir.exists() and self._safe_remove_if_contained(model_dir, user_root=user_root):
                removed = True
        elif artifact_type == "experiment":
            if safe_id in reg.experiments:
                reg.experiments.pop(safe_id, None)
                removed = True
            exp_file = user_root / "experiments" / "runs" / "experiments" / f"{safe_id}.json"
            if exp_file.exists() and self._safe_remove_if_contained(exp_file, user_root=user_root):
                removed = True
        elif artifact_type in ("discovery_result", "causal_graph"):
            rm = reg.causal_discovery_service.result_manager
            if safe_id in rm.results:
                res = rm.results.pop(safe_id)
                if res.graph_id:
                    rm.graphs_by_id.pop(res.graph_id, None)
                removed = True
            if safe_id in rm.graphs_by_id:
                rm.graphs_by_id.pop(safe_id, None)
                removed = True
        elif artifact_type == "identification":
            removed = reg.causal_identification_service.result_manager._results.pop(safe_id, None) is not None
        elif artifact_type == "estimation":
            removed = reg.causal_estimation_service.result_manager._results.pop(safe_id, None) is not None
        elif artifact_type == "scm":
            rm = reg.counterfactual_service.result_manager
            removed = (rm._scms.pop(safe_id, None) is not None) or (rm._persisted_scms.pop(safe_id, None) is not None)
        elif artifact_type == "counterfactual_run":
            removed = reg.counterfactual_service.result_manager._runs.pop(safe_id, None) is not None
        elif artifact_type == "explanation":
            removed = reg.explainability_service._results._cache.pop(safe_id, None) is not None
        elif artifact_type == "reliability":
            removed = reg.reliability_service._results._cache.pop(safe_id, None) is not None
        elif artifact_type == "evidence":
            removed = reg.evidence_service._results._cache.pop(safe_id, None) is not None
        elif artifact_type == "decision":
            removed = reg.decision_service.result_manager._records.pop(safe_id, None) is not None
        elif artifact_type == "abstention":
            removed = reg.abstention_service.result_manager._records.pop(safe_id, None) is not None
        elif artifact_type == "recommendation":
            removed = reg.recommendation_service.result_manager._records.pop(safe_id, None) is not None
        else:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                detail={"error_code": "UNSUPPORTED_ARTIFACT_TYPE", "message": f"Unsupported artifact_type '{artifact_type}'."},
            )

        runs_root = user_root / "experiments" / "runs"
        if runs_root.exists():
            for subdir in list(runs_root.iterdir()):
                if not subdir.is_dir():
                    continue
                for path in list(subdir.iterdir()):
                    if self._matches_artifact_name(path.name, safe_id):
                        if self._safe_remove_if_contained(path, user_root=user_root):
                            removed = True

        if not removed:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail={"error_code": "ARTIFACT_NOT_FOUND", "message": "Artifact was not found in your workspace."},
            )
        used_bytes = self.measure_storage_bytes(user_id)
        return {
            "deleted": True,
            "artifact_type": artifact_type,
            "artifact_id": safe_id,
            "storage_used_bytes": used_bytes,
        }

    def purge_user_workspace(self, user_id: str) -> None:
        """Completely delete a user's workspace directory and evict their CIFRegistry from RAM."""
        user_root = self._validate_user_root(user_id)
        with self._lock:
            self._pool.pop(user_id, None)
        if user_root.exists():
            shutil.rmtree(user_root, ignore_errors=True)
