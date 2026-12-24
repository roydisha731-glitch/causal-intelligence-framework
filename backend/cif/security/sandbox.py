"""Reviewer sandbox isolation, compute quotas, concurrency cap, disk relocation, and complete purge."""

from __future__ import annotations

import re
import shutil
import threading
import time
from collections import defaultdict, deque
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

from fastapi import HTTPException, status

from cif.security.models import Visibility
from cif.security.store import SecurityStore

_SAFE_SANDBOX_USER_ID_RE = re.compile(r"^(usr|rev|adm)-[a-f0-9]{8,16}$")


class ReviewerSandboxManager:
    """Isolates Reviewer demonstration runs on disk & in memory and protects single-worker capacity."""

    MAX_REVIEWER_BOOTSTRAP = 20
    MAX_REVIEWER_RESAMPLES = 25

    def __init__(
        self,
        *,
        store: SecurityStore,
        sandboxes_dir: Path,
        per_minute_limit: int = 20,
        hourly_limit: int = 30,
        max_concurrency: int = 2,
        max_artifacts_per_reviewer: int = 20,
    ) -> None:
        self.store = store
        self.sandboxes_dir = sandboxes_dir.resolve()
        self.sandboxes_dir.mkdir(parents=True, exist_ok=True)
        self.per_minute_limit = per_minute_limit
        self.hourly_limit = hourly_limit
        self.max_artifacts_per_reviewer = max_artifacts_per_reviewer
        self._semaphore = threading.BoundedSemaphore(max_concurrency)
        self._lock = threading.Lock()
        self._minute_buckets: dict[str, deque[float]] = defaultdict(deque)
        self._hour_buckets: dict[str, deque[float]] = defaultdict(deque)

    def check_and_consume_compute_quota(self, user_id: str) -> None:
        """Enforce per-reviewer per-minute, hourly, and active-artifact quotas."""
        now = time.monotonic()
        with self._lock:
            min_q = self._minute_buckets[user_id]
            while min_q and min_q[0] < now - 60.0:
                min_q.popleft()
            if len(min_q) >= self.per_minute_limit:
                raise HTTPException(
                    status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                    detail={
                        "error_code": "REVIEWER_RATE_LIMIT_EXCEEDED",
                        "message": "Reviewer demonstration rate limit exceeded. Please wait before running another demo.",
                        "details": {"limit_per_minute": self.per_minute_limit},
                    },
                )

            hr_q = self._hour_buckets[user_id]
            while hr_q and hr_q[0] < now - 3600.0:
                hr_q.popleft()
            if len(hr_q) >= self.hourly_limit:
                raise HTTPException(
                    status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                    detail={
                        "error_code": "REVIEWER_HOURLY_QUOTA_EXCEEDED",
                        "message": "Reviewer hourly demonstration quota exceeded.",
                        "details": {"hourly_limit": self.hourly_limit},
                    },
                )

            existing = self.store.list_visibility(
                visibility=Visibility.REVIEWER_SANDBOX,
                owner_id=user_id,
            )
            if len(existing) >= self.max_artifacts_per_reviewer:
                raise HTTPException(
                    status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                    detail={
                        "error_code": "REVIEWER_SANDBOX_CAPACITY_REACHED",
                        "message": (
                            f"Reviewer sandbox has reached the maximum of {self.max_artifacts_per_reviewer} active "
                            "demonstration artifacts. Ask an Admin to purge your sandbox to run more."
                        ),
                        "details": {"max_artifacts": self.max_artifacts_per_reviewer},
                    },
                )

            min_q.append(now)
            hr_q.append(now)

    @contextmanager
    def acquire_compute_slot(self, user_id: str) -> Iterator[None]:
        """Acquire a bounded concurrency slot so reviewer demos cannot starve public/admin traffic."""
        self.check_and_consume_compute_quota(user_id)
        acquired = self._semaphore.acquire(blocking=False)
        if not acquired:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail={
                    "error_code": "REVIEWER_COMPUTE_BUSY",
                    "message": "Another reviewer demonstration is currently executing. Please retry in a few seconds.",
                },
            )
        try:
            yield
        finally:
            self._semaphore.release()

    def register_sandbox_artifact(
        self,
        *,
        user_id: str,
        artifact_type: str,
        artifact_id: str,
        registry: Any | None = None,
    ) -> None:
        """Tag a reviewer artifact in SQLite and relocate its disk files out of shared Admin storage."""
        self.store.upsert_visibility(
            artifact_type=artifact_type,
            artifact_id=artifact_id,
            visibility=Visibility.REVIEWER_SANDBOX,
            owner_id=user_id,
            allow_raw_preview=False,
            published_by=user_id,
            notes="Reviewer demonstration sandbox artifact (isolated from Admin archive).",
        )
        if registry is not None:
            self._relocate_disk_files_to_sandbox(
                registry=registry,
                user_id=user_id,
                artifact_type=artifact_type,
                artifact_id=artifact_id,
            )

    def _stage_storage_dir(self, registry: Any, artifact_type: str) -> Path | None:
        mapping: dict[str, tuple[str, str | None, str]] = {
            "discovery_result": ("causal_discovery_service", "result_manager", "storage_dir"),
            "causal_graph": ("causal_discovery_service", "result_manager", "storage_dir"),
            "identification": ("causal_identification_service", "result_manager", "storage_dir"),
            "estimation": ("causal_estimation_service", "result_manager", "storage_dir"),
            "scm": ("counterfactual_service", "result_manager", "storage_dir"),
            "counterfactual_run": ("counterfactual_service", "result_manager", "storage_dir"),
            "explanation": ("explainability_service", "_results", "_base_dir"),
            "reliability": ("reliability_service", "_results", "_base_dir"),
            "evidence": ("evidence_service", "_results", "_base_dir"),
            "decision": ("decision_service", "result_manager", "storage_dir"),
            "abstention": ("abstention_service", "result_manager", "storage_dir"),
            "recommendation": ("recommendation_service", "result_manager", "storage_dir"),
            "pipeline_run": ("pipeline_orchestrator", None, "storage_dir"),
        }
        entry = mapping.get(artifact_type)
        if entry is None:
            return None
        svc_attr, mgr_attr, dir_attr = entry
        svc = getattr(registry, svc_attr, None)
        if svc is None:
            return None
        target = getattr(svc, mgr_attr, None) if mgr_attr else svc
        if target is None:
            return None
        path = getattr(target, dir_attr, None)
        return Path(path) if path is not None else None

    @staticmethod
    def validate_reviewer_id(user_id: str) -> str:
        """Strictly validate a reviewer user_id against the canonical safe workspace ID pattern."""
        cleaned = (user_id or "").strip()
        if not _SAFE_SANDBOX_USER_ID_RE.match(cleaned):
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail={
                    "error_code": "INVALID_REVIEWER_ID",
                    "message": "Invalid reviewer identifier for sandbox operation.",
                },
            )
        return cleaned

    def _validate_reviewer_sandbox_root(self, user_id: str) -> Path:
        """Strictly validate reviewer user_id and enforce resolved-path containment under sandboxes_dir."""
        cleaned = self.validate_reviewer_id(user_id)
        base_dir = self.sandboxes_dir.resolve()
        raw_path = base_dir / cleaned
        if raw_path.is_symlink():
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail={
                    "error_code": "INVALID_SANDBOX_PATH",
                    "message": "Reviewer sandbox symlink path rejected.",
                },
            )
        candidate = raw_path.resolve()
        if not candidate.is_relative_to(base_dir) or candidate == base_dir:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail={
                    "error_code": "INVALID_SANDBOX_PATH",
                    "message": "Reviewer sandbox path containment violation rejected.",
                },
            )
        return candidate

    def _relocate_disk_files_to_sandbox(
        self,
        *,
        registry: Any,
        user_id: str,
        artifact_type: str,
        artifact_id: str,
    ) -> None:
        """Move any newly persisted reviewer artifact files from shared Admin dirs into reviewer_sandboxes/<user_id>."""
        src_dir = self._stage_storage_dir(registry, artifact_type)
        if src_dir is None or not src_dir.exists():
            return
        sandbox_root = self._validate_reviewer_sandbox_root(user_id)
        dest_dir = (sandbox_root / artifact_type).resolve()
        if not dest_dir.is_relative_to(sandbox_root):
            return
        dest_dir.mkdir(parents=True, exist_ok=True)
        for path in list(src_dir.rglob(f"*{artifact_id}*")):
            if not path.exists():
                continue
            target_path = dest_dir / path.name
            try:
                if path.is_dir():
                    if target_path.exists():
                        shutil.rmtree(target_path, ignore_errors=True)
                    shutil.move(str(path), str(target_path))
                elif path.is_file():
                    shutil.move(str(path), str(target_path))
            except OSError:
                pass

    def purge_reviewer_sandbox(self, *, user_id: str, registry: Any | None = None) -> int:
        """Remove all sandbox visibility entries, in-memory caches, and sandbox disk files for a reviewer."""
        sandbox_path = self._validate_reviewer_sandbox_root(user_id)
        removed = self.store.delete_visibility_by_owner(user_id.strip())
        if sandbox_path.exists():
            shutil.rmtree(sandbox_path, ignore_errors=True)

        if registry is not None:
            self._evict_from_registry(registry, removed)
        return len(removed)

    def _evict_from_registry(self, registry: Any, removed: list[tuple[str, str]]) -> None:
        """Evict purged reviewer sandbox artifacts from all actual service result_manager caches and stray files."""
        for artifact_type, artifact_id in removed:
            # 1. Remove any stray file or subdirectory in shared stage dir (defense-in-depth)
            stage_dir = self._stage_storage_dir(registry, artifact_type)
            if stage_dir is not None and stage_dir.exists():
                for path in list(stage_dir.rglob(f"*{artifact_id}*")):
                    if path.is_dir():
                        shutil.rmtree(path, ignore_errors=True)
                    elif path.is_file():
                        path.unlink(missing_ok=True)

            # 2. Evict from exact service in-memory caches
            if artifact_type == "discovery_result":
                rm = getattr(getattr(registry, "causal_discovery_service", None), "result_manager", None)
                if rm is not None:
                    res = rm.results.pop(artifact_id, None)
                    if res is not None and getattr(res, "graph_id", None):
                        rm.graphs_by_id.pop(res.graph_id, None)
                    if res is not None and getattr(res, "job_id", None):
                        rm.jobs.pop(res.job_id, None)
            elif artifact_type == "causal_graph":
                rm = getattr(getattr(registry, "causal_discovery_service", None), "result_manager", None)
                if rm is not None:
                    rm.graphs_by_id.pop(artifact_id, None)
            elif artifact_type == "identification":
                rm = getattr(getattr(registry, "causal_identification_service", None), "result_manager", None)
                if rm is not None:
                    rm._results.pop(artifact_id, None)
            elif artifact_type == "estimation":
                rm = getattr(getattr(registry, "causal_estimation_service", None), "result_manager", None)
                if rm is not None:
                    rm._results.pop(artifact_id, None)
            elif artifact_type == "scm":
                rm = getattr(getattr(registry, "counterfactual_service", None), "result_manager", None)
                if rm is not None:
                    rm._scms.pop(artifact_id, None)
                    rm._persisted_scms.pop(artifact_id, None)
            elif artifact_type == "counterfactual_run":
                rm = getattr(getattr(registry, "counterfactual_service", None), "result_manager", None)
                if rm is not None:
                    rm._runs.pop(artifact_id, None)
            elif artifact_type == "explanation":
                rm = getattr(getattr(registry, "explainability_service", None), "_results", None)
                if rm is not None:
                    rm._cache.pop(artifact_id, None)
            elif artifact_type == "reliability":
                rm = getattr(getattr(registry, "reliability_service", None), "_results", None)
                if rm is not None:
                    rm._cache.pop(artifact_id, None)
            elif artifact_type == "evidence":
                rm = getattr(getattr(registry, "evidence_service", None), "_results", None)
                if rm is not None:
                    rm._cache.pop(artifact_id, None)
            elif artifact_type == "decision":
                rm = getattr(getattr(registry, "decision_service", None), "result_manager", None)
                if rm is not None:
                    rm._records.pop(artifact_id, None)
            elif artifact_type == "abstention":
                rm = getattr(getattr(registry, "abstention_service", None), "result_manager", None)
                if rm is not None:
                    rm._records.pop(artifact_id, None)
            elif artifact_type == "recommendation":
                rm = getattr(getattr(registry, "recommendation_service", None), "result_manager", None)
                if rm is not None:
                    rm._records.pop(artifact_id, None)
