"""FastAPI application entry point for the Causal Intelligence Framework (CIF)."""

from __future__ import annotations

import json
import threading
import time
import uuid
from collections import defaultdict, deque
from typing import Any

from fastapi import FastAPI, Request, status
from fastapi.encoders import jsonable_encoder
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from starlette.routing import compile_path

from cif.api.v1 import api_v1_router
from cif.core.config import CIFSettings, get_settings
from cif.core.exceptions import CIFError
from cif.core.logging import configure_logging, get_logger
from cif.core.registry import CIFRegistry, create_default_registry
from cif.schemas.pipeline import ErrorResponse, HealthResponse
from cif.security import SecurityService, WorkspaceRegistryPool, resolve_route_policy
from cif.security.guards import sanitize_artifact_paths

_PUBLIC_HEALTH_PATHS = frozenset(
    {"/", "/health", "/health/live", "/health/ready", "/api/v1/health", "/api/v1/health/live", "/api/v1/health/ready"}
)
_AUTH_EXEMPT_PATHS = frozenset(
    {
        "/api/v1/auth/me",
        "/api/v1/auth/login",
        "/api/v1/auth/register",
        "/api/v1/auth/forgot-password",
        "/api/v1/auth/reset-password",
    }
)
_DOCS_PATHS = frozenset({"/docs", "/redoc", "/openapi.json", "/docs/oauth2-redirect"})


class _RouteTemplateMatcher:
    """FastAPI-version-independent route template matcher built from actual registered OpenAPI routes."""

    def __init__(self, openapi_paths: dict[str, Any]) -> None:
        self._static: dict[tuple[str, str], str] = {}
        self._param: dict[str, list[tuple[Any, str]]] = defaultdict(list)

        param_entries: list[tuple[int, int, str, str]] = []
        for path_template, operations in openapi_paths.items():
            for method_key in operations:
                method = method_key.upper()
                if method in ("HEAD", "OPTIONS", "PARAMETERS"):
                    continue
                if "{" not in path_template:
                    self._static[(method, path_template)] = path_template
                else:
                    param_count = path_template.count("{")
                    literal_count = sum(1 for seg in path_template.split("/") if seg and "{" not in seg)
                    param_entries.append((param_count, -literal_count, method, path_template))

        # Match more-specific literal templates before broader parameterized templates
        param_entries.sort(key=lambda item: (item[0], item[1], -len(item[3]), item[3]))
        for _, _, method, path_template in param_entries:
            regex, _, _ = compile_path(path_template)
            self._param[method].append((regex, path_template))

    def match(self, method: str, path: str) -> str | None:
        m = method.upper()
        hit = self._static.get((m, path))
        if hit is not None:
            return hit
        for regex, template in self._param.get(m, ()):
            if regex.match(path):
                return template
        return None


def create_app(
    settings: CIFSettings | None = None,
    registry: CIFRegistry | None = None,
) -> FastAPI:
    """Application factory producing a configured, hardened, testable CIF FastAPI instance."""
    resolved_settings = settings or get_settings()
    # Validate auth mode upfront (refuses dev_open in production)
    auth_mode = resolved_settings.resolved_auth_mode
    data_root = resolved_settings.resolved_data_root
    resolved_registry = registry or create_default_registry(
        raw_storage_dir=data_root / "data" / "raw",
        processed_storage_dir=data_root / "data" / "processed",
        models_storage_dir=data_root / "models",
        discovery_storage_dir=data_root / "experiments" / "runs" / "causal_discovery",
        identification_storage_dir=data_root / "experiments" / "runs" / "causal_identification",
        estimation_storage_dir=data_root / "experiments" / "runs" / "causal_estimation",
        counterfactual_storage_dir=data_root / "experiments" / "runs" / "counterfactual",
        explainability_storage_dir=data_root / "experiments" / "runs" / "explainability",
        reliability_storage_dir=data_root / "experiments" / "runs" / "reliability",
        evidence_storage_dir=data_root / "experiments" / "runs" / "evidence",
        decisions_storage_dir=data_root / "experiments" / "runs" / "decisions",
        abstention_storage_dir=data_root / "experiments" / "runs" / "abstention",
        recommendations_storage_dir=data_root / "experiments" / "runs" / "recommendations",
        monitoring_storage_dir=data_root / "experiments" / "runs" / "monitoring",
        dataset_intelligence_storage_dir=data_root / "experiments" / "runs" / "dataset_intelligence",
        pipeline_runs_storage_dir=data_root / "experiments" / "runs" / "pipeline_runs",
        experiments_storage_dir=data_root / "experiments" / "runs" / "experiments",
        max_upload_size_bytes=resolved_settings.max_upload_size_bytes,
        allowed_upload_extensions=resolved_settings.allowed_upload_extensions,
    )
    security = SecurityService(resolved_settings)
    workspace_pool = WorkspaceRegistryPool(settings=resolved_settings, store=security.store)
    security.workspace_pool = workspace_pool

    configure_logging(
        level=resolved_settings.log_level,
        json_format=resolved_settings.json_logging,
    )
    logger = get_logger("api")

    docs_enabled = resolved_settings.api_docs_enabled
    app = FastAPI(
        title=resolved_settings.service_name,
        version=resolved_settings.version,
        description=(
            "Beyond Predictive Analytics: A Causal Intelligence Framework for Reliable and Explainable "
            "AI-Driven Decision Science. 6-stage operational causal intelligence platform powering 8 workspaces."
        ),
        docs_url="/docs" if docs_enabled else None,
        redoc_url="/redoc" if docs_enabled else None,
        openapi_url="/openapi.json" if docs_enabled else None,
    )

    app.state.settings = resolved_settings
    app.state.registry = resolved_registry
    app.state.security = security
    app.state.workspace_pool = workspace_pool

    # Thread-safe single-process sliding-window per-IP rate limiters (general API + auth/OTP abuse protection).
    # Note (L4): For multi-worker horizontal deployments, enforce edge/Redis rate limiting in front of Uvicorn.
    rate_lock = threading.Lock()
    rate_buckets: dict[str, deque[float]] = defaultdict(deque)
    auth_ip_buckets: dict[tuple[str, str], deque[float]] = defaultdict(deque)
    _AUTH_RATE_RULES: dict[str, tuple[int, float, str]] = {
        "/api/v1/auth/login": (15, 900.0, "LOGIN_RATE_LIMIT_EXCEEDED"),
        "/api/v1/auth/register": (5, 3600.0, "REGISTER_RATE_LIMIT_EXCEEDED"),
        "/api/v1/auth/forgot-password": (10, 3600.0, "FORGOT_PASSWORD_RATE_LIMIT_EXCEEDED"),
        "/api/v1/auth/reset-password": (15, 900.0, "RESET_PASSWORD_RATE_LIMIT_EXCEEDED"),
    }

    @app.middleware("http")
    async def security_and_logging_middleware(request: Request, call_next: Any) -> Any:
        request_id = request.headers.get("X-Request-ID") or uuid.uuid4().hex
        request.state.request_id = request_id
        start = time.perf_counter()
        path = request.url.path
        normalized_path = path.rstrip("/") or "/"
        client_ip = security.resolve_client_ip(request)

        # Resolve caller principal (session cookie -> Admin API token -> dev_open -> public_viewer)
        principal = security.resolve_principal(request)
        request.state.principal = principal

        # 1. Strict brute-force / abuse rate limits on public auth & OTP endpoints
        auth_rule = _AUTH_RATE_RULES.get(path) if request.method == "POST" else None
        if auth_rule is not None:
            limit_count, window_sec, err_code = auth_rule
            now = time.monotonic()
            with rate_lock:
                lb = auth_ip_buckets[(path, client_ip)]
                cutoff = now - window_sec
                while lb and lb[0] < cutoff:
                    lb.popleft()
                exceeded = len(lb) >= limit_count
                if not exceeded:
                    lb.append(now)
            if exceeded:
                body = ErrorResponse(
                    error_code=err_code,
                    message="Too many authentication attempts from this address. Please retry later.",
                    details={"window_seconds": int(window_sec)},
                    request_id=request_id,
                )
                resp = JSONResponse(
                    status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                    content=body.model_dump(mode="json"),
                    headers={"Retry-After": str(int(window_sec))},
                )
                _apply_security_headers(resp, request_id, resolved_settings, no_store=True)
                return resp

        # 2. Optional general per-IP rate limiting (health probes exempt, including trailing slash)
        if (
            resolved_settings.rate_limit_per_minute > 0
            and request.method != "OPTIONS"
            and normalized_path not in _PUBLIC_HEALTH_PATHS
        ):
            now = time.monotonic()
            with rate_lock:
                bucket = rate_buckets[client_ip]
                cutoff = now - 60.0
                while bucket and bucket[0] < cutoff:
                    bucket.popleft()
                exceeded_general = len(bucket) >= resolved_settings.rate_limit_per_minute
                if not exceeded_general:
                    bucket.append(now)
            if exceeded_general:
                body = ErrorResponse(
                    error_code="RATE_LIMIT_EXCEEDED",
                    message="Too many requests. Please slow down and retry shortly.",
                    details={"limit_per_minute": resolved_settings.rate_limit_per_minute},
                    request_id=request_id,
                )
                resp = JSONResponse(
                    status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                    content=body.model_dump(mode="json"),
                    headers={"Retry-After": "60"},
                )
                _apply_security_headers(resp, request_id, resolved_settings, no_store=True)
                return resp

        # 3. Legacy strict token gate (CIF_AUTH_ENABLED=true blocks anonymous calls except health/auth)
        if (
            resolved_settings.auth_enabled
            and request.method != "OPTIONS"
            and normalized_path not in _PUBLIC_HEALTH_PATHS
            and normalized_path not in _AUTH_EXEMPT_PATHS
            and not principal.authenticated
        ):
            body = ErrorResponse(
                error_code="UNAUTHORIZED",
                message="Valid authentication credentials are required to access this CIF endpoint.",
                details={"scheme": "Session cookie, Bearer, or X-CIF-API-Key"},
                request_id=request_id,
            )
            resp = JSONResponse(
                status_code=status.HTTP_401_UNAUTHORIZED,
                content=body.model_dump(mode="json"),
                headers={"WWW-Authenticate": "Bearer"},
            )
            _apply_security_headers(resp, request_id, resolved_settings, no_store=True)
            return resp

        # 4. Route-level RBAC + CSRF enforcement (active whenever auth_mode == 'rbac' OR session is authenticated)
        if request.method != "OPTIONS" and path not in _DOCS_PATHS:
            matcher: _RouteTemplateMatcher = app.state.route_matcher
            route_template = matcher.match(request.method, path)
            if route_template is not None:
                policy = resolve_route_policy(request.method, route_template)
                if policy is None:
                    if auth_mode == "rbac":
                        security.record_audit(
                            request_id=request_id,
                            actor_id=principal.user_id,
                            actor_role=principal.role.value,
                            action=f"{request.method} {route_template}",
                            status_code=403,
                            client_ip=client_ip,
                            outcome="denied",
                            details={"reason": "unclassified_route_fail_closed"},
                        )
                        body = ErrorResponse(
                            error_code="ROUTE_POLICY_MISSING",
                            message="Access to this endpoint is denied by fail-closed security policy.",
                            request_id=request_id,
                        )
                        resp = JSONResponse(
                            status_code=status.HTTP_403_FORBIDDEN,
                            content=body.model_dump(mode="json"),
                        )
                        _apply_security_headers(resp, request_id, resolved_settings, no_store=True)
                        return resp
                else:
                    if principal.role not in policy.allowed_roles:
                        status_code = (
                            status.HTTP_401_UNAUTHORIZED
                            if not principal.authenticated
                            else status.HTTP_403_FORBIDDEN
                        )
                        err_code = "AUTHENTICATION_REQUIRED" if not principal.authenticated else "INSUFFICIENT_PERMISSIONS"
                        err_msg = (
                            "Sign in as an authorized Reviewer or Admin to perform this action."
                            if not principal.authenticated
                            else f"Role '{principal.role.value}' is not permitted to access this endpoint."
                        )
                        security.record_audit(
                            request_id=request_id,
                            actor_id=principal.user_id,
                            actor_role=principal.role.value,
                            action=f"{request.method} {route_template}",
                            status_code=status_code,
                            client_ip=client_ip,
                            outcome="denied",
                            details={"required_roles": sorted(r.value for r in policy.allowed_roles)},
                        )
                        body = ErrorResponse(
                            error_code=err_code,
                            message=err_msg,
                            request_id=request_id,
                        )
                        resp = JSONResponse(
                            status_code=status_code,
                            content=body.model_dump(mode="json"),
                        )
                        _apply_security_headers(resp, request_id, resolved_settings, no_store=True)
                        return resp

                    if policy.requires_csrf and not security.verify_csrf(request, principal):
                        security.record_audit(
                            request_id=request_id,
                            actor_id=principal.user_id,
                            actor_role=principal.role.value,
                            action=f"{request.method} {route_template}",
                            status_code=403,
                            client_ip=client_ip,
                            outcome="csrf_rejected",
                        )
                        body = ErrorResponse(
                            error_code="CSRF_TOKEN_INVALID",
                            message="Missing or invalid X-CIF-CSRF-Token header for authenticated state-changing request.",
                            request_id=request_id,
                        )
                        resp = JSONResponse(
                            status_code=status.HTTP_403_FORBIDDEN,
                            content=body.model_dump(mode="json"),
                        )
                        _apply_security_headers(resp, request_id, resolved_settings, no_store=True)
                        return resp

        response = await call_next(request)

        # Redact any server filesystem paths from non-Admin JSON responses across all scientific APIs (M2)
        if (
            not principal.is_admin
            and path.startswith("/api/v1/")
            and not path.startswith("/api/v1/auth/")
            and response.status_code < 400
            and "application/json" in (response.headers.get("content-type") or "").lower()
        ):
            chunks = [chunk async for chunk in response.body_iterator]
            raw_body = b"".join(chunks)
            try:
                parsed = json.loads(raw_body)
                sanitized = sanitize_artifact_paths(parsed, principal)
                preserved_headers = {
                    k: v
                    for k, v in response.headers.items()
                    if k.lower() not in ("content-length", "content-type")
                }
                response = JSONResponse(
                    status_code=response.status_code,
                    content=sanitized,
                    headers=preserved_headers,
                )
            except Exception:
                # Re-wrap body intact if not valid JSON
                from starlette.responses import Response as StarletteResponse

                preserved_headers = {
                    k: v for k, v in response.headers.items() if k.lower() != "content-length"
                }
                response = StarletteResponse(
                    content=raw_body,
                    status_code=response.status_code,
                    headers=preserved_headers,
                    media_type=response.media_type,
                )

        duration_ms = round((time.perf_counter() - start) * 1000.0, 2)
        no_store = (
            principal.authenticated
            or path.startswith("/api/v1/auth")
            or path.startswith("/api/v1/admin")
            or path.startswith("/api/v1/workspace")
        )
        _apply_security_headers(response, request_id, resolved_settings, no_store=no_store)
        logger.info(
            "HTTP request handled",
            extra={
                "request_id": request_id,
                "method": request.method,
                "path": path,
                "status_code": response.status_code,
                "duration_ms": duration_ms,
                "actor_role": principal.role.value,
            },
        )
        return response

    # Register CORSMiddleware AFTER security_and_logging_middleware so it wraps outermost and attaches
    # Access-Control-Allow-Origin headers consistently to 200 responses AND 401/403/429 error responses.
    app.add_middleware(
        CORSMiddleware,
        allow_origins=resolved_settings.cors_origins,
        allow_credentials=True,
        allow_methods=["GET", "POST", "PUT", "PATCH", "DELETE", "OPTIONS"],
        allow_headers=[
            "Authorization",
            "Content-Type",
            "X-Request-ID",
            "X-CIF-API-Key",
            "X-CIF-CSRF-Token",
        ],
    )

    @app.exception_handler(CIFError)
    async def cif_error_handler(request: Request, exc: CIFError) -> JSONResponse:
        request_id = getattr(request.state, "request_id", None)
        body = ErrorResponse(
            error_code=exc.error_code,
            message=exc.message,
            details=exc.details,
            request_id=request_id,
        )
        return JSONResponse(status_code=exc.status_code, content=body.model_dump(mode="json"))

    @app.exception_handler(RequestValidationError)
    async def validation_error_handler(request: Request, exc: RequestValidationError) -> JSONResponse:
        request_id = getattr(request.state, "request_id", None)
        sanitized_errors = jsonable_encoder(
            exc.errors(),
            custom_encoder={Exception: lambda err: str(err)},
        )
        body = ErrorResponse(
            error_code="VALIDATION_ERROR",
            message="Request payload failed CIF data contract validation.",
            details=sanitized_errors,
            request_id=request_id,
        )
        return JSONResponse(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            content=body.model_dump(mode="json"),
        )

    @app.exception_handler(Exception)
    async def unhandled_exception_handler(request: Request, exc: Exception) -> JSONResponse:
        request_id = getattr(request.state, "request_id", None)
        logger.exception("Unhandled exception", extra={"request_id": request_id})
        body = ErrorResponse(
            error_code="INTERNAL_SERVER_ERROR",
            message="An unexpected internal server error occurred.",
            details={"type": exc.__class__.__name__},
            request_id=request_id,
        )
        return JSONResponse(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            content=body.model_dump(mode="json"),
        )

    app.include_router(api_v1_router)

    @app.get(
        "/",
        tags=["System & Health"],
        summary="Minimal non-sensitive public API service descriptor",
    )
    def root_index() -> dict[str, str]:
        return {
            "service": resolved_settings.service_name,
            "status": "ok",
            "health": "/health/live",
        }

    @app.head("/", include_in_schema=False)
    def root_index_head() -> dict[str, str]:
        return {
            "service": resolved_settings.service_name,
            "status": "ok",
            "health": "/health/live",
        }

    @app.get(
        "/health",
        response_model=HealthResponse,
        tags=["System & Health"],
        summary="Root health endpoint alias",
    )
    def root_health() -> HealthResponse:
        return HealthResponse(
            status="ok",
            service=resolved_settings.service_name,
            version=resolved_settings.version,
            api_version=resolved_settings.api_version,
            environment=resolved_settings.environment,
            pipeline_stages_registered=len(resolved_registry.stages),
            pipeline_stages_implemented_count=resolved_registry.implemented_stages_count(),
            backend_modules_registered=len(resolved_registry.modules),
            domains_registered=resolved_registry.domains.registered_domains(),
            algorithms_implemented_count=resolved_registry.implemented_algorithms_count(),
            implemented_algorithms_by_stage=resolved_registry.implemented_algorithms_breakdown(),
        )

    @app.get("/health/live", tags=["System & Health"], summary="Root liveness probe alias")
    def root_live() -> dict[str, str]:
        return {"status": "alive"}

    @app.head("/health/live", include_in_schema=False)
    def root_live_head() -> dict[str, str]:
        return {"status": "alive"}

    @app.get("/health/ready", tags=["System & Health"], summary="Root readiness probe alias")
    def root_ready(request: Request) -> dict[str, Any]:
        from cif.api.v1.health import build_readiness_response

        return build_readiness_response(
            settings=resolved_settings,
            registry=resolved_registry,
            principal=getattr(request.state, "principal", None),
        )

    @app.head("/health/ready", include_in_schema=False)
    def root_ready_head(request: Request) -> dict[str, Any]:
        from cif.api.v1.health import build_readiness_response

        return build_readiness_response(
            settings=resolved_settings,
            registry=resolved_registry,
            principal=getattr(request.state, "principal", None),
        )

    app.state.route_matcher = _RouteTemplateMatcher(app.openapi().get("paths", {}))
    return app


def _apply_security_headers(
    response: Any,
    request_id: str,
    settings: CIFSettings,
    *,
    no_store: bool = False,
) -> None:
    response.headers["X-Request-ID"] = request_id
    response.headers["X-CIF-API-Version"] = settings.api_version
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["X-Frame-Options"] = "DENY"
    response.headers["Referrer-Policy"] = "strict-origin-when-cross-origin"
    response.headers["Permissions-Policy"] = "camera=(), microphone=(), geolocation=()"
    response.headers["Content-Security-Policy"] = (
        "default-src 'self'; frame-ancestors 'none'; object-src 'none'; base-uri 'self'"
    )
    if no_store:
        response.headers["Cache-Control"] = "no-store"
    if settings.environment.strip().lower() == "production":
        response.headers["Strict-Transport-Security"] = "max-age=31536000; includeSubDomains"


app = create_app()
