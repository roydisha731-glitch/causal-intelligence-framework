"""FastAPI application entry point for the Causal Intelligence Framework (CIF)."""

from __future__ import annotations

import hmac
import time
import uuid
from collections import defaultdict, deque
from typing import Any

from fastapi import FastAPI, Request, status
from fastapi.encoders import jsonable_encoder
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from cif.api.v1 import api_v1_router
from cif.core.config import CIFSettings, get_settings
from cif.core.exceptions import CIFError
from cif.core.logging import configure_logging, get_logger
from cif.core.registry import CIFRegistry, create_default_registry
from cif.schemas.pipeline import ErrorResponse, HealthResponse

_PUBLIC_HEALTH_PATHS = frozenset(
    {"/health", "/health/live", "/health/ready", "/api/v1/health", "/api/v1/health/live", "/api/v1/health/ready"}
)


def _extract_request_token(request: Request) -> str | None:
    auth_header = request.headers.get("Authorization")
    if auth_header:
        parts = auth_header.strip().split(" ", 1)
        if len(parts) == 2 and parts[0].lower() == "bearer" and parts[1].strip():
            return parts[1].strip()
    api_key = request.headers.get("X-CIF-API-Key")
    if api_key and api_key.strip():
        return api_key.strip()
    return None


def create_app(
    settings: CIFSettings | None = None,
    registry: CIFRegistry | None = None,
) -> FastAPI:
    """Application factory producing a configured, hardened, testable CIF FastAPI instance."""
    resolved_settings = settings or get_settings()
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

    # Sliding-window per-IP rate limiter state (active only when CIF_RATE_LIMIT_PER_MINUTE > 0)
    rate_buckets: dict[str, deque[float]] = defaultdict(deque)

    app.add_middleware(
        CORSMiddleware,
        allow_origins=resolved_settings.cors_origins,
        allow_credentials=True,
        allow_methods=["GET", "POST", "PUT", "PATCH", "DELETE", "OPTIONS"],
        allow_headers=["Authorization", "Content-Type", "X-Request-ID", "X-CIF-API-Key"],
    )

    @app.middleware("http")
    async def security_and_logging_middleware(request: Request, call_next: Any) -> Any:
        request_id = request.headers.get("X-Request-ID") or uuid.uuid4().hex
        request.state.request_id = request_id
        start = time.perf_counter()
        path = request.url.path

        # 1. Optional rate limiting (health probes exempt)
        if (
            resolved_settings.rate_limit_per_minute > 0
            and request.method != "OPTIONS"
            and path not in _PUBLIC_HEALTH_PATHS
        ):
            client_ip = (
                request.headers.get("X-Forwarded-For", "").split(",")[0].strip()
                or (request.client.host if request.client else "unknown")
            )
            now = time.monotonic()
            bucket = rate_buckets[client_ip]
            cutoff = now - 60.0
            while bucket and bucket[0] < cutoff:
                bucket.popleft()
            if len(bucket) >= resolved_settings.rate_limit_per_minute:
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
                _apply_security_headers(resp, request_id, resolved_settings)
                return resp
            bucket.append(now)

        # 2. Optional Bearer / X-CIF-API-Key authentication (health probes & CORS preflight exempt)
        if (
            resolved_settings.auth_enabled
            and request.method != "OPTIONS"
            and path not in _PUBLIC_HEALTH_PATHS
        ):
            expected_token = resolved_settings.api_access_token
            supplied_token = _extract_request_token(request)
            if (
                not expected_token
                or not supplied_token
                or not hmac.compare_digest(supplied_token, expected_token)
            ):
                body = ErrorResponse(
                    error_code="UNAUTHORIZED",
                    message="Valid authentication credentials are required to access this CIF endpoint.",
                    details={"scheme": "Bearer or X-CIF-API-Key"},
                    request_id=request_id,
                )
                resp = JSONResponse(
                    status_code=status.HTTP_401_UNAUTHORIZED,
                    content=body.model_dump(mode="json"),
                    headers={"WWW-Authenticate": "Bearer"},
                )
                _apply_security_headers(resp, request_id, resolved_settings)
                return resp

        response = await call_next(request)
        duration_ms = round((time.perf_counter() - start) * 1000.0, 2)
        _apply_security_headers(response, request_id, resolved_settings)
        logger.info(
            "HTTP request handled",
            extra={
                "request_id": request_id,
                "method": request.method,
                "path": path,
                "status_code": response.status_code,
                "duration_ms": duration_ms,
            },
        )
        return response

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

    @app.get("/health/ready", tags=["System & Health"], summary="Root readiness probe alias")
    def root_ready() -> dict[str, Any]:
        from cif.api.v1.health import readiness_probe

        return readiness_probe(settings=resolved_settings, registry=resolved_registry)

    return app


def _apply_security_headers(response: Any, request_id: str, settings: CIFSettings) -> None:
    response.headers["X-Request-ID"] = request_id
    response.headers["X-CIF-API-Version"] = settings.api_version
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["X-Frame-Options"] = "DENY"
    response.headers["Referrer-Policy"] = "strict-origin-when-cross-origin"
    response.headers["Permissions-Policy"] = "camera=(), microphone=(), geolocation=()"
    if settings.environment.strip().lower() == "production":
        response.headers["Strict-Transport-Security"] = "max-age=31536000; includeSubDomains"


app = create_app()
