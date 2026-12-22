"""FastAPI application entry point for the Causal Intelligence Framework (CIF)."""

from __future__ import annotations

import time
import uuid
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


def create_app(
    settings: CIFSettings | None = None,
    registry: CIFRegistry | None = None,
) -> FastAPI:
    """Application factory producing a configured, testable CIF FastAPI instance."""
    resolved_settings = settings or get_settings()
    resolved_registry = registry or create_default_registry(
        raw_storage_dir=resolved_settings.repo_root / "data" / "raw",
        processed_storage_dir=resolved_settings.repo_root / "data" / "processed",
        models_storage_dir=resolved_settings.repo_root / "models",
        discovery_storage_dir=resolved_settings.repo_root / "experiments" / "runs" / "causal_discovery",
        identification_storage_dir=resolved_settings.repo_root / "experiments" / "runs" / "causal_identification",
        estimation_storage_dir=resolved_settings.repo_root / "experiments" / "runs" / "causal_estimation",
        counterfactual_storage_dir=resolved_settings.repo_root / "experiments" / "runs" / "counterfactual",
        explainability_storage_dir=resolved_settings.repo_root / "experiments" / "runs" / "explainability",
        reliability_storage_dir=resolved_settings.repo_root / "experiments" / "runs" / "reliability",
        evidence_storage_dir=resolved_settings.repo_root / "experiments" / "runs" / "evidence",
        decisions_storage_dir=resolved_settings.repo_root / "experiments" / "runs" / "decisions",
        abstention_storage_dir=resolved_settings.repo_root / "experiments" / "runs" / "abstention",
        recommendations_storage_dir=resolved_settings.repo_root / "experiments" / "runs" / "recommendations",
        monitoring_storage_dir=resolved_settings.repo_root / "experiments" / "runs" / "monitoring",
        max_upload_size_bytes=resolved_settings.max_upload_size_bytes,
        allowed_upload_extensions=resolved_settings.allowed_upload_extensions,
    )

    configure_logging(
        level=resolved_settings.log_level,
        json_format=resolved_settings.json_logging,
    )
    logger = get_logger("api")

    app = FastAPI(
        title=resolved_settings.service_name,
        version=resolved_settings.version,
        description=(
            "Beyond Predictive Analytics: A Causal Intelligence Framework for Reliable and Explainable "
            "AI-Driven Decision Science. Phase 1 provides typed common data contracts, modular 15-stage "
            "pipeline interfaces, multi-domain adapters, and verifiable API infrastructure."
        ),
        docs_url="/docs",
        redoc_url="/redoc",
        openapi_url="/openapi.json",
    )

    app.state.settings = resolved_settings
    app.state.registry = resolved_registry

    app.add_middleware(
        CORSMiddleware,
        allow_origins=resolved_settings.cors_origins,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.middleware("http")
    async def request_logging_middleware(request: Request, call_next: Any) -> Any:
        request_id = request.headers.get("X-Request-ID") or uuid.uuid4().hex
        request.state.request_id = request_id
        start = time.perf_counter()
        response = await call_next(request)
        duration_ms = round((time.perf_counter() - start) * 1000.0, 2)
        response.headers["X-Request-ID"] = request_id
        response.headers["X-CIF-API-Version"] = resolved_settings.api_version
        logger.info(
            "HTTP request handled",
            extra={
                "request_id": request_id,
                "method": request.method,
                "path": request.url.path,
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

    return app


app = create_app()
