"""Domain-neutral structured exceptions for the Causal Intelligence Framework."""

from __future__ import annotations

from typing import Any


class CIFError(Exception):
    """Base exception for all CIF backend errors."""

    def __init__(
        self,
        message: str,
        *,
        error_code: str = "CIF_INTERNAL_ERROR",
        status_code: int = 500,
        details: Any = None,
    ) -> None:
        super().__init__(message)
        self.message = message
        self.error_code = error_code
        self.status_code = status_code
        self.details = details


class NotImplementedStageError(CIFError):
    """Raised when a Phase 1 placeholder module's algorithmic execution is invoked.

    CIF strictly refuses to fabricate analytical results for unimplemented modules.
    """

    def __init__(
        self,
        module_id: str,
        operation: str,
        planned_phase: str = "Phase 2+",
    ) -> None:
        super().__init__(
            message=(
                f"Module '{module_id}' operation '{operation}' is an interface placeholder in Phase 1 "
                f"and is scheduled for {planned_phase}. CIF will not return fabricated outputs."
            ),
            error_code="STAGE_NOT_IMPLEMENTED",
            status_code=501,
            details={
                "module_id": module_id,
                "operation": operation,
                "planned_phase": planned_phase,
                "algorithmic_capabilities_implemented": False,
            },
        )


class DomainAdapterNotFoundError(CIFError):
    """Raised when a requested domain adapter is not registered."""

    def __init__(self, domain: str) -> None:
        super().__init__(
            message=f"No domain adapter registered for domain '{domain}'.",
            error_code="DOMAIN_ADAPTER_NOT_FOUND",
            status_code=404,
            details={"domain": domain},
        )


class ResourceNotFoundError(CIFError):
    """Raised when a requested pipeline module, dataset, or experiment is not found."""

    def __init__(self, resource_type: str, resource_id: str) -> None:
        super().__init__(
            message=f"{resource_type} '{resource_id}' was not found.",
            error_code="RESOURCE_NOT_FOUND",
            status_code=404,
            details={"resource_type": resource_type, "resource_id": resource_id},
        )


class UnsupportedFileFormatError(CIFError):
    """Raised when an uploaded file has an unsupported format or extension."""

    def __init__(self, filename: str, supported_extensions: list[str]) -> None:
        super().__init__(
            message=(
                f"Unsupported file format for '{filename}'. "
                f"Supported formats: {', '.join(supported_extensions)}."
            ),
            error_code="UNSUPPORTED_FILE_FORMAT",
            status_code=400,
            details={"filename": filename, "supported_extensions": supported_extensions},
        )


class FileSizeLimitError(CIFError):
    """Raised when an uploaded file is empty or exceeds configured size limits."""

    def __init__(self, message: str, size_bytes: int, max_size_bytes: int) -> None:
        super().__init__(
            message=message,
            error_code="FILE_SIZE_LIMIT_ERROR",
            status_code=413 if size_bytes > max_size_bytes else 400,
            details={"size_bytes": size_bytes, "max_size_bytes": max_size_bytes},
        )


class DataIngestionError(CIFError):
    """Raised when parsing or inspecting an uploaded dataset fails."""

    def __init__(self, message: str, details: Any = None) -> None:
        super().__init__(
            message=message,
            error_code="DATA_INGESTION_ERROR",
            status_code=400,
            details=details,
        )


class UnsupportedPreprocessingOperationError(CIFError):
    """Raised when a requested preprocessing step is unsupported, invalid, or violates causal role protection."""

    def __init__(self, message: str, details: Any = None) -> None:
        super().__init__(
            message=message,
            error_code="UNSUPPORTED_PREPROCESSING_OPERATION",
            status_code=400,
            details=details,
        )


class PredictiveValidationError(CIFError):
    """Raised when a dataset or task configuration fails pre-training predictive validation."""

    def __init__(self, message: str, details: Any = None) -> None:
        super().__init__(
            message=message,
            error_code="PREDICTIVE_VALIDATION_ERROR",
            status_code=400,
            details=details,
        )


class PredictiveTrainingError(CIFError):
    """Raised when model fitting or evaluation encounters an execution error."""

    def __init__(self, message: str, details: Any = None) -> None:
        super().__init__(
            message=message,
            error_code="PREDICTIVE_TRAINING_ERROR",
            status_code=400,
            details=details,
        )


class PredictiveInputValidationError(CIFError):
    """Raised when single or batch prediction inputs fail schema or feature validation."""

    def __init__(self, message: str, details: Any = None) -> None:
        super().__init__(
            message=message,
            error_code="PREDICTIVE_INPUT_VALIDATION_ERROR",
            status_code=400,
            details=details,
        )


class ModelVersionConflictError(CIFError):
    """Raised if attempting to overwrite an already persisted model version artifact."""

    def __init__(self, model_id: str, model_version: str) -> None:
        super().__init__(
            message=f"Model '{model_id}' version '{model_version}' already exists and cannot be overwritten.",
            error_code="MODEL_VERSION_CONFLICT",
            status_code=409,
            details={"model_id": model_id, "model_version": model_version},
        )


class CausalDiscoveryValidationError(CIFError):
    """Raised when dataset, variable selection, or domain constraints fail discovery validation."""

    def __init__(self, message: str, details: Any = None) -> None:
        super().__init__(
            message=message,
            error_code="CAUSAL_DISCOVERY_VALIDATION_ERROR",
            status_code=400,
            details=details,
        )


class CausalDiscoveryExecutionError(CIFError):
    """Raised when a causal discovery algorithm fails or encounters an unsupported data condition."""

    def __init__(self, message: str, details: Any = None) -> None:
        super().__init__(
            message=message,
            error_code="CAUSAL_DISCOVERY_EXECUTION_ERROR",
            status_code=400,
            details=details,
        )


class CausalGraphValidationError(CIFError):
    """Raised when a causal graph fails structural validation."""

    def __init__(self, message: str, details: Any = None) -> None:
        super().__init__(
            message=message,
            error_code="CAUSAL_GRAPH_VALIDATION_ERROR",
            status_code=400,
            details=details,
        )


class CausalIdentificationValidationError(CIFError):
    """Raised when a causal query fails pre-identification validation."""

    def __init__(self, message: str, details: Any = None) -> None:
        super().__init__(
            message=message,
            error_code="CAUSAL_IDENTIFICATION_VALIDATION_ERROR",
            status_code=400,
            details=details,
        )


class CausalEstimationValidationError(CIFError):
    """Raised when an estimation configuration fails pre-estimation validation."""

    def __init__(self, message: str, details: Any = None) -> None:
        super().__init__(
            message=message,
            error_code="CAUSAL_ESTIMATION_VALIDATION_ERROR",
            status_code=400,
            details=details,
        )


class CausalEstimationRefusedError(CIFError):
    """Raised when the system refuses to produce a causal estimate (unidentified or severe positivity violation)."""

    def __init__(self, message: str, details: Any = None) -> None:
        super().__init__(
            message=message,
            error_code="CAUSAL_ESTIMATION_REFUSED",
            status_code=422,
            details=details,
        )


class CausalEstimationExecutionError(CIFError):
    """Raised when a causal effect estimator encounters a numerical or runtime execution error."""

    def __init__(self, message: str, details: Any = None) -> None:
        super().__init__(
            message=message,
            error_code="CAUSAL_ESTIMATION_EXECUTION_ERROR",
            status_code=400,
            details=details,
        )


class CounterfactualValidationError(CIFError):
    """Raised when an SCM, intervention, or counterfactual request is malformed or fails validation."""

    def __init__(self, message: str, details: Any = None) -> None:
        super().__init__(
            message=message,
            error_code="COUNTERFACTUAL_VALIDATION_ERROR",
            status_code=400,
            details=details,
        )


class CounterfactualRefusedError(CIFError):
    """Raised when an SCM, intervention, or counterfactual is scientifically ineligible, unsupported, or non-identifiable."""

    def __init__(self, message: str, details: Any = None) -> None:
        super().__init__(
            message=message,
            error_code="COUNTERFACTUAL_EXECUTION_REFUSED",
            status_code=422,
            details=details,
        )


class CounterfactualExecutionError(CIFError):
    """Raised when structural equation fitting or counterfactual propagation encounters a runtime error."""

    def __init__(self, message: str, details: Any = None) -> None:
        super().__init__(
            message=message,
            error_code="COUNTERFACTUAL_EXECUTION_ERROR",
            status_code=400,
            details=details,
        )


class ExplainabilityValidationError(CIFError):
    """Raised when an explainability request is malformed or fails input validation."""

    def __init__(self, message: str, details: Any = None) -> None:
        super().__init__(
            message=message,
            error_code="EXPLAINABILITY_VALIDATION_ERROR",
            status_code=400,
            details=details,
        )


class ExplainabilityRefusedError(CIFError):
    """Raised when an explanation is unsupported for the model/graph or scientifically ineligible."""

    def __init__(self, message: str, details: Any = None) -> None:
        super().__init__(
            message=message,
            error_code="EXPLAINABILITY_EXECUTION_REFUSED",
            status_code=422,
            details=details,
        )


class ExplainabilityExecutionError(CIFError):
    """Raised when computing an explanation encounters an unexpected numerical/runtime failure."""

    def __init__(self, message: str, details: Any = None) -> None:
        super().__init__(
            message=message,
            error_code="EXPLAINABILITY_EXECUTION_ERROR",
            status_code=400,
            details=details,
        )


class ReliabilityValidationError(CIFError):
    """Raised when a reliability evaluation request fails schema, label, or artifact validation."""

    def __init__(self, message: str, details: Any = None) -> None:
        super().__init__(
            message=message,
            error_code="RELIABILITY_VALIDATION_ERROR",
            status_code=400,
            details=details,
        )


class ReliabilityRefusedError(CIFError):
    """Raised when a reliability assessment is scientifically ineligible or cannot be defensibly computed."""

    def __init__(self, message: str, details: Any = None) -> None:
        super().__init__(
            message=message,
            error_code="RELIABILITY_EVALUATION_REFUSED",
            status_code=422,
            details=details,
        )


class ReliabilityExecutionError(CIFError):
    """Raised when reliability computation or persistence encounters a runtime error."""

    def __init__(self, message: str, details: Any = None) -> None:
        super().__init__(
            message=message,
            error_code="RELIABILITY_EXECUTION_ERROR",
            status_code=400,
            details=details,
        )


class EvidenceValidationError(CIFError):
    """Raised when an evidence or robustness check request fails input or contract validation."""

    def __init__(self, message: str, details: Any = None) -> None:
        super().__init__(
            message=message,
            error_code="EVIDENCE_VALIDATION_ERROR",
            status_code=400,
            details=details,
        )


class EvidenceRefusedError(CIFError):
    """Raised when a refutation, sensitivity, E-value, or Rosenbaum test is mathematically ineligible or refused."""

    def __init__(self, message: str, details: Any = None) -> None:
        super().__init__(
            message=message,
            error_code="EVIDENCE_CHECK_REFUSED",
            status_code=422,
            details=details,
        )


class EvidenceExecutionError(CIFError):
    """Raised when computing or persisting a Stage 11 evidence artifact fails unexpectedly."""

    def __init__(self, message: str, details: Any = None) -> None:
        super().__init__(
            message=message,
            error_code="EVIDENCE_EXECUTION_ERROR",
            status_code=400,
            details=details,
        )


class DecisionValidationError(CIFError):
    """Raised when a Stage 12 decision specification fails schema, option, or domain validation."""

    def __init__(self, message: str, details: Any = None) -> None:
        super().__init__(
            message=message,
            error_code="DECISION_VALIDATION_ERROR",
            status_code=400,
            details=details,
        )


class DecisionRefusedError(CIFError):
    """Raised when a Stage 12 decision evaluation or optimization is infeasible or scientifically unsupported."""

    def __init__(self, message: str, details: Any = None) -> None:
        super().__init__(
            message=message,
            error_code="DECISION_REFUSED",
            status_code=422,
            details=details,
        )


class AbstentionBlockedError(CIFError):
    """Raised when Stage 14 recommendation generation is blocked by Stage 13 abstention gates."""

    def __init__(self, message: str, details: Any = None) -> None:
        super().__init__(
            message=message,
            error_code="RECOMMENDATION_BLOCKED_BY_ABSTENTION",
            status_code=422,
            details=details,
        )


class RecommendationValidationError(CIFError):
    """Raised when a Stage 14 recommendation request fails validation or references missing artifacts."""

    def __init__(self, message: str, details: Any = None) -> None:
        super().__init__(
            message=message,
            error_code="RECOMMENDATION_VALIDATION_ERROR",
            status_code=400,
            details=details,
        )


class MonitoringValidationError(CIFError):
    """Raised when a Stage 15 feedback, outcome, monitoring, or reassessment payload fails validation."""

    def __init__(self, message: str, details: Any = None) -> None:
        super().__init__(
            message=message,
            error_code="MONITORING_VALIDATION_ERROR",
            status_code=400,
            details=details,
        )
