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
