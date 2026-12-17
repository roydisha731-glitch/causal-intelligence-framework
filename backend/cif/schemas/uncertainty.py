"""Uncertainty quantification and reliability diagnostic contracts (Stage 10)."""

from __future__ import annotations

from enum import Enum

from pydantic import BaseModel, ConfigDict, Field, model_validator


class ReliabilityGrade(str, Enum):
    """Qualitative reliability tier synthesized from quantitative diagnostics."""

    HIGH = "high"
    MODERATE = "moderate"
    LOW = "low"
    INSUFFICIENT = "insufficient"


class UncertaintyInterval(BaseModel):
    """Confidence, credible, or conformal prediction interval."""

    model_config = ConfigDict(extra="forbid")

    lower: float = Field(..., description="Lower bound of the uncertainty interval.")
    upper: float = Field(..., description="Upper bound of the uncertainty interval.")
    confidence_level: float = Field(
        default=0.95,
        gt=0.0,
        lt=1.0,
        description="Nominal coverage probability (e.g., 0.95).",
    )
    method: str = Field(
        ...,
        min_length=1,
        description="Interval construction method (e.g., 'bootstrap', 'conformal', 'influence_function').",
    )

    @model_validator(mode="after")
    def validate_bounds(self) -> UncertaintyInterval:
        if self.lower > self.upper:
            raise ValueError("UncertaintyInterval lower bound cannot exceed upper bound.")
        return self


class UncertaintyInformation(BaseModel):
    """Comprehensive uncertainty and reliability summary for predictive or causal outputs."""

    model_config = ConfigDict(extra="forbid")

    epistemic_uncertainty: float | None = Field(
        default=None,
        ge=0.0,
        description="Reducible model/structural uncertainty estimate.",
    )
    aleatoric_uncertainty: float | None = Field(
        default=None,
        ge=0.0,
        description="Irreducible outcome noise estimate.",
    )
    interval: UncertaintyInterval | None = Field(
        default=None,
        description="Primary uncertainty interval for the estimate or prediction.",
    )
    effective_sample_size: int | None = Field(
        default=None,
        ge=0,
        description="Effective sample size after weighting/matching or explicit missing-data handling.",
    )
    overlap_positivity_score: float | None = Field(
        default=None,
        ge=0.0,
        le=1.0,
        description="Positivity/common-support diagnostic score in [0, 1] for causal tasks.",
    )
    sensitivity_gamma: float | None = Field(
        default=None,
        ge=1.0,
        description="Rosenbaum/unobserved-confounding sensitivity threshold (>= 1.0).",
    )
    calibration_error: float | None = Field(
        default=None,
        ge=0.0,
        description="Expected calibration error (ECE) or equivalent calibration diagnostic.",
    )
    reliability_grade: ReliabilityGrade = Field(
        default=ReliabilityGrade.INSUFFICIENT,
        description="Overall reliability classification.",
    )
    warnings: list[str] = Field(
        default_factory=list,
        description="Explicit diagnostic warnings (e.g., positivity violation, high missingness, distribution shift).",
    )
