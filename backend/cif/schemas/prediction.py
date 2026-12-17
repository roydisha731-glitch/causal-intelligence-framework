"""Predictive Intelligence Engine output contracts (Stage 3).

Strict scientific guardrail:
Predictive outputs are structurally locked to `EpistemicStatus.ASSOCIATIONAL_ONLY`
and `causal_interpretation_allowed = False`. Statistical association never proves causation.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from cif.schemas.common import EpistemicStatus, ProvenanceRecord
from cif.schemas.uncertainty import UncertaintyInformation


class PredictionResult(BaseModel):
    """Typed output contract for the Predictive Intelligence Engine (Stage 3)."""

    model_config = ConfigDict(extra="forbid")

    prediction_id: str = Field(..., min_length=1)
    model_id: str = Field(..., min_length=1)
    dataset_id: str = Field(..., min_length=1)
    target_variable: str = Field(..., min_length=1)
    epistemic_status: Literal[EpistemicStatus.ASSOCIATIONAL_ONLY] = Field(
        default=EpistemicStatus.ASSOCIATIONAL_ONLY,
        description="Locked to associational_only: predictive outputs cannot claim causal validity.",
    )
    causal_interpretation_allowed: Literal[False] = Field(
        default=False,
        description="Hard contract invariant preventing downstream causal misinterpretation of predictions.",
    )
    point_estimate: float | str | None = Field(
        default=None,
        description="Predicted value or class label when produced by an implemented model.",
    )
    predicted_probabilities: dict[str, float] | None = Field(
        default=None,
        description="Optional calibrated class probabilities.",
    )
    calibration_status: str = Field(
        default="unverified",
        description="Calibration audit status (e.g., 'unverified', 'calibrated', 'miscalibrated').",
    )
    uncertainty: UncertaintyInformation | None = Field(
        default=None,
        description="Associated predictive uncertainty metrics.",
    )
    feature_attributions: dict[str, float] | None = Field(
        default=None,
        description="Associational feature attributions (explicitly non-causal).",
    )
    warnings: list[str] = Field(
        default_factory=lambda: [
            "Associational prediction only: do not interpret feature weights or risk scores as causal intervention effects."
        ]
    )
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    provenance: ProvenanceRecord
    extra_metadata: dict[str, Any] = Field(default_factory=dict)
