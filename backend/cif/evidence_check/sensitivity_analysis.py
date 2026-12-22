"""Sensitivity Analysis Orchestrator (Stage 11, Sections 6-8).

Coordinates:
- Cinelli-Hazlett Partial R^2 OVB sensitivity
- VanderWeele-Ding E-values (eligible ratio/RD measures only)
- Rosenbaum hidden-bias bounds (valid matched pairs only)
"""

from __future__ import annotations

from typing import Any

from cif.evidence_check.e_value import EValueCalculator
from cif.evidence_check.rosenbaum_bounds import RosenbaumBoundsAnalyzer
from cif.evidence_check.unmeasured_confounding import UnmeasuredConfoundingAnalyzer
from cif.schemas.causal_estimation import EstimationResultRecord
from cif.schemas.evidence import (
    EValueRequest,
    EvidenceFinding,
    RosenbaumBoundsRequest,
    UnmeasuredConfoundingRequest,
)


class SensitivityAnalysisOrchestrator:
    """Thin coordinator uniting Stage 11 sensitivity analysis engines."""

    def __init__(
        self,
        ovb: UnmeasuredConfoundingAnalyzer | None = None,
        e_value: EValueCalculator | None = None,
        rosenbaum: RosenbaumBoundsAnalyzer | None = None,
    ) -> None:
        self._ovb = ovb or UnmeasuredConfoundingAnalyzer()
        self._e_value = e_value or EValueCalculator()
        self._rosenbaum = rosenbaum or RosenbaumBoundsAnalyzer()

    def run_unmeasured_confounding(
        self,
        request: UnmeasuredConfoundingRequest,
        estimation: EstimationResultRecord,
    ) -> tuple[dict[str, Any], EvidenceFinding, list[str]]:
        return self._ovb.analyze(request, estimation)

    def run_e_value(
        self, request: EValueRequest
    ) -> tuple[dict[str, Any], EvidenceFinding, list[str]]:
        return self._e_value.calculate(request)

    def run_rosenbaum(
        self, request: RosenbaumBoundsRequest
    ) -> tuple[dict[str, Any], EvidenceFinding, list[str]]:
        return self._rosenbaum.analyze(request)
