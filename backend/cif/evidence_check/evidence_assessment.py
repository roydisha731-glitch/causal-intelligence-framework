"""Evidence Assessment Orchestrator (Stage 11, Section 13).

Synthesizes separate findings across refutation, sensitivity, adjustment sets, estimators,
graph orientations, specifications, and Stage 10 reliability context using transparent
worst-case precedence rules (NO unexplained numeric score).
"""

from __future__ import annotations

from cif.evidence_check.diagnostics import EvidenceDiagnosticsBuilder
from cif.evidence_check.evidence_gates import EvidenceGateEngine
from cif.schemas.common import EpistemicStatus
from cif.schemas.evidence import (
    EvidenceDiagnosticsReport,
    EvidenceFinding,
    EvidenceStatus,
)


class EvidenceAssessmentOrchestrator:
    """Produces transparent multi-dimensional evidence verdicts and diagnostics."""

    def __init__(
        self,
        gates: EvidenceGateEngine | None = None,
        diagnostics: EvidenceDiagnosticsBuilder | None = None,
    ) -> None:
        self._gates = gates or EvidenceGateEngine()
        self._diagnostics = diagnostics or EvidenceDiagnosticsBuilder()

    def assess(
        self,
        findings: list[EvidenceFinding],
        *,
        expected_dimensions: list[str] | None = None,
        missing_required_dimensions: list[str] | None = None,
        sign_flip_detected: bool = False,
        stage10_warnings: list[str] | None = None,
        extra_notes: list[str] | None = None,
    ) -> tuple[EvidenceStatus, EpistemicStatus, EvidenceDiagnosticsReport]:
        overall_status, failed_tests = self._gates.assess(
            findings,
            missing_required_dimensions=missing_required_dimensions,
        )
        diag = self._diagnostics.build(
            findings,
            failed_tests,
            expected_dimensions=expected_dimensions,
            sign_flip_detected=sign_flip_detected,
            stage10_warnings=stage10_warnings,
            extra_notes=extra_notes,
        )

        if overall_status in (
            EvidenceStatus.CONTRADICTORY_EVIDENCE,
            EvidenceStatus.INSUFFICIENT_EVIDENCE,
            EvidenceStatus.NOT_EVALUABLE,
        ):
            ep = EpistemicStatus.ABSTAINED
        elif overall_status == EvidenceStatus.SUPPORTS_ROBUSTNESS_WITHIN_SCOPE:
            ep = EpistemicStatus.CAUSAL_ROBUST
        else:
            ep = EpistemicStatus.CAUSAL_ESTIMATED_UNVERIFIED

        return overall_status, ep, diag
