"""Diagnostics Builder for Stage 11 Evidence & Robustness Check."""

from __future__ import annotations

from cif.schemas.evidence import EvidenceDiagnosticsReport, EvidenceFinding, EvidenceStatus


class EvidenceDiagnosticsBuilder:
    """Summarizes evaluated vs. missing evidence dimensions, failed checks, sign flips, and Stage 10 warnings."""

    CORE_DIMENSIONS = [
        "refutation_tests",
        "unmeasured_confounding_sensitivity",
        "adjustment_set_robustness",
        "estimator_robustness",
        "graph_robustness",
        "specification_robustness",
        "data_support_reliability",
    ]

    @classmethod
    def build(
        cls,
        findings: list[EvidenceFinding],
        failed_tests: list[str],
        *,
        expected_dimensions: list[str] | None = None,
        sign_flip_detected: bool = False,
        stage10_warnings: list[str] | None = None,
        extra_notes: list[str] | None = None,
    ) -> EvidenceDiagnosticsReport:
        evaluated = sorted({f.dimension for f in findings})
        expected = expected_dimensions if expected_dimensions is not None else evaluated
        missing = [d for d in expected if d not in evaluated]
        critical_count = sum(1 for f in findings if f.severity == "critical")
        warning_count = sum(1 for f in findings if f.severity == "warning")

        notes = list(extra_notes or [])
        notes.append(
            f"Evaluated {len(evaluated)} evidence dimension(s); {len(missing)} dimension(s) not evaluated; "
            f"{critical_count} critical, {warning_count} warning finding(s)."
        )
        if any(f.status == EvidenceStatus.INSUFFICIENT_EVIDENCE for f in findings):
            notes.append("Missing or incomplete evidence checks are explicitly reported and never treated as passing.")

        return EvidenceDiagnosticsReport(
            dimensions_evaluated=evaluated,
            dimensions_missing=missing,
            failed_tests=list(failed_tests),
            sign_flip_detected=sign_flip_detected,
            stage10_reliability_warnings_propagated=list(stage10_warnings or []),
            critical_count=critical_count,
            warning_count=warning_count,
            quality_notes=notes,
        )
