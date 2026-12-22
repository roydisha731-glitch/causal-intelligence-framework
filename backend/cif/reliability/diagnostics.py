"""Structured Diagnostics Builder for Stage 10 Reliability Evaluations."""

from __future__ import annotations

from cif.schemas.reliability import (
    ReliabilityDiagnosticsReport,
    ReliabilityFinding,
    ReliabilityGateStatus,
)


class ReliabilityDiagnosticsBuilder:
    """Summarizes evaluated/missing dimensions, critical/warning counts, and abstention signals."""

    ALL_CORE_DIMENSIONS = [
        "predictive_reliability",
        "predictive_calibration",
        "predictive_uncertainty",
        "causal_identification",
        "causal_overlap_positivity",
        "causal_sample_support_weights",
        "causal_covariate_balance",
        "scm_structural_fit",
        "counterfactual_reliability",
        "distribution_shift",
    ]

    @classmethod
    def build(
        cls,
        findings: list[ReliabilityFinding],
        abstention_signals: list[str],
        *,
        expected_dimensions: list[str] | None = None,
        extra_notes: list[str] | None = None,
    ) -> ReliabilityDiagnosticsReport:
        evaluated = sorted({f.dimension for f in findings})
        expected = expected_dimensions if expected_dimensions is not None else evaluated
        not_evaluated = [d for d in expected if d not in evaluated]

        critical_count = sum(1 for f in findings if f.severity == "critical")
        warning_count = sum(1 for f in findings if f.severity == "warning")
        missing_flags = [
            f"{f.dimension}: {f.reason}"
            for f in findings
            if f.status in (ReliabilityGateStatus.INSUFFICIENT_EVIDENCE, ReliabilityGateStatus.NOT_EVALUABLE)
        ] + [f"Dimension '{d}' was not evaluated." for d in not_evaluated]

        notes = list(extra_notes or [])
        notes.append(
            f"Evaluated {len(evaluated)} dimension(s): {critical_count} critical finding(s), {warning_count} warning(s)."
        )
        return ReliabilityDiagnosticsReport(
            dimensions_evaluated=evaluated,
            dimensions_not_evaluated=not_evaluated,
            critical_failure_count=critical_count,
            warning_count=warning_count,
            missing_evidence_flags=missing_flags,
            abstention_signals=list(abstention_signals),
            quality_notes=notes,
        )
