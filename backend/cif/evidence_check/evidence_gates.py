"""Transparent Rule-Based Evidence Gate Engine (Stage 11, Section 13).

Explicit precedence rules (ZERO arbitrary numerical robustness score):
1. No evaluable findings -> NOT_EVALUABLE.
2. Any CONTRADICTORY_EVIDENCE finding (e.g., failed placebo test, sign reversal across valid
   adjustment sets/estimators/specifications, or critical Stage 10 reliability failure) -> CONTRADICTORY_EVIDENCE.
3. Else any SENSITIVE_TO_ASSUMPTIONS finding (e.g., fragile RV_q, low Rosenbaum Gamma*,
   unoriented CPDAG changing adjustment sets, large magnitude drift) -> SENSITIVE_TO_ASSUMPTIONS.
4. Else any INSUFFICIENT_EVIDENCE or NOT_EVALUABLE finding (or missing required dimensions) -> INSUFFICIENT_EVIDENCE.
   (Missing tests NEVER count as passing.)
5. Else any SUPPORTS_WITH_CAVEATS finding -> SUPPORTS_WITH_CAVEATS.
6. Else all evaluated findings support robustness within scope -> SUPPORTS_ROBUSTNESS_WITHIN_SCOPE.
"""

from __future__ import annotations

from cif.schemas.evidence import EvidenceFinding, EvidenceStatus


class EvidenceGateEngine:
    """Evaluates multi-dimensional Stage 11 findings via transparent worst-case precedence rules."""

    ASSESSMENT_RULE_DESCRIPTION = (
        "Explicit worst-case precedence rule (zero unexplained numerical robustness score): "
        "any 'contradictory_evidence' -> contradictory_evidence (includes failed placebo tests, sign flips, "
        "and critical Stage 10 reliability failures); else any 'sensitive_to_assumptions' -> sensitive_to_assumptions; "
        "else any 'insufficient_evidence' or 'not_evaluable' (or missing tests) -> insufficient_evidence; "
        "else any 'supports_with_caveats' -> supports_with_caveats; else 'supports_robustness_within_scope'."
    )

    @classmethod
    def assess(
        cls,
        findings: list[EvidenceFinding],
        *,
        missing_required_dimensions: list[str] | None = None,
    ) -> tuple[EvidenceStatus, list[str]]:
        failed_tests: list[str] = []
        if not findings:
            return EvidenceStatus.NOT_EVALUABLE, ["No evaluable evidence findings were produced."]

        statuses = [f.status for f in findings]

        contradictory = [f for f in findings if f.status == EvidenceStatus.CONTRADICTORY_EVIDENCE]
        if contradictory:
            for f in contradictory:
                failed_tests.append(f"[CONTRADICTORY:{f.dimension}/{f.test_or_method}] {f.interpretation}")
            return EvidenceStatus.CONTRADICTORY_EVIDENCE, failed_tests

        sensitive = [f for f in findings if f.status == EvidenceStatus.SENSITIVE_TO_ASSUMPTIONS]
        if sensitive:
            for f in sensitive:
                failed_tests.append(f"[SENSITIVE:{f.dimension}/{f.test_or_method}] {f.interpretation}")
            return EvidenceStatus.SENSITIVE_TO_ASSUMPTIONS, failed_tests

        insufficient = [
            f
            for f in findings
            if f.status in (EvidenceStatus.INSUFFICIENT_EVIDENCE, EvidenceStatus.NOT_EVALUABLE)
        ]
        if insufficient or missing_required_dimensions:
            for f in insufficient:
                failed_tests.append(f"[{f.status.value.upper()}:{f.dimension}] {f.interpretation}")
            for dim in missing_required_dimensions or []:
                failed_tests.append(f"[MISSING_DIMENSION:{dim}] Required evidence check was not performed.")
            if all(s == EvidenceStatus.NOT_EVALUABLE for s in statuses):
                return EvidenceStatus.NOT_EVALUABLE, failed_tests
            return EvidenceStatus.INSUFFICIENT_EVIDENCE, failed_tests

        if any(s == EvidenceStatus.SUPPORTS_WITH_CAVEATS for s in statuses):
            return EvidenceStatus.SUPPORTS_WITH_CAVEATS, failed_tests

        return EvidenceStatus.SUPPORTS_ROBUSTNESS_WITHIN_SCOPE, failed_tests
