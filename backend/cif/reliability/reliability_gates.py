"""Transparent Rule-Based Reliability Gate Engine (Stage 10, Section 11).

Rules (NO unexplained weighted confidence score):
1. If zero evaluable findings exist -> NOT_EVALUABLE.
2. If ANY finding has status == UNRELIABLE (especially critical identification, positivity,
   structural, or severe shift failures) -> UNRELIABLE (strong predictive accuracy NEVER overrides).
3. Else if ANY finding has status == INSUFFICIENT_EVIDENCE or NOT_EVALUABLE -> INSUFFICIENT_EVIDENCE
   (a missing evaluation is NEVER treated as passing).
4. Else if ANY finding has status == RELIABLE_WITH_CAVEATS -> RELIABLE_WITH_CAVEATS.
5. Else (all evaluated dimensions pass within thresholds with no caveats) -> RELIABLE_WITHIN_EVALUATED_SCOPE.
"""

from __future__ import annotations

from cif.schemas.reliability import ReliabilityFinding, ReliabilityGateStatus


class ReliabilityGateEngine:
    """Aggregates individual dimension findings via transparent worst-case precedence rules."""

    DECISION_RULE_DESCRIPTION = (
        "Explicit worst-case precedence rule (zero hidden weights): "
        "any 'unreliable' finding -> unreliable (critical causal/structural/positivity failures "
        "cannot be masked by predictive accuracy); else any 'insufficient_evidence' or 'not_evaluable' "
        "finding -> insufficient_evidence (missing evidence never passes); else any 'reliable_with_caveats' "
        "-> reliable_with_caveats; else 'reliable_within_evaluated_scope'."
    )

    @classmethod
    def evaluate_gate(
        cls,
        findings: list[ReliabilityFinding],
        *,
        missing_required_dimensions: list[str] | None = None,
    ) -> tuple[ReliabilityGateStatus, list[str]]:
        """Determine overall ReliabilityGateStatus and informational abstention signals."""
        abstention_signals: list[str] = []
        if not findings:
            abstention_signals.append(
                "No evaluable reliability findings were produced; evidence is not evaluable."
            )
            return ReliabilityGateStatus.NOT_EVALUABLE, abstention_signals

        statuses = [f.status for f in findings]

        # 1. Critical failure precedence: UNRELIABLE cannot be offset by passing dimensions
        unreliable_findings = [f for f in findings if f.status == ReliabilityGateStatus.UNRELIABLE]
        if unreliable_findings:
            for uf in unreliable_findings:
                abstention_signals.append(
                    f"[UNRELIABLE:{uf.dimension}] {uf.reason}"
                )
            return ReliabilityGateStatus.UNRELIABLE, abstention_signals

        # 2. Missing / insufficient evidence never counts as passing
        insufficient_findings = [
            f
            for f in findings
            if f.status in (ReliabilityGateStatus.INSUFFICIENT_EVIDENCE, ReliabilityGateStatus.NOT_EVALUABLE)
        ]
        if insufficient_findings or missing_required_dimensions:
            for inf in insufficient_findings:
                abstention_signals.append(
                    f"[{inf.status.value.upper()}:{inf.dimension}] {inf.reason}"
                )
            for dim in missing_required_dimensions or []:
                abstention_signals.append(
                    f"[MISSING_DIMENSION:{dim}] Required dimension '{dim}' was not evaluated and cannot be treated as passing."
                )
            if all(s == ReliabilityGateStatus.NOT_EVALUABLE for s in statuses):
                return ReliabilityGateStatus.NOT_EVALUABLE, abstention_signals
            return ReliabilityGateStatus.INSUFFICIENT_EVIDENCE, abstention_signals

        # 3. Caveated reliability
        if any(s == ReliabilityGateStatus.RELIABLE_WITH_CAVEATS for s in statuses):
            return ReliabilityGateStatus.RELIABLE_WITH_CAVEATS, abstention_signals

        # 4. All evaluated dimensions passed within documented scope
        return ReliabilityGateStatus.RELIABLE_WITHIN_EVALUATED_SCOPE, abstention_signals
