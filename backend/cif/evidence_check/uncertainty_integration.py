"""Stage 10 Reliability Integration Bridge for Stage 11 Evidence & Robustness Check (Section 14).

Consumes persisted Stage 10 ReliabilityResultRecord artifacts directly without duplicating
Stage 10 calculations. Ensures any serious Stage 10 failure (e.g., positivity violation,
unidentified effect, severe shift, SCM failure) is NEVER concealed by Stage 11.
"""

from __future__ import annotations

from typing import Any

from cif.schemas.evidence import EvidenceFinding, EvidenceStatus
from cif.schemas.reliability import ReliabilityGateStatus, ReliabilityResultRecord


class ReliabilityIntegrationBridge:
    """Translates Stage 10 reliability artifacts into explicit Stage 11 data-support findings."""

    @staticmethod
    def integrate(
        reliability: ReliabilityResultRecord,
    ) -> tuple[dict[str, Any], list[EvidenceFinding], list[str]]:
        propagated_warnings: list[str] = list(reliability.warnings) + list(
            reliability.diagnostics.abstention_signals
        )
        st = reliability.overall_status

        if st == ReliabilityGateStatus.UNRELIABLE:
            ev_status = EvidenceStatus.CONTRADICTORY_EVIDENCE
            severity = "critical"
            interp = (
                f"Stage 10 reliability evaluation '{reliability.reliability_id}' reported UNRELIABLE "
                f"({reliability.diagnostics.critical_failure_count} critical failure(s)). "
                "Stage 11 MUST NOT conceal upstream reliability, positivity, shift, or identification failures."
            )
        elif st in (ReliabilityGateStatus.INSUFFICIENT_EVIDENCE, ReliabilityGateStatus.NOT_EVALUABLE):
            ev_status = EvidenceStatus.INSUFFICIENT_EVIDENCE
            severity = "warning"
            interp = (
                f"Stage 10 reliability evaluation '{reliability.reliability_id}' reported '{st.value}'; "
                "upstream data-support evidence is insufficient."
            )
        elif st == ReliabilityGateStatus.RELIABLE_WITH_CAVEATS:
            ev_status = EvidenceStatus.SUPPORTS_WITH_CAVEATS
            severity = "warning"
            interp = (
                f"Stage 10 reliability '{reliability.reliability_id}' passed with caveats "
                f"({reliability.diagnostics.warning_count} warning(s)); reliability within scope does not prove "
                "robustness across untested causal assumptions."
            )
        else:
            ev_status = EvidenceStatus.SUPPORTS_ROBUSTNESS_WITHIN_SCOPE
            severity = "info"
            interp = (
                f"Stage 10 reliability '{reliability.reliability_id}' is reliable within evaluated scope; "
                "Stage 11 adds independent refutation and sensitivity checks on top of Stage 10."
            )

        finding = EvidenceFinding(
            dimension="data_support_reliability",
            test_or_method="stage10_reliability_integration",
            input_artifact_references=[reliability.reliability_id],
            status=ev_status,
            result={
                "reliability_id": reliability.reliability_id,
                "stage10_overall_status": st.value,
                "critical_failure_count": reliability.diagnostics.critical_failure_count,
                "warning_count": reliability.diagnostics.warning_count,
            },
            evidence={
                "dimensions_evaluated_stage10": reliability.diagnostics.dimensions_evaluated,
                "abstention_signals": reliability.diagnostics.abstention_signals,
            },
            assumptions=["Consumes persisted Stage 10 artifact without recomputation or concealment."],
            limitations=[
                "Stage 10 reliability within evaluated scope is strictly distinct from Stage 11 robustness across alternative assumptions."
            ],
            severity=severity,
            interpretation=interp,
            recommended_additional_evidence=(
                ["Resolve critical Stage 10 reliability/positivity/shift failures before relying on causal conclusions."]
                if ev_status in (EvidenceStatus.CONTRADICTORY_EVIDENCE, EvidenceStatus.INSUFFICIENT_EVIDENCE)
                else []
            ),
        )

        context = {
            "reliability_id": reliability.reliability_id,
            "stage10_overall_status": st.value,
            "stage10_evaluation_type": reliability.evaluation_type.value,
            "stage10_critical_failures": reliability.diagnostics.critical_failure_count,
            "stage10_warnings": reliability.diagnostics.warning_count,
            "stage10_abstention_signals": reliability.diagnostics.abstention_signals,
            "stage10_uncertainty_components": [
                {
                    "component": c.component.value,
                    "evaluated": c.evaluated,
                    "available": c.available,
                    "result_summary": c.result_summary,
                }
                for c in reliability.uncertainty_decomposition.components
            ],
        }
        return context, [finding], propagated_warnings
