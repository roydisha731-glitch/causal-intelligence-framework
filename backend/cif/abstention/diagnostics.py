"""Diagnostics builder for Stage 13 Abstention artifacts."""

from __future__ import annotations

from cif.schemas.abstention import AbstentionDiagnosticsReport, DecisionGateEvaluation


class AbstentionDiagnosticsBuilder:
    """Summarizes gate pass/warn/block counts and missing upstream artifacts."""

    @staticmethod
    def build(
        gates: list[DecisionGateEvaluation],
        missing_artifacts: list[str],
    ) -> AbstentionDiagnosticsReport:
        blocking = sum(1 for g in gates if g.blocks_recommendation)
        warning = sum(1 for g in gates if not g.blocks_recommendation and g.evaluation_status in ("warning", "not_evaluable"))
        passed = sum(1 for g in gates if g.evaluation_status == "passed")
        notes: list[str] = []
        if missing_artifacts:
            notes.append(f"Upstream artifact(s) not linked: {', '.join(missing_artifacts)} (never treated as passing).")
        if blocking > 0:
            notes.append(f"{blocking} blocking safety gate(s) prevent Stage 14 recommendation generation.")
        return AbstentionDiagnosticsReport(
            gates_evaluated_count=len(gates),
            blocking_gates_count=blocking,
            warning_gates_count=warning,
            passed_gates_count=passed,
            missing_upstream_artifacts=missing_artifacts,
            quality_notes=notes,
        )
