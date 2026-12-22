"""Summary & Metadata Manager for Stage 12 Decision Intelligence artifacts."""

from __future__ import annotations

from cif.schemas.decision_intelligence import DecisionResultRecord, DecisionSummary


class DecisionMetadataManager:
    """Builds concise summary views of immutable Stage 12 decision records."""

    @staticmethod
    def to_summary(record: DecisionResultRecord) -> DecisionSummary:
        return DecisionSummary(
            decision_id=record.decision_id,
            decision_problem_id=record.decision_problem_id,
            name=record.name,
            domain_type=record.domain_type,
            target_outcome=record.target_outcome,
            preferred_option_id=record.preferred_option_id,
            feasible=record.optimization.feasible,
            options_count=len(record.evaluated_options),
            warning_count=len(record.warnings),
            summary=record.summary,
            evaluated_at=record.evaluated_at,
        )
