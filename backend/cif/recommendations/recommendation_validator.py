"""Post-Generation Safety & Scientific Integrity Validator for Stage 14 Recommendations."""

from __future__ import annotations

from cif.core.exceptions import AbstentionBlockedError
from cif.schemas.common import EpistemicStatus
from cif.schemas.recommendations import RecommendationResultRecord


class RecommendationOutputValidator:
    """Ensures every generated Stage 14 recommendation preserves evidence links, disclaimers, and human review."""

    @staticmethod
    def assert_valid_output(record: RecommendationResultRecord) -> None:
        if record.epistemic_status == EpistemicStatus.ASSOCIATIONAL_ONLY:
            raise AbstentionBlockedError(
                "CIF strictly refuses to issue a causal decision recommendation grounded solely in ASSOCIATIONAL_ONLY evidence."
            )
        if not record.explanation.evidence_links:
            raise AbstentionBlockedError(
                "Recommendation must cite at least one verified upstream evidence artifact."
            )
        if not record.human_review_required:
            raise AbstentionBlockedError(
                "Autonomous execution without human review is disabled in CIF Phase 10."
            )
