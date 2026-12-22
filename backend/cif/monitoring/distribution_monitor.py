"""Stage 15 Distribution Shift Monitor delegating strictly to Stage 10 ReliabilityService (zero duplication)."""

from __future__ import annotations

from typing import Any, Callable

import pandas as pd

from cif.predictive_engine.service import PredictiveIntelligenceService
from cif.reliability.service import ReliabilityService
from cif.schemas.reliability import DistributionShiftRequest, ReliabilityResultRecord


class DistributionMonitor:
    """Invokes Stage 10 distribution-shift evaluator and returns its persisted ReliabilityResultRecord."""

    @staticmethod
    def run_shift_check(
        *,
        reference_dataset_id: str,
        evaluation_dataset_id: str,
        target_column: str | None,
        model_id: str | None,
        reliability_service: ReliabilityService,
        predictive_service: PredictiveIntelligenceService,
        dataframe_loader: Callable[[str, str], pd.DataFrame],
    ) -> tuple[ReliabilityResultRecord, dict[str, Any]]:
        ref_df = dataframe_loader(reference_dataset_id, "raw")
        eval_df = dataframe_loader(evaluation_dataset_id, "raw")
        req = DistributionShiftRequest(
            reference_dataset_id=reference_dataset_id,
            evaluation_dataset_id=evaluation_dataset_id,
            target_column=target_column,
            model_id=model_id,
        )
        rel_rec = reliability_service.evaluate_distribution_shift(
            req,
            ref_df=ref_df,
            eval_df=eval_df,
            predictive_service=predictive_service if model_id else None,
        )
        summary = {
            "reliability_id": rel_rec.reliability_id,
            "overall_status": rel_rec.overall_status.value,
            "summary": rel_rec.summary,
            "distribution_shift": rel_rec.distribution_shift,
            "warnings": rel_rec.warnings,
        }
        return rel_rec, summary
