"""Non-overwriting Stage 7 Estimation Result Persistence & Cross-Estimator Comparison."""

from __future__ import annotations

import json
from pathlib import Path

from cif.core.exceptions import CausalEstimationValidationError, ResourceNotFoundError
from cif.core.logging import get_logger
from cif.schemas.causal_estimation import (
    EstimationComparisonItem,
    EstimationComparisonReport,
    EstimationResultRecord,
)

logger = get_logger("causal_estimation.result_manager")


class EstimationResultManager:
    """Stores Stage 7 estimation artifacts immutably and compares results across estimators."""

    def __init__(self, storage_dir: Path) -> None:
        self.storage_dir = storage_dir
        self.storage_dir.mkdir(parents=True, exist_ok=True)
        self._results: dict[str, EstimationResultRecord] = {}
        self._load_existing_results()

    def _load_existing_results(self) -> None:
        """Read-only hydration of persisted Stage 7 estimation results from storage_dir."""
        if not self.storage_dir.exists():
            return

        loaded: list[EstimationResultRecord] = []
        for result_file in sorted(self.storage_dir.glob("*/result.json")):
            try:
                raw = json.loads(result_file.read_text(encoding="utf-8"))
                record = EstimationResultRecord.model_validate(raw)
                if not record.storage_path:
                    record = record.model_copy(
                        update={"storage_path": str(result_file.as_posix())}
                    )
                loaded.append(record)
            except Exception as exc:
                logger.warning(
                    "Skipping unreadable persisted estimation result",
                    extra={"path": str(result_file), "error": str(exc)},
                )

        loaded.sort(key=lambda r: (r.executed_at, r.estimation_id))
        for record in loaded:
            self._results[record.estimation_id] = record

    def save_result(self, result: EstimationResultRecord) -> EstimationResultRecord:
        run_dir = self.storage_dir / result.estimation_id
        run_dir.mkdir(parents=True, exist_ok=False)
        target_file = run_dir / "result.json"

        saved = result.model_copy(
            update={"storage_path": str(target_file.as_posix())}
        )
        target_file.write_text(
            json.dumps(saved.model_dump(mode="json"), indent=2),
            encoding="utf-8",
        )
        self._results[saved.estimation_id] = saved
        return saved

    def get_result(self, estimation_id: str) -> EstimationResultRecord:
        result = self._results.get(estimation_id)
        if result is None:
            raise ResourceNotFoundError("EstimationResult", estimation_id)
        return result

    def list_results(self) -> list[EstimationResultRecord]:
        return list(self._results.values())

    def compare_results(self, estimation_ids: list[str]) -> EstimationComparisonReport:
        unique_ids = list(dict.fromkeys(estimation_ids))
        if len(unique_ids) < 2:
            raise CausalEstimationValidationError("At least 2 distinct estimation_ids are required for comparison.")

        records = [self.get_result(eid) for eid in unique_ids]
        ident_ids = {r.identification_id for r in records}
        treatments = {r.treatment for r in records}
        outcomes = {r.outcome for r in records}
        same_context = len(ident_ids) == 1

        items = [
            EstimationComparisonItem(
                estimation_id=r.estimation_id,
                identification_id=r.identification_id,
                estimator=r.estimator,
                estimator_display_name=r.estimator_display_name,
                status=r.status,
                ate_estimate=r.ate.estimate,
                ate_se=r.ate.standard_error,
                ate_ci_lower=r.ate.ci_lower,
                ate_ci_upper=r.ate.ci_upper,
                att_estimate=r.att.estimate,
                max_abs_smd_after=r.diagnostics.max_abs_smd_after,
                effective_sample_size=r.diagnostics.effective_sample_size,
                positivity_adequate=r.diagnostics.propensity_overlap.positivity_adequate,
            )
            for r in records
        ]

        valid_ates = [it.ate_estimate for it in items if it.ate_estimate is not None]
        ate_min = round(min(valid_ates), 6) if valid_ates else None
        ate_max = round(max(valid_ates), 6) if valid_ates else None
        ate_spread = round(ate_max - ate_min, 6) if (ate_min is not None and ate_max is not None) else None

        sign_consistent: bool | None = None
        if len(valid_ates) >= 2:
            sign_consistent = all(v > 0 for v in valid_ates) or all(v < 0 for v in valid_ates)

        ci_pairs = [
            (it.ate_ci_lower, it.ate_ci_upper)
            for it in items
            if it.ate_ci_lower is not None and it.ate_ci_upper is not None
        ]
        all_overlap: bool | None = None
        if len(ci_pairs) >= 2:
            max_lo = max(lo for lo, _ in ci_pairs)
            min_hi = min(hi for _, hi in ci_pairs)
            all_overlap = max_lo <= min_hi

        note = (
            "Agreement across estimators assesses sensitivity to functional-form/nuisance model specification "
            "ONLY. Consistent estimates across estimators do NOT prove causal identification or rule out "
            "unmeasured confounding shared by all compared estimators."
        )
        if not same_context:
            note += " Warning: compared estimations reference different Stage 6 identification records."

        return EstimationComparisonReport(
            estimation_ids=unique_ids,
            same_identification_context=same_context,
            treatment=next(iter(treatments)) if len(treatments) == 1 else None,
            outcome=next(iter(outcomes)) if len(outcomes) == 1 else None,
            items=items,
            ate_min=ate_min,
            ate_max=ate_max,
            ate_spread=ate_spread,
            all_ate_cis_overlap=all_overlap,
            sign_consistent=sign_consistent,
            interpretation_note=note,
        )
