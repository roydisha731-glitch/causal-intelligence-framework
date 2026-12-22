"""Stage 15 Performance & Outcome Summary Monitor."""

from __future__ import annotations

from typing import Any

from cif.schemas.monitoring import ObservedOutcomeRecord


class PerformanceMonitor:
    """Aggregates post-decision observed outcomes, implementation rates, and outcome delays."""

    @staticmethod
    def summarize_outcomes(outcomes: list[ObservedOutcomeRecord]) -> dict[str, Any]:
        if not outcomes:
            return {
                "outcome_records_count": 0,
                "latest_observed_mean": None,
                "latest_deviation": None,
                "mean_implementation_rate": None,
                "max_missingness_rate": None,
                "note": "No post-decision observed outcomes recorded yet.",
            }
        latest = outcomes[0]
        impl_rates = [o.implementation_rate for o in outcomes if o.implementation_rate is not None]
        miss_rates = [o.missingness_rate for o in outcomes if o.missingness_rate is not None]
        return {
            "outcome_records_count": len(outcomes),
            "latest_outcome_record_id": latest.outcome_record_id,
            "latest_observed_mean": latest.observed_outcome_mean,
            "latest_expected_mean": latest.expected_outcome,
            "latest_deviation": latest.outcome_deviation,
            "mean_implementation_rate": round(sum(impl_rates) / len(impl_rates), 4) if impl_rates else None,
            "max_missingness_rate": round(max(miss_rates), 4) if miss_rates else None,
            "latest_outcome_delay_days": latest.outcome_delay_days,
            "monitoring_disclaimer": (
                "Performance monitoring tracks observed outcome distributions and predictive behavior; "
                "it does NOT establish causal treatment effectiveness without a valid identification design."
            ),
        }
