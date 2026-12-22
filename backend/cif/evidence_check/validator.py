"""Pre-Execution Eligibility and Scientific Safeguard Validator for Stage 11."""

from __future__ import annotations

import pandas as pd

from cif.schemas.causal_estimation import EstimationResultRecord, EstimationStatus
from cif.schemas.evidence import (
    EValueEffectMeasure,
    EValueRequest,
    EvidenceEvaluationType,
    EvidenceValidationReport,
    PlaceboOutcomeRequest,
)


class EvidenceValidator:
    """Enforces artifact eligibility, placebo/negative-control safeguards, and mathematical prerequisites."""

    @staticmethod
    def validate_estimation_completed(
        estimation: EstimationResultRecord,
        evaluation_type: EvidenceEvaluationType,
    ) -> EvidenceValidationReport:
        errors: list[str] = []
        warnings: list[str] = []
        refusal: str | None = None

        if estimation.status != EstimationStatus.ESTIMATED_UNDER_ASSUMPTIONS:
            refusal = (
                f"Stage 7 estimation '{estimation.estimation_id}' has status '{estimation.status.value}' "
                "and cannot be subjected to refutation/sensitivity checks."
            )
            errors.append(refusal)
        elif estimation.ate.estimate is None:
            refusal = f"Stage 7 estimation '{estimation.estimation_id}' has no valid ATE point estimate."
            errors.append(refusal)

        return EvidenceValidationReport(
            valid=len(errors) == 0,
            eligible=len(errors) == 0,
            refusal_reason=refusal,
            evaluation_type=evaluation_type,
            errors=errors,
            warnings=warnings,
        )

    @staticmethod
    def validate_placebo_outcome(
        request: PlaceboOutcomeRequest,
        estimation: EstimationResultRecord,
        df: pd.DataFrame,
    ) -> EvidenceValidationReport:
        errors: list[str] = []
        warnings: list[str] = []
        refusal: str | None = None

        if not request.negative_control_role_confirmed:
            refusal = (
                "Placebo outcome test refused: CIF will NOT assume an arbitrary column is a valid negative control. "
                "Set negative_control_role_confirmed=True and provide scientific_rationale."
            )
            errors.append(refusal)
        elif not request.scientific_rationale.strip():
            refusal = (
                "Placebo outcome test refused: scientific_rationale explaining why the outcome should not respond "
                "to treatment is required."
            )
            errors.append(refusal)

        col = request.placebo_outcome_column
        if col not in df.columns:
            refusal = f"Placebo outcome column '{col}' does not exist in dataset '{estimation.dataset_id}'."
            errors.append(refusal)
        elif col == estimation.treatment:
            refusal = f"Placebo outcome '{col}' cannot be the treatment variable itself."
            errors.append(refusal)
        elif col == estimation.outcome:
            refusal = f"Placebo outcome '{col}' cannot be identical to the primary outcome variable."
            errors.append(refusal)
        elif col in estimation.adjustment_set:
            refusal = f"Placebo outcome '{col}' cannot also appear in the adjustment set."
            errors.append(refusal)
        elif not pd.api.types.is_numeric_dtype(df[col]):
            refusal = f"Placebo outcome '{col}' must be numeric (got dtype '{df[col].dtype}')."
            errors.append(refusal)

        return EvidenceValidationReport(
            valid=len(errors) == 0,
            eligible=len(errors) == 0,
            refusal_reason=refusal,
            evaluation_type=EvidenceEvaluationType.REFUTATION_PLACEBO_OUTCOME,
            errors=errors,
            warnings=warnings,
        )

    @staticmethod
    def validate_e_value_request(request: EValueRequest) -> EvidenceValidationReport:
        errors: list[str] = []
        warnings: list[str] = []
        refusal: str | None = None

        m = request.effect_measure
        pe = request.point_estimate

        if m in (
            EValueEffectMeasure.RISK_RATIO,
            EValueEffectMeasure.ODDS_RATIO_RARE_OUTCOME,
            EValueEffectMeasure.ODDS_RATIO_COMMON_OUTCOME_SQRT,
        ):
            if pe <= 0.0:
                refusal = f"Effect measure '{m.value}' requires strictly positive point_estimate > 0 (got {pe})."
                errors.append(refusal)
            if request.ci_lower is not None and request.ci_lower <= 0.0:
                refusal = f"Confidence interval lower bound must be > 0 for ratio measure '{m.value}'."
                errors.append(refusal)
            if request.ci_upper is not None and request.ci_upper <= 0.0:
                refusal = f"Confidence interval upper bound must be > 0 for ratio measure '{m.value}'."
                errors.append(refusal)
        elif m == EValueEffectMeasure.RISK_DIFFERENCE_WITH_BASELINE_RISK:
            if request.baseline_risk is None:
                refusal = (
                    "Risk-difference E-value requires an explicit baseline_risk in (0, 1) to convert RD to RR; "
                    "CIF refuses to apply E-values to unspecified risk differences or raw continuous ATEs."
                )
                errors.append(refusal)
            else:
                p1 = request.baseline_risk + pe
                if p1 <= 0.0 or p1 >= 1.0:
                    refusal = (
                        f"Implied treated risk p1 = baseline_risk ({request.baseline_risk}) + RD ({pe}) = {p1:.4f} "
                        "lies outside (0, 1); invalid risk-difference conversion."
                    )
                    errors.append(refusal)

        if request.ci_lower is not None and request.ci_upper is not None and request.ci_lower > request.ci_upper:
            refusal = "ci_lower cannot exceed ci_upper."
            errors.append(refusal)

        return EvidenceValidationReport(
            valid=len(errors) == 0,
            eligible=len(errors) == 0,
            refusal_reason=refusal,
            evaluation_type=EvidenceEvaluationType.SENSITIVITY_E_VALUE,
            errors=errors,
            warnings=warnings,
        )
