"""Phase 1: Dataset Intelligence Profiler.

Non-mutating variable type, role, leakage, post-treatment, and domain-signal profiler.
Strict scientific invariants:
- Never silently converts categorical strings into numeric values.
- Records calibrated confidence, uncertainty band, and explicit rationale for every inferred role.
- Never fabricates causal conclusions; inferred roles are candidate hypotheses until confirmed.
"""

from __future__ import annotations

import math
import re
from typing import Any

import numpy as np
import pandas as pd

from cif.data_input.service import detect_feature_data_type
from cif.preprocessing.quality import DataQualityEngine
from cif.schemas.common import DomainType
from cif.schemas.dataset import DatasetMetadata, FeatureDataType, FeatureRole
from cif.schemas.dataset_intelligence import (
    AdaptiveMeasurementType,
    AdaptiveVariableRole,
    DataQualitySnapshot,
    LeakageAndTemporalAlert,
    UncertaintyLevel,
    VariableIntelligenceProfile,
    VariableOverrideRecord,
)
from cif.schemas.ingestion import DataQualityReport, DatasetRecordState

_IDENTIFIER_TOKENS = ("_id", "record_id", "patient_id", "student_id", "customer_id", "account_id", "user_id", "uuid", "guid")
_DOMAIN_COLUMN_NAMES = ("domain", "domain_type", "sector", "vertical", "cohort_domain", "business_unit", "study_domain")
_TEMPORAL_TOKENS = ("date", "time", "timestamp", "year", "month", "day", "week", "quarter", "period", "epoch", "visit_date", "created_at", "recorded_at")
_ORDINAL_TOKENS = ("tier", "level", "grade", "rank", "stage", "rating", "severity_level", "quintile", "decile", "likert", "scale", "priority")
_TREATMENT_TOKENS = ("treatment", "intervention", "exposure", "medication", "therapy", "program", "policy", "campaign", "offer", "discount", "tutoring", "scholarship", "loan_approved", "credit_limit_increase", "arm", "assigned")
_OUTCOME_TOKENS = ("outcome", "recovery", "readmission", "mortality", "survival", "score", "gpa", "graduation", "retention", "default", "churn", "conversion", "revenue", "profit", "target", "label", "response", "endpoint")
_CONFOUNDER_TOKENS = ("baseline", "pre_", "prior_", "initial_", "age", "sex", "gender", "comorbidity", "severity", "income", "credit_score", "gpa_prior", "socioeconomic", "region", "history", "tenure", "risk_score")
_MEDIATOR_TOKENS = ("adherence", "compliance", "dosage", "attendance", "engagement", "utilization", "clicks", "visits", "intermediate", "mediator")
_POST_TREATMENT_TOKENS = ("followup", "follow_up", "post_", "after_", "_after", "adherence", "compliance", "discharge", "subsequent", "next_", "future_")
_LEAKAGE_TOKENS = ("target", "label", "future_", "post_", "after_", "_after", "actual_outcome", "ground_truth", "oracle", "leak")

_DATE_STRING_PATTERN = re.compile(
    r"^\d{4}[-/]\d{1,2}[-/]\d{1,2}(?:[ T]\d{1,2}:\d{2}(?::\d{2})?)?$|^\d{1,2}[-/]\d{1,2}[-/]\d{4}$"
)

_ORDINAL_KNOWN_LEVELS = {
    "low", "medium", "med", "high", "very high", "very low", "none", "mild", "moderate", "severe",
    "poor", "fair", "good", "excellent", "beginner", "intermediate", "advanced",
    "small", "large", "tier 1", "tier 2", "tier 3", "stage 1", "stage 2", "stage 3", "stage 4",
}

_DOMAIN_SIGNAL_KEYWORDS: dict[DomainType, tuple[str, ...]] = {
    DomainType.HEALTHCARE: (
        "patient", "clinical", "diagnosis", "comorbidity", "readmission", "recovery",
        "hospital", "adherence", "symptom", "icd", "blood", "biomarker", "mortality",
        "treatment_received", "baseline_severity", "followup_days", "prior_admissions",
    ),
    DomainType.EDUCATION: (
        "student", "school", "course", "gpa", "grade", "attendance", "graduation",
        "exam", "tutoring", "enrollment", "classroom", "teacher", "scholarship", "credit_hours",
    ),
    DomainType.FINANCE: (
        "loan", "credit", "default", "interest_rate", "apr", "borrower", "debt",
        "delinquency", "collateral", "portfolio", "fico", "income", "underwriting", "balance",
    ),
    DomainType.BUSINESS: (
        "customer", "churn", "conversion", "revenue", "campaign", "marketing",
        "discount", "retention", "aov", "ltv", "subscription", "session", "cart", "mrr",
    ),
}


def _confidence_to_uncertainty(confidence: float) -> UncertaintyLevel:
    if confidence >= 0.8:
        return UncertaintyLevel.LOW
    if confidence >= 0.55:
        return UncertaintyLevel.MODERATE
    return UncertaintyLevel.HIGH


def _looks_like_temporal_series(series: pd.Series, col_name: str) -> tuple[bool, float]:
    low = col_name.lower()
    if pd.api.types.is_datetime64_any_dtype(series):
        return True, 0.99

    non_null = series.dropna()
    if len(non_null) == 0:
        return False, 0.0

    # String date format matching (strict regex — never coerces arbitrary text)
    if not pd.api.types.is_numeric_dtype(series) and not pd.api.types.is_bool_dtype(series):
        sample = non_null.astype(str).str.strip().head(50)
        if len(sample) > 0:
            matches = sample.apply(lambda s: bool(_DATE_STRING_PATTERN.match(s)))
            match_ratio = float(matches.mean())
            if match_ratio >= 0.8:
                return True, 0.92

    # Numeric calendar year column (e.g., 1990..2035)
    if pd.api.types.is_integer_dtype(series) and any(tok in low for tok in ("year", "yr", "fiscal_year")):
        vmin, vmax = int(non_null.min()), int(non_null.max())
        if 1900 <= vmin <= vmax <= 2100:
            return True, 0.86

    return False, 0.0


def _looks_like_ordinal(series: pd.Series, col_name: str, unique_count: int) -> tuple[bool, float]:
    low = col_name.lower()
    non_null = series.dropna()
    if unique_count < 3 or unique_count > 12:
        return False, 0.0

    if not pd.api.types.is_numeric_dtype(series) and not pd.api.types.is_bool_dtype(series):
        vals = {str(v).strip().lower() for v in non_null.unique().tolist()}
        overlap = vals.intersection(_ORDINAL_KNOWN_LEVELS)
        if len(overlap) >= 2 and len(overlap) / max(len(vals), 1) >= 0.6:
            return True, 0.84
        if any(tok in low for tok in _ORDINAL_TOKENS):
            return True, 0.72
        return False, 0.0

    if pd.api.types.is_integer_dtype(series):
        if any(tok in low for tok in _ORDINAL_TOKENS):
            return True, 0.80
    return False, 0.0


def _is_binary_01_numeric(series: pd.Series) -> bool:
    if pd.api.types.is_bool_dtype(series):
        return False
    if not pd.api.types.is_numeric_dtype(series):
        return False
    non_null = series.dropna()
    if len(non_null) == 0:
        return False
    uniq = set(non_null.unique().tolist())
    return len(uniq) == 2 and uniq.issubset({0, 1, 0.0, 1.0})


def _infer_measurement_type(
    series: pd.Series,
    col_name: str,
    base_type: FeatureDataType,
    unique_count: int,
    non_null_count: int,
) -> tuple[AdaptiveMeasurementType, float, str | None]:
    low = col_name.lower()
    if non_null_count > 0 and unique_count <= 1:
        return AdaptiveMeasurementType.CONSTANT, 0.99, None

    is_temp, temp_conf = _looks_like_temporal_series(series, col_name)
    if is_temp:
        note = (
            "Temporal column detected. Do not enter raw timestamps directly into numeric causal discovery or OLS; "
            "use it for temporal ordering or derive explicit elapsed-time features."
        )
        return AdaptiveMeasurementType.TEMPORAL, temp_conf, note

    # Identifier detection (even when string or integer)
    cardinality_ratio = (unique_count / non_null_count) if non_null_count > 0 else 0.0
    if (
        base_type == FeatureDataType.IDENTIFIER
        or (
            (low == "id" or any(low.endswith(tok) or tok in low for tok in _IDENTIFIER_TOKENS))
            and cardinality_ratio >= 0.95
            and non_null_count >= 5
        )
    ):
        return (
            AdaptiveMeasurementType.IDENTIFIER,
            0.94,
            "High-uniqueness identifier column. Excluded from predictive features and causal discovery by default.",
        )

    if base_type == FeatureDataType.BINARY:
        is_num_01 = _is_binary_01_numeric(series)
        note = None if is_num_01 else (
            "Non-numeric binary variable (e.g., string/boolean labels). CIF preserves raw labels and never silently "
            "coerces them to 0/1; apply explicit encoding in Stage 2 before numeric causal estimators."
        )
        return AdaptiveMeasurementType.BINARY, 0.95, note

    is_ord, ord_conf = _looks_like_ordinal(series, col_name, unique_count)
    if is_ord:
        note = (
            None
            if pd.api.types.is_numeric_dtype(series)
            else "Ordinal categorical variable preserved as strings. Never silently mapped to arbitrary integers; declare explicit ordering in Stage 2."
        )
        return AdaptiveMeasurementType.ORDINAL, ord_conf, note

    if base_type == FeatureDataType.TEXT:
        return (
            AdaptiveMeasurementType.TEXT,
            0.85,
            "Free-text column preserved untouched. Exclude from tabular estimators or extract explicit features first.",
        )

    if base_type == FeatureDataType.CATEGORICAL:
        return (
            AdaptiveMeasurementType.CATEGORICAL,
            0.90,
            "Categorical column preserved as raw labels. CIF never silently converts categorical strings to numbers; "
            "use explicit one-hot encoding in Stage 2 or categorical-native predictive models.",
        )

    if base_type == FeatureDataType.COUNT:
        return AdaptiveMeasurementType.COUNT, 0.88, None

    if base_type == FeatureDataType.CONTINUOUS:
        if not pd.api.types.is_numeric_dtype(series):
            return (
                AdaptiveMeasurementType.CATEGORICAL,
                0.68,
                "String column with mixed numeric/non-numeric entries. Preserved without silent coercion; inspect invalid entries in Quality Profiling.",
            )
        return AdaptiveMeasurementType.CONTINUOUS, 0.92, None

    return AdaptiveMeasurementType.CATEGORICAL, 0.60, "Defaulted to categorical without silent numeric conversion."


def _map_declared_role_to_adaptive(role: FeatureRole) -> AdaptiveVariableRole | None:
    mapping = {
        FeatureRole.TREATMENT: AdaptiveVariableRole.TREATMENT,
        FeatureRole.OUTCOME: AdaptiveVariableRole.OUTCOME,
        FeatureRole.CONFOUNDER: AdaptiveVariableRole.CONFOUNDER,
        FeatureRole.MEDIATOR: AdaptiveVariableRole.MEDIATOR,
        FeatureRole.IDENTIFIER: AdaptiveVariableRole.IDENTIFIER,
        FeatureRole.COVARIATE: AdaptiveVariableRole.COVARIATE,
    }
    return mapping.get(role)


def _infer_variable_role(
    *,
    col_name: str,
    series: pd.Series,
    declared_role: FeatureRole,
    measurement_type: AdaptiveMeasurementType,
    domain_column: str | None,
    unique_count: int,
) -> tuple[AdaptiveVariableRole, float, str, list[AdaptiveVariableRole], int | None]:
    low = col_name.lower()

    # 1. Domain stratifier takes clear priority when identified as multi-domain column
    if domain_column is not None and col_name == domain_column:
        return (
            AdaptiveVariableRole.DOMAIN_STRATIFIER,
            0.95,
            f"Column '{col_name}' partitions the dataset into multiple distinct domains ({unique_count} strata). "
            "Use for domain-stratified analysis rather than pooling heterogeneous populations.",
            [AdaptiveVariableRole.CONFOUNDER, AdaptiveVariableRole.COVARIATE],
            0,
        )

    # 2. Identifier or temporal index
    if measurement_type == AdaptiveMeasurementType.IDENTIFIER:
        return (
            AdaptiveVariableRole.IDENTIFIER,
            0.95,
            f"Column '{col_name}' is a unique record identifier and must not enter causal or predictive models as a feature.",
            [],
            None,
        )
    if measurement_type == AdaptiveMeasurementType.TEMPORAL:
        return (
            AdaptiveVariableRole.TEMPORAL_INDEX,
            0.90,
            f"Column '{col_name}' captures time/date ordering and should guide temporal tier specification.",
            [AdaptiveVariableRole.COVARIATE],
            0,
        )
    if measurement_type == AdaptiveMeasurementType.CONSTANT:
        return (
            AdaptiveVariableRole.UNASSIGNED,
            0.92,
            f"Column '{col_name}' is constant (zero variance) and carries no explanatory or causal variation.",
            [],
            None,
        )

    # 3. Respect explicit user/schema-declared causal roles with high confidence (unless overridden)
    mapped_declared = _map_declared_role_to_adaptive(declared_role)
    if mapped_declared is not None:
        tier_map = {
            AdaptiveVariableRole.CONFOUNDER: 0,
            AdaptiveVariableRole.COVARIATE: 0,
            AdaptiveVariableRole.TREATMENT: 1,
            AdaptiveVariableRole.MEDIATOR: 2,
            AdaptiveVariableRole.OUTCOME: 3,
        }
        return (
            mapped_declared,
            0.92,
            f"Role '{mapped_declared.value}' was explicitly declared in registered dataset metadata.",
            [],
            tier_map.get(mapped_declared),
        )

    # 4. Heuristic role inference with honest confidence & uncertainty
    if any(tok in low for tok in _TREATMENT_TOKENS):
        conf = 0.84 if measurement_type == AdaptiveMeasurementType.BINARY else 0.72
        alts = [AdaptiveVariableRole.COVARIATE, AdaptiveVariableRole.CONFOUNDER]
        return (
            AdaptiveVariableRole.TREATMENT,
            conf,
            f"Name '{col_name}' matches intervention/treatment conventions ({measurement_type.value}); confirm before causal analysis.",
            alts,
            1,
        )

    if any(tok in low for tok in _MEDIATOR_TOKENS):
        return (
            AdaptiveVariableRole.MEDIATOR,
            0.76,
            f"Name '{col_name}' indicates a post-treatment process/mediator variable; do not adjust for it when estimating total effects.",
            [AdaptiveVariableRole.POST_TREATMENT, AdaptiveVariableRole.COVARIATE],
            2,
        )

    if any(tok in low for tok in _OUTCOME_TOKENS) or low.startswith("y_") or low == "y":
        conf = 0.82 if ("outcome" in low or "recovery" in low or "readmission" in low or "churn" in low or "default" in low) else 0.70
        return (
            AdaptiveVariableRole.OUTCOME,
            conf,
            f"Name '{col_name}' matches outcome/target conventions; verify temporal ordering relative to treatment.",
            [AdaptiveVariableRole.TARGET, AdaptiveVariableRole.POST_TREATMENT],
            3,
        )

    if any(tok in low for tok in _POST_TREATMENT_TOKENS):
        return (
            AdaptiveVariableRole.POST_TREATMENT,
            0.75,
            f"Name '{col_name}' suggests measurement after treatment assignment (potential mediator or target leakage).",
            [AdaptiveVariableRole.MEDIATOR, AdaptiveVariableRole.OUTCOME],
            2,
        )

    if any(tok in low for tok in _CONFOUNDER_TOKENS):
        conf = 0.78 if low.startswith(("baseline_", "pre_", "prior_", "initial_")) or low in ("age", "sex", "gender") else 0.66
        return (
            AdaptiveVariableRole.CONFOUNDER,
            conf,
            f"Name '{col_name}' indicates a pre-treatment baseline covariate / candidate confounder (tier 0).",
            [AdaptiveVariableRole.COVARIATE],
            0,
        )

    # Default neutral covariate with moderate/high uncertainty so the user knows to verify
    return (
        AdaptiveVariableRole.COVARIATE,
        0.48,
        f"No strong domain or naming cue for '{col_name}'; tentatively classified as general covariate until user confirms its causal role.",
        [AdaptiveVariableRole.CONFOUNDER, AdaptiveVariableRole.OUTCOME, AdaptiveVariableRole.TREATMENT],
        None,
    )


def detect_domain_column_and_signals(
    df: pd.DataFrame,
    metadata: DatasetMetadata,
) -> tuple[str | None, list[str], DomainType, float, list[str]]:
    """Detect whether a column partitions multiple domains and infer overall domain signals."""
    canonical_values = {d.value for d in DomainType}
    detected_domain_col: str | None = None
    detected_values: list[str] = []

    for col in df.columns:
        low = col.lower()
        series = df[col].dropna()
        if len(series) == 0:
            continue
        if pd.api.types.is_numeric_dtype(series) or pd.api.types.is_bool_dtype(series):
            continue
        uniq_vals = sorted({str(v).strip() for v in series.unique().tolist() if str(v).strip()})
        if not (2 <= len(uniq_vals) <= 15):
            continue
        lower_vals = {v.lower() for v in uniq_vals}
        overlap = lower_vals.intersection(canonical_values)
        if low in _DOMAIN_COLUMN_NAMES or len(overlap) >= 2:
            detected_domain_col = col
            detected_values = uniq_vals
            break

    # Infer domain from column names + filename/dataset name
    col_blob = " ".join([c.lower() for c in df.columns] + [metadata.name.lower()])
    scores: dict[DomainType, list[str]] = {d: [] for d in _DOMAIN_SIGNAL_KEYWORDS}
    for domain_type, keywords in _DOMAIN_SIGNAL_KEYWORDS.items():
        for kw in keywords:
            if kw in col_blob:
                scores[domain_type].append(kw)

    ranked = sorted(scores.items(), key=lambda item: len(item[1]), reverse=True)
    best_domain, best_hits = ranked[0]
    evidence: list[str] = []

    if detected_domain_col is not None and len(detected_values) >= 2:
        evidence.append(
            f"Multi-domain column '{detected_domain_col}' contains {len(detected_values)} strata: {', '.join(detected_values)}."
        )
        # If multiple canonical domains coexist, overall dataset is multi-domain ('general' or declared)
        matched_canonical = [v for v in detected_values if v.lower() in canonical_values]
        if len(matched_canonical) >= 2:
            evidence.append(
                f"Detected {len(matched_canonical)} canonical CIF domains in one table ({', '.join(matched_canonical)}). "
                "Analyze each domain separately rather than pooling."
            )
            return detected_domain_col, detected_values, DomainType.GENERAL, 0.94, evidence

    if len(best_hits) >= 2:
        conf = min(0.95, 0.62 + 0.08 * len(best_hits))
        evidence.append(
            f"Matched {len(best_hits)} {best_domain.value} schema cue(s): {', '.join(best_hits[:6])}."
        )
        return detected_domain_col, detected_values, best_domain, round(conf, 3), evidence

    if len(best_hits) == 1:
        evidence.append(
            f"Weak single-cue signal for '{best_domain.value}' ({best_hits[0]}); retaining declared domain '{metadata.domain.domain_type.value}' with moderate uncertainty."
        )
        return detected_domain_col, detected_values, metadata.domain.domain_type, 0.58, evidence

    evidence.append(
        f"No strong domain-specific column vocabulary detected; using declared domain '{metadata.domain.domain_type.value}'."
    )
    return detected_domain_col, detected_values, metadata.domain.domain_type, 0.50, evidence


def profile_dataset_variables(
    *,
    dataset_id: str,
    df: pd.DataFrame,
    metadata: DatasetMetadata,
    quality_engine: DataQualityEngine,
    version_id: str = "raw",
    record_state: DatasetRecordState = DatasetRecordState.OBSERVED_RAW,
    overrides: dict[str, VariableOverrideRecord] | None = None,
    domain_column_override: str | None = None,
) -> tuple[
    DataQualityReport,
    DataQualitySnapshot,
    list[VariableIntelligenceProfile],
    list[LeakageAndTemporalAlert],
    str | None,
    list[str],
    DomainType,
    float,
    list[str],
]:
    """Run Phase 1 read-only variable, quality, leakage, and domain-signal profiling."""
    overrides = overrides or {}
    quality_report = quality_engine.assess(
        dataset_id=dataset_id,
        df=df,
        metadata=metadata,
        version_id=version_id,
        record_state=record_state,
    )
    quality_by_col = {fp.name: fp for fp in quality_report.feature_profiles}
    meta_by_col = {f.name: f for f in metadata.features}

    auto_domain_col, domain_vals, detected_domain, domain_conf, domain_evidence = detect_domain_column_and_signals(
        df, metadata
    )
    if domain_column_override is not None:
        if domain_column_override == "":
            domain_col = None
            domain_vals = []
        elif domain_column_override in df.columns:
            domain_col = domain_column_override
            domain_vals = sorted(
                {str(v).strip() for v in df[domain_col].dropna().unique().tolist() if str(v).strip()}
            )
            domain_evidence.append(f"User explicitly designated '{domain_col}' as the domain stratifier column.")
        else:
            domain_col = auto_domain_col
    else:
        domain_col = auto_domain_col

    variables: list[VariableIntelligenceProfile] = []
    alerts: list[LeakageAndTemporalAlert] = []
    categorical_cols: list[str] = []
    identifier_cols: list[str] = []
    temporal_cols: list[str] = []

    # First pass: infer types and roles
    for col in df.columns:
        series = df[col]
        qp = quality_by_col.get(col)
        meta_feat = meta_by_col.get(col)
        declared_type = meta_feat.data_type if meta_feat is not None else detect_feature_data_type(series, col)
        declared_role = meta_feat.role if meta_feat is not None else FeatureRole.UNASSIGNED
        base_type = qp.detected_data_type if qp is not None else detect_feature_data_type(series, col)

        non_null = series.dropna()
        non_null_count = int(len(non_null))
        missing_count = int(series.isna().sum())
        missing_rate = round(missing_count / max(len(df), 1), 6) if len(df) > 0 else 0.0
        unique_count = int(non_null.nunique(dropna=True))
        cardinality_ratio = round(unique_count / max(non_null_count, 1), 6) if non_null_count > 0 else 0.0
        is_constant = unique_count <= 1
        is_numeric_native = bool(pd.api.types.is_numeric_dtype(series) and not pd.api.types.is_bool_dtype(series))
        is_bin_01 = _is_binary_01_numeric(series)

        inferred_mtype, mtype_conf, cat_note = _infer_measurement_type(
            series, col, base_type, unique_count, non_null_count
        )
        inferred_role, role_conf, role_rationale, alt_roles, tier_hint = _infer_variable_role(
            col_name=col,
            series=series,
            declared_role=declared_role,
            measurement_type=inferred_mtype,
            domain_column=domain_col,
            unique_count=unique_count,
        )

        # Apply user override if present
        ov = overrides.get(col)
        eff_mtype = ov.measurement_type if (ov is not None and ov.measurement_type is not None) else inferred_mtype
        eff_role = ov.role if (ov is not None and ov.role is not None) else inferred_role
        eff_tier = ov.temporal_tier if (ov is not None and ov.temporal_tier is not None) else tier_hint
        user_confirmed = ov is not None

        # Leakage and post-treatment detection
        low = col.lower()
        post_treatment_risk = eff_role in (AdaptiveVariableRole.MEDIATOR, AdaptiveVariableRole.POST_TREATMENT) or any(
            tok in low for tok in _POST_TREATMENT_TOKENS
        )
        post_treatment_reason: str | None = None
        if ov is not None and ov.is_post_treatment is not None:
            post_treatment_risk = ov.is_post_treatment
            if post_treatment_risk:
                post_treatment_reason = ov.rationale or f"User flagged '{col}' as a post-treatment variable."
        elif post_treatment_risk:
            post_treatment_reason = (
                f"'{col}' behaves as a post-treatment / follow-up measurement. Conditioning on it in total-effect "
                "estimation can induce post-treatment bias, and using it in baseline prediction risks target leakage."
            )

        leakage_risk = False
        leakage_reason: str | None = None
        if ov is not None and ov.is_target_leakage is not None:
            leakage_risk = ov.is_target_leakage
            if leakage_risk:
                leakage_reason = ov.rationale or f"User flagged '{col}' as a target-leakage risk."
        else:
            if eff_role not in (AdaptiveVariableRole.OUTCOME, AdaptiveVariableRole.TARGET) and (
                post_treatment_risk or any(tok in low for tok in _LEAKAGE_TOKENS)
            ):
                leakage_risk = True
                leakage_reason = (
                    f"'{col}' may leak post-assignment or outcome information if included as a predictive input feature."
                )

        col_warnings = list(qp.warnings) if qp is not None else []
        if cat_note and eff_mtype in (
            AdaptiveMeasurementType.CATEGORICAL,
            AdaptiveMeasurementType.ORDINAL,
            AdaptiveMeasurementType.TEXT,
            AdaptiveMeasurementType.TEMPORAL,
        ):
            col_warnings.append(cat_note)
        if post_treatment_risk and post_treatment_reason:
            col_warnings.append(post_treatment_reason)

        sample_vals = [str(v)[:40] for v in non_null.head(4).tolist()]

        if eff_mtype in (AdaptiveMeasurementType.CATEGORICAL, AdaptiveMeasurementType.ORDINAL, AdaptiveMeasurementType.TEXT):
            categorical_cols.append(col)
        if eff_mtype == AdaptiveMeasurementType.IDENTIFIER or eff_role == AdaptiveVariableRole.IDENTIFIER:
            identifier_cols.append(col)
        if eff_mtype == AdaptiveMeasurementType.TEMPORAL or eff_role == AdaptiveVariableRole.TEMPORAL_INDEX:
            temporal_cols.append(col)

        variables.append(
            VariableIntelligenceProfile(
                name=col,
                raw_dtype=str(series.dtype),
                declared_data_type=declared_type,
                declared_role=declared_role,
                inferred_measurement_type=inferred_mtype,
                measurement_type_confidence=round(mtype_conf, 3),
                inferred_role=inferred_role,
                role_confidence=round(role_conf, 3),
                role_uncertainty=UncertaintyLevel.LOW if user_confirmed else _confidence_to_uncertainty(role_conf),
                role_rationale=role_rationale,
                alternative_roles=alt_roles,
                effective_measurement_type=eff_mtype,
                effective_role=eff_role,
                user_confirmed=user_confirmed,
                user_override=ov,
                non_null_count=non_null_count,
                missing_count=missing_count,
                missing_rate=missing_rate,
                unique_count=unique_count,
                cardinality_ratio=cardinality_ratio,
                is_constant=is_constant,
                is_numeric_native=is_numeric_native,
                is_binary_01_numeric=is_bin_01,
                invalid_type_count=qp.invalid_type_count if qp is not None else 0,
                sample_values=sample_vals,
                target_leakage_risk=leakage_risk,
                target_leakage_reason=leakage_reason,
                post_treatment_risk=post_treatment_risk,
                post_treatment_reason=post_treatment_reason,
                temporal_tier_hint=eff_tier,
                categorical_handling_note=cat_note,
                warnings=col_warnings,
            )
        )

    # Second pass: check extreme empirical correlation (>0.98) between numeric covariates and candidate outcomes
    outcome_cols = [
        v.name for v in variables if v.effective_role in (AdaptiveVariableRole.OUTCOME, AdaptiveVariableRole.TARGET) and v.is_numeric_native
    ]
    for v in variables:
        if (
            v.is_numeric_native
            and not v.is_constant
            and v.name not in outcome_cols
            and v.effective_role not in (AdaptiveVariableRole.IDENTIFIER, AdaptiveVariableRole.TREATMENT)
        ):
            for oc in outcome_cols:
                pair = df[[v.name, oc]].dropna()
                if len(pair) >= 20:
                    std_x = float(pair[v.name].std())
                    std_y = float(pair[oc].std())
                    if std_x > 0 and std_y > 0:
                        corr = float(pair[v.name].corr(pair[oc]))
                        if not math.isnan(corr) and abs(corr) >= 0.98:
                            if not v.target_leakage_risk and not (v.user_override and v.user_override.is_target_leakage is False):
                                v.target_leakage_risk = True
                                v.target_leakage_reason = (
                                    f"Near-deterministic empirical correlation (|r| = {abs(corr):.3f}) with candidate outcome '{oc}'."
                                )
                                v.warnings.append(v.target_leakage_reason)

    # Emit structured alerts
    for v in variables:
        if v.target_leakage_risk and v.target_leakage_reason:
            alerts.append(
                LeakageAndTemporalAlert(
                    column_name=v.name,
                    alert_type="target_leakage",
                    severity="high",
                    confidence=max(0.75, v.role_confidence),
                    plain_language_message=f"'{v.name}' may reveal the answer after the fact — review before using it as a predictor.",
                    researcher_detail=v.target_leakage_reason,
                )
            )
        if v.post_treatment_risk and v.post_treatment_reason:
            alerts.append(
                LeakageAndTemporalAlert(
                    column_name=v.name,
                    alert_type="post_treatment",
                    severity="high",
                    confidence=max(0.74, v.role_confidence),
                    plain_language_message=f"'{v.name}' appears to be measured after treatment — do not control for it as a baseline confounder.",
                    researcher_detail=v.post_treatment_reason,
                )
            )
        if v.effective_role == AdaptiveVariableRole.IDENTIFIER:
            alerts.append(
                LeakageAndTemporalAlert(
                    column_name=v.name,
                    alert_type="identifier_in_features",
                    severity="warning",
                    confidence=v.measurement_type_confidence,
                    plain_language_message=f"'{v.name}' is a record ID and should be excluded from modeling and causal discovery.",
                    researcher_detail="High-cardinality identifier columns break conditional independence tests and overfit predictive models.",
                )
            )

    if not temporal_cols:
        alerts.append(
            LeakageAndTemporalAlert(
                column_name="__dataset__",
                alert_type="temporal_ambiguity",
                severity="warning",
                confidence=0.80,
                plain_language_message="No explicit date or timestamp column was detected; causal time order must be confirmed before causal analysis.",
                researcher_detail=(
                    "Without explicit timestamps, Stage 4 Causal Discovery relies on researcher-declared temporal_tiers "
                    "and forbidden_edges to rule out impossible causal directions."
                ),
            )
        )

    quality_snapshot = DataQualitySnapshot(
        row_count=quality_report.row_count,
        column_count=quality_report.column_count,
        total_missing_cells=quality_report.total_missing_cells,
        overall_missing_rate=quality_report.overall_missing_rate,
        duplicate_row_count=quality_report.duplicate_row_count,
        duplicate_row_rate=quality_report.duplicate_row_rate,
        constant_columns=list(quality_report.constant_columns),
        invalid_type_columns=dict(quality_report.invalid_type_columns),
        categorical_columns=categorical_cols,
        identifier_columns=identifier_cols,
        temporal_columns=temporal_cols,
        quality_warnings=list(quality_report.quality_warnings),
        raw_data_modified=False,
    )

    return (
        quality_report,
        quality_snapshot,
        variables,
        alerts,
        domain_col,
        domain_vals,
        detected_domain,
        domain_conf,
        domain_evidence,
    )
