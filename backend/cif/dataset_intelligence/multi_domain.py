"""Phase 3: Multi-Domain Intelligence Engine.

Responsibilities:
- Detect multi-domain columns and summarize per-domain strata.
- Quantify cross-domain distributional heterogeneity (standardized mean differences across strata).
- Prevent inappropriate pooling of heterogeneous populations by default.
- Explicitly warn that standardized column names (e.g., `baseline_covariate_1`, `primary_outcome`)
  never imply identical semantic meaning across distinct domains.
- Support statistically & scientifically guarded cross-domain comparison.
- Materialize immutable, provenance-linked domain-specific child datasets without mutating parent raw data.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

from cif.schemas.common import DomainType, ProvenanceRecord
from cif.schemas.dataset import DatasetMetadata
from cif.schemas.dataset_intelligence import (
    AdaptiveMeasurementType,
    AdaptiveVariableRole,
    DomainDetectionSummary,
    DomainSliceResponse,
    DomainStratumSummary,
    MultiDomainComparisonMetric,
    MultiDomainComparisonReport,
    UncertaintyLevel,
    VariableIntelligenceProfile,
)

if TYPE_CHECKING:
    from cif.core.registry import CIFRegistry


def _safe_float(val: object) -> float | None:
    if val is None:
        return None
    try:
        f = float(val)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return None
    if math.isnan(f) or math.isinf(f):
        return None
    return round(f, 4)


def resolve_canonical_domain(value: str) -> DomainType | None:
    low = value.strip().lower()
    for d in DomainType:
        if d.value == low:
            return d
    if any(tok in low for tok in ("health", "clinical", "med", "hospital")):
        return DomainType.HEALTHCARE
    if any(tok in low for tok in ("edu", "school", "student", "academic")):
        return DomainType.EDUCATION
    if any(tok in low for tok in ("fin", "credit", "bank", "loan")):
        return DomainType.FINANCE
    if any(tok in low for tok in ("bus", "commerce", "retail", "market", "saas")):
        return DomainType.BUSINESS
    return None


def _compute_variable_cross_domain_smd(
    df: pd.DataFrame,
    domain_col: str,
    domain_values: list[str],
    var_name: str,
) -> tuple[dict[str, float | None], dict[str, float | None], dict[str, float], float | None]:
    means: dict[str, float | None] = {}
    stds: dict[str, float | None] = {}
    miss: dict[str, float] = {}
    valid_pairs: list[tuple[float, float]] = []

    for dv in domain_values:
        sub = df[df[domain_col].astype(str).str.strip() == dv]
        n = len(sub)
        if n == 0:
            means[dv] = None
            stds[dv] = None
            miss[dv] = 0.0
            continue
        series = sub[var_name]
        miss[dv] = round(float(series.isna().sum()) / n, 4)
        non_null = pd.to_numeric(series, errors="coerce").dropna()
        if len(non_null) == 0:
            means[dv] = None
            stds[dv] = None
            continue
        m = float(non_null.mean())
        s = float(non_null.std(ddof=1)) if len(non_null) > 1 else 0.0
        means[dv] = _safe_float(m)
        stds[dv] = _safe_float(s)
        valid_pairs.append((m, s))

    max_smd: float | None = None
    if len(valid_pairs) >= 2:
        smds: list[float] = []
        for i in range(len(valid_pairs)):
            for j in range(i + 1, len(valid_pairs)):
                m1, s1 = valid_pairs[i]
                m2, s2 = valid_pairs[j]
                pooled = math.sqrt((s1 * s1 + s2 * s2) / 2.0)
                if pooled > 1e-9:
                    smds.append(abs(m1 - m2) / pooled)
                elif abs(m1 - m2) > 1e-9:
                    smds.append(10.0)
                else:
                    smds.append(0.0)
        if smds:
            max_smd = round(max(smds), 4)
    return means, stds, miss, max_smd


def build_domain_detection_summary(
    *,
    df: pd.DataFrame,
    metadata: DatasetMetadata,
    variables: list[VariableIntelligenceProfile],
    domain_col: str | None,
    domain_values: list[str],
    detected_domain: DomainType,
    detection_confidence: float,
    detection_evidence: list[str],
    user_confirmed_domain: DomainType | None = None,
) -> DomainDetectionSummary:
    """Construct Phase 3 multi-domain detection, stratum profiles, and anti-pooling safeguards."""
    multi_domain = domain_col is not None and len(domain_values) >= 2
    effective_domain = user_confirmed_domain or detected_domain
    if user_confirmed_domain is not None:
        detection_uncertainty = UncertaintyLevel.LOW
    elif detection_confidence >= 0.8:
        detection_uncertainty = UncertaintyLevel.LOW
    elif detection_confidence >= 0.55:
        detection_uncertainty = UncertaintyLevel.MODERATE
    else:
        detection_uncertainty = UncertaintyLevel.HIGH

    treatment_var = next(
        (v for v in variables if v.effective_role == AdaptiveVariableRole.TREATMENT), None
    )
    outcome_var = next(
        (v for v in variables if v.effective_role in (AdaptiveVariableRole.OUTCOME, AdaptiveVariableRole.TARGET)),
        None,
    )

    strata: list[DomainStratumSummary] = []
    heterogeneity_score: float | None = None
    pooling_allowed = True
    pooling_warning: str | None = None
    semantic_warning: str | None = None

    if multi_domain and domain_col is not None:
        total_rows = max(len(df), 1)
        for dv in domain_values:
            sub = df[df[domain_col].astype(str).str.strip() == dv]
            rc = int(len(sub))
            total_cells = rc * max(len(df.columns), 1)
            miss_rate = round(float(sub.isna().sum().sum()) / total_cells, 4) if total_cells > 0 else 0.0

            t_rate: float | None = None
            if treatment_var is not None and treatment_var.is_binary_01_numeric and rc > 0:
                t_rate = _safe_float(pd.to_numeric(sub[treatment_var.name], errors="coerce").dropna().mean())

            o_mean: float | None = None
            o_std: float | None = None
            if outcome_var is not None and outcome_var.is_numeric_native and rc > 0:
                o_vals = pd.to_numeric(sub[outcome_var.name], errors="coerce").dropna()
                if len(o_vals) > 0:
                    o_mean = _safe_float(o_vals.mean())
                    o_std = _safe_float(o_vals.std(ddof=1)) if len(o_vals) > 1 else 0.0

            s_warnings: list[str] = []
            eligible = rc >= 30
            if rc < 30:
                s_warnings.append(
                    f"Stratum '{dv}' has only {rc} rows (<30); standalone causal estimation may have high variance."
                )
            if t_rate is not None and (t_rate < 0.05 or t_rate > 0.95):
                s_warnings.append(
                    f"Extreme treatment imbalance in '{dv}' (treated share = {t_rate:.2%}); check positivity."
                )

            strata.append(
                DomainStratumSummary(
                    domain_value=dv,
                    canonical_domain=resolve_canonical_domain(dv),
                    row_count=rc,
                    row_share=round(rc / total_rows, 4),
                    missing_rate=miss_rate,
                    treatment_column=treatment_var.name if treatment_var else None,
                    treatment_positive_rate=t_rate,
                    outcome_column=outcome_var.name if outcome_var else None,
                    outcome_mean=o_mean,
                    outcome_std=o_std,
                    eligible_for_standalone_analysis=eligible,
                    warnings=s_warnings,
                )
            )

        # Quantify cross-domain distributional heterogeneity across numeric non-ID columns
        smd_values: list[float] = []
        for v in variables:
            if (
                v.is_numeric_native
                and not v.is_constant
                and v.effective_role not in (AdaptiveVariableRole.IDENTIFIER, AdaptiveVariableRole.DOMAIN_STRATIFIER)
            ):
                _, _, _, smd = _compute_variable_cross_domain_smd(df, domain_col, domain_values, v.name)
                if smd is not None:
                    smd_values.append(smd)
        if smd_values:
            heterogeneity_score = round(float(np.mean(smd_values)), 4)

        # Never silently pool heterogeneous multi-domain populations
        pooling_allowed = False
        pooling_warning = (
            f"Multi-domain dataset detected via column '{domain_col}' ({', '.join(domain_values)}). "
            "Pooling heterogeneous domain populations into a single causal discovery, effect estimation, or SCM run "
            "can induce Simpson's paradox, domain confounding, and invalid causal mechanisms. "
            "Extract or filter to a single domain stratum before causal inference."
        )
        semantic_warning = (
            "Standardized or shared column names (such as 'baseline_covariate_1', 'intervention', or 'primary_outcome') "
            "must NOT be assumed to carry identical measurement units or causal meaning across distinct domains."
        )

    return DomainDetectionSummary(
        declared_domain=metadata.domain.domain_type,
        detected_domain=effective_domain,
        detection_confidence=round(detection_confidence, 3),
        detection_uncertainty=detection_uncertainty,
        detection_evidence=list(detection_evidence),
        user_confirmed_domain=user_confirmed_domain,
        multi_domain_detected=multi_domain,
        domain_column=domain_col,
        domain_values=list(domain_values),
        domain_strata=strata,
        pooling_allowed_by_default=pooling_allowed,
        pooling_risk_warning=pooling_warning,
        cross_domain_semantic_warning=semantic_warning,
        heterogeneity_score=heterogeneity_score,
    )


def build_multi_domain_comparison_report(
    *,
    dataset_id: str,
    version_id: str,
    df: pd.DataFrame,
    domain_summary: DomainDetectionSummary,
    variables: list[VariableIntelligenceProfile],
    registry: CIFRegistry,
) -> MultiDomainComparisonReport:
    """Build Phase 3 cross-domain comparison diagnostics with explicit comparability guard."""
    existing_slices: list[dict[str, str]] = []
    for ds in registry.datasets.values():
        if ds.extra_attributes.get("parent_dataset_id") == dataset_id:
            existing_slices.append(
                {
                    "dataset_id": ds.dataset_id,
                    "name": ds.name,
                    "domain_value": str(ds.extra_attributes.get("domain_slice_value", ds.domain.domain_type.value)),
                    "domain_type": ds.domain.domain_type.value,
                }
            )

    if not domain_summary.multi_domain_detected or not domain_summary.domain_column:
        return MultiDomainComparisonReport(
            dataset_id=dataset_id,
            version_id=version_id,
            multi_domain_detected=False,
            domain_column=None,
            strata=[],
            comparison_statistically_appropriate=False,
            comparison_rationale="Single-domain dataset: no multi-domain stratification column was detected.",
            pooling_prohibited_reason=None,
            semantic_caveat="All rows belong to a single declared domain.",
            variable_comparisons=[],
            existing_domain_slice_datasets=existing_slices,
        )

    domain_col = domain_summary.domain_column
    domain_values = domain_summary.domain_values
    comparisons: list[MultiDomainComparisonMetric] = []
    heterogeneous_count = 0

    for v in variables:
        if (
            v.is_numeric_native
            and not v.is_constant
            and v.effective_role not in (AdaptiveVariableRole.IDENTIFIER, AdaptiveVariableRole.DOMAIN_STRATIFIER)
        ):
            means, stds, miss, max_smd = _compute_variable_cross_domain_smd(
                df, domain_col, domain_values, v.name
            )
            het = bool(max_smd is not None and max_smd >= 0.25)
            if het:
                heterogeneous_count += 1
            note = (
                f"Substantial cross-domain distributional shift (max SMD = {max_smd:.2f}); do not pool across domains."
                if het and max_smd is not None
                else "Observed distributions overlap numerically, but semantic equivalence across domains is NOT assumed."
            )
            comparisons.append(
                MultiDomainComparisonMetric(
                    variable_name=v.name,
                    measurement_type=v.effective_measurement_type,
                    per_domain_mean=means,
                    per_domain_std=stds,
                    per_domain_missing_rate=miss,
                    max_standardized_mean_diff=max_smd,
                    heterogeneity_flag=het,
                    semantic_equivalence_assumed=False,
                    interpretation_note=note,
                )
            )

    eligible_strata = [s for s in domain_summary.domain_strata if s.eligible_for_standalone_analysis]
    statistically_appropriate = len(eligible_strata) >= 2
    rationale = (
        f"Descriptive stratum-by-stratum comparison is available across {len(eligible_strata)} strata "
        f"(n >= 30 each), with {heterogeneous_count} numeric variable(s) exhibiting cross-domain shift (max SMD >= 0.25). "
        "Compare domain-specific causal estimates side-by-side ONLY after running separate domain-specific pipelines; "
        "never pool raw strata or assume shared column names represent identical constructs."
        if statistically_appropriate
        else "Fewer than two strata meet minimum sample size (n >= 30) for reliable cross-domain comparison."
    )

    return MultiDomainComparisonReport(
        dataset_id=dataset_id,
        version_id=version_id,
        multi_domain_detected=True,
        domain_column=domain_col,
        strata=domain_summary.domain_strata,
        comparison_statistically_appropriate=statistically_appropriate,
        comparison_rationale=rationale,
        pooling_prohibited_reason=domain_summary.pooling_risk_warning,
        semantic_caveat=(
            domain_summary.cross_domain_semantic_warning
            or "Identical column names across domains do not guarantee identical semantic meaning or units."
        ),
        variable_comparisons=comparisons,
        existing_domain_slice_datasets=existing_slices,
    )


def extract_domain_slice_dataset(
    *,
    parent_dataset_id: str,
    domain_value: str,
    domain_column: str | None,
    dataset_name: str | None,
    registry: CIFRegistry,
) -> DomainSliceResponse:
    """Create an immutable, provenance-linked child dataset restricted to a single domain stratum."""
    parent_meta = registry.get_dataset_metadata(parent_dataset_id)
    parent_df, _, _ = registry.get_dataframe(parent_dataset_id, "raw")

    resolved_col = domain_column
    if resolved_col is None:
        for candidate in ("domain", "domain_type", "sector", "vertical"):
            if candidate in parent_df.columns:
                resolved_col = candidate
                break
    if resolved_col is None or resolved_col not in parent_df.columns:
        raise ValueError(
            f"Domain column '{resolved_col or 'domain'}' was not found in dataset '{parent_dataset_id}'."
        )

    target_val = domain_value.strip()
    mask = parent_df[resolved_col].astype(str).str.strip().str.lower() == target_val.lower()
    sliced_df = parent_df.loc[mask].copy()
    if sliced_df.empty:
        available = sorted({str(v).strip() for v in parent_df[resolved_col].dropna().unique().tolist()})
        raise ValueError(
            f"No rows found for {resolved_col}='{target_val}' in '{parent_dataset_id}'. Available values: {available}."
        )

    # Return existing slice cleanly if already extracted for the same parent/column/value
    for existing in registry.datasets.values():
        attrs = existing.extra_attributes
        if (
            attrs.get("parent_dataset_id") == parent_dataset_id
            and attrs.get("domain_slice_column") == resolved_col
            and str(attrs.get("domain_slice_value", "")).lower() == target_val.lower()
        ):
            return DomainSliceResponse(
                parent_dataset_id=parent_dataset_id,
                child_dataset_id=existing.dataset_id,
                domain_column=resolved_col,
                domain_value=target_val,
                resolved_domain_type=existing.domain.domain_type,
                row_count=int(existing.record_count or len(sliced_df)),
                column_count=len(existing.features),
                raw_storage_path=existing.source_uri,
                already_existed=True,
                provenance=existing.provenance,
            )

    resolved_domain_type = resolve_canonical_domain(target_val) or parent_meta.domain.domain_type
    if resolved_domain_type.value not in registry.domains.registered_domains():
        resolved_domain_type = parent_meta.domain.domain_type
    if resolved_domain_type.value not in registry.domains.registered_domains():
        resolved_domain_type = DomainType.HEALTHCARE
    safe_slug = "".join(ch if ch.isalnum() else "_" for ch in target_val.lower()).strip("_") or "slice"
    child_name = dataset_name.strip() if (dataset_name and dataset_name.strip()) else f"{parent_meta.name} [{target_val}]"
    filename = f"{parent_dataset_id}_{safe_slug}_domain_slice.csv"
    csv_bytes = sliced_df.to_csv(index=False).encode("utf-8")

    # Preserve declared causal roles from parent metadata
    treatment_col = next((f.name for f in parent_meta.features if f.role.value == "treatment"), None)
    outcome_col = next((f.name for f in parent_meta.features if f.role.value == "outcome"), None)
    confounders = [f.name for f in parent_meta.features if f.role.value == "confounder"]

    upload_resp, child_df = registry.ingestion_service.ingest_uploaded_file(
        filename=filename,
        content=csv_bytes,
        domain_type=resolved_domain_type,
        domain_registry=registry.domains,
        dataset_name=child_name,
        description=(
            f"Domain-specific slice extracted from parent dataset '{parent_dataset_id}' "
            f"where {resolved_col} == '{target_val}'. Parent raw data preserved unmodified."
        ),
        missing_data_policy=parent_meta.missing_data_policy,
        treatment_column=treatment_col,
        outcome_column=outcome_col,
        confounder_columns=confounders,
    )

    # Attach explicit lineage provenance
    upload_resp.metadata.extra_attributes.update(
        {
            "parent_dataset_id": parent_dataset_id,
            "domain_slice_column": resolved_col,
            "domain_slice_value": target_val,
            "multi_domain_origin": True,
        }
    )
    upload_resp.metadata.provenance.audit_notes.append(
        f"Extracted read-only domain slice '{target_val}' from '{parent_dataset_id}' on column '{resolved_col}' "
        f"({len(sliced_df)} of {len(parent_df)} rows). Parent dataset untouched."
    )
    upload_resp.metadata.provenance.extra_metadata["parent_dataset_id"] = parent_dataset_id
    upload_resp.metadata.provenance.extra_metadata["domain_slice_value"] = target_val

    # Persist metadata sidecar & register in live registry
    registry.datasets[upload_resp.dataset_id] = upload_resp.metadata
    registry.raw_dataframes[upload_resp.dataset_id] = child_df
    registry.dataset_processed_index.setdefault(upload_resp.dataset_id, [])

    return DomainSliceResponse(
        parent_dataset_id=parent_dataset_id,
        child_dataset_id=upload_resp.dataset_id,
        domain_column=resolved_col,
        domain_value=target_val,
        resolved_domain_type=resolved_domain_type,
        row_count=int(len(child_df)),
        column_count=int(len(child_df.columns)),
        raw_storage_path=upload_resp.raw_storage_path,
        already_existed=False,
        provenance=upload_resp.metadata.provenance,
    )
