"""Centralized Dataset Intelligence Service with Versioned Profile & Override Persistence.

Coordinates:
- Phase 1: Dataset Intelligence Profiler (`profiler.py`)
- Phase 2: Adaptive 8-Workspace Orchestrator (`orchestrator.py`)
- Phase 3: Multi-Domain Intelligence (`multi_domain.py`)
- Phase 4: Adaptive Scientific Validation (`validator.py`)
- Phase 6: Versioned profile persistence (`experiments/runs/dataset_intelligence/{dataset_id}/`)
  without ever mutating raw dataset files or existing historical analysis records.
"""

from __future__ import annotations

import json
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Any

from cif.dataset_intelligence.multi_domain import (
    build_domain_detection_summary,
    build_multi_domain_comparison_report,
    extract_domain_slice_dataset,
)
from cif.dataset_intelligence.orchestrator import build_workspace_recommendations
from cif.dataset_intelligence.profiler import profile_dataset_variables
from cif.dataset_intelligence.validator import run_adaptive_scientific_validation
from cif.schemas.common import DomainType, ProvenanceRecord
from cif.schemas.dataset import FeatureDataType, FeatureRole
from cif.schemas.dataset_intelligence import (
    AdaptiveMeasurementType,
    AdaptiveValidationRequest,
    AdaptiveValidationSummary,
    AdaptiveVariableRole,
    DatasetIntelligenceOverrideRequest,
    DatasetIntelligenceProfile,
    DatasetIntelligenceProfileVersionSummary,
    DomainSliceRequest,
    DomainSliceResponse,
    MultiDomainComparisonReport,
    VariableOverrideRecord,
)

if TYPE_CHECKING:
    from cif.core.registry import CIFRegistry


def _map_adaptive_role_to_feature_role(role: AdaptiveVariableRole) -> FeatureRole:
    mapping = {
        AdaptiveVariableRole.TREATMENT: FeatureRole.TREATMENT,
        AdaptiveVariableRole.OUTCOME: FeatureRole.OUTCOME,
        AdaptiveVariableRole.TARGET: FeatureRole.OUTCOME,
        AdaptiveVariableRole.CONFOUNDER: FeatureRole.CONFOUNDER,
        AdaptiveVariableRole.MEDIATOR: FeatureRole.MEDIATOR,
        AdaptiveVariableRole.IDENTIFIER: FeatureRole.IDENTIFIER,
        AdaptiveVariableRole.COVARIATE: FeatureRole.COVARIATE,
        AdaptiveVariableRole.POST_TREATMENT: FeatureRole.MEDIATOR,
        AdaptiveVariableRole.DOMAIN_STRATIFIER: FeatureRole.COVARIATE,
        AdaptiveVariableRole.TEMPORAL_INDEX: FeatureRole.COVARIATE,
        AdaptiveVariableRole.UNASSIGNED: FeatureRole.UNASSIGNED,
    }
    return mapping.get(role, FeatureRole.UNASSIGNED)


def _map_adaptive_type_to_feature_type(mtype: AdaptiveMeasurementType) -> FeatureDataType:
    mapping = {
        AdaptiveMeasurementType.CONTINUOUS: FeatureDataType.CONTINUOUS,
        AdaptiveMeasurementType.COUNT: FeatureDataType.COUNT,
        AdaptiveMeasurementType.BINARY: FeatureDataType.BINARY,
        AdaptiveMeasurementType.ORDINAL: FeatureDataType.ORDINAL,
        AdaptiveMeasurementType.CATEGORICAL: FeatureDataType.CATEGORICAL,
        AdaptiveMeasurementType.TEMPORAL: FeatureDataType.DATETIME,
        AdaptiveMeasurementType.IDENTIFIER: FeatureDataType.IDENTIFIER,
        AdaptiveMeasurementType.TEXT: FeatureDataType.TEXT,
        AdaptiveMeasurementType.CONSTANT: FeatureDataType.CATEGORICAL,
    }
    return mapping.get(mtype, FeatureDataType.CATEGORICAL)


class DatasetIntelligenceService:
    """Centralized, versioned Dataset Intelligence Engine for CIF."""

    def __init__(self, storage_dir: Path) -> None:
        self.storage_dir = storage_dir
        self.storage_dir.mkdir(parents=True, exist_ok=True)

    def _dataset_dir(self, dataset_id: str) -> Path:
        path = self.storage_dir / dataset_id
        path.mkdir(parents=True, exist_ok=True)
        return path

    def _overrides_path(self, dataset_id: str) -> Path:
        return self._dataset_dir(dataset_id) / "overrides.json"

    def _load_override_state(
        self, dataset_id: str
    ) -> tuple[dict[str, VariableOverrideRecord], DomainType | None, str | None, str]:
        path = self._overrides_path(dataset_id)
        if not path.exists():
            return {}, None, None, ""
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            return {}, None, None, ""
        records: dict[str, VariableOverrideRecord] = {}
        for item in raw.get("variable_overrides", []):
            try:
                rec = VariableOverrideRecord.model_validate(item)
                records[rec.column_name] = rec
            except Exception:
                continue
        confirmed_domain_raw = raw.get("confirmed_domain")
        confirmed_domain = DomainType(confirmed_domain_raw) if confirmed_domain_raw else None
        domain_col_override = raw.get("domain_column_override")
        reviewer_note = str(raw.get("reviewer_note", ""))
        return records, confirmed_domain, domain_col_override, reviewer_note

    def _save_override_state(
        self,
        dataset_id: str,
        overrides: dict[str, VariableOverrideRecord],
        confirmed_domain: DomainType | None,
        domain_column_override: str | None,
        reviewer_note: str,
    ) -> None:
        payload = {
            "dataset_id": dataset_id,
            "confirmed_domain": confirmed_domain.value if confirmed_domain else None,
            "domain_column_override": domain_column_override,
            "reviewer_note": reviewer_note,
            "updated_at": datetime.now(timezone.utc).isoformat(),
            "variable_overrides": [rec.model_dump(mode="json") for rec in overrides.values()],
        }
        self._overrides_path(dataset_id).write_text(json.dumps(payload, indent=2), encoding="utf-8")

    def _existing_profile_files(self, dataset_id: str) -> list[Path]:
        d = self._dataset_dir(dataset_id)
        files = sorted(
            d.glob("profile_v*.json"),
            key=lambda p: int(p.stem.replace("profile_v", "")) if p.stem.replace("profile_v", "").isdigit() else 0,
        )
        return files

    def _next_version_number(self, dataset_id: str) -> int:
        files = self._existing_profile_files(dataset_id)
        if not files:
            return 1
        last = files[-1].stem.replace("profile_v", "")
        return int(last) + 1 if last.isdigit() else len(files) + 1

    def list_profile_versions(self, dataset_id: str) -> list[DatasetIntelligenceProfileVersionSummary]:
        summaries: list[DatasetIntelligenceProfileVersionSummary] = []
        for fpath in self._existing_profile_files(dataset_id):
            try:
                prof = DatasetIntelligenceProfile.model_validate_json(fpath.read_text(encoding="utf-8"))
                summaries.append(
                    DatasetIntelligenceProfileVersionSummary(
                        profile_id=prof.profile_id,
                        profile_version=prof.profile_version,
                        dataset_id=prof.dataset_id,
                        dataset_version=prof.dataset_version,
                        schema_hash=prof.schema_hash,
                        override_count=len(prof.user_overrides),
                        generated_at=prof.generated_at,
                        trigger_reason=prof.trigger_reason,
                    )
                )
            except Exception:
                continue
        return list(reversed(summaries))

    def build_and_persist_profile(
        self,
        *,
        dataset_id: str,
        registry: CIFRegistry,
        version_id: str = "raw",
        trigger_reason: str = "profile_refresh",
        persist_new_version: bool = True,
    ) -> DatasetIntelligenceProfile:
        """Compute complete Phases 1–4 Dataset Intelligence Profile grounded in live data & registry."""
        metadata = registry.get_dataset_metadata(dataset_id)
        df, record_state, resolved_version = registry.get_dataframe(dataset_id, version_id)
        overrides, confirmed_domain, domain_col_override, reviewer_note = self._load_override_state(dataset_id)

        (
            _quality_report,
            quality_snapshot,
            variables,
            alerts,
            domain_col,
            domain_vals,
            detected_domain,
            domain_conf,
            domain_evidence,
        ) = profile_dataset_variables(
            dataset_id=dataset_id,
            df=df,
            metadata=metadata,
            quality_engine=registry.quality_engine,
            version_id=resolved_version,
            record_state=record_state,
            overrides=overrides,
            domain_column_override=domain_col_override,
        )

        domain_summary = build_domain_detection_summary(
            df=df,
            metadata=metadata,
            variables=variables,
            domain_col=domain_col,
            domain_values=domain_vals,
            detected_domain=detected_domain,
            detection_confidence=domain_conf,
            detection_evidence=domain_evidence,
            user_confirmed_domain=confirmed_domain,
        )

        workspace_recs = build_workspace_recommendations(
            dataset_id=dataset_id,
            metadata=metadata,
            quality=quality_snapshot,
            domain_summary=domain_summary,
            variables=variables,
            alerts=alerts,
            registry=registry,
        )

        adaptive_validation = run_adaptive_scientific_validation(
            dataset_id=dataset_id,
            version_id=resolved_version,
            df=df,
            metadata=metadata,
            quality=quality_snapshot,
            domain_summary=domain_summary,
            variables=variables,
            registry=registry,
        )

        # Build plain-language executive summary + next steps
        treatments = [v.name for v in variables if v.effective_role == AdaptiveVariableRole.TREATMENT]
        outcomes = [v.name for v in variables if v.effective_role in (AdaptiveVariableRole.OUTCOME, AdaptiveVariableRole.TARGET)]
        summary_parts = [
            f"'{metadata.name}' contains {quality_snapshot.row_count} records across {quality_snapshot.column_count} columns.",
        ]
        if domain_summary.multi_domain_detected:
            summary_parts.append(
                f"Detected {len(domain_summary.domain_values)} distinct domains in column '{domain_summary.domain_column}' "
                f"({', '.join(domain_summary.domain_values)}): analyze each domain separately instead of pooling."
            )
        else:
            summary_parts.append(
                f"Detected domain: {domain_summary.detected_domain.value} "
                f"(confidence {domain_summary.detection_confidence * 100:.0f}%, uncertainty: {domain_summary.detection_uncertainty.value})."
            )
        if treatments or outcomes:
            summary_parts.append(
                f"Candidate treatment(s): {', '.join(treatments) or 'none confirmed'}; "
                f"candidate outcome(s): {', '.join(outcomes) or 'none confirmed'}."
            )
        if quality_snapshot.categorical_columns:
            summary_parts.append(
                f"{len(quality_snapshot.categorical_columns)} categorical/text column(s) are preserved raw without silent numeric conversion."
            )

        next_steps: list[str] = []
        if domain_summary.multi_domain_detected:
            next_steps.append(
                f"Extract a single-domain slice from '{domain_summary.domain_column}' before running causal discovery or effect estimation."
            )
        if any(not v.user_confirmed and v.role_uncertainty.value == "high" for v in variables):
            next_steps.append("Review and confirm inferred variable roles below to reduce role ambiguity.")
        if alerts:
            high_alerts = [a for a in alerts if a.severity == "high"]
            if high_alerts:
                next_steps.append(
                    f"Address {len(high_alerts)} high-priority leakage/post-treatment alert(s) before selecting predictors or confounders."
                )
        if not next_steps:
            next_steps.append("Proceed to Predictive Modeling or Causal Discovery with explicit temporal constraints.")

        warnings: list[str] = []
        if domain_summary.pooling_risk_warning:
            warnings.append(domain_summary.pooling_risk_warning)
        if domain_summary.cross_domain_semantic_warning:
            warnings.append(domain_summary.cross_domain_semantic_warning)
        warnings.extend(quality_snapshot.quality_warnings)

        unresolved_assumptions = [
            "Automated variable roles are empirical hypotheses until explicitly confirmed by a domain expert.",
            "Observational data alone cannot verify causal sufficiency (absence of unmeasured confounding).",
            "Temporal ordering between covariates, treatment, mediators, and outcomes must be declared prior to causal discovery.",
        ]
        if domain_summary.multi_domain_detected:
            unresolved_assumptions.append(
                "Identical column names across domains are NOT assumed to measure identical constructs or units."
            )

        existing_files = self._existing_profile_files(dataset_id)
        if persist_new_version or not existing_files:
            profile_version = self._next_version_number(dataset_id)
        else:
            last = existing_files[-1].stem.replace("profile_v", "")
            profile_version = int(last) if last.isdigit() else len(existing_files)

        profile_id = f"dip-{dataset_id}-v{profile_version}-{uuid.uuid4().hex[:6]}"
        provenance = ProvenanceRecord(
            source_id=f"dataset_intelligence:{dataset_id}:{resolved_version}",
            config_hash=metadata.schema_hash,
            assumptions_preserved=list(metadata.provenance.assumptions_preserved),
            audit_notes=[
                f"Dataset Intelligence Profile v{profile_version} generated ({trigger_reason}).",
                "Zero raw records or categorical values were silently converted or mutated.",
                f"Applied {len(overrides)} user-confirmed variable override(s).",
            ],
            extra_metadata={
                "profile_version": profile_version,
                "dataset_version": resolved_version,
                "multi_domain_detected": domain_summary.multi_domain_detected,
                "override_count": len(overrides),
            },
        )

        profile = DatasetIntelligenceProfile(
            profile_id=profile_id,
            profile_version=profile_version,
            dataset_id=dataset_id,
            dataset_name=metadata.name,
            dataset_version=resolved_version,
            schema_hash=metadata.schema_hash,
            trigger_reason=trigger_reason,
            executive_summary=" ".join(summary_parts),
            recommended_next_steps=next_steps,
            quality_summary=quality_snapshot,
            domain_detection=domain_summary,
            variables=variables,
            leakage_and_temporal_alerts=alerts,
            workspace_recommendations=workspace_recs,
            adaptive_validation=adaptive_validation,
            warnings=warnings,
            unresolved_assumptions=unresolved_assumptions,
            user_overrides=list(overrides.values()),
            reviewer_note=reviewer_note,
            provenance=provenance,
        )

        if persist_new_version or not existing_files:
            out_path = self._dataset_dir(dataset_id) / f"profile_v{profile_version}.json"
            out_path.write_text(profile.model_dump_json(indent=2), encoding="utf-8")

        return profile

    def apply_user_overrides(
        self,
        *,
        dataset_id: str,
        request: DatasetIntelligenceOverrideRequest,
        registry: CIFRegistry,
        version_id: str = "raw",
    ) -> DatasetIntelligenceProfile:
        """Persist user-confirmed variable/domain corrections and emit a new versioned profile."""
        metadata = registry.get_dataset_metadata(dataset_id)
        df, _, _ = registry.get_dataframe(dataset_id, version_id)
        existing_cols = set(df.columns)

        overrides, confirmed_domain, domain_col_override, reviewer_note = self._load_override_state(dataset_id)
        if request.confirmed_domain is not None:
            confirmed_domain = request.confirmed_domain
        if request.domain_column_override is not None:
            if request.domain_column_override != "" and request.domain_column_override not in existing_cols:
                raise ValueError(
                    f"Domain column override '{request.domain_column_override}' does not exist in dataset '{dataset_id}'."
                )
            domain_col_override = request.domain_column_override
        if request.reviewer_note:
            reviewer_note = request.reviewer_note.strip()

        for item in request.variable_overrides:
            if item.column_name not in existing_cols:
                raise ValueError(
                    f"Column '{item.column_name}' does not exist in dataset '{dataset_id}'."
                )
            rec = VariableOverrideRecord(
                column_name=item.column_name,
                measurement_type=item.measurement_type,
                role=item.role,
                is_post_treatment=item.is_post_treatment,
                is_target_leakage=item.is_target_leakage,
                temporal_tier=item.temporal_tier,
                rationale=item.rationale.strip(),
            )
            overrides[item.column_name] = rec

            # Sync confirmed role/type into in-memory DatasetMetadata feature declaration (without mutating raw CSV!)
            for feat in metadata.features:
                if feat.name == item.column_name:
                    if item.role is not None:
                        feat.role = _map_adaptive_role_to_feature_role(item.role)
                    if item.measurement_type is not None:
                        feat.data_type = _map_adaptive_type_to_feature_type(item.measurement_type)
                    break

        if confirmed_domain is not None and confirmed_domain.value in registry.domains.registered_domains():
            adapter = registry.domains.get(confirmed_domain)
            metadata.domain = adapter.get_domain_identification(subdomain=metadata.domain.subdomain)

        self._save_override_state(
            dataset_id=dataset_id,
            overrides=overrides,
            confirmed_domain=confirmed_domain,
            domain_column_override=domain_col_override,
            reviewer_note=reviewer_note,
        )

        return self.build_and_persist_profile(
            dataset_id=dataset_id,
            registry=registry,
            version_id=version_id,
            trigger_reason="user_override_confirmed",
            persist_new_version=True,
        )

    def validate_for_execution(
        self,
        *,
        dataset_id: str,
        request: AdaptiveValidationRequest,
        registry: CIFRegistry,
    ) -> AdaptiveValidationSummary:
        """Run Phase 4 targeted pre-execution adaptive scientific validation."""
        metadata = registry.get_dataset_metadata(dataset_id)
        df, record_state, resolved_version = registry.get_dataframe(dataset_id, request.version_id)
        overrides, confirmed_domain, domain_col_override, _ = self._load_override_state(dataset_id)
        (
            _qr,
            quality_snapshot,
            variables,
            _alerts,
            domain_col,
            domain_vals,
            detected_domain,
            domain_conf,
            domain_evidence,
        ) = profile_dataset_variables(
            dataset_id=dataset_id,
            df=df,
            metadata=metadata,
            quality_engine=registry.quality_engine,
            version_id=resolved_version,
            record_state=record_state,
            overrides=overrides,
            domain_column_override=domain_col_override,
        )
        domain_summary = build_domain_detection_summary(
            df=df,
            metadata=metadata,
            variables=variables,
            domain_col=domain_col,
            domain_values=domain_vals,
            detected_domain=detected_domain,
            detection_confidence=domain_conf,
            detection_evidence=domain_evidence,
            user_confirmed_domain=confirmed_domain,
        )
        return run_adaptive_scientific_validation(
            dataset_id=dataset_id,
            version_id=resolved_version,
            df=df,
            metadata=metadata,
            quality=quality_snapshot,
            domain_summary=domain_summary,
            variables=variables,
            registry=registry,
            request=request,
        )

    def compare_domains(
        self,
        *,
        dataset_id: str,
        registry: CIFRegistry,
        version_id: str = "raw",
    ) -> MultiDomainComparisonReport:
        """Run Phase 3 multi-domain stratum comparison diagnostics."""
        metadata = registry.get_dataset_metadata(dataset_id)
        df, record_state, resolved_version = registry.get_dataframe(dataset_id, version_id)
        overrides, confirmed_domain, domain_col_override, _ = self._load_override_state(dataset_id)
        (
            _qr,
            _qs,
            variables,
            _alerts,
            domain_col,
            domain_vals,
            detected_domain,
            domain_conf,
            domain_evidence,
        ) = profile_dataset_variables(
            dataset_id=dataset_id,
            df=df,
            metadata=metadata,
            quality_engine=registry.quality_engine,
            version_id=resolved_version,
            record_state=record_state,
            overrides=overrides,
            domain_column_override=domain_col_override,
        )
        domain_summary = build_domain_detection_summary(
            df=df,
            metadata=metadata,
            variables=variables,
            domain_col=domain_col,
            domain_values=domain_vals,
            detected_domain=detected_domain,
            detection_confidence=domain_conf,
            detection_evidence=domain_evidence,
            user_confirmed_domain=confirmed_domain,
        )
        return build_multi_domain_comparison_report(
            dataset_id=dataset_id,
            version_id=resolved_version,
            df=df,
            domain_summary=domain_summary,
            variables=variables,
            registry=registry,
        )

    def extract_domain_slice(
        self,
        *,
        dataset_id: str,
        request: DomainSliceRequest,
        registry: CIFRegistry,
    ) -> DomainSliceResponse:
        """Materialize a provenance-linked child dataset for a single domain stratum."""
        resp = extract_domain_slice_dataset(
            parent_dataset_id=dataset_id,
            domain_value=request.domain_value,
            domain_column=request.domain_column,
            dataset_name=request.dataset_name,
            registry=registry,
        )
        # Ensure child dataset gets its own initial Dataset Intelligence Profile
        if not resp.already_existed:
            self.build_and_persist_profile(
                dataset_id=resp.child_dataset_id,
                registry=registry,
                version_id="raw",
                trigger_reason=f"domain_slice_from_{dataset_id}",
                persist_new_version=True,
            )
        return resp
