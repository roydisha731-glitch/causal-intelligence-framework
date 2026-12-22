"""Predictive Explainability Orchestrator (Stage 9 — Associational Only)."""

from __future__ import annotations

import time
import uuid

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from cif.core.exceptions import ExplainabilityRefusedError, ExplainabilityValidationError
from cif.explainability.diagnostics import ExplainabilityDiagnosticsEngine
from cif.explainability.feature_attribution import FeatureAttributionEngine
from cif.explainability.metadata_manager import ExplainabilityMetadataManager
from cif.explainability.provenance import ExplainabilityProvenanceBuilder
from cif.explainability.registry import ExplainabilityMethodRegistry
from cif.explainability.uncertainty import ExplainabilityUncertaintyBuilder
from cif.explainability.validator import ExplainabilityValidator
from cif.predictive_engine.service import PredictiveIntelligenceService
from cif.schemas.common import AssumptionStatus, CausalAssumption, EpistemicStatus
from cif.schemas.explainability import (
    ExplanationResultRecord,
    ExplanationStatus,
    ExplanationType,
    PredictiveComparisonReport,
    PredictiveGlobalExplanationRequest,
    PredictiveLocalExplanationRequest,
)


class PredictiveExplainer:
    """Produces strictly associational global/local predictive explanations and comparisons."""

    def __init__(
        self,
        registry: ExplainabilityMethodRegistry,
        validator: ExplainabilityValidator,
        attribution_engine: FeatureAttributionEngine,
        diagnostics: ExplainabilityDiagnosticsEngine,
        uncertainty: ExplainabilityUncertaintyBuilder,
        provenance: ExplainabilityProvenanceBuilder,
        metadata: ExplainabilityMetadataManager,
    ) -> None:
        self._registry = registry
        self._validator = validator
        self._attributions = attribution_engine
        self._diagnostics = diagnostics
        self._uncertainty = uncertainty
        self._provenance = provenance
        self._metadata = metadata

    @staticmethod
    def _load_pipeline(predictive_service: PredictiveIntelligenceService, model_id: str):
        meta = predictive_service.get_model(model_id)
        pipeline = predictive_service.pipelines.get(model_id)
        if pipeline is None:
            pipeline = predictive_service.store.load_pipeline(meta.artifact_path)
        return meta, pipeline

    def explain_global(
        self,
        request: PredictiveGlobalExplanationRequest,
        predictive_service: PredictiveIntelligenceService,
        df: pd.DataFrame,
        *,
        dataset_schema_hash: str | None = None,
    ) -> ExplanationResultRecord:
        started = time.perf_counter()
        meta, pipeline = self._load_pipeline(predictive_service, request.model_id)
        val = self._validator.validate_predictive(ExplanationType.PREDICTIVE_GLOBAL, request.method, meta)
        if not val.valid:
            raise ExplainabilityRefusedError(
                val.refusal_reason or "Predictive global explanation refused.",
                details=val.model_dump(mode="json"),
            )

        descriptor = self._registry.get_method(request.method)
        assert descriptor is not None
        out = self._attributions.compute_global(
            request.method,
            pipeline,
            meta,
            df,
            n_repeats=request.n_repeats,
            max_background_samples=request.max_background_samples,
            random_seed=request.random_seed,
        )
        diag = self._diagnostics.build_predictive_diagnostics(
            df, meta.feature_columns, additivity_error=out.additivity_error, extra_notes=out.notes
        )
        unc = self._uncertainty.for_predictive(
            descriptor,
            sample_size=int(out.reference_summary.get("reference_sample_size", len(df))),
            correlated_warning=len(diag.correlated_feature_pairs) > 0,
            model_algorithm=meta.algorithm.value,
        )

        top3 = ", ".join(f"{a.feature} ({a.attribution_value:.4f})" for a in out.attributions[:3])
        warnings = list(val.warnings) + list(diag.attribution_stability_warnings)
        status = (
            ExplanationStatus.QUALIFIED_WITH_WARNINGS
            if warnings
            else ExplanationStatus.COMPLETED_UNDER_ASSUMPTIONS
        )

        return ExplanationResultRecord(
            explanation_id=f"exp-{uuid.uuid4().hex[:8]}",
            explanation_type=ExplanationType.PREDICTIVE_GLOBAL,
            method=request.method,
            method_display_name=descriptor.display_name,
            status=status,
            dataset_id=meta.dataset_id,
            dataset_schema_hash=dataset_schema_hash,
            model_id=meta.model_id,
            is_causal_claim=False,
            epistemic_status=EpistemicStatus.ASSOCIATIONAL_ONLY,
            epistemic_disclaimer=self._provenance.predictive_disclaimer(descriptor.display_name, meta.model_id),
            summary=(
                f"Global associational feature attribution ({descriptor.display_name}) for '{meta.model_name}' "
                f"predicting '{meta.target_column}'. Top features by predictive reliance: {top3}."
            ),
            feature_attributions=out.attributions,
            baseline_value=out.baseline_value,
            prediction_target=meta.target_column,
            structured_breakdown={
                "model_algorithm": meta.algorithm.value,
                "task_type": meta.task_type.value,
                "model_version": meta.model_version,
                "top_features": [a.feature for a in out.attributions[:5]],
            },
            assumptions=[
                CausalAssumption(
                    assumption_id=f"pred-exp-{i + 1}",
                    name=f"Attribution Method Assumption {i + 1}",
                    description=txt,
                    status=AssumptionStatus.DECLARED_UNTESTED,
                    testable=False,
                )
                for i, txt in enumerate(descriptor.assumptions)
            ],
            warnings=warnings,
            limitations=list(descriptor.limitations),
            diagnostics=diag,
            uncertainty=unc,
            reference_data_summary=out.reference_summary,
            provenance=self._provenance.build_lineage(
                explanation_type=ExplanationType.PREDICTIVE_GLOBAL.value,
                method=request.method.value,
                dataset_id=meta.dataset_id,
                dataset_schema_hash=dataset_schema_hash,
                model_id=meta.model_id,
                extra={"model_version": meta.model_version, "algorithm": meta.algorithm.value},
            ),
            random_seed=request.random_seed,
            library_versions=self._metadata.get_library_versions(),
            execution_duration_ms=round((time.perf_counter() - started) * 1000.0, 2),
        )

    def explain_local(
        self,
        request: PredictiveLocalExplanationRequest,
        predictive_service: PredictiveIntelligenceService,
        df: pd.DataFrame,
        *,
        dataset_schema_hash: str | None = None,
    ) -> ExplanationResultRecord:
        started = time.perf_counter()
        meta, pipeline = self._load_pipeline(predictive_service, request.model_id)
        val = self._validator.validate_predictive(ExplanationType.PREDICTIVE_LOCAL, request.method, meta)
        if not val.valid:
            raise ExplainabilityRefusedError(
                val.refusal_reason or "Predictive local explanation refused.",
                details=val.model_dump(mode="json"),
            )

        if request.record is not None:
            missing_feats = [f for f in meta.feature_columns if f not in request.record]
            if missing_feats:
                raise ExplainabilityValidationError(
                    f"Local explanation record is missing required model feature(s): {', '.join(missing_feats)}."
                )
            instance_rec = {f: request.record[f] for f in meta.feature_columns}
            instance_source = "explicit_record"
        else:
            assert request.dataset_row_index is not None
            if request.dataset_row_index >= len(df):
                raise ExplainabilityValidationError(
                    f"dataset_row_index {request.dataset_row_index} out of bounds for dataset (n={len(df)})."
                )
            row = df.iloc[request.dataset_row_index]
            instance_rec = {f: row[f].item() if hasattr(row[f], "item") else row[f] for f in meta.feature_columns}
            instance_source = f"dataset_row_index:{request.dataset_row_index}"

        descriptor = self._registry.get_method(request.method)
        assert descriptor is not None
        out = self._attributions.compute_local(
            request.method,
            pipeline,
            meta,
            df,
            instance_rec,
            max_background_samples=request.max_background_samples,
            n_shapley_permutations=request.n_shapley_permutations,
            random_seed=request.random_seed,
        )
        diag = self._diagnostics.build_predictive_diagnostics(
            df, meta.feature_columns, additivity_error=out.additivity_error, extra_notes=out.notes
        )
        unc = self._uncertainty.for_predictive(
            descriptor,
            sample_size=int(out.reference_summary.get("background_sample_size", len(df))),
            correlated_warning=len(diag.correlated_feature_pairs) > 0,
            model_algorithm=meta.algorithm.value,
        )

        top_drivers = ", ".join(
            f"{a.feature} ({'+' if a.attribution_value >= 0 else ''}{a.attribution_value:.4f})"
            for a in out.attributions[:3]
        )
        warnings = list(val.warnings) + list(diag.attribution_stability_warnings)
        status = (
            ExplanationStatus.QUALIFIED_WITH_WARNINGS
            if warnings
            else ExplanationStatus.COMPLETED_UNDER_ASSUMPTIONS
        )

        return ExplanationResultRecord(
            explanation_id=f"exp-{uuid.uuid4().hex[:8]}",
            explanation_type=ExplanationType.PREDICTIVE_LOCAL,
            method=request.method,
            method_display_name=descriptor.display_name,
            status=status,
            dataset_id=meta.dataset_id,
            dataset_schema_hash=dataset_schema_hash,
            model_id=meta.model_id,
            prediction_id=request.prediction_id,
            is_causal_claim=False,
            epistemic_status=EpistemicStatus.ASSOCIATIONAL_ONLY,
            epistemic_disclaimer=self._provenance.predictive_disclaimer(descriptor.display_name, meta.model_id),
            summary=(
                f"Local associational prediction explanation ({descriptor.display_name}) for '{meta.model_name}': "
                f"baseline={out.baseline_value}, output={out.predicted_value}. Largest contributors: {top_drivers}."
            ),
            feature_attributions=out.attributions,
            baseline_value=out.baseline_value,
            predicted_value=out.predicted_value,
            prediction_target=meta.target_column,
            structured_breakdown={
                "instance_source": instance_source,
                "instance_values": instance_rec,
                "model_algorithm": meta.algorithm.value,
                "task_type": meta.task_type.value,
                "additivity_error": out.additivity_error,
            },
            assumptions=[
                CausalAssumption(
                    assumption_id=f"pred-local-{i + 1}",
                    name=f"Local Attribution Assumption {i + 1}",
                    description=txt,
                    status=AssumptionStatus.DECLARED_UNTESTED,
                    testable=False,
                )
                for i, txt in enumerate(descriptor.assumptions)
            ],
            warnings=warnings,
            limitations=list(descriptor.limitations),
            diagnostics=diag,
            uncertainty=unc,
            reference_data_summary=out.reference_summary,
            provenance=self._provenance.build_lineage(
                explanation_type=ExplanationType.PREDICTIVE_LOCAL.value,
                method=request.method.value,
                dataset_id=meta.dataset_id,
                dataset_schema_hash=dataset_schema_hash,
                model_id=meta.model_id,
                prediction_id=request.prediction_id,
                extra={"instance_source": instance_source},
            ),
            random_seed=request.random_seed,
            library_versions=self._metadata.get_library_versions(),
            execution_duration_ms=round((time.perf_counter() - started) * 1000.0, 2),
        )

    @staticmethod
    def compare_explanations(records: list[ExplanationResultRecord]) -> PredictiveComparisonReport:
        for r in records:
            if r.explanation_type not in (ExplanationType.PREDICTIVE_GLOBAL, ExplanationType.PREDICTIVE_LOCAL):
                raise ExplainabilityValidationError(
                    f"Explanation '{r.explanation_id}' is type '{r.explanation_type.value}', not a predictive attribution."
                )

        model_ids = {r.model_id for r in records}
        same_model = len(model_ids) == 1
        shared = sorted(set.intersection(*({a.feature for a in r.feature_attributions} for r in records)))
        ranks_by_exp = {
            r.explanation_id: {a.feature: a.rank for a in r.feature_attributions}
            for r in records
        }
        top3_sets = [{a.feature for a in r.feature_attributions[:3]} for r in records]
        union_top3 = set.union(*top3_sets) if top3_sets else set()
        inter_top3 = set.intersection(*top3_sets) if top3_sets else set()
        jaccard = round(len(inter_top3) / len(union_top3), 4) if union_top3 else None

        spearman_val: float | None = None
        if len(records) >= 2 and len(shared) >= 2:
            r1 = [ranks_by_exp[records[0].explanation_id][f] for f in shared]
            r2 = [ranks_by_exp[records[1].explanation_id][f] for f in shared]
            rho, _ = spearmanr(r1, r2)
            if np.isfinite(rho):
                spearman_val = round(float(rho), 4)

        return PredictiveComparisonReport(
            explanation_ids=[r.explanation_id for r in records],
            same_model_id=same_model,
            model_id=next(iter(model_ids)) if same_model else None,
            methods_compared={r.explanation_id: r.method.value for r in records},
            shared_features=shared,
            top3_overlap_jaccard=jaccard,
            spearman_rank_correlation=spearman_val,
            feature_ranks_by_explanation=ranks_by_exp,
            interpretation_note=(
                "Agreement across predictive attribution methods reflects consistency of associational model reliance ONLY "
                "and NEVER establishes causal importance."
            ),
        )
