"""Authoritative registry for CIF's 15 pipeline stages, 12 modules, and dataset/experiment stores."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

from cif.abstention import AbstentionService
from cif.causal_discovery import CausalDiscoveryService
from cif.causal_estimation import CausalEffectEstimationService
from cif.causal_identification import CausalIdentificationService
from cif.core.exceptions import ResourceNotFoundError
from cif.core.interfaces import CIFModuleInterface
from cif.counterfactual_engine import CounterfactualInterventionService
from cif.data_input import DataIngestionService
from cif.dataset_intelligence import DatasetIntelligenceService
from cif.decision_engine import DecisionIntelligenceService
from cif.domain_adapters import DomainAdapterRegistry, create_default_domain_registry
from cif.evidence_check import EvidenceCheckService
from cif.explainability import ExplainabilityService
from cif.monitoring import MonitoringService
from cif.pipeline_orchestrator import PipelineOrchestratorService
from cif.predictive_engine import PredictiveIntelligenceService
from cif.preprocessing import DataQualityEngine, PreprocessingEngine
from cif.recommendations import RecommendationService
from cif.reliability import ReliabilityService
from cif.schemas.common import ImplementationStatus
from cif.schemas.dataset import DatasetMetadata
from cif.schemas.ingestion import (
    DatasetRecordState,
    PreprocessingConfigRecord,
    PreprocessingResult,
)
from cif.schemas.pipeline import ExperimentRecord, PipelineBranch, PipelineStageDescriptor

if TYPE_CHECKING:
    import pandas as pd


def build_canonical_pipeline_stages() -> list[PipelineStageDescriptor]:
    """Return the redesigned 6 core operational stages powering all 8 CIF capability workspaces."""
    return [
        PipelineStageDescriptor(
            stage_number=1,
            stage_id="data_intelligence",
            name="Data Intelligence",
            backend_module="data_input",
            backend_modules=["data_input", "preprocessing", "dataset_intelligence"],
            branch=PipelineBranch.INPUT_PREPROCESSING,
            status=ImplementationStatus.IMPLEMENTED,
            algorithmic_capabilities_implemented=True,
            description=(
                "Ingests CSV, Excel, and JSON datasets with SHA-256 provenance, profiles numerical, categorical, "
                "binary, ordinal, temporal, and identifier variables without silent coercion, detects missingness, "
                "multi-domain strata, leakage risks, and candidate roles, and executes auditable preprocessing."
            ),
            internal_operations=[
                "Dataset ingestion and registration (SHA-256 immutable raw snapshot)",
                "Schema and variable-type detection (zero silent categorical-to-numeric conversion)",
                "Data quality, missingness, duplicate, and constant-column assessment",
                "Domain detection, multi-domain anti-pooling governance, and dataset profiling",
                "Candidate variable-role identification with confidence/uncertainty and user overrides",
                "Explicit, auditable Stage 2 preprocessing preserving raw immutability",
            ],
            connected_workspaces=[
                "data_intelligence",
                "predictive_causal",
                "causal_discovery_identification",
                "effect_counterfactuals",
                "explainability_reliability",
                "evidence_robustness",
                "decision_recommendations",
                "monitoring_feedback",
            ],
            mandatory_safeguards=[
                "Raw data immutability",
                "No silent categorical-to-numeric coercion",
                "No silent missing-value imputation",
                "Multi-domain anti-pooling and semantic non-equivalence guards",
            ],
            legacy_stage_numbers=[1, 2],
            inputs=["CSV / Excel / JSON Files", "DomainAdapter Rules", "Stage 6 Monitoring Feedback Signals"],
            outputs=["DatasetMetadata", "DataQualityReport", "Versioned DatasetIntelligenceProfile", "Audited Dataset"],
            upstream_stages=[6],
            downstream_stages=[2, 3],
            feedback_targets=[],
            planned_phase="Core Operational Stage 1",
        ),
        PipelineStageDescriptor(
            stage_number=2,
            stage_id="predictive_intelligence",
            name="Predictive Intelligence",
            backend_module="predictive_engine",
            backend_modules=["predictive_engine"],
            branch=PipelineBranch.PREDICTIVE_BRANCH,
            status=ImplementationStatus.IMPLEMENTED,
            algorithmic_capabilities_implemented=True,
            description=(
                "Parallel associational modeling branch handling train-only feature preparation, classification "
                "and regression baselines, split-separated validation, and prediction diagnostics locked strictly "
                "to EpistemicStatus.ASSOCIATIONAL_ONLY."
            ),
            internal_operations=[
                "Leak-free train-only feature preparation",
                "Classification and regression model training",
                "Split-separated validation and cross-model comparison",
                "Single/batch prediction and associational diagnostics",
            ],
            connected_workspaces=["predictive_causal", "explainability_reliability"],
            mandatory_safeguards=[
                "Locked to EpistemicStatus.ASSOCIATIONAL_ONLY",
                "Target-leakage and identifier exclusion checks",
                "Never equates predictive metrics with causal effect",
            ],
            legacy_stage_numbers=[3],
            inputs=["Audited Dataset (Stage 1)", "PredictiveTaskConfig"],
            outputs=["TrainedModelMetadata", "ModelEvaluationReport", "PredictionResult (associational_only)"],
            upstream_stages=[1],
            downstream_stages=[6],
            feedback_targets=[],
            planned_phase="Core Operational Stage 2",
        ),
        PipelineStageDescriptor(
            stage_number=3,
            stage_id="causal_discovery",
            name="Causal Discovery",
            backend_module="causal_discovery",
            backend_modules=["causal_discovery"],
            branch=PipelineBranch.CAUSAL_BRANCH,
            status=ImplementationStatus.IMPLEMENTED,
            algorithmic_capabilities_implemented=True,
            description=(
                "Discovers candidate causal graphs (DAGs and partially directed CPDAGs) using PC and GES with "
                "explicit temporal tiers and domain constraints, validates structural acyclicity and temporal "
                "plausibility, and preserves unresolved CPDAG ambiguity transparently."
            ),
            internal_operations=[
                "Causal structure discovery (PC, GES, bootstrap stability)",
                "Candidate graph construction (DAG / CPDAG) with edge origin tagging",
                "Temporal tier and forbidden/required domain constraint enforcement",
                "Graph validation, temporal contradiction auditing, and CPDAG ambiguity assessment",
            ],
            connected_workspaces=[
                "causal_discovery_identification",
                "effect_counterfactuals",
                "evidence_robustness",
                "decision_recommendations",
            ],
            mandatory_safeguards=[
                "Never silently converts an unresolved CPDAG into a DAG",
                "Enforces temporal ordering and immutable-attribute constraints",
                "Blocks pooled multi-domain discovery unless explicitly justified",
            ],
            legacy_stage_numbers=[4, 5],
            inputs=["Audited Numeric Dataset (Stage 1)", "DiscoveryConfig", "DomainKnowledgeConstraints"],
            outputs=["DiscoveryResultRecord", "Validated CandidateCausalGraph (DAG/CPDAG)", "GraphValidationReport"],
            upstream_stages=[1],
            downstream_stages=[4],
            feedback_targets=[],
            planned_phase="Core Operational Stage 3",
        ),
        PipelineStageDescriptor(
            stage_number=4,
            stage_id="causal_identification",
            name="Causal Identification",
            backend_module="causal_identification",
            backend_modules=["causal_identification"],
            branch=PipelineBranch.CAUSAL_BRANCH,
            status=ImplementationStatus.IMPLEMENTED,
            algorithmic_capabilities_implemented=True,
            description=(
                "Formally defines causal estimands (ATE/ATT), audits confounding and post-treatment mediators, "
                "computes exact backdoor adjustment sets, frontdoor/IV assessments, and CPDAG admissible-orientation "
                "invariance diagnostics, and issues strict refusal decisions when identification fails."
            ),
            internal_operations=[
                "Causal estimand and query definition",
                "Confounding, mediator, and collider analysis",
                "Backdoor adjustment-set enumeration, frontdoor, and IV assessment",
                "CPDAG admissible-orientation invariance and ambiguity diagnostics",
                "Live temporal/ownership revalidation and identification refusal gating",
            ],
            connected_workspaces=[
                "causal_discovery_identification",
                "effect_counterfactuals",
                "evidence_robustness",
                "decision_recommendations",
            ],
            mandatory_safeguards=[
                "Hard refusal gate: never bypasses failed identification",
                "Refuses non-invariant CPDAG adjustment sets without auto-orientation",
                "Revalidates historical identification results against temporal and ownership guards",
            ],
            legacy_stage_numbers=[6],
            inputs=["CandidateCausalGraph (Stage 3)", "CausalQuery", "Audited Dataset (Stage 1)"],
            outputs=["IdentificationResultRecord", "Validated Adjustment Sets or Formal Refusal Diagnostics"],
            upstream_stages=[3],
            downstream_stages=[5],
            feedback_targets=[],
            planned_phase="Core Operational Stage 4",
        ),
        PipelineStageDescriptor(
            stage_number=5,
            stage_id="causal_estimation_counterfactuals",
            name="Causal Estimation & Counterfactuals",
            backend_module="causal_estimation",
            backend_modules=["causal_estimation", "counterfactual_engine"],
            branch=PipelineBranch.CAUSAL_BRANCH,
            status=ImplementationStatus.IMPLEMENTED,
            algorithmic_capabilities_implemented=True,
            description=(
                "Houses two independent internal engines: (a) identified population treatment-effect estimation "
                "(AIPW, G-Computation, IPTW, PSM, HC3 linear adjustment) with positivity/balance/ESS refusal gates; "
                "and (b) DAG-only Structural Causal Model fitting (linear additive-noise and mixed linear+logistic), "
                "population do(X=x) interventions, and unit-level Abduction-Action-Prediction counterfactuals."
            ),
            internal_operations=[
                "Treatment-effect estimation (AIPW, G-Comp, IPTW, PSM, HC3 Linear Adjustment)",
                "Treatment-type compatibility, covariate balance, positivity/overlap, and ESS diagnostics",
                "DAG-only Structural Causal Model fitting (linear additive-noise & mixed linear-logistic)",
                "Population do(X=x) intervention simulation (distinct from individual counterfactuals)",
                "Unit-level Abduction-Action-Prediction counterfactual evaluation",
                "Bootstrap/analytical uncertainty quantification and extrapolation support checks",
            ],
            connected_workspaces=[
                "effect_counterfactuals",
                "explainability_reliability",
                "evidence_robustness",
                "decision_recommendations",
            ],
            mandatory_safeguards=[
                "Refuses effect estimation whenever Stage 4 identification fails or is non-backdoor",
                "Enforces binary 0/1 vs. continuous treatment estimator compatibility",
                "Refuses CPDAGs for SCM fitting and requires active in-memory residual state for execution",
                "Preserves historical SCMs and runs as read-only audit artifacts",
            ],
            legacy_stage_numbers=[7, 8],
            inputs=["Verified Stage 4 Identification", "Validated DAG (Stage 3)", "Audited Dataset (Stage 1)"],
            outputs=["EstimationResultRecord", "SCMModelRecord", "InterventionResultRecord", "CounterfactualResultRecord"],
            upstream_stages=[4],
            downstream_stages=[6],
            feedback_targets=[],
            planned_phase="Core Operational Stage 5",
        ),
        PipelineStageDescriptor(
            stage_number=6,
            stage_id="decision_evidence_monitoring",
            name="Decision, Evidence & Monitoring",
            backend_module="decision_engine",
            backend_modules=[
                "explainability",
                "reliability",
                "evidence_check",
                "decision_engine",
                "abstention",
                "recommendations",
                "monitoring",
            ],
            branch=PipelineBranch.DECISION_OUTPUT,
            status=ImplementationStatus.IMPLEMENTED,
            algorithmic_capabilities_implemented=True,
            description=(
                "Integrates dual-lens explainability, calibration and 7-way reliability auditing, causal refutation "
                "and unmeasured-confounding sensitivity (E-values, partial R², Rosenbaum bounds), multi-option "
                "decision evaluation, mandatory deterministic abstention gating, explainable recommendations, "
                "and post-decision drift/human-feedback monitoring with controlled feedback back to Stage 1."
            ),
            internal_operations=[
                "Dual-lens predictive (associational_only) vs. causal pathway/counterfactual explainability",
                "Calibration, overlap reliability, distribution shift, and 7-way uncertainty decomposition",
                "Refutation tests, E-values, Cinelli-Hazlett partial R², Rosenbaum bounds, and specification checks",
                "Cost-benefit, MCDA, and constrained decision optimization",
                "Mandatory deterministic abstention safety gates (blocks unsafe recommendations)",
                "10-point evidence-linked explainable recommendations",
                "Post-decision outcome/drift monitoring and immutable human feedback (Stage 6 -> Stage 1 loop)",
            ],
            connected_workspaces=[
                "explainability_reliability",
                "evidence_robustness",
                "decision_recommendations",
                "monitoring_feedback",
            ],
            mandatory_safeguards=[
                "Predictive attributions strictly separated from causal pathways",
                "Mandatory abstention blocks recommendations whenever reliability or evidence gates fail",
                "Immutable historical recommendations and human review logs",
                "Controlled human-approved reassessment feedback loop (Stage 6 -> Stage 1)",
            ],
            legacy_stage_numbers=[9, 10, 11, 12, 13, 14, 15],
            inputs=[
                "Predictive Models (Stage 2)",
                "Causal Estimates & Counterfactuals (Stage 5)",
                "Stakeholder Utility, Constraints & Human Feedback",
            ],
            outputs=[
                "ExplanationResultRecord",
                "ReliabilityResultRecord",
                "EvidenceResultRecord",
                "DecisionResultRecord",
                "AbstentionResultRecord",
                "RecommendationResultRecord",
                "MonitoringAlertRecord & Feedback Signal -> Stage 1",
            ],
            upstream_stages=[2, 5],
            downstream_stages=[],
            feedback_targets=[1],
            planned_phase="Core Operational Stage 6",
        ),
    ]


class CIFRegistry:
    """Central runtime container holding CIF pipeline metadata, modules, domains, and dataset stores."""

    def __init__(
        self,
        *,
        raw_storage_dir: Path | None = None,
        processed_storage_dir: Path | None = None,
        models_storage_dir: Path | None = None,
        discovery_storage_dir: Path | None = None,
        identification_storage_dir: Path | None = None,
        estimation_storage_dir: Path | None = None,
        counterfactual_storage_dir: Path | None = None,
        explainability_storage_dir: Path | None = None,
        reliability_storage_dir: Path | None = None,
        evidence_storage_dir: Path | None = None,
        decisions_storage_dir: Path | None = None,
        abstention_storage_dir: Path | None = None,
        recommendations_storage_dir: Path | None = None,
        monitoring_storage_dir: Path | None = None,
        dataset_intelligence_storage_dir: Path | None = None,
        pipeline_runs_storage_dir: Path | None = None,
        experiments_storage_dir: Path | None = None,
        max_upload_size_bytes: int = 25 * 1024 * 1024,
        allowed_upload_extensions: list[str] | None = None,
    ) -> None:
        default_root = Path(__file__).resolve().parents[3]
        self.raw_storage_dir = raw_storage_dir or (default_root / "data" / "raw")
        self.processed_storage_dir = processed_storage_dir or (default_root / "data" / "processed")
        self.models_storage_dir = models_storage_dir or (default_root / "models")
        self.discovery_storage_dir = discovery_storage_dir or (
            default_root / "experiments" / "runs" / "causal_discovery"
        )
        self.identification_storage_dir = identification_storage_dir or (
            default_root / "experiments" / "runs" / "causal_identification"
        )
        self.estimation_storage_dir = estimation_storage_dir or (
            default_root / "experiments" / "runs" / "causal_estimation"
        )
        self.counterfactual_storage_dir = counterfactual_storage_dir or (
            default_root / "experiments" / "runs" / "counterfactual"
        )
        self.explainability_storage_dir = explainability_storage_dir or (
            default_root / "experiments" / "runs" / "explainability"
        )
        self.reliability_storage_dir = reliability_storage_dir or (
            default_root / "experiments" / "runs" / "reliability"
        )
        self.evidence_storage_dir = evidence_storage_dir or (
            default_root / "experiments" / "runs" / "evidence"
        )
        self.decisions_storage_dir = decisions_storage_dir or (
            default_root / "experiments" / "runs" / "decisions"
        )
        self.abstention_storage_dir = abstention_storage_dir or (
            default_root / "experiments" / "runs" / "abstention"
        )
        self.recommendations_storage_dir = recommendations_storage_dir or (
            default_root / "experiments" / "runs" / "recommendations"
        )
        self.monitoring_storage_dir = monitoring_storage_dir or (
            default_root / "experiments" / "runs" / "monitoring"
        )
        if dataset_intelligence_storage_dir is not None:
            self.dataset_intelligence_storage_dir = dataset_intelligence_storage_dir
        elif raw_storage_dir is not None:
            self.dataset_intelligence_storage_dir = raw_storage_dir.parent / "dataset_intelligence"
        else:
            self.dataset_intelligence_storage_dir = (
                default_root / "experiments" / "runs" / "dataset_intelligence"
            )
        if pipeline_runs_storage_dir is not None:
            self.pipeline_runs_storage_dir = pipeline_runs_storage_dir
        elif raw_storage_dir is not None:
            self.pipeline_runs_storage_dir = raw_storage_dir.parent / "pipeline_runs"
        else:
            self.pipeline_runs_storage_dir = (
                default_root / "experiments" / "runs" / "pipeline_runs"
            )
        if experiments_storage_dir is not None:
            self.experiments_storage_dir = experiments_storage_dir
        elif raw_storage_dir is not None:
            self.experiments_storage_dir = raw_storage_dir.parent / "experiments"
        else:
            self.experiments_storage_dir = (
                default_root / "experiments" / "runs" / "experiments"
            )
        self.experiments_storage_dir.mkdir(parents=True, exist_ok=True)

        self.ingestion_service = DataIngestionService(
            raw_storage_dir=self.raw_storage_dir,
            max_upload_size_bytes=max_upload_size_bytes,
            allowed_extensions=allowed_upload_extensions,
        )
        self.preprocessing_engine = PreprocessingEngine(
            processed_storage_dir=self.processed_storage_dir,
        )
        self.quality_engine: DataQualityEngine = self.preprocessing_engine.quality_engine
        self.predictive_service = PredictiveIntelligenceService(
            models_dir=self.models_storage_dir,
        )
        self.causal_discovery_service = CausalDiscoveryService(
            storage_dir=self.discovery_storage_dir,
        )
        self.causal_identification_service = CausalIdentificationService(
            storage_dir=self.identification_storage_dir,
        )
        self.causal_estimation_service = CausalEffectEstimationService(
            storage_dir=self.estimation_storage_dir,
        )
        self.counterfactual_service = CounterfactualInterventionService(
            storage_dir=self.counterfactual_storage_dir,
        )
        self.explainability_service = ExplainabilityService(
            storage_dir=self.explainability_storage_dir,
        )
        self.reliability_service = ReliabilityService(
            storage_dir=self.reliability_storage_dir,
        )
        self.evidence_service = EvidenceCheckService(
            storage_dir=self.evidence_storage_dir,
        )
        self.decision_service = DecisionIntelligenceService(
            storage_dir=self.decisions_storage_dir,
        )
        self.abstention_service = AbstentionService(
            storage_dir=self.abstention_storage_dir,
        )
        self.recommendation_service = RecommendationService(
            storage_dir=self.recommendations_storage_dir,
        )
        self.monitoring_service = MonitoringService(
            storage_dir=self.monitoring_storage_dir,
        )
        self.dataset_intelligence_service = DatasetIntelligenceService(
            storage_dir=self.dataset_intelligence_storage_dir,
        )
        self.pipeline_orchestrator = PipelineOrchestratorService(
            storage_dir=self.pipeline_runs_storage_dir,
        )

        self.stages: list[PipelineStageDescriptor] = build_canonical_pipeline_stages()
        self.modules: dict[str, CIFModuleInterface] = {
            m.module_id: m
            for m in [
                self.ingestion_service,
                self.preprocessing_engine,
                self.predictive_service,
                self.causal_discovery_service,
                self.causal_identification_service,
                self.causal_estimation_service,
                self.counterfactual_service,
                self.explainability_service,
                self.reliability_service,
                self.evidence_service,
                self.decision_service,
                self.monitoring_service,
            ]
        }
        self.domains: DomainAdapterRegistry = create_default_domain_registry()

        # Metadata & tabular registries (hydrate persisted raw files read-only; never fabricate datasets)
        preferred_domains = {
            r.dataset_id: r.candidate_graph.domain_type
            for r in self.causal_discovery_service.list_results()
        }
        hydrated_meta, hydrated_frames = self.ingestion_service.hydrate_persisted_datasets(
            self.domains,
            preferred_domains=preferred_domains,
        )
        self.datasets: dict[str, DatasetMetadata] = hydrated_meta
        self.raw_dataframes: dict[str, pd.DataFrame] = hydrated_frames
        self.processed_dataframes: dict[str, pd.DataFrame] = {}
        self.processed_results: dict[str, PreprocessingResult] = {}
        self.dataset_processed_index: dict[str, list[str]] = {
            ds_id: [] for ds_id in hydrated_meta
        }
        self.preprocessing_configs: dict[str, PreprocessingConfigRecord] = {}
        self.experiments: dict[str, ExperimentRecord] = self._hydrate_experiments()
        self._hydrate_processed_datasets()

    def _hydrate_experiments(self) -> dict[str, ExperimentRecord]:
        hydrated: dict[str, ExperimentRecord] = {}
        if not self.experiments_storage_dir.exists():
            return hydrated
        for fpath in sorted(self.experiments_storage_dir.glob("exp-*.json")):
            try:
                rec = ExperimentRecord.model_validate_json(fpath.read_text(encoding="utf-8"))
                hydrated[rec.experiment_id] = rec
            except Exception:
                continue
        return hydrated

    def register_experiment(self, record: ExperimentRecord) -> ExperimentRecord:
        self.experiments[record.experiment_id] = record
        self.experiments_storage_dir.mkdir(parents=True, exist_ok=True)
        out_path = self.experiments_storage_dir / f"{record.experiment_id}.json"
        out_path.write_text(record.model_dump_json(indent=2), encoding="utf-8")
        return record

    def _hydrate_processed_datasets(self) -> None:
        if not self.processed_storage_dir.exists():
            return
        import pandas as pd

        for csv_path in sorted(self.processed_storage_dir.glob("proc-*.csv")):
            proc_id = csv_path.stem
            # Format: proc-<dataset_id>-<suffix>
            parts = proc_id.split("-")
            if len(parts) < 4:
                continue
            ds_id = "-".join(parts[1:-1])
            if ds_id not in self.datasets:
                continue
            try:
                df = pd.read_csv(csv_path, keep_default_na=True)
                self.processed_dataframes[proc_id] = df
                self.dataset_processed_index.setdefault(ds_id, [])
                if proc_id not in self.dataset_processed_index[ds_id]:
                    self.dataset_processed_index[ds_id].append(proc_id)
            except Exception:
                continue

    def get_module(self, module_id: str) -> CIFModuleInterface:
        module = self.modules.get(module_id)
        if module is None:
            raise ResourceNotFoundError("Pipeline module", module_id)
        return module

    def get_dataset_metadata(self, dataset_id: str) -> DatasetMetadata:
        dataset = self.datasets.get(dataset_id)
        if dataset is None:
            raise ResourceNotFoundError("Dataset", dataset_id)
        return dataset

    def get_dataframe(
        self, dataset_id: str, version_id: str = "raw"
    ) -> tuple[pd.DataFrame, DatasetRecordState, str]:
        """Return observed raw or transformed DataFrame for `dataset_id` without mutating it."""
        self.get_dataset_metadata(dataset_id)
        if version_id == "raw":
            df = self.raw_dataframes.get(dataset_id)
            if df is None:
                raise ResourceNotFoundError("Raw tabular data for dataset", dataset_id)
            return df, DatasetRecordState.OBSERVED_RAW, "raw"

        allowed_versions = self.dataset_processed_index.get(dataset_id, [])
        if version_id not in allowed_versions or version_id not in self.processed_dataframes:
            raise ResourceNotFoundError("Processed dataset version", version_id)
        return self.processed_dataframes[version_id], DatasetRecordState.TRANSFORMED_PROCESSED, version_id

    def implemented_stages_count(self) -> int:
        return sum(1 for stage in self.stages if stage.algorithmic_capabilities_implemented)

    def implemented_algorithms_breakdown(self) -> dict[str, int]:
        return {
            "predictive_engine": len(self.predictive_service.list_algorithms()),
            "causal_discovery": len(self.causal_discovery_service.list_algorithms()),
            "causal_identification": len(self.causal_identification_service.list_methods()),
            "causal_estimation": len(self.causal_estimation_service.list_estimators()),
            "counterfactual_engine": len(self.counterfactual_service.list_methods()),
            "explainability": len(self.explainability_service.list_methods()),
            "reliability": len(self.reliability_service.list_methods()),
            "evidence_check": len(self.evidence_service.list_methods()),
            "decision_engine": len(self.decision_service.list_methods()),
            "abstention": len(self.abstention_service.list_gates()),
            "recommendations": len(self.recommendation_service.list_methods()),
            "monitoring": len(self.monitoring_service.list_methods()),
        }

    def implemented_algorithms_count(self) -> int:
        return sum(self.implemented_algorithms_breakdown().values())


def create_default_registry(
    *,
    raw_storage_dir: Path | None = None,
    processed_storage_dir: Path | None = None,
    models_storage_dir: Path | None = None,
    discovery_storage_dir: Path | None = None,
    identification_storage_dir: Path | None = None,
    estimation_storage_dir: Path | None = None,
    counterfactual_storage_dir: Path | None = None,
    explainability_storage_dir: Path | None = None,
    reliability_storage_dir: Path | None = None,
    evidence_storage_dir: Path | None = None,
    decisions_storage_dir: Path | None = None,
    abstention_storage_dir: Path | None = None,
    recommendations_storage_dir: Path | None = None,
    monitoring_storage_dir: Path | None = None,
    dataset_intelligence_storage_dir: Path | None = None,
    pipeline_runs_storage_dir: Path | None = None,
    experiments_storage_dir: Path | None = None,
    max_upload_size_bytes: int = 25 * 1024 * 1024,
    allowed_upload_extensions: list[str] | None = None,
) -> CIFRegistry:
    return CIFRegistry(
        raw_storage_dir=raw_storage_dir,
        processed_storage_dir=processed_storage_dir,
        models_storage_dir=models_storage_dir,
        discovery_storage_dir=discovery_storage_dir,
        identification_storage_dir=identification_storage_dir,
        estimation_storage_dir=estimation_storage_dir,
        counterfactual_storage_dir=counterfactual_storage_dir,
        explainability_storage_dir=explainability_storage_dir,
        reliability_storage_dir=reliability_storage_dir,
        evidence_storage_dir=evidence_storage_dir,
        decisions_storage_dir=decisions_storage_dir,
        abstention_storage_dir=abstention_storage_dir,
        recommendations_storage_dir=recommendations_storage_dir,
        monitoring_storage_dir=monitoring_storage_dir,
        dataset_intelligence_storage_dir=dataset_intelligence_storage_dir,
        pipeline_runs_storage_dir=pipeline_runs_storage_dir,
        experiments_storage_dir=experiments_storage_dir,
        max_upload_size_bytes=max_upload_size_bytes,
        allowed_upload_extensions=allowed_upload_extensions,
    )
