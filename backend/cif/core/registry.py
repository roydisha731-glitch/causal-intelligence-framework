"""Authoritative Phase 1 registry for CIF's 15 pipeline stages, 12 modules, and metadata stores."""

from __future__ import annotations

from cif.causal_discovery import PlaceholderCausalDiscovery
from cif.causal_estimation import PlaceholderCausalEstimation
from cif.causal_identification import PlaceholderCausalIdentification
from cif.core.exceptions import ResourceNotFoundError
from cif.core.interfaces import CIFModuleInterface
from cif.counterfactual_engine import PlaceholderCounterfactualEngine
from cif.data_input import PlaceholderDataInput
from cif.decision_engine import PlaceholderDecisionEngine
from cif.domain_adapters import DomainAdapterRegistry, create_default_domain_registry
from cif.evidence_check import PlaceholderEvidenceCheck
from cif.explainability import PlaceholderExplainability
from cif.monitoring import PlaceholderMonitoring
from cif.predictive_engine import PlaceholderPredictiveEngine
from cif.preprocessing import PlaceholderPreprocessing
from cif.reliability import PlaceholderReliability
from cif.schemas.common import ImplementationStatus
from cif.schemas.dataset import DatasetMetadata
from cif.schemas.pipeline import ExperimentRecord, PipelineBranch, PipelineStageDescriptor


def build_canonical_pipeline_stages() -> list[PipelineStageDescriptor]:
    """Return the exact 15-stage CIF architecture specification with honest Phase 1 statuses."""
    return [
        PipelineStageDescriptor(
            stage_number=1,
            stage_id="multi_source_data_input",
            name="Multi-Source Data Input",
            backend_module="data_input",
            branch=PipelineBranch.INPUT_PREPROCESSING,
            status=ImplementationStatus.INTERFACE_ONLY,
            algorithmic_capabilities_implemented=False,
            description=(
                "Ingests heterogeneous observational, longitudinal, and domain-adapted data sources "
                "while enforcing schema validation and immutable source provenance."
            ),
            inputs=["External Data Sources", "DomainAdapter Schema Mapping"],
            outputs=["DatasetMetadata", "Raw Immutable Data Snapshot"],
            upstream_stages=[],
            downstream_stages=[2],
            feedback_targets=[],
            planned_phase="Phase 2",
        ),
        PipelineStageDescriptor(
            stage_number=2,
            stage_id="data_quality_preprocessing",
            name="Data Quality and Preprocessing",
            backend_module="preprocessing",
            branch=PipelineBranch.INPUT_PREPROCESSING,
            status=ImplementationStatus.INTERFACE_ONLY,
            algorithmic_capabilities_implemented=False,
            description=(
                "Audits missingness, validity bounds, and distribution shifts without silent imputation. "
                "Receives closed-loop feedback signals from Stage 15 (Human Feedback and Monitoring) and "
                "forks clean, provenance-tagged data into parallel Predictive and Causal branches."
            ),
            inputs=["DatasetMetadata", "MissingDataPolicy", "Stage 15 Feedback Signals"],
            outputs=["Audited Dataset", "Missingness & Quality Report"],
            upstream_stages=[1, 15],
            downstream_stages=[3, 4],
            feedback_targets=[],
            planned_phase="Phase 2",
        ),
        PipelineStageDescriptor(
            stage_number=3,
            stage_id="predictive_intelligence_engine",
            name="Predictive Intelligence Engine",
            backend_module="predictive_engine",
            branch=PipelineBranch.PREDICTIVE_BRANCH,
            status=ImplementationStatus.INTERFACE_ONLY,
            algorithmic_capabilities_implemented=False,
            description=(
                "Parallel associational modeling branch producing risk scores and outcome forecasts. "
                "Outputs are strictly locked to EpistemicStatus.ASSOCIATIONAL_ONLY and never treated as causal."
            ),
            inputs=["Audited Dataset", "FeatureMetadata"],
            outputs=["PredictionResult (associational_only)"],
            upstream_stages=[2],
            downstream_stages=[9, 10],
            feedback_targets=[],
            planned_phase="Phase 2",
        ),
        PipelineStageDescriptor(
            stage_number=4,
            stage_id="causal_knowledge_discovery",
            name="Causal Knowledge and Discovery Engine",
            backend_module="causal_discovery",
            branch=PipelineBranch.CAUSAL_BRANCH,
            status=ImplementationStatus.INTERFACE_ONLY,
            algorithmic_capabilities_implemented=False,
            description=(
                "Integrates domain expert causal priors, scientific literature, and constraint-/score-based "
                "structure discovery while recording Markov equivalence and unverified edge uncertainty."
            ),
            inputs=["Audited Dataset", "DomainAdapter Default Assumptions", "Expert Priors"],
            outputs=["Candidate Causal Structure", "ConfounderDeclaration"],
            upstream_stages=[2],
            downstream_stages=[5],
            feedback_targets=[],
            planned_phase="Phase 3",
        ),
        PipelineStageDescriptor(
            stage_number=5,
            stage_id="causal_graph_scm",
            name="Causal Graph / Structural Causal Model",
            backend_module="causal_discovery",
            branch=PipelineBranch.CAUSAL_BRANCH,
            status=ImplementationStatus.INTERFACE_ONLY,
            algorithmic_capabilities_implemented=False,
            description=(
                "Formalizes the Structural Causal Model (DAG/ADMG), latent confounders, and explicit "
                "structural assumptions into an auditable versioned CausalGraphMetadata artifact."
            ),
            inputs=["Candidate Causal Structure", "CausalAssumption Declarations"],
            outputs=["CausalGraphMetadata (SCM)"],
            upstream_stages=[4],
            downstream_stages=[6, 8],
            feedback_targets=[],
            planned_phase="Phase 3",
        ),
        PipelineStageDescriptor(
            stage_number=6,
            stage_id="causal_identification",
            name="Causal Identification",
            backend_module="causal_identification",
            branch=PipelineBranch.CAUSAL_BRANCH,
            status=ImplementationStatus.INTERFACE_ONLY,
            algorithmic_capabilities_implemented=False,
            description=(
                "Determines whether the requested interventional estimand (ATE/ATT/CATE) is formally "
                "identifiable from observed data via backdoor, front-door, instrumental variables, or do-calculus."
            ),
            inputs=["CausalGraphMetadata", "CausalEstimationRequest"],
            outputs=["Identified Estimand Specification or Non-Identifiability Certificate"],
            upstream_stages=[5],
            downstream_stages=[7, 11],
            feedback_targets=[],
            planned_phase="Phase 3",
        ),
        PipelineStageDescriptor(
            stage_number=7,
            stage_id="causal_effect_estimation",
            name="Causal Effect Estimation",
            backend_module="causal_estimation",
            branch=PipelineBranch.CAUSAL_BRANCH,
            status=ImplementationStatus.INTERFACE_ONLY,
            algorithmic_capabilities_implemented=False,
            description=(
                "Estimates identified causal effects using doubly robust (AIPW), Double/Debiased ML, "
                "matching, or heterogeneous causal forest estimators strictly conditioned on Stage 6."
            ),
            inputs=["Audited Dataset", "Identified Estimand Specification"],
            outputs=["Causal Effect Estimates", "Estimator Diagnostics"],
            upstream_stages=[6],
            downstream_stages=[8, 9, 10, 11],
            feedback_targets=[],
            planned_phase="Phase 3",
        ),
        PipelineStageDescriptor(
            stage_number=8,
            stage_id="counterfactual_intervention_engine",
            name="Counterfactual and Intervention Engine",
            backend_module="counterfactual_engine",
            branch=PipelineBranch.CAUSAL_BRANCH,
            status=ImplementationStatus.INTERFACE_ONLY,
            algorithmic_capabilities_implemented=False,
            description=(
                "Evaluates do(T=t) interventional policies and individual-level counterfactual queries "
                "subject to domain feasibility constraints and prohibited-intervention guards."
            ),
            inputs=["CausalGraphMetadata", "Causal Effect Estimates", "TreatmentVariable"],
            outputs=["Interventional Policy Outcomes", "Counterfactual Recourse Scenarios"],
            upstream_stages=[5, 7],
            downstream_stages=[9, 10],
            feedback_targets=[],
            planned_phase="Phase 4",
        ),
        PipelineStageDescriptor(
            stage_number=9,
            stage_id="explainability_engine",
            name="Explainability Engine",
            backend_module="explainability",
            branch=PipelineBranch.INTEGRATION_EVALUATION,
            status=ImplementationStatus.INTERFACE_ONLY,
            algorithmic_capabilities_implemented=False,
            description=(
                "Primary integration point uniting associational feature attributions (Stage 3) with "
                "causal path and counterfactual explanations (Stages 7-8) while preserving epistemic tags."
            ),
            inputs=["PredictionResult (Stage 3)", "Causal Estimates (Stage 7)", "Counterfactuals (Stage 8)"],
            outputs=["Epistemically Tagged Multi-Level Explanations"],
            upstream_stages=[3, 7, 8],
            downstream_stages=[12],
            feedback_targets=[],
            planned_phase="Phase 4",
        ),
        PipelineStageDescriptor(
            stage_number=10,
            stage_id="reliability_uncertainty_evaluation",
            name="Reliability and Uncertainty Evaluation",
            backend_module="reliability",
            branch=PipelineBranch.INTEGRATION_EVALUATION,
            status=ImplementationStatus.INTERFACE_ONLY,
            algorithmic_capabilities_implemented=False,
            description=(
                "Quantifies epistemic and aleatoric uncertainty, calibration error, effective sample size, "
                "and positivity/overlap diagnostics across both predictive and causal branches."
            ),
            inputs=["PredictionResult (Stage 3)", "Causal Estimates (Stage 7)", "Counterfactuals (Stage 8)"],
            outputs=["UncertaintyInformation", "ReliabilityGrade"],
            upstream_stages=[3, 7, 8],
            downstream_stages=[11, 12],
            feedback_targets=[],
            planned_phase="Phase 4",
        ),
        PipelineStageDescriptor(
            stage_number=11,
            stage_id="evidence_robustness_check",
            name="Evidence and Robustness Check",
            backend_module="evidence_check",
            branch=PipelineBranch.INTEGRATION_EVALUATION,
            status=ImplementationStatus.INTERFACE_ONLY,
            algorithmic_capabilities_implemented=False,
            description=(
                "Executes causal refutation tests (placebo treatment, random common cause, subset validation) "
                "and unobserved-confounding sensitivity bounds to issue a formal EvidenceAssessment gate."
            ),
            inputs=["Identification Certificate (Stage 6)", "Causal Estimates (Stage 7)", "UncertaintyInformation (Stage 10)"],
            outputs=["EvidenceAssessment (Sufficient vs Insufficient Gate)"],
            upstream_stages=[6, 7, 10],
            downstream_stages=[12],
            feedback_targets=[],
            planned_phase="Phase 4",
        ),
        PipelineStageDescriptor(
            stage_number=12,
            stage_id="decision_intelligence_engine",
            name="Decision Intelligence Engine",
            backend_module="decision_engine",
            branch=PipelineBranch.DECISION_OUTPUT,
            status=ImplementationStatus.INTERFACE_ONLY,
            algorithmic_capabilities_implemented=False,
            description=(
                "Evaluates integrated explanations, uncertainty, domain stakes, and the Stage 11 evidence gate. "
                "Enforces routing to Stage 13 (Abstain) whenever evidence is insufficient, or Stage 14 otherwise."
            ),
            inputs=["Explanations (Stage 9)", "UncertaintyInformation (Stage 10)", "EvidenceAssessment (Stage 11)"],
            outputs=["DecisionPathway Routing (Stage 13 vs Stage 14)"],
            upstream_stages=[9, 10, 11],
            downstream_stages=[13, 14],
            feedback_targets=[],
            planned_phase="Phase 4",
        ),
        PipelineStageDescriptor(
            stage_number=13,
            stage_id="abstain_request_evidence",
            name="Abstain / Request More Evidence",
            backend_module="decision_engine",
            branch=PipelineBranch.DECISION_OUTPUT,
            status=ImplementationStatus.INTERFACE_ONLY,
            algorithmic_capabilities_implemented=False,
            description=(
                "Insufficient-evidence safety pathway: refuses to issue an interventional recommendation and "
                "outputs structured AbstentionReasons specifying required data, measurements, or trials."
            ),
            inputs=["DecisionPathway == abstain_request_evidence", "Failed Checks"],
            outputs=["DecisionRecommendation (pathway=abstain_request_evidence, recommended_action=None)"],
            upstream_stages=[12],
            downstream_stages=[15],
            feedback_targets=[],
            planned_phase="Phase 4",
        ),
        PipelineStageDescriptor(
            stage_number=14,
            stage_id="explainable_decision_recommendations",
            name="Explainable Decision Recommendations",
            backend_module="decision_engine",
            branch=PipelineBranch.DECISION_OUTPUT,
            status=ImplementationStatus.INTERFACE_ONLY,
            algorithmic_capabilities_implemented=False,
            description=(
                "Sufficient-evidence pathway: delivers auditable causal intervention recommendations paired "
                "with uncertainty bounds, explicit assumptions, and human-review requirements."
            ),
            inputs=["DecisionPathway == recommend", "Verified Causal & Reliability Evidence"],
            outputs=["DecisionRecommendation (pathway=recommend)"],
            upstream_stages=[12],
            downstream_stages=[15],
            feedback_targets=[],
            planned_phase="Phase 4",
        ),
        PipelineStageDescriptor(
            stage_number=15,
            stage_id="human_feedback_monitoring",
            name="Human Feedback and Monitoring",
            backend_module="monitoring",
            branch=PipelineBranch.FEEDBACK_MONITORING,
            status=ImplementationStatus.INTERFACE_ONLY,
            algorithmic_capabilities_implemented=False,
            description=(
                "Captures domain expert critiques, post-decision outcomes, data-quality incidents, and "
                "distribution drift, feeding structured updates back to Stage 2 (Data Quality and Preprocessing)."
            ),
            inputs=["DecisionRecommendation (Stage 13/14)", "Expert Review & Post-Decision Outcomes"],
            outputs=["Audit Logs", "Feedback Signals -> Stage 2"],
            upstream_stages=[13, 14],
            downstream_stages=[],
            feedback_targets=[2],
            planned_phase="Phase 5",
        ),
    ]


class CIFRegistry:
    """Central runtime container holding CIF pipeline metadata, modules, domains, and Phase 1 registries."""

    def __init__(self) -> None:
        self.stages: list[PipelineStageDescriptor] = build_canonical_pipeline_stages()
        self.modules: dict[str, CIFModuleInterface] = {
            m.module_id: m
            for m in [
                PlaceholderDataInput(),
                PlaceholderPreprocessing(),
                PlaceholderPredictiveEngine(),
                PlaceholderCausalDiscovery(),
                PlaceholderCausalIdentification(),
                PlaceholderCausalEstimation(),
                PlaceholderCounterfactualEngine(),
                PlaceholderExplainability(),
                PlaceholderReliability(),
                PlaceholderEvidenceCheck(),
                PlaceholderDecisionEngine(),
                PlaceholderMonitoring(),
            ]
        }
        self.domains: DomainAdapterRegistry = create_default_domain_registry()
        # Phase 1 in-memory registries start empty (no fabricated datasets or experiment results).
        self.datasets: dict[str, DatasetMetadata] = {}
        self.experiments: dict[str, ExperimentRecord] = {}

    def get_module(self, module_id: str) -> CIFModuleInterface:
        module = self.modules.get(module_id)
        if module is None:
            raise ResourceNotFoundError("Pipeline module", module_id)
        return module

    def implemented_algorithms_count(self) -> int:
        return sum(1 for stage in self.stages if stage.algorithmic_capabilities_implemented)


def create_default_registry() -> CIFRegistry:
    return CIFRegistry()
