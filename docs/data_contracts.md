# CIF Common Data Contracts

All inter-module communication and FastAPI request/response payloads in the **Causal Intelligence Framework (CIF)** are governed by strictly typed **Pydantic v2** models (`backend/cif/schemas/`) configured with `extra="forbid"` to prevent silent field drops or undocumented schema drift.

---

## 1. Core Epistemic & Governance Primitives (`cif/schemas/common.py`)

| Contract | Purpose | Enforced Invariants |
|---|---|---|
| `DomainType` | Canonical domain enum (`healthcare`, `education`, `finance`, `business`, `general`) | Enables multi-domain routing without hardcoding domain logic in core modules. |
| `EpistemicStatus` | Explicit epistemic tag (`associational_only`, `causal_hypothesized`, `causal_identified`, `causal_estimated_unverified`, `causal_robust`, `abstained`) | Prevents statistical associations from being treated as verified causal claims. |
| `MissingDataPolicy` | Explicit missingness policy (`fail_on_missing`, `flag_and_preserve`, `complete_case_explicit`, `explicit_model_based`) | **Silent imputation is intentionally absent** from the enum. |
| `CausalAssumption` | First-class assumption record (ID, name, description, verification status, testability, method) | Ensures causal assumptions are preserved and disclosed through decision outputs. |
| `ProvenanceRecord` | Lineage and reproducibility metadata (source ID, UTC timestamp, software version, config hash, preserved assumption IDs) | Maintains end-to-end auditability across all pipeline artifacts. |

---

## 2. Dataset, Predictive & Causal Contracts (Stages 1–11)

- **Stages 1–2 (`dataset.py`, `ingestion.py`, `preprocessing.py`):** `DatasetMetadata`, `FeatureMetadata`, `IngestionRecord`, `DataQualityReport`, `PreprocessingRecord` with immutable SHA-256 dataset hashing and zero silent imputation.
- **Stage 3 (`prediction.py`, `predictive_engine.py`):** `PredictionResult` enforces `epistemic_status: Literal[EpistemicStatus.ASSOCIATIONAL_ONLY]` and `causal_interpretation_allowed: Literal[False]`.
- **Stages 4–5 (`causal.py`, `causal_discovery.py`):** `CausalGraphMetadata`, `DiscoveryResultRecord`, undirected CPDAG preservation, and explicit distinction between algorithm-discovered edges and user-specified domain constraints.
- **Stages 6–7 (`causal_identification.py`, `causal_estimation.py`):** `IdentificationResultRecord`, `EstimationResultRecord`, adjustment sets, propensity overlap, covariate balance, and effective sample size diagnostics.
- **Stage 8 (`counterfactual.py`):** `SCMModelRecord`, `InterventionResultRecord`, and `CounterfactualResultRecord` separating population `do(T=t)` interventions from individual Abduction–Action–Prediction counterfactuals.
- **Stage 9 (`explainability.py`):** `ExplanationResultRecord` preserving strict separation between predictive feature attributions and causal/pathway/counterfactual explanations.
- **Stage 10 (`reliability.py`, `uncertainty.py`):** `ReliabilityResultRecord` with 7-way uncertainty decomposition, reliability gates, and dataset distribution-shift diagnostics.
- **Stage 11 (`evidence.py`):** `EvidenceResultRecord` with 7 distinct evidence categories (statistical, identification, structural, refutation, sensitivity, specification, data-support) and non-collapsed evidence gates.

---

## 3. Phase 10 Decision, Abstention, Recommendation & Monitoring Contracts (Stages 12–15)

### Stage 12 — Decision Intelligence (`cif/schemas/decision_intelligence.py`)
- **`DecisionProblemSpec`:** Declares `problem_id`, `title`, `domain_type`, `target_population`, `target_outcome`, `outcome_type` (`numeric`, `binary`, `categorical`—with categorical utility explicitly refused), `outcome_direction` (`maximize`/`minimize`), `options` (including an explicit `is_baseline=True` option), `utility_spec` (`linear`, `weighted`, `cost_benefit`, `mcda`), `constraints`, `risk_thresholds`, and `objective`.
- **`CostComponent`:** Enforces explicit `CostProvenance` (`measured`, `user_supplied_estimate`, `hypothetical_assumption`, `unavailable`) so missing costs are never fabricated.
- **`DecisionResultRecord`:** Separates `expected_outcome` / `estimated_effect` (causal evidence) from `utility_score` / `risk_adjusted_utility` / `mcda_score` (stakeholder value judgments), records `mcda_weight_sensitivity` rank-flip diagnostics, constraint feasibility, uncertainty intervals, and immutable provenance.

### Stage 13 — Abstention & Evidence Requests (`cif/schemas/abstention.py`)
- **`AbstentionStatus` (8 canonical values):** `recommendation_permitted`, `recommendation_permitted_with_caveats`, `abstain_insufficient_identification`, `abstain_reliability_failure`, `abstain_evidence_failure`, `abstain_unsafe_decision`, `abstain_missing_information`, `abstain_infeasible_constraints`.
- **`AbstentionResultRecord`:** Records per-gate `DecisionGateEvaluation` outcomes across 8 safety gates, deterministic worst-case `status`, `recommendation_permitted` boolean, `human_review_required`, and structured `EvidenceRequest` objects detailing missing data, design, or validation requirements.

### Stage 14 — Explainable Decision Recommendations (`cif/schemas/recommendations.py`)
- **`RecommendationResultRecord`:** Cannot be issued unless linked to a cleared Stage 13 `AbstentionResultRecord` (otherwise `AbstentionBlockedError` -> HTTP `422 RECOMMENDATION_BLOCKED_BY_ABSTENTION`).
- **`RecommendationExplanation` (10-point structure):** Documents recommended action, alternatives evaluated, ranking rationale, supporting causal findings, uncertainty impact, robustness evidence, constraints applied, trade-offs, limitations/assumptions, and conditions that would change the recommendation.
- **`EvidenceLinkEntry`:** Links recommendation directly to upstream Stage 6–13 artifact IDs with their epistemic category and contribution.

### Stage 15 — Human Feedback & Monitoring (`cif/schemas/monitoring.py`)
- **`HumanFeedbackRecord`:** Captures `human_decision` (`accepted`, `rejected`, `modified`, `deferred`, `escalated`), `reviewer_id` (explicitly documented as caller-supplied), `written_rationale`, `implementation_status`, and `original_recommendation_preserved=True`.
- **`ObservedOutcomeRecord`:** Records post-decision observed outcomes with explicit notice that observed changes do not establish causal effects.
- **`Stage2FeedbackSignal`:** Controlled closed-loop feedback back to Stage 2 with `mutates_raw_data: Literal[False]` and `requires_human_approval_for_reprocessing: Literal[True]`.
- **`DecisionAuditTrailRecord`:** Reconstructs complete lineage across Stages 12–15, including dynamically overlaid `is_outdated` status without mutating immutable Stage 14 artifacts on disk.

---

## 4. Phase 1 Core Decision Contract Preservation (`cif/schemas/decision.py`)

Phase 1's `EvidenceAssessment` and `DecisionRecommendation` contracts remain intact and verified via `/api/v1/contracts/validate/decision`, maintaining full backwards compatibility alongside the additive Phase 10 contracts.

---

## 5. Interactive Contract Validation via API

- `GET /api/v1/contracts/schemas` — Returns JSON Schema metadata for core contracts.
- `POST /api/v1/datasets/validate` — Validates `DatasetMetadata` + domain adapter constraints.
- `POST /api/v1/contracts/validate/causal-request` — Validates `CausalEstimationRequest`.
- `POST /api/v1/contracts/validate/decision` — Validates `DecisionRecommendation` including the Stage 13 abstention invariant.
- OpenAPI interactive schema documentation is available at `/docs` and `/redoc`.
