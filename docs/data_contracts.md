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

## 2. Dataset & Domain Contracts (`cif/schemas/dataset.py`)

### `DomainIdentification`
Declares `domain_type`, optional `subdomain`, `adapter_id`, `decision_stakes` (`low`, `moderate`, `high`, `critical`), `regulatory_context`, and `domain_constraints`.

### `FeatureMetadata`
Declares variable `name`, `data_type`, causal/structural `role` (`treatment`, `outcome`, `confounder`, `mediator`, `instrument`, `collider`, `effect_modifier`, `covariate`, `identifier`, `unassigned`), `missing_rate` in `[0.0, 1.0]`, `missingness_mechanism` (`mcar`, `mar`, `mnar`, `unknown`), `valid_range`, `allowed_categories`, and `sensitive_attribute`.
- **Validator:** Rejects `valid_range` where `lower > upper` and rejects `missing_rate` outside `[0, 1]`.

### `DatasetMetadata`
Combines `dataset_id`, `name`, `version`, `domain`, immutable `source_uri`, `features`, `missing_data_policy`, and `provenance`.
- **Validator:** Rejects duplicate feature names.
- **Domain Adapter Check:** `POST /api/v1/datasets/validate` additionally runs the registered `DomainAdapter.validate_dataset_metadata()` check to flag prohibited interventions (e.g., immutable protected attributes declared with `role="treatment"`).

---

## 3. Causal Specification Contracts (`cif/schemas/causal.py`)

- **`TreatmentVariable`:** Requires `name`, `variable_type`, `control_value`, `intervention_values`, optional `feasible_bounds`, and a mandatory `manipulability_note` justifying that the treatment corresponds to a feasible, well-defined intervention.
- **`OutcomeVariable`:** Declares `name`, `variable_type`, `unit`, `measurement_horizon`, and `desirable_direction`.
- **`ConfounderDeclaration`:** Explicitly distinguishes `observed=True` vs. `observed=False` (hypothesized unobserved confounders), `source` (`domain_expert`, `literature`, `discovery_algorithm`, `hybrid`), `justification`, and optional `proxy_variables`.
- **`CausalGraphMetadata`:** Formalizes Stage 5 SCM/DAG nodes, `latent_nodes`, `edges` (`directed`, `bidirected_confounded`, `undirected_markov`), `is_dag`, `epistemic_status`, `assumptions`, and `provenance`.
  - **Validators:** Prohibits self-loops (`source == target`), rejects duplicate nodes, and verifies every edge endpoint and latent node exists in `nodes`.
- **`CausalEstimationRequest`:** Encapsulates target `estimand_type` (`ATE`, `ATT`, `ATC`, `CATE`, `ITE`, `NDE`, `NIE`), `treatment`, `outcome`, `confounders`, `required_assumptions`, `missing_data_policy`, `significance_level`, and `random_seed`.
  - **Validators:** Enforces `treatment.name != outcome.name` and rejects declaring the treatment or outcome variable as a confounder.

---

## 4. Predictive Output Contract (`cif/schemas/prediction.py`)

### `PredictionResult`
Captures Stage 3 associational predictions (`prediction_id`, `model_id`, `dataset_id`, `target_variable`, `point_estimate`, `predicted_probabilities`, `calibration_status`, `uncertainty`, `feature_attributions`, `warnings`, `provenance`).
- **Hard Epistemic Guardrails:**
  - `epistemic_status: Literal[EpistemicStatus.ASSOCIATIONAL_ONLY]`
  - `causal_interpretation_allowed: Literal[False]`
  Any attempt to instantiate or deserialize a `PredictionResult` claiming causal status fails Pydantic validation immediately.

---

## 5. Uncertainty & Decision Contracts (`cif/schemas/uncertainty.py`, `cif/schemas/decision.py`)

### `UncertaintyInformation`
Quantifies `epistemic_uncertainty`, `aleatoric_uncertainty`, `interval` (`UncertaintyInterval` with `lower <= upper`), `effective_sample_size`, `overlap_positivity_score` in `[0, 1]`, `sensitivity_gamma >= 1.0`, `calibration_error`, `reliability_grade` (`high`, `moderate`, `low`, `insufficient`), and diagnostic `warnings`.

### `EvidenceAssessment` & `DecisionRecommendation`
- `EvidenceAssessment` captures Stage 11 results: `evidence_sufficient`, `identifiability_verified`, `refutation_tests_passed`, `robustness_score`, `failed_checks`, and `missing_evidence_items`.
- `DecisionRecommendation` enforces the Stage 12 → Stage 13/14 safety gate:
  1. When `evidence_assessment.evidence_sufficient` is `False`:
     - `pathway` **must** equal `abstain_request_evidence` (Stage 13).
     - `recommended_action` **must** be `None`.
     - At least one structured `AbstentionReason` **must** be present.
  2. When `pathway == recommend` (Stage 14):
     - `evidence_sufficient` **must** be `True`.
     - `recommended_action` **must** be non-empty.
     - `epistemic_status` **cannot** be `ASSOCIATIONAL_ONLY`.

---

## 6. Interactive Contract Validation via API

- `GET /api/v1/contracts/schemas` — Returns JSON Schema metadata for core contracts.
- `POST /api/v1/datasets/validate` — Validates `DatasetMetadata` + domain adapter constraints.
- `POST /api/v1/contracts/validate/causal-request` — Validates `CausalEstimationRequest`.
- `POST /api/v1/contracts/validate/decision` — Validates `DecisionRecommendation` including the Stage 13 abstention invariant.
- OpenAPI interactive schema documentation is available at `/docs` and `/redoc`.
