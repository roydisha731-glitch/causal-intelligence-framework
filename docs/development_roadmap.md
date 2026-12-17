# CIF Development Roadmap

The **Causal Intelligence Framework (CIF)** follows a disciplined, verification-gated five-phase roadmap. Each phase requires full unit/integration test verification before advancing.

---

## Phase 1: Research Foundation & Software Architecture (Current — Completed)

**Objective:** Establish a domain-agnostic, strongly typed, reproducible engineering foundation without fabricating algorithms or research results.

- [x] Monorepo structure (`frontend/`, `backend/`, `data/`, `experiments/`, `research/`, `configs/`, `docs/`).
- [x] 12 independent backend module packages (`data_input` through `monitoring`) with abstract interfaces and honest HTTP 501 placeholders.
- [x] Pluggable `DomainAdapter` interface and registry for `healthcare`, `education`, `finance`, and `business`.
- [x] Pydantic v2 common data contracts enforcing epistemic separation, explicit missing-data policies, provenance, and mandatory abstention on insufficient evidence.
- [x] Versioned FastAPI service (`/api/v1`), CORS, YAML+env config, structured JSON logging, OpenAPI docs, and consistent error responses.
- [x] React + TypeScript + Vite scientific workbench (7 views, interactive React Flow 15-stage DAG with Stage 15 → Stage 2 feedback loop, Plotly empty diagnostic frame, dark navy/blue theme).
- [x] Pytest and Vitest initial verification suites + complete Phase 1 documentation.

---

## Phase 2: Data Ingestion, Quality Auditing & Predictive Intelligence Baseline

**Objective:** Implement Stages 1, 2, and 3 with strict provenance and non-imputation audit guarantees.

- Implement `data_input` connectors (CSV/Parquet/JSON schema inference, SHA-256 snapshotting, domain adapter schema mapping).
- Implement `preprocessing` quality diagnostics (missingness heatmaps, MCAR/MAR/MNAR indicators, validity range violation flags, explicit `MissingDataPolicy` execution with zero silent replacement).
- Implement `predictive_engine` reproducible associational baselines (calibrated logistic/gradient-boosted/ridge models strictly returning `EpistemicStatus.ASSOCIATIONAL_ONLY`).
- Add dataset profiling UI components and real diagnostic plots in `DatasetsPage`.

---

## Phase 3: Causal Discovery, SCM Formalization, Identification & Estimation

**Objective:** Implement the core causal engine across Stages 4, 5, 6, and 7.

- Implement `causal_discovery` combining domain expert DAG/ADMG specifications with constraint-based/score-based discovery (e.g., PC/FCI/NOTEARS with bootstrap edge stability).
- Implement Stage 5 SCM graph storage, cycle validation, and interactive graph editing in React Flow.
- Implement `causal_identification` supporting backdoor adjustment sets, front-door criteria, instrumental variables, and explicit non-identifiability certificates.
- Implement `causal_estimation` with Doubly Robust (AIPW), Double/Debiased ML (DML), IPW, and CATE meta-learners, plus propensity overlap diagnostics.

---

## Phase 4: Counterfactuals, Explainability, Uncertainty, Robustness & Decision Gating

**Objective:** Complete Stages 8, 9, 10, 11, 12, 13, and 14.

- Implement `counterfactual_engine` for `do(T=t)` policy evaluation and actionable counterfactual recourse respecting domain prohibited-intervention lists.
- Implement `explainability` synthesizing separated associational vs. causal/counterfactual explanations.
- Implement `reliability` (conformal prediction intervals, bootstrap/influence-function CIs, positivity/overlap scores, calibration ECE).
- Implement `evidence_check` (placebo treatment, random common cause, data subset refutation, Rosenbaum/E-value unobserved confounding sensitivity bounds).
- Implement `decision_engine` routing deterministically between Stage 13 (Abstain / Request More Evidence) and Stage 14 (Explainable Decision Recommendations).

---

## Phase 5: Closed-Loop Monitoring & Multi-Domain Empirical Validation

**Objective:** Close the Stage 15 → Stage 2 loop and conduct rigorous multi-domain scientific evaluation.

- Implement `monitoring` (human expert feedback capture, post-decision outcome logging, covariate/mechanism drift detection, automated feedback signals back to Stage 2 preprocessing).
- Execute pre-registered benchmark studies across healthcare, education, finance, and business domains using semi-synthetic and real observational/experimental datasets.
- Evaluate CIF against purely predictive baselines on interventional decision quality, abstention calibration under confounding, and explanation faithfulness.
