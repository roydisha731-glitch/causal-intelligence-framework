# CIF Development Roadmap

The **Causal Intelligence Framework (CIF)** has been implemented across 10 verification-gated engineering phases covering all 15 stages of the core architecture. Every phase required backend Pytest verification, frontend Vitest verification, TypeScript production builds, and live API/synthetic integration checks before advancing.

---

## Completed Implementation Phases (Phases 1–10 — All 15 Stages Live)

- [x] **Phase 1 — Research Foundation & Architecture:** Monorepo layout, Pydantic v2 contracts, 4 pluggable `DomainAdapter` modules (`healthcare`, `education`, `finance`, `business`), FastAPI service, React + TypeScript + Vite workbench, and automated test harness.
- [x] **Phase 2 — Stages 1 & 2 (Data Input & Preprocessing):** CSV/JSON/Parquet ingestion, immutable SHA-256 dataset snapshots, missingness/validity/outlier quality auditing, and explicit non-silent `MissingDataPolicy` preprocessing with audit trails.
- [x] **Phase 3 — Stage 3 (Predictive Intelligence Engine):** Reproducible classification and regression models with strict train/validation/test splits, uncertainty notices, and permanent `EpistemicStatus.ASSOCIATIONAL_ONLY` enforcement.
- [x] **Phase 4 — Stages 4 & 5 (Causal Knowledge, Discovery & Graphs):** PC and GES discovery, bootstrap edge stability, undirected CPDAG preservation, domain-constraint integration, graph validation, and interactive React Flow graph rendering.
- [x] **Phase 5 — Stages 6 & 7 (Causal Identification & Effect Estimation):** Backdoor/frontdoor/IV identification, adjustment-set enumeration, and baseline causal estimators (G-computation, IPTW, Propensity Score Matching, AIPW, Linear Adjustment) with overlap, balance, and ESS diagnostics.
- [x] **Phase 6 — Stage 8 (Counterfactual & Intervention Engine):** Linear additive-noise structural causal models, population `do(T=t)` interventions, individual Abduction–Action–Prediction counterfactuals, and explicit extrapolation/research-mode safeguards.
- [x] **Phase 7 — Stage 9 (Explainability Engine):** Predictive global/local attributions (SHAP, permutation, coefficients) strictly separated from causal graph, identification, effect, pathway, mediation, intervention, and redacted counterfactual explanations.
- [x] **Phase 8 — Stage 10 (Reliability & Uncertainty Evaluation):** Predictive calibration (Brier, log loss, ECE, Platt/Isotonic), 7-way uncertainty decomposition, causal/SCM/counterfactual reliability gates, and dataset distribution-shift diagnostics (PSI, Wasserstein, SMD).
- [x] **Phase 9 — Stage 11 (Evidence & Robustness Check):** Causal refutation tests (random common cause, placebo treatment/outcome, subsample & bootstrap stability), unmeasured confounding sensitivity (partial $R^2$, E-values, Rosenbaum bounds for matched designs), alternative adjustment-set checks, estimator comparison, and graph-orientation robustness.
- [x] **Phase 10 — Stages 12–15 (Decision Intelligence, Abstention, Recommendations & Monitoring):**
  - **Stage 12 (`cif.decision_engine`):** Multi-option intervention comparison, linear/weighted/cost-benefit/MCDA utilities with weight sensitivity analysis, explicit cost provenance, uncertainty propagation, risk assessment, and constrained optimization.
  - **Stage 13 (`cif.abstention`):** 8 configurable safety gates, deterministic 8-status worst-case abstention engine, and structured `EvidenceRequest` generation.
  - **Stage 14 (`cif.recommendations`):** Hard Stage-13-gated recommendation generation, 10-point structured explanations, upstream Stage 6–13 evidence linking, and explicit value-judgment vs. causal-evidence separation.
  - **Stage 15 (`cif.monitoring`):** Immutable human feedback recording, post-decision outcome logging, Stage-10-delegated distribution-shift and performance monitoring, structured alerts, recommendation reassessment overlays, full decision audit trails, and controlled Stage 15 → Stage 2 feedback signals (`mutates_raw_data=False`).

---

## Subsequent Research & Engineering Milestones (Out of Scope for Phase 10)

The following items are intentionally deferred until after the core 15-stage verification milestone:

1. **Multi-Domain Empirical Benchmarking:** Pre-registered evaluation studies across healthcare, education, finance, and business using semi-synthetic and approved observational/experimental datasets.
2. **Extended Structural & Estimator Families:** Nonlinear/non-additive SCMs, continuous/multi-valued treatment estimators, and heterogeneous CATE meta-learners where scientifically validated.
3. **Authentication, RBAC & Persistent Database Backend:** Replacing caller-supplied `reviewer_id` and filesystem JSON artifact storage with enterprise identity and transactional persistence for multi-user deployments.
4. **Dedicated UI Polish & Publication Artifacts:** Separate visual design pass, public documentation portal, release packaging, and academic manuscript preparation.
