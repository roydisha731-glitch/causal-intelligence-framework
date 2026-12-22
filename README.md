# Causal Intelligence Framework (CIF)

**Research Title:** *Beyond Predictive Analytics: A Causal Intelligence Framework for Reliable and Explainable AI-Driven Decision Science*

**Current Milestone:** `Phase 10 — Complete 15-Stage Pipeline` (All 15 stages implemented and verified end-to-end across Multi-Source Data Input, Preprocessing, Predictive Intelligence, Causal Discovery & SCM, Identification, Effect Estimation, Counterfactual & Intervention Engine, Explainability, Reliability & Uncertainty Evaluation, Evidence & Robustness Checks, Decision Intelligence, Mandatory Abstention / Evidence Requests, Explainable Decision Recommendations, and Human Feedback & Monitoring with the Stage 15 → Stage 2 controlled feedback loop).

---

## Core Scientific Principles

1. **Association Never Proves Causation:** Outputs from the Predictive Intelligence Engine (`PredictionResult`) are structurally locked to `EpistemicStatus.ASSOCIATIONAL_ONLY` with `causal_interpretation_allowed = False`.
2. **Evidence-Gated Decisions & Mandatory Abstention:** Stage 14 (`recommendations`) is strictly gated behind Stage 13 (`abstention`). Whenever causal identifiability, positivity/overlap, calibration, reliability, robustness, or cost/input prerequisites fail, Stage 13 blocks recommendation issuance (`HTTP 422 RECOMMENDATION_BLOCKED_BY_ABSTENTION`) and generates concrete `EvidenceRequest` items instead.
3. **No Silent Data Replacement or Cost Fabrication:** Missing or malformed records are never silently imputed (`MissingDataPolicy` required). Missing financial costs, monetary valuations, or stakeholder weights are never invented; cost provenance (`measured`, `user_supplied_estimate`, `hypothetical_assumption`, `unavailable`) is recorded explicitly.
4. **Domain-Agnostic Core:** All analytical backend packages remain strictly independent of any single domain. Healthcare, education, finance, and business governance rules and prohibited interventions live inside pluggable `DomainAdapter` modules.
5. **Immutable Provenance & Human-in-the-Loop Governance:** Every execution across Stages 1–15 persists immutable JSON artifacts under `experiments/runs/<stage>/<id>/result.json`. Stage 15 human feedback (`accepted`, `rejected`, `modified`, `deferred`, `escalated`) never overwrites original Stage 14 recommendations and never silently mutates raw data or retrains models.

---

## Monorepo Structure

```text
Causal Intelligence Framework/
├── backend/
│   ├── cif/
│   │   ├── api/v1/                 # Versioned FastAPI routers across all 15 stages
│   │   ├── core/                   # Central YAML+env config, structured JSON logging, exceptions, 15-stage registry
│   │   ├── schemas/                # Pydantic v2 strict data contracts (Stages 1–15)
│   │   ├── domain_adapters/        # Pluggable adapters: healthcare, education, finance, business
│   │   ├── data_input/             # Stage 1: Multi-source ingestion & SHA-256 snapshotting
│   │   ├── preprocessing/          # Stage 2: Data quality auditing & explicit missing-data handling
│   │   ├── predictive_engine/      # Stage 3: Associational-only predictive models & calibration splits
│   │   ├── causal_discovery/       # Stages 4 & 5: PC, GES, bootstrap stability, domain constraints & candidate DAG/CPDAGs
│   │   ├── causal_identification/  # Stage 6: Backdoor, frontdoor, IV eligibility & adjustment-set finder
│   │   ├── causal_estimation/      # Stage 7: G-computation, IPTW, PSM, AIPW, Linear Adjustment & diagnostics
│   │   ├── counterfactual_engine/  # Stage 8: Linear additive-noise SCM, do-operator interventions & AAP counterfactuals
│   │   ├── explainability/         # Stage 9: Predictive attributions (SHAP/permutation) & causal/pathway/counterfactual explanations
│   │   ├── reliability/            # Stage 10: Calibration, 7-way uncertainty decomposition, causal/SCM/CF audits & shift detection
│   │   ├── evidence_check/         # Stage 11: Refutation tests, E-value, Rosenbaum bounds, unmeasured confounding & estimator/graph robustness
│   │   ├── decision_engine/        # Stage 12: Intervention comparison, linear/weighted/cost-benefit/MCDA utility & constrained optimization
│   │   ├── abstention/             # Stage 13: 8-status deterministic abstention gates & structured evidence requests
│   │   ├── recommendations/        # Stage 14: Stage-13-gated 10-point explainable recommendations & upstream evidence linking
│   │   ├── monitoring/             # Stage 15: Human feedback, outcome/shift/performance monitoring, alerts, reassessment & Stage 15->2 signals
│   │   └── main.py                 # FastAPI app factory, CORS, logging middleware, OpenAPI
│   ├── tests/                      # Pytest backend test suite (all 15 stages)
│   ├── pyproject.toml
│   └── requirements.txt
├── frontend/                       # React + TypeScript + Vite + React Flow + Plotly + Vitest (15-stage workbench)
├── configs/                        # Reproducible YAML runtime & per-domain configs
├── data/                           # Immutable raw/processed/schemas layout
├── experiments/                    # Reproducible YAML experiment configs & immutable run artifacts
├── research/                       # Literature notes, evaluation protocols, ADRs
└── docs/                           # System architecture, contracts, roadmap & methodology documentation
```

---

## Quick Start

### 1. Backend (Python + FastAPI)

```powershell
cd backend
py -3.14 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt

# Run complete backend Pytest suite (Stages 1–15)
.\.venv\Scripts\python.exe -m pytest -v

# Start FastAPI server (OpenAPI docs at http://127.0.0.1:8000/docs)
.\.venv\Scripts\python.exe -m uvicorn cif.main:app --host 127.0.0.1 --port 8000 --reload
```

### 2. Frontend (React + TypeScript + Vite)

```powershell
cd frontend
npm install

# Run complete Vitest unit & component test suite
npm test -- --run

# Run TypeScript type check and Vite production build
npm run build

# Start Vite research dashboard (http://127.0.0.1:5173)
npm run dev
```

---

## API Surface Overview (`/api/v1`)

- **Core & Governance:** `/health`, `/api/v1/pipeline`, `/api/v1/domains`, `/api/v1/contracts/*`, `/api/v1/experiments`
- **Stages 1–2 (Data & Preprocessing):** `/api/v1/datasets/*`
- **Stage 3 (Predictive):** `/api/v1/predictive/*`
- **Stages 4–5 (Discovery & Graphs):** `/api/v1/causal-discovery/*`
- **Stage 6 (Identification):** `/api/v1/causal-identification/*`
- **Stage 7 (Estimation):** `/api/v1/causal-estimation/*`
- **Stage 8 (Counterfactuals & Interventions):** `/api/v1/counterfactual/*`
- **Stage 9 (Explainability):** `/api/v1/explainability/*`
- **Stage 10 (Reliability & Shift):** `/api/v1/reliability/*`
- **Stage 11 (Evidence & Robustness):** `/api/v1/evidence/*`
- **Stage 12 (Decision Intelligence):** `/api/v1/decisions/*` (`methods`, `validate`, `evaluate`, `compare`, `optimize`, `results`, `results/{id}`, `results/{id}/diagnostics`)
- **Stage 13 (Abstention & Evidence Requests):** `/api/v1/abstention/*` (`gates`, `evaluate`, `results`, `results/{id}`, `results/{id}/evidence-requests`)
- **Stage 14 (Explainable Recommendations):** `/api/v1/recommendations/*` (`validate`, `generate`, `results`, `results/{recommendation_id}`, `results/{recommendation_id}/explanation`)
- **Stage 15 (Human Feedback & Monitoring):** `/api/v1/monitoring/*` (`feedback`, `feedback/{feedback_id}`, `outcomes`, `decisions`, `decisions/{decision_id}/audit`, `monitor`, `alerts`, `alerts/{alert_id}`, `reassess`, `events`)

---

## Known Limitations & Scope Boundaries

- **Caller-Supplied Reviewer Identity:** Stage 15 human feedback records `reviewer_id` as an explicit caller-supplied string; full enterprise authentication/RBAC is outside the current single-user research prototype scope.
- **No Autonomous Execution or Silent Retraining:** CIF produces decision recommendations and `Stage2FeedbackSignal` records for human review; it does not execute real-world interventions autonomously or silently retrain models upon drift.
- **SCM & Estimator Scope:** Stage 8 currently implements linear additive-noise structural causal models (rejecting unsupported nonlinear/latent-variable SCM claims explicitly). Stage 12 supports numeric and binary outcomes (explicitly refusing unsupported categorical utility evaluation) and does not include reinforcement learning or autonomous policy learning.
- **Observational Epistemic Ceiling:** Observational causal estimates, sensitivity bounds, and utility scores remain assumption-dependent and are never promoted to experimentally proven causal facts.

---

## Documentation Index

- [System Architecture](docs/system_architecture.md) — Full 15-stage architecture, parallel predictive/causal branches, integration points, mandatory Stage 13 abstention gate, and Stage 15 → Stage 2 controlled feedback loop.
- [Common Data Contracts](docs/data_contracts.md) — Pydantic v2 schemas across Stages 1–15, epistemic invariants, missing-data policies, cost provenance, and audit-trail contracts.
- [Development Roadmap](docs/development_roadmap.md) — Complete 10-phase implementation history and future empirical validation milestones.
- [Research Methodology](docs/research_methodology.md) — Scientific framing, causal hierarchy foundations, multi-domain evaluation protocol, and reproducibility standards.
