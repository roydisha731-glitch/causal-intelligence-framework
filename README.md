# Causal Intelligence Framework (CIF)

**Research Title:** *Beyond Predictive Analytics: A Causal Intelligence Framework for Reliable and Explainable AI-Driven Decision Science*

**Current Milestone:** `Phase 1 — Research Foundation` (Modular monorepo, typed Pydantic v2 contracts, decoupled domain adapters, 15-stage pipeline interfaces, FastAPI service, React + TypeScript scientific dashboard, and automated test suites).

---

## Core Scientific Principles

1. **Association Never Proves Causation:** Outputs from the Predictive Intelligence Engine (`PredictionResult`) are structurally locked to `EpistemicStatus.ASSOCIATIONAL_ONLY` with `causal_interpretation_allowed = False`.
2. **Evidence-Gated Decisions & Safe Abstention:** Whenever causal identifiability, positivity/overlap, calibration, or refutation checks fail, the Decision Intelligence Engine (Stage 12) routes to **Stage 13: Abstain / Request More Evidence** rather than issuing an unsupported intervention recommendation.
3. **No Silent Data Replacement:** Missing or malformed records are never silently imputed. Every dataset and causal request must declare an explicit `MissingDataPolicy`.
4. **Domain-Agnostic Core:** All 12 analytical backend modules remain strictly independent of any single domain. Healthcare, education, finance, and business governance rules live inside pluggable `DomainAdapter` modules.
5. **No Fabricated Results:** Phase 1 placeholder modules honestly report `interface_only` status and return HTTP `501 STAGE_NOT_IMPLEMENTED` if algorithmic execution is invoked.

---

## Monorepo Structure

```text
Causal Intelligence Framework/
├── backend/
│   ├── cif/
│   │   ├── api/v1/                 # Versioned FastAPI routers (health, pipeline, domains, datasets, experiments, contracts)
│   │   ├── core/                   # Central YAML+env config, structured JSON logging, exceptions, 15-stage registry
│   │   ├── schemas/                # Pydantic v2 common data contracts
│   │   ├── domain_adapters/        # Pluggable adapters: healthcare, education, finance, business
│   │   ├── data_input/             # Stage 1 interface & placeholder
│   │   ├── preprocessing/          # Stage 2 interface & placeholder
│   │   ├── predictive_engine/      # Stage 3 interface & placeholder
│   │   ├── causal_discovery/       # Stages 4 & 5 interface & placeholder
│   │   ├── causal_identification/  # Stage 6 interface & placeholder
│   │   ├── causal_estimation/      # Stage 7 interface & placeholder
│   │   ├── counterfactual_engine/  # Stage 8 interface & placeholder
│   │   ├── explainability/         # Stage 9 interface & placeholder
│   │   ├── reliability/            # Stage 10 interface & placeholder
│   │   ├── evidence_check/         # Stage 11 interface & placeholder
│   │   ├── decision_engine/        # Stages 12, 13 & 14 interface & placeholder
│   │   ├── monitoring/             # Stage 15 interface & placeholder (closes loop -> Stage 2)
│   │   └── main.py                 # FastAPI app factory, CORS, logging middleware, OpenAPI
│   ├── tests/                      # Pytest test suite
│   ├── pyproject.toml
│   └── requirements.txt
├── frontend/                       # React + TypeScript + Vite + React Flow + Plotly + Vitest
├── configs/                        # Reproducible YAML runtime & per-domain configs
├── data/                           # Immutable raw/processed/schemas layout (no fabricated datasets)
├── experiments/                    # Reproducible YAML experiment configs & run manifests
├── research/                       # Literature notes, evaluation protocols, ADRs
└── docs/                           # Complete technical & research documentation
```

---

## Quick Start

### 1. Backend (Python + FastAPI)

```powershell
cd backend
py -3.14 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt

# Run backend test suite
.\.venv\Scripts\python.exe -m pytest

# Start FastAPI server (OpenAPI docs at http://127.0.0.1:8000/docs)
.\.venv\Scripts\python.exe -m uvicorn cif.main:app --host 127.0.0.1 --port 8000 --reload
```

### 2. Frontend (React + TypeScript + Vite)

```powershell
cd frontend
npm install

# Run Vitest unit & connectivity tests
npm test

# Start Vite research dashboard (http://127.0.0.1:5173)
npm run dev
```

---

## Documentation Index

- [System Architecture](docs/system_architecture.md) — Full 15-stage architecture, parallel predictive/causal branches, integration points, abstention gate, and Stage 15 → Stage 2 feedback loop.
- [Common Data Contracts](docs/data_contracts.md) — Pydantic v2 schemas, epistemic invariants, missing-data policies, and provenance specifications.
- [Development Roadmap](docs/development_roadmap.md) — Phased implementation plan from Phase 1 (Foundation) to Phase 5 (Multi-Domain Validation).
- [Research Methodology](docs/research_methodology.md) — Scientific framing, causal hierarchy foundations, multi-domain evaluation protocol, and reproducibility standards.
