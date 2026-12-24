# CIF Platform Architecture & Scientific Workflow

**Causal Intelligence Framework (CIF)** — *Beyond Predictive Analytics: A Causal Intelligence Framework for Reliable and Explainable AI-Driven Decision Science*

This document provides the complete system architecture and scientific workflow of the CIF platform, covering public showcase access, unified authentication, role-based workspace isolation, the six operational stages powering all eight analytical workspaces, persistence/audit boundaries, and explicit scope distinctions between implemented and planned capabilities.

---

## Brand & Observatory Identity

CIF uses the **Causal Observatory** visual system across its splash-to-dashboard experience and all eight workspaces:

- **Original CIF Emblem:** Continuous animated orbital causal emblem preserved across splash, header, and responsive hero views (with reduced-motion fallback).
- **Primary Burgundy:** `#59171B`
- **Accent Blush:** `#FED7B8`
- **Archival Surfaces:** Warm ivory (`#FBF7F2`) and parchment (`#F3EAE3`) with accessible contrast across dark and light surfaces.

---

## 1. End-to-End Platform Architecture & Scientific Workflow

```mermaid
flowchart TB
    %% CIF Brand Palette: Burgundy #59171B | Blush #FED7B8 | Warm Ivory #FBF7F2
    classDef brand fill:#59171B,stroke:#3D0F12,color:#FED7B8,stroke-width:2px
    classDef access fill:#7A2328,stroke:#59171B,color:#FED7B8,stroke-width:1.5px
    classDef workspace fill:#FBF7F2,stroke:#59171B,color:#3B1114,stroke-width:1.5px
    classDef science fill:#FED7B8,stroke:#59171B,color:#3B1114,stroke-width:1.5px
    classDef gate fill:#FFF4EC,stroke:#8C2D19,color:#59171B,stroke-width:2px
    classDef storage fill:#F3EAE3,stroke:#59171B,color:#3B1114,stroke-width:1.5px
    classDef planned fill:#F7F3F0,stroke:#8C6D62,color:#5A433B,stroke-width:1.5px,stroke-dasharray: 5 5

    subgraph ENTRY["Entry & Unified Authentication"]
        direction LR
        LANDING["Public Landing & Showcase — GET /api/v1/public/showcase (Read-Only Published Artifacts Only)"]:::brand
        REG["Self-Registration — POST /api/v1/auth/register (Immediate Role.USER, Encrypted DOB, scrypt Password)"]:::access
        LOGIN["Unified Login — POST /api/v1/auth/login (Email + Password for Admin, Reviewer & User)"]:::access
        RESET["Password Recovery — POST /api/v1/auth/forgot-password & /reset-password (Env-Configured SMTP/Resend)"]:::planned
        LANDING --> REG
        LANDING --> LOGIN
        LOGIN -. "Expiring Single-Use Link" .-> RESET
    end

    subgraph ACCESS["Role-Based Access Control & Physical Isolation (Fail-Closed ROUTE_POLICIES)"]
        direction LR
        ADMIN["Admin Role — Platform Governance, Visibility Publishing, User Promotion/Demotion, Audit & Purge"]:::brand
        REVIEWER["Academic Reviewer Role — Approved Demo Access (Promoted/Provisioned by Admin Only)"]:::access
        USER["Registered User Role — Independent Personal Research Workspace"]:::access

        ADMIN_REG["Primary Admin Registry — Default-Private Historical Archive (data/, models/, experiments/runs/)"]:::workspace
        REV_BOX["Reviewer Sandbox — reviewer_sandboxes/user_id (Read-Only Demos, Compute/Artifact Caps, Purgeable)"]:::workspace
        USER_WS["Isolated User Workspace — workspaces/users/user_id (LRU WorkspaceRegistryPool, Storage/Model/Compute Quotas)"]:::workspace

        ADMIN --> ADMIN_REG
        REVIEWER --> REV_BOX
        USER --> USER_WS
    end

    REG --> USER
    LOGIN --> ADMIN
    LOGIN --> REVIEWER
    LOGIN --> USER

    subgraph STAGE1["Stage 1: Data Intelligence & Preparation (Workspace 1)"]
        direction LR
        UPLOAD["Ingestion & Registry — CSV/XLSX/JSON Upload, Extension/Size Validation & SHA-256 Snapshotting"]:::science
        PROFILE["Dataset Intelligence Engine — Variable Types, Missingness, Duplicates, Domain Detection & Role Confidence"]:::science
        PREPROC["Explicit Preprocessing — Declared Missing-Data Policy, User Role Overrides & Domain Slicing"]:::science
        UPLOAD --> PROFILE --> PREPROC
    end

    ADMIN_REG --> UPLOAD
    REV_BOX --> UPLOAD
    USER_WS --> UPLOAD

    subgraph STAGE2["Stage 2: Predictive Intelligence (Workspace 2 — Associational Only)"]
        direction LR
        TRAIN["Predictive Training — Regression & Classification Models, Cross-Validation & Calibration Splits"]:::science
        PRED_LOCK["Epistemic Lock — EpistemicStatus.ASSOCIATIONAL_ONLY (causal_interpretation_allowed = False)"]:::gate
        TRAIN --> PRED_LOCK
    end

    subgraph STAGE34["Stages 3 & 4: Causal Discovery & Identification (Workspace 3)"]
        direction LR
        DISCOVER["Causal Discovery — PC, GES, Bootstrap Stability, Temporal & Domain Constraints"]:::science
        GRAPH_VAL["Graph Validation — DAG vs. CPDAG Classification & Temporal Contradiction Checks"]:::gate
        IDENTIFY["Causal Identification — Backdoor / Frontdoor / IV Eligibility & Invariant Adjustment-Set Search"]:::gate
        CPDAG_DIAG["CPDAG Orientation Diagnostics — Enumerates Admissible DAGs & Refuses Non-Invariant Sets"]:::gate
        DISCOVER --> GRAPH_VAL --> IDENTIFY
        GRAPH_VAL --> CPDAG_DIAG --> IDENTIFY
    end

    subgraph STAGE5["Stage 5: Effect Estimation & Counterfactual Analysis (Workspace 4)"]
        direction LR
        EST_GUARD["Stage 7 Safeguards — Live Temporal Revalidation, Ownership, Binary 0/1 vs. Continuous Check & Positivity"]:::gate
        ESTIMATE["Backdoor Effect Estimators — G-Computation, IPTW, PSM, AIPW (Binary) & Linear Adjustment (Continuous)"]:::science
        SCM_FIT["Linear Additive-Noise SCM — Validated DAG Only (Rejects Partially Directed CPDAGs & Missing Residuals)"]:::science
        CF_RUN["Interventions & Counterfactuals — Population do-Operator vs. Unit-Level Abduction-Action-Prediction"]:::science
        EST_GUARD --> ESTIMATE
        SCM_FIT --> CF_RUN
    end

    PREPROC --> TRAIN
    PREPROC --> DISCOVER
    IDENTIFY -- "Backdoor Identifiable" --> EST_GUARD
    GRAPH_VAL -- "Validated DAG Only" --> SCM_FIT

    subgraph STAGE6["Stage 6: Explainability, Reliability, Evidence, Decisions & Monitoring (Workspaces 5–8)"]
        direction LR
        XAI["Explainability (WS 5) — SHAP/Permutation, Causal Graph/Pathway/Mediation & Counterfactual Explanations"]:::science
        RELIAB["Reliability & Shift (WS 5) — Calibration, 7-Way Uncertainty Decomposition & Distribution Shift Audits"]:::science
        ROBUST["Evidence & Robustness (WS 6) — Placebo/Random-Cause/Subsample/Bootstrap Refutation, E-Value & Rosenbaum"]:::science
        DECIDE["Decision Intelligence (WS 7) — Cost Provenance, Linear/Weighted/MCDA Utility & Constrained Optimization"]:::science
        ABSTAIN_GATE["Mandatory Abstention Gate (WS 7) — 8-Status Deterministic Gate & Structured Evidence Requests"]:::gate
        RECOMMEND["Explainable Recommendations (WS 7) — 10-Point Upstream-Linked Guidance (Blocked When Abstained)"]:::science
        MONITOR["Monitoring & Human Feedback (WS 8) — Outcome Tracking, Drift Alerts, Reassessment & Stage 15->2 Signals"]:::science

        XAI --> DECIDE
        RELIAB --> DECIDE
        ROBUST --> DECIDE
        DECIDE --> ABSTAIN_GATE
        ABSTAIN_GATE -- "All Gates Passed" --> RECOMMEND
        RECOMMEND --> MONITOR
    end

    IDENTIFY -- "Frontdoor / IV or Unidentified (Refused)" --> ABSTAIN_GATE
    PRED_LOCK --> XAI
    PRED_LOCK --> RELIAB
    ESTIMATE --> ROBUST
    ESTIMATE --> XAI
    CF_RUN --> XAI
    CF_RUN --> RELIAB
    MONITOR -. "Controlled Non-Silent Signal" .-> PREPROC

    subgraph PERSISTENCE["Results, Visualizations, Storage & Security Audit"]
        direction LR
        UI["Interactive Observatory UI — React Flow DAG/CPDAG Viewer, Plotly Charts & Decision Inspection"]:::storage
        FS["Persistent Artifact Storage — Immutable JSON/CSV Runs & Joblib Models under CIF_DATA_ROOT (Paths Redacted for Non-Admins)"]:::storage
        DB["SQLite WAL Security Store — Users, Sessions, CSRF, Reset Tokens, Artifact Visibility, Quotas & Audit Log"]:::storage
        FUTURE["Planned / Not Yet Implemented — Multi-Worker Redis/PostgreSQL Backend, Automated PDF Export & Nonlinear SCMs"]:::planned
    end

    RECOMMEND --> UI
    ESTIMATE --> FS
    CF_RUN --> FS
    RECOMMEND --> FS
    MONITOR --> FS
    ACCESS --> DB
    ENTRY --> DB
    FS -. "Planned Scaling" .-> FUTURE
    DB -. "Planned Scaling" .-> FUTURE
```

---

## 2. Role Access & Workspace Isolation Architecture

All historical datasets, models, causal graphs, identifications, estimations, SCMs, and decision records default strictly to **`private`** (Admin-only). Non-Admin responses have internal server filesystem paths redacted to logical `cif://` URIs.

```mermaid
flowchart LR
    classDef brand fill:#59171B,stroke:#3D0F12,color:#FED7B8,stroke-width:2px
    classDef access fill:#7A2328,stroke:#59171B,color:#FED7B8,stroke-width:1.5px
    classDef zone fill:#FBF7F2,stroke:#59171B,color:#3B1114,stroke-width:1.5px
    classDef db fill:#F3EAE3,stroke:#59171B,color:#3B1114,stroke-width:1.5px

    ANON["Public Viewer (Anonymous)"]:::zone
    USR_A["Registered User A (Role.USER)"]:::access
    USR_B["Registered User B (Role.USER)"]:::access
    REV["Academic Reviewer (Role.REVIEWER)"]:::access
    ADM["Administrator (Role.ADMIN)"]:::brand

    MW["FastAPI Security Middleware — HttpOnly Cookie, X-CIF-CSRF-Token, Rate Limits & Fail-Closed ROUTE_POLICIES"]:::brand

    ANON --> MW
    USR_A --> MW
    USR_B --> MW
    REV --> MW
    ADM --> MW

    MW -- "published_public only" --> PUB["Public Showcase Read View"]:::zone
    MW -- "Physical Registry Isolation" --> WSA["workspaces/users/usr-A"]:::zone
    MW -- "Physical Registry Isolation" --> WSB["workspaces/users/usr-B"]:::zone
    MW -- "reviewer_demo + own sandbox" --> REVS["reviewer_sandboxes/rev-id"]:::zone
    MW -- "Full Access + Governance" --> ADMREG["Primary Admin Registry + Governance APIs"]:::db

    PUB --> LEDGER["SQLite WAL Security & Audit Ledger (security/cif_security.db)"]:::db
    WSA --> LEDGER
    WSB --> LEDGER
    REVS --> LEDGER
    ADMREG --> LEDGER
```

---

## 3. Operational Stages, Workspaces & Implementation Status

| Operational Stage | Capability Workspaces | Core Backend Modules | Implementation Status |
| :--- | :--- | :--- | :--- |
| **1. Data Intelligence** | 1. Data Intelligence | `data_input`, `preprocessing`, `dataset_intelligence`, `domain_adapters` | **Implemented & Verified** — Ingestion, SHA-256 snapshotting, profiling, missingness policies, domain slicing, and role overrides. |
| **2. Predictive Intelligence** | 2. Predictive and Causal Intelligence | `predictive_engine` | **Implemented & Verified** — Regression/classification models locked to `ASSOCIATIONAL_ONLY`, calibration splits, disk persistence across restarts. |
| **3. Causal Discovery** | 3. Causal Discovery and Identification | `causal_discovery` | **Implemented & Verified** — PC, GES, bootstrap stability, temporal/domain constraints, DAG/CPDAG validation. |
| **4. Causal Identification** | 3. Causal Discovery and Identification | `causal_identification` | **Implemented & Verified** — Backdoor/frontdoor/IV eligibility checks, invariant adjustment sets, CPDAG orientation diagnostics, and refusal guards. |
| **5. Causal Estimation & Counterfactuals** | 4. Effect Estimation and Counterfactual Analysis | `causal_estimation`, `counterfactual_engine` | **Implemented with Explicit Scientific Scope** — Stage 7 supports **backdoor estimators only** (G-Comp, IPTW, PSM, AIPW for binary 0/1; Linear Adjustment for continuous). Stage 8 supports **linear additive-noise SCMs on validated DAGs only** (refuses CPDAGs and nonlinear/latent SCM claims). |
| **6. Decision, Evidence & Monitoring** | 5. Explainability & Reliability · 6. Evidence & Robustness · 7. Decision Intelligence & Recommendations · 8. Monitoring & Human Feedback | `explainability`, `reliability`, `evidence_check`, `decision_engine`, `abstention`, `recommendations`, `monitoring` | **Implemented & Verified** — SHAP/permutation & causal explanations, calibration/shift audits, refutation/E-value/Rosenbaum checks, MCDA utility, mandatory abstention gate, human feedback, and non-silent Stage 15→2 signals. |
| **Security, Auth & Multi-User Workspaces** | Auth Modal, Sign Up, Account Security, My Workspace, Admin Access Governance | `security/*`, `api/v1/{auth,admin,public,workspace}` | **Implemented & Verified (Single-Worker)** — Unified email/password auth, immediate `Role.USER` registration, Admin promotion/demotion to Reviewer, HttpOnly+CSRF sessions, encrypted DOB at rest, isolated `WorkspaceRegistryPool`, SQLite WAL audit log. |
| **Password Recovery Email Delivery** | Forgot Password / Reset Link Flow | `security/email.py` | **Environment-Dependent** — Requires configuring `CIF_EMAIL_PROVIDER` (`smtp` or `resend`), verified `CIF_EMAIL_FROM`, and `CIF_OTP_PEPPER`; fails closed (HTTP 503) if unconfigured. Registration does not require email delivery. |
| **Horizontal Multi-Worker Scaling & Automated Report Export** | Deployment Infrastructure / Reporting | — | **Planned (Not Yet Implemented)** — Shared Redis rate-limit/session store, PostgreSQL backend migration, nonlinear/latent SCM families, frontdoor/IV Stage 7 estimators, and automated PDF/DOCX report export are not yet implemented. |

---

## 4. Scientific & Security Guarantees Preserved

1. **No Silent Fabrication:** Unidentified causal queries, temporally invalid historical graphs, partially directed CPDAGs without an invariant adjustment set, and unsupported estimator/treatment-type pairings are explicitly refused rather than silently coerced.
2. **Default-Private Artifacts:** Historical research datasets and analysis runs remain private unless explicitly promoted by an Admin.
3. **No Secret or PII Leakage:** Passwords are hashed with `scrypt`, session tokens with SHA-256, reset tokens with HMAC-SHA256, and dates of birth are encrypted at rest and never used as authentication or recovery factors.
