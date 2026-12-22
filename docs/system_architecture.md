# CIF System Architecture

## 1. Architectural Overview

The **Causal Intelligence Framework (CIF)** is structured as a modular, domain-agnostic 15-stage decision science architecture. Unlike conventional predictive ML pipelines that couple correlational risk scores directly to decisions, CIF maintains two explicit parallel analytical branches after preprocessing—an **Associational Predictive Branch** and an **Interventional/Counterfactual Causal Branch**—and requires outputs to pass **Explainability (Stage 9)**, **Reliability & Uncertainty Evaluation (Stage 10)**, **Evidence & Robustness Checks (Stage 11)**, **Decision Intelligence (Stage 12)**, and **Mandatory Abstention Gating (Stage 13)** before any **Explainable Decision Recommendation (Stage 14)** can be issued. All outputs feed into **Human Feedback and Monitoring (Stage 15)**, which closes a controlled, non-mutating feedback loop back to **Stage 2**.

```mermaid
flowchart LR
    S1["1. Multi-Source Data Input"] --> S2["2. Data Quality and Preprocessing"]

    %% Parallel Branches
    S2 --> S3["3. Predictive Intelligence Engine\n(Associational Only)"]
    S2 --> S4["4. Causal Knowledge and\nDiscovery Engine"]

    %% Causal Branch
    S4 --> S5["5. Causal Graph /\nStructural Causal Model"]
    S5 --> S6["6. Causal Identification"]
    S6 --> S7["7. Causal Effect Estimation"]
    S5 --> S8["8. Counterfactual and\nIntervention Engine"]
    S7 --> S8

    %% Integration Points
    S3 --> S9["9. Explainability Engine"]
    S7 --> S9
    S8 --> S9

    S3 --> S10["10. Reliability and\nUncertainty Evaluation"]
    S7 --> S10
    S8 --> S10

    S6 --> S11["11. Evidence and\nRobustness Check"]
    S7 --> S11
    S10 --> S11

    %% Decision Evaluation, Mandatory Abstention Gate & Recommendations
    S9 --> S12["12. Decision Intelligence Engine"]
    S10 --> S12
    S11 --> S12

    S12 --> S13["13. Abstain / Request\nMore Evidence (Safety Gate)"]
    S13 -->|"Blocked / Abstain / Evidence Needed"| S15["15. Human Feedback and Monitoring"]
    S13 -->|"Cleared (Permitted / With Caveats)"| S14["14. Explainable Decision\nRecommendations"]
    S14 --> S15

    %% Controlled Closed Loop
    S15 -.->|"Controlled Feedback Signal (No Silent Mutation):\nDrift, Outcome Deviation, Reassessment"| S2
```

---

## 2. Canonical 15-Stage Sequence (All 15 Stages Implemented — Phase 10)

| Stage | Name | Backend Package | Primary API Prefix | Architectural Branch | Status |
|---:|---|---|---|---|---|
| 1 | Multi-Source Data Input | `cif.data_input` | `/api/v1/datasets` | Input & Quality | `implemented` |
| 2 | Data Quality and Preprocessing | `cif.preprocessing` | `/api/v1/datasets` | Input & Quality | `implemented` |
| 3 | Predictive Intelligence Engine | `cif.predictive_engine` | `/api/v1/predictive` | Predictive Branch | `implemented` |
| 4 | Causal Knowledge and Discovery Engine | `cif.causal_discovery` | `/api/v1/causal-discovery` | Causal Branch | `implemented` |
| 5 | Causal Graph / Structural Causal Model | `cif.causal_discovery` | `/api/v1/causal-discovery` | Causal Branch | `implemented` |
| 6 | Causal Identification | `cif.causal_identification` | `/api/v1/causal-identification` | Causal Branch | `implemented` |
| 7 | Causal Effect Estimation | `cif.causal_estimation` | `/api/v1/causal-estimation` | Causal Branch | `implemented` |
| 8 | Counterfactual and Intervention Engine | `cif.counterfactual_engine` | `/api/v1/counterfactual` | Causal Branch | `implemented` |
| 9 | Explainability Engine | `cif.explainability` | `/api/v1/explainability` | Integration & Evaluation | `implemented` |
| 10 | Reliability and Uncertainty Evaluation | `cif.reliability` | `/api/v1/reliability` | Integration & Evaluation | `implemented` |
| 11 | Evidence and Robustness Check | `cif.evidence_check` | `/api/v1/evidence` | Integration & Evaluation | `implemented` |
| 12 | Decision Intelligence Engine | `cif.decision_engine` | `/api/v1/decisions` | Decision Layer | `implemented` |
| 13 | Abstain / Request More Evidence | `cif.abstention` | `/api/v1/abstention` | Mandatory Safety Gate | `implemented` |
| 14 | Explainable Decision Recommendations | `cif.recommendations` | `/api/v1/recommendations` | Decision Output | `implemented` |
| 15 | Human Feedback and Monitoring | `cif.monitoring` | `/api/v1/monitoring` | Feedback & Monitoring | `implemented` |

---

## 3. Parallel Predictive and Causal Branches

After **Stage 2 (Data Quality and Preprocessing)** audits missingness, validity bounds, and schema provenance, the pipeline intentionally splits into two independent branches:

1. **Predictive Branch (Stage 3 — Predictive Intelligence Engine):**
   - Estimates conditional outcome distributions $P(Y \mid X)$ and baseline risk trajectories.
   - Outputs are permanently bound to `EpistemicStatus.ASSOCIATIONAL_ONLY` with `causal_interpretation_allowed = False`.
   - Useful for risk stratification, triage context, and calibration monitoring—**never** sufficient on its own to justify an intervention.

2. **Causal Branch (Stages 4–8):**
   - **Stages 4–5 (Causal Knowledge, Discovery & Candidate Graphs):** Combines domain constraints with PC and GES discovery, bootstrap edge stability (explicitly distinguished from causal probability), and undirected CPDAG preservation.
   - **Stage 6 (Causal Identification):** Applies backdoor, frontdoor, and instrumental-variable eligibility checks and adjustment-set enumeration without silently orienting CPDAGs.
   - **Stage 7 (Causal Effect Estimation):** Estimates ATE/ATT with G-computation, IPTW, Propensity Score Matching, AIPW, and Linear Adjustment, plus covariate balance, propensity overlap, and effective sample size diagnostics.
   - **Stage 8 (Counterfactual & Intervention Engine):** Fits linear additive-noise structural causal models, executes `do(T=t)` population interventions, and performs Abduction–Action–Prediction individual counterfactual reasoning.

---

## 4. Integration & Evaluation Layer (Stages 9–11)

- **Stage 9 (Explainability Engine):** Produces predictive feature attributions (SHAP/permutation/coefficients) strictly separated from causal graph, identification, effect, pathway, mediation, intervention, and counterfactual explanations.
- **Stage 10 (Reliability and Uncertainty Evaluation):** Evaluates predictive calibration, 7-way uncertainty decomposition (statistical, model, data, identification, structural, methodological, distribution-shift), causal/SCM/counterfactual reliability gates, and dataset distribution shift (PSI, Wasserstein, SMD, missingness delta).
- **Stage 11 (Evidence and Robustness Check):** Executes causal refutation tests (random common cause, placebo treatment/outcome, subsample & bootstrap stability), unmeasured confounding sensitivity (partial $R^2$/tipping point, E-values, Rosenbaum bounds for matched designs), alternative adjustment-set checks, estimator comparisons, and graph-orientation robustness.

---

## 5. Decision Layer & Mandatory Abstention Gate (Stages 12–14)

- **Stage 12 (`cif.decision_engine`):** Evaluates candidate interventions against an explicit baseline (`no_intervention`) using upstream causal artifacts, explicit cost provenance (`measured`, `user_supplied_estimate`, `hypothetical_assumption`, `unavailable`), linear/weighted/cost-benefit/MCDA utilities (with criterion weight sensitivity analysis), uncertainty propagation, risk assessment, and constrained optimization (`maximize_expected_utility`, `maximize_mcda_score`, `minimize_expected_cost_under_benefit_constraint`, `maximize_benefit_under_budget_constraint`). Infeasible problems raise `HTTP 422 DECISION_REFUSED` rather than silently relaxing constraints.
- **Stage 13 (`cif.abstention`):** Enforces 8 configurable safety gates across identification, reliability, evidence robustness, cost/input completeness, extrapolation/support, risk thresholds, utility ambiguity, and domain governance. Emits a deterministic worst-case status from 8 canonical states (`recommendation_permitted`, `recommendation_permitted_with_caveats`, `abstain_insufficient_identification`, `abstain_reliability_failure`, `abstain_evidence_failure`, `abstain_unsafe_decision`, `abstain_missing_information`, `abstain_infeasible_constraints`) alongside actionable `EvidenceRequest` records.
- **Stage 14 (`cif.recommendations`):** Hard-gated by Stage 13 (`AbstentionBlockedError` -> `HTTP 422 RECOMMENDATION_BLOCKED_BY_ABSTENTION` if Stage 13 is not cleared). Produces a 10-point structured explanation (`RecommendationExplanation`), explicit `EvidenceLinkEntry` records tracing back to Stages 6–13, tradeoff tables, and strict separation of causal evidence vs. stakeholder value judgments.

---

## 6. Human Feedback, Monitoring & Controlled Closed Loop (Stage 15 → Stage 2)

- **Immutable Recommendations & Raw Data:** Recording human feedback (`accepted`, `rejected`, `modified`, `deferred`, `escalated`) never mutates original Stage 14 artifacts (`experiments/runs/recommendations/<id>/result.json`). Outdated status after reassessment is overlaid dynamically from immutable Stage 15 reassessment artifacts.
- **Monitoring & Alerts:** Logs post-decision observed outcomes (clearly distinguished from causal effects), delegates distribution-shift monitoring directly to Stage 10 `ReliabilityService.evaluate_distribution_shift`, monitors predictive performance drift, and emits structured alerts (`low`, `moderate`, `high`, `critical`).
- **Stage 15 → Stage 2 Feedback Signal:** Reassessment emits a `Stage2FeedbackSignal` (`mutates_raw_data=False`, `requires_human_approval_for_reprocessing=True`) recommending explicit data quality re-audits, missingness review, or downstream re-identification/re-estimation without silent retraining or raw dataset modification.

---

## 7. Multi-Domain Adapter Architecture

Core pipeline modules never branch on domain names (`if domain == "healthcare"` is prohibited in core modules). Domain-specific rules, decision stakes, regulatory context, and prohibited interventions live in `backend/cif/domain_adapters/`:

- `DomainAdapter` (abstract base interface)
- `HealthcareDomainAdapter`
- `EducationDomainAdapter`
- `FinanceDomainAdapter`
- `BusinessDomainAdapter`
- `DomainAdapterRegistry`
