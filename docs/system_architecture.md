# CIF System Architecture

## 1. Architectural Overview

The **Causal Intelligence Framework (CIF)** is structured as a modular, domain-agnostic 15-stage decision science architecture. Unlike conventional predictive ML pipelines that couple correlational risk scores directly to decisions, CIF maintains two explicit parallel analytical branches after preprocessing—an **Associational Predictive Branch** and an **Interventional/Counterfactual Causal Branch**—and requires outputs to pass **Explainability**, **Reliability & Uncertainty Evaluation**, and **Evidence & Robustness Checks** before entering an evidence-gated **Decision Intelligence Engine**.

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

    %% Decision Gate & Dual Output Pathways
    S9 --> S12["12. Decision Intelligence Engine"]
    S10 --> S12
    S11 --> S12

    S12 -->|"Insufficient Evidence / Failed Checks"| S13["13. Abstain / Request\nMore Evidence"]
    S12 -->|"Verified Causal Evidence & Reliability"| S14["14. Explainable Decision\nRecommendations"]

    %% Human Feedback & Closed Loop
    S13 --> S15["15. Human Feedback and Monitoring"]
    S14 --> S15
    S15 -.->|"Closed Feedback Loop:\nDrift, Missingness, Expert Audits"| S2
```

---

## 2. Canonical 15-Stage Sequence

| Stage | Name | Backend Package | Architectural Branch | Phase 1 Status |
|---:|---|---|---|---|
| 1 | Multi-Source Data Input | `cif.data_input` | Input & Quality | `interface_only` |
| 2 | Data Quality and Preprocessing | `cif.preprocessing` | Input & Quality | `interface_only` |
| 3 | Predictive Intelligence Engine | `cif.predictive_engine` | Predictive Branch | `interface_only` |
| 4 | Causal Knowledge and Discovery Engine | `cif.causal_discovery` | Causal Branch | `interface_only` |
| 5 | Causal Graph / Structural Causal Model | `cif.causal_discovery` | Causal Branch | `interface_only` |
| 6 | Causal Identification | `cif.causal_identification` | Causal Branch | `interface_only` |
| 7 | Causal Effect Estimation | `cif.causal_estimation` | Causal Branch | `interface_only` |
| 8 | Counterfactual and Intervention Engine | `cif.counterfactual_engine` | Causal Branch | `interface_only` |
| 9 | Explainability Engine | `cif.explainability` | Integration & Evaluation | `interface_only` |
| 10 | Reliability and Uncertainty Evaluation | `cif.reliability` | Integration & Evaluation | `interface_only` |
| 11 | Evidence and Robustness Check | `cif.evidence_check` | Integration & Evaluation | `interface_only` |
| 12 | Decision Intelligence Engine | `cif.decision_engine` | Decision Output | `interface_only` |
| 13 | Abstain / Request More Evidence | `cif.decision_engine` | Decision Output (Insufficient Evidence) | `interface_only` |
| 14 | Explainable Decision Recommendations | `cif.decision_engine` | Decision Output (Sufficient Evidence) | `interface_only` |
| 15 | Human Feedback and Monitoring | `cif.monitoring` | Feedback & Monitoring | `interface_only` |

---

## 3. Parallel Predictive and Causal Branches

After **Stage 2 (Data Quality and Preprocessing)** audits missingness, validity bounds, and schema provenance, the pipeline intentionally splits into two independent branches:

1. **Predictive Branch (Stage 3 — Predictive Intelligence Engine):**
   - Estimates conditional outcome distributions $P(Y \mid X)$ and baseline risk trajectories.
   - Outputs are permanently bound to `EpistemicStatus.ASSOCIATIONAL_ONLY` with `causal_interpretation_allowed = False`.
   - Useful for risk stratification, triage context, and nuisance estimation—**never** sufficient on its own to justify an intervention.

2. **Causal Branch (Stages 4–8):**
   - **Stage 4 (Causal Knowledge & Discovery):** Synthesizes domain expert priors, literature constraints, and structure-learning algorithms while tracking equivalence classes.
   - **Stage 5 (Causal Graph / SCM):** Formalizes observed nodes, latent confounders, directed/bidirected edges, and declared `CausalAssumption` records.
   - **Stage 6 (Causal Identification):** Applies backdoor, front-door, instrumental variable, or general do-calculus criteria to determine whether the target estimand (e.g., ATE, ATT, CATE) is formally identifiable.
   - **Stage 7 (Causal Effect Estimation):** Estimates identified causal effects using estimators such as AIPW / Doubly Robust, Double/Debiased ML, or causal forests—strictly conditioned on Stage 6 identification.
   - **Stage 8 (Counterfactual & Intervention Engine):** Evaluates candidate `do(T=t)` policies and individual counterfactual recourse while respecting domain-adapter prohibited interventions.

---

## 4. Integration Points

The two branches reconverge across four tightly governed integration stages:

- **Stage 9 (Explainability Engine):** Combines associational feature attributions (from Stage 3) with structural causal pathways and counterfactual recourse (from Stages 7–8), labeling each component with its epistemic provenance so users never conflate predictive importance with causal leverage.
- **Stage 10 (Reliability and Uncertainty Evaluation):** Synthesizes predictive calibration error, epistemic/aleatoric uncertainty intervals, effective sample size, and causal positivity/overlap scores into a unified `UncertaintyInformation` contract.
- **Stage 11 (Evidence and Robustness Check):** Executes identification verification, placebo/refutation tests, and unobserved-confounding sensitivity bounds (e.g., Rosenbaum $\Gamma$ / E-values) to emit a binary sufficiency gate (`EvidenceAssessment.evidence_sufficient`).
- **Stage 12 (Decision Intelligence Engine):** Integrates explanations, uncertainty, domain stakes, and the Stage 11 evidence gate to route deterministically between Stage 13 and Stage 14.

---

## 5. Insufficient-Evidence Pathway (Stage 12 → Stage 13)

A defining architectural property of CIF is **mandatory epistemic abstention**:

- Whenever `evidence_assessment.evidence_sufficient` is `False` (for example: non-identifiable estimand in Stage 6, positivity/overlap violation in Stage 10, refutation failure in Stage 11, or unresolved high missingness in Stage 2), Stage 12 routes to **Stage 13: Abstain / Request More Evidence**.
- This invariant is enforced directly at the Pydantic contract level (`DecisionRecommendation`): attempting to construct a `RECOMMEND` pathway or populate `recommended_action` when `evidence_sufficient=False` raises a schema validation error.
- Stage 13 produces structured `AbstentionReason` records specifying which evidence, covariates, or experimental designs are needed before an intervention can be safely recommended.

---

## 6. Closed Feedback Loop (Stage 15 → Stage 2)

Both Stage 13 (Abstain) and Stage 14 (Explainable Decision Recommendations) feed into **Stage 15: Human Feedback and Monitoring**, which maintains a formal closed feedback loop back to **Stage 2: Data Quality and Preprocessing**:

- Captures domain expert reviews, overrides, post-decision real-world outcomes, and unresolved abstention tickets.
- Detects covariate shift, concept/mechanism drift, emerging missingness spikes, and assumption violations.
- Emits structured feedback signals into Stage 2 to trigger data-quality re-audits, missingness policy reviews, and downstream re-identification rather than allowing silent model degradation.

---

## 7. Multi-Domain Adapter Architecture

Core pipeline modules never branch on domain names (`if domain == "healthcare"` is prohibited in core modules). Instead, domain-specific requirements are encapsulated in `backend/cif/domain_adapters/`:

- `DomainAdapter` (abstract base interface)
- `HealthcareDomainAdapter`
- `EducationDomainAdapter`
- `FinanceDomainAdapter`
- `BusinessDomainAdapter`
- `DomainAdapterRegistry` (supports adding new domains without modifying core packages)
