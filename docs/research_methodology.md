# CIF Research Methodology

**Research Title:** *Beyond Predictive Analytics: A Causal Intelligence Framework for Reliable and Explainable AI-Driven Decision Science*

---

## 1. Research Problem & Motivation

Modern AI-driven decision systems predominantly optimize predictive accuracy under observational distributions $P(Y \mid X)$. While effective for passive forecasting, purely predictive models suffer from fundamental failure modes when deployed to guide interventions:

1. **Confounding Bias:** Historical treatment assignment policies (e.g., clinician prescribing by severity, advisor tutoring referrals, historical credit underwriting) induce spurious associations between actions and outcomes.
2. **Intervention-Induced Distribution Shift:** Acting on a predictive model alters the data-generating process, invalidating associational relationships.
3. **Opaque & Misleading Explanations:** Post-hoc associational feature attributions (e.g., correlation-based SHAP rankings) are routinely misinterpreted as actionable causal levers.
4. **Overconfident Automation:** Standard pipelines emit point recommendations even when positivity fails, unobserved confounding dominates, or causal effects are formally non-identifiable.

The **Causal Intelligence Framework (CIF)** investigates how integrating parallel predictive and causal reasoning with explicit uncertainty quantification, robustness refutation, and mandatory epistemic abstention yields safer, more reliable, and more explainable decision science across domains.

---

## 2. Theoretical & Epistemological Foundations

CIF synthesizes four complementary formalisms:

1. **Pearl's Causal Hierarchy (Ladder of Causation):**
   - *Rung 1 (Association — Stage 3):* $P(Y \mid X)$ via the Predictive Intelligence Engine.
   - *Rung 2 (Intervention — Stages 4–7):* $P(Y \mid \text{do}(T=t), X)$ via SCM construction, graphical identification, and causal effect estimation.
   - *Rung 3 (Counterfactual — Stage 8):* $P(Y_t \mid T=t', Y=y', X=x)$ via structural abduction-action-prediction and recourse generation.
2. **Neyman–Rubin Potential Outcomes & Semiparametric Efficiency:** Supports rigorous estimand definitions (ATE, ATT, CATE), positivity/common-support auditing, and doubly robust estimation.
3. **Sensitivity Analysis & Refutation Science:** Explicitly acknowledges that unconfoundedness is generally untestable from observational data alone, requiring structured refutation tests and confounding sensitivity bounds (Stage 11).
4. **Risk-Sensitive Decision Theory with Abstention:** Models abstention (Stage 13) as a first-class optimal action whenever epistemic uncertainty or assumption fragility exceeds domain-stakes thresholds.

---

## 3. Multi-Domain Validation Strategy (Planned Phases 3–5)

To demonstrate that CIF generalizes beyond a single vertical, core algorithms are strictly domain-agnostic while validation spans four distinct high-stakes domains via pluggable `DomainAdapter` modules:

| Domain | Illustrative Decision Problem | Primary Causal Challenges | Governance Context |
|---|---|---|---|
| **Healthcare** | Treatment regimen selection & clinical care pathways | Confounding by indication, immortal-time bias, severe positivity gaps | HIPAA, FDA CDS, IRB |
| **Education** | Tutoring & retention interventions | Classroom clustering, peer spillover, student self-selection | FERPA, educational equity |
| **Finance** | Credit restructuring & policy adjustments | Reject inference, macroeconomic regime shift, fair-lending constraints | SR 11-7, ECOA |
| **Business** | Retention, pricing & operational uplift | Historical targeting bias, seasonality, capacity cannibalization | GDPR, experimentation governance |

---

## 4. Planned Evaluation Criteria

When empirical pipelines execute in Phases 2–5, evaluation will compare CIF against associational-only and ungated causal baselines across five dimensions:

1. **Causal Estimation Fidelity:** Bias, RMSE, and confidence interval coverage on semi-synthetic benchmarks with known ground-truth interventional effects (e.g., IHDP-style or domain-calibrated DGPs).
2. **Abstention Calibration (Selective Reliability):** Precision/recall of Stage 13 abstentions when deliberate confounding, positivity violations, or missingness anomalies are injected.
3. **Decision Policy Value:** Expected interventional utility (and worst-case regret under unobserved confounding) compared to predictive risk-threshold policies.
4. **Explanation Faithfulness:** Verification that causal explanations accurately reflect structural mechanisms while clearly separating associational context.
5. **Closed-Loop Drift Responsiveness:** Speed and accuracy with which Stage 15 monitoring signals trigger Stage 2 quality re-audits under controlled distribution shifts.

---

## 5. Reproducibility & Scientific Integrity Standards

- **Zero Fabricated Results:** Unimplemented stages explicitly report `interface_only` and raise HTTP `501` rather than returning mock metrics.
- **Configuration-Driven Runs:** Every experiment references version-controlled YAML configurations (`configs/`, `experiments/configs/`) and explicit random seeds.
- **Non-Silent Data Handling:** Missing data is audited and declared through `MissingDataPolicy`; silent imputation is disallowed by schema design.
- **Assumption Provenance:** Every artifact carries a `ProvenanceRecord` linking outputs back to the causal assumptions and dataset snapshots that produced them.
