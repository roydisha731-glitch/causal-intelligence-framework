import { Compass, GitMerge, Layers, ShieldCheck } from 'lucide-react';

export function ProjectOverviewPage() {
  return (
    <div className="cif-stack">
      <div className="cif-page-header">
        <div>
          <h2>Platform Overview</h2>
          <p>
            Research purpose, scientific principles, and domain-independent design of KARANBODH
            (CIF — Causal Intelligence Framework · Decision Science Platform).
          </p>
        </div>
        <span className="cif-badge cif-badge-burgundy">KARANBODH</span>
      </div>

      <div className="cif-card">
        <div className="cif-kpi-label">Research Program</div>
        <h3 style={{ fontSize: '1.2rem', marginTop: '0.4rem', color: 'var(--brand-burgundy)' }}>
          Beyond Predictive Analytics: A Causal Intelligence Framework for Reliable and Explainable
          AI-Driven Decision Science
        </h3>
        <p style={{ color: 'var(--text-secondary)', lineHeight: 1.65, fontSize: '0.92rem' }}>
          Conventional machine learning systems estimate conditional associations{' '}
          <span className="cif-mono">P(Y | X)</span>, yet real-world interventions in healthcare,
          education, finance, and business operations depend on interventional and counterfactual
          quantities such as <span className="cif-mono">P(Y | do(T = t), X)</span>. Acting directly on
          correlational predictions invites confounding bias, spurious feature reliance, and silent
          failure under distribution shift. CIF bridges this gap through an integrated,
          evidence-gated causal intelligence platform that separates predictive context from formally
          identified causal effects and abstains whenever evidence is insufficient.
        </p>
      </div>

      <div className="cif-grid cif-grid-2">
        <div className="cif-card">
          <h3 style={{ display: 'flex', alignItems: 'center', gap: '0.5rem' }}>
            <GitMerge size={18} color="var(--brand-burgundy)" /> Eight Core Intelligence Capabilities
          </h3>
          <ul className="cif-list">
            <li>
              <strong>Data Intelligence:</strong> Multi-source ingestion, missingness auditing
              without silent imputation, schema validation, and auditable preprocessing.
            </li>
            <li>
              <strong>Predictive &amp; Causal Intelligence:</strong> Reproducible classification and
              regression baselines explicitly separated from causal claims.
            </li>
            <li>
              <strong>Causal Discovery &amp; Identification:</strong> Candidate graph discovery with
              domain priors, CPDAG preservation, and formal backdoor, frontdoor, and IV checks.
            </li>
            <li>
              <strong>Effect Estimation &amp; Counterfactuals:</strong> G-computation, IPTW, PSM,
              AIPW, linear adjustment, Structural Causal Models, interventions, and counterfactuals.
            </li>
            <li>
              <strong>Explainability &amp; Reliability:</strong> Separated predictive vs. causal
              explanations alongside calibration, multi-source uncertainty, and shift diagnostics.
            </li>
            <li>
              <strong>Evidence &amp; Robustness:</strong> Refutation tests, E-values, Rosenbaum
              bounds, alternative adjustment sets, and estimator/graph robustness checks.
            </li>
            <li>
              <strong>Decision Intelligence &amp; Recommendations:</strong> Multi-option utility,
              cost-benefit, MCDA, constrained optimization, mandatory abstention gates, and
              evidence-linked recommendations.
            </li>
            <li>
              <strong>Monitoring &amp; Human Feedback:</strong> Immutable human review logs, outcome
              and shift monitoring, alerts, and human-approved reassessment triggers.
            </li>
          </ul>
        </div>

        <div className="cif-card">
          <h3 style={{ display: 'flex', alignItems: 'center', gap: '0.5rem' }}>
            <ShieldCheck size={18} color="var(--brand-burgundy)" /> Scientific Principles
          </h3>
          <ul className="cif-list">
            <li>
              <strong>Association Never Proves Causation:</strong> Predictive outputs remain locked
              to associational epistemic status with causal interpretation explicitly disallowed.
            </li>
            <li>
              <strong>Explicit Assumptions &amp; Provenance:</strong> Unobserved confounders,
              positivity bounds, and structural equation assumptions are recorded as first-class
              artifacts.
            </li>
            <li>
              <strong>Zero Silent Imputation or Cost Fabrication:</strong> Missing data, financial
              costs, and stakeholder weights are never invented or silently substituted.
            </li>
            <li>
              <strong>Mandatory Epistemic Abstention:</strong> Blocking recommendations when
              identification, reliability, or robustness fails is treated as a primary safety
              outcome.
            </li>
            <li>
              <strong>Human-in-the-Loop Governance:</strong> Historical recommendations remain
              immutable; distribution shifts never trigger silent automatic retraining.
            </li>
          </ul>
        </div>
      </div>

      <div className="cif-card">
        <h3 style={{ display: 'flex', alignItems: 'center', gap: '0.5rem' }}>
          <Compass size={18} color="var(--brand-burgundy)" /> Domain-Independent Architecture
        </h3>
        <p className="cif-muted" style={{ marginBottom: '0.75rem' }}>
          Core analytical engines operate strictly on typed domain-neutral contracts. Governance
          rules, decision stakes, regulatory context, and prohibited interventions live inside
          pluggable domain adapters:
        </p>
        <div className="cif-grid cif-grid-4">
          {[
            {
              title: 'Healthcare',
              desc: 'Clinical intervention evaluation under confounding by indication with clinician-in-the-loop abstention criteria.',
            },
            {
              title: 'Education',
              desc: 'Tutoring and pedagogical intervention uplift accounting for clustering and student equity safeguards.',
            },
            {
              title: 'Finance',
              desc: 'Credit restructuring and policy interventions under model-risk governance and counterfactual recourse standards.',
            },
            {
              title: 'Business',
              desc: 'Retention, pricing, and operational uplift separated from raw churn-risk correlation.',
            },
          ].map((item) => (
            <div
              key={item.title}
              style={{
                padding: '0.9rem',
                borderRadius: 'var(--radius-md)',
                background: 'var(--bg-elevated)',
                border: '1px solid var(--border-subtle)',
              }}
            >
              <div style={{ display: 'flex', alignItems: 'center', gap: '0.4rem', fontWeight: 700, color: 'var(--brand-burgundy)', marginBottom: '0.35rem' }}>
                <Layers size={14} /> {item.title}
              </div>
              <p className="cif-muted" style={{ margin: 0, fontSize: '0.82rem' }}>
                {item.desc}
              </p>
            </div>
          ))}
        </div>
      </div>
    </div>
  );
}
