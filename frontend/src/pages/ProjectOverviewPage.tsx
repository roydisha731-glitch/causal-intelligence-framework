import { BookOpen, Compass, GitMerge, ShieldCheck } from 'lucide-react';

export function ProjectOverviewPage() {
  return (
    <>
      <div className="cif-page-header">
        <div>
          <h2>Project Overview</h2>
          <p>
            Research program specification, epistemological foundations, and multi-domain validation
            architecture for the Causal Intelligence Framework (CIF).
          </p>
        </div>
        <span className="cif-badge cif-badge-blue">Phase 1 Foundation</span>
      </div>

      <div className="cif-card">
        <div className="cif-kpi-label">Research Title</div>
        <h3 style={{ fontSize: '1.22rem', marginTop: '0.4rem', color: '#ffffff' }}>
          Beyond Predictive Analytics: A Causal Intelligence Framework for Reliable and Explainable
          AI-Driven Decision Science
        </h3>
        <p style={{ color: 'var(--text-secondary)', lineHeight: 1.65, fontSize: '0.92rem' }}>
          Conventional machine learning systems excel at estimating conditional associations{' '}
          <span className="cif-mono">P(Y | X)</span>, yet real-world interventions in healthcare,
          education, finance, and business operations depend on interventional and counterfactual
          quantities such as <span className="cif-mono">P(Y | do(T = t), X)</span>. Acting directly on
          correlational predictions invites confounding bias, spurious feature reliance, and silent
          failure under distribution shift. CIF bridges this gap through a modular, evidence-gated
          decision science architecture that separates predictive context from formally identified
          causal effects and abstains whenever evidence is insufficient.
        </p>
      </div>

      <div className="cif-grid cif-grid-2">
        <div className="cif-card">
          <h3 style={{ display: 'flex', alignItems: 'center', gap: '0.5rem' }}>
            <GitMerge size={18} color="#38bdf8" /> Parallel Branches &amp; Integration
          </h3>
          <ul className="cif-list">
            <li>
              <strong>Input &amp; Quality Backbone (Stages 1–2):</strong> Multi-source ingestion and
              explicit missing-data auditing feed both analytical branches identically.
            </li>
            <li>
              <strong>Associational Branch (Stage 3):</strong> Predictive Intelligence Engine generates
              calibrated risk context, permanently marked non-causal.
            </li>
            <li>
              <strong>Causal Branch (Stages 4–8):</strong> Causal discovery + expert priors assemble an
              auditable Structural Causal Model (SCM), followed by formal identification, effect
              estimation, and counterfactual simulation.
            </li>
            <li>
              <strong>Integration &amp; Gating (Stages 9–14):</strong> Explainability, reliability/uncertainty,
              and robustness checks converge in the Decision Intelligence Engine, routing safely between{' '}
              <em>Abstain / Request More Evidence</em> (Stage 13) and{' '}
              <em>Explainable Decision Recommendations</em> (Stage 14).
            </li>
            <li>
              <strong>Closed-Loop Governance (Stage 15 → Stage 2):</strong> Human feedback, drift signals,
              and post-decision outcomes continuously inform preprocessing and quality checks.
            </li>
          </ul>
        </div>

        <div className="cif-card">
          <h3 style={{ display: 'flex', alignItems: 'center', gap: '0.5rem' }}>
            <ShieldCheck size={18} color="#38bdf8" /> Scientific Design Principles
          </h3>
          <ul className="cif-list">
            <li>
              <strong>Domain-Agnostic Core:</strong> All 12 analytical packages operate solely on typed
              domain-neutral contracts; domain governance lives in pluggable adapters.
            </li>
            <li>
              <strong>Explicit Assumptions &amp; Provenance:</strong> Unobserved confounders, positivity
              bounds, and SUTVA conditions are structured first-class artifacts.
            </li>
            <li>
              <strong>Zero Silent Imputation:</strong> Missingness is preserved and surfaced rather than
              masked by unlogged default replacements.
            </li>
            <li>
              <strong>Honest Epistemic Abstention:</strong> Refusing to act when identification or
              refutation fails is treated as a primary safety outcome, not an error.
            </li>
            <li>
              <strong>Reproducibility First:</strong> Versioned YAML configurations, explicit random
              seeds, and OpenAPI-verified contracts govern every phase.
            </li>
          </ul>
        </div>
      </div>

      <div className="cif-grid cif-grid-2">
        <div className="cif-card">
          <h3 style={{ display: 'flex', alignItems: 'center', gap: '0.5rem' }}>
            <Compass size={18} color="#38bdf8" /> Planned Multi-Domain Validation
          </h3>
          <ul className="cif-list">
            <li>
              <strong>Healthcare:</strong> Clinical intervention evaluation under confounding by indication
              with strict clinician-in-the-loop abstention criteria.
            </li>
            <li>
              <strong>Education:</strong> Tutoring and pedagogical intervention uplift accounting for
              classroom clustering and student equity.
            </li>
            <li>
              <strong>Finance:</strong> Credit restructuring and policy interventions under SR 11-7 model
              risk governance and counterfactual recourse standards.
            </li>
            <li>
              <strong>Business:</strong> Retention, pricing, and operational uplift separated from raw
              churn-risk correlation.
            </li>
          </ul>
        </div>

        <div className="cif-card">
          <h3 style={{ display: 'flex', alignItems: 'center', gap: '0.5rem' }}>
            <BookOpen size={18} color="#38bdf8" /> Phased Engineering Roadmap
          </h3>
          <ul className="cif-list">
            <li>
              <strong>Phase 1 (Current):</strong> Monorepo foundation, Pydantic v2 contracts, 12 module
              interfaces, 4 domain adapters, React workbench, and baseline test suites.
            </li>
            <li>
              <strong>Phase 2:</strong> Data ingestion, explicit missing-data auditing, and associational
              predictive engine baselines.
            </li>
            <li>
              <strong>Phase 3:</strong> Causal discovery + expert SCM builder, formal identification
              (backdoor/front-door/IV), and doubly robust estimation.
            </li>
            <li>
              <strong>Phase 4:</strong> Counterfactual simulation, multi-level explainability, uncertainty
              quantification, refutation checks, and abstention-gated decision engine.
            </li>
            <li>
              <strong>Phase 5:</strong> Closed-loop human monitoring (Stage 15 → Stage 2) and empirical
              multi-domain benchmark validation.
            </li>
          </ul>
        </div>
      </div>
    </>
  );
}
