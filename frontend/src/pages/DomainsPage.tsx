import { Building2, GraduationCap, HeartPulse, Landmark, Shield } from 'lucide-react';
import { StatusBadge } from '../components/StatusBadge';
import type { DomainAdapterSummary, DomainType } from '../types/cif';

interface DomainsPageProps {
  domains: DomainAdapterSummary[];
  selectedDomain: DomainType;
  onSelectDomain: (domain: DomainType) => void;
}

const DOMAIN_ICONS: Record<string, typeof HeartPulse> = {
  healthcare: HeartPulse,
  education: GraduationCap,
  finance: Landmark,
  business: Building2,
};

export function DomainsPage({ domains, selectedDomain, onSelectDomain }: DomainsPageProps) {
  const active = domains.find((d) => d.domain_type === selectedDomain) ?? domains[0];

  return (
    <>
      <div className="cif-page-header">
        <div>
          <h2>Multi-Domain Adapter Selection</h2>
          <p>
            CIF decouples domain governance, regulatory requirements, default causal assumptions, and
            prohibited interventions from the core analytical engine via pluggable{' '}
            <span className="cif-mono">DomainAdapter</span> interfaces.
          </p>
        </div>
        <span className="cif-badge cif-badge-blue">Active Domain: {selectedDomain}</span>
      </div>

      <div className="cif-grid cif-grid-4">
        {domains.map((adapter) => {
          const Icon = DOMAIN_ICONS[adapter.domain_type] ?? Shield;
          const isSelected = adapter.domain_type === selectedDomain;
          return (
            <div
              key={adapter.adapter_id}
              className={`cif-card cif-card-interactive ${isSelected ? 'selected' : ''}`}
              onClick={() => onSelectDomain(adapter.domain_type)}
              role="button"
              tabIndex={0}
              onKeyDown={(e) => e.key === 'Enter' && onSelectDomain(adapter.domain_type)}
            >
              <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
                <Icon size={20} color="var(--brand-burgundy)" />
                <StatusBadge status={adapter.implementation_status} />
              </div>
              <h3 style={{ marginTop: '0.85rem' }}>{adapter.display_name}</h3>
              <div className="cif-mono" style={{ color: 'var(--text-muted)', fontSize: '0.76rem' }}>
                {adapter.adapter_id}
              </div>
              <div style={{ marginTop: '0.75rem' }}>
                <span className="cif-badge cif-badge-burgundy">Stakes: {adapter.decision_stakes}</span>
              </div>
            </div>
          );
        })}
      </div>

      {active && (
        <div className="cif-grid cif-grid-2">
          <div className="cif-card">
            <h3>{active.display_name} — Governance &amp; Constraints</h3>
            <p style={{ color: 'var(--text-secondary)', fontSize: '0.9rem', lineHeight: 1.55 }}>
              {active.description}
            </p>

            <div className="cif-kpi-label" style={{ marginTop: '1rem' }}>
              Regulatory &amp; Ethical Context
            </div>
            <ul className="cif-list">
              {active.regulatory_context.map((item) => (
                <li key={item}>{item}</li>
              ))}
            </ul>

            <div className="cif-kpi-label" style={{ marginTop: '1rem' }}>
              Operational Constraints
            </div>
            <ul className="cif-list">
              {active.domain_constraints.map((item) => (
                <li key={item}>{item}</li>
              ))}
            </ul>

            <div className="cif-kpi-label" style={{ marginTop: '1rem' }}>
              Prohibited Interventions (Immutable / Protected Variables)
            </div>
            <div style={{ display: 'flex', gap: '0.45rem', flexWrap: 'wrap', marginTop: '0.5rem' }}>
              {active.prohibited_interventions.map((variable) => (
                <span key={variable} className="cif-badge cif-badge-rose">
                  {variable}
                </span>
              ))}
            </div>
          </div>

          <div className="cif-card">
            <h3>Default Causal Assumptions ({active.default_assumptions.length})</h3>
            <p style={{ color: 'var(--text-secondary)', fontSize: '0.85rem', marginTop: 0 }}>
              Every domain adapter seeds explicit, auditable assumptions into causal discovery and
              identification workflows. Assumptions are never hidden or treated as automatically
              satisfied.
            </p>
            <div style={{ display: 'flex', flexDirection: 'column', gap: '0.8rem', marginTop: '0.75rem' }}>
              {active.default_assumptions.map((assumption) => (
                <div
                  key={assumption.assumption_id}
                  style={{
                    border: '1px solid var(--border-subtle)',
                    borderRadius: '10px',
                    padding: '0.85rem',
                    background: 'var(--bg-elevated)',
                  }}
                >
                  <div style={{ display: 'flex', justifyContent: 'space-between', gap: '0.5rem' }}>
                    <strong style={{ fontSize: '0.9rem' }}>{assumption.name}</strong>
                    <span className="cif-badge cif-badge-amber">{assumption.status}</span>
                  </div>
                  <p style={{ margin: '0.4rem 0 0', fontSize: '0.84rem', color: 'var(--text-secondary)' }}>
                    {assumption.description}
                  </p>
                  <div className="cif-mono" style={{ fontSize: '0.75rem', color: 'var(--text-muted)', marginTop: '0.45rem' }}>
                    id={assumption.assumption_id} | testable={String(assumption.testable)}
                    {assumption.verification_method ? ` | method=${assumption.verification_method}` : ''}
                  </div>
                </div>
              ))}
            </div>
          </div>
        </div>
      )}
    </>
  );
}
