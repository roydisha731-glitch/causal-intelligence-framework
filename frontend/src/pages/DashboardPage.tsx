import { Activity, Database, FlaskConical, GitBranch, Layers, ShieldAlert } from 'lucide-react';
import { StatusBadge } from '../components/StatusBadge';
import type {
  ContractSchemasSummary,
  DatasetMetadata,
  DomainAdapterSummary,
  DomainType,
  ExperimentRecord,
  HealthResponse,
  PipelineStageDescriptor,
} from '../types/cif';

export type NavPageId =
  | 'dashboard'
  | 'overview'
  | 'datasets'
  | 'domains'
  | 'pipeline'
  | 'experiments'
  | 'status';

interface DashboardPageProps {
  health: HealthResponse | null;
  stages: PipelineStageDescriptor[];
  domains: DomainAdapterSummary[];
  datasets: DatasetMetadata[];
  experiments: ExperimentRecord[];
  schemas: ContractSchemasSummary | null;
  selectedDomain: DomainType;
  onNavigate: (page: NavPageId) => void;
}

export function DashboardPage({
  health,
  stages,
  domains,
  datasets,
  experiments,
  schemas,
  selectedDomain,
  onNavigate,
}: DashboardPageProps) {
  const activeDomain = domains.find((d) => d.domain_type === selectedDomain);

  return (
    <>
      <div className="cif-page-header">
        <div>
          <h2>Research Workbench Dashboard</h2>
          <p>
            <strong>Beyond Predictive Analytics:</strong> A Causal Intelligence Framework for Reliable
            and Explainable AI-Driven Decision Science. Phase 1 establishes typed data contracts,
            decoupled domain adapters, and the 15-stage modular architecture.
          </p>
        </div>
        <StatusBadge status={health ? 'online' : 'offline'} />
      </div>

      <div className="cif-banner cif-banner-warning">
        <ShieldAlert size={20} style={{ color: '#fbbf24', flexShrink: 0, marginTop: '2px' }} />
        <div>
          <strong>Phase 1 Scientific Integrity Notice:</strong> Core causal discovery, identification,
          estimation, counterfactual, and decision algorithms are intentionally registered as{' '}
          <span className="cif-mono">interface_only</span> placeholders. No empirical results, accuracy
          scores, or causal effect estimates are fabricated or displayed.
        </div>
      </div>

      <div className="cif-grid cif-grid-4">
        <div
          className="cif-card cif-card-interactive"
          onClick={() => onNavigate('pipeline')}
          role="button"
          tabIndex={0}
          onKeyDown={(e) => e.key === 'Enter' && onNavigate('pipeline')}
        >
          <div className="cif-kpi-label">Canonical Pipeline Stages</div>
          <div className="cif-kpi-value">{stages.length} / 15</div>
          <div className="cif-kpi-sub">
            {health?.algorithms_implemented_count ?? 0} algorithms implemented (Phase 1)
          </div>
        </div>

        <div
          className="cif-card cif-card-interactive"
          onClick={() => onNavigate('domains')}
          role="button"
          tabIndex={0}
          onKeyDown={(e) => e.key === 'Enter' && onNavigate('domains')}
        >
          <div className="cif-kpi-label">Registered Domain Adapters</div>
          <div className="cif-kpi-value">{domains.length}</div>
          <div className="cif-kpi-sub">
            Active lens: <span className="cif-mono">{selectedDomain}</span>
          </div>
        </div>

        <div
          className="cif-card cif-card-interactive"
          onClick={() => onNavigate('datasets')}
          role="button"
          tabIndex={0}
          onKeyDown={(e) => e.key === 'Enter' && onNavigate('datasets')}
        >
          <div className="cif-kpi-label">Registered Dataset Schemas</div>
          <div className="cif-kpi-value">{datasets.length}</div>
          <div className="cif-kpi-sub">
            {schemas ? `${schemas.count} core Pydantic contracts active` : 'Validated via /api/v1'}
          </div>
        </div>

        <div
          className="cif-card cif-card-interactive"
          onClick={() => onNavigate('experiments')}
          role="button"
          tabIndex={0}
          onKeyDown={(e) => e.key === 'Enter' && onNavigate('experiments')}
        >
          <div className="cif-kpi-label">Experiment Configurations</div>
          <div className="cif-kpi-value">{experiments.length}</div>
          <div className="cif-kpi-sub">0 executed runs (Phase 2+ execution)</div>
        </div>
      </div>

      <div className="cif-grid cif-grid-2">
        <div className="cif-card">
          <h3>Architectural Guardrails Enforced in Phase 1</h3>
          <ul className="cif-list">
            <li>
              <strong>Association ≠ Causation:</strong> <span className="cif-mono">PredictionResult</span>{' '}
              schemas are strictly locked to <span className="cif-mono">associational_only</span> with{' '}
              <span className="cif-mono">causal_interpretation_allowed = false</span>.
            </li>
            <li>
              <strong>No Silent Data Replacement:</strong> All dataset and estimation contracts require an
              explicit <span className="cif-mono">MissingDataPolicy</span> (silent imputation is excluded).
            </li>
            <li>
              <strong>Mandatory Abstention Pathway:</strong> <span className="cif-mono">DecisionRecommendation</span>{' '}
              validation rejects action recommendations whenever <span className="cif-mono">evidence_sufficient</span>{' '}
              is false, routing to Stage 13 (Abstain / Request More Evidence).
            </li>
            <li>
              <strong>Closed-Loop Monitoring:</strong> Stage 15 (Human Feedback &amp; Monitoring) connects
              directly back to Stage 2 (Data Quality &amp; Preprocessing).
            </li>
          </ul>
        </div>

        <div className="cif-card">
          <h3>Active Domain Context: {activeDomain?.display_name ?? selectedDomain}</h3>
          {activeDomain ? (
            <>
              <p style={{ color: 'var(--text-secondary)', fontSize: '0.88rem', lineHeight: 1.5 }}>
                {activeDomain.description}
              </p>
              <div style={{ display: 'flex', gap: '0.5rem', flexWrap: 'wrap', marginTop: '0.75rem' }}>
                <span className="cif-badge cif-badge-blue">
                  Stakes: {activeDomain.decision_stakes}
                </span>
                <span className="cif-badge cif-badge-amber">
                  {activeDomain.default_assumptions.length} Default Assumptions
                </span>
                <span className="cif-badge cif-badge-rose">
                  {activeDomain.prohibited_interventions.length} Prohibited Interventions
                </span>
              </div>
              <div style={{ marginTop: '1rem' }}>
                <button
                  type="button"
                  className="cif-btn cif-btn-secondary"
                  onClick={() => onNavigate('domains')}
                >
                  <Layers size={15} /> Switch or Inspect Domain Adapters
                </button>
              </div>
            </>
          ) : (
            <p style={{ color: 'var(--text-muted)', fontSize: '0.88rem' }}>
              Connect to the backend API to inspect live domain adapter governance profiles.
            </p>
          )}
        </div>
      </div>

      <div className="cif-card">
        <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: '0.75rem' }}>
          <h3 style={{ margin: 0 }}>CIF 15-Stage Pipeline Readiness Matrix</h3>
          <button
            type="button"
            className="cif-btn cif-btn-secondary"
            onClick={() => onNavigate('pipeline')}
          >
            <GitBranch size={15} /> Open Interactive Architecture Graph
          </button>
        </div>
        <div className="cif-table-wrap">
          <table className="cif-table">
            <thead>
              <tr>
                <th>Stage</th>
                <th>Pipeline Component</th>
                <th>Backend Module</th>
                <th>Status</th>
                <th>Planned Phase</th>
              </tr>
            </thead>
            <tbody>
              {stages.map((stage) => (
                <tr key={stage.stage_id}>
                  <td className="cif-mono">#{String(stage.stage_number).padStart(2, '0')}</td>
                  <td style={{ color: 'var(--text-primary)', fontWeight: 500 }}>{stage.name}</td>
                  <td className="cif-mono">cif.{stage.backend_module}</td>
                  <td>
                    <StatusBadge status={stage.status} />
                  </td>
                  <td className="cif-mono">{stage.planned_phase}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>

      <div className="cif-grid cif-grid-3">
        <div className="cif-card">
          <h3 style={{ display: 'flex', alignItems: 'center', gap: '0.45rem' }}>
            <Database size={16} color="#38bdf8" /> Dataset Schemas
          </h3>
          <p style={{ color: 'var(--text-secondary)', fontSize: '0.85rem' }}>
            Validate and register typed dataset metadata contracts without fabricating raw records.
          </p>
          <button type="button" className="cif-btn cif-btn-secondary" onClick={() => onNavigate('datasets')}>
            Manage Dataset Contracts
          </button>
        </div>
        <div className="cif-card">
          <h3 style={{ display: 'flex', alignItems: 'center', gap: '0.45rem' }}>
            <FlaskConical size={16} color="#38bdf8" /> Experiment Registry
          </h3>
          <p style={{ color: 'var(--text-secondary)', fontSize: '0.85rem' }}>
            Register reproducible seeds, hypotheses, and YAML configurations for Phase 2+ execution.
          </p>
          <button type="button" className="cif-btn cif-btn-secondary" onClick={() => onNavigate('experiments')}>
            Open Experiment Registry
          </button>
        </div>
        <div className="cif-card">
          <h3 style={{ display: 'flex', alignItems: 'center', gap: '0.45rem' }}>
            <Activity size={16} color="#38bdf8" /> System Diagnostics
          </h3>
          <p style={{ color: 'var(--text-secondary)', fontSize: '0.85rem' }}>
            Inspect API health, OpenAPI specs, and test HTTP 501 placeholder guardrails live.
          </p>
          <button type="button" className="cif-btn cif-btn-secondary" onClick={() => onNavigate('status')}>
            Inspect System Status
          </button>
        </div>
      </div>
    </>
  );
}
