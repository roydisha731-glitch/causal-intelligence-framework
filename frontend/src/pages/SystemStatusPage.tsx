import { useState } from 'react';
import { ExternalLink, RefreshCw, ShieldAlert } from 'lucide-react';
import { StatusBadge } from '../components/StatusBadge';
import { cifApi, CIFApiError } from '../services/api';
import type { BackendModuleDescriptor, HealthResponse } from '../types/cif';

interface SystemStatusPageProps {
  health: HealthResponse | null;
  modules: BackendModuleDescriptor[];
  apiError: string | null;
  onRefresh: () => Promise<void>;
}

export function SystemStatusPage({
  health,
  modules,
  apiError,
  onRefresh,
}: SystemStatusPageProps) {
  const [refreshing, setRefreshing] = useState(false);
  const [probeMessage, setProbeMessage] = useState<string | null>(null);
  const apiBase = cifApi.getBaseUrl();

  const handleRefresh = async () => {
    setRefreshing(true);
    try {
      await onRefresh();
    } finally {
      setRefreshing(false);
    }
  };

  const handleProbe501 = async (moduleId: string) => {
    setProbeMessage(null);
    try {
      await cifApi.probeModuleExecution(moduleId);
      setProbeMessage(`Unexpected 200 response from ${moduleId}`);
    } catch (err) {
      if (err instanceof CIFApiError) {
        setProbeMessage(
          `Verified HTTP ${err.status} (${err.errorCode}): ${err.message}`
        );
      } else {
        setProbeMessage('Network error while probing backend placeholder endpoint.');
      }
    }
  };

  return (
    <>
      <div className="cif-page-header">
        <div>
          <h2>System Status &amp; API Diagnostics</h2>
          <p>
            Live health telemetry from the FastAPI backend, OpenAPI specification links, and modular
            backend implementation status across all 12 independent CIF packages.
          </p>
        </div>
        <button type="button" className="cif-btn cif-btn-secondary" onClick={handleRefresh} disabled={refreshing}>
          <RefreshCw size={15} /> {refreshing ? 'Refreshing...' : 'Refresh Telemetry'}
        </button>
      </div>

      {apiError && (
        <div className="cif-banner cif-banner-error">
          <ShieldAlert size={18} style={{ color: '#fb7185', flexShrink: 0 }} />
          <div>
            <strong>Backend Connectivity Notice:</strong> {apiError}
          </div>
        </div>
      )}

      <div className="cif-grid cif-grid-4">
        <div className="cif-card">
          <div className="cif-kpi-label">API Connectivity</div>
          <div style={{ marginTop: '0.6rem' }}>
            <StatusBadge status={health ? 'online' : 'offline'} />
          </div>
          <div className="cif-mono" style={{ fontSize: '0.76rem', color: 'var(--text-muted)', marginTop: '0.55rem' }}>
            {apiBase}
          </div>
        </div>

        <div className="cif-card">
          <div className="cif-kpi-label">API Version &amp; Build</div>
          <div className="cif-kpi-value" style={{ fontSize: '1.35rem' }}>
            {health ? `${health.api_version} / ${health.version}` : 'Unavailable'}
          </div>
          <div className="cif-kpi-sub">Environment: {health?.environment ?? 'unknown'}</div>
        </div>

        <div className="cif-card">
          <div className="cif-kpi-label">Backend Modules</div>
          <div className="cif-kpi-value">{health?.backend_modules_registered ?? modules.length}</div>
          <div className="cif-kpi-sub">Independent Python packages</div>
        </div>

        <div className="cif-card">
          <div className="cif-kpi-label">Implemented Algorithms</div>
          <div className="cif-kpi-value">{health?.algorithms_implemented_count ?? 0}</div>
          <div className="cif-kpi-sub">Honest Phase 1 count (placeholders return 501)</div>
        </div>
      </div>

      <div className="cif-card">
        <h3>OpenAPI Documentation &amp; Guardrail Verification</h3>
        <div style={{ display: 'flex', gap: '0.75rem', flexWrap: 'wrap', alignItems: 'center' }}>
          <a
            href={`${apiBase}/docs`}
            target="_blank"
            rel="noreferrer"
            className="cif-btn cif-btn-secondary"
          >
            Swagger UI (/docs) <ExternalLink size={14} />
          </a>
          <a
            href={`${apiBase}/redoc`}
            target="_blank"
            rel="noreferrer"
            className="cif-btn cif-btn-secondary"
          >
            ReDoc (/redoc) <ExternalLink size={14} />
          </a>
          <a
            href={`${apiBase}/openapi.json`}
            target="_blank"
            rel="noreferrer"
            className="cif-btn cif-btn-secondary"
          >
            OpenAPI JSON <ExternalLink size={14} />
          </a>
          <button
            type="button"
            className="cif-btn"
            onClick={() => handleProbe501('causal_estimation')}
          >
            Verify HTTP 501 Non-Fabrication Guard
          </button>
        </div>

        {probeMessage && (
          <div className="cif-banner" style={{ marginTop: '0.9rem' }}>
            <span className="cif-mono">{probeMessage}</span>
          </div>
        )}
      </div>

      <div className="cif-card">
        <h3>Registered Backend Packages ({modules.length})</h3>
        <div className="cif-table-wrap">
          <table className="cif-table">
            <thead>
              <tr>
                <th>Module ID</th>
                <th>Display Name</th>
                <th>Stages Owned</th>
                <th>Status</th>
                <th>Planned Phase</th>
                <th>Diagnostic</th>
              </tr>
            </thead>
            <tbody>
              {modules.map((mod) => (
                <tr key={mod.module_id}>
                  <td className="cif-mono" style={{ color: 'var(--blue-bright)' }}>
                    cif.{mod.module_id}
                  </td>
                  <td style={{ color: 'var(--text-primary)' }}>{mod.display_name}</td>
                  <td className="cif-mono">{mod.stage_numbers.join(', ')}</td>
                  <td>
                    <StatusBadge status={mod.implementation_status} />
                  </td>
                  <td className="cif-mono">{mod.planned_phase}</td>
                  <td>
                    <button
                      type="button"
                      className="cif-btn cif-btn-secondary"
                      style={{ padding: '0.3rem 0.6rem', fontSize: '0.76rem' }}
                      onClick={() => handleProbe501(mod.module_id)}
                    >
                      Probe 501
                    </button>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>
    </>
  );
}
