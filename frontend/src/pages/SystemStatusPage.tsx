import { useState } from 'react';
import { ExternalLink, RefreshCw, ShieldAlert } from 'lucide-react';
import { StatusBadge } from '../components/StatusBadge';
import { cifApi } from '../services/api';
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
  const apiBase = cifApi.getBaseUrl();

  const handleRefresh = async () => {
    setRefreshing(true);
    try {
      await onRefresh();
    } finally {
      setRefreshing(false);
    }
  };

  return (
    <div className="cif-stack">
      <div className="cif-page-header">
        <div>
          <h2>System Diagnostics</h2>
          <p>
            Live health telemetry from the FastAPI service, OpenAPI contract documentation, and
            registered analytical backend packages. Intended for developers and administrators.
          </p>
        </div>
        <button
          type="button"
          className="cif-btn cif-btn-secondary"
          onClick={handleRefresh}
          disabled={refreshing}
        >
          <RefreshCw size={15} /> {refreshing ? 'Refreshing...' : 'Refresh Telemetry'}
        </button>
      </div>

      {apiError && (
        <div className="cif-banner cif-banner-error" style={{ justifyContent: 'space-between', alignItems: 'center', gap: 12 }}>
          <div style={{ display: 'flex', alignItems: 'flex-start', gap: 10 }}>
            <ShieldAlert size={18} style={{ color: 'var(--rose-accent)', flexShrink: 0 }} />
            <div>
              <strong>Backend Connectivity Notice:</strong> {apiError}
            </div>
          </div>
          <button
            type="button"
            className="cif-btn cif-btn-secondary"
            onClick={handleRefresh}
            disabled={refreshing}
          >
            <RefreshCw size={14} /> {refreshing ? 'Retrying...' : 'Retry Connection'}
          </button>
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
          <div className="cif-kpi-label">API Version</div>
          <div className="cif-kpi-value" style={{ fontSize: '1.35rem' }}>
            {health ? `${health.api_version} / ${health.version}` : 'Unavailable'}
          </div>
          <div className="cif-kpi-sub">Environment: {health?.environment ?? 'unknown'}</div>
        </div>

        <div className="cif-card">
          <div className="cif-kpi-label">Analytical Packages</div>
          <div className="cif-kpi-value">{health?.backend_modules_registered ?? modules.length}</div>
          <div className="cif-kpi-sub">Independent backend modules</div>
        </div>

        <div className="cif-card">
          <div className="cif-kpi-label">Registered Methods</div>
          <div className="cif-kpi-value">{health?.algorithms_implemented_count ?? 0}</div>
          <div className="cif-kpi-sub">Active analytical algorithms &amp; gates</div>
        </div>
      </div>

      <div className="cif-card">
        <h3>OpenAPI Specifications</h3>
        <p className="cif-muted" style={{ marginBottom: '0.9rem' }}>
          Inspect typed Pydantic v2 request and response schemas directly through the live FastAPI
          service.
        </p>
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
        </div>
      </div>

      <div className="cif-card">
        <h3>Registered Backend Packages ({modules.length})</h3>
        <div className="cif-table-wrap">
          <table className="cif-table">
            <thead>
              <tr>
                <th>Package</th>
                <th>Capability Name</th>
                <th>Status</th>
              </tr>
            </thead>
            <tbody>
              {modules.map((mod) => (
                <tr key={mod.module_id}>
                  <td className="cif-mono" style={{ color: 'var(--brand-burgundy)', fontWeight: 600 }}>
                    cif.{mod.module_id}
                  </td>
                  <td style={{ color: 'var(--text-primary)' }}>{mod.display_name}</td>
                  <td>
                    <StatusBadge status={mod.implementation_status} />
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>
    </div>
  );
}
