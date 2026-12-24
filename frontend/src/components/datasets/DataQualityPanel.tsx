import { useState } from 'react';
import { AlertTriangle, BarChart3, ShieldCheck } from 'lucide-react';
import type { DataQualityReport, FeatureQualityProfile } from '../../types/cif';

interface DataQualityPanelProps {
  report: DataQualityReport | null;
  loading: boolean;
  error: string | null;
}

function fmtNum(val: number | null | undefined): string {
  if (val === null || val === undefined) return '—';
  return Number.isInteger(val) ? String(val) : val.toFixed(4);
}

export function DataQualityPanel({ report, loading, error }: DataQualityPanelProps) {
  const [selectedFeatureName, setSelectedFeatureName] = useState<string | null>(null);

  if (loading) {
    return (
      <div className="cif-card">
        <p style={{ color: 'var(--text-secondary)', margin: 0 }}>Running read-only data quality audit...</p>
      </div>
    );
  }

  if (error) {
    return (
      <div className="cif-banner cif-banner-warning">
        <span>{error}</span>
      </div>
    );
  }

  if (!report) {
    return (
      <div className="cif-card">
        <p style={{ color: 'var(--text-muted)', margin: 0 }}>
          Upload or select a tabular dataset to inspect its Data Quality Report and Feature Profiling Panel.
        </p>
      </div>
    );
  }

  const activeFeature: FeatureQualityProfile | null =
    report.feature_profiles.find((f) => f.name === selectedFeatureName) ??
    report.feature_profiles[0] ??
    null;

  const invalidColCount = Object.keys(report.invalid_type_columns).length;

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: '1.15rem' }}>
      <div className="cif-grid cif-grid-4">
        <div className="cif-card">
          <div className="cif-kpi-label">Rows × Columns</div>
          <div className="cif-kpi-value">
            {report.row_count} × {report.column_count}
          </div>
          <div className="cif-kpi-sub">
            <span className="cif-badge cif-badge-emerald">
              <ShieldCheck size={12} /> Raw Data Unmodified
            </span>
          </div>
        </div>

        <div className="cif-card">
          <div className="cif-kpi-label">Missing Cells</div>
          <div className="cif-kpi-value">{report.total_missing_cells}</div>
          <div className="cif-kpi-sub">
            {(report.overall_missing_rate * 100).toFixed(2)}% overall missing rate
          </div>
        </div>

        <div className="cif-card">
          <div className="cif-kpi-label">Exact Duplicate Rows</div>
          <div className="cif-kpi-value">{report.duplicate_row_count}</div>
          <div className="cif-kpi-sub">
            {(report.duplicate_row_rate * 100).toFixed(2)}% of observed rows
          </div>
        </div>

        <div className="cif-card">
          <div className="cif-kpi-label">Structural Anomalies</div>
          <div className="cif-kpi-value">
            {report.constant_columns.length + invalidColCount}
          </div>
          <div className="cif-kpi-sub">
            {report.constant_columns.length} constant · {invalidColCount} mixed/invalid type
          </div>
        </div>
      </div>

      {report.quality_warnings.length > 0 && (
        <div className="cif-banner cif-banner-warning">
          <AlertTriangle size={18} style={{ color: 'var(--amber-accent)', flexShrink: 0, marginTop: 2 }} />
          <div>
            <strong>Data Quality Findings ({report.quality_warnings.length})</strong>
            <ul className="cif-list">
              {report.quality_warnings.map((w) => (
                <li key={w}>{w}</li>
              ))}
            </ul>
          </div>
        </div>
      )}

      <div className="cif-datasets-layout">
        <div className="cif-card">
          <h3 style={{ display: 'flex', alignItems: 'center', gap: '0.5rem' }}>
            <BarChart3 size={17} color="var(--brand-burgundy)" /> Column Quality Matrix
          </h3>
          <p style={{ color: 'var(--text-muted)', fontSize: '0.82rem', marginTop: 0 }}>
            Click any feature row to inspect detailed numeric or categorical profiling statistics.
          </p>
          <div className="cif-table-wrap">
            <table className="cif-table">
              <thead>
                <tr>
                  <th>Feature</th>
                  <th>Type</th>
                  <th>Role</th>
                  <th>Missing</th>
                  <th>Unique</th>
                  <th>Flags</th>
                </tr>
              </thead>
              <tbody>
                {report.feature_profiles.map((fp) => {
                  const isSelected = activeFeature?.name === fp.name;
                  return (
                    <tr
                      key={fp.name}
                      onClick={() => setSelectedFeatureName(fp.name)}
                      style={{
                        cursor: 'pointer',
                        background: isSelected ? 'rgba(59, 130, 246, 0.14)' : undefined,
                      }}
                    >
                      <td className="cif-mono" style={{ color: 'var(--text-primary)', fontWeight: 600 }}>
                        {fp.name}
                      </td>
                      <td className="cif-mono">{fp.detected_data_type}</td>
                      <td className="cif-mono">{fp.role}</td>
                      <td className="cif-mono">
                        {fp.missing_count} ({(fp.missing_rate * 100).toFixed(1)}%)
                      </td>
                      <td className="cif-mono">{fp.unique_count}</td>
                      <td>
                        <div style={{ display: 'flex', gap: '0.3rem', flexWrap: 'wrap' }}>
                          {fp.is_constant && <span className="cif-badge cif-badge-amber">constant</span>}
                          {fp.invalid_type_count > 0 && (
                            <span className="cif-badge cif-badge-rose">
                              {fp.invalid_type_count} invalid
                            </span>
                          )}
                          {!fp.is_constant && fp.invalid_type_count === 0 && fp.missing_count === 0 && (
                            <span className="cif-badge cif-badge-emerald">clean</span>
                          )}
                        </div>
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        </div>

        <div className="cif-card">
          <h3>Feature Profiling Panel</h3>
          {activeFeature ? (
            <div style={{ display: 'flex', flexDirection: 'column', gap: '0.9rem' }}>
              <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', flexWrap: 'wrap', gap: '0.5rem' }}>
                <div>
                  <div className="cif-mono" style={{ fontSize: '1rem', fontWeight: 700, color: 'var(--brand-burgundy)' }}>
                    {activeFeature.name}
                  </div>
                  <div className="cif-mono" style={{ fontSize: '0.76rem', color: 'var(--text-muted)' }}>
                    type={activeFeature.detected_data_type} | role={activeFeature.role} | non-null=
                    {activeFeature.non_null_count}
                  </div>
                </div>
                <span className="cif-badge cif-badge-blue">
                  {activeFeature.unique_count} unique
                </span>
              </div>

              {activeFeature.invalid_type_count > 0 && (
                <div className="cif-banner cif-banner-error">
                  <div>
                    <strong>Invalid/Mixed Values Detected ({activeFeature.invalid_type_count})</strong>
                    <div className="cif-mono" style={{ fontSize: '0.78rem', marginTop: '0.25rem' }}>
                      Examples: {activeFeature.invalid_examples.join(', ')}
                    </div>
                  </div>
                </div>
              )}

              {activeFeature.numeric_stats && (
                <div className="cif-form-section">
                  <h4 className="cif-form-section-title">Numerical Distribution Statistics</h4>
                  <div className="cif-form-row-2">
                    <div className="cif-mono">Mean: {fmtNum(activeFeature.numeric_stats.mean)}</div>
                    <div className="cif-mono">Std Dev: {fmtNum(activeFeature.numeric_stats.std)}</div>
                    <div className="cif-mono">Min: {fmtNum(activeFeature.numeric_stats.min)}</div>
                    <div className="cif-mono">Q25: {fmtNum(activeFeature.numeric_stats.q25)}</div>
                    <div className="cif-mono">Median: {fmtNum(activeFeature.numeric_stats.median)}</div>
                    <div className="cif-mono">Q75: {fmtNum(activeFeature.numeric_stats.q75)}</div>
                    <div className="cif-mono">Max: {fmtNum(activeFeature.numeric_stats.max)}</div>
                    <div className="cif-mono">
                      Zeros / Neg: {activeFeature.numeric_stats.zero_count} /{' '}
                      {activeFeature.numeric_stats.negative_count}
                    </div>
                  </div>
                </div>
              )}

              {activeFeature.categorical_stats && (
                <div className="cif-form-section">
                  <h4 className="cif-form-section-title">
                    Categorical Frequencies (Top {activeFeature.categorical_stats.top_values.length})
                  </h4>
                  <div style={{ display: 'flex', flexDirection: 'column', gap: '0.55rem' }}>
                    {activeFeature.categorical_stats.top_values.map((entry) => (
                      <div key={entry.value}>
                        <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: '0.8rem' }}>
                          <span className="cif-mono" style={{ color: 'var(--text-primary)' }}>
                            {entry.value}
                          </span>
                          <span className="cif-mono" style={{ color: 'var(--text-muted)' }}>
                            {entry.count} ({(entry.share * 100).toFixed(1)}%)
                          </span>
                        </div>
                        <div className="cif-bar-track">
                          <div
                            className="cif-bar-fill"
                            style={{ width: `${Math.min(100, entry.share * 100)}%` }}
                          />
                        </div>
                      </div>
                    ))}
                  </div>
                </div>
              )}
            </div>
          ) : (
            <p style={{ color: 'var(--text-muted)' }}>No feature profile available.</p>
          )}
        </div>
      </div>
    </div>
  );
}
