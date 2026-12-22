import { useEffect, useState } from 'react';
import { AlertTriangle, CheckCircle2, Play, Save, SlidersHorizontal } from 'lucide-react';
import { cifApi, CIFApiError } from '../../services/api';
import type {
  DatasetMetadata,
  DuplicateStrategy,
  EncodingStrategy,
  MissingValueStrategy,
  PreprocessingConfig,
  PreprocessingResult,
  ScalingStrategy,
} from '../../types/cif';

interface PreprocessingPanelProps {
  dataset: DatasetMetadata | null;
  processedVersions: PreprocessingResult[];
  onPreprocessComplete: (result: PreprocessingResult) => Promise<void>;
  onPreviewProcessed: (processedId: string) => void;
}

const DEFAULT_CONFIG: PreprocessingConfig = {
  duplicates: { strategy: 'keep_all', subset: null },
  feature_selection: {
    include_columns: null,
    exclude_columns: [],
    drop_constant_columns: false,
    preserve_causal_roles: true,
  },
  missing_values: {
    strategy: 'flag_and_preserve',
    columns: null,
    fill_value: null,
    add_missing_indicators: true,
  },
  scaling: { strategy: 'none', columns: null },
  encoding: { strategy: 'none', columns: null, drop_first: false },
  notes: '',
};

export function PreprocessingPanel({
  dataset,
  processedVersions,
  onPreprocessComplete,
  onPreviewProcessed,
}: PreprocessingPanelProps) {
  const [config, setConfig] = useState<PreprocessingConfig>(DEFAULT_CONFIG);
  const [configHash, setConfigHash] = useState<string | null>(null);
  const [saving, setSaving] = useState(false);
  const [running, setRunning] = useState(false);
  const [statusMessage, setStatusMessage] = useState<string | null>(null);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);
  const [latestResult, setLatestResult] = useState<PreprocessingResult | null>(null);

  useEffect(() => {
    if (!dataset) return;
    let active = true;
    cifApi
      .getPreprocessingConfig(dataset.dataset_id)
      .then((rec) => {
        if (!active) return;
        setConfig(rec.config);
        setConfigHash(rec.config_hash);
      })
      .catch(() => {
        if (!active) return;
        setConfig(DEFAULT_CONFIG);
        setConfigHash(null);
      });
    return () => {
      active = false;
    };
  }, [dataset]);

  if (!dataset) {
    return (
      <div className="cif-card">
        <p style={{ color: 'var(--text-muted)', margin: 0 }}>
          Upload or select a tabular dataset to configure and execute Stage 2 preprocessing.
        </p>
      </div>
    );
  }

  const allColumns = dataset.features.map((f) => f.name);

  const toggleExcludedColumn = (col: string) => {
    setConfig((prev) => {
      const exists = prev.feature_selection.exclude_columns.includes(col);
      return {
        ...prev,
        feature_selection: {
          ...prev.feature_selection,
          exclude_columns: exists
            ? prev.feature_selection.exclude_columns.filter((c) => c !== col)
            : [...prev.feature_selection.exclude_columns, col],
        },
      };
    });
  };

  const handleSaveConfig = async () => {
    setSaving(true);
    setErrorMsg(null);
    setStatusMessage(null);
    try {
      const saved = await cifApi.savePreprocessingConfig(dataset.dataset_id, config);
      setConfigHash(saved.config_hash);
      setStatusMessage(`Configuration saved (SHA-256: ${saved.config_hash.slice(0, 12)}...).`);
    } catch (err) {
      setErrorMsg(
        err instanceof CIFApiError ? `${err.errorCode}: ${err.message}` : 'Failed to save configuration.'
      );
    } finally {
      setSaving(false);
    }
  };

  const handleExecute = async (e: React.FormEvent) => {
    e.preventDefault();
    setRunning(true);
    setErrorMsg(null);
    setStatusMessage(null);
    try {
      const res = await cifApi.executePreprocessing(dataset.dataset_id, config);
      setLatestResult(res);
      setConfigHash(res.config_hash);
      setStatusMessage(
        `Preprocessing completed -> ${res.processed_dataset_id} (raw dataset preserved untouched).`
      );
      await onPreprocessComplete(res);
    } catch (err) {
      setErrorMsg(
        err instanceof CIFApiError
          ? `${err.errorCode}: ${err.message}`
          : 'Preprocessing execution failed.'
      );
    } finally {
      setRunning(false);
    }
  };

  const activeAudit = latestResult ?? processedVersions[processedVersions.length - 1] ?? null;

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: '1.15rem' }}>
      <div className="cif-datasets-layout">
        <div className="cif-card">
          <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', flexWrap: 'wrap', gap: '0.5rem' }}>
            <h3 style={{ margin: 0, display: 'flex', alignItems: 'center', gap: '0.5rem' }}>
              <SlidersHorizontal size={17} color="var(--brand-burgundy)" /> Preprocessing Configuration
            </h3>
            <span className={`cif-badge ${running ? 'cif-badge-amber' : 'cif-badge-emerald'}`}>
              {running ? 'Running Pipeline...' : 'Non-Destructive Engine'}
            </span>
          </div>
          <p style={{ color: 'var(--text-secondary)', fontSize: '0.84rem', margin: '0.45rem 0 1rem' }}>
            Every step operates on a deep copy of <span className="cif-mono">{dataset.dataset_id}</span>{' '}
            and logs exact parameters &amp; row/column/cell deltas.
          </p>

          <form className="cif-form" onSubmit={handleExecute}>
            <div className="cif-form-row-2">
              <div className="cif-field">
                <label htmlFor="pp-duplicates">Duplicate Handling</label>
                <select
                  id="pp-duplicates"
                  className="cif-select cif-mono"
                  value={config.duplicates.strategy}
                  onChange={(e) =>
                    setConfig((prev) => ({
                      ...prev,
                      duplicates: { ...prev.duplicates, strategy: e.target.value as DuplicateStrategy },
                    }))
                  }
                >
                  <option value="keep_all">keep_all</option>
                  <option value="drop_exact_duplicates">drop_exact_duplicates</option>
                </select>
              </div>

              <div className="cif-field">
                <label htmlFor="pp-missing">Missing-Value Strategy</label>
                <select
                  id="pp-missing"
                  className="cif-select cif-mono"
                  value={config.missing_values.strategy}
                  onChange={(e) =>
                    setConfig((prev) => ({
                      ...prev,
                      missing_values: {
                        ...prev.missing_values,
                        strategy: e.target.value as MissingValueStrategy,
                      },
                    }))
                  }
                >
                  <option value="flag_and_preserve">flag_and_preserve (recommended)</option>
                  <option value="preserve_only">preserve_only</option>
                  <option value="drop_rows_with_missing">drop_rows_with_missing</option>
                  <option value="mean_impute_explicit">mean_impute_explicit</option>
                  <option value="median_impute_explicit">median_impute_explicit</option>
                  <option value="mode_impute_explicit">mode_impute_explicit</option>
                  <option value="constant_impute_explicit">constant_impute_explicit</option>
                </select>
              </div>
            </div>

            {config.missing_values.strategy === 'constant_impute_explicit' && (
              <div className="cif-field">
                <label htmlFor="pp-fill-value">Explicit Constant Fill Value</label>
                <input
                  id="pp-fill-value"
                  className="cif-input cif-mono"
                  placeholder="e.g., 0 or unknown"
                  value={config.missing_values.fill_value ?? ''}
                  onChange={(e) =>
                    setConfig((prev) => ({
                      ...prev,
                      missing_values: { ...prev.missing_values, fill_value: e.target.value },
                    }))
                  }
                  required
                />
              </div>
            )}

            <div className="cif-form-row-2">
              <div className="cif-field">
                <label htmlFor="pp-scaling">Numerical Feature Scaling</label>
                <select
                  id="pp-scaling"
                  className="cif-select cif-mono"
                  value={config.scaling.strategy}
                  onChange={(e) =>
                    setConfig((prev) => ({
                      ...prev,
                      scaling: { ...prev.scaling, strategy: e.target.value as ScalingStrategy },
                    }))
                  }
                >
                  <option value="none">none</option>
                  <option value="standard_zscore">standard_zscore</option>
                  <option value="minmax">minmax</option>
                  <option value="robust_iqr">robust_iqr</option>
                </select>
              </div>

              <div className="cif-field">
                <label htmlFor="pp-encoding">Categorical Feature Encoding</label>
                <select
                  id="pp-encoding"
                  className="cif-select cif-mono"
                  value={config.encoding.strategy}
                  onChange={(e) =>
                    setConfig((prev) => ({
                      ...prev,
                      encoding: { ...prev.encoding, strategy: e.target.value as EncodingStrategy },
                    }))
                  }
                >
                  <option value="none">none</option>
                  <option value="one_hot">one_hot</option>
                  <option value="ordinal_explicit">ordinal_explicit</option>
                </select>
              </div>
            </div>

            <div className="cif-form-section">
              <h4 className="cif-form-section-title">Feature Selection &amp; Scientific Guardrails</h4>
              <label className="cif-checkbox-row">
                <input
                  type="checkbox"
                  checked={config.feature_selection.preserve_causal_roles}
                  onChange={(e) =>
                    setConfig((prev) => ({
                      ...prev,
                      feature_selection: {
                        ...prev.feature_selection,
                        preserve_causal_roles: e.target.checked,
                      },
                    }))
                  }
                />
                Protect declared treatment, outcome, and confounder columns from removal
              </label>

              <label className="cif-checkbox-row">
                <input
                  type="checkbox"
                  checked={config.feature_selection.drop_constant_columns}
                  onChange={(e) =>
                    setConfig((prev) => ({
                      ...prev,
                      feature_selection: {
                        ...prev.feature_selection,
                        drop_constant_columns: e.target.checked,
                      },
                    }))
                  }
                />
                Drop constant columns (&le; 1 distinct non-null value)
              </label>

              <label className="cif-checkbox-row">
                <input
                  type="checkbox"
                  checked={config.missing_values.add_missing_indicators}
                  onChange={(e) =>
                    setConfig((prev) => ({
                      ...prev,
                      missing_values: {
                        ...prev.missing_values,
                        add_missing_indicators: e.target.checked,
                      },
                    }))
                  }
                />
                Add explicit <span className="cif-mono">__is_missing</span> indicator columns prior to imputation
              </label>

              <div className="cif-field">
                <label>Exclude Columns (click to toggle)</label>
                <div className="cif-chip-selector">
                  {allColumns.map((col) => {
                    const excluded = config.feature_selection.exclude_columns.includes(col);
                    return (
                      <button
                        key={col}
                        type="button"
                        className={`cif-chip-toggle ${excluded ? 'selected' : ''}`}
                        onClick={() => toggleExcludedColumn(col)}
                      >
                        {excluded ? `× ${col}` : col}
                      </button>
                    );
                  })}
                </div>
              </div>
            </div>

            <div className="cif-field">
              <label htmlFor="pp-notes">Audit Rationale Notes</label>
              <input
                id="pp-notes"
                className="cif-input"
                placeholder="Document scientific justification for this preprocessing configuration..."
                value={config.notes}
                onChange={(e) => setConfig((prev) => ({ ...prev, notes: e.target.value }))}
              />
            </div>

            <div className="cif-form-actions">
              <button type="submit" className="cif-btn" disabled={running}>
                <Play size={15} /> {running ? 'Executing...' : 'Execute Preprocessing'}
              </button>
              <button
                type="button"
                className="cif-btn cif-btn-secondary"
                disabled={saving}
                onClick={handleSaveConfig}
              >
                <Save size={15} /> {saving ? 'Saving...' : 'Save Configuration'}
              </button>
              {configHash && (
                <span className="cif-mono" style={{ color: 'var(--text-muted)', alignSelf: 'center', fontSize: '0.76rem' }}>
                  config_hash={configHash.slice(0, 12)}...
                </span>
              )}
            </div>
          </form>

          {errorMsg && (
            <div className="cif-banner cif-banner-error" style={{ marginTop: '1rem' }}>
              <AlertTriangle size={18} style={{ color: '#fb7185', flexShrink: 0 }} />
              <span>{errorMsg}</span>
            </div>
          )}

          {statusMessage && (
            <div className="cif-banner" style={{ marginTop: '1rem' }}>
              <CheckCircle2 size={18} style={{ color: '#34d399', flexShrink: 0 }} />
              <span>{statusMessage}</span>
            </div>
          )}
        </div>

        <div className="cif-card">
          <h3>Transformation Audit Trail</h3>
          {!activeAudit ? (
            <p style={{ color: 'var(--text-muted)', fontSize: '0.86rem', lineHeight: 1.55 }}>
              No preprocessing runs executed yet for <span className="cif-mono">{dataset.dataset_id}</span>.
              Configure explicit steps on the left and click <strong>Execute Preprocessing</strong> to
              generate a versioned transformed dataset with a complete audit log.
            </p>
          ) : (
            <div style={{ display: 'flex', flexDirection: 'column', gap: '0.85rem' }}>
              <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', flexWrap: 'wrap', gap: '0.5rem' }}>
                <div>
                  <div className="cif-mono" style={{ color: 'var(--blue-bright)', fontWeight: 700 }}>
                    {activeAudit.processed_dataset_id}
                  </div>
                  <div className="cif-mono" style={{ fontSize: '0.76rem', color: 'var(--text-muted)' }}>
                    Rows: {activeAudit.rows_before} → {activeAudit.rows_after} | Cols:{' '}
                    {activeAudit.columns_before} → {activeAudit.columns_after}
                  </div>
                </div>
                <button
                  type="button"
                  className="cif-btn cif-btn-secondary"
                  onClick={() => onPreviewProcessed(activeAudit.processed_dataset_id)}
                >
                  Preview Transformed Output
                </button>
              </div>

              <div style={{ display: 'flex', gap: '0.45rem', flexWrap: 'wrap' }}>
                <span className="cif-badge cif-badge-emerald">Raw Dataset Preserved</span>
                <span className="cif-badge cif-badge-blue">transformed_processed</span>
                {Object.entries(activeAudit.preserved_causal_roles).map(([role, cols]) =>
                  cols.length > 0 ? (
                    <span key={role} className="cif-badge cif-badge-amber">
                      {role}: {cols.join(', ')}
                    </span>
                  ) : null
                )}
              </div>

              <div className="cif-table-wrap">
                <table className="cif-table">
                  <thead>
                    <tr>
                      <th>Step</th>
                      <th>Operation</th>
                      <th>Shape Delta</th>
                      <th>Summary</th>
                    </tr>
                  </thead>
                  <tbody>
                    {activeAudit.steps_audit.map((step) => (
                      <tr key={step.step_name}>
                        <td className="cif-mono" style={{ color: 'var(--text-primary)' }}>
                          {step.step_name}
                        </td>
                        <td className="cif-mono">{step.operation}</td>
                        <td className="cif-mono">
                          {step.rows_before}×{step.columns_before} → {step.rows_after}×
                          {step.columns_after}
                        </td>
                        <td>{step.summary}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>
          )}
        </div>
      </div>
    </div>
  );
}
