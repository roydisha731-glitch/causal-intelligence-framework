import { useState } from 'react';
import { CheckCircle2, Database, AlertTriangle } from 'lucide-react';
import { cifApi, CIFApiError } from '../services/api';
import type {
  DatasetMetadata,
  DatasetValidationResponse,
  DomainType,
  MissingDataPolicy,
} from '../types/cif';

interface DatasetsPageProps {
  datasets: DatasetMetadata[];
  selectedDomain: DomainType;
  onDatasetRegistered: () => Promise<void>;
}

export function DatasetsPage({
  datasets,
  selectedDomain,
  onDatasetRegistered,
}: DatasetsPageProps) {
  const [datasetId, setDatasetId] = useState('ds-schema-001');
  const [name, setName] = useState('');
  const [sourceUri, setSourceUri] = useState('data/raw/dataset_manifest.parquet');
  const [domain, setDomain] = useState<DomainType>(selectedDomain);
  const [missingPolicy, setMissingPolicy] = useState<MissingDataPolicy>('flag_and_preserve');
  const [treatmentCol, setTreatmentCol] = useState('intervention_flag');
  const [outcomeCol, setOutcomeCol] = useState('primary_outcome');
  const [confounderCol, setConfounderCol] = useState('baseline_covariate');
  const [submitting, setSubmitting] = useState(false);
  const [result, setResult] = useState<DatasetValidationResponse | null>(null);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);

  const handleSubmit = async (e: React.FormEvent, register: boolean) => {
    e.preventDefault();
    setSubmitting(true);
    setErrorMsg(null);
    setResult(null);

    const payload: DatasetMetadata = {
      dataset_id: datasetId.trim(),
      name: name.trim() || `${domain} dataset schema declaration`,
      version: '1.0.0',
      description: 'Phase 1 metadata contract declaration (no fabricated data rows).',
      domain: {
        domain_type: domain,
        adapter_id: `cif.domain_adapters.${domain}`,
        decision_stakes: domain === 'healthcare' ? 'critical' : 'high',
      },
      source_uri: sourceUri.trim(),
      features: [
        {
          name: treatmentCol.trim(),
          data_type: 'binary',
          role: 'treatment',
          missing_rate: 0.0,
        },
        {
          name: outcomeCol.trim(),
          data_type: 'continuous',
          role: 'outcome',
          missing_rate: 0.0,
        },
        {
          name: confounderCol.trim(),
          data_type: 'continuous',
          role: 'confounder',
          missing_rate: 0.0,
        },
      ],
      missing_data_policy: missingPolicy,
      provenance: {
        source_id: 'cif-research-workbench',
        audit_notes: ['Validated through Phase 1 DatasetMetadata contract form.'],
      },
    };

    try {
      const response = await cifApi.validateDataset(payload, register);
      setResult(response);
      if (response.registered) {
        await onDatasetRegistered();
      }
    } catch (err) {
      if (err instanceof CIFApiError) {
        setErrorMsg(`${err.errorCode}: ${err.message}`);
      } else {
        setErrorMsg('Unable to reach backend /api/v1/datasets/validate endpoint.');
      }
    } finally {
      setSubmitting(false);
    }
  };

  return (
    <>
      <div className="cif-page-header">
        <div>
          <h2>Dataset Management</h2>
          <p>
            Declare, validate, and register typed <span className="cif-mono">DatasetMetadata</span>{' '}
            contracts against core Pydantic schemas and domain-specific prohibited-intervention rules.
          </p>
        </div>
        <span className="cif-badge cif-badge-blue">Stage 1 &amp; 2 Data Contract Layer</span>
      </div>

      <div className="cif-datasets-layout">
        <div className="cif-card">
          <h3>Validate &amp; Register Dataset Schema</h3>
          <p style={{ color: 'var(--text-secondary)', fontSize: '0.86rem', margin: '0 0 1.1rem', lineHeight: 1.5 }}>
            Phase 1 validates schema metadata without ingesting raw rows or silently imputing values.
          </p>

          <form className="cif-form" onSubmit={(e) => handleSubmit(e, true)}>
            <div className="cif-form-row-2">
              <div className="cif-field">
                <label htmlFor="ds-id">Dataset ID</label>
                <input
                  id="ds-id"
                  className="cif-input cif-mono"
                  placeholder="e.g., ds-schema-001"
                  value={datasetId}
                  onChange={(e) => setDatasetId(e.target.value)}
                  required
                />
              </div>
              <div className="cif-field">
                <label htmlFor="ds-domain">Domain Adapter</label>
                <select
                  id="ds-domain"
                  className="cif-select"
                  value={domain}
                  onChange={(e) => setDomain(e.target.value as DomainType)}
                >
                  <option value="healthcare">Healthcare</option>
                  <option value="education">Education</option>
                  <option value="finance">Finance</option>
                  <option value="business">Business</option>
                </select>
              </div>
            </div>

            <div className="cif-field">
              <label htmlFor="ds-name">Dataset Name</label>
              <input
                id="ds-name"
                className="cif-input"
                placeholder="e.g., Clinical Intervention Cohort Schema"
                value={name}
                onChange={(e) => setName(e.target.value)}
                required
              />
            </div>

            <div className="cif-form-row-2">
              <div className="cif-field">
                <label htmlFor="ds-uri">Immutable Source URI</label>
                <input
                  id="ds-uri"
                  className="cif-input cif-mono"
                  placeholder="e.g., data/raw/dataset_manifest.parquet"
                  value={sourceUri}
                  onChange={(e) => setSourceUri(e.target.value)}
                  required
                />
              </div>

              <div className="cif-field">
                <label htmlFor="ds-policy">Missing Data Policy</label>
                <select
                  id="ds-policy"
                  className="cif-select cif-mono"
                  value={missingPolicy}
                  onChange={(e) => setMissingPolicy(e.target.value as MissingDataPolicy)}
                  aria-describedby="ds-policy-hint"
                >
                  <option value="flag_and_preserve">flag_and_preserve</option>
                  <option value="fail_on_missing">fail_on_missing</option>
                  <option value="complete_case_explicit">complete_case_explicit</option>
                  <option value="explicit_model_based">explicit_model_based</option>
                </select>
                <span id="ds-policy-hint" className="cif-form-section-subtitle">
                  Silent imputation is disallowed by CIF contracts.
                </span>
              </div>
            </div>

            <div className="cif-form-section" role="group" aria-labelledby="causal-roles-heading">
              <div className="cif-form-section-header">
                <h4 id="causal-roles-heading" className="cif-form-section-title">
                  Causal Variable Declarations
                </h4>
                <p className="cif-form-section-subtitle">
                  Explicit structural roles validated against domain constraints
                </p>
              </div>

              <div className="cif-causal-features-grid">
                <div className="cif-field">
                  <div className="cif-field-label-row">
                    <label htmlFor="ds-treatment">Treatment Feature</label>
                    <span className="cif-field-role">treatment</span>
                  </div>
                  <input
                    id="ds-treatment"
                    className="cif-input cif-mono"
                    placeholder="e.g., intervention_flag"
                    value={treatmentCol}
                    onChange={(e) => setTreatmentCol(e.target.value)}
                    required
                  />
                </div>

                <div className="cif-field">
                  <div className="cif-field-label-row">
                    <label htmlFor="ds-outcome">Outcome Feature</label>
                    <span className="cif-field-role">outcome</span>
                  </div>
                  <input
                    id="ds-outcome"
                    className="cif-input cif-mono"
                    placeholder="e.g., primary_outcome"
                    value={outcomeCol}
                    onChange={(e) => setOutcomeCol(e.target.value)}
                    required
                  />
                </div>

                <div className="cif-field">
                  <div className="cif-field-label-row">
                    <label htmlFor="ds-confounder">Confounder Feature</label>
                    <span className="cif-field-role">confounder</span>
                  </div>
                  <input
                    id="ds-confounder"
                    className="cif-input cif-mono"
                    placeholder="e.g., baseline_covariate"
                    value={confounderCol}
                    onChange={(e) => setConfounderCol(e.target.value)}
                    required
                  />
                </div>
              </div>
            </div>

            <div className="cif-form-actions">
              <button type="submit" className="cif-btn" disabled={submitting}>
                {submitting ? 'Validating...' : 'Validate & Register Schema'}
              </button>
              <button
                type="button"
                className="cif-btn cif-btn-secondary"
                disabled={submitting}
                onClick={(e) => handleSubmit(e, false)}
              >
                Dry-Run Contract Check
              </button>
            </div>
          </form>

          {errorMsg && (
            <div className="cif-banner cif-banner-error" style={{ marginTop: '1rem' }}>
              <AlertTriangle size={18} style={{ color: '#fb7185', flexShrink: 0 }} />
              <span>{errorMsg}</span>
            </div>
          )}

          {result && (
            <div
              className={`cif-banner ${result.valid ? '' : 'cif-banner-warning'}`}
              style={{ marginTop: '1rem' }}
            >
              <CheckCircle2
                size={18}
                style={{ color: result.valid ? '#34d399' : '#fbbf24', flexShrink: 0 }}
              />
              <div>
                <strong>
                  {result.valid
                    ? result.registered
                      ? 'Schema Validated & Registered'
                      : 'Contract Validation Passed'
                    : 'Domain Adapter Flagged Policy Violations'}
                </strong>
                <div className="cif-mono" style={{ fontSize: '0.78rem', marginTop: '0.25rem' }}>
                  dataset_id={result.dataset_id} | features={result.feature_count} | policy=
                  {result.missing_data_policy}
                </div>
                {result.domain_issues.length > 0 && (
                  <ul className="cif-list">
                    {result.domain_issues.map((issue) => (
                      <li key={issue}>{issue}</li>
                    ))}
                  </ul>
                )}
              </div>
            </div>
          )}
        </div>

        <div className="cif-card">
          <h3 style={{ display: 'flex', alignItems: 'center', gap: '0.5rem' }}>
            <Database size={17} color="#38bdf8" /> Registered Dataset Contracts ({datasets.length})
          </h3>
          {datasets.length === 0 ? (
            <div
              style={{
                border: '1px dashed var(--border-subtle)',
                borderRadius: '10px',
                padding: '1.5rem',
                color: 'var(--text-muted)',
                fontSize: '0.88rem',
                lineHeight: 1.55,
              }}
            >
              No datasets are registered yet. Phase 1 intentionally ships without fabricated datasets.
              Use the contract validator to register a real dataset schema declaration, or try setting
              a prohibited treatment such as <span className="cif-mono">age</span> under{' '}
              <span className="cif-mono">healthcare</span> to test domain adapter safeguards.
            </div>
          ) : (
            <div className="cif-table-wrap">
              <table className="cif-table">
                <thead>
                  <tr>
                    <th>ID</th>
                    <th>Domain</th>
                    <th>Policy</th>
                    <th>Features</th>
                  </tr>
                </thead>
                <tbody>
                  {datasets.map((ds) => (
                    <tr key={ds.dataset_id}>
                      <td className="cif-mono" style={{ color: 'var(--text-primary)' }}>
                        {ds.dataset_id}
                        <div style={{ color: 'var(--text-muted)', fontSize: '0.76rem' }}>{ds.name}</div>
                      </td>
                      <td className="cif-mono">{ds.domain.domain_type}</td>
                      <td className="cif-mono">{ds.missing_data_policy}</td>
                      <td>{ds.features.length}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
        </div>
      </div>
    </>
  );
}
