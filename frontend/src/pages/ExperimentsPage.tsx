import { useState } from 'react';
import { FlaskConical, AlertTriangle } from 'lucide-react';
import { PlotlyDiagnosticFrame } from '../components/PlotlyDiagnosticFrame';
import { StatusBadge } from '../components/StatusBadge';
import { cifApi, CIFApiError } from '../services/api';
import type { DomainType, ExperimentRecord, MissingDataPolicy, RoleCapabilities } from '../types/cif';

interface ExperimentsPageProps {
  experiments: ExperimentRecord[];
  selectedDomain: DomainType;
  capabilities?: RoleCapabilities;
  onExperimentCreated: () => Promise<void>;
}

export function ExperimentsPage({
  experiments,
  selectedDomain,
  capabilities,
  onExperimentCreated,
}: ExperimentsPageProps) {
  const canRegisterExperiments = capabilities ? capabilities.can_manage_configs : true;
  const [name, setName] = useState('');
  const [domain, setDomain] = useState<DomainType>(selectedDomain);
  const [configPath, setConfigPath] = useState('experiments/configs/experiment_template.yaml');
  const [randomSeed, setRandomSeed] = useState(42);
  const [missingPolicy, setMissingPolicy] = useState<MissingDataPolicy>('flag_and_preserve');
  const [hypothesis, setHypothesis] = useState('');
  const [submitting, setSubmitting] = useState(false);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    setSubmitting(true);
    setErrorMsg(null);
    try {
      await cifApi.registerExperiment({
        name: name.trim(),
        domain,
        config_path: configPath.trim(),
        random_seed: Number(randomSeed),
        missing_data_policy: missingPolicy,
        hypothesis: hypothesis.trim(),
      });
      setName('');
      setHypothesis('');
      await onExperimentCreated();
    } catch (err) {
      if (err instanceof CIFApiError) {
        setErrorMsg(`${err.errorCode}: ${err.message}`);
      } else {
        setErrorMsg('Failed to register experiment configuration with backend API.');
      }
    } finally {
      setSubmitting(false);
    }
  };

  return (
    <>
      <div className="cif-page-header">
        <div>
          <h2>Experiment Management</h2>
          <p>
            Register reproducible study configurations, random seeds, missing-data policies, and
            pre-registered causal hypotheses. Empirical execution and metric reporting activate in
            Phases 2–5.
          </p>
        </div>
        <StatusBadge status="not_executed" />
      </div>

      <div className="cif-grid cif-grid-2">
        <div className="cif-card">
          <h3>Register Reproducible Experiment Configuration</h3>
          {!canRegisterExperiments ? (
            <p className="cif-muted" role="note">
              Registering new experiment configurations requires <strong>Admin</strong> permissions. Published
              experiments remain available for read-only inspection below.
            </p>
          ) : (
            <form className="cif-form" onSubmit={handleSubmit}>
            <div className="cif-field">
              <label htmlFor="exp-name">Experiment Title</label>
              <input
                id="exp-name"
                className="cif-input"
                placeholder="e.g., Observational Treatment Effect Sensitivity Study"
                value={name}
                onChange={(e) => setName(e.target.value)}
                required
                minLength={3}
              />
            </div>

            <div className="cif-grid cif-grid-2" style={{ gridTemplateColumns: '1fr 1fr' }}>
              <div className="cif-field">
                <label htmlFor="exp-domain">Target Domain</label>
                <select
                  id="exp-domain"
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
              <div className="cif-field">
                <label htmlFor="exp-seed">Reproducible Seed</label>
                <input
                  id="exp-seed"
                  type="number"
                  min={0}
                  className="cif-input cif-mono"
                  value={randomSeed}
                  onChange={(e) => setRandomSeed(Number(e.target.value))}
                  required
                />
              </div>
            </div>

            <div className="cif-grid cif-grid-2" style={{ gridTemplateColumns: '1fr 1fr' }}>
              <div className="cif-field">
                <label htmlFor="exp-config">Config YAML Path</label>
                <input
                  id="exp-config"
                  className="cif-input cif-mono"
                  value={configPath}
                  onChange={(e) => setConfigPath(e.target.value)}
                  required
                />
              </div>
              <div className="cif-field">
                <label htmlFor="exp-policy">Missing Data Policy</label>
                <select
                  id="exp-policy"
                  className="cif-select"
                  value={missingPolicy}
                  onChange={(e) => setMissingPolicy(e.target.value as MissingDataPolicy)}
                >
                  <option value="flag_and_preserve">flag_and_preserve</option>
                  <option value="fail_on_missing">fail_on_missing</option>
                  <option value="complete_case_explicit">complete_case_explicit</option>
                  <option value="explicit_model_based">explicit_model_based</option>
                </select>
              </div>
            </div>

            <div className="cif-field">
              <label htmlFor="exp-hypothesis">Pre-Registered Causal / Research Hypothesis</label>
              <textarea
                id="exp-hypothesis"
                className="cif-textarea"
                rows={3}
                placeholder="State the treatment, outcome, and causal assumptions to be tested..."
                value={hypothesis}
                onChange={(e) => setHypothesis(e.target.value)}
                required
                minLength={5}
              />
            </div>

            <button type="submit" className="cif-btn" disabled={submitting}>
              <FlaskConical size={15} /> {submitting ? 'Registering...' : 'Register Experiment Config'}
            </button>
          </form>
          )}

          {errorMsg && (
            <div className="cif-banner cif-banner-error" style={{ marginTop: '1rem' }}>
              <AlertTriangle size={18} style={{ color: '#fb7185', flexShrink: 0 }} />
              <span>{errorMsg}</span>
            </div>
          )}
        </div>

        <div className="cif-card">
          <h3>Empirical Diagnostic Visualization Slot (Plotly)</h3>
          <p style={{ color: 'var(--text-secondary)', fontSize: '0.84rem', marginTop: 0 }}>
            Dedicated scientific plotting canvas for propensity overlap, sensitivity bounds, and
            calibration diagnostics. Remains empty until real analyses are executed — zero
            fabricated series.
          </p>
          <PlotlyDiagnosticFrame
            title="Positivity Overlap & Sensitivity Diagnostics"
            xLabel="Propensity Score / Sensitivity Gamma"
            yLabel="Empirical Density / Estimated Effect"
            emptyNotice="Run causal estimation, reliability, or evidence analyses to populate diagnostic series."
          />
        </div>
      </div>

      <div className="cif-card">
        <h3>Registered Experiment Specifications ({experiments.length})</h3>
        {experiments.length === 0 ? (
          <p style={{ color: 'var(--text-muted)', fontSize: '0.88rem', marginBottom: 0 }}>
            No experiment configurations registered yet. Register a configuration above to store a
            reproducible manifest in the CIF registry.
          </p>
        ) : (
          <div className="cif-table-wrap">
            <table className="cif-table">
              <thead>
                <tr>
                  <th>Experiment ID</th>
                  <th>Title &amp; Hypothesis</th>
                  <th>Domain</th>
                  <th>Seed</th>
                  <th>Status</th>
                  <th>Results</th>
                </tr>
              </thead>
              <tbody>
                {experiments.map((exp) => (
                  <tr key={exp.experiment_id}>
                    <td className="cif-mono">{exp.experiment_id}</td>
                    <td>
                      <strong style={{ color: 'var(--text-primary)' }}>{exp.name}</strong>
                      <div style={{ color: 'var(--text-muted)', fontSize: '0.8rem', marginTop: 2 }}>
                        {exp.hypothesis}
                      </div>
                    </td>
                    <td className="cif-mono">{exp.domain}</td>
                    <td className="cif-mono">{exp.random_seed}</td>
                    <td>
                      <StatusBadge status={exp.status} />
                    </td>
                    <td className="cif-mono">
                      {exp.results_available ? 'Available' : 'Not Executed Yet'}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </div>
    </>
  );
}
