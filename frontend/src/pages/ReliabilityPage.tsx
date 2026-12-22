import { useMemo, useState } from 'react';
import {
  Activity,
  AlertTriangle,
  BarChart3,
  CheckCircle2,
  GitBranch,
  History,
  Layers,
  ShieldAlert,
  ShieldCheck,
  Sliders,
} from 'lucide-react';
import { AdaptiveGuidanceBanner } from '../components/AdaptiveGuidanceBanner';
import { PlotlyChart } from '../components/PlotlyChart';
import { cifApi } from '../services/api';
import type {
  CalibrationMethodOption,
  CounterfactualRunSummary,
  DatasetMetadata,
  EstimationResultRecord,
  IdentificationResultRecord,
  ReliabilityGateStatus,
  ReliabilityMethodDescriptor,
  ReliabilityResultRecord,
  ReliabilitySummary,
  SCMModelRecord,
  TrainedModelMetadata,
} from '../types/cif';

interface ReliabilityPageProps {
  methods: ReliabilityMethodDescriptor[];
  datasets: DatasetMetadata[];
  models: TrainedModelMetadata[];
  identifications: IdentificationResultRecord[];
  estimations: EstimationResultRecord[];
  scms: SCMModelRecord[];
  counterfactualRuns: CounterfactualRunSummary[];
  history: ReliabilitySummary[];
  onDataUpdated: () => Promise<void>;
}

type ReliabilityTab =
  | 'predictive'
  | 'causal'
  | 'scm_cf'
  | 'shift'
  | 'integrated'
  | 'history';

function statusBadgeClass(status: ReliabilityGateStatus): string {
  switch (status) {
    case 'reliable_within_evaluated_scope':
      return 'cif-badge-green';
    case 'reliable_with_caveats':
      return 'cif-badge-amber';
    case 'unreliable':
      return 'cif-badge-red';
    default:
      return 'cif-badge-slate';
  }
}

export function ReliabilityPage({
  methods,
  datasets,
  models,
  identifications,
  estimations,
  scms,
  counterfactualRuns,
  history,
  onDataUpdated,
}: ReliabilityPageProps) {
  const [activeTab, setActiveTab] = useState<ReliabilityTab>('predictive');

  // Predictive / Calibration / Uncertainty state
  const [selectedModelId, setSelectedModelId] = useState<string>(models[0]?.model_id ?? '');
  const [calMethod, setCalMethod] = useState<CalibrationMethodOption>('none_evaluate_only');
  const [nBins, setNBins] = useState<string>('10');
  const [nominalCoverage, setNominalCoverage] = useState<string>('0.90');
  const [nBootstrap, setNBootstrap] = useState<string>('25');
  const [randomSeed, setRandomSeed] = useState<string>('42');

  // Causal state
  const [selectedEstId, setSelectedEstId] = useState<string>(estimations[0]?.estimation_id ?? '');
  const [selectedIdId, setSelectedIdId] = useState<string>(
    identifications[0]?.identification_id ?? ''
  );

  // SCM & Counterfactual state
  const [selectedScmId, setSelectedScmId] = useState<string>(scms[0]?.scm_id ?? '');
  const [selectedRunId, setSelectedRunId] = useState<string>(counterfactualRuns[0]?.run_id ?? '');

  // Distribution shift state
  const [refDatasetId, setRefDatasetId] = useState<string>(datasets[0]?.dataset_id ?? '');
  const [evalDatasetId, setEvalDatasetId] = useState<string>(
    datasets[1]?.dataset_id ?? datasets[0]?.dataset_id ?? ''
  );
  const [shiftTarget, setShiftTarget] = useState<string>('');

  // Result & feedback state
  const [activeResult, setActiveResult] = useState<ReliabilityResultRecord | null>(null);
  const [busy, setBusy] = useState<boolean>(false);
  const [errorMessage, setErrorMessage] = useState<string | null>(null);

  const resolvedModelId = selectedModelId || models[0]?.model_id || '';
  const resolvedEstId = selectedEstId || estimations[0]?.estimation_id || '';
  const resolvedIdId = selectedIdId || identifications[0]?.identification_id || '';
  const resolvedScmId = selectedScmId || scms[0]?.scm_id || '';
  const resolvedRunId = selectedRunId || counterfactualRuns[0]?.run_id || '';
  const resolvedRefDs = refDatasetId || datasets[0]?.dataset_id || '';
  const resolvedEvalDs = evalDatasetId || datasets[1]?.dataset_id || datasets[0]?.dataset_id || '';

  const runAction = async (fn: () => Promise<ReliabilityResultRecord>) => {
    setBusy(true);
    setErrorMessage(null);
    try {
      const res = await fn();
      setActiveResult(res);
      await onDataUpdated();
    } catch (err) {
      setErrorMessage(err instanceof Error ? err.message : 'Reliability evaluation refused or failed.');
    } finally {
      setBusy(false);
    }
  };

  const handleInspectHistory = async (reliabilityId: string) => {
    setBusy(true);
    setErrorMessage(null);
    try {
      const full = await cifApi.getReliabilityResult(reliabilityId);
      setActiveResult(full);
    } catch (err) {
      setErrorMessage(err instanceof Error ? err.message : 'Failed to load reliability artifact.');
    } finally {
      setBusy(false);
    }
  };

  // Plotly Reliability Diagram data (for classification calibration)
  const calibrationPlotData = useMemo(() => {
    const rawCal = activeResult?.calibration_metrics?.raw_calibration as
      | { reliability_diagram?: Array<{ mean_predicted_probability: number | null; empirical_positive_rate: number | null; count: number }> }
      | undefined;
    if (!rawCal?.reliability_diagram) return [];
    const populated = rawCal.reliability_diagram.filter(
      (b) => b.count > 0 && b.mean_predicted_probability !== null && b.empirical_positive_rate !== null
    );
    if (populated.length === 0) return [];
    const traces: Record<string, unknown>[] = [
      {
        type: 'scatter',
        mode: 'lines',
        x: [0, 1],
        y: [0, 1],
        line: { dash: 'dash', color: '#64748b' },
        name: 'Perfect Calibration',
      },
      {
        type: 'scatter',
        mode: 'lines+markers',
        x: populated.map((b) => b.mean_predicted_probability),
        y: populated.map((b) => b.empirical_positive_rate),
        marker: { color: '#59171B', size: 8 },
        name: 'Raw Model',
      },
    ];
    const recal = activeResult?.calibration_metrics?.recalibrated_calibration as
      | { reliability_diagram?: Array<{ mean_predicted_probability: number | null; empirical_positive_rate: number | null; count: number }> }
      | undefined;
    if (recal?.reliability_diagram) {
      const rpop = recal.reliability_diagram.filter(
        (b) => b.count > 0 && b.mean_predicted_probability !== null && b.empirical_positive_rate !== null
      );
      if (rpop.length > 0) {
        traces.push({
          type: 'scatter',
          mode: 'lines+markers',
          x: rpop.map((b) => b.mean_predicted_probability),
          y: rpop.map((b) => b.empirical_positive_rate),
          marker: { color: '#22c55e', size: 8 },
          name: 'Recalibrated',
        });
      }
    }
    return traces;
  }, [activeResult]);

  // Plotly Distribution Shift PSI bar chart
  const shiftPlotData = useMemo(() => {
    const numeric = activeResult?.distribution_shift?.covariate_shift_numeric as
      | Array<{ feature: string; psi: number }>
      | undefined;
    if (!numeric || numeric.length === 0) return [];
    return [
      {
        type: 'bar',
        x: numeric.map((n) => n.feature),
        y: numeric.map((n) => n.psi),
        marker: {
          color: numeric.map((n) => (n.psi >= 0.25 ? '#ef4444' : n.psi >= 0.1 ? '#f59e0b' : '#59171B')),
        },
        name: 'Numeric PSI',
      },
    ];
  }, [activeResult]);

  return (
    <div className="cif-page">
      <div className="cif-page-header">
        <div>
          <h2>Reliability &amp; Uncertainty Evaluation</h2>
          <p>
            Evaluate predictive reliability, calibration, aleatoric vs. epistemic uncertainty,
            causal identification/overlap/ESS/balance reliability, SCM &amp; counterfactual
            reliability, and distribution shift using transparent rule-based gates and 7-way
            uncertainty decomposition.
          </p>
        </div>
        <div className="cif-header-badges" style={{ display: 'flex', gap: '0.5rem', flexWrap: 'wrap' }}>
          <span className="cif-badge cif-badge-burgundy">
            <ShieldCheck size={13} /> {methods.length} Registered Methods
          </span>
          <span className="cif-badge cif-badge-amber">
            <ShieldAlert size={13} /> Narrow CI ≠ Causal Validity
          </span>
        </div>
      </div>

      <div className="cif-alert cif-alert-info" role="note">
        <ShieldAlert size={18} />
        <div>
          <strong>Scientific Integrity Notice:</strong> Reliability gates use explicit configurable
          thresholds with <em>zero hidden weighted confidence scores</em>. Predictive accuracy and
          calibration never imply causal validity, and missing evidence never counts as passing.
        </div>
      </div>

      <AdaptiveGuidanceBanner
        datasetId={datasets[0]?.dataset_id ?? models[0]?.dataset_id ?? estimations[0]?.dataset_id}
        workspaceId="explainability_reliability"
      />

      <div className="cif-tabs" role="tablist" aria-label="Reliability Evaluation Modes">
        <button
          type="button"
          role="tab"
          aria-selected={activeTab === 'predictive'}
          className={`cif-tab-btn ${activeTab === 'predictive' ? 'active' : ''}`}
          onClick={() => setActiveTab('predictive')}
        >
          <BarChart3 size={15} /> Predictive, Calibration &amp; Uncertainty
        </button>
        <button
          type="button"
          role="tab"
          aria-selected={activeTab === 'causal'}
          className={`cif-tab-btn ${activeTab === 'causal' ? 'active' : ''}`}
          onClick={() => setActiveTab('causal')}
        >
          <GitBranch size={15} /> Causal Reliability
        </button>
        <button
          type="button"
          role="tab"
          aria-selected={activeTab === 'scm_cf'}
          className={`cif-tab-btn ${activeTab === 'scm_cf' ? 'active' : ''}`}
          onClick={() => setActiveTab('scm_cf')}
        >
          <Sliders size={15} /> SCM &amp; Counterfactuals
        </button>
        <button
          type="button"
          role="tab"
          aria-selected={activeTab === 'shift'}
          className={`cif-tab-btn ${activeTab === 'shift' ? 'active' : ''}`}
          onClick={() => setActiveTab('shift')}
        >
          <Activity size={15} /> Distribution Shift
        </button>
        <button
          type="button"
          role="tab"
          aria-selected={activeTab === 'integrated'}
          className={`cif-tab-btn ${activeTab === 'integrated' ? 'active' : ''}`}
          onClick={() => setActiveTab('integrated')}
        >
          <Layers size={15} /> Integrated Summary
        </button>
        <button
          type="button"
          role="tab"
          aria-selected={activeTab === 'history'}
          className={`cif-tab-btn ${activeTab === 'history' ? 'active' : ''}`}
          onClick={() => setActiveTab('history')}
        >
          <History size={15} /> History ({history.length})
        </button>
      </div>

      {errorMessage && (
        <div className="cif-alert cif-alert-error" role="alert">
          <AlertTriangle size={18} />
          <div>
            <strong>Evaluation Refused / Error:</strong> {errorMessage}
          </div>
        </div>
      )}

      {/* TAB 1: Predictive Reliability, Calibration & Predictive Uncertainty */}
      {activeTab === 'predictive' && (
        <section className="cif-card" aria-label="Predictive Reliability and Calibration">
          <div className="cif-card-header">
            <h3>Predictive Reliability, Calibration &amp; Uncertainty (Associational Only)</h3>
            <span className="cif-badge cif-badge-amber">Calibration ≠ Causality</span>
          </div>
          <div className="cif-form-grid">
            <label className="cif-field">
              <span>Stage 3 Predictive Model</span>
              <select
                aria-label="Predictive Model"
                value={resolvedModelId}
                onChange={(e) => setSelectedModelId(e.target.value)}
              >
                {models.length === 0 && <option value="">No trained predictive models</option>}
                {models.map((m) => (
                  <option key={m.model_id} value={m.model_id}>
                    {m.model_name} ({m.algorithm} · {m.model_id})
                  </option>
                ))}
              </select>
            </label>

            <label className="cif-field">
              <span>Calibration Method</span>
              <select
                aria-label="Calibration Method"
                value={calMethod}
                onChange={(e) => setCalMethod(e.target.value as CalibrationMethodOption)}
              >
                <option value="none_evaluate_only">Evaluate Raw Calibration Only</option>
                <option value="platt_scaling">Platt Scaling (Logistic)</option>
                <option value="isotonic_regression">Isotonic Regression</option>
              </select>
            </label>

            <label className="cif-field">
              <span>Reliability Bins</span>
              <input
                type="number"
                min={3}
                max={25}
                step={1}
                value={nBins}
                onChange={(e) => setNBins(e.target.value)}
              />
            </label>

            <label className="cif-field">
              <span>Nominal Coverage / CI Level</span>
              <input
                type="number"
                min={0.55}
                max={0.99}
                step="0.01"
                value={nominalCoverage}
                onChange={(e) => setNominalCoverage(e.target.value)}
              />
            </label>

            <label className="cif-field">
              <span>Bootstrap Replicates</span>
              <input
                type="number"
                min={10}
                max={200}
                step={1}
                value={nBootstrap}
                onChange={(e) => setNBootstrap(e.target.value)}
              />
            </label>

            <label className="cif-field">
              <span>Random Seed</span>
              <input
                type="number"
                min={0}
                step={1}
                value={randomSeed}
                onChange={(e) => setRandomSeed(e.target.value)}
              />
            </label>
          </div>

          <div className="cif-actions">
            <button
              type="button"
              className="cif-btn cif-btn-primary"
              disabled={busy || !resolvedModelId}
              onClick={() =>
                void runAction(() =>
                  cifApi.evaluatePredictiveReliability({
                    model_id: resolvedModelId,
                    n_bins: Number.parseInt(nBins, 10) || 10,
                    nominal_coverage: Number.parseFloat(nominalCoverage) || 0.9,
                    random_seed: Number.parseInt(randomSeed, 10) || 42,
                  })
                )
              }
            >
              Evaluate Predictive Reliability
            </button>
            <button
              type="button"
              className="cif-btn cif-btn-secondary"
              disabled={busy || !resolvedModelId}
              onClick={() =>
                void runAction(() =>
                  cifApi.evaluatePredictiveCalibration({
                    model_id: resolvedModelId,
                    calibration_method: calMethod,
                    n_bins: Number.parseInt(nBins, 10) || 10,
                    random_seed: Number.parseInt(randomSeed, 10) || 42,
                  })
                )
              }
            >
              Run Calibration Evaluation
            </button>
            <button
              type="button"
              className="cif-btn cif-btn-secondary"
              disabled={busy || !resolvedModelId}
              onClick={() =>
                void runAction(() =>
                  cifApi.evaluatePredictiveUncertainty({
                    model_id: resolvedModelId,
                    n_bootstrap: Number.parseInt(nBootstrap, 10) || 25,
                    confidence_level: Number.parseFloat(nominalCoverage) || 0.9,
                    random_seed: Number.parseInt(randomSeed, 10) || 42,
                  })
                )
              }
            >
              Quantify Predictive Uncertainty
            </button>
          </div>
        </section>
      )}

      {/* TAB 2: Causal Reliability */}
      {activeTab === 'causal' && (
        <section className="cif-card" aria-label="Causal Effect Reliability Audit">
          <div className="cif-card-header">
            <h3>Causal Identification &amp; Effect Estimation Reliability (Stages 6–7)</h3>
            <span className="cif-badge cif-badge-blue">Overlap · ESS · Balance · Identification</span>
          </div>
          <div className="cif-form-grid">
            <label className="cif-field">
              <span>Stage 7 Effect Estimation Artifact</span>
              <select
                aria-label="Effect Estimation"
                value={resolvedEstId}
                onChange={(e) => setSelectedEstId(e.target.value)}
              >
                <option value="">(Optional — audit identification only)</option>
                {estimations.map((est) => (
                  <option key={est.estimation_id} value={est.estimation_id}>
                    {est.estimation_id} ({est.estimator} · {est.treatment} → {est.outcome})
                  </option>
                ))}
              </select>
            </label>
            <label className="cif-field">
              <span>Stage 6 Identification Artifact</span>
              <select
                aria-label="Causal Identification"
                value={resolvedIdId}
                onChange={(e) => setSelectedIdId(e.target.value)}
              >
                <option value="">(Infer from Estimation)</option>
                {identifications.map((id) => (
                  <option key={id.identification_id} value={id.identification_id}>
                    {id.identification_id} ({id.treatment} → {id.outcome} · {id.method})
                  </option>
                ))}
              </select>
            </label>
          </div>
          <div className="cif-actions">
            <button
              type="button"
              className="cif-btn cif-btn-primary"
              disabled={busy || (!resolvedEstId && !resolvedIdId)}
              onClick={() =>
                void runAction(() =>
                  cifApi.evaluateCausalReliability({
                    estimation_id: resolvedEstId || null,
                    identification_id: resolvedIdId || null,
                  })
                )
              }
            >
              Run Causal Reliability Audit
            </button>
          </div>
        </section>
      )}

      {/* TAB 3: SCM & Counterfactual Reliability */}
      {activeTab === 'scm_cf' && (
        <div className="cif-grid-2">
          <section className="cif-card" aria-label="SCM Structural Reliability">
            <div className="cif-card-header">
              <h3>SCM Structural Reliability (Stage 8)</h3>
              <span className="cif-badge cif-badge-blue">Fit ≠ Structural Validity</span>
            </div>
            <label className="cif-field">
              <span>Fitted Stage 8 SCM</span>
              <select
                aria-label="Fitted SCM"
                value={resolvedScmId}
                onChange={(e) => setSelectedScmId(e.target.value)}
              >
                {scms.length === 0 && <option value="">No fitted SCMs</option>}
                {scms.map((s) => (
                  <option key={s.scm_id} value={s.scm_id}>
                    {s.scm_id} ({s.topological_order.join(' → ')})
                  </option>
                ))}
              </select>
            </label>
            <div className="cif-actions">
              <button
                type="button"
                className="cif-btn cif-btn-primary"
                disabled={busy || !resolvedScmId}
                onClick={() => void runAction(() => cifApi.evaluateSCMReliability(resolvedScmId))}
              >
                Audit SCM Reliability
              </button>
            </div>
          </section>

          <section className="cif-card" aria-label="Counterfactual and Intervention Reliability">
            <div className="cif-card-header">
              <h3>Intervention &amp; Counterfactual Reliability</h3>
              <span className="cif-badge cif-badge-amber">Support &amp; Abduction Check</span>
            </div>
            <label className="cif-field">
              <span>Stage 8 Intervention / Counterfactual Run</span>
              <select
                aria-label="Stage 8 Run"
                value={resolvedRunId}
                onChange={(e) => setSelectedRunId(e.target.value)}
              >
                {counterfactualRuns.length === 0 && <option value="">No Stage 8 runs</option>}
                {counterfactualRuns.map((r) => (
                  <option key={r.run_id} value={r.run_id}>
                    {r.run_id} ({r.run_type} · {r.target_outcome})
                  </option>
                ))}
              </select>
            </label>
            <div className="cif-actions">
              <button
                type="button"
                className="cif-btn cif-btn-primary"
                disabled={busy || !resolvedRunId}
                onClick={() =>
                  void runAction(() => cifApi.evaluateCounterfactualReliability(resolvedRunId))
                }
              >
                Audit Counterfactual Reliability
              </button>
            </div>
          </section>
        </div>
      )}

      {/* TAB 4: Distribution Shift */}
      {activeTab === 'shift' && (
        <section className="cif-card" aria-label="Distribution Shift Evaluation">
          <div className="cif-card-header">
            <h3>Distribution Shift Evaluation (PSI · Wasserstein · TVD · Missingness)</h3>
            <span className="cif-badge cif-badge-amber">Similarity ≠ Causal Transportability</span>
          </div>
          <div className="cif-form-grid">
            <label className="cif-field">
              <span>Reference Dataset</span>
              <select
                aria-label="Reference Dataset"
                value={resolvedRefDs}
                onChange={(e) => setRefDatasetId(e.target.value)}
              >
                {datasets.length === 0 && <option value="">No datasets uploaded</option>}
                {datasets.map((d) => (
                  <option key={d.dataset_id} value={d.dataset_id}>
                    {d.name} ({d.dataset_id})
                  </option>
                ))}
              </select>
            </label>
            <label className="cif-field">
              <span>Evaluation Dataset</span>
              <select
                aria-label="Evaluation Dataset"
                value={resolvedEvalDs}
                onChange={(e) => setEvalDatasetId(e.target.value)}
              >
                {datasets.length === 0 && <option value="">No datasets uploaded</option>}
                {datasets.map((d) => (
                  <option key={d.dataset_id} value={d.dataset_id}>
                    {d.name} ({d.dataset_id})
                  </option>
                ))}
              </select>
            </label>
            <label className="cif-field">
              <span>Target Column (Optional — required for concept drift)</span>
              <input
                type="text"
                placeholder="Leave blank if unlabeled"
                value={shiftTarget}
                onChange={(e) => setShiftTarget(e.target.value)}
              />
            </label>
          </div>
          <div className="cif-actions">
            <button
              type="button"
              className="cif-btn cif-btn-primary"
              disabled={busy || !resolvedRefDs || !resolvedEvalDs}
              onClick={() =>
                void runAction(() =>
                  cifApi.evaluateDistributionShift({
                    reference_dataset_id: resolvedRefDs,
                    evaluation_dataset_id: resolvedEvalDs,
                    target_column: shiftTarget.trim() || null,
                    model_id: resolvedModelId || null,
                  })
                )
              }
            >
              Run Distribution Shift Audit
            </button>
          </div>
        </section>
      )}

      {/* TAB 5: Integrated Multi-Stage Reliability Gate */}
      {activeTab === 'integrated' && (
        <section className="cif-card" aria-label="Integrated Stage 10 Reliability Gate">
          <div className="cif-card-header">
            <h3>Integrated Multi-Stage Reliability Gate &amp; 7-Way Uncertainty Decomposition</h3>
            <span className="cif-badge cif-badge-blue">Worst-Case Rule Precedence</span>
          </div>
          <p className="cif-muted">
            Combines currently selected Stage 3 model, Stage 6/7 causal artifacts, Stage 8 SCM/run,
            and reference/evaluation datasets without collapsing unlike uncertainties into a single
            weighted score.
          </p>
          <div className="cif-actions">
            <button
              type="button"
              className="cif-btn cif-btn-primary"
              disabled={
                busy ||
                (!resolvedModelId &&
                  !resolvedEstId &&
                  !resolvedIdId &&
                  !resolvedScmId &&
                  !resolvedRunId)
              }
              onClick={() =>
                void runAction(() =>
                  cifApi.evaluateIntegratedReliability({
                    model_id: resolvedModelId || null,
                    identification_id: resolvedIdId || null,
                    estimation_id: resolvedEstId || null,
                    scm_id: resolvedScmId || null,
                    run_id: resolvedRunId || null,
                    reference_dataset_id:
                      resolvedRefDs && resolvedEvalDs && resolvedRefDs !== resolvedEvalDs
                        ? resolvedRefDs
                        : null,
                    evaluation_dataset_id:
                      resolvedRefDs && resolvedEvalDs && resolvedRefDs !== resolvedEvalDs
                        ? resolvedEvalDs
                        : null,
                    n_bootstrap: Number.parseInt(nBootstrap, 10) || 25,
                    random_seed: Number.parseInt(randomSeed, 10) || 42,
                  })
                )
              }
            >
              Run Integrated Reliability Evaluation
            </button>
          </div>
        </section>
      )}

      {/* TAB 6: History */}
      {activeTab === 'history' && (
        <section className="cif-card" aria-label="Reliability Evaluation History">
          <div className="cif-card-header">
            <h3>Immutable Stage 10 Evaluation History ({history.length})</h3>
          </div>
          {history.length === 0 ? (
            <p className="cif-muted">No Stage 10 reliability evaluations recorded yet.</p>
          ) : (
            <div className="cif-table-wrap">
              <table className="cif-table">
                <thead>
                  <tr>
                    <th>ID</th>
                    <th>Type</th>
                    <th>Gate Status</th>
                    <th>Critical / Warnings</th>
                    <th>Source Artifact</th>
                    <th>Action</th>
                  </tr>
                </thead>
                <tbody>
                  {history.map((item) => (
                    <tr key={item.reliability_id}>
                      <td className="cif-mono">{item.reliability_id}</td>
                      <td>{item.evaluation_type}</td>
                      <td>
                        <span className={`cif-badge ${statusBadgeClass(item.overall_status)}`}>
                          {item.overall_status}
                        </span>
                      </td>
                      <td className="cif-mono">
                        {item.critical_failure_count} / {item.warning_count}
                      </td>
                      <td className="cif-mono">{item.source_artifact_id ?? '—'}</td>
                      <td>
                        <button
                          type="button"
                          className="cif-btn cif-btn-secondary"
                          onClick={() => void handleInspectHistory(item.reliability_id)}
                        >
                          Inspect
                        </button>
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
        </section>
      )}

      {/* ACTIVE RELIABILITY RESULT INSPECTOR */}
      {activeResult && (
        <section className="cif-card" aria-label="Active Reliability Report">
          <div className="cif-card-header">
            <div>
              <h3>
                Reliability Report <span className="cif-mono">({activeResult.reliability_id})</span>
              </h3>
              <p className="cif-muted">{activeResult.summary}</p>
            </div>
            <div className="cif-header-badges">
              <span className={`cif-badge ${statusBadgeClass(activeResult.overall_status)}`}>
                <CheckCircle2 size={13} /> {activeResult.overall_status}
              </span>
              <span className="cif-badge cif-badge-slate">{activeResult.epistemic_status}</span>
            </div>
          </div>

          <div className="cif-alert cif-alert-warning" style={{ marginBottom: '1rem' }}>
            <ShieldAlert size={16} />
            <div>{activeResult.epistemic_disclaimer}</div>
          </div>

          {calibrationPlotData.length > 0 && (
            <div style={{ marginBottom: '1.25rem' }}>
              <PlotlyChart
                title="Classification Reliability Diagram (Associational Calibration — NOT Causal)"
                data={calibrationPlotData}
                layout={{
                  xaxis: { title: 'Mean Predicted Probability', range: [0, 1] },
                  yaxis: { title: 'Empirical Positive Rate', range: [0, 1] },
                }}
                height={320}
              />
            </div>
          )}

          {shiftPlotData.length > 0 && (
            <div style={{ marginBottom: '1.25rem' }}>
              <PlotlyChart
                title="Numeric Feature Distribution Shift (Population Stability Index — PSI)"
                data={shiftPlotData}
                layout={{ yaxis: { title: 'PSI (0.10 moderate / 0.25 severe)' } }}
                height={280}
              />
            </div>
          )}

          {/* Individual Dimension Findings */}
          <h4>Rule-Based Reliability Gate Findings ({activeResult.findings.length})</h4>
          <div className="cif-table-wrap" style={{ marginBottom: '1rem' }}>
            <table className="cif-table">
              <thead>
                <tr>
                  <th>Dimension</th>
                  <th>Status</th>
                  <th>Severity</th>
                  <th>Threshold / Criterion</th>
                  <th>Reason</th>
                </tr>
              </thead>
              <tbody>
                {activeResult.findings.map((f, idx) => (
                  <tr key={`${f.dimension}-${idx}`}>
                    <td className="cif-mono">{f.dimension}</td>
                    <td>
                      <span className={`cif-badge ${statusBadgeClass(f.status)}`}>{f.status}</span>
                    </td>
                    <td>{f.severity}</td>
                    <td className="cif-mono">{f.threshold_or_criterion}</td>
                    <td>{f.reason}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>

          {/* 7-Way Uncertainty Decomposition */}
          <h4>7-Way Separated Uncertainty Decomposition</h4>
          <p className="cif-muted">
            {activeResult.uncertainty_decomposition.no_arbitrary_aggregation_notice}
          </p>
          <div className="cif-table-wrap" style={{ marginBottom: '1rem' }}>
            <table className="cif-table">
              <thead>
                <tr>
                  <th>Component</th>
                  <th>Evaluated</th>
                  <th>Type</th>
                  <th>Method</th>
                  <th>Result Summary</th>
                </tr>
              </thead>
              <tbody>
                {activeResult.uncertainty_decomposition.components.map((c) => (
                  <tr key={c.component}>
                    <td className="cif-mono">{c.component}</td>
                    <td>{c.evaluated ? (c.available ? 'Yes' : 'Unavailable') : 'Not Evaluated'}</td>
                    <td>{c.quantified_or_qualitative}</td>
                    <td className="cif-mono">{c.method_used ?? '—'}</td>
                    <td>{c.result_summary}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>

          {activeResult.warnings.length > 0 && (
            <div className="cif-alert cif-alert-warning" style={{ marginBottom: '1rem' }}>
              <AlertTriangle size={16} />
              <div>
                <strong>Warnings &amp; Abstention Signals:</strong>
                <ul>
                  {activeResult.warnings.map((w, i) => (
                    <li key={i}>{w}</li>
                  ))}
                </ul>
              </div>
            </div>
          )}

          <div className="cif-grid-2">
            <div>
              <h4>Detailed Metric Breakdown</h4>
              <pre className="cif-code-block">
                {JSON.stringify(
                  {
                    predictive_metrics: activeResult.predictive_metrics,
                    calibration_metrics: activeResult.calibration_metrics,
                    predictive_uncertainty: activeResult.predictive_uncertainty,
                    causal_reliability: activeResult.causal_reliability,
                    scm_reliability: activeResult.scm_reliability,
                    counterfactual_reliability: activeResult.counterfactual_reliability,
                    distribution_shift: activeResult.distribution_shift,
                  },
                  null,
                  2
                )}
              </pre>
            </div>
            <div>
              <h4>Diagnostics &amp; Provenance</h4>
              <pre className="cif-code-block">
                {JSON.stringify(
                  {
                    gate_decision_rule: activeResult.gate_decision_rule,
                    diagnostics: activeResult.diagnostics,
                    provenance: activeResult.provenance,
                    storage_path: activeResult.storage_path,
                  },
                  null,
                  2
                )}
              </pre>
            </div>
          </div>
        </section>
      )}
    </div>
  );
}
