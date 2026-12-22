import { useMemo, useState } from 'react';
import {
  AlertTriangle,
  BarChart3,
  CheckCircle2,
  FlaskConical,
  GitBranch,
  History,
  Layers,
  Scale,
  ShieldAlert,
  ShieldCheck,
} from 'lucide-react';
import { AdaptiveGuidanceBanner } from '../components/AdaptiveGuidanceBanner';
import { PlotlyChart } from '../components/PlotlyChart';
import { cifApi } from '../services/api';
import type {
  DatasetMetadata,
  DiscoveryResultRecord,
  EValueEffectMeasure,
  EstimationResultRecord,
  EvidenceResultRecord,
  EvidenceStatus,
  EvidenceSummary,
  EvidenceMethodDescriptor,
  IdentificationResultRecord,
  ReliabilitySummary,
} from '../types/cif';

interface EvidencePageProps {
  methods: EvidenceMethodDescriptor[];
  datasets: DatasetMetadata[];
  discoveryResults: DiscoveryResultRecord[];
  identifications: IdentificationResultRecord[];
  estimations: EstimationResultRecord[];
  reliabilityHistory: ReliabilitySummary[];
  history: EvidenceSummary[];
  onDataUpdated: () => Promise<void>;
}

type EvidenceTab =
  | 'refutation'
  | 'sensitivity'
  | 'robustness'
  | 'graph_spec'
  | 'integrated'
  | 'history';

function evidenceBadgeClass(status: EvidenceStatus): string {
  switch (status) {
    case 'supports_robustness_within_scope':
      return 'cif-badge-green';
    case 'supports_with_caveats':
      return 'cif-badge-blue';
    case 'sensitive_to_assumptions':
      return 'cif-badge-amber';
    case 'contradictory_evidence':
      return 'cif-badge-red';
    default:
      return 'cif-badge-slate';
  }
}

export function EvidencePage({
  methods,
  datasets,
  discoveryResults,
  identifications,
  estimations,
  reliabilityHistory,
  history,
  onDataUpdated,
}: EvidencePageProps) {
  const [activeTab, setActiveTab] = useState<EvidenceTab>('refutation');

  // Shared Stage 4-10 selectors
  const [selectedEstimationId, setSelectedEstimationId] = useState<string>(
    estimations[0]?.estimation_id ?? ''
  );
  const [selectedEstIds, setSelectedEstIds] = useState<string[]>(
    estimations.slice(0, 3).map((e) => e.estimation_id)
  );
  const [selectedGraphId, setSelectedGraphId] = useState<string>(
    discoveryResults[0]?.candidate_graph.graph_id ?? ''
  );
  const [selectedDatasetId, setSelectedDatasetId] = useState<string>(
    datasets[0]?.dataset_id ?? ''
  );
  const [selectedIdentificationId, setSelectedIdentificationId] = useState<string>(
    identifications[0]?.identification_id ?? ''
  );
  const [selectedReliabilityId, setSelectedReliabilityId] = useState<string>(
    reliabilityHistory[0]?.reliability_id ?? ''
  );

  // Refutation inputs
  const [nSims, setNSims] = useState<string>('5');
  const [placeboMethod, setPlaceboMethod] = useState<'permutation' | 'independent_draw'>('permutation');
  const [ncColumn, setNcColumn] = useState<string>('');
  const [ncConfirmed, setNcConfirmed] = useState<boolean>(false);
  const [ncRationale, setNcRationale] = useState<string>('');
  const [subsampleFraction, setSubsampleFraction] = useState<string>('0.80');
  const [nBootstrap, setNBootstrap] = useState<string>('20');
  const [randomSeed, setRandomSeed] = useState<string>('42');

  // Sensitivity inputs (Partial R^2, E-value, Rosenbaum)
  const [practicalThreshold, setPracticalThreshold] = useState<string>('0.0');
  const [eMeasure, setEMeasure] = useState<EValueEffectMeasure>('risk_ratio');
  const [ePoint, setEPoint] = useState<string>('2.0');
  const [eCiLo, setECiLo] = useState<string>('1.4');
  const [eCiHi, setECiHi] = useState<string>('2.8');
  const [eBaselineRisk, setEBaselineRisk] = useState<string>('');
  const [rbTreatedText, setRbTreatedText] = useState<string>(
    '12.1, 11.8, 13.4, 10.9, 14.2, 12.6, 11.5, 13.0, 12.9, 13.7'
  );
  const [rbControlText, setRbControlText] = useState<string>(
    '10.2, 10.5, 11.1, 9.8, 11.4, 10.6, 10.0, 10.9, 11.0, 11.2'
  );
  const [rbAlternative, setRbAlternative] = useState<'greater' | 'less' | 'two_sided'>('greater');

  // Graph & Specification inputs
  const [graphTreatment, setGraphTreatment] = useState<string>('treatment');
  const [graphOutcome, setGraphOutcome] = useState<string>('outcome');
  const [maxOrientations, setMaxOrientations] = useState<string>('16');
  const [practicalDiffThresh, setPracticalDiffThresh] = useState<string>('0.25');

  // Execution state
  const [activeResult, setActiveResult] = useState<EvidenceResultRecord | null>(null);
  const [busy, setBusy] = useState<boolean>(false);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);

  const toggleMultiEstimation = (id: string) => {
    setSelectedEstIds((prev) =>
      prev.includes(id) ? prev.filter((item) => item !== id) : [...prev, id]
    );
  };

  const executeCheck = async (fn: () => Promise<EvidenceResultRecord>) => {
    setBusy(true);
    setErrorMsg(null);
    try {
      const res = await fn();
      setActiveResult(res);
      await onDataUpdated();
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : 'Evidence check execution failed.');
    } finally {
      setBusy(false);
    }
  };

  const inspectHistoryItem = async (evidenceId: string) => {
    setBusy(true);
    setErrorMsg(null);
    try {
      const record = await cifApi.getEvidenceResult(evidenceId);
      setActiveResult(record);
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : 'Failed to load evidence record.');
    } finally {
      setBusy(false);
    }
  };

  // Plotly chart data for Cinelli-Hazlett equal-R^2 sensitivity curve
  const sensitivityPlot = useMemo(() => {
    const sens = activeResult?.sensitivity_results as
      | {
          contour_grid?: Array<{
            r2_t_given_x: number;
            r2_y_given_tx: number;
            worst_case_adjusted_ate: number;
          }>;
          original_ate?: number;
        }
      | null
      | undefined;
    if (!sens?.contour_grid?.length) return null;
    const diagPoints = sens.contour_grid.filter(
      (pt) => Math.abs(pt.r2_t_given_x - pt.r2_y_given_tx) < 1e-6
    );
    if (!diagPoints.length) return null;
    return {
      data: [
        {
          type: 'scatter' as const,
          mode: 'lines+markers' as const,
          name: 'Worst-Case Adjusted ATE (R²_T = R²_Y)',
          x: diagPoints.map((p) => p.r2_t_given_x),
          y: diagPoints.map((p) => p.worst_case_adjusted_ate),
          line: { color: '#59171B', width: 2.5 },
          marker: { size: 7 },
        },
        {
          type: 'scatter' as const,
          mode: 'lines' as const,
          name: 'Null Effect (ATE = 0)',
          x: [0, Math.max(...diagPoints.map((p) => p.r2_t_given_x))],
          y: [0, 0],
          line: { color: '#f87171', dash: 'dash' as const, width: 1.5 },
        },
      ],
      layout: {
        title: { text: 'Omitted-Variable Bias Sensitivity Curve (Hypothetical Equal Partial R²)' },
        xaxis: { title: { text: 'Hypothetical Confounder Partial R² (T and Y)' } },
        yaxis: { title: { text: 'Worst-Case Adjusted ATE' } },
      },
    };
  }, [activeResult]);

  // Plotly chart data for Rosenbaum Gamma bounds
  const rosenbaumPlot = useMemo(() => {
    const rb = activeResult?.rosenbaum_results as
      | {
          alpha?: number;
          bounds_by_gamma?: Array<{
            gamma: number;
            p_value_lower_bound: number;
            p_value_upper_bound: number;
          }>;
        }
      | null
      | undefined;
    if (!rb?.bounds_by_gamma?.length) return null;
    const rows = rb.bounds_by_gamma;
    const alpha = rb.alpha ?? 0.05;
    return {
      data: [
        {
          type: 'scatter' as const,
          mode: 'lines+markers' as const,
          name: 'Upper p-value bound (worst-case)',
          x: rows.map((r) => r.gamma),
          y: rows.map((r) => r.p_value_upper_bound),
          line: { color: '#f59e0b', width: 2.5 },
        },
        {
          type: 'scatter' as const,
          mode: 'lines+markers' as const,
          name: 'Lower p-value bound',
          x: rows.map((r) => r.gamma),
          y: rows.map((r) => r.p_value_lower_bound),
          line: { color: '#60a5fa', width: 2 },
        },
        {
          type: 'scatter' as const,
          mode: 'lines' as const,
          name: `alpha = ${alpha}`,
          x: [rows[0].gamma, rows[rows.length - 1].gamma],
          y: [alpha, alpha],
          line: { color: '#f87171', dash: 'dash' as const },
        },
      ],
      layout: {
        title: { text: 'Rosenbaum Matched-Pair Sensitivity Bounds across Γ' },
        xaxis: { title: { text: 'Hidden-Bias Odds Parameter Γ (Hypothetical)' } },
        yaxis: { title: { text: 'Wilcoxon Signed-Rank p-value Bound' }, range: [0, 1.05] },
      },
    };
  }, [activeResult]);

  // Plotly chart data for Estimator / Adjustment-Set / Specification comparison
  const comparisonPlot = useMemo(() => {
    const estRob = activeResult?.estimator_robustness as
      | { items?: Array<{ estimator: string; ate: number | null; ci_lower: number | null; ci_upper: number | null }> }
      | null
      | undefined;
    if (estRob?.items?.length) {
      const valid = estRob.items.filter((i) => i.ate !== null);
      return {
        data: [
          {
            type: 'bar' as const,
            name: 'Estimated ATE',
            x: valid.map((i) => i.estimator),
            y: valid.map((i) => i.ate as number),
            marker: { color: '#59171B' },
          },
        ],
        layout: {
          title: { text: 'Cross-Estimator ATE Comparison (Shared Identification Assumptions)' },
          xaxis: { title: { text: 'Estimator' } },
          yaxis: { title: { text: 'ATE Estimate' } },
        },
      };
    }

    const adjRob = activeResult?.adjustment_set_robustness as
      | { per_set_estimates?: Array<{ adjustment_set: string[]; ate: number }> }
      | null
      | undefined;
    if (adjRob?.per_set_estimates?.length) {
      return {
        data: [
          {
            type: 'bar' as const,
            name: 'ATE across Stage 6 Valid Sets',
            x: adjRob.per_set_estimates.map((s) => `{${s.adjustment_set.join(', ')}}`),
            y: adjRob.per_set_estimates.map((s) => s.ate),
            marker: { color: '#60a5fa' },
          },
        ],
        layout: {
          title: { text: 'Alternative Valid Adjustment-Set Robustness' },
          xaxis: { title: { text: 'Valid Adjustment Set' } },
          yaxis: { title: { text: 'Estimated ATE' } },
        },
      };
    }

    const specRob = activeResult?.specification_robustness as
      | { specifications_tested?: Array<{ specification_name: string; ate: number | null }> }
      | null
      | undefined;
    if (specRob?.specifications_tested?.length) {
      const valid = specRob.specifications_tested.filter((s) => s.ate !== null);
      return {
        data: [
          {
            type: 'bar' as const,
            name: 'ATE across Specifications',
            x: valid.map((s) => s.specification_name),
            y: valid.map((s) => s.ate as number),
            marker: { color: '#59171B' },
          },
        ],
        layout: {
          title: { text: 'Specification & Data-Support Robustness (No Cherry-Picking)' },
          xaxis: { title: { text: 'Specification' } },
          yaxis: { title: { text: 'Estimated ATE' } },
        },
      };
    }
    return null;
  }, [activeResult]);

  return (
    <div className="cif-stack">
      <section className="cif-card">
        <div className="cif-section-header">
          <div>
            <div className="cif-workspace-eyebrow">
              Meridian 06 · Stage 06 · Falsification &amp; Sensitivity Bench
            </div>
            <h2>Evidence &amp; Robustness</h2>
            <p className="cif-muted">
              Evaluate causal refutation tests, unmeasured-confounding sensitivity (Cinelli–Hazlett partial R²,
              VanderWeele–Ding E-values, Rosenbaum matched-pair bounds), alternative valid adjustment sets,
              cross-estimator consistency, CPDAG orientation robustness, and specification stability.
            </p>
          </div>
          <span className="cif-badge cif-badge-burgundy">
            {methods.length} Registered Methods · {history.length} Stored Runs
          </span>
        </div>

        <div className="cif-alert cif-alert-info" role="note">
          <ShieldAlert size={18} />
          <div>
            <strong>Scientific Integrity Safeguard:</strong> Passing refutation or sensitivity checks{' '}
            <em>never proves</em> that a causal model or DAG is true. Sensitivity bounds explore hypothetical
            violations of assumptions; missing tests never count as passing; CIF does not fabricate a single
            arbitrary robustness score.
          </div>
        </div>

        <AdaptiveGuidanceBanner
          datasetId={estimations[0]?.dataset_id ?? datasets[0]?.dataset_id}
          workspaceId="evidence_robustness"
        />

        <div className="cif-tab-bar" role="tablist" aria-label="Evidence Check Sections">
          <button
            type="button"
            role="tab"
            aria-selected={activeTab === 'refutation'}
            className={`cif-tab-btn ${activeTab === 'refutation' ? 'active' : ''}`}
            onClick={() => setActiveTab('refutation')}
          >
            <FlaskConical size={15} /> Refutation Tests
          </button>
          <button
            type="button"
            role="tab"
            aria-selected={activeTab === 'sensitivity'}
            className={`cif-tab-btn ${activeTab === 'sensitivity' ? 'active' : ''}`}
            onClick={() => setActiveTab('sensitivity')}
          >
            <ShieldAlert size={15} /> Sensitivity, E-value &amp; Rosenbaum
          </button>
          <button
            type="button"
            role="tab"
            aria-selected={activeTab === 'robustness'}
            className={`cif-tab-btn ${activeTab === 'robustness' ? 'active' : ''}`}
            onClick={() => setActiveTab('robustness')}
          >
            <Scale size={15} /> Adjustment &amp; Estimators
          </button>
          <button
            type="button"
            role="tab"
            aria-selected={activeTab === 'graph_spec'}
            className={`cif-tab-btn ${activeTab === 'graph_spec' ? 'active' : ''}`}
            onClick={() => setActiveTab('graph_spec')}
          >
            <GitBranch size={15} /> Graph &amp; Specification
          </button>
          <button
            type="button"
            role="tab"
            aria-selected={activeTab === 'integrated'}
            className={`cif-tab-btn ${activeTab === 'integrated' ? 'active' : ''}`}
            onClick={() => setActiveTab('integrated')}
          >
            <ShieldCheck size={15} /> Integrated Assessment
          </button>
          <button
            type="button"
            role="tab"
            aria-selected={activeTab === 'history'}
            className={`cif-tab-btn ${activeTab === 'history' ? 'active' : ''}`}
            onClick={() => setActiveTab('history')}
          >
            <History size={15} /> History &amp; Provenance ({history.length})
          </button>
        </div>
      </section>

      {errorMsg && (
        <div className="cif-alert cif-alert-error" role="alert">
          <AlertTriangle size={18} />
          <div>
            <strong>Refusal / Validation Notice:</strong> {errorMsg}
          </div>
        </div>
      )}

      {/* TAB 1: REFUTATION TESTS */}
      {activeTab === 'refutation' && (
        <section className="cif-card">
          <h3>Causal Refutation Suite (Non-Mutating)</h3>
          <div className="cif-form-grid">
            <label className="cif-field">
              <span>Stage 7 Causal Estimation Artifact</span>
              <select
                value={selectedEstimationId}
                onChange={(e) => setSelectedEstimationId(e.target.value)}
              >
                <option value="">-- Select estimation artifact --</option>
                {estimations.map((est) => (
                  <option key={est.estimation_id} value={est.estimation_id}>
                    {est.estimation_id} · {est.estimator} ({est.treatment} → {est.outcome})
                  </option>
                ))}
              </select>
            </label>
            <label className="cif-field">
              <span>Repetitions / Simulations</span>
              <input
                type="number"
                min={3}
                max={40}
                value={nSims}
                onChange={(e) => setNSims(e.target.value)}
              />
            </label>
            <label className="cif-field">
              <span>Placebo Treatment Method</span>
              <select
                value={placeboMethod}
                onChange={(e) =>
                  setPlaceboMethod(e.target.value as 'permutation' | 'independent_draw')
                }
              >
                <option value="permutation">Permutation (preserves exact marginal)</option>
                <option value="independent_draw">Independent Draw (preserves treatment type)</option>
              </select>
            </label>
            <label className="cif-field">
              <span>Random Seed</span>
              <input
                type="number"
                value={randomSeed}
                onChange={(e) => setRandomSeed(e.target.value)}
              />
            </label>
            <label className="cif-field">
              <span>Subsample Fraction (0.40–0.95)</span>
              <input
                type="number"
                step="0.05"
                min={0.4}
                max={0.95}
                value={subsampleFraction}
                onChange={(e) => setSubsampleFraction(e.target.value)}
              />
            </label>
            <label className="cif-field">
              <span>Bootstrap Replicates</span>
              <input
                type="number"
                min={5}
                max={150}
                value={nBootstrap}
                onChange={(e) => setNBootstrap(e.target.value)}
              />
            </label>
          </div>

          <div className="cif-actions-row">
            <button
              type="button"
              className="cif-btn cif-btn-primary"
              disabled={busy || !selectedEstimationId}
              onClick={() =>
                void executeCheck(() =>
                  cifApi.runRandomCommonCause({
                    estimation_id: selectedEstimationId,
                    n_simulations: Number(nSims) || 5,
                    random_seed: Number(randomSeed) || 42,
                  })
                )
              }
            >
              Run Random Common Cause
            </button>
            <button
              type="button"
              className="cif-btn cif-btn-secondary"
              disabled={busy || !selectedEstimationId}
              onClick={() =>
                void executeCheck(() =>
                  cifApi.runPlaceboTreatment({
                    estimation_id: selectedEstimationId,
                    placebo_method: placeboMethod,
                    n_simulations: Math.max(3, Number(nSims) || 5),
                    random_seed: Number(randomSeed) || 42,
                  })
                )
              }
            >
              Run Placebo Treatment
            </button>
            <button
              type="button"
              className="cif-btn cif-btn-secondary"
              disabled={busy || !selectedEstimationId}
              onClick={() =>
                void executeCheck(() =>
                  cifApi.runSubsampleStability({
                    estimation_id: selectedEstimationId,
                    subsample_fraction: Number(subsampleFraction) || 0.8,
                    n_subsamples: Math.max(3, Number(nSims) || 5),
                    random_seed: Number(randomSeed) || 42,
                  })
                )
              }
            >
              Run Subsample Stability
            </button>
            <button
              type="button"
              className="cif-btn cif-btn-secondary"
              disabled={busy || !selectedEstimationId}
              onClick={() =>
                void executeCheck(() =>
                  cifApi.runBootstrapStability({
                    estimation_id: selectedEstimationId,
                    n_bootstrap: Math.max(5, Number(nBootstrap) || 20),
                    random_seed: Number(randomSeed) || 42,
                  })
                )
              }
            >
              Run Bootstrap Stability
            </button>
          </div>

          <hr className="cif-divider" />
          <h4>Negative-Control (Placebo Outcome) Test — Explicit Scientific Validation Required</h4>
          <div className="cif-form-grid">
            <label className="cif-field">
              <span>Negative-Control Outcome Column</span>
              <input
                type="text"
                placeholder="e.g., nc_clean"
                value={ncColumn}
                onChange={(e) => setNcColumn(e.target.value)}
              />
            </label>
            <label className="cif-field">
              <span>Scientific Rationale (why treatment cannot cause this variable)</span>
              <input
                type="text"
                placeholder="Document domain justification for negative-control role"
                value={ncRationale}
                onChange={(e) => setNcRationale(e.target.value)}
              />
            </label>
          </div>
          <label className="cif-checkbox-row">
            <input
              type="checkbox"
              checked={ncConfirmed}
              onChange={(e) => setNcConfirmed(e.target.checked)}
            />
            <span>
              I explicitly confirm that the selected column has been scientifically validated as a
              negative-control outcome under the stated causal assumptions.
            </span>
          </label>
          <div className="cif-actions-row">
            <button
              type="button"
              className="cif-btn cif-btn-secondary"
              disabled={busy || !selectedEstimationId || !ncColumn.trim()}
              onClick={() =>
                void executeCheck(() =>
                  cifApi.runPlaceboOutcome({
                    estimation_id: selectedEstimationId,
                    placebo_outcome_column: ncColumn.trim(),
                    negative_control_role_confirmed: ncConfirmed,
                    scientific_rationale: ncRationale.trim(),
                    random_seed: Number(randomSeed) || 42,
                  })
                )
              }
            >
              Run Placebo Outcome (Negative Control)
            </button>
          </div>
        </section>
      )}

      {/* TAB 2: SENSITIVITY, E-VALUE & ROSENBAUM */}
      {activeTab === 'sensitivity' && (
        <div className="cif-stack">
          <section className="cif-card">
            <h3>1. Unmeasured Confounding Sensitivity (Cinelli–Hazlett Partial R² &amp; Robustness Value)</h3>
            <div className="cif-form-grid">
              <label className="cif-field">
                <span>Stage 7 Causal Estimation Artifact</span>
                <select
                  value={selectedEstimationId}
                  onChange={(e) => setSelectedEstimationId(e.target.value)}
                >
                  <option value="">-- Select estimation artifact --</option>
                  {estimations.map((est) => (
                    <option key={est.estimation_id} value={est.estimation_id}>
                      {est.estimation_id} · {est.estimator} ({est.treatment} → {est.outcome})
                    </option>
                  ))}
                </select>
              </label>
              <label className="cif-field">
                <span>Practical-Effect Threshold (0 = zero-crossing)</span>
                <input
                  type="number"
                  step="0.1"
                  min={0}
                  value={practicalThreshold}
                  onChange={(e) => setPracticalThreshold(e.target.value)}
                />
              </label>
            </div>
            <button
              type="button"
              className="cif-btn cif-btn-primary"
              disabled={busy || !selectedEstimationId}
              onClick={() =>
                void executeCheck(() =>
                  cifApi.runUnmeasuredConfounding({
                    estimation_id: selectedEstimationId,
                    practical_effect_threshold: Number(practicalThreshold) || 0,
                  })
                )
              }
            >
              Run Partial R² OVB Sensitivity
            </button>
          </section>

          <section className="cif-card">
            <h3>2. VanderWeele–Ding E-Value Calculator (Eligible Measures Only)</h3>
            <p className="cif-muted">
              E-values are restricted to Risk Ratios, documented Odds Ratio approximations, or Risk
              Differences with a valid baseline risk p₀ ∈ (0, 1). Raw continuous ATEs are intentionally refused.
            </p>
            <div className="cif-form-grid">
              <label className="cif-field">
                <span>Effect Measure</span>
                <select
                  value={eMeasure}
                  onChange={(e) => setEMeasure(e.target.value as EValueEffectMeasure)}
                >
                  <option value="risk_ratio">Risk Ratio (exact)</option>
                  <option value="odds_ratio_rare_outcome">Odds Ratio (rare outcome &lt;15%)</option>
                  <option value="odds_ratio_common_outcome_sqrt">Odds Ratio (common outcome sqrt approx)</option>
                  <option value="risk_difference_with_baseline_risk">Risk Difference (requires baseline risk)</option>
                </select>
              </label>
              <label className="cif-field">
                <span>Point Estimate</span>
                <input type="number" step="0.05" value={ePoint} onChange={(e) => setEPoint(e.target.value)} />
              </label>
              <label className="cif-field">
                <span>CI Lower (optional)</span>
                <input type="number" step="0.05" value={eCiLo} onChange={(e) => setECiLo(e.target.value)} />
              </label>
              <label className="cif-field">
                <span>CI Upper (optional)</span>
                <input type="number" step="0.05" value={eCiHi} onChange={(e) => setECiHi(e.target.value)} />
              </label>
              <label className="cif-field">
                <span>Baseline Risk p₀ (required for RD)</span>
                <input
                  type="number"
                  step="0.01"
                  placeholder="e.g., 0.20"
                  value={eBaselineRisk}
                  onChange={(e) => setEBaselineRisk(e.target.value)}
                />
              </label>
            </div>
            <button
              type="button"
              className="cif-btn cif-btn-secondary"
              disabled={busy}
              onClick={() =>
                void executeCheck(() =>
                  cifApi.runEValueSensitivity({
                    effect_measure: eMeasure,
                    point_estimate: Number(ePoint),
                    ci_lower: eCiLo.trim() ? Number(eCiLo) : null,
                    ci_upper: eCiHi.trim() ? Number(eCiHi) : null,
                    baseline_risk: eBaselineRisk.trim() ? Number(eBaselineRisk) : null,
                    estimation_id: selectedEstimationId || null,
                  })
                )
              }
            >
              Compute E-Value Bounds
            </button>
          </section>

          <section className="cif-card">
            <h3>3. Rosenbaum Sensitivity Bounds (Matched-Pair Designs Only)</h3>
            <p className="cif-muted">
              Provide comma-separated outcomes from valid 1:1 matched pairs (equal length ≥ 6). Γ is a
              hypothetical odds-ratio sensitivity parameter, not an observed confounder measurement.
            </p>
            <div className="cif-form-grid">
              <label className="cif-field">
                <span>Matched Treated Outcomes (comma-separated)</span>
                <input
                  type="text"
                  value={rbTreatedText}
                  onChange={(e) => setRbTreatedText(e.target.value)}
                />
              </label>
              <label className="cif-field">
                <span>Matched Control Outcomes (comma-separated)</span>
                <input
                  type="text"
                  value={rbControlText}
                  onChange={(e) => setRbControlText(e.target.value)}
                />
              </label>
              <label className="cif-field">
                <span>Alternative Hypothesis</span>
                <select
                  value={rbAlternative}
                  onChange={(e) =>
                    setRbAlternative(e.target.value as 'greater' | 'less' | 'two_sided')
                  }
                >
                  <option value="greater">Greater (Treated &gt; Control)</option>
                  <option value="less">Less (Treated &lt; Control)</option>
                  <option value="two_sided">Two-sided</option>
                </select>
              </label>
            </div>
            <button
              type="button"
              className="cif-btn cif-btn-secondary"
              disabled={busy}
              onClick={() => {
                const treated = rbTreatedText
                  .split(',')
                  .map((s) => Number(s.trim()))
                  .filter((n) => Number.isFinite(n));
                const control = rbControlText
                  .split(',')
                  .map((s) => Number(s.trim()))
                  .filter((n) => Number.isFinite(n));
                void executeCheck(() =>
                  cifApi.runRosenbaumBounds({
                    treated_outcomes: treated,
                    control_outcomes: control,
                    alternative: rbAlternative,
                    estimation_id: selectedEstimationId || null,
                  })
                );
              }}
            >
              Compute Rosenbaum Bounds
            </button>
          </section>
        </div>
      )}

      {/* TAB 3: ADJUSTMENT SETS & ESTIMATORS */}
      {activeTab === 'robustness' && (
        <div className="cif-stack">
          <section className="cif-card">
            <h3>1. Alternative Stage 6 Valid Adjustment-Set Robustness</h3>
            <div className="cif-form-grid">
              <label className="cif-field">
                <span>Baseline Stage 7 Estimation Artifact</span>
                <select
                  value={selectedEstimationId}
                  onChange={(e) => setSelectedEstimationId(e.target.value)}
                >
                  <option value="">-- Select estimation artifact --</option>
                  {estimations.map((est) => (
                    <option key={est.estimation_id} value={est.estimation_id}>
                      {est.estimation_id} · {est.estimator}
                    </option>
                  ))}
                </select>
              </label>
            </div>
            <button
              type="button"
              className="cif-btn cif-btn-primary"
              disabled={busy || !selectedEstimationId}
              onClick={() =>
                void executeCheck(() =>
                  cifApi.runAdjustmentSetRobustness({
                    estimation_id: selectedEstimationId,
                    random_seed: Number(randomSeed) || 42,
                  })
                )
              }
            >
              Evaluate Alternative Valid Adjustment Sets
            </button>
          </section>

          <section className="cif-card">
            <h3>2. Cross-Estimator Robustness Comparison (Shared Identification Assumptions)</h3>
            <p className="cif-muted">
              Select at least 2 persisted Stage 7 estimation runs. Failed runs are reported explicitly and
              never silently substituted.
            </p>
            <div className="cif-checkbox-grid">
              {estimations.map((est) => (
                <label key={est.estimation_id} className="cif-checkbox-row">
                  <input
                    type="checkbox"
                    checked={selectedEstIds.includes(est.estimation_id)}
                    onChange={() => toggleMultiEstimation(est.estimation_id)}
                  />
                  <span>
                    {est.estimation_id} · <strong>{est.estimator}</strong> (ATE:{' '}
                    {est.ate.estimate !== null ? est.ate.estimate.toFixed(4) : 'N/A'})
                  </span>
                </label>
              ))}
            </div>
            <div className="cif-form-grid">
              <label className="cif-field">
                <span>Practical Difference Threshold</span>
                <input
                  type="number"
                  step="0.05"
                  value={practicalDiffThresh}
                  onChange={(e) => setPracticalDiffThresh(e.target.value)}
                />
              </label>
            </div>
            <button
              type="button"
              className="cif-btn cif-btn-secondary"
              disabled={busy || selectedEstIds.length < 2}
              onClick={() =>
                void executeCheck(() =>
                  cifApi.runEstimatorRobustness({
                    estimation_ids: selectedEstIds,
                    practical_difference_threshold: Number(practicalDiffThresh) || 0.25,
                  })
                )
              }
            >
              Compare Selected Estimators ({selectedEstIds.length})
            </button>
          </section>
        </div>
      )}

      {/* TAB 4: GRAPH & SPECIFICATION */}
      {activeTab === 'graph_spec' && (
        <div className="cif-stack">
          <section className="cif-card">
            <h3>1. Graph &amp; CPDAG Admissible-Orientation Robustness</h3>
            <div className="cif-form-grid">
              <label className="cif-field">
                <span>Candidate Graph (Stage 4/5)</span>
                <select
                  value={selectedGraphId}
                  onChange={(e) => setSelectedGraphId(e.target.value)}
                >
                  <option value="">-- Select candidate graph --</option>
                  {discoveryResults.map((d) => (
                    <option key={d.candidate_graph.graph_id} value={d.candidate_graph.graph_id}>
                      {d.candidate_graph.graph_id} · {d.candidate_graph.structure_type}
                    </option>
                  ))}
                </select>
              </label>
              <label className="cif-field">
                <span>Dataset</span>
                <select
                  value={selectedDatasetId}
                  onChange={(e) => setSelectedDatasetId(e.target.value)}
                >
                  <option value="">-- Select dataset --</option>
                  {datasets.map((ds) => (
                    <option key={ds.dataset_id} value={ds.dataset_id}>
                      {ds.name} ({ds.dataset_id})
                    </option>
                  ))}
                </select>
              </label>
              <label className="cif-field">
                <span>Treatment Column</span>
                <input
                  type="text"
                  value={graphTreatment}
                  onChange={(e) => setGraphTreatment(e.target.value)}
                />
              </label>
              <label className="cif-field">
                <span>Outcome Column</span>
                <input
                  type="text"
                  value={graphOutcome}
                  onChange={(e) => setGraphOutcome(e.target.value)}
                />
              </label>
              <label className="cif-field">
                <span>Max Orientations Safe Limit (1–64)</span>
                <input
                  type="number"
                  min={1}
                  max={64}
                  value={maxOrientations}
                  onChange={(e) => setMaxOrientations(e.target.value)}
                />
              </label>
            </div>
            <button
              type="button"
              className="cif-btn cif-btn-primary"
              disabled={busy || !selectedGraphId || !selectedDatasetId}
              onClick={() =>
                void executeCheck(() =>
                  cifApi.runGraphRobustness({
                    graph_id: selectedGraphId,
                    dataset_id: selectedDatasetId,
                    treatment: graphTreatment.trim(),
                    outcome: graphOutcome.trim(),
                    max_orientations: Number(maxOrientations) || 16,
                    reestimate_effects: true,
                    random_seed: Number(randomSeed) || 42,
                  })
                )
              }
            >
              Evaluate CPDAG Orientation Robustness
            </button>
          </section>

          <section className="cif-card">
            <h3>2. Specification &amp; Data-Support Robustness (Zero Cherry-Picking)</h3>
            <div className="cif-form-grid">
              <label className="cif-field">
                <span>Stage 7 Causal Estimation Artifact</span>
                <select
                  value={selectedEstimationId}
                  onChange={(e) => setSelectedEstimationId(e.target.value)}
                >
                  <option value="">-- Select estimation artifact --</option>
                  {estimations.map((est) => (
                    <option key={est.estimation_id} value={est.estimation_id}>
                      {est.estimation_id} · {est.estimator}
                    </option>
                  ))}
                </select>
              </label>
            </div>
            <button
              type="button"
              className="cif-btn cif-btn-secondary"
              disabled={busy || !selectedEstimationId}
              onClick={() =>
                void executeCheck(() =>
                  cifApi.runSpecificationRobustness({
                    estimation_id: selectedEstimationId,
                    random_seed: Number(randomSeed) || 42,
                  })
                )
              }
            >
              Run Specification Robustness Suite
            </button>
          </section>
        </div>
      )}

      {/* TAB 5: INTEGRATED ASSESSMENT */}
      {activeTab === 'integrated' && (
        <section className="cif-card">
          <h3>Integrated Multi-Dimensional Evidence Assessment (Stages 4–10 → Stage 11 Gate)</h3>
          <p className="cif-muted">
            Combines refutations, unmeasured-confounding sensitivity, adjustment-set robustness, estimator
            comparison, graph orientation robustness, specification checks, and Stage 10 reliability signals
            under transparent worst-case precedence rules.
          </p>
          <div className="cif-form-grid">
            <label className="cif-field">
              <span>Primary Stage 7 Estimation</span>
              <select
                value={selectedEstimationId}
                onChange={(e) => setSelectedEstimationId(e.target.value)}
              >
                <option value="">-- None --</option>
                {estimations.map((est) => (
                  <option key={est.estimation_id} value={est.estimation_id}>
                    {est.estimation_id} · {est.estimator}
                  </option>
                ))}
              </select>
            </label>
            <label className="cif-field">
              <span>Stage 6 Identification (optional)</span>
              <select
                value={selectedIdentificationId}
                onChange={(e) => setSelectedIdentificationId(e.target.value)}
              >
                <option value="">-- None --</option>
                {identifications.map((id) => (
                  <option key={id.identification_id} value={id.identification_id}>
                    {id.identification_id} · {id.status}
                  </option>
                ))}
              </select>
            </label>
            <label className="cif-field">
              <span>Stage 4/5 Candidate Graph (optional)</span>
              <select value={selectedGraphId} onChange={(e) => setSelectedGraphId(e.target.value)}>
                <option value="">-- None --</option>
                {discoveryResults.map((d) => (
                  <option key={d.candidate_graph.graph_id} value={d.candidate_graph.graph_id}>
                    {d.candidate_graph.graph_id} ({d.candidate_graph.structure_type})
                  </option>
                ))}
              </select>
            </label>
            <label className="cif-field">
              <span>Stage 10 Reliability Assessment (propagates critical failures)</span>
              <select
                value={selectedReliabilityId}
                onChange={(e) => setSelectedReliabilityId(e.target.value)}
              >
                <option value="">-- None --</option>
                {reliabilityHistory.map((r) => (
                  <option key={r.reliability_id} value={r.reliability_id}>
                    {r.reliability_id} · {r.overall_status}
                  </option>
                ))}
              </select>
            </label>
          </div>

          <button
            type="button"
            className="cif-btn cif-btn-primary"
            disabled={
              busy ||
              (!selectedEstimationId &&
                !selectedIdentificationId &&
                !selectedGraphId &&
                !selectedReliabilityId)
            }
            onClick={() =>
              void executeCheck(() =>
                cifApi.evaluateIntegratedEvidence({
                  estimation_id: selectedEstimationId || null,
                  estimation_ids: selectedEstIds.length >= 2 ? selectedEstIds : null,
                  identification_id: selectedIdentificationId || null,
                  graph_id: selectedGraphId || null,
                  reliability_id: selectedReliabilityId || null,
                  practical_effect_threshold: Number(practicalThreshold) || 0,
                  random_seed: Number(randomSeed) || 42,
                })
              )
            }
          >
            Run Integrated Evidence Assessment
          </button>
        </section>
      )}

      {/* TAB 6: HISTORY */}
      {activeTab === 'history' && (
        <section className="cif-card">
          <h3>Stored Immutable Stage 11 Evidence Artifacts</h3>
          {history.length === 0 ? (
            <p className="cif-muted">
              No Stage 11 evidence evaluations have been executed yet. Run any refutation, sensitivity,
              or integrated assessment above.
            </p>
          ) : (
            <div className="cif-table-wrap">
              <table className="cif-table">
                <thead>
                  <tr>
                    <th>Evidence ID</th>
                    <th>Type</th>
                    <th>Overall Status</th>
                    <th>Failed</th>
                    <th>Warnings</th>
                    <th>Evaluated At</th>
                    <th>Action</th>
                  </tr>
                </thead>
                <tbody>
                  {history.map((item) => (
                    <tr key={item.evidence_id}>
                      <td className="cif-mono">{item.evidence_id}</td>
                      <td>{item.evaluation_type}</td>
                      <td>
                        <span className={`cif-badge ${evidenceBadgeClass(item.overall_status)}`}>
                          {item.overall_status}
                        </span>
                      </td>
                      <td>{item.failed_test_count}</td>
                      <td>{item.warning_count}</td>
                      <td>{new Date(item.evaluated_at).toLocaleString()}</td>
                      <td>
                        <button
                          type="button"
                          className="cif-btn cif-btn-secondary"
                          onClick={() => void inspectHistoryItem(item.evidence_id)}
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

      {/* ACTIVE RESULT DISPLAY */}
      {activeResult && (
        <section className="cif-card" aria-label="Evidence Result Inspector">
          <div className="cif-section-header">
            <div>
              <h3>
                <CheckCircle2 size={18} /> Evidence Result: <span className="cif-mono">{activeResult.evidence_id}</span>
              </h3>
              <p className="cif-muted">{activeResult.summary}</p>
            </div>
            <span className={`cif-badge ${evidenceBadgeClass(activeResult.overall_status)}`}>
              {activeResult.overall_status}
            </span>
          </div>

          <div className="cif-meta-grid">
            <div>
              <strong>Evaluation Type:</strong> {activeResult.evaluation_type}
            </div>
            <div>
              <strong>Epistemic Status:</strong> {activeResult.epistemic_status}
            </div>
            <div>
              <strong>Random Seed:</strong> {activeResult.random_seed ?? 'N/A'}
            </div>
            <div>
              <strong>Duration:</strong> {activeResult.execution_duration_ms} ms
            </div>
          </div>

          <p className="cif-muted" style={{ marginTop: '0.5rem' }}>
            <strong>Rule Basis:</strong> {activeResult.assessment_rule}
          </p>

          {/* Visualizations */}
          {sensitivityPlot && (
            <div style={{ marginTop: '1rem' }}>
              <PlotlyChart
                title="Omitted-Variable Bias Sensitivity Curve (Equal Partial R²)"
                data={sensitivityPlot.data}
                layout={sensitivityPlot.layout}
                height={340}
              />
            </div>
          )}
          {rosenbaumPlot && (
            <div style={{ marginTop: '1rem' }}>
              <PlotlyChart
                title="Rosenbaum Matched-Pair Sensitivity Bounds across Γ"
                data={rosenbaumPlot.data}
                layout={rosenbaumPlot.layout}
                height={340}
              />
            </div>
          )}
          {comparisonPlot && (
            <div style={{ marginTop: '1rem' }}>
              <PlotlyChart
                title={comparisonPlot.layout.title.text}
                data={comparisonPlot.data}
                layout={comparisonPlot.layout}
                height={320}
              />
            </div>
          )}

          {/* Individual Dimension Findings Table */}
          <h4 style={{ marginTop: '1.25rem' }}>
            <BarChart3 size={16} /> Dimensional Evidence Findings ({activeResult.findings.length})
          </h4>
          <div className="cif-table-wrap">
            <table className="cif-table">
              <thead>
                <tr>
                  <th>Dimension</th>
                  <th>Method</th>
                  <th>Status</th>
                  <th>Severity</th>
                  <th>Interpretation</th>
                </tr>
              </thead>
              <tbody>
                {activeResult.findings.map((f, idx) => (
                  <tr key={`${f.dimension}-${idx}`}>
                    <td>{f.dimension}</td>
                    <td className="cif-mono">{f.test_or_method}</td>
                    <td>
                      <span className={`cif-badge ${evidenceBadgeClass(f.status)}`}>{f.status}</span>
                    </td>
                    <td>{f.severity}</td>
                    <td>{f.interpretation}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>

          {/* Diagnostics, Missing Dimensions & Stage 10 Warnings */}
          <div className="cif-two-col" style={{ marginTop: '1rem' }}>
            <div>
              <h4>
                <Layers size={15} /> Diagnostics &amp; Missing Dimensions
              </h4>
              <p>
                <strong>Evaluated:</strong>{' '}
                {activeResult.diagnostics.dimensions_evaluated.join(', ') || 'None'}
              </p>
              <p>
                <strong>Not Evaluated (never treated as passing):</strong>{' '}
                {activeResult.diagnostics.dimensions_missing.join(', ') || 'None'}
              </p>
              {activeResult.diagnostics.stage10_reliability_warnings_propagated.length > 0 && (
                <div className="cif-alert cif-alert-error" style={{ marginTop: '0.5rem' }}>
                  <strong>Stage 10 Reliability Warnings Propagated:</strong>
                  <ul>
                    {activeResult.diagnostics.stage10_reliability_warnings_propagated.map((w, i) => (
                      <li key={i}>{w}</li>
                    ))}
                  </ul>
                </div>
              )}
            </div>
            <div>
              <h4>Assumptions, Limitations &amp; Epistemic Provenance</h4>
              <p className="cif-muted">{activeResult.epistemic_disclaimer}</p>
              <p className="cif-mono" style={{ fontSize: '0.8rem', marginTop: '0.4rem' }}>
                Artifact: {activeResult.storage_path}
              </p>
            </div>
          </div>
        </section>
      )}
    </div>
  );
}
