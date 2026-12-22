import { useMemo, useState } from 'react';
import {
  AlertTriangle,
  BarChart3,
  CheckCircle2,
  GitBranch,
  History,
  Layers,
  ShieldAlert,
  Sliders,
  Sparkles,
} from 'lucide-react';
import { AdaptiveGuidanceBanner } from '../components/AdaptiveGuidanceBanner';
import { PlotlyChart } from '../components/PlotlyChart';
import { cifApi } from '../services/api';
import type {
  CounterfactualRunSummary,
  DiscoveryResultRecord,
  EstimationResultRecord,
  ExplainabilityMethodDescriptor,
  ExplainabilityMethodId,
  ExplanationResultRecord,
  ExplanationSummary,
  IdentificationResultRecord,
  PredictiveComparisonReport,
  SCMModelRecord,
  TrainedModelMetadata,
} from '../types/cif';

interface ExplainabilityPageProps {
  methods: ExplainabilityMethodDescriptor[];
  models: TrainedModelMetadata[];
  discoveryResults: DiscoveryResultRecord[];
  identifications: IdentificationResultRecord[];
  estimations: EstimationResultRecord[];
  scms: SCMModelRecord[];
  counterfactualRuns: CounterfactualRunSummary[];
  history: ExplanationSummary[];
  onDataUpdated: () => Promise<void>;
}

type WorkspaceTab = 'predictive' | 'causal_artifacts' | 'pathways_mediation' | 'interventions_cf' | 'history';

const PREDICTIVE_GLOBAL_METHODS: ExplainabilityMethodId[] = [
  'permutation_importance',
  'model_coefficients',
  'tree_feature_importance',
  'shap_linear_exact',
  'shap_interventional_sampling',
];

const PREDICTIVE_LOCAL_METHODS: ExplainabilityMethodId[] = [
  'shap_linear_exact',
  'shap_interventional_sampling',
  'local_linear_decomposition',
];

export function ExplainabilityPage({
  methods,
  models,
  discoveryResults,
  identifications,
  estimations,
  scms,
  counterfactualRuns,
  history,
  onDataUpdated,
}: ExplainabilityPageProps) {
  const [activeTab, setActiveTab] = useState<WorkspaceTab>('predictive');

  // Predictive attribution state
  const [selectedModelId, setSelectedModelId] = useState<string>(models[0]?.model_id ?? '');
  const [predScope, setPredScope] = useState<'global' | 'local'>('global');
  const [predMethod, setPredMethod] = useState<ExplainabilityMethodId>('permutation_importance');
  const [localRowIndex, setLocalRowIndex] = useState<string>('0');
  const [randomSeed, setRandomSeed] = useState<string>('42');
  const [compareIds, setCompareIds] = useState<string[]>([]);
  const [comparisonReport, setComparisonReport] = useState<PredictiveComparisonReport | null>(null);

  // Causal graph / identification / effect state
  const [selectedGraphId, setSelectedGraphId] = useState<string>(discoveryResults[0]?.graph_id ?? '');
  const [graphTreatment, setGraphTreatment] = useState<string>('');
  const [graphOutcome, setGraphOutcome] = useState<string>('');
  const [selectedIdentificationId, setSelectedIdentificationId] = useState<string>(
    identifications[0]?.identification_id ?? ''
  );
  const [selectedEstimationId, setSelectedEstimationId] = useState<string>(
    estimations[0]?.estimation_id ?? ''
  );

  // SCM pathway & mediation state
  const [selectedScmId, setSelectedScmId] = useState<string>(scms[0]?.scm_id ?? '');
  const [scmTreatment, setScmTreatment] = useState<string>('');
  const [scmOutcome, setScmOutcome] = useState<string>('');
  const [mediatorsInput, setMediatorsInput] = useState<string>('');
  const [assumeSequentialIgnorability, setAssumeSequentialIgnorability] = useState<boolean>(false);

  // Stage 8 intervention / counterfactual state
  const interventionRuns = useMemo(
    () => counterfactualRuns.filter((r) => r.run_type === 'intervention'),
    [counterfactualRuns]
  );
  const individualCfRuns = useMemo(
    () => counterfactualRuns.filter((r) => r.run_type === 'counterfactual'),
    [counterfactualRuns]
  );
  const [selectedInterventionRunId, setSelectedInterventionRunId] = useState<string>(
    interventionRuns[0]?.run_id ?? ''
  );
  const [selectedCfRunId, setSelectedCfRunId] = useState<string>(
    individualCfRuns[0]?.run_id ?? ''
  );
  const [redactExogenous, setRedactExogenous] = useState<boolean>(true);

  // Active explanation result + feedback state
  const [activeResult, setActiveResult] = useState<ExplanationResultRecord | null>(null);
  const [busy, setBusy] = useState<boolean>(false);
  const [errorMessage, setErrorMessage] = useState<string | null>(null);

  const resolvedModelId = selectedModelId || models[0]?.model_id || '';
  const resolvedGraphId = selectedGraphId || discoveryResults[0]?.graph_id || '';
  const resolvedIdId = selectedIdentificationId || identifications[0]?.identification_id || '';
  const resolvedEstId = selectedEstimationId || estimations[0]?.estimation_id || '';
  const resolvedScmId = selectedScmId || scms[0]?.scm_id || '';
  const resolvedIntRunId = selectedInterventionRunId || interventionRuns[0]?.run_id || '';
  const resolvedCfRunId = selectedCfRunId || individualCfRuns[0]?.run_id || '';

  const selectedScm = useMemo(
    () => scms.find((s) => s.scm_id === resolvedScmId) ?? null,
    [scms, resolvedScmId]
  );

  const runAction = async (fn: () => Promise<ExplanationResultRecord>) => {
    setBusy(true);
    setErrorMessage(null);
    try {
      const res = await fn();
      setActiveResult(res);
      await onDataUpdated();
    } catch (err) {
      setErrorMessage(err instanceof Error ? err.message : 'Explainability execution refused or failed.');
    } finally {
      setBusy(false);
    }
  };

  const handlePredictiveSubmit = async () => {
    if (!resolvedModelId) {
      setErrorMessage('Select a trained Stage 3 predictive model first.');
      return;
    }
    const seed = Number.parseInt(randomSeed, 10) || 42;
    if (predScope === 'global') {
      await runAction(() =>
        cifApi.explainPredictiveGlobal({
          model_id: resolvedModelId,
          method: predMethod,
          random_seed: seed,
        })
      );
    } else {
      await runAction(() =>
        cifApi.explainPredictiveLocal({
          model_id: resolvedModelId,
          method: predMethod,
          dataset_row_index: Number.parseInt(localRowIndex, 10) || 0,
          random_seed: seed,
        })
      );
    }
  };

  const handleComparePredictive = async () => {
    if (compareIds.length < 2) {
      setErrorMessage('Select at least 2 stored predictive explanations in History to compare.');
      return;
    }
    setBusy(true);
    setErrorMessage(null);
    try {
      const report = await cifApi.comparePredictiveExplanations(compareIds);
      setComparisonReport(report);
    } catch (err) {
      setErrorMessage(err instanceof Error ? err.message : 'Comparison failed.');
    } finally {
      setBusy(false);
    }
  };

  const handleLoadHistoryItem = async (explanationId: string) => {
    setBusy(true);
    setErrorMessage(null);
    try {
      const full = await cifApi.getExplanationResult(explanationId);
      setActiveResult(full);
    } catch (err) {
      setErrorMessage(err instanceof Error ? err.message : 'Failed to load explanation.');
    } finally {
      setBusy(false);
    }
  };

  const toggleCompareId = (id: string) => {
    setCompareIds((prev) => (prev.includes(id) ? prev.filter((x) => x !== id) : [...prev, id]));
  };

  const attributionChartData = useMemo(() => {
    if (!activeResult || activeResult.feature_attributions.length === 0) return [];
    const sorted = [...activeResult.feature_attributions].slice(0, 15).reverse();
    return [
      {
        type: 'bar',
        orientation: 'h',
        x: sorted.map((a) => a.attribution_value),
        y: sorted.map((a) => a.feature),
        marker: {
          color: sorted.map((a) => (a.attribution_value >= 0 ? '#38bdf8' : '#f59e0b')),
        },
        name: 'Associational Attribution',
      },
    ];
  }, [activeResult]);

  const pathwayChartData = useMemo(() => {
    if (!activeResult || activeResult.pathways.length === 0) return [];
    const quantitative = activeResult.pathways.filter((p) => p.path_contribution !== null);
    if (quantitative.length === 0) return [];
    return [
      {
        type: 'bar',
        orientation: 'h',
        x: quantitative.map((p) => p.path_contribution),
        y: quantitative.map((p) => p.path_display),
        marker: {
          color: quantitative.map((p) => (p.pathway_type === 'direct' ? '#22c55e' : '#818cf8')),
        },
        name: 'Linear SCM Pathway Contribution',
      },
    ];
  }, [activeResult]);

  return (
    <div className="cif-page">
      <div className="cif-page-header">
        <div>
          <h2>Explainability Engine</h2>
          <p>
            Generate epistemically separated explanations across predictive models (strictly
            associational attributions) and causal graphs, identifications, effect estimates, SCM
            pathways, mediation, interventions, and individual counterfactuals.
          </p>
        </div>
        <div className="cif-header-badges" style={{ display: 'flex', gap: '0.5rem', flexWrap: 'wrap' }}>
          <span className="cif-badge cif-badge-burgundy">
            <Sparkles size={13} /> {methods.length} Registered Methods
          </span>
          <span className="cif-badge cif-badge-amber">
            <ShieldAlert size={13} /> Feature Importance ≠ Causality
          </span>
        </div>
      </div>

      {/* Epistemic Guardrail Banner */}
      <div className="cif-alert cif-alert-info" role="note">
        <ShieldAlert size={18} />
        <div>
          <strong>Epistemic Separation Policy:</strong> Predictive attributions (SHAP, permutation
          importance, model coefficients) explain <em>associational model output reliance only</em>.
          Causal pathway, mediation, intervention, and counterfactual explanations remain strictly
          conditional on declared graph and structural assumptions.
        </div>
      </div>

      <AdaptiveGuidanceBanner
        datasetId={models[0]?.dataset_id ?? estimations[0]?.dataset_id ?? scms[0]?.dataset_id ?? discoveryResults[0]?.dataset_id}
        workspaceId="explainability_reliability"
      />

      {/* Workspace Tabs */}
      <div className="cif-tabs" role="tablist" aria-label="Explainability Modes">
        <button
          type="button"
          role="tab"
          aria-selected={activeTab === 'predictive'}
          className={`cif-tab-btn ${activeTab === 'predictive' ? 'active' : ''}`}
          onClick={() => setActiveTab('predictive')}
        >
          <BarChart3 size={15} /> Predictive Attribution (Associational)
        </button>
        <button
          type="button"
          role="tab"
          aria-selected={activeTab === 'causal_artifacts'}
          className={`cif-tab-btn ${activeTab === 'causal_artifacts' ? 'active' : ''}`}
          onClick={() => setActiveTab('causal_artifacts')}
        >
          <GitBranch size={15} /> Graph, Identification &amp; Effects
        </button>
        <button
          type="button"
          role="tab"
          aria-selected={activeTab === 'pathways_mediation'}
          className={`cif-tab-btn ${activeTab === 'pathways_mediation' ? 'active' : ''}`}
          onClick={() => setActiveTab('pathways_mediation')}
        >
          <Layers size={15} /> SCM Pathways &amp; Mediation
        </button>
        <button
          type="button"
          role="tab"
          aria-selected={activeTab === 'interventions_cf'}
          className={`cif-tab-btn ${activeTab === 'interventions_cf' ? 'active' : ''}`}
          onClick={() => setActiveTab('interventions_cf')}
        >
          <Sliders size={15} /> Interventions &amp; Counterfactuals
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

      {errorMessage && (
        <div className="cif-alert cif-alert-error" role="alert">
          <AlertTriangle size={18} />
          <div>
            <strong>Explanation Refused / Error:</strong> {errorMessage}
          </div>
        </div>
      )}

      {/* TAB 1: Predictive Attribution */}
      {activeTab === 'predictive' && (
        <section className="cif-card" aria-label="Predictive Associational Explainability">
          <div className="cif-card-header">
            <h3>Predictive Feature Attribution (ASSOCIATIONAL ONLY — NOT CAUSAL)</h3>
            <span className="cif-badge cif-badge-amber">epistemic_status: associational_only</span>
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
              <span>Explanation Scope</span>
              <select
                aria-label="Explanation Scope"
                value={predScope}
                onChange={(e) => {
                  const next = e.target.value as 'global' | 'local';
                  setPredScope(next);
                  setPredMethod(
                    next === 'global' ? 'permutation_importance' : 'shap_interventional_sampling'
                  );
                }}
              >
                <option value="global">Global Feature Importance</option>
                <option value="local">Local Single-Prediction Attribution</option>
              </select>
            </label>

            <label className="cif-field">
              <span>Attribution Method</span>
              <select
                aria-label="Attribution Method"
                value={predMethod}
                onChange={(e) => setPredMethod(e.target.value as ExplainabilityMethodId)}
              >
                {(predScope === 'global'
                  ? PREDICTIVE_GLOBAL_METHODS
                  : PREDICTIVE_LOCAL_METHODS
                ).map((mid) => (
                  <option key={mid} value={mid}>
                    {mid}
                  </option>
                ))}
              </select>
            </label>

            {predScope === 'local' && (
              <label className="cif-field">
                <span>Dataset Row Index</span>
                <input
                  type="number"
                  min={0}
                  step={1}
                  value={localRowIndex}
                  onChange={(e) => setLocalRowIndex(e.target.value)}
                />
              </label>
            )}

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
              onClick={() => void handlePredictiveSubmit()}
            >
              {busy ? 'Computing Associational Attribution...' : 'Run Predictive Explanation'}
            </button>
          </div>
        </section>
      )}

      {/* TAB 2: Causal Graph, Identification & Effect */}
      {activeTab === 'causal_artifacts' && (
        <div className="cif-grid-2">
          <section className="cif-card" aria-label="Candidate Causal Graph Explanation">
            <div className="cif-card-header">
              <h3>Candidate Causal Graph Inspection (Stages 4–5)</h3>
              <span className="cif-badge cif-badge-blue">Candidate Graph</span>
            </div>
            <div className="cif-form-grid">
              <label className="cif-field">
                <span>Candidate Graph</span>
                <select
                  aria-label="Candidate Graph"
                  value={resolvedGraphId}
                  onChange={(e) => setSelectedGraphId(e.target.value)}
                >
                  {discoveryResults.length === 0 && <option value="">No discovered graphs</option>}
                  {discoveryResults.map((r) => (
                    <option key={r.graph_id} value={r.graph_id}>
                      {r.graph_id} ({r.algorithm})
                    </option>
                  ))}
                </select>
              </label>
              <label className="cif-field">
                <span>Treatment Variable (Optional)</span>
                <input
                  type="text"
                  placeholder="e.g. T"
                  value={graphTreatment}
                  onChange={(e) => setGraphTreatment(e.target.value)}
                />
              </label>
              <label className="cif-field">
                <span>Outcome Variable (Optional)</span>
                <input
                  type="text"
                  placeholder="e.g. Y"
                  value={graphOutcome}
                  onChange={(e) => setGraphOutcome(e.target.value)}
                />
              </label>
            </div>
            <div className="cif-actions">
              <button
                type="button"
                className="cif-btn cif-btn-primary"
                disabled={busy || !resolvedGraphId}
                onClick={() =>
                  void runAction(() =>
                    cifApi.explainCausalGraph({
                      graph_id: resolvedGraphId,
                      treatment: graphTreatment.trim() || null,
                      outcome: graphOutcome.trim() || null,
                    })
                  )
                }
              >
                Explain Candidate Graph
              </button>
            </div>
          </section>

          <section className="cif-card" aria-label="Stage 6 Identification & Stage 7 Effect Explanations">
            <div className="cif-card-header">
              <h3>Identification (Stage 6) &amp; Effect Estimation (Stage 7)</h3>
              <span className="cif-badge cif-badge-blue">Assumption-Dependent</span>
            </div>
            <div className="cif-form-grid">
              <label className="cif-field">
                <span>Stage 6 Identification Result</span>
                <select
                  aria-label="Identification Result"
                  value={resolvedIdId}
                  onChange={(e) => setSelectedIdentificationId(e.target.value)}
                >
                  {identifications.length === 0 && <option value="">No identification results</option>}
                  {identifications.map((id) => (
                    <option key={id.identification_id} value={id.identification_id}>
                      {id.identification_id} ({id.treatment} → {id.outcome} · {id.method})
                    </option>
                  ))}
                </select>
              </label>
              <div className="cif-actions">
                <button
                  type="button"
                  className="cif-btn cif-btn-secondary"
                  disabled={busy || !resolvedIdId}
                  onClick={() =>
                    void runAction(() => cifApi.explainCausalIdentification(resolvedIdId))
                  }
                >
                  Explain Adjustment Set &amp; Identifiability
                </button>
              </div>

              <label className="cif-field">
                <span>Stage 7 Effect Estimation Result</span>
                <select
                  aria-label="Estimation Result"
                  value={resolvedEstId}
                  onChange={(e) => setSelectedEstimationId(e.target.value)}
                >
                  {estimations.length === 0 && <option value="">No estimation results</option>}
                  {estimations.map((est) => (
                    <option key={est.estimation_id} value={est.estimation_id}>
                      {est.estimation_id} ({est.estimator} · {est.treatment} → {est.outcome})
                    </option>
                  ))}
                </select>
              </label>
              <div className="cif-actions">
                <button
                  type="button"
                  className="cif-btn cif-btn-primary"
                  disabled={busy || !resolvedEstId}
                  onClick={() => void runAction(() => cifApi.explainCausalEffect(resolvedEstId))}
                >
                  Explain Causal Effect Estimate
                </button>
              </div>
            </div>
          </section>
        </div>
      )}

      {/* TAB 3: SCM Pathways & Mediation */}
      {activeTab === 'pathways_mediation' && (
        <section className="cif-card" aria-label="SCM Pathways and Mediation Decomposition">
          <div className="cif-card-header">
            <h3>Linear SCM Pathway &amp; Mediation Decomposition (Stage 8 → Stage 9)</h3>
            <span className="cif-badge cif-badge-blue">Structural Linear ANM</span>
          </div>
          <div className="cif-form-grid">
            <label className="cif-field">
              <span>Fitted Stage 8 SCM</span>
              <select
                aria-label="Fitted SCM"
                value={resolvedScmId}
                onChange={(e) => setSelectedScmId(e.target.value)}
              >
                {scms.length === 0 && <option value="">No fitted SCMs available</option>}
                {scms.map((s) => (
                  <option key={s.scm_id} value={s.scm_id}>
                    {s.scm_id} ({s.topological_order.join(' → ')})
                  </option>
                ))}
              </select>
            </label>

            <label className="cif-field">
              <span>Treatment Variable</span>
              <input
                type="text"
                aria-label="SCM Treatment"
                placeholder={selectedScm?.topological_order[0] ?? 'e.g. T'}
                value={scmTreatment}
                onChange={(e) => setScmTreatment(e.target.value)}
              />
            </label>

            <label className="cif-field">
              <span>Outcome Variable</span>
              <input
                type="text"
                aria-label="SCM Outcome"
                placeholder={
                  selectedScm?.topological_order[selectedScm.topological_order.length - 1] ?? 'e.g. Y'
                }
                value={scmOutcome}
                onChange={(e) => setScmOutcome(e.target.value)}
              />
            </label>

            <label className="cif-field">
              <span>Mediators (Comma-separated, optional)</span>
              <input
                type="text"
                placeholder="e.g. M"
                value={mediatorsInput}
                onChange={(e) => setMediatorsInput(e.target.value)}
              />
            </label>
          </div>

          <label className="cif-checkbox-row">
            <input
              type="checkbox"
              checked={assumeSequentialIgnorability}
              onChange={(e) => setAssumeSequentialIgnorability(e.target.checked)}
            />
            <span>
              Declare Sequential Ignorability assumption (when unchecked, CIF reports descriptive
              candidate-pathway decomposition only)
            </span>
          </label>

          <div className="cif-actions">
            <button
              type="button"
              className="cif-btn cif-btn-primary"
              disabled={busy || !resolvedScmId || !scmTreatment.trim() || !scmOutcome.trim()}
              onClick={() =>
                void runAction(() =>
                  cifApi.explainCausalPathways({
                    scm_id: resolvedScmId,
                    treatment: scmTreatment.trim(),
                    outcome: scmOutcome.trim(),
                  })
                )
              }
            >
              Decompose SCM Pathways
            </button>
            <button
              type="button"
              className="cif-btn cif-btn-secondary"
              disabled={busy || !resolvedScmId || !scmTreatment.trim() || !scmOutcome.trim()}
              onClick={() =>
                void runAction(() =>
                  cifApi.explainCausalMediation({
                    scm_id: resolvedScmId,
                    treatment: scmTreatment.trim(),
                    outcome: scmOutcome.trim(),
                    mediators: mediatorsInput.trim()
                      ? mediatorsInput
                          .split(',')
                          .map((s) => s.trim())
                          .filter(Boolean)
                      : null,
                    assume_sequential_ignorability: assumeSequentialIgnorability,
                  })
                )
              }
            >
              Run Mediation Explanation
            </button>
          </div>
        </section>
      )}

      {/* TAB 4: Interventions & Counterfactuals */}
      {activeTab === 'interventions_cf' && (
        <div className="cif-grid-2">
          <section className="cif-card" aria-label="Stage 8 Intervention Explanation">
            <div className="cif-card-header">
              <h3>Population Intervention Mechanism (Rung 2 · do-operator)</h3>
              <span className="cif-badge cif-badge-blue">Population Level</span>
            </div>
            <label className="cif-field">
              <span>Stage 8 Intervention Run</span>
              <select
                aria-label="Intervention Run"
                value={resolvedIntRunId}
                onChange={(e) => setSelectedInterventionRunId(e.target.value)}
              >
                {interventionRuns.length === 0 && <option value="">No intervention runs</option>}
                {interventionRuns.map((r) => (
                  <option key={r.run_id} value={r.run_id}>
                    {r.run_id} ({r.target_outcome} · {JSON.stringify(r.interventions)})
                  </option>
                ))}
              </select>
            </label>
            <div className="cif-actions">
              <button
                type="button"
                className="cif-btn cif-btn-primary"
                disabled={busy || !resolvedIntRunId}
                onClick={() => void runAction(() => cifApi.explainIntervention(resolvedIntRunId))}
              >
                Explain Intervention Mechanism
              </button>
            </div>
          </section>

          <section className="cif-card" aria-label="Stage 8 Individual Counterfactual Explanation">
            <div className="cif-card-header">
              <h3>Individual Counterfactual (Rung 3 · Abduction-Action-Prediction)</h3>
              <span className="cif-badge cif-badge-amber">Unobserved Alternative</span>
            </div>
            <label className="cif-field">
              <span>Stage 8 Individual Counterfactual Run</span>
              <select
                aria-label="Counterfactual Run"
                value={resolvedCfRunId}
                onChange={(e) => setSelectedCfRunId(e.target.value)}
              >
                {individualCfRuns.length === 0 && <option value="">No counterfactual runs</option>}
                {individualCfRuns.map((r) => (
                  <option key={r.run_id} value={r.run_id}>
                    {r.run_id} ({r.target_outcome} · {JSON.stringify(r.interventions)})
                  </option>
                ))}
              </select>
            </label>
            <label className="cif-checkbox-row">
              <input
                type="checkbox"
                checked={redactExogenous}
                onChange={(e) => setRedactExogenous(e.target.checked)}
              />
              <span>Redact raw unit-level exogenous residuals (show magnitude summary only)</span>
            </label>
            <div className="cif-actions">
              <button
                type="button"
                className="cif-btn cif-btn-primary"
                disabled={busy || !resolvedCfRunId}
                onClick={() =>
                  void runAction(() =>
                    cifApi.explainCounterfactual(resolvedCfRunId, redactExogenous)
                  )
                }
              >
                Explain Individual Counterfactual
              </button>
            </div>
          </section>
        </div>
      )}

      {/* TAB 5: History & Provenance */}
      {activeTab === 'history' && (
        <section className="cif-card" aria-label="Explanation History and Comparison">
          <div className="cif-card-header">
            <h3>Immutable Explanation History ({history.length})</h3>
            <button
              type="button"
              className="cif-btn cif-btn-secondary"
              disabled={busy || compareIds.length < 2}
              onClick={() => void handleComparePredictive()}
            >
              Compare Selected Predictive ({compareIds.length})
            </button>
          </div>
          {history.length === 0 ? (
            <p className="cif-muted">No Stage 9 explanations generated yet.</p>
          ) : (
            <div className="cif-table-wrap">
              <table className="cif-table">
                <thead>
                  <tr>
                    <th>Compare</th>
                    <th>ID</th>
                    <th>Type</th>
                    <th>Method</th>
                    <th>Epistemic Status</th>
                    <th>Source Artifact</th>
                    <th>Action</th>
                  </tr>
                </thead>
                <tbody>
                  {history.map((item) => {
                    const isPred =
                      item.explanation_type === 'predictive_global' ||
                      item.explanation_type === 'predictive_local';
                    return (
                      <tr key={item.explanation_id}>
                        <td>
                          {isPred && (
                            <input
                              type="checkbox"
                              aria-label={`Select ${item.explanation_id} for comparison`}
                              checked={compareIds.includes(item.explanation_id)}
                              onChange={() => toggleCompareId(item.explanation_id)}
                            />
                          )}
                        </td>
                        <td className="cif-mono">{item.explanation_id}</td>
                        <td>{item.explanation_type}</td>
                        <td className="cif-mono">{item.method}</td>
                        <td>
                          <span
                            className={`cif-badge ${
                              item.is_causal_claim ? 'cif-badge-blue' : 'cif-badge-amber'
                            }`}
                          >
                            {item.epistemic_status}
                          </span>
                        </td>
                        <td className="cif-mono">{item.source_artifact_id ?? '—'}</td>
                        <td>
                          <button
                            type="button"
                            className="cif-btn cif-btn-secondary"
                            onClick={() => void handleLoadHistoryItem(item.explanation_id)}
                          >
                            Inspect
                          </button>
                        </td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>
          )}

          {comparisonReport && (
            <div className="cif-alert cif-alert-info" style={{ marginTop: '1rem' }}>
              <CheckCircle2 size={18} />
              <div>
                <strong>Predictive Attribution Comparison:</strong> Top-3 Jaccard Overlap ={' '}
                {comparisonReport.top3_overlap_jaccard ?? 'N/A'}, Spearman Rank Correlation ={' '}
                {comparisonReport.spearman_rank_correlation ?? 'N/A'}.{' '}
                {comparisonReport.interpretation_note}
              </div>
            </div>
          )}
        </section>
      )}

      {/* ACTIVE EXPLANATION INSPECTOR */}
      {activeResult && (
        <section className="cif-card" aria-label="Active Explanation Inspector">
          <div className="cif-card-header">
            <div>
              <h3>
                {activeResult.method_display_name}{' '}
                <span className="cif-mono">({activeResult.explanation_id})</span>
              </h3>
              <p className="cif-muted">{activeResult.summary}</p>
            </div>
            <div className="cif-header-badges">
              <span
                className={`cif-badge ${
                  activeResult.is_causal_claim ? 'cif-badge-blue' : 'cif-badge-amber'
                }`}
              >
                {activeResult.is_causal_claim
                  ? `CAUSAL / STRUCTURAL · ${activeResult.epistemic_status}`
                  : 'ASSOCIATIONAL ONLY (NOT CAUSAL)'}
              </span>
              <span className="cif-badge cif-badge-slate">{activeResult.status}</span>
            </div>
          </div>

          <div className="cif-alert cif-alert-warning" style={{ marginBottom: '1rem' }}>
            <ShieldAlert size={16} />
            <div>{activeResult.epistemic_disclaimer}</div>
          </div>

          {attributionChartData.length > 0 && (
            <div style={{ marginBottom: '1.25rem' }}>
              <PlotlyChart
                title={`Associational Feature Attribution (${activeResult.method_display_name}) — NOT Causal`}
                data={attributionChartData}
                height={320}
              />
            </div>
          )}

          {pathwayChartData.length > 0 && (
            <div style={{ marginBottom: '1.25rem' }}>
              <PlotlyChart
                title={`Linear SCM Pathway Contributions (${activeResult.scm_id ?? ''}) — Assumption-Dependent`}
                data={pathwayChartData}
                height={280}
              />
            </div>
          )}

          {activeResult.pathways.length > 0 && (
            <div className="cif-table-wrap" style={{ marginBottom: '1rem' }}>
              <h4>Enumerated Pathways ({activeResult.pathways.length})</h4>
              <table className="cif-table">
                <thead>
                  <tr>
                    <th>Path</th>
                    <th>Type</th>
                    <th>Directed</th>
                    <th>Contribution</th>
                    <th>Note</th>
                  </tr>
                </thead>
                <tbody>
                  {activeResult.pathways.map((p) => (
                    <tr key={p.path_id}>
                      <td className="cif-mono">{p.path_display}</td>
                      <td>{p.pathway_type}</td>
                      <td>{p.is_fully_directed ? 'Yes' : 'No (Unresolved CPDAG)'}</td>
                      <td className="cif-mono">
                        {p.path_contribution !== null ? p.path_contribution.toFixed(4) : '—'}
                      </td>
                      <td>{p.note}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}

          {activeResult.warnings.length > 0 && (
            <div className="cif-alert cif-alert-warning" style={{ marginBottom: '1rem' }}>
              <AlertTriangle size={16} />
              <div>
                <strong>Warnings &amp; Diagnostics:</strong>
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
              <h4>Structured Breakdown</h4>
              <pre className="cif-code-block">
                {JSON.stringify(activeResult.structured_breakdown, null, 2)}
              </pre>
            </div>
            <div>
              <h4>Uncertainty, Diagnostics &amp; Provenance</h4>
              <pre className="cif-code-block">
                {JSON.stringify(
                  {
                    uncertainty: activeResult.uncertainty,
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
