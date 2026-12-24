import { useEffect, useMemo, useState } from 'react';
import {
  AlertTriangle,
  CheckCircle2,
  Compass,
  History,
  Play,
  ShieldAlert,
  XCircle,
} from 'lucide-react';
import { AdaptiveGuidanceBanner } from '../components/AdaptiveGuidanceBanner';
import {
  cifApi,
  extractValidationReportFromError,
  formatApiError,
} from '../services/api';
import type {
  CausalQuery,
  CausalQueryValidationReport,
  DatasetMetadata,
  DirectedEdgeSpec,
  DiscoveryResultRecord,
  EstimandType,
  IdentificationMethodDescriptor,
  IdentificationMethodId,
  IdentificationResultRecord,
  StagedDiscoveryConstraintDraft,
  StudyDesignType,
  TemporalTier,
} from '../types/cif';

interface CausalIdentificationPageProps {
  datasets: DatasetMetadata[];
  discoveryResults: DiscoveryResultRecord[];
  methods: IdentificationMethodDescriptor[];
  results: IdentificationResultRecord[];
  onIdentificationCompleted: (record: IdentificationResultRecord) => Promise<void>;
  onProceedToEstimation?: (identificationId: string) => void;
  onStageConstraintsForDiscovery?: (draft: StagedDiscoveryConstraintDraft) => void;
}

type IdTab = 'identify' | 'results' | 'history';
type ConstraintDraftKind =
  | 'forbid_forward'
  | 'forbid_reverse'
  | 'require_forward'
  | 'require_reverse'
  | 'tier_forward'
  | 'tier_reverse';

function formatAdjustmentSetList(sets: string[][]): string {
  if (!sets || sets.length === 0) return 'None (Not identifiable)';
  return sets.map((s) => (s.length === 0 ? '∅ (Empty Set)' : `[${s.join(', ')}]`)).join(', ');
}

export function CausalIdentificationPage({
  datasets,
  discoveryResults,
  methods,
  results,
  onIdentificationCompleted,
  onProceedToEstimation,
  onStageConstraintsForDiscovery,
}: CausalIdentificationPageProps) {
  const [activeTab, setActiveTab] = useState<IdTab>('identify');

  const latestDiscovery = discoveryResults[discoveryResults.length - 1] ?? null;
  const initialDatasetId =
    (latestDiscovery && datasets.some((d) => d.dataset_id === latestDiscovery.dataset_id)
      ? latestDiscovery.dataset_id
      : datasets[datasets.length - 1]?.dataset_id) ?? '';

  const [datasetId, setDatasetId] = useState<string>(initialDatasetId);
  const [graphId, setGraphId] = useState<string>(latestDiscovery?.graph_id ?? '');
  const [treatment, setTreatment] = useState<string>('');
  const [outcome, setOutcome] = useState<string>('');
  const [method, setMethod] = useState<IdentificationMethodId>('backdoor');
  const [estimandType, setEstimandType] = useState<EstimandType>('ATE');
  const [studyDesign, setStudyDesign] = useState<StudyDesignType>('observational');
  const [candidateInstruments, setCandidateInstruments] = useState<string>('');
  const [unobservedConfounders, setUnobservedConfounders] = useState<string>('');
  const [measurementLimitations, setMeasurementLimitations] = useState<string>('');
  const [evalCpdagOrientations, setEvalCpdagOrientations] = useState<boolean>(false);

  const [validating, setValidating] = useState(false);
  const [running, setRunning] = useState(false);
  const [validationReport, setValidationReport] = useState<CausalQueryValidationReport | null>(null);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);
  const [noticeMsg, setNoticeMsg] = useState<string | null>(null);

  const [selectedId, setSelectedId] = useState<string | null>(
    results[results.length - 1]?.identification_id ?? null
  );

  // Documented constraint staging state for CPDAG orientation resolution (never auto-orients)
  const [selectedConstraintEdge, setSelectedConstraintEdge] = useState<string>('');
  const [constraintKind, setConstraintKind] = useState<ConstraintDraftKind>('forbid_reverse');
  const [constraintRationale, setConstraintRationale] = useState<string>('');
  const [constraintDraftError, setConstraintDraftError] = useState<string | null>(null);
  const [stagedReqEdges, setStagedReqEdges] = useState<DirectedEdgeSpec[]>([]);
  const [stagedForbEdges, setStagedForbEdges] = useState<DirectedEdgeSpec[]>([]);
  const [stagedTiers, setStagedTiers] = useState<TemporalTier[]>([]);

  const selectedDataset = datasets.find((d) => d.dataset_id === datasetId) ?? datasets[0] ?? null;
  // Strictly enforce dataset-to-graph association; never silently pair a graph from another dataset
  const matchingGraphs = useMemo(() => {
    if (!selectedDataset) return [];
    return discoveryResults.filter((r) => r.dataset_id === selectedDataset.dataset_id);
  }, [discoveryResults, selectedDataset]);

  const selectedDiscovery =
    matchingGraphs.find((r) => r.graph_id === graphId) ??
    matchingGraphs[matchingGraphs.length - 1] ??
    null;
  const activeMethodDesc = methods.find((m) => m.method_id === method) ?? methods[0] ?? null;
  const activeResult =
    results.find((r) => r.identification_id === selectedId) ?? results[results.length - 1] ?? null;

  useEffect(() => {
    const diags = activeResult?.cpdag_orientation_summary?.unresolved_edge_diagnostics ?? [];
    setSelectedConstraintEdge(diags[0]?.edge_key ?? '');
    setConstraintRationale('');
    setConstraintDraftError(null);
    setStagedReqEdges([]);
    setStagedForbEdges([]);
    setStagedTiers([]);
  }, [activeResult?.identification_id]);

  const handleAddDocumentedConstraint = () => {
    const diags = activeResult?.cpdag_orientation_summary?.unresolved_edge_diagnostics ?? [];
    const targetDiag = diags.find((d) => d.edge_key === selectedConstraintEdge) ?? diags[0];
    if (!targetDiag) {
      setConstraintDraftError('Select an unresolved edge from the CPDAG first.');
      return;
    }
    const rationale = constraintRationale.trim();
    if (rationale.length < 5) {
      setConstraintDraftError(
        'Document a scientific or temporal rationale (at least 5 characters) before staging an orientation constraint. CIF never applies undocumented edge orientations.'
      );
      return;
    }
    setConstraintDraftError(null);
    const { node_a: a, node_b: b } = targetDiag;

    if (constraintKind === 'forbid_forward') {
      setStagedForbEdges((prev) => [...prev, { source: a, target: b, rationale }]);
    } else if (constraintKind === 'forbid_reverse') {
      setStagedForbEdges((prev) => [...prev, { source: b, target: a, rationale }]);
    } else if (constraintKind === 'require_forward') {
      setStagedReqEdges((prev) => [...prev, { source: a, target: b, rationale }]);
    } else if (constraintKind === 'require_reverse') {
      setStagedReqEdges((prev) => [...prev, { source: b, target: a, rationale }]);
    } else if (constraintKind === 'tier_forward') {
      setStagedTiers((prev) => [
        ...prev,
        { tier: 0, variables: [a], description: rationale },
        { tier: 1, variables: [b], description: rationale },
      ]);
    } else if (constraintKind === 'tier_reverse') {
      setStagedTiers((prev) => [
        ...prev,
        { tier: 0, variables: [b], description: rationale },
        { tier: 1, variables: [a], description: rationale },
      ]);
    }
    setConstraintRationale('');
  };

  const handleSendConstraintsToDiscovery = () => {
    if (!activeResult || !onStageConstraintsForDiscovery) return;
    if (stagedReqEdges.length === 0 && stagedForbEdges.length === 0 && stagedTiers.length === 0) {
      setConstraintDraftError(
        'Add at least one documented constraint with rationale before sending to Stage 4 Discovery.'
      );
      return;
    }
    onStageConstraintsForDiscovery({
      datasetId: activeResult.dataset_id,
      sourceGraphId: activeResult.graph_id,
      requiredEdges: stagedReqEdges,
      forbiddenEdges: stagedForbEdges,
      temporalTiers: stagedTiers,
      note: `Documented constraints staged from Stage 6 CPDAG diagnostics (${activeResult.identification_id} / ${activeResult.graph_id}). Original CPDAG and identification record remain preserved.`,
    });
  };

  const availableVariables = useMemo(() => {
    if (selectedDiscovery) {
      return selectedDiscovery.candidate_graph.nodes.map((n) => n.node_id);
    }
    return selectedDataset?.features.map((f) => f.name) ?? [];
  }, [selectedDiscovery, selectedDataset]);

  useEffect(() => {
    if (!datasetId && datasets.length > 0) {
      const latest = discoveryResults[discoveryResults.length - 1];
      if (latest && datasets.some((d) => d.dataset_id === latest.dataset_id)) {
        setDatasetId(latest.dataset_id);
      } else {
        setDatasetId(datasets[datasets.length - 1].dataset_id);
      }
    }
  }, [datasets, datasetId, discoveryResults]);

  useEffect(() => {
    if (matchingGraphs.length === 0) {
      if (graphId) setGraphId('');
    } else if (!matchingGraphs.some((g) => g.graph_id === graphId)) {
      setGraphId(matchingGraphs[matchingGraphs.length - 1].graph_id);
    }
  }, [matchingGraphs, graphId]);

  const featureTypeByName = useMemo(() => {
    const map = new Map<string, string>();
    if (selectedDataset) {
      for (const f of selectedDataset.features) {
        map.set(f.name, f.data_type);
      }
    }
    if (selectedDiscovery) {
      for (const n of selectedDiscovery.candidate_graph.nodes) {
        if (!map.has(n.node_id)) {
          map.set(n.node_id, n.data_type);
        }
      }
    }
    return map;
  }, [selectedDataset, selectedDiscovery]);

  useEffect(() => {
    if (availableVariables.length >= 2) {
      if (treatment && !availableVariables.includes(treatment)) {
        const tMeta = selectedDataset?.features.find((f) => f.role === 'treatment')?.name;
        setTreatment(tMeta && availableVariables.includes(tMeta) ? tMeta : '');
      } else if (!treatment) {
        // Only auto-select treatment when explicitly declared in dataset metadata;
        // never silently guess availableVariables[0] (which may be a continuous baseline covariate).
        const tMeta = selectedDataset?.features.find((f) => f.role === 'treatment')?.name;
        if (tMeta && availableVariables.includes(tMeta)) {
          setTreatment(tMeta);
        }
      }
      if (outcome && !availableVariables.includes(outcome)) {
        const yMeta = selectedDataset?.features.find((f) => f.role === 'outcome')?.name;
        setOutcome(yMeta && availableVariables.includes(yMeta) ? yMeta : '');
      } else if (!outcome) {
        const yMeta = selectedDataset?.features.find((f) => f.role === 'outcome')?.name;
        if (yMeta && availableVariables.includes(yMeta)) {
          setOutcome(yMeta);
        }
      }
    }
  }, [availableVariables, selectedDataset, treatment, outcome]);

  useEffect(() => {
    setValidationReport(null);
    setErrorMsg(null);
    setNoticeMsg(null);
  }, [selectedDataset?.dataset_id, selectedDiscovery?.graph_id, treatment, outcome, method]);

  const missingRequirements = useMemo(() => {
    const missing: string[] = [];
    if (!selectedDataset) {
      missing.push('Select a registered dataset.');
    } else if (!selectedDiscovery) {
      missing.push(
        `No candidate causal graph exists for dataset ${selectedDataset.dataset_id}. Run Causal Discovery on this dataset first or choose a dataset with a discovered graph.`
      );
    }
    if (!treatment) {
      missing.push('Select a Treatment variable.');
    }
    if (!outcome) {
      missing.push('Select an Outcome variable.');
    }
    if (treatment && outcome && treatment === outcome) {
      missing.push(`Treatment and Outcome variables must be distinct (both set to '${treatment}').`);
    }
    return missing;
  }, [selectedDataset, selectedDiscovery, treatment, outcome]);

  const buildQuery = (): CausalQuery => ({
    dataset_id: selectedDataset?.dataset_id ?? '',
    dataset_version: selectedDiscovery?.dataset_version ?? 'raw',
    graph_id: selectedDiscovery?.graph_id ?? null,
    treatment,
    outcome,
    method,
    estimand_type: estimandType,
    candidate_instruments: candidateInstruments
      .split(',')
      .map((s) => s.trim())
      .filter(Boolean),
    unobserved_confounders: unobservedConfounders
      .split(',')
      .map((s) => s.trim())
      .filter(Boolean),
    study_design: studyDesign,
    evaluate_admissible_cpdag_orientations: evalCpdagOrientations,
    max_admissible_orientations: 32,
    measurement_limitations: measurementLimitations
      .split('\n')
      .map((s) => s.trim())
      .filter(Boolean),
    notes: '',
  });

  const handleValidate = async () => {
    if (missingRequirements.length > 0) {
      setValidationReport(null);
      setNoticeMsg(null);
      setErrorMsg(missingRequirements.join(' '));
      return;
    }
    setValidating(true);
    setErrorMsg(null);
    setNoticeMsg(null);
    try {
      const report = await cifApi.validateCausalQuery(buildQuery());
      setValidationReport(report);
    } catch (err) {
      setNoticeMsg(null);
      const embedded = extractValidationReportFromError<CausalQueryValidationReport>(err);
      if (embedded) setValidationReport(embedded);
      setErrorMsg(formatApiError(err, 'Validation request failed.'));
    } finally {
      setValidating(false);
    }
  };

  const handleRun = async (e: React.FormEvent) => {
    e.preventDefault();
    if (missingRequirements.length > 0) {
      setValidationReport(null);
      setNoticeMsg(null);
      setErrorMsg(missingRequirements.join(' '));
      return;
    }
    setRunning(true);
    setErrorMsg(null);
    setNoticeMsg(null);
    setValidationReport(null);
    try {
      const rec = await cifApi.runCausalIdentification(buildQuery());
      setSelectedId(rec.identification_id);
      await onIdentificationCompleted(rec);
      setNoticeMsg(
        rec.is_identifiable
          ? `Identification complete (${rec.identification_id}): identifiable under stated assumptions via [${rec.recommended_adjustment_set?.join(', ') || 'empty set'}].`
          : `Identification complete (${rec.identification_id}): NOT identifiable (${rec.status}).`
      );
    } catch (err) {
      setNoticeMsg(null);
      const embedded = extractValidationReportFromError<CausalQueryValidationReport>(err);
      if (embedded) setValidationReport(embedded);
      setErrorMsg(formatApiError(err, 'Causal identification execution failed.'));
    } finally {
      setRunning(false);
    }
  };

  return (
    <>
      <div className="cif-page-header">
        <div>
          <h2>Causal Identification Workspace</h2>
          <p>
            Evaluate formal graphical identifiability (Backdoor, Frontdoor, Instrumental Variable
            eligibility) on a candidate causal graph without silently orienting CPDAG edges.
          </p>
        </div>
        <div style={{ display: 'flex', gap: '0.5rem', flexWrap: 'wrap' }}>
          <span className="cif-badge cif-badge-amber">Conditional on Graph Assumptions</span>
        </div>
      </div>

      <div className="cif-banner cif-banner-warning">
        <ShieldAlert size={20} style={{ color: '#fbbf24', flexShrink: 0, marginTop: 2 }} />
        <div>
          <strong>Scientific Integrity Notice:</strong> A discovered candidate graph is{' '}
          <strong>not</strong> automatically a validated causal model. Graphical identification holds
          only if the supplied graph, consistency/SUTVA, positivity, and exchangeability assumptions
          are satisfied. Unresolved CPDAG orientations are never silently forced into a DAG.
        </div>
      </div>

      <AdaptiveGuidanceBanner
        datasetId={selectedDataset?.dataset_id}
        workspaceId="causal_discovery_identification"
      />

      <div className="cif-tabs" role="tablist" aria-label="Causal Identification Sections">
        <button
          type="button"
          role="tab"
          aria-selected={activeTab === 'identify'}
          className={`cif-tab-btn ${activeTab === 'identify' ? 'active' : ''}`}
          onClick={() => setActiveTab('identify')}
        >
          <Compass size={15} /> Configure Query &amp; Assumptions
        </button>
        <button
          type="button"
          role="tab"
          aria-selected={activeTab === 'results'}
          className={`cif-tab-btn ${activeTab === 'results' ? 'active' : ''}`}
          onClick={() => setActiveTab('results')}
        >
          <CheckCircle2 size={15} /> Adjustment Sets &amp; Report
        </button>
        <button
          type="button"
          role="tab"
          aria-selected={activeTab === 'history'}
          className={`cif-tab-btn ${activeTab === 'history' ? 'active' : ''}`}
          onClick={() => setActiveTab('history')}
        >
          <History size={15} /> Identification History ({results.length})
        </button>
      </div>

      {activeTab === 'identify' && (
        <div className="cif-datasets-layout">
          <div className="cif-card">
            <h3>Causal Identification Query</h3>

            {datasets.length === 0 || discoveryResults.length === 0 ? (
              <p style={{ color: 'var(--text-muted)', fontSize: '0.88rem' }}>
                Upload a dataset in <strong>Dataset Management</strong> and generate a candidate
                causal graph in <strong>Causal Discovery</strong> before running Stage 6
                identification.
              </p>
            ) : (
              <form className="cif-form" onSubmit={handleRun} noValidate>
                <div className="cif-form-row-2">
                  <div className="cif-field">
                    <label htmlFor="id-dataset">Dataset</label>
                    <select
                      id="id-dataset"
                      className="cif-select cif-mono"
                      value={selectedDataset?.dataset_id ?? ''}
                      onChange={(e) => setDatasetId(e.target.value)}
                    >
                      {datasets.map((d) => (
                        <option key={d.dataset_id} value={d.dataset_id}>
                          {d.dataset_id} — {d.name}
                        </option>
                      ))}
                    </select>
                  </div>

                  <div className="cif-field">
                    <label htmlFor="id-graph">Candidate Causal Graph</label>
                    <select
                      id="id-graph"
                      className="cif-select cif-mono"
                      value={selectedDiscovery?.graph_id ?? ''}
                      onChange={(e) => setGraphId(e.target.value)}
                      disabled={matchingGraphs.length === 0}
                    >
                      {matchingGraphs.length === 0 ? (
                        <option value="">No candidate graph discovered for this dataset</option>
                      ) : (
                        matchingGraphs.map((g) => (
                          <option key={g.graph_id} value={g.graph_id}>
                            {g.graph_id} ({g.candidate_graph.structure_type} · {g.algorithm.toUpperCase()})
                          </option>
                        ))
                      )}
                    </select>
                  </div>
                </div>

                {selectedDataset && matchingGraphs.length === 0 && (
                  <div className="cif-banner cif-banner-warning">
                    <AlertTriangle size={16} style={{ flexShrink: 0 }} />
                    <span>
                      Dataset <span className="cif-mono">{selectedDataset.dataset_id}</span> has no
                      discovered causal graph yet. Run <strong>Causal Discovery</strong> on this
                      dataset or select a dataset with a discovered graph.
                    </span>
                  </div>
                )}

                <div className="cif-form-row-2">
                  <div className="cif-field">
                    <label htmlFor="id-treatment">Treatment Variable</label>
                    <select
                      id="id-treatment"
                      className="cif-select cif-mono"
                      value={treatment}
                      onChange={(e) => setTreatment(e.target.value)}
                    >
                      <option value="">-- Select treatment variable --</option>
                      {availableVariables.map((v) => {
                        const dtype = featureTypeByName.get(v);
                        return (
                          <option key={v} value={v}>
                            {dtype ? `${v} (${dtype})` : v}
                          </option>
                        );
                      })}
                    </select>
                  </div>

                  <div className="cif-field">
                    <label htmlFor="id-outcome">Outcome Variable</label>
                    <select
                      id="id-outcome"
                      className="cif-select cif-mono"
                      value={outcome}
                      onChange={(e) => setOutcome(e.target.value)}
                    >
                      <option value="">-- Select outcome variable --</option>
                      {availableVariables.map((v) => {
                        const dtype = featureTypeByName.get(v);
                        return (
                          <option key={v} value={v}>
                            {dtype ? `${v} (${dtype})` : v}
                          </option>
                        );
                      })}
                    </select>
                  </div>
                </div>

                {treatment &&
                  featureTypeByName.get(treatment) &&
                  featureTypeByName.get(treatment) !== 'binary' && (
                    <div className="cif-banner cif-banner-warning">
                      <AlertTriangle size={16} style={{ flexShrink: 0 }} />
                      <span>
                        Selected treatment <span className="cif-mono">{treatment}</span> has detected
                        type <span className="cif-mono">{featureTypeByName.get(treatment)}</span>{' '}
                        (non-binary). Binary Stage 7 estimators (AIPW, G-Computation, IPTW, Matching)
                        require an explicit binary <span className="cif-mono">0/1</span> treatment;
                        continuous treatments require <span className="cif-mono">linear_adjustment</span>.
                      </span>
                    </div>
                  )}

                <div className="cif-causal-features-grid">
                  <div className="cif-field">
                    <label htmlFor="id-method">Identification Method</label>
                    <select
                      id="id-method"
                      className="cif-select cif-mono"
                      value={method}
                      onChange={(e) => setMethod(e.target.value as IdentificationMethodId)}
                    >
                      <option value="backdoor">Backdoor Criterion</option>
                      <option value="frontdoor">Frontdoor Criterion</option>
                      <option value="instrumental_variable">Instrumental Variable (Eligibility)</option>
                    </select>
                  </div>

                  <div className="cif-field">
                    <label htmlFor="id-estimand">Target Estimand</label>
                    <select
                      id="id-estimand"
                      className="cif-select cif-mono"
                      value={estimandType}
                      onChange={(e) => setEstimandType(e.target.value as EstimandType)}
                    >
                      <option value="ATE">ATE (Average Treatment Effect)</option>
                      <option value="ATT">ATT (Effect on the Treated)</option>
                    </select>
                  </div>

                  <div className="cif-field">
                    <label htmlFor="id-design">Study Design</label>
                    <select
                      id="id-design"
                      className="cif-select cif-mono"
                      value={studyDesign}
                      onChange={(e) => setStudyDesign(e.target.value as StudyDesignType)}
                    >
                      <option value="observational">Observational</option>
                      <option value="quasi_experimental">Quasi-Experimental</option>
                      <option value="experimental_rct">Experimental / RCT</option>
                    </select>
                  </div>
                </div>

                <div className="cif-form-section">
                  <h4 className="cif-form-section-title">Assumptions &amp; Structural Options</h4>
                  <div className="cif-form-row-2">
                    <div className="cif-field">
                      <label htmlFor="id-unobserved">Suspected Unobserved Confounders</label>
                      <input
                        id="id-unobserved"
                        className="cif-input"
                        placeholder="Comma-separated unmeasured common causes (e.g., U_severity)"
                        value={unobservedConfounders}
                        onChange={(e) => setUnobservedConfounders(e.target.value)}
                      />
                    </div>
                    <div className="cif-field">
                      <label htmlFor="id-instruments">Candidate Instruments (for IV)</label>
                      <input
                        id="id-instruments"
                        className="cif-input cif-mono"
                        placeholder="Comma-separated variable names"
                        value={candidateInstruments}
                        onChange={(e) => setCandidateInstruments(e.target.value)}
                      />
                    </div>
                  </div>

                  <div className="cif-field">
                    <label htmlFor="id-measurement">Measurement Limitations (one per line)</label>
                    <textarea
                      id="id-measurement"
                      rows={2}
                      className="cif-textarea"
                      placeholder="Document potential measurement error, proxy limitations, or censoring..."
                      value={measurementLimitations}
                      onChange={(e) => setMeasurementLimitations(e.target.value)}
                    />
                  </div>

                  <label className="cif-checkbox-row">
                    <input
                      type="checkbox"
                      checked={evalCpdagOrientations}
                      onChange={(e) => setEvalCpdagOrientations(e.target.checked)}
                    />
                    Explicitly evaluate admissible DAG orientations for partially directed CPDAGs
                    (identifies only if an adjustment set is invariant across all orientations)
                  </label>
                </div>

                {missingRequirements.length > 0 && (
                  <div className="cif-banner cif-banner-warning" role="status">
                    <AlertTriangle size={16} style={{ flexShrink: 0 }} />
                    <div>
                      <strong>Required before running identification:</strong>{' '}
                      {missingRequirements.join(' ')}
                    </div>
                  </div>
                )}

                <div className="cif-form-actions">
                  <button
                    type="submit"
                    className="cif-btn"
                    disabled={running || validating || missingRequirements.length > 0}
                  >
                    <Play size={15} /> {running ? 'Running Identification...' : 'Run Causal Identification'}
                  </button>
                  <button
                    type="button"
                    className="cif-btn cif-btn-secondary"
                    disabled={validating || running}
                    onClick={handleValidate}
                  >
                    {validating ? 'Validating...' : 'Validate Causal Query'}
                  </button>
                </div>
              </form>
            )}

            {errorMsg && (
              <div className="cif-banner cif-banner-error" role="alert" style={{ marginTop: '1rem' }}>
                <AlertTriangle size={18} style={{ color: '#fb7185', flexShrink: 0 }} />
                <span>{errorMsg}</span>
              </div>
            )}

            {validationReport && !errorMsg && (
              <div
                className={`cif-banner ${validationReport.valid ? '' : 'cif-banner-error'}`}
                role={validationReport.valid ? 'status' : 'alert'}
                style={{ marginTop: '1rem' }}
              >
                {validationReport.valid ? (
                  <CheckCircle2 size={18} style={{ color: '#34d399', flexShrink: 0 }} />
                ) : (
                  <AlertTriangle size={18} style={{ color: '#fb7185', flexShrink: 0 }} />
                )}
                <div>
                  <strong>
                    {validationReport.valid
                      ? `Causal query valid (${validationReport.treatment} → ${validationReport.outcome}, ${validationReport.dataset_row_count} rows, graph ${validationReport.graph_id ?? 'inline'}).`
                      : `Causal query validation failed (${validationReport.treatment} → ${validationReport.outcome}):`}
                  </strong>
                  {validationReport.errors.length > 0 && (
                    <ul className="cif-list" style={{ marginTop: '0.35rem', marginBottom: 0 }}>
                      {validationReport.errors.map((e) => (
                        <li key={e}>{e}</li>
                      ))}
                    </ul>
                  )}
                  {validationReport.warnings.length > 0 && (
                    <ul className="cif-list" style={{ marginTop: '0.35rem', marginBottom: 0 }}>
                      {validationReport.warnings.map((w) => (
                        <li key={w}>{w}</li>
                      ))}
                    </ul>
                  )}
                </div>
              </div>
            )}

            {noticeMsg && (
              <div className="cif-banner" style={{ marginTop: '1rem' }}>
                <CheckCircle2 size={18} style={{ color: '#34d399', flexShrink: 0 }} />
                <div>
                  <strong>{noticeMsg}</strong>{' '}
                  <button
                    type="button"
                    className="cif-btn cif-btn-secondary"
                    style={{ padding: '0.22rem 0.6rem', fontSize: '0.76rem', marginLeft: '0.4rem' }}
                    onClick={() => setActiveTab('results')}
                  >
                    View Identification Report
                  </button>
                  {onProceedToEstimation &&
                    activeResult &&
                    activeResult.is_identifiable &&
                    activeResult.method === 'backdoor' && (
                      <button
                        type="button"
                        className="cif-btn"
                        style={{ padding: '0.22rem 0.6rem', fontSize: '0.76rem', marginLeft: '0.4rem' }}
                        onClick={() => onProceedToEstimation(activeResult.identification_id)}
                      >
                        Proceed to Effect Estimation
                      </button>
                    )}
                </div>
              </div>
            )}
          </div>

          <div style={{ display: 'flex', flexDirection: 'column', gap: '1.15rem' }}>
            {activeMethodDesc && (
              <div className="cif-card">
                <h3>{activeMethodDesc.display_name}</h3>
                <p style={{ fontSize: '0.86rem', color: 'var(--text-secondary)', marginTop: 0 }}>
                  {activeMethodDesc.criterion_summary}
                </p>
                <div className="cif-kpi-label">Statistical Assumptions</div>
                <ul className="cif-list">
                  {activeMethodDesc.statistical_assumptions.map((a) => (
                    <li key={a}>{a}</li>
                  ))}
                </ul>
                <div className="cif-kpi-label" style={{ marginTop: '0.8rem' }}>
                  Known Limitations
                </div>
                <ul className="cif-list">
                  {activeMethodDesc.known_limitations.map((l) => (
                    <li key={l}>{l}</li>
                  ))}
                </ul>
              </div>
            )}

            {validationReport && (
              <div className="cif-card">
                <h3>Causal Query Validation</h3>
                <span
                  className={`cif-badge ${
                    validationReport.valid ? 'cif-badge-emerald' : 'cif-badge-rose'
                  }`}
                >
                  {validationReport.valid ? 'Query Valid' : 'Query Invalid'}
                </span>
                <div className="cif-mono" style={{ fontSize: '0.78rem', color: 'var(--text-muted)', marginTop: 6 }}>
                  rows={validationReport.dataset_row_count} · graph_structure=
                  {validationReport.graph_structure_type ?? 'unknown'}
                </div>
                {validationReport.errors.length > 0 && (
                  <ul className="cif-list" style={{ color: '#881330' }}>
                    {validationReport.errors.map((e) => (
                      <li key={e}>{e}</li>
                    ))}
                  </ul>
                )}
                {validationReport.warnings.length > 0 && (
                  <ul className="cif-list" style={{ color: '#7c470b' }}>
                    {validationReport.warnings.map((w) => (
                      <li key={w}>{w}</li>
                    ))}
                  </ul>
                )}
              </div>
            )}
          </div>
        </div>
      )}

      {activeTab === 'results' && (
        <>
          {!activeResult ? (
            <div className="cif-card">
              <p style={{ color: 'var(--text-muted)', margin: 0 }}>
                No identification result available yet. Configure and execute a causal query first.
              </p>
            </div>
          ) : (
            <div style={{ display: 'flex', flexDirection: 'column', gap: '1.15rem' }}>
              <div className="cif-card">
                <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', flexWrap: 'wrap', gap: '0.75rem' }}>
                  <div>
                    <h3 style={{ margin: 0 }}>
                      {activeResult.treatment} → {activeResult.outcome} ({activeResult.estimand_type})
                    </h3>
                    <div className="cif-mono" style={{ fontSize: '0.78rem', color: 'var(--text-muted)', marginTop: 4 }}>
                      id={activeResult.identification_id} · graph={activeResult.graph_id} (
                      {activeResult.graph_structure_type}) · method={activeResult.method} · design=
                      {activeResult.study_design}
                    </div>
                  </div>
                  <span
                    className={`cif-badge ${
                      activeResult.is_identifiable ? 'cif-badge-emerald' : 'cif-badge-rose'
                    }`}
                  >
                    {activeResult.is_identifiable ? (
                      <CheckCircle2 size={13} />
                    ) : (
                      <XCircle size={13} />
                    )}{' '}
                    {activeResult.status}
                  </span>
                </div>
                <p style={{ fontSize: '0.84rem', color: '#7c470b', marginBottom: 0, marginTop: '0.75rem' }}>
                  {activeResult.epistemic_disclaimer}
                </p>
              </div>

              <div className="cif-grid cif-grid-3">
                <div className="cif-card">
                  <div className="cif-kpi-label">Identified Confounders</div>
                  <div className="cif-mono" style={{ fontSize: '0.92rem', marginTop: 6 }}>
                    {activeResult.identified_confounders.length > 0
                      ? activeResult.identified_confounders.join(', ')
                      : 'None detected in graph'}
                  </div>
                </div>
                <div className="cif-card">
                  <div className="cif-kpi-label">Recommended Adjustment Set</div>
                  <div className="cif-mono" style={{ fontSize: '0.92rem', marginTop: 6 }}>
                    {activeResult.recommended_adjustment_set === null
                      ? 'Unavailable (Not Identified)'
                      : activeResult.recommended_adjustment_set.length === 0
                        ? '∅ (Empty Set)'
                        : activeResult.recommended_adjustment_set.join(', ')}
                  </div>
                </div>
                <div className="cif-card">
                  <div className="cif-kpi-label">Valid Adjustment Sets Found</div>
                  <div className="cif-kpi-value">{activeResult.valid_adjustment_sets.length}</div>
                </div>
              </div>

              {activeResult.valid_adjustment_sets.length > 0 && (
                <div className="cif-card">
                  <h3>Valid Backdoor Adjustment Sets</h3>
                  <div className="cif-table-wrap">
                    <table className="cif-table">
                      <thead>
                        <tr>
                          <th>Adjustment Variables</th>
                          <th>Minimal</th>
                          <th>Blocks Backdoor</th>
                          <th>Explanation</th>
                        </tr>
                      </thead>
                      <tbody>
                        {activeResult.valid_adjustment_sets.map((s, idx) => (
                          <tr key={`adj-${idx}`}>
                            <td className="cif-mono">
                              {s.variables.length > 0 ? s.variables.join(', ') : '∅ (empty)'}
                            </td>
                            <td>
                              <span className={`cif-badge ${s.is_minimal ? 'cif-badge-emerald' : 'cif-badge-blue'}`}>
                                {s.is_minimal ? 'Minimal' : 'Superset'}
                              </span>
                            </td>
                            <td className="cif-mono">{String(s.blocks_all_backdoor_paths)}</td>
                            <td>{s.explanation}</td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                </div>
              )}

              {activeResult.cpdag_orientation_summary && (
                <div className="cif-card" aria-label="CPDAG Orientation Diagnostics">
                  <h3>CPDAG Unresolved Orientation &amp; Invariance Diagnostics</h3>
                  <p style={{ fontSize: '0.86rem', color: 'var(--text-secondary)', marginTop: 0 }}>
                    {activeResult.cpdag_orientation_summary.explanation}
                  </p>

                  <div
                    style={{
                      display: 'flex',
                      gap: '0.5rem',
                      flexWrap: 'wrap',
                      marginBottom: '0.9rem',
                      fontSize: '0.78rem',
                    }}
                  >
                    <span className="cif-badge cif-mono">
                      Unresolved Edges: {activeResult.cpdag_orientation_summary.unresolved_edge_count}
                    </span>
                    <span className="cif-badge cif-mono">
                      Admissible DAGs Evaluated:{' '}
                      {activeResult.cpdag_orientation_summary.orientations_evaluated}
                      {activeResult.cpdag_orientation_summary.orientations_truncated
                        ? ' (truncated)'
                        : ''}
                    </span>
                    <span
                      className={`cif-badge cif-mono ${
                        activeResult.cpdag_orientation_summary.all_orientations_identifiable
                          ? 'cif-badge-emerald'
                          : 'cif-badge-rose'
                      }`}
                    >
                      Invariant Sets:{' '}
                      {activeResult.cpdag_orientation_summary.invariant_adjustment_sets.length > 0
                        ? formatAdjustmentSetList(
                            activeResult.cpdag_orientation_summary.invariant_adjustment_sets
                          )
                        : 'None (Identification Refused)'}
                    </span>
                    {(activeResult.cpdag_orientation_summary.disagreement_edges?.length ?? 0) > 0 && (
                      <span className="cif-badge cif-badge-rose cif-mono">
                        Disagreement Edges:{' '}
                        {activeResult.cpdag_orientation_summary.disagreement_edges?.join(', ')}
                      </span>
                    )}
                  </div>

                  {(activeResult.cpdag_orientation_summary.evaluated_orientations?.length ?? 0) > 0 && (
                    <div style={{ marginBottom: '1rem' }}>
                      <div className="cif-kpi-label" style={{ marginBottom: '0.45rem' }}>
                        Admissible Acyclic DAG Orientations &amp; Per-Orientation Adjustment Sets
                      </div>
                      <div className="cif-table-wrap">
                        <table className="cif-table">
                          <thead>
                            <tr>
                              <th>Orientation</th>
                              <th>Oriented Edge Directions</th>
                              <th>Differences vs O1</th>
                              <th>Identifiable</th>
                              <th>Valid Adjustment Sets</th>
                              <th>Diagnostic Note</th>
                            </tr>
                          </thead>
                          <tbody>
                            {activeResult.cpdag_orientation_summary.evaluated_orientations?.map((o) => (
                              <tr key={o.orientation_id}>
                                <td className="cif-mono">
                                  <strong>{o.orientation_id}</strong>
                                </td>
                                <td className="cif-mono">{o.oriented_edges.join('; ')}</td>
                                <td className="cif-mono" style={{ fontSize: '0.76rem' }}>
                                  {o.differences_from_reference.length > 0
                                    ? o.differences_from_reference.join('; ')
                                    : 'Reference orientation (O1)'}
                                </td>
                                <td>
                                  <span
                                    className={`cif-badge ${
                                      o.is_identifiable ? 'cif-badge-emerald' : 'cif-badge-rose'
                                    }`}
                                  >
                                    {o.is_identifiable ? 'Identifiable' : 'Not identifiable'}
                                  </span>
                                </td>
                                <td className="cif-mono">
                                  {formatAdjustmentSetList(o.valid_adjustment_sets)}
                                </td>
                                <td style={{ fontSize: '0.8rem' }}>{o.explanation}</td>
                              </tr>
                            ))}
                          </tbody>
                        </table>
                      </div>
                    </div>
                  )}

                  {(activeResult.cpdag_orientation_summary.unresolved_edge_diagnostics?.length ?? 0) > 0 && (
                    <div style={{ marginBottom: '1rem' }}>
                      <div className="cif-kpi-label" style={{ marginBottom: '0.45rem' }}>
                        Unresolved Edge Sensitivity (Adjustment-Set Disagreement Attribution)
                      </div>
                      <div className="cif-table-wrap">
                        <table className="cif-table">
                          <thead>
                            <tr>
                              <th>Unresolved Edge</th>
                              <th>Impact on Adjustment Sets</th>
                              <th>Affected Pairs</th>
                              <th>Sets when A → B</th>
                              <th>Sets when B → A</th>
                              <th>Diagnostic</th>
                            </tr>
                          </thead>
                          <tbody>
                            {activeResult.cpdag_orientation_summary.unresolved_edge_diagnostics?.map(
                              (ed) => (
                                <tr key={ed.edge_key}>
                                  <td className="cif-mono">{ed.edge_key}</td>
                                  <td>
                                    <span
                                      className={`cif-badge ${
                                        ed.causes_adjustment_disagreement
                                          ? 'cif-badge-rose'
                                          : 'cif-badge-blue'
                                      }`}
                                    >
                                      {ed.causes_adjustment_disagreement
                                        ? 'Causes Disagreement'
                                        : 'No Adjustment Impact'}
                                    </span>
                                  </td>
                                  <td className="cif-mono">
                                    {ed.affected_orientation_pairs.length > 0
                                      ? ed.affected_orientation_pairs.join(', ')
                                      : '—'}
                                  </td>
                                  <td className="cif-mono">
                                    {formatAdjustmentSetList(ed.adjustment_sets_when_forward)}
                                  </td>
                                  <td className="cif-mono">
                                    {formatAdjustmentSetList(ed.adjustment_sets_when_reverse)}
                                  </td>
                                  <td style={{ fontSize: '0.8rem' }}>{ed.explanation}</td>
                                </tr>
                              )
                            )}
                          </tbody>
                        </table>
                      </div>
                    </div>
                  )}

                  {(activeResult.cpdag_orientation_summary.constraint_guidance?.length ?? 0) > 0 && (
                    <div style={{ marginBottom: '1rem' }}>
                      <div className="cif-kpi-label" style={{ marginBottom: '0.35rem' }}>
                        Scientifically Justified Temporal &amp; Domain Constraint Guidance
                      </div>
                      <ul className="cif-list" style={{ marginTop: 0 }}>
                        {activeResult.cpdag_orientation_summary.constraint_guidance?.map((g) => (
                          <li key={g}>{g}</li>
                        ))}
                      </ul>
                    </div>
                  )}

                  {onStageConstraintsForDiscovery &&
                    (activeResult.cpdag_orientation_summary.unresolved_edge_diagnostics?.length ?? 0) >
                      0 && (
                      <div className="cif-form-section" style={{ marginTop: '0.75rem' }}>
                        <h4 className="cif-form-section-title">
                          Add Documented Temporal/Domain Constraints &amp; Re-run Stage 4 Discovery
                        </h4>
                        <p style={{ fontSize: '0.82rem', color: 'var(--text-secondary)', marginTop: 0 }}>
                          CIF never automatically orients unresolved edges. Stage documented domain
                          or temporal constraints below to run a new Stage 4 discovery while
                          preserving <span className="cif-mono">{activeResult.graph_id}</span> and{' '}
                          <span className="cif-mono">{activeResult.identification_id}</span>{' '}
                          intact.
                        </p>

                        <div className="cif-causal-features-grid">
                          <div className="cif-field">
                            <label htmlFor="cpdag-edge-select">Unresolved Edge</label>
                            <select
                              id="cpdag-edge-select"
                              className="cif-select cif-mono"
                              value={selectedConstraintEdge}
                              onChange={(e) => setSelectedConstraintEdge(e.target.value)}
                            >
                              {activeResult.cpdag_orientation_summary.unresolved_edge_diagnostics?.map(
                                (ed) => (
                                  <option key={ed.edge_key} value={ed.edge_key}>
                                    {ed.edge_key}
                                    {ed.causes_adjustment_disagreement ? ' (causes disagreement)' : ''}
                                  </option>
                                )
                              )}
                            </select>
                          </div>

                          <div className="cif-field">
                            <label htmlFor="cpdag-constraint-kind">Documented Constraint</label>
                            {(() => {
                              const diags =
                                activeResult.cpdag_orientation_summary?.unresolved_edge_diagnostics ??
                                [];
                              const ed =
                                diags.find((d) => d.edge_key === selectedConstraintEdge) ?? diags[0];
                              const a = ed?.node_a ?? 'A';
                              const b = ed?.node_b ?? 'B';
                              return (
                                <select
                                  id="cpdag-constraint-kind"
                                  className="cif-select cif-mono"
                                  value={constraintKind}
                                  onChange={(e) =>
                                    setConstraintKind(e.target.value as ConstraintDraftKind)
                                  }
                                >
                                  <option value="forbid_reverse">Forbid {b} ↛ {a}</option>
                                  <option value="forbid_forward">Forbid {a} ↛ {b}</option>
                                  <option value="require_forward">Require {a} → {b}</option>
                                  <option value="require_reverse">Require {b} → {a}</option>
                                  <option value="tier_forward">
                                    Temporal Order: {a} precedes {b}
                                  </option>
                                  <option value="tier_reverse">
                                    Temporal Order: {b} precedes {a}
                                  </option>
                                </select>
                              );
                            })()}
                          </div>

                          <div className="cif-field">
                            <label htmlFor="cpdag-constraint-rationale">
                              Scientific / Temporal Rationale (Required)
                            </label>
                            <input
                              id="cpdag-constraint-rationale"
                              className="cif-input"
                              placeholder="Document why temporal order or domain mechanism supports this constraint..."
                              value={constraintRationale}
                              onChange={(e) => setConstraintRationale(e.target.value)}
                            />
                          </div>
                        </div>

                        {constraintDraftError && (
                          <div className="cif-banner cif-banner-error" role="alert" style={{ marginTop: '0.5rem' }}>
                            <AlertTriangle size={16} style={{ flexShrink: 0 }} />
                            <span>{constraintDraftError}</span>
                          </div>
                        )}

                        <div className="cif-form-actions" style={{ marginTop: '0.6rem' }}>
                          <button
                            type="button"
                            className="cif-btn cif-btn-secondary"
                            onClick={handleAddDocumentedConstraint}
                          >
                            Add Documented Constraint
                          </button>
                          <button
                            type="button"
                            className="cif-btn"
                            disabled={
                              stagedReqEdges.length === 0 &&
                              stagedForbEdges.length === 0 &&
                              stagedTiers.length === 0
                            }
                            onClick={handleSendConstraintsToDiscovery}
                          >
                            Stage in Stage 4 Discovery &amp; Re-run
                          </button>
                        </div>

                        {(stagedReqEdges.length > 0 ||
                          stagedForbEdges.length > 0 ||
                          stagedTiers.length > 0) && (
                          <div
                            style={{
                              display: 'flex',
                              gap: '0.4rem',
                              flexWrap: 'wrap',
                              marginTop: '0.6rem',
                            }}
                          >
                            {stagedForbEdges.map((e, i) => (
                              <span key={`sf-${i}`} className="cif-badge cif-badge-rose cif-mono">
                                FORBIDDEN: {e.source} ↛ {e.target} ({e.rationale})
                              </span>
                            ))}
                            {stagedReqEdges.map((e, i) => (
                              <span key={`sr-${i}`} className="cif-badge cif-badge-emerald cif-mono">
                                REQUIRED: {e.source} → {e.target} ({e.rationale})
                              </span>
                            ))}
                            {stagedTiers.map((t, i) => (
                              <span key={`st-${i}`} className="cif-badge cif-badge-blue cif-mono">
                                Tier {t.tier}: {t.variables.join(', ')}
                              </span>
                            ))}
                          </div>
                        )}
                      </div>
                    )}
                </div>
              )}

              {activeResult.failure_explanations.length > 0 && (
                <div className="cif-card">
                  <h3>Identification Failure Explanations</h3>
                  <ul className="cif-list" style={{ color: '#881330' }}>
                    {activeResult.failure_explanations.map((f) => (
                      <li key={f}>{f}</li>
                    ))}
                  </ul>
                </div>
              )}

              {activeResult.warnings.length > 0 && (
                <div className="cif-card">
                  <h3>Warnings &amp; Scientific Integrity Notes</h3>
                  <ul className="cif-list" style={{ color: '#7c470b' }}>
                    {activeResult.warnings.map((w) => (
                      <li key={w}>{w}</li>
                    ))}
                  </ul>
                </div>
              )}
            </div>
          )}
        </>
      )}

      {activeTab === 'history' && (
        <div className="cif-card">
          <h3>Causal Identification History ({results.length})</h3>
          {results.length === 0 ? (
            <p style={{ color: 'var(--text-muted)', marginBottom: 0 }}>
              No identification runs recorded yet.
            </p>
          ) : (
            <div className="cif-table-wrap">
              <table className="cif-table">
                <thead>
                  <tr>
                    <th>ID</th>
                    <th>Query</th>
                    <th>Graph</th>
                    <th>Method</th>
                    <th>Status</th>
                    <th>Adjustment Set</th>
                    <th>Action</th>
                  </tr>
                </thead>
                <tbody>
                  {results.map((r) => (
                    <tr key={r.identification_id}>
                      <td className="cif-mono">{r.identification_id}</td>
                      <td className="cif-mono">
                        {r.treatment} → {r.outcome}
                      </td>
                      <td className="cif-mono">
                        {r.graph_id} ({r.graph_structure_type})
                      </td>
                      <td className="cif-mono">{r.method}</td>
                      <td>
                        <span
                          className={`cif-badge ${
                            r.is_identifiable ? 'cif-badge-emerald' : 'cif-badge-rose'
                          }`}
                        >
                          {r.status}
                        </span>
                      </td>
                      <td className="cif-mono">
                        {r.recommended_adjustment_set === null
                          ? '—'
                          : r.recommended_adjustment_set.join(', ') || '∅'}
                      </td>
                      <td>
                        <button
                          type="button"
                          className="cif-btn cif-btn-secondary"
                          style={{ padding: '0.28rem 0.55rem', fontSize: '0.75rem' }}
                          onClick={() => {
                            setSelectedId(r.identification_id);
                            setActiveTab('results');
                          }}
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
        </div>
      )}
    </>
  );
}
