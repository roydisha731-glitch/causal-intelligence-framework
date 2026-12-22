import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import {
  AlertTriangle,
  CheckCircle2,
  Download,
  GitCompare,
  History,
  Network,
  Play,
  Plus,
  ShieldAlert,
  Trash2,
} from 'lucide-react';
import { AdaptiveGuidanceBanner } from '../components/AdaptiveGuidanceBanner';
import { CandidateGraphCanvas } from '../components/causal/CandidateGraphCanvas';
import {
  cifApi,
  extractValidationReportFromError,
  formatApiError,
} from '../services/api';
import type {
  CandidateGraphEdge,
  CandidateGraphNode,
  DatasetMetadata,
  DirectedEdgeSpec,
  DiscoveryAlgorithmDescriptor,
  DiscoveryAlgorithmId,
  DiscoveryComparisonReport,
  DiscoveryConfig,
  DiscoveryJobStatus,
  DiscoveryResultRecord,
  DiscoveryValidationReport,
  GESScoreFunction,
  MissingDataPolicy,
  PCIndependenceTest,
  PreprocessingResult,
  StagedDiscoveryConstraintDraft,
  TemporalTier,
} from '../types/cif';

interface CausalDiscoveryPageProps {
  datasets: DatasetMetadata[];
  algorithms: DiscoveryAlgorithmDescriptor[];
  results: DiscoveryResultRecord[];
  jobs: DiscoveryJobStatus[];
  onDiscoveryCompleted: (result: DiscoveryResultRecord) => Promise<void>;
  onProceedToIdentification?: (graphId: string) => void;
  stagedConstraintDraft?: StagedDiscoveryConstraintDraft | null;
  onClearStagedConstraintDraft?: () => void;
}

type DiscoveryTab = 'configure' | 'graph' | 'compare' | 'history';

export function CausalDiscoveryPage({
  datasets,
  algorithms,
  results,
  jobs,
  onDiscoveryCompleted,
  onProceedToIdentification,
  stagedConstraintDraft = null,
  onClearStagedConstraintDraft,
}: CausalDiscoveryPageProps) {
  const [activeTab, setActiveTab] = useState<DiscoveryTab>('configure');

  // Dataset & algorithm configuration state
  const [datasetId, setDatasetId] = useState<string>(datasets[0]?.dataset_id ?? '');
  const [datasetVersion, setDatasetVersion] = useState<string>('raw');
  const [processedVersions, setProcessedVersions] = useState<PreprocessingResult[]>([]);
  const [selectedVars, setSelectedVars] = useState<string[]>([]);
  const [algorithm, setAlgorithm] = useState<DiscoveryAlgorithmId>('pc');
  const [alpha, setAlpha] = useState<number>(0.05);
  const [indepTest, setIndepTest] = useState<PCIndependenceTest>('fisherz');
  const [scoreFunction, setScoreFunction] = useState<GESScoreFunction>('local_score_BIC');
  const [maxParents, setMaxParents] = useState<string>('');
  const [missingPolicy, setMissingPolicy] = useState<MissingDataPolicy>('fail_on_missing');
  const [randomSeed, setRandomSeed] = useState<number>(42);
  const [graphName, setGraphName] = useState<string>('');

  // Optional bootstrap stability state
  const [stabilityEnabled, setStabilityEnabled] = useState<boolean>(false);
  const [bootstrapResamples, setBootstrapResamples] = useState<number>(10);

  // Domain knowledge constraints state (stored separately from algorithm outputs)
  const [requiredEdges, setRequiredEdges] = useState<DirectedEdgeSpec[]>([]);
  const [forbiddenEdges, setForbiddenEdges] = useState<DirectedEdgeSpec[]>([]);
  const [edgeDraftSource, setEdgeDraftSource] = useState<string>('');
  const [edgeDraftTarget, setEdgeDraftTarget] = useState<string>('');
  const [edgeDraftRationale, setEdgeDraftRationale] = useState<string>('');
  const [temporalTiers, setTemporalTiers] = useState<TemporalTier[]>([]);
  const [tierDraftNum, setTierDraftNum] = useState<number>(0);
  const [tierDraftVars, setTierDraftVars] = useState<string>('');
  const [suspectedLatents, setSuspectedLatents] = useState<string>('');
  const [backgroundAssumptions, setBackgroundAssumptions] = useState<string>('');

  // Execution & inspection state
  const [validating, setValidating] = useState(false);
  const [running, setRunning] = useState(false);
  const [validationReport, setValidationReport] = useState<DiscoveryValidationReport | null>(null);
  const [runError, setRunError] = useState<string | null>(null);
  const [runNotice, setRunNotice] = useState<string | null>(null);

  const [selectedResultId, setSelectedResultId] = useState<string | null>(
    results[results.length - 1]?.result_id ?? null
  );
  const [selectedNode, setSelectedNode] = useState<CandidateGraphNode | null>(null);
  const [selectedEdge, setSelectedEdge] = useState<CandidateGraphEdge | null>(null);

  // Comparison state
  const [compareIds, setCompareIds] = useState<string[]>([]);
  const [comparison, setComparison] = useState<DiscoveryComparisonReport | null>(null);
  const [comparing, setComparing] = useState(false);

  const selectedDataset = datasets.find((d) => d.dataset_id === datasetId) ?? datasets[0] ?? null;
  const selectedDatasetId = selectedDataset?.dataset_id ?? '';
  const activeAlgoDescriptor =
    algorithms.find((a) => a.algorithm_id === algorithm) ?? algorithms[0] ?? null;
  const activeResult =
    results.find((r) => r.result_id === selectedResultId) ?? results[results.length - 1] ?? null;

  const featureTypeByName = useMemo(() => {
    const map = new Map<string, string>();
    if (selectedDataset) {
      for (const f of selectedDataset.features) {
        map.set(f.name, f.data_type);
      }
    }
    return map;
  }, [selectedDataset]);

  const isNumericFeatureType = useCallback((dtype?: string): boolean => {
    if (!dtype) return true;
    return dtype === 'continuous' || dtype === 'binary' || dtype === 'count' || dtype === 'ordinal';
  }, []);

  useEffect(() => {
    if (!datasetId && datasets.length > 0) {
      setDatasetId(datasets[0].dataset_id);
    }
  }, [datasets, datasetId]);

  const pendingDraftRef = useRef<StagedDiscoveryConstraintDraft | null>(null);
  const [stagedBannerNote, setStagedBannerNote] = useState<string | null>(null);

  useEffect(() => {
    if (!selectedDatasetId) return;
    const ds = datasets.find((d) => d.dataset_id === selectedDatasetId);
    if (!ds) return;
    setDatasetVersion('raw');
    const allCols = ds.features.map((f) => f.name);
    const numericCols = ds.features
      .filter((f) => isNumericFeatureType(f.data_type))
      .map((f) => f.name);
    const defaultCols = numericCols.length >= 2 ? numericCols : allCols;
    setSelectedVars(defaultCols);
    setEdgeDraftSource(defaultCols[0] ?? allCols[0] ?? '');
    setEdgeDraftTarget(defaultCols[1] ?? allCols[1] ?? '');

    if (pendingDraftRef.current?.datasetId === selectedDatasetId) {
      setRequiredEdges(pendingDraftRef.current.requiredEdges);
      setForbiddenEdges(pendingDraftRef.current.forbiddenEdges);
      setTemporalTiers(pendingDraftRef.current.temporalTiers);
      setStagedBannerNote(pendingDraftRef.current.note);
      pendingDraftRef.current = null;
    } else {
      setRequiredEdges([]);
      setForbiddenEdges([]);
      setTemporalTiers([]);
    }
    setValidationReport(null);
    setRunError(null);
    setRunNotice(null);

    let active = true;
    cifApi
      .getProcessedVersions(selectedDatasetId)
      .then((list) => {
        if (active) setProcessedVersions(list);
      })
      .catch(() => {
        if (active) setProcessedVersions([]);
      });
    return () => {
      active = false;
    };
  }, [selectedDatasetId, isNumericFeatureType]);

  useEffect(() => {
    if (!stagedConstraintDraft) return;
    setActiveTab('configure');
    if (
      stagedConstraintDraft.datasetId !== selectedDatasetId &&
      datasets.some((d) => d.dataset_id === stagedConstraintDraft.datasetId)
    ) {
      pendingDraftRef.current = stagedConstraintDraft;
      setDatasetId(stagedConstraintDraft.datasetId);
    } else {
      setRequiredEdges(stagedConstraintDraft.requiredEdges);
      setForbiddenEdges(stagedConstraintDraft.forbiddenEdges);
      setTemporalTiers(stagedConstraintDraft.temporalTiers);
      setStagedBannerNote(stagedConstraintDraft.note);
    }
    onClearStagedConstraintDraft?.();
  }, [stagedConstraintDraft, datasets, selectedDatasetId, onClearStagedConstraintDraft]);

  const availableColumns = useMemo(() => {
    if (!selectedDataset) return [];
    if (datasetVersion !== 'raw') {
      const proc = processedVersions.find((p) => p.processed_dataset_id === datasetVersion);
      if (proc) return proc.output_columns;
    }
    return selectedDataset.features.map((f) => f.name);
  }, [selectedDataset, datasetVersion, processedVersions]);

  const numericAvailableColumns = useMemo(() => {
    if (datasetVersion !== 'raw') return availableColumns;
    return availableColumns.filter((col) => isNumericFeatureType(featureTypeByName.get(col)));
  }, [availableColumns, datasetVersion, featureTypeByName, isNumericFeatureType]);

  const selectedNonNumericVars = useMemo(() => {
    if (datasetVersion !== 'raw') return [];
    return selectedVars.filter((col) => !isNumericFeatureType(featureTypeByName.get(col)));
  }, [selectedVars, datasetVersion, featureTypeByName, isNumericFeatureType]);

  useEffect(() => {
    if (datasetVersion === 'raw' || availableColumns.length === 0) return;
    setSelectedVars((prev) => {
      const validPrev = prev.filter((c) => availableColumns.includes(c));
      return validPrev.length >= 2 ? validPrev : availableColumns;
    });
    setEdgeDraftSource((prev) =>
      availableColumns.includes(prev) ? prev : (availableColumns[0] ?? '')
    );
    setEdgeDraftTarget((prev) =>
      availableColumns.includes(prev) ? prev : (availableColumns[1] ?? '')
    );
    setValidationReport(null);
    setRunError(null);
  }, [datasetVersion, availableColumns]);

  const buildConfig = useCallback((): DiscoveryConfig => {
    const latents = suspectedLatents
      .split(',')
      .map((s) => s.trim())
      .filter(Boolean);
    const bgAssumptions = backgroundAssumptions
      .split('\n')
      .map((s) => s.trim())
      .filter(Boolean);

    return {
      dataset_id: selectedDataset?.dataset_id ?? '',
      dataset_version: datasetVersion,
      selected_variables: selectedVars,
      algorithm,
      alpha: Number(alpha),
      independence_test: indepTest,
      score_function: scoreFunction,
      max_parents: maxParents.trim() ? Number(maxParents) : null,
      missing_data_policy: missingPolicy,
      random_seed: Number(randomSeed),
      domain_knowledge: {
        required_edges: requiredEdges,
        forbidden_edges: forbiddenEdges,
        temporal_tiers: temporalTiers,
        variable_roles: {},
        known_domain_constraints: [],
        potential_confounders: [],
        suspected_latent_confounders: latents,
        background_assumptions: bgAssumptions,
      },
      stability: {
        enabled: stabilityEnabled,
        bootstrap_resamples: Number(bootstrapResamples),
        sample_fraction: 0.85,
        random_seed: Number(randomSeed),
      },
      graph_name: graphName.trim() || null,
      notes: '',
    };
  }, [
    selectedDataset,
    datasetVersion,
    selectedVars,
    algorithm,
    alpha,
    indepTest,
    scoreFunction,
    maxParents,
    missingPolicy,
    randomSeed,
    requiredEdges,
    forbiddenEdges,
    temporalTiers,
    suspectedLatents,
    backgroundAssumptions,
    stabilityEnabled,
    bootstrapResamples,
    graphName,
  ]);

  const toggleVariable = (col: string) => {
    setSelectedVars((prev) =>
      prev.includes(col) ? prev.filter((c) => c !== col) : [...prev, col]
    );
  };

  const addConstraintEdge = (kind: 'required' | 'forbidden') => {
    if (!edgeDraftSource || !edgeDraftTarget) return;
    const spec: DirectedEdgeSpec = {
      source: edgeDraftSource,
      target: edgeDraftTarget,
      rationale: edgeDraftRationale.trim(),
    };
    if (kind === 'required') {
      setRequiredEdges((prev) => [...prev, spec]);
    } else {
      setForbiddenEdges((prev) => [...prev, spec]);
    }
    setEdgeDraftRationale('');
  };

  const addTemporalTier = () => {
    const vars = tierDraftVars
      .split(',')
      .map((s) => s.trim())
      .filter(Boolean);
    if (vars.length === 0) return;
    setTemporalTiers((prev) => [
      ...prev,
      { tier: Number(tierDraftNum), variables: vars, description: `Tier ${tierDraftNum}` },
    ]);
    setTierDraftNum((n) => n + 1);
    setTierDraftVars('');
  };

  const validateClientConfig = useCallback((): string | null => {
    if (!selectedDataset) {
      return 'Select a registered dataset before running or validating causal discovery.';
    }
    if (selectedVars.length < 2) {
      return 'Select at least 2 variables for causal discovery.';
    }
    if (algorithm === 'pc' && (!Number.isFinite(alpha) || alpha <= 0 || alpha >= 0.5)) {
      return 'Significance level (alpha) must be strictly between 0 and 0.5 (e.g., 0.05).';
    }
    if (algorithm === 'ges' && maxParents.trim() !== '') {
      const parsedMaxP = Number(maxParents);
      if (!Number.isInteger(parsedMaxP) || parsedMaxP < 1 || parsedMaxP > 20) {
        return 'Optional Max Parents (maxP) must be an integer between 1 and 20.';
      }
    }
    if (!Number.isFinite(randomSeed) || randomSeed < 0 || !Number.isInteger(randomSeed)) {
      return 'Random seed must be a non-negative integer.';
    }
    if (
      stabilityEnabled &&
      (!Number.isInteger(bootstrapResamples) || bootstrapResamples < 2 || bootstrapResamples > 50)
    ) {
      return 'Bootstrap resamples must be an integer between 2 and 50 when stability assessment is enabled.';
    }
    return null;
  }, [
    selectedDataset,
    selectedVars.length,
    algorithm,
    alpha,
    maxParents,
    randomSeed,
    stabilityEnabled,
    bootstrapResamples,
  ]);

  const handleValidate = async () => {
    const clientErr = validateClientConfig();
    if (clientErr) {
      setValidationReport(null);
      setRunNotice(null);
      setRunError(clientErr);
      return;
    }
    setValidating(true);
    setRunError(null);
    setRunNotice(null);
    try {
      const report = await cifApi.validateDiscoveryConfig(buildConfig());
      setValidationReport(report);
    } catch (err) {
      setRunNotice(null);
      const embedded = extractValidationReportFromError<DiscoveryValidationReport>(err);
      if (embedded) setValidationReport(embedded);
      setRunError(formatApiError(err, 'Validation request failed.'));
    } finally {
      setValidating(false);
    }
  };

  const handleRunDiscovery = async (e: React.FormEvent) => {
    e.preventDefault();
    const clientErr = validateClientConfig();
    if (clientErr) {
      setValidationReport(null);
      setRunNotice(null);
      setRunError(clientErr);
      return;
    }
    setRunning(true);
    setRunError(null);
    setRunNotice(null);
    setValidationReport(null);
    try {
      const res = await cifApi.runCausalDiscovery(buildConfig());
      setSelectedResultId(res.result_id);
      setSelectedNode(null);
      setSelectedEdge(null);
      await onDiscoveryCompleted(res);
      setRunNotice(
        `Discovery completed: candidate graph ${res.graph_id} (${res.candidate_graph.structure_type}, ${res.candidate_graph.edges.length} edge(s)) in ${res.execution_duration_ms} ms.`
      );
    } catch (err) {
      setRunNotice(null);
      const embedded = extractValidationReportFromError<DiscoveryValidationReport>(err);
      if (embedded) setValidationReport(embedded);
      setRunError(formatApiError(err, 'Causal discovery execution failed.'));
    } finally {
      setRunning(false);
    }
  };

  const handleExportGraphJson = (rec: DiscoveryResultRecord) => {
    const blob = new Blob([JSON.stringify(rec, null, 2)], { type: 'application/json' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `${rec.graph_id}_candidate_causal_graph.json`;
    a.click();
    URL.revokeObjectURL(url);
  };

  const handleCompare = async () => {
    if (compareIds.length < 2) return;
    setComparing(true);
    setRunError(null);
    try {
      const report = await cifApi.compareDiscoveryResults(compareIds);
      setComparison(report);
    } catch (err) {
      setRunError(formatApiError(err, 'Comparison failed.'));
    } finally {
      setComparing(false);
    }
  };

  return (
    <>
      <div className="cif-page-header">
        <div>
          <h2>Causal Knowledge &amp; Discovery Workspace</h2>
          <p>
            Combine domain knowledge constraints with established{' '}
            <span className="cif-mono">causal-learn</span> structure search (PC &amp; GES) to
            generate, validate, inspect, and compare <strong>candidate causal graphs</strong>.
          </p>
        </div>
        <div style={{ display: 'flex', gap: '0.5rem', flexWrap: 'wrap' }}>
          <span className="cif-badge cif-badge-amber">Candidate Graph Only · Not Proven SCM</span>
        </div>
      </div>

      <div className="cif-banner cif-banner-warning">
        <ShieldAlert size={20} style={{ color: 'var(--amber-accent)', flexShrink: 0, marginTop: 2 }} />
        <div>
          <strong>Scientific Integrity Notice:</strong> Observational causal discovery outputs a{' '}
          <strong>candidate causal structure</strong> (typically a Markov Equivalence Class / CPDAG)
          under untestable assumptions (Causal Sufficiency, Markov, Faithfulness). Undirected edges
          remain intentionally unoriented, and domain constraints are stored separately from
          empirical edges.
        </div>
      </div>

      <AdaptiveGuidanceBanner
        datasetId={selectedDataset?.dataset_id}
        workspaceId="causal_discovery_identification"
      />

      <div className="cif-tabs" role="tablist" aria-label="Causal Discovery Sections">
        <button
          type="button"
          role="tab"
          aria-selected={activeTab === 'configure'}
          className={`cif-tab-btn ${activeTab === 'configure' ? 'active' : ''}`}
          onClick={() => setActiveTab('configure')}
        >
          <Network size={15} /> Configure &amp; Domain Knowledge
        </button>
        <button
          type="button"
          role="tab"
          aria-selected={activeTab === 'graph'}
          className={`cif-tab-btn ${activeTab === 'graph' ? 'active' : ''}`}
          onClick={() => setActiveTab('graph')}
        >
          <Network size={15} /> Candidate Graph &amp; Validation
        </button>
        <button
          type="button"
          role="tab"
          aria-selected={activeTab === 'compare'}
          className={`cif-tab-btn ${activeTab === 'compare' ? 'active' : ''}`}
          onClick={() => setActiveTab('compare')}
        >
          <GitCompare size={15} /> Algorithm Comparison
        </button>
        <button
          type="button"
          role="tab"
          aria-selected={activeTab === 'history'}
          className={`cif-tab-btn ${activeTab === 'history' ? 'active' : ''}`}
          onClick={() => setActiveTab('history')}
        >
          <History size={15} /> Discovery History ({results.length})
        </button>
      </div>

      {activeTab === 'configure' && (
        <div className="cif-datasets-layout">
          <div className="cif-card">
            <h3>Discovery &amp; Domain Knowledge Configuration</h3>

            {stagedBannerNote && (
              <div className="cif-banner" role="status" style={{ marginBottom: '0.85rem' }}>
                <CheckCircle2 size={18} style={{ color: '#34d399', flexShrink: 0 }} />
                <span>{stagedBannerNote}</span>
              </div>
            )}

            {datasets.length === 0 ? (
              <p style={{ color: 'var(--text-muted)', fontSize: '0.88rem' }}>
                No datasets available. Upload a numeric CSV, Excel, or JSON dataset in{' '}
                <strong>Dataset Management</strong> first.
              </p>
            ) : (
              <form className="cif-form" onSubmit={handleRunDiscovery} noValidate>
                <div className="cif-form-row-2">
                  <div className="cif-field">
                    <label htmlFor="cd-dataset">Dataset</label>
                    <select
                      id="cd-dataset"
                      className="cif-select cif-mono"
                      value={selectedDataset?.dataset_id ?? ''}
                      onChange={(e) => setDatasetId(e.target.value)}
                    >
                      {datasets.map((ds) => (
                        <option key={ds.dataset_id} value={ds.dataset_id}>
                          {ds.dataset_id} — {ds.name}
                        </option>
                      ))}
                    </select>
                  </div>

                  <div className="cif-field">
                    <label htmlFor="cd-version">Dataset Version</label>
                    <select
                      id="cd-version"
                      className="cif-select cif-mono"
                      value={datasetVersion}
                      onChange={(e) => setDatasetVersion(e.target.value)}
                    >
                      <option value="raw">raw (Observed Original)</option>
                      {processedVersions.map((p) => (
                        <option key={p.processed_dataset_id} value={p.processed_dataset_id}>
                          {p.processed_dataset_id} (Processed)
                        </option>
                      ))}
                    </select>
                  </div>
                </div>

                <div className="cif-form-section">
                  <div className="cif-form-section-header">
                    <h4 className="cif-form-section-title">
                      Variable Selection ({selectedVars.length} selected, min 2)
                    </h4>
                    <div style={{ display: 'flex', gap: '0.45rem', flexWrap: 'wrap' }}>
                      <button
                        type="button"
                        className="cif-chip-toggle"
                        onClick={() => setSelectedVars(numericAvailableColumns)}
                      >
                        Select Numeric Only
                      </button>
                      <button
                        type="button"
                        className="cif-chip-toggle"
                        onClick={() => setSelectedVars(availableColumns)}
                      >
                        Select All
                      </button>
                      <button
                        type="button"
                        className="cif-chip-toggle"
                        onClick={() => setSelectedVars([])}
                      >
                        Clear
                      </button>
                    </div>
                  </div>
                  <div className="cif-chip-selector">
                    {availableColumns.map((col) => {
                      const active = selectedVars.includes(col);
                      const dtype = datasetVersion === 'raw' ? featureTypeByName.get(col) : undefined;
                      const nonNumeric = dtype !== undefined && !isNumericFeatureType(dtype);
                      return (
                        <button
                          key={col}
                          type="button"
                          className={`cif-chip-toggle ${active ? 'selected' : ''}`}
                          onClick={() => toggleVariable(col)}
                          title={
                            nonNumeric
                              ? `${col} (${dtype}) — non-numeric; PC/GES require numeric columns`
                              : dtype
                                ? `${col} (${dtype})`
                                : col
                          }
                        >
                          {active ? `✓ ${col}` : col}
                          {nonNumeric ? ` (${dtype})` : ''}
                        </button>
                      );
                    })}
                  </div>
                  {selectedNonNumericVars.length > 0 && (
                    <div className="cif-banner cif-banner-warning" style={{ marginTop: '0.6rem' }}>
                      <AlertTriangle size={16} style={{ flexShrink: 0 }} />
                      <span>
                        Selected non-numeric variable(s):{' '}
                        <span className="cif-mono">{selectedNonNumericVars.join(', ')}</span>. CIF
                        does not silently encode categorical strings into numbers; deselect them or
                        explicitly encode them in Stage 2 preprocessing before running PC/GES.
                      </span>
                    </div>
                  )}
                </div>

                <div className="cif-form-row-2">
                  <div className="cif-field">
                    <label htmlFor="cd-algorithm">Discovery Algorithm</label>
                    <select
                      id="cd-algorithm"
                      className="cif-select"
                      value={algorithm}
                      onChange={(e) => setAlgorithm(e.target.value as DiscoveryAlgorithmId)}
                    >
                      <option value="pc">PC Algorithm (Constraint-Based)</option>
                      <option value="ges">GES Algorithm (Score-Based)</option>
                    </select>
                  </div>

                  <div className="cif-field">
                    <label htmlFor="cd-missing-policy">Missing Data Policy</label>
                    <select
                      id="cd-missing-policy"
                      className="cif-select cif-mono"
                      value={missingPolicy}
                      onChange={(e) => setMissingPolicy(e.target.value as MissingDataPolicy)}
                    >
                      <option value="fail_on_missing">fail_on_missing (Strict)</option>
                      <option value="complete_case_explicit">complete_case_explicit</option>
                      <option value="flag_and_preserve">flag_and_preserve</option>
                    </select>
                  </div>
                </div>

                {algorithm === 'pc' ? (
                  <div className="cif-form-row-2">
                    <div className="cif-field">
                      <label htmlFor="cd-indep-test">PC Conditional Independence Test</label>
                      <select
                        id="cd-indep-test"
                        className="cif-select cif-mono"
                        value={indepTest}
                        onChange={(e) => setIndepTest(e.target.value as PCIndependenceTest)}
                      >
                        <option value="fisherz">fisherz (Continuous Gaussian)</option>
                        <option value="chisq">chisq (Discrete Integer)</option>
                        <option value="gsq">gsq (Discrete Integer)</option>
                      </select>
                    </div>
                    <div className="cif-field">
                      <label htmlFor="cd-alpha">Significance Level (alpha)</label>
                      <input
                        id="cd-alpha"
                        type="number"
                        step="0.001"
                        min="0.001"
                        max="0.49"
                        className="cif-input cif-mono"
                        value={alpha}
                        onChange={(e) => setAlpha(Number(e.target.value))}
                      />
                    </div>
                  </div>
                ) : (
                  <div className="cif-form-row-2">
                    <div className="cif-field">
                      <label htmlFor="cd-score-func">GES Score Function</label>
                      <select
                        id="cd-score-func"
                        className="cif-select cif-mono"
                        value={scoreFunction}
                        onChange={(e) => setScoreFunction(e.target.value as GESScoreFunction)}
                      >
                        <option value="local_score_BIC">local_score_BIC (Continuous)</option>
                        <option value="local_score_BIC_from_cov">
                          local_score_BIC_from_cov (Continuous)
                        </option>
                        <option value="local_score_BDeu">local_score_BDeu (Discrete)</option>
                      </select>
                    </div>
                    <div className="cif-field">
                      <label htmlFor="cd-max-parents">Optional Max Parents (maxP)</label>
                      <input
                        id="cd-max-parents"
                        type="number"
                        min="1"
                        max="20"
                        className="cif-input cif-mono"
                        placeholder="Unbounded if empty"
                        value={maxParents}
                        onChange={(e) => setMaxParents(e.target.value)}
                      />
                    </div>
                  </div>
                )}

                <div className="cif-form-section">
                  <h4 className="cif-form-section-title">
                    Domain Knowledge: Required &amp; Forbidden Edges
                  </h4>
                  <div className="cif-causal-features-grid">
                    <div className="cif-field">
                      <label htmlFor="cd-edge-src">Source</label>
                      <select
                        id="cd-edge-src"
                        className="cif-select cif-mono"
                        value={edgeDraftSource}
                        onChange={(e) => setEdgeDraftSource(e.target.value)}
                      >
                        {availableColumns.map((c) => (
                          <option key={c} value={c}>
                            {c}
                          </option>
                        ))}
                      </select>
                    </div>
                    <div className="cif-field">
                      <label htmlFor="cd-edge-tgt">Target</label>
                      <select
                        id="cd-edge-tgt"
                        className="cif-select cif-mono"
                        value={edgeDraftTarget}
                        onChange={(e) => setEdgeDraftTarget(e.target.value)}
                      >
                        {availableColumns.map((c) => (
                          <option key={c} value={c}>
                            {c}
                          </option>
                        ))}
                      </select>
                    </div>
                    <div className="cif-field">
                      <label htmlFor="cd-edge-rationale">Rationale</label>
                      <input
                        id="cd-edge-rationale"
                        className="cif-input"
                        placeholder="Domain justification"
                        value={edgeDraftRationale}
                        onChange={(e) => setEdgeDraftRationale(e.target.value)}
                      />
                    </div>
                  </div>
                  <div style={{ display: 'flex', gap: '0.5rem', flexWrap: 'wrap' }}>
                    <button
                      type="button"
                      className="cif-btn cif-btn-secondary"
                      onClick={() => addConstraintEdge('required')}
                    >
                      <Plus size={14} /> Add Required Edge
                    </button>
                    <button
                      type="button"
                      className="cif-btn cif-btn-secondary"
                      onClick={() => addConstraintEdge('forbidden')}
                    >
                      <Plus size={14} /> Add Forbidden Edge
                    </button>
                  </div>

                  {(requiredEdges.length > 0 || forbiddenEdges.length > 0) && (
                    <div style={{ display: 'flex', flexDirection: 'column', gap: '0.35rem' }}>
                      {requiredEdges.map((e, idx) => (
                        <div
                          key={`req-${idx}`}
                          style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}
                        >
                          <span className="cif-badge cif-badge-emerald">
                            REQUIRED: {e.source} → {e.target}
                          </span>
                          <button
                            type="button"
                            className="cif-chip-toggle"
                            onClick={() =>
                              setRequiredEdges((prev) => prev.filter((_, i) => i !== idx))
                            }
                          >
                            <Trash2 size={12} />
                          </button>
                        </div>
                      ))}
                      {forbiddenEdges.map((e, idx) => (
                        <div
                          key={`forb-${idx}`}
                          style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}
                        >
                          <span className="cif-badge cif-badge-rose">
                            FORBIDDEN: {e.source} ↛ {e.target}
                          </span>
                          <button
                            type="button"
                            className="cif-chip-toggle"
                            onClick={() =>
                              setForbiddenEdges((prev) => prev.filter((_, i) => i !== idx))
                            }
                          >
                            <Trash2 size={12} />
                          </button>
                        </div>
                      ))}
                    </div>
                  )}
                </div>

                <div className="cif-form-section">
                  <h4 className="cif-form-section-title">
                    Temporal Ordering Tiers &amp; Background Assumptions
                  </h4>
                  <div className="cif-form-row-2">
                    <div className="cif-field">
                      <label htmlFor="cd-tier-num">Tier Index (0 = Earliest)</label>
                      <input
                        id="cd-tier-num"
                        type="number"
                        min="0"
                        className="cif-input cif-mono"
                        value={tierDraftNum}
                        onChange={(e) => setTierDraftNum(Number(e.target.value))}
                      />
                    </div>
                    <div className="cif-field">
                      <label htmlFor="cd-tier-vars">Variables in Tier (comma-separated)</label>
                      <input
                        id="cd-tier-vars"
                        className="cif-input cif-mono"
                        placeholder="e.g., x_cause, y_cause"
                        value={tierDraftVars}
                        onChange={(e) => setTierDraftVars(e.target.value)}
                      />
                    </div>
                  </div>
                  <button
                    type="button"
                    className="cif-btn cif-btn-secondary"
                    style={{ width: 'fit-content' }}
                    onClick={addTemporalTier}
                  >
                    <Plus size={14} /> Add Temporal Tier
                  </button>
                  {temporalTiers.length > 0 && (
                    <div style={{ display: 'flex', gap: '0.4rem', flexWrap: 'wrap' }}>
                      {temporalTiers.map((t, idx) => (
                        <span key={`t-${idx}`} className="cif-badge cif-badge-blue">
                          Tier {t.tier}: {t.variables.join(', ')}
                        </span>
                      ))}
                    </div>
                  )}

                  <div className="cif-form-row-2">
                    <div className="cif-field">
                      <label htmlFor="cd-latents">Suspected Latent Confounders</label>
                      <input
                        id="cd-latents"
                        className="cif-input"
                        placeholder="Comma-separated unmeasured variables"
                        value={suspectedLatents}
                        onChange={(e) => setSuspectedLatents(e.target.value)}
                      />
                    </div>
                    <div className="cif-field">
                      <label htmlFor="cd-graph-name">Optional Graph Name</label>
                      <input
                        id="cd-graph-name"
                        className="cif-input"
                        placeholder="e.g., Baseline PC Candidate Graph"
                        value={graphName}
                        onChange={(e) => setGraphName(e.target.value)}
                      />
                    </div>
                  </div>

                  <div className="cif-field">
                    <label htmlFor="cd-bg-assumptions">Background Assumptions (one per line)</label>
                    <textarea
                      id="cd-bg-assumptions"
                      rows={2}
                      className="cif-textarea"
                      placeholder="Document domain assumptions preserved alongside discovery provenance..."
                      value={backgroundAssumptions}
                      onChange={(e) => setBackgroundAssumptions(e.target.value)}
                    />
                  </div>
                </div>

                <div className="cif-form-section">
                  <h4 className="cif-form-section-title">
                    Optional Bootstrap Edge Stability &amp; Reproducibility
                  </h4>
                  <div className="cif-form-row-2">
                    <div className="cif-field">
                      <label htmlFor="cd-seed">Random Seed</label>
                      <input
                        id="cd-seed"
                        type="number"
                        min="0"
                        className="cif-input cif-mono"
                        value={randomSeed}
                        onChange={(e) => setRandomSeed(Number(e.target.value))}
                      />
                    </div>
                    <div className="cif-field">
                      <label htmlFor="cd-boot-n">Bootstrap Resamples (when enabled)</label>
                      <input
                        id="cd-boot-n"
                        type="number"
                        min="2"
                        max="50"
                        className="cif-input cif-mono"
                        value={bootstrapResamples}
                        onChange={(e) => setBootstrapResamples(Number(e.target.value))}
                        disabled={!stabilityEnabled}
                      />
                    </div>
                  </div>
                  <label className="cif-checkbox-row">
                    <input
                      type="checkbox"
                      checked={stabilityEnabled}
                      onChange={(e) => setStabilityEnabled(e.target.checked)}
                    />
                    Run bootstrap edge stability assessment (empirical frequency only — not causal probability)
                  </label>
                </div>

                <div className="cif-form-actions">
                  <button
                    type="submit"
                    className="cif-btn"
                    disabled={running || validating}
                  >
                    <Play size={15} /> {running ? 'Running Discovery...' : 'Run Causal Discovery'}
                  </button>
                  <button
                    type="button"
                    className="cif-btn cif-btn-secondary"
                    disabled={validating || running}
                    onClick={handleValidate}
                  >
                    {validating ? 'Validating...' : 'Validate Config & Constraints'}
                  </button>
                </div>
              </form>
            )}

            {runError && (
              <div className="cif-banner cif-banner-error" role="alert" style={{ marginTop: '1rem' }}>
                <AlertTriangle size={18} style={{ color: '#fb7185', flexShrink: 0 }} />
                <span>{runError}</span>
              </div>
            )}

            {validationReport && !runError && (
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
                      ? `Discovery configuration valid (${validationReport.row_count} rows, ${validationReport.selected_variables.length} variables).`
                      : 'Discovery configuration validation failed:'}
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

            {runNotice && (
              <div className="cif-banner" style={{ marginTop: '1rem' }}>
                <CheckCircle2 size={18} style={{ color: '#34d399', flexShrink: 0 }} />
                <div>
                  <strong>{runNotice}</strong>{' '}
                  <button
                    type="button"
                    className="cif-btn cif-btn-secondary"
                    style={{ padding: '0.22rem 0.6rem', fontSize: '0.76rem', marginLeft: '0.4rem' }}
                    onClick={() => setActiveTab('graph')}
                  >
                    Inspect Candidate Graph
                  </button>
                  {onProceedToIdentification && activeResult && (
                    <button
                      type="button"
                      className="cif-btn"
                      style={{ padding: '0.22rem 0.6rem', fontSize: '0.76rem', marginLeft: '0.4rem' }}
                      onClick={() => onProceedToIdentification(activeResult.graph_id)}
                    >
                      Run Stage 6 Identification
                    </button>
                  )}
                </div>
              </div>
            )}
          </div>

          <div style={{ display: 'flex', flexDirection: 'column', gap: '1.15rem' }}>
            {activeAlgoDescriptor && (
              <div className="cif-card">
                <h3>{activeAlgoDescriptor.display_name} — Assumptions &amp; Limitations</h3>
                <div className="cif-mono" style={{ fontSize: '0.76rem', color: 'var(--text-muted)', marginBottom: '0.6rem' }}>
                  {activeAlgoDescriptor.library_name} {activeAlgoDescriptor.library_version} ·{' '}
                  {activeAlgoDescriptor.paradigm}
                </div>
                <p style={{ fontSize: '0.85rem', color: 'var(--text-secondary)', marginTop: 0 }}>
                  {activeAlgoDescriptor.method_details}
                </p>
                <div className="cif-kpi-label">Statistical Assumptions</div>
                <ul className="cif-list">
                  {activeAlgoDescriptor.statistical_assumptions.map((a) => (
                    <li key={a}>{a}</li>
                  ))}
                </ul>
                <div className="cif-kpi-label" style={{ marginTop: '0.85rem' }}>
                  Known Limitations
                </div>
                <ul className="cif-list">
                  {activeAlgoDescriptor.known_limitations.map((l) => (
                    <li key={l}>{l}</li>
                  ))}
                </ul>
              </div>
            )}

            <div className="cif-card">
              <h3>Pre-Discovery Validation &amp; Job Status</h3>
              {validationReport && (
                <div style={{ marginBottom: '0.85rem' }}>
                  <span
                    className={`cif-badge ${
                      validationReport.valid ? 'cif-badge-emerald' : 'cif-badge-rose'
                    }`}
                  >
                    {validationReport.valid ? 'Validation Passed' : 'Validation Failed'}
                  </span>
                  {validationReport.errors.length > 0 && (
                    <ul className="cif-list" style={{ color: '#fda4af' }}>
                      {validationReport.errors.map((e) => (
                        <li key={e}>{e}</li>
                      ))}
                    </ul>
                  )}
                  {validationReport.warnings.length > 0 && (
                    <ul className="cif-list" style={{ color: '#fcd34d' }}>
                      {validationReport.warnings.map((w) => (
                        <li key={w}>{w}</li>
                      ))}
                    </ul>
                  )}
                </div>
              )}

              {jobs.length === 0 ? (
                <p style={{ color: 'var(--text-muted)', fontSize: '0.85rem', marginBottom: 0 }}>
                  No discovery jobs executed yet.
                </p>
              ) : (
                <div className="cif-table-wrap">
                  <table className="cif-table">
                    <thead>
                      <tr>
                        <th>Job</th>
                        <th>Algo</th>
                        <th>Status</th>
                        <th>Graph</th>
                      </tr>
                    </thead>
                    <tbody>
                      {jobs.slice(-5).reverse().map((j) => (
                        <tr key={j.job_id}>
                          <td className="cif-mono">{j.job_id}</td>
                          <td className="cif-mono">{j.algorithm}</td>
                          <td>
                            <span
                              className={`cif-badge ${
                                j.status === 'completed'
                                  ? 'cif-badge-emerald'
                                  : j.status === 'failed'
                                    ? 'cif-badge-rose'
                                    : 'cif-badge-amber'
                              }`}
                            >
                              {j.status}
                            </span>
                          </td>
                          <td className="cif-mono">{j.graph_id ?? '—'}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              )}
            </div>
          </div>
        </div>
      )}

      {activeTab === 'graph' && (
        <>
          {!activeResult ? (
            <div className="cif-card">
              <p style={{ color: 'var(--text-muted)', margin: 0 }}>
                No candidate causal graph discovered yet. Run PC or GES in the{' '}
                <strong>Configure &amp; Domain Knowledge</strong> tab to inspect a real candidate
                graph (no fabricated example graphs are shown).
              </p>
            </div>
          ) : (
            <div style={{ display: 'flex', flexDirection: 'column', gap: '1.15rem' }}>
              <div className="cif-card">
                <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', flexWrap: 'wrap', gap: '0.75rem' }}>
                  <div>
                    <h3 style={{ margin: 0 }}>{activeResult.candidate_graph.name}</h3>
                    <div className="cif-mono" style={{ fontSize: '0.78rem', color: 'var(--text-muted)', marginTop: 4 }}>
                      result={activeResult.result_id} · graph={activeResult.graph_id} ·{' '}
                      {activeResult.algorithm_display_name} · structure=
                      {activeResult.candidate_graph.structure_type}
                    </div>
                  </div>
                  <div style={{ display: 'flex', gap: '0.5rem', flexWrap: 'wrap' }}>
                    <select
                      aria-label="Select discovery result"
                      className="cif-select cif-mono"
                      style={{ width: 'auto' }}
                      value={activeResult.result_id}
                      onChange={(e) => {
                        setSelectedResultId(e.target.value);
                        setSelectedNode(null);
                        setSelectedEdge(null);
                      }}
                    >
                      {results.map((r) => (
                        <option key={r.result_id} value={r.result_id}>
                          {r.result_id} — {r.algorithm.toUpperCase()} ({r.candidate_graph.edges.length} edges)
                        </option>
                      ))}
                    </select>
                    <button
                      type="button"
                      className="cif-btn cif-btn-secondary"
                      onClick={() => handleExportGraphJson(activeResult)}
                    >
                      <Download size={14} /> Export Graph JSON
                    </button>
                  </div>
                </div>
              </div>

              <div className="cif-datasets-layout">
                <div className="cif-card">
                  <CandidateGraphCanvas
                    graph={activeResult.candidate_graph}
                    selectedNodeId={selectedNode?.node_id ?? null}
                    selectedEdgeId={selectedEdge?.edge_id ?? null}
                    onSelectNode={(n) => {
                      setSelectedNode(n);
                      setSelectedEdge(null);
                    }}
                    onSelectEdge={(e) => {
                      setSelectedEdge(e);
                      setSelectedNode(null);
                    }}
                  />
                </div>

                <div style={{ display: 'flex', flexDirection: 'column', gap: '1.15rem' }}>
                  <div className="cif-card">
                    <h3>Node &amp; Edge Inspector</h3>
                    {selectedNode ? (
                      <div className="cif-mono" style={{ fontSize: '0.82rem', lineHeight: 1.7 }}>
                        <div><strong>Node:</strong> {selectedNode.feature_name}</div>
                        <div><strong>Data Type:</strong> {selectedNode.data_type}</div>
                        <div><strong>Role:</strong> {selectedNode.variable_role}</div>
                        <div><strong>Source Dataset:</strong> {selectedNode.source_dataset}</div>
                        <div><strong>Temporal Tier:</strong> {selectedNode.temporal_tier ?? 'Unassigned'}</div>
                      </div>
                    ) : selectedEdge ? (
                      <div className="cif-mono" style={{ fontSize: '0.82rem', lineHeight: 1.7 }}>
                        <div><strong>Edge:</strong> {selectedEdge.source} → {selectedEdge.target}</div>
                        <div><strong>Edge Type:</strong> {selectedEdge.edge_type}</div>
                        <div><strong>Origin:</strong> {selectedEdge.origin}</div>
                        <div><strong>Orientation:</strong> {selectedEdge.orientation_status}</div>
                        <div><strong>Method:</strong> {selectedEdge.discovery_method}</div>
                        {selectedEdge.stability_frequency !== null && (
                          <div>
                            <strong>Bootstrap Frequency:</strong>{' '}
                            {(selectedEdge.stability_frequency * 100).toFixed(1)}% (stability only)
                          </div>
                        )}
                      </div>
                    ) : (
                      <p style={{ color: 'var(--text-muted)', fontSize: '0.85rem', margin: 0 }}>
                        Click any node or edge in the candidate graph to inspect its type, role,
                        origin (user domain knowledge vs. algorithm candidate), and orientation
                        status.
                      </p>
                    )}
                  </div>

                  <div className="cif-card">
                    <h3>Graph Validation Report</h3>
                    <div style={{ display: 'flex', gap: '0.45rem', flexWrap: 'wrap', marginBottom: '0.65rem' }}>
                      <span
                        className={`cif-badge ${
                          activeResult.graph_validation.valid ? 'cif-badge-emerald' : 'cif-badge-rose'
                        }`}
                      >
                        {activeResult.graph_validation.valid ? 'Structurally Valid' : 'Invalid Structure'}
                      </span>
                      <span className="cif-badge cif-badge-blue">
                        {activeResult.graph_validation.structure_type}
                      </span>
                      <span className="cif-badge cif-badge-amber">
                        Cycles: {activeResult.graph_validation.has_cycles ? 'Detected' : 'None'}
                      </span>
                    </div>
                    <div className="cif-mono" style={{ fontSize: '0.78rem', color: 'var(--text-secondary)' }}>
                      Directed: {activeResult.candidate_graph.directed_edge_count} · Undirected:{' '}
                      {activeResult.candidate_graph.undirected_edge_count} · Partial:{' '}
                      {activeResult.candidate_graph.partially_directed_edge_count} · Unresolved:{' '}
                      {activeResult.candidate_graph.unresolved_edge_count} · User Edges:{' '}
                      {activeResult.candidate_graph.user_specified_edge_count}
                    </div>
                    {activeResult.graph_validation.warnings.length > 0 && (
                      <ul className="cif-list">
                        {activeResult.graph_validation.warnings.map((w) => (
                          <li key={w}>{w}</li>
                        ))}
                      </ul>
                    )}
                  </div>

                  <div className="cif-card">
                    <h3>Recorded Assumptions &amp; Provenance</h3>
                    <p style={{ fontSize: '0.82rem', color: 'var(--text-secondary)', marginTop: 0 }}>
                      {activeResult.epistemic_disclaimer}
                    </p>
                    <div className="cif-mono" style={{ fontSize: '0.75rem', color: 'var(--text-muted)' }}>
                      config_hash={activeResult.config_hash.slice(0, 14)}... | causal-learn=
                      {activeResult.library_versions['causal-learn'] ?? 'unknown'}
                    </div>
                    <ul className="cif-list">
                      {activeResult.assumptions.slice(0, 5).map((a) => (
                        <li key={a.assumption_id}>
                          <strong>{a.name}:</strong> {a.description}
                        </li>
                      ))}
                    </ul>
                  </div>
                </div>
              </div>

              {activeResult.stability_results && (
                <div className="cif-card">
                  <h3>Bootstrap Edge Stability Assessment</h3>
                  <p style={{ color: '#fbbf24', fontSize: '0.84rem', marginTop: 0 }}>
                    {activeResult.stability_disclaimer}
                  </p>
                  <div className="cif-table-wrap">
                    <table className="cif-table">
                      <thead>
                        <tr>
                          <th>Edge</th>
                          <th>Type</th>
                          <th>Empirical Frequency</th>
                          <th>Resamples</th>
                        </tr>
                      </thead>
                      <tbody>
                        {activeResult.stability_results.map((st) => (
                          <tr key={st.edge_key}>
                            <td className="cif-mono">{st.edge_key}</td>
                            <td className="cif-mono">{st.edge_type}</td>
                            <td className="cif-mono">{(st.resample_frequency * 100).toFixed(1)}%</td>
                            <td className="cif-mono">
                              {st.resamples_present} / {st.total_resamples}
                            </td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                </div>
              )}
            </div>
          )}
        </>
      )}

      {activeTab === 'compare' && (
        <div className="cif-card">
          <h3>Compare Discovery Results (Algorithms / Seeds)</h3>
          {results.length < 2 ? (
            <p style={{ color: 'var(--text-muted)', marginBottom: 0 }}>
              Run at least 2 causal discovery executions (e.g., PC vs. GES) to compare skeleton
              agreement and orientation differences.
            </p>
          ) : (
            <div style={{ display: 'flex', flexDirection: 'column', gap: '1rem' }}>
              <div className="cif-chip-selector">
                {results.map((r) => {
                  const selected = compareIds.includes(r.result_id);
                  return (
                    <button
                      key={r.result_id}
                      type="button"
                      className={`cif-chip-toggle ${selected ? 'selected' : ''}`}
                      onClick={() =>
                        setCompareIds((prev) =>
                          prev.includes(r.result_id)
                            ? prev.filter((id) => id !== r.result_id)
                            : [...prev, r.result_id]
                        )
                      }
                    >
                      {selected ? '✓ ' : ''}
                      {r.result_id} ({r.algorithm.toUpperCase()})
                    </button>
                  );
                })}
              </div>

              <button
                type="button"
                className="cif-btn"
                style={{ width: 'fit-content' }}
                disabled={compareIds.length < 2 || comparing}
                onClick={handleCompare}
              >
                <GitCompare size={15} /> {comparing ? 'Comparing...' : 'Compare Selected Results'}
              </button>

              {comparison && (
                <div style={{ display: 'flex', flexDirection: 'column', gap: '0.85rem' }}>
                  <div className="cif-grid cif-grid-3">
                    <div className="cif-card">
                      <div className="cif-kpi-label">Skeleton Jaccard Similarity</div>
                      <div className="cif-kpi-value">
                        {(comparison.skeleton_jaccard_similarity * 100).toFixed(1)}%
                      </div>
                    </div>
                    <div className="cif-card">
                      <div className="cif-kpi-label">Directed Jaccard Similarity</div>
                      <div className="cif-kpi-value">
                        {(comparison.directed_jaccard_similarity * 100).toFixed(1)}%
                      </div>
                    </div>
                    <div className="cif-card">
                      <div className="cif-kpi-label">Orientation Disagreements</div>
                      <div className="cif-kpi-value">
                        {comparison.orientation_disagreements.length}
                      </div>
                    </div>
                  </div>
                  <p style={{ color: '#fbbf24', fontSize: '0.84rem', margin: 0 }}>
                    {comparison.interpretation_note}
                  </p>
                </div>
              )}
            </div>
          )}
        </div>
      )}

      {activeTab === 'history' && (
        <div className="cif-card">
          <h3>Causal Discovery Run History ({results.length})</h3>
          {results.length === 0 ? (
            <p style={{ color: 'var(--text-muted)', marginBottom: 0 }}>
              No causal discovery runs recorded yet.
            </p>
          ) : (
            <div className="cif-table-wrap">
              <table className="cif-table">
                <thead>
                  <tr>
                    <th>Result / Graph</th>
                    <th>Dataset</th>
                    <th>Algorithm</th>
                    <th>Structure</th>
                    <th>Edges (User / Algo)</th>
                    <th>Action</th>
                  </tr>
                </thead>
                <tbody>
                  {results.map((r) => (
                    <tr key={r.result_id}>
                      <td className="cif-mono" style={{ color: 'var(--text-primary)' }}>
                        {r.result_id}
                        <div style={{ fontSize: '0.75rem', color: 'var(--text-muted)' }}>
                          {r.graph_id}
                        </div>
                      </td>
                      <td className="cif-mono">
                        {r.dataset_id} ({r.dataset_version})
                      </td>
                      <td className="cif-mono">{r.algorithm.toUpperCase()}</td>
                      <td className="cif-mono">{r.candidate_graph.structure_type}</td>
                      <td className="cif-mono">
                        {r.candidate_graph.edges.length} ({r.candidate_graph.user_specified_edge_count} /{' '}
                        {r.candidate_graph.algorithm_candidate_edge_count})
                      </td>
                      <td>
                        <button
                          type="button"
                          className="cif-btn cif-btn-secondary"
                          style={{ padding: '0.28rem 0.55rem', fontSize: '0.75rem' }}
                          onClick={() => {
                            setSelectedResultId(r.result_id);
                            setActiveTab('graph');
                          }}
                        >
                          Inspect Graph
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
