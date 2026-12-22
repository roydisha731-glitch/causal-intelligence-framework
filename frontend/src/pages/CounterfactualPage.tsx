import { useEffect, useMemo, useState } from 'react';
import {
  AlertTriangle,
  CheckCircle2,
  GitBranch,
  History,
  Play,
  ShieldAlert,
  Sliders,
  UserCheck,
} from 'lucide-react';
import { AdaptiveGuidanceBanner } from '../components/AdaptiveGuidanceBanner';
import {
  cifApi,
  extractValidationReportFromError,
  formatApiError,
} from '../services/api';
import type {
  CounterfactualResultRecord,
  CounterfactualRunSummary,
  DatasetMetadata,
  DiscoveryResultRecord,
  IdentificationResultRecord,
  InterventionResultRecord,
  MissingDataPolicy,
  SCMConfig,
  SCMMethodDescriptor,
  SCMModelRecord,
  SCMValidationReport,
  StudyDesignType,
} from '../types/cif';

interface CounterfactualPageProps {
  datasets: DatasetMetadata[];
  discoveryResults: DiscoveryResultRecord[];
  identifications: IdentificationResultRecord[];
  scmMethods: SCMMethodDescriptor[];
  scms: SCMModelRecord[];
  runs: CounterfactualRunSummary[];
  onDataUpdated: () => Promise<void>;
}

type CfTab = 'scm' | 'intervention' | 'counterfactual' | 'history';

export function CounterfactualPage({
  datasets,
  discoveryResults,
  identifications,
  scmMethods,
  scms,
  runs,
  onDataUpdated,
}: CounterfactualPageProps) {
  const [activeTab, setActiveTab] = useState<CfTab>('scm');

  // SCM Fit state
  const latestDiscovery = discoveryResults[discoveryResults.length - 1] ?? null;
  const initialDatasetId =
    (latestDiscovery && datasets.some((d) => d.dataset_id === latestDiscovery.dataset_id)
      ? latestDiscovery.dataset_id
      : datasets[datasets.length - 1]?.dataset_id) ?? '';
  const [datasetId, setDatasetId] = useState<string>(initialDatasetId);
  const [graphId, setGraphId] = useState<string>(latestDiscovery?.graph_id ?? '');
  const [identificationId, setIdentificationId] = useState<string>('');
  const [scmMethod, setScmMethod] = useState<SCMConfig['method']>('linear_additive_noise');
  const [studyDesign, setStudyDesign] = useState<StudyDesignType>('observational');
  const [missingPolicy, setMissingPolicy] = useState<MissingDataPolicy>('fail_on_missing');
  const [researchAck, setResearchAck] = useState<boolean>(true);
  const [scmName, setScmName] = useState<string>('');
  const [randomSeed, setRandomSeed] = useState<number>(42);

  const [validatingScm, setValidatingScm] = useState(false);
  const [fittingScm, setFittingScm] = useState(false);
  const [scmValReport, setScmValReport] = useState<SCMValidationReport | null>(null);
  const [selectedScmId, setSelectedScmId] = useState<string>(scms[scms.length - 1]?.scm_id ?? '');

  // Intervention do(X = x) state
  const [intVar, setIntVar] = useState<string>('');
  const [intVal, setIntVal] = useState<number>(1);
  const [intOutcome, setIntOutcome] = useState<string>('');
  const [allowExtrapolation, setAllowExtrapolation] = useState<boolean>(true);
  const [scenarioName, setScenarioName] = useState<string>('');
  const [runningInt, setRunningInt] = useState(false);
  const [activeIntervention, setActiveIntervention] = useState<InterventionResultRecord | null>(null);

  // Individual Counterfactual (Abduction-Action-Prediction) state
  const [cfVar, setCfVar] = useState<string>('');
  const [cfVal, setCfVal] = useState<number>(1);
  const [cfOutcome, setCfOutcome] = useState<string>('');
  const [cfRowIndex, setCfRowIndex] = useState<number>(0);
  const [runningCf, setRunningCf] = useState(false);
  const [activeCounterfactual, setActiveCounterfactual] = useState<CounterfactualResultRecord | null>(null);

  const [errorMsg, setErrorMsg] = useState<string | null>(null);
  const [noticeMsg, setNoticeMsg] = useState<string | null>(null);

  const selectedDataset = datasets.find((d) => d.dataset_id === datasetId) ?? datasets[0] ?? null;
  // Strictly enforce dataset-to-graph association; never fall back to graphs belonging to another dataset
  const matchingGraphs = useMemo(() => {
    if (!selectedDataset) return [];
    return discoveryResults.filter((r) => r.dataset_id === selectedDataset.dataset_id);
  }, [discoveryResults, selectedDataset]);
  const selectedGraph =
    matchingGraphs.find((g) => g.graph_id === graphId) ??
    matchingGraphs[matchingGraphs.length - 1] ??
    null;

  // Strictly enforce dataset + graph ownership for optional Stage 6 identification context
  const matchingIdentifications = useMemo(() => {
    if (!selectedDataset || !selectedGraph) return [];
    return identifications.filter(
      (idRec) =>
        idRec.dataset_id === selectedDataset.dataset_id &&
        idRec.graph_id === selectedGraph.graph_id
    );
  }, [identifications, selectedDataset, selectedGraph]);

  const selectedIdentification =
    matchingIdentifications.find((i) => i.identification_id === identificationId) ?? null;

  // CPDAG / unresolved-edge detection on selected candidate graph
  const selectedGraphUnresolvedCount = useMemo(() => {
    if (!selectedGraph) return 0;
    const g = selectedGraph.candidate_graph;
    const edgeNonDirected = g.edges.filter((e) => e.edge_type !== 'directed').length;
    const summaryNonDirected =
      (g.undirected_edge_count ?? 0) +
      (g.partially_directed_edge_count ?? 0) +
      (g.unresolved_edge_count ?? 0);
    return Math.max(edgeNonDirected, summaryNonDirected);
  }, [selectedGraph]);

  const selectedGraphIsCpdagOrNonDag = Boolean(
    selectedGraph &&
      (selectedGraph.candidate_graph.structure_type !== 'dag' || selectedGraphUnresolvedCount > 0)
  );

  // Inspect actual variable types of selected graph nodes against chosen SCM equation family
  const graphVariableTypes = useMemo(() => {
    if (!selectedDataset || !selectedGraph) {
      return { binary: [] as string[], continuous: [] as string[], nonNumeric: [] as string[] };
    }
    const featureMap = new Map(selectedDataset.features.map((f) => [f.name, f.data_type]));
    const nodeNames =
      selectedGraph.candidate_graph.nodes.length > 0
        ? selectedGraph.candidate_graph.nodes.map((n) => n.node_id)
        : selectedGraph.selected_variables;
    const binary: string[] = [];
    const continuous: string[] = [];
    const nonNumeric: string[] = [];
    for (const name of nodeNames) {
      const dt = featureMap.get(name);
      if (dt === 'binary') binary.push(name);
      else if (dt === 'categorical' || dt === 'identifier' || dt === 'text' || dt === 'datetime') {
        nonNumeric.push(name);
      } else if (dt) {
        continuous.push(name);
      }
    }
    return { binary, continuous, nonNumeric };
  }, [selectedDataset, selectedGraph]);

  const isScmExecutable = (s: SCMModelRecord | null): boolean => {
    if (!s) return false;
    return s.runtime_state ? s.runtime_state.executable : true;
  };

  const activeScmMethodDesc =
    scmMethods.find((m) => m.method_id === scmMethod) ?? scmMethods[0] ?? null;
  const activeScm = scms.find((s) => s.scm_id === selectedScmId) ?? scms[scms.length - 1] ?? null;
  const activeScmExecutable = isScmExecutable(activeScm);
  const activeScmDatasetMismatch = Boolean(
    activeScm && selectedDataset && activeScm.dataset_id !== selectedDataset.dataset_id
  );

  useEffect(() => {
    if (identificationId && !matchingIdentifications.some((i) => i.identification_id === identificationId)) {
      setIdentificationId('');
    }
  }, [matchingIdentifications, identificationId]);

  useEffect(() => {
    setScmValReport(null);
    setErrorMsg(null);
    setNoticeMsg(null);
  }, [selectedDataset?.dataset_id, selectedGraph?.graph_id, scmMethod, identificationId]);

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

  useEffect(() => {
    if (!selectedScmId && scms.length > 0) {
      const preferred =
        [...scms]
          .reverse()
          .find(
            (s) =>
              isScmExecutable(s) &&
              (!selectedDataset || s.dataset_id === selectedDataset.dataset_id)
          ) ??
        [...scms].reverse().find((s) => isScmExecutable(s)) ??
        scms[scms.length - 1];
      setSelectedScmId(preferred.scm_id);
    }
  }, [scms, selectedScmId, selectedDataset]);

  useEffect(() => {
    if (!activeScm || activeScm.topological_order.length < 2) return;
    const vars = activeScm.topological_order;
    // Prefer a connected parent -> descendant pair over isolated root nodes when picking defaults
    const childrenByParent = new Map<string, string[]>();
    for (const eq of activeScm.equations) {
      for (const p of eq.parents) {
        const list = childrenByParent.get(p) ?? [];
        list.push(eq.variable);
        childrenByParent.set(p, list);
      }
    }
    const connectedParent = vars.find((v) => (childrenByParent.get(v)?.length ?? 0) > 0);
    const defaultInterveneVar = connectedParent ?? vars[0];
    const defaultOutcomeVar =
      (connectedParent ? childrenByParent.get(connectedParent)?.[0] : undefined) ??
      vars[vars.length - 1];

    if (!vars.includes(intVar)) setIntVar(defaultInterveneVar);
    if (!vars.includes(intOutcome)) setIntOutcome(defaultOutcomeVar);
    if (!vars.includes(cfVar)) setCfVar(defaultInterveneVar);
    if (!vars.includes(cfOutcome)) setCfOutcome(defaultOutcomeVar);
  }, [activeScm, intVar, intOutcome, cfVar, cfOutcome]);

  const buildScmConfig = (): SCMConfig => ({
    dataset_id: selectedDataset?.dataset_id ?? '',
    dataset_version: selectedGraph?.dataset_version ?? 'raw',
    graph_id: selectedGraph?.graph_id ?? null,
    identification_id: identificationId || null,
    method: scmMethod,
    study_design: studyDesign,
    graph_independently_validated: false,
    research_mode_acknowledged: researchAck,
    missing_data_policy: missingPolicy,
    bootstrap_replicates: 50,
    random_seed: Number(randomSeed),
    scm_name: scmName.trim() || null,
    notes: '',
  });

  const handleValidateScm = async () => {
    if (!selectedDataset || !selectedGraph) {
      setErrorMsg('Select a registered dataset and candidate graph before validating SCM eligibility.');
      return;
    }
    setValidatingScm(true);
    setErrorMsg(null);
    setNoticeMsg(null);
    try {
      const rep = await cifApi.validateSCMConfig(buildScmConfig());
      setScmValReport(rep);
    } catch (err) {
      setNoticeMsg(null);
      const embedded = extractValidationReportFromError<SCMValidationReport>(err);
      if (embedded) setScmValReport(embedded);
      setErrorMsg(formatApiError(err, 'SCM validation failed.'));
    } finally {
      setValidatingScm(false);
    }
  };

  const handleFitScm = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!selectedDataset || !selectedGraph) {
      setErrorMsg('Select a registered dataset and fully directed DAG before fitting an SCM.');
      return;
    }
    if (selectedGraphIsCpdagOrNonDag) {
      setNoticeMsg(null);
      setErrorMsg(
        `Refused: Candidate graph '${selectedGraph.graph_id}' is '${selectedGraph.candidate_graph.structure_type}' with ${selectedGraphUnresolvedCount} unresolved edge(s). CIF never silently orients CPDAG edges into a DAG.`
      );
      return;
    }
    setFittingScm(true);
    setErrorMsg(null);
    setNoticeMsg(null);
    setScmValReport(null);
    try {
      const rec = await cifApi.fitSCM(buildScmConfig());
      setSelectedScmId(rec.scm_id);
      await onDataUpdated();
      setNoticeMsg(
        `Fitted ${rec.identification_id ? 'identification-contextualized' : 'research-mode'} SCM ${rec.scm_id} (${rec.equations.length} structural equations, method=${rec.method}).`
      );
    } catch (err) {
      setNoticeMsg(null);
      const embedded = extractValidationReportFromError<SCMValidationReport>(err);
      if (embedded) setScmValReport(embedded);
      setErrorMsg(formatApiError(err, 'SCM fitting failed.'));
    } finally {
      setFittingScm(false);
    }
  };

  const handleRunIntervention = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!activeScm || !intVar || !intOutcome) return;
    if (!activeScmExecutable) {
      setNoticeMsg(null);
      setErrorMsg(
        activeScm.runtime_state?.reason ??
          `Historical SCM '${activeScm.scm_id}' has no in-memory residual state and is read-only. Refit an SCM on a valid DAG in the current session first.`
      );
      return;
    }
    setRunningInt(true);
    setErrorMsg(null);
    setNoticeMsg(null);
    try {
      const rec = await cifApi.runIntervention({
        scm_id: activeScm.scm_id,
        interventions: { [intVar]: Number(intVal) },
        target_outcome: intOutcome,
        confidence_level: 0.95,
        allow_extrapolation: allowExtrapolation,
        random_seed: Number(randomSeed),
        scenario_name: scenarioName.trim() || null,
        notes: '',
      });
      setActiveIntervention(rec);
      await onDataUpdated();
      setNoticeMsg(
        `Intervention ${rec.run_id} completed: do(${intVar}=${intVal}) shifted E[${intOutcome}] by ${rec.outcome_difference >= 0 ? '+' : ''}${rec.outcome_difference.toFixed(4)} (assumption-dependent).`
      );
    } catch (err) {
      setNoticeMsg(null);
      setErrorMsg(formatApiError(err, 'Intervention execution failed.'));
    } finally {
      setRunningInt(false);
    }
  };

  const handleRunCounterfactual = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!activeScm || !cfVar || !cfOutcome) return;
    if (!activeScmExecutable) {
      setNoticeMsg(null);
      setErrorMsg(
        activeScm.runtime_state?.reason ??
          `Historical SCM '${activeScm.scm_id}' has no in-memory residual state and is read-only. Refit an SCM on a valid DAG in the current session first.`
      );
      return;
    }
    setRunningCf(true);
    setErrorMsg(null);
    setNoticeMsg(null);
    try {
      const rec = await cifApi.runCounterfactual({
        scm_id: activeScm.scm_id,
        dataset_row_index: Number(cfRowIndex),
        interventions: { [cfVar]: Number(cfVal) },
        target_outcome: cfOutcome,
        confidence_level: 0.95,
        allow_extrapolation: allowExtrapolation,
        random_seed: Number(randomSeed),
        notes: '',
      });
      setActiveCounterfactual(rec);
      await onDataUpdated();
      setNoticeMsg(
        `Individual counterfactual ${rec.run_id} (unit row #${cfRowIndex}): factual ${cfOutcome}=${rec.factual_observed_outcome.toFixed(4)} → counterfactual ${rec.counterfactual_outcome.toFixed(4)} (Δ=${rec.individual_difference >= 0 ? '+' : ''}${rec.individual_difference.toFixed(4)}).`
      );
    } catch (err) {
      setNoticeMsg(null);
      setErrorMsg(formatApiError(err, 'Individual counterfactual execution failed.'));
    } finally {
      setRunningCf(false);
    }
  };

  const handleInspectRun = async (summary: CounterfactualRunSummary) => {
    setErrorMsg(null);
    try {
      const full = await cifApi.getCounterfactualRun(summary.run_id);
      if (full.run_type === 'intervention') {
        setActiveIntervention(full);
        setActiveTab('intervention');
      } else {
        setActiveCounterfactual(full);
        setActiveTab('counterfactual');
      }
    } catch (err) {
      setErrorMsg(formatApiError(err, 'Failed to load run details.'));
    }
  };

  return (
    <>
      <div className="cif-page-header">
        <div>
          <h2>Counterfactual &amp; Intervention Workspace</h2>
          <p>
            Fit linear additive-noise Structural Causal Models{' '}
            <span className="cif-mono">X_i = f_i(PA_i, U_i)</span>, simulate population{' '}
            <strong>do-interventions</strong>, and evaluate unit-level{' '}
            <strong>Abduction–Action–Prediction counterfactuals</strong> separately.
          </p>
        </div>
        <div style={{ display: 'flex', gap: '0.5rem', flexWrap: 'wrap' }}>
          <span className="cif-badge cif-badge-amber">Research Mode · Assumption-Dependent</span>
        </div>
      </div>

      <div className="cif-banner cif-banner-warning">
        <ShieldAlert size={20} style={{ color: 'var(--amber-accent)', flexShrink: 0, marginTop: 2 }} />
        <div>
          <strong>Scientific Integrity Notice:</strong> Population do-interventions and individual
          counterfactuals are strictly distinct concepts — never treat population ATE/ATT as an
          individual counterfactual. Candidate SCM outputs are assumption-dependent (linearity,
          additive noise, causal sufficiency, modularity) and are <strong>not</strong>{' '}
          experimentally proven.
        </div>
      </div>

      <AdaptiveGuidanceBanner
        datasetId={selectedDataset?.dataset_id}
        workspaceId="effect_counterfactuals"
      />

      <div className="cif-tabs" role="tablist" aria-label="Counterfactual Engine Sections">
        <button
          type="button"
          role="tab"
          aria-selected={activeTab === 'scm'}
          className={`cif-tab-btn ${activeTab === 'scm' ? 'active' : ''}`}
          onClick={() => setActiveTab('scm')}
        >
          <GitBranch size={15} /> SCM Fit &amp; Equations ({scms.length})
        </button>
        <button
          type="button"
          role="tab"
          aria-selected={activeTab === 'intervention'}
          className={`cif-tab-btn ${activeTab === 'intervention' ? 'active' : ''}`}
          onClick={() => setActiveTab('intervention')}
        >
          <Sliders size={15} /> Interventions do(X=x)
        </button>
        <button
          type="button"
          role="tab"
          aria-selected={activeTab === 'counterfactual'}
          className={`cif-tab-btn ${activeTab === 'counterfactual' ? 'active' : ''}`}
          onClick={() => setActiveTab('counterfactual')}
        >
          <UserCheck size={15} /> Individual Counterfactual
        </button>
        <button
          type="button"
          role="tab"
          aria-selected={activeTab === 'history'}
          className={`cif-tab-btn ${activeTab === 'history' ? 'active' : ''}`}
          onClick={() => setActiveTab('history')}
        >
          <History size={15} /> Run History ({runs.length})
        </button>
      </div>

      {errorMsg && (
        <div className="cif-banner cif-banner-error" style={{ marginBottom: '1rem' }}>
          <AlertTriangle size={18} style={{ color: '#fb7185', flexShrink: 0 }} />
          <span>{errorMsg}</span>
        </div>
      )}

      {noticeMsg && (
        <div className="cif-banner" style={{ marginBottom: '1rem' }}>
          <CheckCircle2 size={18} style={{ color: '#34d399', flexShrink: 0 }} />
          <span>{noticeMsg}</span>
        </div>
      )}

      {activeTab === 'scm' && (
        <div className="cif-datasets-layout">
          <div className="cif-card">
            <h3>Configure &amp; Fit Structural Causal Model (SCM)</h3>
            {datasets.length === 0 || discoveryResults.length === 0 ? (
              <p style={{ color: 'var(--text-muted)', fontSize: '0.88rem' }}>
                Upload a numeric dataset and generate a fully directed candidate DAG in{' '}
                <strong>Causal Discovery</strong> first.
              </p>
            ) : (
              <form className="cif-form" onSubmit={handleFitScm} noValidate>
                <div className="cif-form-row-2">
                  <div className="cif-field">
                    <label htmlFor="cf-dataset">Dataset</label>
                    <select
                      id="cf-dataset"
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
                    <label htmlFor="cf-graph">Candidate DAG</label>
                    <select
                      id="cf-graph"
                      className="cif-select cif-mono"
                      value={selectedGraph?.graph_id ?? ''}
                      onChange={(e) => setGraphId(e.target.value)}
                      disabled={matchingGraphs.length === 0}
                    >
                      {matchingGraphs.length === 0 ? (
                        <option value="">No candidate graph discovered for this dataset</option>
                      ) : (
                        matchingGraphs.map((g) => (
                          <option key={g.graph_id} value={g.graph_id}>
                            {g.graph_id} ({g.candidate_graph.structure_type})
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
                      discovered candidate graph yet. Run <strong>Causal Discovery</strong> on this
                      dataset or select a dataset that owns a candidate DAG.
                    </span>
                  </div>
                )}

                {selectedGraph && selectedGraphIsCpdagOrNonDag && (
                  <div className="cif-banner cif-banner-error" role="alert">
                    <AlertTriangle size={18} style={{ color: '#fb7185', flexShrink: 0, marginTop: 2 }} />
                    <div>
                      <strong>
                        CPDAG Rejected for SCM Fitting ({selectedGraph.graph_id}):
                      </strong>{' '}
                      Selected graph has structure{' '}
                      <span className="cif-mono">{selectedGraph.candidate_graph.structure_type}</span>{' '}
                      with <span className="cif-mono">{selectedGraphUnresolvedCount}</span>{' '}
                      unresolved edge(s). CIF never silently orients unresolved edges into a DAG.
                      Supply a scientifically justified, explicitly validated DAG orientation (via
                      documented temporal tiers or forbidden/required edges in Stage 4 Causal
                      Discovery) before fitting structural equations.
                    </div>
                  </div>
                )}

                <div className="cif-field">
                  <label htmlFor="cf-method">Structural Equation Family</label>
                  <select
                    id="cf-method"
                    className="cif-select cif-mono"
                    value={scmMethod}
                    onChange={(e) => setScmMethod(e.target.value as SCMConfig['method'])}
                  >
                    <option value="linear_additive_noise">
                      linear_additive_noise — Linear ANM (continuous variables only)
                    </option>
                    <option value="mixed_linear_logistic">
                      mixed_linear_logistic — Mixed Linear-Gaussian &amp; Logistic (supports binary 0/1 outcomes)
                    </option>
                  </select>
                </div>

                {selectedGraph && graphVariableTypes.nonNumeric.length > 0 && (
                  <div className="cif-banner cif-banner-error" role="alert">
                    <AlertTriangle size={16} style={{ flexShrink: 0 }} />
                    <span>
                      Non-numeric variable(s) detected in graph:{' '}
                      <span className="cif-mono">{graphVariableTypes.nonNumeric.join(', ')}</span>.
                      CIF refuses to silently encode categorical strings into structural equations.
                    </span>
                  </div>
                )}

                {selectedGraph &&
                  graphVariableTypes.binary.length > 0 &&
                  scmMethod === 'linear_additive_noise' && (
                    <div className="cif-banner cif-banner-warning">
                      <AlertTriangle size={16} style={{ flexShrink: 0 }} />
                      <span>
                        <strong>Mixed Variable-Type Check:</strong> Graph contains binary (0/1)
                        variable(s){' '}
                        <span className="cif-mono">{graphVariableTypes.binary.join(', ')}</span>.{' '}
                        <span className="cif-mono">linear_additive_noise</span> models binary nodes
                        as unconstrained Linear Probability Models (not valid probabilities; binary
                        endogenous targets are refused in interventions/counterfactuals). Prefer{' '}
                        <span className="cif-mono">mixed_linear_logistic</span> for bounded [0, 1]
                        logistic equations.
                      </span>
                    </div>
                  )}

                <div className="cif-form-row-2">
                  <div className="cif-field">
                    <label htmlFor="cf-ident">Optional Stage 6 Identification Context</label>
                    <select
                      id="cf-ident"
                      className="cif-select cif-mono"
                      value={identificationId}
                      onChange={(e) => setIdentificationId(e.target.value)}
                    >
                      <option value="">None (unlinked research-mode SCM)</option>
                      {matchingIdentifications.map((idRec) => {
                        const eligible =
                          idRec.current_revalidation?.eligible_for_estimation ?? idRec.is_identifiable;
                        return (
                          <option
                            key={idRec.identification_id}
                            value={idRec.identification_id}
                            disabled={!eligible}
                          >
                            {idRec.identification_id} ({idRec.treatment} → {idRec.outcome} ·{' '}
                            {idRec.current_revalidation?.status_label ?? idRec.status})
                          </option>
                        );
                      })}
                    </select>
                  </div>
                  <div className="cif-field">
                    <label htmlFor="cf-design">Study Design</label>
                    <select
                      id="cf-design"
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

                {!selectedIdentification ? (
                  <div className="cif-banner cif-banner-warning">
                    <ShieldAlert size={16} style={{ flexShrink: 0, marginTop: 2 }} />
                    <span>
                      <strong>Research-Mode Fitting (No Verified Stage 6 Identification Linked):</strong>{' '}
                      {matchingIdentifications.length === 0
                        ? `No verified Stage 6 identification exists for dataset '${selectedDataset?.dataset_id ?? '—'}' and graph '${selectedGraph?.graph_id ?? '—'}'. `
                        : 'No Stage 6 identification selected. '}
                      Fitting proceeds strictly as an exploratory, assumption-dependent structural
                      model — distinct from identification-backed causal analysis.
                    </span>
                  </div>
                ) : (
                  <div className="cif-banner">
                    <CheckCircle2 size={16} style={{ color: '#34d399', flexShrink: 0 }} />
                    <span>
                      <strong>Identification-Backed Context:</strong> Linked to{' '}
                      <span className="cif-mono">{selectedIdentification.identification_id}</span>{' '}
                      ({selectedIdentification.treatment} → {selectedIdentification.outcome}).
                      Graphical identification supports population estimands but does not validate
                      individual structural functional forms.
                    </span>
                  </div>
                )}

                <div className="cif-form-row-2">
                  <div className="cif-field">
                    <label htmlFor="cf-missing">Missing Data Policy</label>
                    <select
                      id="cf-missing"
                      className="cif-select cif-mono"
                      value={missingPolicy}
                      onChange={(e) => setMissingPolicy(e.target.value as MissingDataPolicy)}
                    >
                      <option value="fail_on_missing">fail_on_missing (Strict)</option>
                      <option value="complete_case_explicit">complete_case_explicit</option>
                    </select>
                  </div>
                  <div className="cif-field">
                    <label htmlFor="cf-scm-name">SCM Name (optional)</label>
                    <input
                      id="cf-scm-name"
                      className="cif-input"
                      placeholder="e.g., Linear ANM Candidate SCM"
                      value={scmName}
                      onChange={(e) => setScmName(e.target.value)}
                    />
                  </div>
                </div>

                <label className="cif-checkbox-row">
                  <input
                    type="checkbox"
                    checked={researchAck}
                    onChange={(e) => setResearchAck(e.target.checked)}
                  />
                  Acknowledge research-mode candidate SCM (graph not independently validated;
                  outputs are assumption-dependent and unverified)
                </label>

                <div className="cif-form-actions">
                  <button
                    type="submit"
                    className="cif-btn"
                    disabled={
                      fittingScm ||
                      validatingScm ||
                      !selectedGraph ||
                      selectedGraphIsCpdagOrNonDag ||
                      graphVariableTypes.nonNumeric.length > 0
                    }
                  >
                    <Play size={15} /> {fittingScm ? 'Fitting SCM...' : 'Fit Structural Causal Model'}
                  </button>
                  <button
                    type="button"
                    className="cif-btn cif-btn-secondary"
                    disabled={validatingScm || fittingScm || !selectedGraph}
                    onClick={handleValidateScm}
                  >
                    {validatingScm ? 'Validating...' : 'Validate SCM Eligibility'}
                  </button>
                </div>
              </form>
            )}

            {scmValReport && (
              <div style={{ marginTop: '1rem' }}>
                <span
                  className={`cif-badge ${
                    scmValReport.valid ? 'cif-badge-emerald' : 'cif-badge-rose'
                  }`}
                >
                  {scmValReport.valid ? 'SCM Eligible' : 'SCM Ineligible / Refused'}
                </span>
                {scmValReport.errors.length > 0 && (
                  <ul className="cif-list" style={{ color: '#fda4af' }}>
                    {scmValReport.errors.map((e) => (
                      <li key={e}>{e}</li>
                    ))}
                  </ul>
                )}
                {scmValReport.warnings.length > 0 && (
                  <ul className="cif-list" style={{ color: '#fcd34d' }}>
                    {scmValReport.warnings.map((w) => (
                      <li key={w}>{w}</li>
                    ))}
                  </ul>
                )}
              </div>
            )}
          </div>

          <div style={{ display: 'flex', flexDirection: 'column', gap: '1.15rem' }}>
            {activeScmMethodDesc && (
              <div className="cif-card">
                <h3>{activeScmMethodDesc.display_name}</h3>
                <div className="cif-mono" style={{ fontSize: '0.8rem', color: 'var(--brand-burgundy)', fontWeight: 700, marginBottom: 8 }}>
                  {activeScmMethodDesc.equation_form}
                </div>
                <ul className="cif-list">
                  {activeScmMethodDesc.statistical_assumptions.slice(0, 4).map((a) => (
                    <li key={a}>{a}</li>
                  ))}
                </ul>
              </div>
            )}

            {activeScm && (
              <div className="cif-card" aria-label="SCM Inspection Panel">
                <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', gap: '0.5rem', flexWrap: 'wrap', marginBottom: '0.5rem' }}>
                  <h3 style={{ margin: 0 }}>
                    {activeScmExecutable
                      ? `Executable Structural Equations (${activeScm.scm_id})`
                      : `Historical Audit Inspection — Read-Only (${activeScm.scm_id})`}
                  </h3>
                  {scms.length > 1 && (
                    <select
                      aria-label="Inspect SCM Record"
                      className="cif-select cif-mono"
                      style={{ width: 'auto', minWidth: '180px', padding: '0.28rem 0.5rem', fontSize: '0.76rem' }}
                      value={activeScm.scm_id}
                      onChange={(e) => setSelectedScmId(e.target.value)}
                    >
                      {scms.map((s) => (
                        <option key={s.scm_id} value={s.scm_id}>
                          {s.scm_id} ({s.dataset_id} · {isScmExecutable(s) ? 'Executable' : 'Historical Read-Only'})
                        </option>
                      ))}
                    </select>
                  )}
                </div>

                <div style={{ display: 'flex', gap: '0.5rem', flexWrap: 'wrap', marginBottom: '0.6rem' }}>
                  <span className={`cif-badge ${activeScmExecutable ? 'cif-badge-emerald' : 'cif-badge-rose'}`}>
                    {activeScmExecutable
                      ? 'Executable (In-Memory Residual State)'
                      : 'Historical Read-Only (No Residual State · Refit Required)'}
                  </span>
                  <span className="cif-badge cif-mono">Dataset: {activeScm.dataset_id} ({activeScm.dataset_version})</span>
                  <span className="cif-badge cif-mono">Graph: {activeScm.graph_id}</span>
                  <span className="cif-badge cif-badge-amber">
                    Causal Validity: {activeScm.graph_independently_validated ? 'Independently Validated' : 'Unverified (Research Mode)'}
                  </span>
                  <span className="cif-badge cif-mono">
                    Stage 6: {activeScm.identification_id ?? 'None (Research Mode)'}
                  </span>
                </div>

                {!activeScmExecutable && (
                  <div className="cif-banner cif-banner-error" role="alert" style={{ marginBottom: '0.7rem' }}>
                    <AlertTriangle size={16} style={{ flexShrink: 0, marginTop: 2 }} />
                    <span>
                      <strong>Read-Only Historical Audit Artifact:</strong>{' '}
                      {activeScm.runtime_state?.reason ??
                        `Persisted SCM '${activeScm.scm_id}' has no in-memory residual state and cannot execute interventions or counterfactuals until refitted on a valid DAG in the current session.`}
                    </span>
                  </div>
                )}

                {activeScmDatasetMismatch && selectedDataset && (
                  <div className="cif-banner cif-banner-warning" style={{ marginBottom: '0.7rem' }}>
                    <AlertTriangle size={16} style={{ flexShrink: 0, marginTop: 2 }} />
                    <span>
                      <strong>Dataset Ownership Difference:</strong> Inspected SCM{' '}
                      <span className="cif-mono">{activeScm.scm_id}</span> belongs to dataset{' '}
                      <span className="cif-mono">{activeScm.dataset_id}</span>, which differs from
                      currently selected dataset{' '}
                      <span className="cif-mono">{selectedDataset.dataset_id}</span>.
                    </span>
                  </div>
                )}

                {(activeScm.runtime_state?.ownership_warnings?.length ?? 0) > 0 && (
                  <div className="cif-banner cif-banner-warning" style={{ marginBottom: '0.7rem' }}>
                    <AlertTriangle size={16} style={{ flexShrink: 0, marginTop: 2 }} />
                    <ul className="cif-list" style={{ margin: 0 }}>
                      {activeScm.runtime_state?.ownership_warnings.map((w) => (
                        <li key={w}>{w}</li>
                      ))}
                    </ul>
                  </div>
                )}

                <p style={{ fontSize: '0.8rem', color: '#fcd34d', marginTop: 0 }}>
                  <strong>Statistical Fit ≠ Causal Validity:</strong> {activeScm.diagnostics.model_fit_caveat}
                </p>
                <div className="cif-table-wrap">
                  <table className="cif-table">
                    <thead>
                      <tr>
                        <th>Variable</th>
                        <th>Equation</th>
                        <th>Fit (R² / Pseudo-R²)</th>
                        <th>σ(U)</th>
                      </tr>
                    </thead>
                    <tbody>
                      {activeScm.equations.map((eq) => (
                        <tr key={eq.variable}>
                          <td className="cif-mono">{eq.variable}</td>
                          <td className="cif-mono" style={{ fontSize: '0.76rem' }}>
                            {eq.formula_display}
                          </td>
                          <td className="cif-mono">
                            {eq.r_squared !== null ? eq.r_squared.toFixed(3) : 'Root'}
                          </td>
                          <td className="cif-mono">{eq.residual_std.toFixed(4)}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </div>
            )}
          </div>
        </div>
      )}

      {activeTab === 'intervention' && (
        <div className="cif-datasets-layout">
          <div className="cif-card">
            <h3>Population Do-Operator Intervention: do(X = x)</h3>
            {scms.length === 0 ? (
              <p style={{ color: 'var(--text-muted)', fontSize: '0.88rem' }}>
                Fit an SCM in the <strong>SCM Fit &amp; Equations</strong> tab first.
              </p>
            ) : (
              <form className="cif-form" onSubmit={handleRunIntervention} noValidate>
                <div className="cif-field">
                  <label htmlFor="int-scm">Fitted SCM</label>
                  <select
                    id="int-scm"
                    className="cif-select cif-mono"
                    value={activeScm?.scm_id ?? ''}
                    onChange={(e) => setSelectedScmId(e.target.value)}
                  >
                    {scms.map((s) => (
                      <option key={s.scm_id} value={s.scm_id}>
                        {s.scm_id} — {s.scm_name} [{s.dataset_id} ·{' '}
                        {isScmExecutable(s) ? 'Executable' : 'Historical Read-Only — Refit Required'}]
                      </option>
                    ))}
                  </select>
                </div>

                {activeScm && !activeScmExecutable && (
                  <div className="cif-banner cif-banner-error" role="alert">
                    <AlertTriangle size={18} style={{ color: '#fb7185', flexShrink: 0, marginTop: 2 }} />
                    <div>
                      <strong>Refit Required — No In-Memory Residual State ({activeScm.scm_id}):</strong>{' '}
                      Historical SCMs are preserved read-only for audit provenance and cannot run
                      population do-interventions. Fit an audited SCM on a fully directed DAG in the
                      current session first.{' '}
                      <button
                        type="button"
                        className="cif-btn cif-btn-secondary"
                        style={{ padding: '0.2rem 0.55rem', fontSize: '0.75rem', marginLeft: '0.35rem' }}
                        onClick={() => setActiveTab('scm')}
                      >
                        Go to SCM Fit &amp; Equations
                      </button>
                    </div>
                  </div>
                )}

                {activeScmDatasetMismatch && selectedDataset && activeScm && (
                  <div className="cif-banner cif-banner-warning">
                    <AlertTriangle size={16} style={{ flexShrink: 0 }} />
                    <span>
                      Selected SCM <span className="cif-mono">{activeScm.scm_id}</span> belongs to
                      dataset <span className="cif-mono">{activeScm.dataset_id}</span>, not{' '}
                      <span className="cif-mono">{selectedDataset.dataset_id}</span>.
                    </span>
                  </div>
                )}

                <div className="cif-causal-features-grid">
                  <div className="cif-field">
                    <label htmlFor="int-var">Intervene On Variable</label>
                    <select
                      id="int-var"
                      className="cif-select cif-mono"
                      value={intVar}
                      onChange={(e) => setIntVar(e.target.value)}
                    >
                      {(activeScm?.topological_order ?? []).map((v) => (
                        <option key={v} value={v}>
                          {v}
                        </option>
                      ))}
                    </select>
                  </div>
                  <div className="cif-field">
                    <label htmlFor="int-val">Intervention Value (x)</label>
                    <input
                      id="int-val"
                      type="number"
                      step="any"
                      className="cif-input cif-mono"
                      value={intVal}
                      onChange={(e) => setIntVal(Number(e.target.value))}
                    />
                  </div>
                  <div className="cif-field">
                    <label htmlFor="int-outcome">Target Outcome</label>
                    <select
                      id="int-outcome"
                      className="cif-select cif-mono"
                      value={intOutcome}
                      onChange={(e) => setIntOutcome(e.target.value)}
                    >
                      {(activeScm?.topological_order ?? []).map((v) => (
                        <option key={v} value={v}>
                          {v}
                        </option>
                      ))}
                    </select>
                  </div>
                </div>

                <div className="cif-form-row-2">
                  <div className="cif-field">
                    <label htmlFor="int-scenario">Scenario Label (optional)</label>
                    <input
                      id="int-scenario"
                      className="cif-input"
                      placeholder="e.g., High-Dose Policy"
                      value={scenarioName}
                      onChange={(e) => setScenarioName(e.target.value)}
                    />
                  </div>
                  <div className="cif-field">
                    <label htmlFor="int-seed">Random Seed</label>
                    <input
                      id="int-seed"
                      type="number"
                      min="0"
                      className="cif-input cif-mono"
                      value={randomSeed}
                      onChange={(e) => setRandomSeed(Number(e.target.value))}
                    />
                  </div>
                </div>

                <label className="cif-checkbox-row">
                  <input
                    type="checkbox"
                    checked={allowExtrapolation}
                    onChange={(e) => setAllowExtrapolation(e.target.checked)}
                  />
                  Allow out-of-range intervention values (with explicit extrapolation warnings)
                </label>

                <button type="submit" className="cif-btn" disabled={runningInt || !activeScmExecutable}>
                  <Play size={15} /> {runningInt ? 'Simulating Intervention...' : 'Execute do-Intervention'}
                </button>
              </form>
            )}
          </div>

          <div className="cif-card">
            <h3>Baseline vs. Intervened Outcome</h3>
            {!activeIntervention ? (
              <p style={{ color: 'var(--text-muted)', fontSize: '0.86rem' }}>
                Execute a do-operator intervention to compare population baseline vs. intervened
                outcomes (distinct from individual counterfactuals).
              </p>
            ) : (
              <div style={{ display: 'flex', flexDirection: 'column', gap: '0.85rem' }}>
                <div style={{ display: 'flex', gap: '0.5rem', flexWrap: 'wrap' }}>
                  <span className="cif-badge cif-badge-blue">INTERVENTION (do-operator)</span>
                  <span className="cif-badge cif-badge-amber">{activeIntervention.epistemic_status}</span>
                </div>
                <div className="cif-grid cif-grid-3">
                  <div className="cif-card">
                    <div className="cif-kpi-label">Baseline E[{activeIntervention.target_outcome}]</div>
                    <div className="cif-kpi-value">
                      {activeIntervention.baseline_outcome_mean.toFixed(4)}
                    </div>
                  </div>
                  <div className="cif-card">
                    <div className="cif-kpi-label">Intervened E[{activeIntervention.target_outcome} | do]</div>
                    <div className="cif-kpi-value">
                      {activeIntervention.intervened_outcome_mean.toFixed(4)}
                    </div>
                  </div>
                  <div className="cif-card">
                    <div className="cif-kpi-label">Interventional Δ</div>
                    <div className="cif-kpi-value">
                      {activeIntervention.outcome_difference >= 0 ? '+' : ''}
                      {activeIntervention.outcome_difference.toFixed(4)}
                    </div>
                    <div className="cif-kpi-sub cif-mono">
                      95% CI: [{activeIntervention.uncertainty.ci_lower?.toFixed(4) ?? '—'},{' '}
                      {activeIntervention.uncertainty.ci_upper?.toFixed(4) ?? '—'}]
                    </div>
                  </div>
                </div>
                <div className="cif-mono" style={{ fontSize: '0.78rem', color: 'var(--text-secondary)' }}>
                  Affected descendants: {activeIntervention.affected_descendants.join(', ') || 'None'}
                </div>
                {activeIntervention.warnings.length > 0 && (
                  <div className="cif-banner cif-banner-warning" style={{ margin: 0 }}>
                    <AlertTriangle size={16} style={{ flexShrink: 0, marginTop: 2 }} />
                    <ul className="cif-list" style={{ margin: 0 }}>
                      {activeIntervention.warnings.map((w) => (
                        <li key={w}>{w}</li>
                      ))}
                    </ul>
                  </div>
                )}
                <p style={{ fontSize: '0.8rem', color: '#fcd34d', margin: 0 }}>
                  {activeIntervention.epistemic_disclaimer}
                </p>
              </div>
            )}
          </div>
        </div>
      )}

      {activeTab === 'counterfactual' && (
        <div className="cif-datasets-layout">
          <div className="cif-card">
            <h3>Individual Counterfactual (Abduction → Action → Prediction)</h3>
            {scms.length === 0 ? (
              <p style={{ color: 'var(--text-muted)', fontSize: '0.88rem' }}>
                Fit an SCM in the <strong>SCM Fit &amp; Equations</strong> tab first.
              </p>
            ) : (
              <form className="cif-form" onSubmit={handleRunCounterfactual} noValidate>
                <div className="cif-form-row-2">
                  <div className="cif-field">
                    <label htmlFor="cf-scm">Fitted SCM</label>
                    <select
                      id="cf-scm"
                      className="cif-select cif-mono"
                      value={activeScm?.scm_id ?? ''}
                      onChange={(e) => setSelectedScmId(e.target.value)}
                    >
                      {scms.map((s) => (
                        <option key={s.scm_id} value={s.scm_id}>
                          {s.scm_id} — {s.scm_name} [{s.dataset_id} ·{' '}
                          {isScmExecutable(s) ? 'Executable' : 'Historical Read-Only — Refit Required'}]
                        </option>
                      ))}
                    </select>
                  </div>
                  <div className="cif-field">
                    <label htmlFor="cf-row">Observed Unit Row Index</label>
                    <input
                      id="cf-row"
                      type="number"
                      min="0"
                      className="cif-input cif-mono"
                      value={cfRowIndex}
                      onChange={(e) => setCfRowIndex(Number(e.target.value))}
                    />
                  </div>
                </div>

                {activeScm && !activeScmExecutable && (
                  <div className="cif-banner cif-banner-error" role="alert">
                    <AlertTriangle size={18} style={{ color: '#fb7185', flexShrink: 0, marginTop: 2 }} />
                    <div>
                      <strong>Refit Required — No In-Memory Exogenous State ({activeScm.scm_id}):</strong>{' '}
                      Individual Abduction–Action–Prediction counterfactuals require active
                      in-memory structural equations and dataset rows from the current session.
                      Historical SCMs are preserved read-only for inspection.{' '}
                      <button
                        type="button"
                        className="cif-btn cif-btn-secondary"
                        style={{ padding: '0.2rem 0.55rem', fontSize: '0.75rem', marginLeft: '0.35rem' }}
                        onClick={() => setActiveTab('scm')}
                      >
                        Go to SCM Fit &amp; Equations
                      </button>
                    </div>
                  </div>
                )}

                {activeScmDatasetMismatch && selectedDataset && activeScm && (
                  <div className="cif-banner cif-banner-warning">
                    <AlertTriangle size={16} style={{ flexShrink: 0 }} />
                    <span>
                      Selected SCM <span className="cif-mono">{activeScm.scm_id}</span> belongs to
                      dataset <span className="cif-mono">{activeScm.dataset_id}</span>, not{' '}
                      <span className="cif-mono">{selectedDataset.dataset_id}</span>.
                    </span>
                  </div>
                )}

                <div className="cif-causal-features-grid">
                  <div className="cif-field">
                    <label htmlFor="cf-var">Counterfactual Variable</label>
                    <select
                      id="cf-var"
                      className="cif-select cif-mono"
                      value={cfVar}
                      onChange={(e) => setCfVar(e.target.value)}
                    >
                      {(activeScm?.topological_order ?? []).map((v) => (
                        <option key={v} value={v}>
                          {v}
                        </option>
                      ))}
                    </select>
                  </div>
                  <div className="cif-field">
                    <label htmlFor="cf-val">Alternative Value (x&apos;)</label>
                    <input
                      id="cf-val"
                      type="number"
                      step="any"
                      className="cif-input cif-mono"
                      value={cfVal}
                      onChange={(e) => setCfVal(Number(e.target.value))}
                    />
                  </div>
                  <div className="cif-field">
                    <label htmlFor="cf-outcome">Target Outcome</label>
                    <select
                      id="cf-outcome"
                      className="cif-select cif-mono"
                      value={cfOutcome}
                      onChange={(e) => setCfOutcome(e.target.value)}
                    >
                      {(activeScm?.topological_order ?? []).map((v) => (
                        <option key={v} value={v}>
                          {v}
                        </option>
                      ))}
                    </select>
                  </div>
                </div>

                <button type="submit" className="cif-btn" disabled={runningCf || !activeScmExecutable}>
                  <Play size={15} />{' '}
                  {runningCf ? 'Computing Counterfactual...' : 'Compute Individual Counterfactual'}
                </button>
              </form>
            )}
          </div>

          <div className="cif-card">
            <h3>Factual vs. Counterfactual Individual Outcome</h3>
            {!activeCounterfactual ? (
              <p style={{ color: 'var(--text-muted)', fontSize: '0.86rem' }}>
                Run Abduction–Action–Prediction for an observed unit to inspect inferred exogenous
                noise and individual counterfactual outcome.
              </p>
            ) : (
              <div style={{ display: 'flex', flexDirection: 'column', gap: '0.85rem' }}>
                <div style={{ display: 'flex', gap: '0.5rem', flexWrap: 'wrap' }}>
                  <span className="cif-badge cif-badge-emerald">INDIVIDUAL COUNTERFACTUAL</span>
                  <span className="cif-badge cif-badge-blue">
                    Abduction: {activeCounterfactual.abduction.abduction_method}
                  </span>
                </div>
                <div className="cif-grid cif-grid-3">
                  <div className="cif-card">
                    <div className="cif-kpi-label">Factual Observed</div>
                    <div className="cif-kpi-value">
                      {activeCounterfactual.factual_observed_outcome.toFixed(4)}
                    </div>
                  </div>
                  <div className="cif-card">
                    <div className="cif-kpi-label">Counterfactual Outcome</div>
                    <div className="cif-kpi-value">
                      {activeCounterfactual.counterfactual_outcome.toFixed(4)}
                    </div>
                  </div>
                  <div className="cif-card">
                    <div className="cif-kpi-label">Individual Δ</div>
                    <div className="cif-kpi-value">
                      {activeCounterfactual.individual_difference >= 0 ? '+' : ''}
                      {activeCounterfactual.individual_difference.toFixed(4)}
                    </div>
                    <div className="cif-kpi-sub cif-mono">
                      95% CI: [{activeCounterfactual.uncertainty.ci_lower?.toFixed(4) ?? '—'},{' '}
                      {activeCounterfactual.uncertainty.ci_upper?.toFixed(4) ?? '—'}]
                    </div>
                  </div>
                </div>
                <div className="cif-mono" style={{ fontSize: '0.76rem', color: 'var(--text-secondary)' }}>
                  Inferred Exogenous U:{' '}
                  {Object.entries(activeCounterfactual.abduction.inferred_exogenous_noise)
                    .map(([k, v]) => `U_${k}=${v.toFixed(3)}`)
                    .join(' · ')}
                </div>
                {activeCounterfactual.warnings.length > 0 && (
                  <div className="cif-banner cif-banner-warning" style={{ margin: 0 }}>
                    <AlertTriangle size={16} style={{ flexShrink: 0, marginTop: 2 }} />
                    <ul className="cif-list" style={{ margin: 0 }}>
                      {activeCounterfactual.warnings.map((w) => (
                        <li key={w}>{w}</li>
                      ))}
                    </ul>
                  </div>
                )}
                <p style={{ fontSize: '0.8rem', color: '#fcd34d', margin: 0 }}>
                  {activeCounterfactual.epistemic_disclaimer}
                </p>
              </div>
            )}
          </div>
        </div>
      )}

      {activeTab === 'history' && (
        <div className="cif-card">
          <h3>Intervention &amp; Counterfactual Execution History ({runs.length})</h3>
          {runs.length === 0 ? (
            <p style={{ color: 'var(--text-muted)', marginBottom: 0 }}>
              No Stage 8 runs recorded yet.
            </p>
          ) : (
            <div className="cif-table-wrap">
              <table className="cif-table">
                <thead>
                  <tr>
                    <th>Run ID</th>
                    <th>Type</th>
                    <th>SCM</th>
                    <th>Intervention</th>
                    <th>Outcome</th>
                    <th>Effect Δ</th>
                    <th>Extrapolation</th>
                    <th>Action</th>
                  </tr>
                </thead>
                <tbody>
                  {runs.map((r) => (
                    <tr key={r.run_id}>
                      <td className="cif-mono">{r.run_id}</td>
                      <td>
                        <span
                          className={`cif-badge ${
                            r.run_type === 'counterfactual' ? 'cif-badge-emerald' : 'cif-badge-blue'
                          }`}
                        >
                          {r.run_type}
                        </span>
                      </td>
                      <td className="cif-mono">{r.scm_id}</td>
                      <td className="cif-mono" style={{ fontSize: '0.76rem' }}>
                        {Object.entries(r.interventions)
                          .map(([k, v]) => `do(${k}=${v})`)
                          .join(', ')}
                      </td>
                      <td className="cif-mono">{r.target_outcome}</td>
                      <td className="cif-mono">{r.effect_summary?.toFixed(4) ?? '—'}</td>
                      <td>
                        <span
                          className={`cif-badge ${
                            r.extrapolation_detected ? 'cif-badge-amber' : 'cif-badge-emerald'
                          }`}
                        >
                          {r.extrapolation_detected ? 'Warning' : 'In Support'}
                        </span>
                      </td>
                      <td>
                        <button
                          type="button"
                          className="cif-btn cif-btn-secondary"
                          style={{ padding: '0.28rem 0.55rem', fontSize: '0.75rem' }}
                          onClick={() => handleInspectRun(r)}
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
