import { useEffect, useMemo, useRef, useState } from 'react';
import {
  AlertTriangle,
  CheckCircle2,
  Eye,
  FileText,
  Scale,
  ShieldAlert,
  ShieldCheck,
  X,
} from 'lucide-react';
import { AdaptiveGuidanceBanner } from '../components/AdaptiveGuidanceBanner';
import { PlotlyChart } from '../components/PlotlyChart';
import { cifApi, formatApiError } from '../services/api';
import type {
  AbstentionSummary,
  CounterfactualRunSummary,
  DecisionMethodDescriptor,
  DecisionResultRecord,
  DecisionSummary,
  DomainType,
  EstimationResultRecord,
  EvidenceSummary,
  IdentificationResultRecord,
  OptimizationObjective,
  OutcomeDirection,
  ReliabilitySummary,
} from '../types/cif';

interface DecisionPageProps {
  methods: DecisionMethodDescriptor[];
  selectedDomain: DomainType;
  identifications: IdentificationResultRecord[];
  estimations: EstimationResultRecord[];
  counterfactualRuns: CounterfactualRunSummary[];
  reliabilityHistory: ReliabilitySummary[];
  evidenceHistory: EvidenceSummary[];
  abstentionHistory?: AbstentionSummary[];
  history: DecisionSummary[];
  onDataUpdated: () => Promise<void>;
}

function formatConstraintMap(constraintsObj: unknown): string[] {
  if (!constraintsObj || typeof constraintsObj !== 'object') return [];
  const entries: string[] = [];
  for (const [k, v] of Object.entries(constraintsObj as Record<string, unknown>)) {
    if (v === null || v === undefined) continue;
    if (Array.isArray(v) && v.length === 0) continue;
    entries.push(`${k}: ${Array.isArray(v) ? v.join(', ') : String(v)}`);
  }
  return entries;
}

export function DecisionPage({
  methods,
  selectedDomain,
  identifications,
  estimations,
  counterfactualRuns,
  reliabilityHistory,
  evidenceHistory,
  abstentionHistory = [],
  history,
  onDataUpdated,
}: DecisionPageProps) {
  const [problemName, setProblemName] = useState('Intervention Comparison Decision');
  const [targetPop, setTargetPop] = useState('Target study population');
  const [targetOutcome, setTargetOutcome] = useState(estimations[0]?.outcome ?? 'outcome');
  const [direction, setDirection] = useState<OutcomeDirection>('maximize');
  const [utilityType, setUtilityType] = useState<'linear' | 'weighted' | 'cost_benefit' | 'mcda'>('weighted');
  const [objective, setObjective] = useState<OptimizationObjective>('maximize_expected_utility');

  const [identId, setIdentId] = useState(identifications[0]?.identification_id ?? '');
  const [relId, setRelId] = useState(reliabilityHistory[0]?.reliability_id ?? '');
  const [evId, setEvId] = useState(evidenceHistory[0]?.evidence_id ?? '');

  // Option A (intervention 1) & Option B (optional intervention 2)
  const [opt1EstId, setOpt1EstId] = useState(estimations[0]?.estimation_id ?? '');
  const [opt1CfId, setOpt1CfId] = useState(counterfactualRuns[0]?.run_id ?? '');
  const [opt1Cost, setOpt1Cost] = useState('250');
  const [opt1Harm, setOpt1Harm] = useState('0.05');
  const opt1Safety = '0.85';

  const [opt2CfId, setOpt2CfId] = useState(counterfactualRuns[1]?.run_id ?? '');
  const opt2Cost = '100';
  const opt2Safety = '0.92';

  const [benefitWeight, setBenefitWeight] = useState('1.0');
  const [costWeight, setCostWeight] = useState('0.001');
  const [monetaryVal, setMonetaryVal] = useState('500');
  const [maxBudget, setMaxBudget] = useState('');
  const [weightJustification, setWeightJustification] = useState(
    'Explicit stakeholder weights prioritizing expected benefit with moderate cost sensitivity.'
  );

  const [activeResult, setActiveResult] = useState<DecisionResultRecord | null>(null);
  const [activeSourceMode, setActiveSourceMode] = useState<'evaluated' | 'inspected'>('evaluated');
  const [busy, setBusy] = useState(false);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);

  const [inspectingId, setInspectingId] = useState<string | null>(null);
  const [inspectError, setInspectError] = useState<string | null>(null);
  const inspectSeqRef = useRef<number>(0);
  const detailPanelRef = useRef<HTMLElement | null>(null);

  useEffect(() => {
    const onKeyDown = (ev: KeyboardEvent) => {
      if (ev.key === 'Escape' && activeResult) {
        setActiveResult(null);
        setInspectError(null);
      }
    };
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, [activeResult]);

  const buildPayload = () => {
    const options: Array<Record<string, unknown>> = [
      {
        option_id: 'opt_baseline',
        name: 'No Intervention (Baseline)',
        is_baseline: true,
        baseline_outcome_reference: 10.0,
        direct_cost: 0.0,
        cost_source: 'measured',
        expected_harm: 0.0,
        safety_score: 1.0,
        feasibility_score: 1.0,
      },
      {
        option_id: 'opt_primary',
        name: 'Primary Candidate Intervention',
        intervention_variable: estimations[0]?.treatment ?? 'treatment',
        intervention_value: 1.0,
        estimation_id: opt1EstId || null,
        counterfactual_run_id: opt1CfId || null,
        direct_cost: opt1Cost.trim() ? Number(opt1Cost) : null,
        cost_source: opt1Cost.trim() ? 'user_supplied_estimate' : 'unavailable',
        expected_harm: opt1Harm.trim() ? Number(opt1Harm) : null,
        safety_score: Number(opt1Safety) || 0.85,
        feasibility_score: 0.85,
      },
    ];
    if (opt2CfId) {
      options.push({
        option_id: 'opt_secondary',
        name: 'Alternative Intervention',
        intervention_variable: estimations[0]?.treatment ?? 'treatment',
        intervention_value: 0.5,
        counterfactual_run_id: opt2CfId,
        direct_cost: opt2Cost.trim() ? Number(opt2Cost) : null,
        cost_source: opt2Cost.trim() ? 'user_supplied_estimate' : 'unavailable',
        expected_harm: 0.02,
        safety_score: Number(opt2Safety) || 0.92,
        feasibility_score: 0.95,
      });
    }

    return {
      name: problemName,
      domain_type: selectedDomain,
      target_population: targetPop,
      target_outcome: targetOutcome,
      desired_direction: direction,
      identification_id: identId || null,
      reliability_id: relId || null,
      evidence_id: evId || null,
      options,
      utility: {
        utility_type: utilityType,
        benefit_weight: Number(benefitWeight) || 1.0,
        cost_weight: Number(costWeight) || 0.0,
        monetary_value_per_outcome_unit: monetaryVal.trim() ? Number(monetaryVal) : null,
        mcda_weights:
          utilityType === 'mcda'
            ? { expected_benefit: 0.6, financial_cost: 0.2, safety: 0.2 }
            : {},
        weight_justification: weightJustification,
      },
      constraints: {
        max_budget: maxBudget.trim() ? Number(maxBudget) : null,
      },
      optimization_objective: objective,
    };
  };

  const runDecision = async (mode: 'evaluate' | 'optimize') => {
    setBusy(true);
    setErrorMsg(null);
    setInspectError(null);
    try {
      const payload = buildPayload();
      const res =
        mode === 'optimize'
          ? await cifApi.optimizeDecision(payload)
          : await cifApi.evaluateDecision(payload);
      setActiveResult(res);
      setActiveSourceMode('evaluated');
      await onDataUpdated();
    } catch (err) {
      setErrorMsg(formatApiError(err, 'Decision evaluation failed.'));
    } finally {
      setBusy(false);
    }
  };

  const handleInspectDecision = async (decisionId: string) => {
    const seq = ++inspectSeqRef.current;
    setInspectingId(decisionId);
    setInspectError(null);
    try {
      const record = await cifApi.getDecisionResult(decisionId);
      if (seq !== inspectSeqRef.current) return;
      setActiveResult(record);
      setActiveSourceMode('inspected');
      requestAnimationFrame(() => {
        detailPanelRef.current?.scrollIntoView?.({ behavior: 'smooth', block: 'start' });
      });
    } catch (err) {
      if (seq !== inspectSeqRef.current) return;
      setInspectError(
        formatApiError(err, `Failed to retrieve decision record '${decisionId}'.`)
      );
    } finally {
      if (seq === inspectSeqRef.current) {
        setInspectingId(null);
      }
    }
  };

  const handleCloseDetails = () => {
    setActiveResult(null);
    setInspectError(null);
  };

  const utilityChart = useMemo(() => {
    if (!activeResult?.evaluated_options.length) return null;
    const opts = activeResult.evaluated_options;
    return {
      data: [
        {
          type: 'bar' as const,
          name: 'Risk-Adjusted Utility',
          x: opts.map((o) => o.name),
          y: opts.map((o) => o.risk_adjusted_utility ?? 0),
          marker: { color: opts.map((o) => (o.feasible ? '#59171B' : '#BE123C')) },
        },
        {
          type: 'bar' as const,
          name: 'Estimated Causal Effect',
          x: opts.map((o) => o.name),
          y: opts.map((o) => o.estimated_effect ?? 0),
          marker: { color: '#4C3B78' },
        },
      ],
      layout: {
        barmode: 'group' as const,
        margin: { l: 64, r: 28, t: 78, b: 74 },
        legend: {
          orientation: 'h' as const,
          yanchor: 'bottom' as const,
          y: 1.02,
          xanchor: 'left' as const,
          x: 0,
        },
        xaxis: { title: { text: 'Decision Option' }, automargin: true },
        yaxis: { title: { text: 'Value (Utility vs. Causal Effect)' }, automargin: true },
      },
    };
  }, [activeResult]);

  const linkedAbstention = useMemo(() => {
    if (!activeResult) return null;
    return (
      abstentionHistory.find((a) => a.decision_id === activeResult.decision_id) ?? null
    );
  }, [activeResult, abstentionHistory]);

  const sortedOptions = useMemo(() => {
    if (!activeResult) return [];
    return [...activeResult.evaluated_options].sort((a, b) => {
      const ra = a.rank ?? Number.MAX_SAFE_INTEGER;
      const rb = b.rank ?? Number.MAX_SAFE_INTEGER;
      return ra - rb;
    });
  }, [activeResult]);

  const configuredConstraints = useMemo(() => {
    const cfg = activeResult?.configuration;
    if (!cfg || typeof cfg !== 'object') return [];
    return formatConstraintMap((cfg as Record<string, unknown>).constraints);
  }, [activeResult]);

  const provenanceHash = useMemo(() => {
    const prov = activeResult?.provenance;
    if (!prov || typeof prov !== 'object') return null;
    const h = (prov as Record<string, unknown>).configuration_hash;
    return typeof h === 'string' ? h : null;
  }, [activeResult]);

  const utilityNote =
    activeResult?.utility_documentation &&
    typeof activeResult.utility_documentation.interpretation_note === 'string'
      ? activeResult.utility_documentation.interpretation_note
      : 'Utility scores encode explicit stakeholder trade-offs over causal benefit, cost, harm, and uncertainty. Utility is strictly distinct from causal validity.';

  const costIntegrityNote =
    activeResult?.cost_benefit_summary &&
    typeof activeResult.cost_benefit_summary.cost_integrity_note === 'string'
      ? activeResult.cost_benefit_summary.cost_integrity_note
      : 'CIF never invents missing cost or monetary values.';

  const riskDisclaimer =
    activeResult?.risk_summary &&
    typeof activeResult.risk_summary.risk_disclaimer === 'string'
      ? activeResult.risk_summary.risk_disclaimer
      : 'Downside intervals reflect statistical estimation uncertainty only and do not capture unmeasured confounding or structural graph misspecification.';

  const abstentionApproved =
    linkedAbstention !== null &&
    (linkedAbstention.status === 'recommendation_permitted' ||
      linkedAbstention.status === 'recommendation_permitted_with_caveats');

  return (
    <div className="cif-stack">
      <section className="cif-card">
        <div className="cif-section-header">
          <div>
            <h2>Decision Intelligence &amp; Option Evaluation</h2>
            <p className="cif-muted">
              Compare candidate interventions against baseline using persisted causal artifacts,
              explicit stakeholder utility, cost-benefit analysis, MCDA, and constrained optimization.
            </p>
          </div>
          <span className="cif-badge cif-badge-burgundy">
            {methods.length} Decision Methods · {history.length} Stored Evaluations
          </span>
        </div>

        <div className="cif-alert cif-alert-info" role="note">
          <ShieldAlert size={18} />
          <div>
            <strong>Decision-Theoretic Safeguard:</strong> Causal effect estimates remain strictly separate
            from subjective utility scores. A decision evaluation is <em>never</em> a recommendation until
            mandatory abstention safety gates explicitly clear it.
          </div>
        </div>

        <AdaptiveGuidanceBanner
          datasetId={estimations[0]?.dataset_id ?? identifications[0]?.dataset_id}
          workspaceId="decision_recommendations"
        />

        <div className="cif-form-grid">
          <label className="cif-field">
            <span>Decision Problem Name</span>
            <input type="text" value={problemName} onChange={(e) => setProblemName(e.target.value)} />
          </label>
          <label className="cif-field">
            <span>Target Population</span>
            <input type="text" value={targetPop} onChange={(e) => setTargetPop(e.target.value)} />
          </label>
          <label className="cif-field">
            <span>Target Outcome</span>
            <input type="text" value={targetOutcome} onChange={(e) => setTargetOutcome(e.target.value)} />
          </label>
          <label className="cif-field">
            <span>Desired Direction</span>
            <select value={direction} onChange={(e) => setDirection(e.target.value as OutcomeDirection)}>
              <option value="maximize">Maximize Outcome</option>
              <option value="minimize">Minimize Outcome</option>
            </select>
          </label>
          <label className="cif-field">
            <span>Utility / Objective Model</span>
            <select
              value={utilityType}
              onChange={(e) => setUtilityType(e.target.value as 'linear' | 'weighted' | 'cost_benefit' | 'mcda')}
            >
              <option value="weighted">Weighted Utility</option>
              <option value="linear">Linear Utility</option>
              <option value="cost_benefit">Cost-Benefit (Net Monetary Benefit)</option>
              <option value="mcda">Multi-Criteria Decision Analysis (MCDA)</option>
            </select>
          </label>
          <label className="cif-field">
            <span>Optimization Objective</span>
            <select
              value={objective}
              onChange={(e) => setObjective(e.target.value as OptimizationObjective)}
            >
              <option value="maximize_expected_utility">Maximize Expected Utility</option>
              <option value="maximize_mcda_score">Maximize MCDA Score</option>
              <option value="minimize_expected_cost_under_benefit_constraint">Minimize Cost under Benefit Constraint</option>
              <option value="maximize_benefit_under_budget_constraint">Maximize Benefit under Budget Constraint</option>
            </select>
          </label>
          <label className="cif-field">
            <span>Stage 6 Identification</span>
            <select value={identId} onChange={(e) => setIdentId(e.target.value)}>
              <option value="">-- None --</option>
              {identifications.map((i) => (
                <option key={i.identification_id} value={i.identification_id}>
                  {i.identification_id} ({i.status})
                </option>
              ))}
            </select>
          </label>
          <label className="cif-field">
            <span>Primary Option Stage 7 Estimation</span>
            <select value={opt1EstId} onChange={(e) => setOpt1EstId(e.target.value)}>
              <option value="">-- None --</option>
              {estimations.map((e) => (
                <option key={e.estimation_id} value={e.estimation_id}>
                  {e.estimation_id} · {e.estimator}
                </option>
              ))}
            </select>
          </label>
          <label className="cif-field">
            <span>Primary Option Stage 8 Intervention (optional)</span>
            <select value={opt1CfId} onChange={(e) => setOpt1CfId(e.target.value)}>
              <option value="">-- None --</option>
              {counterfactualRuns.map((r) => (
                <option key={r.run_id} value={r.run_id}>
                  {r.run_id} · {r.run_type}
                </option>
              ))}
            </select>
          </label>
          <label className="cif-field">
            <span>Alternative Option Stage 8 Run (optional)</span>
            <select value={opt2CfId} onChange={(e) => setOpt2CfId(e.target.value)}>
              <option value="">-- None --</option>
              {counterfactualRuns.map((r) => (
                <option key={r.run_id} value={r.run_id}>
                  {r.run_id} · {r.run_type}
                </option>
              ))}
            </select>
          </label>
          <label className="cif-field">
            <span>Stage 10 Reliability (optional)</span>
            <select value={relId} onChange={(e) => setRelId(e.target.value)}>
              <option value="">-- None --</option>
              {reliabilityHistory.map((r) => (
                <option key={r.reliability_id} value={r.reliability_id}>
                  {r.reliability_id} ({r.overall_status})
                </option>
              ))}
            </select>
          </label>
          <label className="cif-field">
            <span>Stage 11 Evidence Check (optional)</span>
            <select value={evId} onChange={(e) => setEvId(e.target.value)}>
              <option value="">-- None --</option>
              {evidenceHistory.map((e) => (
                <option key={e.evidence_id} value={e.evidence_id}>
                  {e.evidence_id} ({e.overall_status})
                </option>
              ))}
            </select>
          </label>
          <label className="cif-field">
            <span>Primary Direct Cost (optional)</span>
            <input type="number" value={opt1Cost} onChange={(e) => setOpt1Cost(e.target.value)} />
          </label>
          <label className="cif-field">
            <span>Primary Expected Harm</span>
            <input type="number" step="0.01" value={opt1Harm} onChange={(e) => setOpt1Harm(e.target.value)} />
          </label>
          <label className="cif-field">
            <span>Benefit Weight / Cost Weight / Monetary Value</span>
            <div style={{ display: 'flex', gap: '0.4rem' }}>
              <input type="number" step="0.1" value={benefitWeight} onChange={(e) => setBenefitWeight(e.target.value)} />
              <input type="number" step="0.001" value={costWeight} onChange={(e) => setCostWeight(e.target.value)} />
              <input type="number" step="50" value={monetaryVal} onChange={(e) => setMonetaryVal(e.target.value)} />
            </div>
          </label>
          <label className="cif-field">
            <span>Max Budget Constraint (optional)</span>
            <input type="number" placeholder="Unbounded" value={maxBudget} onChange={(e) => setMaxBudget(e.target.value)} />
          </label>
        </div>

        <label className="cif-field" style={{ marginTop: '0.5rem' }}>
          <span>Explicit Weight Justification</span>
          <input
            type="text"
            value={weightJustification}
            onChange={(e) => setWeightJustification(e.target.value)}
          />
        </label>

        <div className="cif-actions-row">
          <button
            type="button"
            className="cif-btn cif-btn-primary"
            disabled={busy}
            onClick={() => void runDecision('evaluate')}
          >
            <Scale size={15} /> {busy ? 'Evaluating…' : 'Evaluate Decision Options'}
          </button>
          <button
            type="button"
            className="cif-btn cif-btn-secondary"
            disabled={busy}
            onClick={() => void runDecision('optimize')}
          >
            Run Constrained Optimization
          </button>
        </div>
      </section>

      {errorMsg && (
        <div className="cif-alert cif-alert-error" role="alert">
          <AlertTriangle size={18} />
          <div>
            <strong>Decision Refusal / Error:</strong> {errorMsg}
          </div>
        </div>
      )}

      {/* Decision Evaluation History Table */}
      <section className="cif-card" aria-label="Decision Evaluation History">
        <div className="cif-section-header">
          <div>
            <h3 style={{ margin: 0 }}>Decision Evaluation History ({history.length})</h3>
            <p className="cif-muted" style={{ margin: '0.2rem 0 0', fontSize: '0.82rem' }}>
              Immutable historical decision records. Click <strong>Inspect</strong> on any row to load that
              exact decision record directly from the backend without recalculation.
            </p>
          </div>
        </div>

        {inspectError && (
          <div className="cif-alert cif-alert-error" role="alert" style={{ marginBottom: '0.75rem' }}>
            <AlertTriangle size={18} />
            <div>
              <strong>Unable to load decision details:</strong> {inspectError}
            </div>
          </div>
        )}

        {inspectingId && (
          <div className="cif-alert cif-alert-info" role="status" style={{ marginBottom: '0.75rem' }}>
            <FileText size={16} />
            <div>
              Loading immutable decision record <span className="cif-mono">{inspectingId}</span>…
            </div>
          </div>
        )}

        {history.length === 0 ? (
          <p className="cif-muted" style={{ margin: '0.5rem 0 0', fontSize: '0.86rem' }}>
            No historical decision evaluations recorded yet. Run an evaluation above to create an immutable
            decision artifact.
          </p>
        ) : (
          <div className="cif-table-wrap">
            <table className="cif-table">
              <thead>
                <tr>
                  <th>Decision ID</th>
                  <th>Name</th>
                  <th>Preferred Option</th>
                  <th>Feasible</th>
                  <th>Evaluated At</th>
                  <th>Action</th>
                </tr>
              </thead>
              <tbody>
                {history.map((h) => {
                  const isInspected = activeResult?.decision_id === h.decision_id;
                  const isLoadingRow = inspectingId === h.decision_id;
                  return (
                    <tr
                      key={h.decision_id}
                      style={{
                        background: isInspected ? 'rgba(89, 23, 27, 0.06)' : undefined,
                      }}
                    >
                      <td className="cif-mono">{h.decision_id}</td>
                      <td>
                        <strong>{h.name}</strong>
                        {isInspected && (
                          <span className="cif-badge cif-badge-burgundy" style={{ marginLeft: '0.45rem' }}>
                            Inspecting
                          </span>
                        )}
                      </td>
                      <td className="cif-mono">{h.preferred_option_id ?? 'None'}</td>
                      <td>{h.feasible ? 'Yes' : 'No'}</td>
                      <td className="cif-mono" style={{ fontSize: '0.78rem' }}>
                        {h.evaluated_at ? new Date(h.evaluated_at).toLocaleString() : '—'}
                      </td>
                      <td>
                        <button
                          type="button"
                          className="cif-btn cif-btn-secondary"
                          aria-label={`Inspect decision ${h.decision_id}`}
                          disabled={isLoadingRow}
                          onClick={() => void handleInspectDecision(h.decision_id)}
                        >
                          <Eye size={13} />
                          {isLoadingRow ? 'Loading…' : 'Inspect'}
                        </button>
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        )}
      </section>

      {/* Complete Decision Evaluation & Inspection Detail Panel */}
      {activeResult && (
        <section
          ref={detailPanelRef}
          className="cif-card cif-decision-detail-panel"
          data-testid="decision-detail-panel"
          aria-label="Decision Evaluation Results"
        >
          <div className="cif-section-header" style={{ alignItems: 'flex-start' }}>
            <div style={{ minWidth: 0, flex: '1 1 320px' }}>
              <div
                style={{
                  fontSize: '0.72rem',
                  fontWeight: 700,
                  textTransform: 'uppercase',
                  letterSpacing: '0.07em',
                  color: 'var(--brand-burgundy)',
                  marginBottom: '0.2rem',
                }}
              >
                {activeSourceMode === 'inspected'
                  ? 'Historical Decision Audit Artifact (Read-Only · Not Recalculated)'
                  : 'Completed Decision Evaluation'}
              </div>
              <h3 style={{ margin: 0, display: 'flex', alignItems: 'center', gap: '0.45rem', flexWrap: 'wrap' }}>
                <CheckCircle2 size={18} color="var(--brand-burgundy)" />
                <span>{activeResult.name}</span>
                <span className="cif-mono" style={{ fontSize: '0.88rem', color: 'var(--text-muted)' }}>
                  ({activeResult.decision_id})
                </span>
              </h3>
              <p className="cif-muted" style={{ margin: '0.35rem 0 0', lineHeight: 1.5 }}>
                {activeResult.summary}
              </p>
            </div>
            <div style={{ display: 'flex', gap: '0.45rem', flexWrap: 'wrap', alignItems: 'center' }}>
              <span
                className={`cif-badge ${
                  activeResult.optimization.feasible ? 'cif-badge-emerald' : 'cif-badge-burgundy'
                }`}
              >
                {activeResult.optimization.feasible ? 'Feasible' : 'Infeasible'}
              </span>
              <span
                className={`cif-badge ${
                  abstentionApproved && activeResult.optimization.feasible
                    ? 'cif-badge-emerald'
                    : 'cif-badge-amber'
                }`}
              >
                {!activeResult.optimization.feasible
                  ? 'Not Approved (Infeasible)'
                  : linkedAbstention
                    ? `Stage 13 Gate: ${linkedAbstention.status}`
                    : 'Stage 13 Gate: Pending (Not Approved)'}
              </span>
              <button
                type="button"
                className="cif-btn cif-btn-secondary"
                aria-label="Close decision details"
                onClick={handleCloseDetails}
              >
                <X size={14} /> Close Details
              </button>
            </div>
          </div>

          {/* Stage 13 Abstention Gate Banner (explicitly refuses claiming approval when unapproved/infeasible) */}
          <div
            className={`cif-alert ${
              abstentionApproved && activeResult.optimization.feasible ? 'cif-alert-info' : 'cif-alert-warning'
            }`}
            role="note"
            style={{ marginTop: '0.75rem' }}
          >
            {abstentionApproved && activeResult.optimization.feasible ? (
              <ShieldCheck size={17} />
            ) : (
              <ShieldAlert size={17} />
            )}
            <div>
              <strong>Stage 13 Abstention-Gate Status:</strong>{' '}
              {!activeResult.optimization.feasible ? (
                <>
                  Optimization is <strong>infeasible</strong> (
                  {activeResult.optimization.infeasibility_reason || 'constraint violation'}). No
                  recommendation is approved.
                </>
              ) : linkedAbstention ? (
                <>
                  Evaluated via <span className="cif-mono">{linkedAbstention.abstention_id}</span> — status:{' '}
                  <span className="cif-mono">{linkedAbstention.status}</span> ({linkedAbstention.summary}).
                </>
              ) : (
                <>
                  No Stage 13 Abstention evaluation has cleared{' '}
                  <span className="cif-mono">{activeResult.decision_id}</span> yet. This decision evaluation is{' '}
                  <strong>not approved</strong> for a Stage 14 recommendation until Stage 13 safety gates pass.
                </>
              )}
            </div>
          </div>

          {/* Dedicated, strictly constrained Chart Container (ZERO overlapping text) */}
          {utilityChart && (
            <div className="cif-decision-chart-shell" data-testid="decision-chart-shell">
              <PlotlyChart
                title="Decision Options: Risk-Adjusted Utility vs. Estimated Causal Effect"
                data={utilityChart.data}
                layout={utilityChart.layout}
                height={340}
              />
            </div>
          )}

          {/* Separate Explanatory Notes Grid strictly BELOW the chart */}
          <div className="cif-decision-explain-grid" data-testid="decision-explanatory-section">
            <div className="cif-decision-note-card">
              <div className="cif-kpi-mini-label">Optimization &amp; Ranking Summary</div>
              <p className="cif-decision-note-text">
                <strong>Objective:</strong>{' '}
                <span className="cif-mono">{activeResult.optimization.objective}</span> (
                <span className="cif-mono">{activeResult.optimization.solver_method}</span>)
                <br />
                <strong>Highest-Ranked Feasible Option:</strong>{' '}
                {activeResult.optimization.selected_option_name ?? 'None'} (
                <span className="cif-mono">{activeResult.optimization.selected_option_id ?? 'none'}</span>)
                <br />
                <strong>Domain / Population / Outcome:</strong> {activeResult.domain_type} ·{' '}
                {activeResult.target_population} · <span className="cif-mono">{activeResult.target_outcome}</span> (
                {activeResult.desired_direction})
              </p>
            </div>

            <div className="cif-decision-note-card">
              <div className="cif-kpi-mini-label">Utility &amp; Cost-Benefit Interpretation</div>
              <p className="cif-decision-note-text">
                {utilityNote}
                <br />
                <span style={{ color: 'var(--text-muted)' }}>{costIntegrityNote}</span>
              </p>
            </div>

            <div className="cif-decision-note-card">
              <div className="cif-kpi-mini-label">Risk, Uncertainty &amp; Epistemic Boundary</div>
              <p className="cif-decision-note-text">
                {activeResult.epistemic_disclaimer}
                <br />
                <span style={{ color: 'var(--text-muted)' }}>{riskDisclaimer}</span>
              </p>
            </div>
          </div>

          {/* Complete Evaluated Options & Rankings Table */}
          <h4 style={{ margin: '1.1rem 0 0.5rem' }}>
            Evaluated Options &amp; Rankings ({sortedOptions.length})
          </h4>
          <div className="cif-table-wrap">
            <table className="cif-table">
              <thead>
                <tr>
                  <th>Rank</th>
                  <th>Option</th>
                  <th>Estimated Causal Effect</th>
                  <th>95% Effect CI</th>
                  <th>Cost &amp; Source</th>
                  <th>Utility (Expected / Risk-Adj · CI)</th>
                  <th>Net Benefit / MCDA</th>
                  <th>Feasible</th>
                </tr>
              </thead>
              <tbody>
                {sortedOptions.map((opt) => (
                  <tr key={opt.option_id}>
                    <td className="cif-mono">{opt.rank ?? '—'}</td>
                    <td>
                      <strong>{opt.name}</strong>{' '}
                      {opt.is_baseline && <span className="cif-badge cif-badge-slate">baseline</span>}
                      <div className="cif-mono" style={{ fontSize: '0.72rem', color: 'var(--text-muted)' }}>
                        {opt.option_id}
                        {opt.effect_estimand ? ` · ${opt.effect_estimand}` : ''}
                      </div>
                    </td>
                    <td className="cif-mono">
                      {opt.estimated_effect !== null ? opt.estimated_effect.toFixed(4) : 'N/A'}
                    </td>
                    <td className="cif-mono">
                      {opt.effect_ci_lower !== null && opt.effect_ci_upper !== null
                        ? `[${opt.effect_ci_lower.toFixed(3)}, ${opt.effect_ci_upper.toFixed(3)}]`
                        : 'N/A'}
                    </td>
                    <td style={{ fontSize: '0.8rem' }}>
                      {opt.total_cost !== null ? `${opt.total_cost} (${opt.cost_source})` : 'unavailable'}
                    </td>
                    <td className="cif-mono" style={{ fontSize: '0.79rem' }}>
                      {opt.risk_adjusted_utility !== null ? opt.risk_adjusted_utility.toFixed(4) : 'N/A'}
                      {opt.utility_ci_lower !== null && opt.utility_ci_upper !== null
                        ? ` [${opt.utility_ci_lower.toFixed(3)}, ${opt.utility_ci_upper.toFixed(3)}]`
                        : ''}
                    </td>
                    <td className="cif-mono" style={{ fontSize: '0.79rem' }}>
                      NB: {opt.net_benefit !== null ? opt.net_benefit.toFixed(2) : '—'}
                      {' · '}MCDA: {opt.mcda_score !== null ? opt.mcda_score.toFixed(4) : '—'}
                    </td>
                    <td style={{ fontSize: '0.8rem' }}>
                      {opt.feasible ? 'Yes' : `No (${opt.constraint_violations.join('; ')})`}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>

          {/* Constraints, Assumptions, Warnings & Provenance Grid */}
          <div className="cif-decision-explain-grid" style={{ marginTop: '1rem' }}>
            <div className="cif-decision-note-card">
              <div className="cif-kpi-mini-label">Constraints &amp; Diagnostics</div>
              <ul className="cif-list" style={{ marginTop: '0.35rem', fontSize: '0.8rem' }}>
                <li>
                  Feasible options: {activeResult.diagnostics.feasible_options_count} · Infeasible:{' '}
                  {activeResult.diagnostics.infeasible_options_count}
                </li>
                <li>
                  Ranking sensitive to weight perturbations:{' '}
                  {activeResult.diagnostics.ranking_sensitive_to_weights ? 'Yes' : 'No'}
                </li>
                {activeResult.optimization.active_constraints.length > 0 ? (
                  <li>Active constraints: {activeResult.optimization.active_constraints.join('; ')}</li>
                ) : configuredConstraints.length > 0 ? (
                  <li>Configured constraints: {configuredConstraints.join('; ')}</li>
                ) : (
                  <li>Active constraints: None declared (unconstrained feasible set).</li>
                )}
                {activeResult.optimization.infeasibility_reason && (
                  <li style={{ color: 'var(--brand-burgundy)' }}>
                    Infeasibility reason: {activeResult.optimization.infeasibility_reason}
                  </li>
                )}
              </ul>
            </div>

            <div className="cif-decision-note-card">
              <div className="cif-kpi-mini-label">
                Warnings ({activeResult.warnings.length}) &amp; Limitations ({activeResult.limitations.length})
              </div>
              {activeResult.warnings.length > 0 ? (
                <ul className="cif-list" style={{ marginTop: '0.35rem', fontSize: '0.8rem', color: '#92400e' }}>
                  {activeResult.warnings.map((w, idx) => (
                    <li key={idx}>{w}</li>
                  ))}
                </ul>
              ) : (
                <p className="cif-decision-note-text" style={{ color: 'var(--text-muted)' }}>
                  No explicit evaluation warnings recorded.
                </p>
              )}
              {activeResult.limitations.length > 0 && (
                <ul className="cif-list" style={{ marginTop: '0.35rem', fontSize: '0.78rem' }}>
                  {activeResult.limitations.map((lim, idx) => (
                    <li key={idx}>{lim}</li>
                  ))}
                </ul>
              )}
            </div>

            <div className="cif-decision-note-card">
              <div className="cif-kpi-mini-label">Original Provenance &amp; Upstream Artifacts</div>
              <div className="cif-mono" style={{ fontSize: '0.75rem', lineHeight: 1.55, color: 'var(--text-secondary)', wordBreak: 'break-word' }}>
                <div>decision_id: {activeResult.decision_id}</div>
                <div>problem_id: {activeResult.decision_problem_id}</div>
                <div>evaluated_at: {activeResult.evaluated_at}</div>
                {provenanceHash && <div>config_hash: {provenanceHash}</div>}
                <div>
                  identification_id: {activeResult.identification_id ?? 'none'} · reliability_id:{' '}
                  {activeResult.reliability_id ?? 'none'} · evidence_id: {activeResult.evidence_id ?? 'none'}
                </div>
                <div>
                  estimations: [{activeResult.estimation_ids?.join(', ') || 'none'}] · counterfactuals: [
                  {activeResult.counterfactual_run_ids?.join(', ') || 'none'}]
                </div>
                <div>storage_path: {activeResult.storage_path}</div>
              </div>
            </div>
          </div>

          {/* Recorded Assumptions */}
          {activeResult.assumptions.length > 0 && (
            <details style={{ marginTop: '0.9rem' }}>
              <summary
                style={{
                  cursor: 'pointer',
                  fontSize: '0.82rem',
                  fontWeight: 600,
                  color: 'var(--brand-burgundy)',
                }}
              >
                Recorded Causal &amp; Structural Assumptions ({activeResult.assumptions.length})
              </summary>
              <ul className="cif-list" style={{ marginTop: '0.45rem', fontSize: '0.8rem' }}>
                {activeResult.assumptions.map((a, idx) => (
                  <li key={idx}>{a}</li>
                ))}
              </ul>
            </details>
          )}
        </section>
      )}
    </div>
  );
}
