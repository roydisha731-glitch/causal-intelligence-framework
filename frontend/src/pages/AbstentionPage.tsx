import { useState } from 'react';
import { AlertTriangle, ShieldAlert, ShieldCheck } from 'lucide-react';
import { cifApi } from '../services/api';
import type {
  AbstentionResultRecord,
  AbstentionSummary,
  DecisionGateDescriptor,
  DecisionSummary,
} from '../types/cif';

interface AbstentionPageProps {
  gates: DecisionGateDescriptor[];
  decisions: DecisionSummary[];
  history: AbstentionSummary[];
  onDataUpdated: () => Promise<void>;
}

export function AbstentionPage({
  gates,
  decisions,
  history,
  onDataUpdated,
}: AbstentionPageProps) {
  const [decisionId, setDecisionId] = useState(decisions[0]?.decision_id ?? '');
  const [requireIdent, setRequireIdent] = useState(true);
  const [blockMissingCosts, setBlockMissingCosts] = useState(false);
  const [blockSensitive, setBlockSensitive] = useState(false);

  const [activeResult, setActiveResult] = useState<AbstentionResultRecord | null>(null);
  const [busy, setBusy] = useState(false);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);

  const runGates = async () => {
    setBusy(true);
    setErrorMsg(null);
    try {
      const res = await cifApi.evaluateAbstention({
        decision_id: decisionId || null,
        thresholds: {
          require_identification_artifact: requireIdent,
          block_on_missing_costs: blockMissingCosts,
          block_on_sensitive_evidence: blockSensitive,
        },
      });
      setActiveResult(res);
      await onDataUpdated();
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : 'Abstention gate evaluation failed.');
    } finally {
      setBusy(false);
    }
  };

  return (
    <div className="cif-stack">
      <section className="cif-card">
        <div className="cif-section-header">
          <div>
            <h2>Abstention &amp; Evidence Sufficiency Gates</h2>
            <p className="cif-muted">
              Mandatory deterministic safety gate evaluating causal identification, reliability,
              robustness, and decision feasibility/completeness before permitting a recommendation.
            </p>
          </div>
          <span className="cif-badge cif-badge-burgundy">
            {gates.length} Configurable Gates · {history.length} Stored Evaluations
          </span>
        </div>

        <div className="cif-form-grid">
          <label className="cif-field">
            <span>Decision Evaluation Artifact</span>
            <select value={decisionId} onChange={(e) => setDecisionId(e.target.value)}>
              <option value="">-- Select decision artifact --</option>
              {decisions.map((d) => (
                <option key={d.decision_id} value={d.decision_id}>
                  {d.decision_id} · {d.name}
                </option>
              ))}
            </select>
          </label>
        </div>

        <div className="cif-checkbox-grid" style={{ display: 'flex', flexDirection: 'column', gap: '0.5rem', marginBottom: '1rem' }}>
          <label className="cif-checkbox-row">
            <input type="checkbox" checked={requireIdent} onChange={(e) => setRequireIdent(e.target.checked)} />
            <span>Require Causal Identification Artifact</span>
          </label>
          <label className="cif-checkbox-row">
            <input
              type="checkbox"
              checked={blockMissingCosts}
              onChange={(e) => setBlockMissingCosts(e.target.checked)}
            />
            <span>Block when Explicit Costs are Missing</span>
          </label>
          <label className="cif-checkbox-row">
            <input type="checkbox" checked={blockSensitive} onChange={(e) => setBlockSensitive(e.target.checked)} />
            <span>Block on Sensitive Robustness Evidence</span>
          </label>
        </div>

        <button
          type="button"
          className="cif-btn cif-btn-primary"
          disabled={busy || !decisionId}
          onClick={() => void runGates()}
        >
          <ShieldCheck size={15} /> Evaluate Abstention Safety Gates
        </button>
      </section>

      {errorMsg && (
        <div className="cif-alert cif-alert-error" role="alert">
          <AlertTriangle size={18} />
          <div>{errorMsg}</div>
        </div>
      )}

      {activeResult && (
        <section className="cif-card" aria-label="Abstention Gate Result">
          <div className="cif-section-header">
            <div>
              <h3>
                <ShieldAlert size={18} /> Gate Decision:{' '}
                <span className="cif-mono">{activeResult.abstention_id}</span>
              </h3>
              <p className="cif-muted">{activeResult.summary}</p>
            </div>
            <span
              className={`cif-badge ${
                activeResult.recommendation_permitted ? 'cif-badge-green' : 'cif-badge-red'
              }`}
            >
              {activeResult.status}
            </span>
          </div>

          <p className="cif-muted">{activeResult.baseline_vs_abstention_note}</p>

          <div className="cif-table-wrap" style={{ marginTop: '1rem' }}>
            <table className="cif-table">
              <thead>
                <tr>
                  <th>Gate</th>
                  <th>Category</th>
                  <th>Status</th>
                  <th>Blocks?</th>
                  <th>Explanation</th>
                </tr>
              </thead>
              <tbody>
                {activeResult.gate_evaluations.map((g) => (
                  <tr key={g.gate_id}>
                    <td className="cif-mono">{g.gate_id}</td>
                    <td>{g.gate_category}</td>
                    <td>{g.evaluation_status}</td>
                    <td>{g.blocks_recommendation ? 'YES (BLOCKING)' : 'No'}</td>
                    <td>{g.explanation}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>

          {activeResult.evidence_requests.length > 0 && (
            <div style={{ marginTop: '1.25rem' }}>
              <h4>Structured Additional Evidence Requests ({activeResult.evidence_requests.length})</h4>
              <div className="cif-table-wrap">
                <table className="cif-table">
                  <thead>
                    <tr>
                      <th>Priority</th>
                      <th>Target Stage</th>
                      <th>Missing Evidence</th>
                      <th>Required Action</th>
                    </tr>
                  </thead>
                  <tbody>
                    {activeResult.evidence_requests.map((req) => (
                      <tr key={req.request_id}>
                        <td>{req.priority.toUpperCase()}</td>
                        <td>Stage {req.target_cif_stage}</td>
                        <td>{req.missing_evidence}</td>
                        <td>{req.required_data_or_validation}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>
          )}
        </section>
      )}
    </div>
  );
}
