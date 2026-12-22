import { useState } from 'react';
import { AlertTriangle, CheckCircle2, FileCheck2 } from 'lucide-react';
import { cifApi } from '../services/api';
import type {
  AbstentionSummary,
  DecisionSummary,
  RecommendationResultRecord,
  RecommendationSummary,
} from '../types/cif';

interface RecommendationsPageProps {
  decisions: DecisionSummary[];
  abstentions: AbstentionSummary[];
  history: RecommendationSummary[];
  onDataUpdated: () => Promise<void>;
}

export function RecommendationsPage({
  decisions,
  abstentions,
  history,
  onDataUpdated,
}: RecommendationsPageProps) {
  const [decisionId, setDecisionId] = useState(decisions[0]?.decision_id ?? '');
  const [abstentionId, setAbstentionId] = useState(abstentions[0]?.abstention_id ?? '');
  const [activeRec, setActiveRec] = useState<RecommendationResultRecord | null>(null);
  const [busy, setBusy] = useState(false);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);

  const generate = async () => {
    setBusy(true);
    setErrorMsg(null);
    try {
      const rec = await cifApi.generateRecommendation({
        decision_id: decisionId,
        abstention_id: abstentionId,
      });
      setActiveRec(rec);
      await onDataUpdated();
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : 'Recommendation blocked or failed.');
    } finally {
      setBusy(false);
    }
  };

  return (
    <div className="cif-stack">
      <section className="cif-card">
        <div className="cif-section-header">
          <div>
            <h2>Explainable Decision Recommendations</h2>
            <p className="cif-muted">
              Generates evidence-linked, 10-point explained decision recommendations strictly gated by
              abstention safety-gate clearance.
            </p>
          </div>
          <span className="cif-badge cif-badge-burgundy">{history.length} Stored Recommendations</span>
        </div>

        <div className="cif-form-grid">
          <label className="cif-field">
            <span>Decision Evaluation Artifact</span>
            <select value={decisionId} onChange={(e) => setDecisionId(e.target.value)}>
              <option value="">-- Select decision --</option>
              {decisions.map((d) => (
                <option key={d.decision_id} value={d.decision_id}>
                  {d.decision_id} · {d.name}
                </option>
              ))}
            </select>
          </label>
          <label className="cif-field">
            <span>Abstention Gate Clearance</span>
            <select value={abstentionId} onChange={(e) => setAbstentionId(e.target.value)}>
              <option value="">-- Select abstention evaluation --</option>
              {abstentions.map((a) => (
                <option key={a.abstention_id} value={a.abstention_id}>
                  {a.abstention_id} · {a.status}
                </option>
              ))}
            </select>
          </label>
        </div>

        <button
          type="button"
          className="cif-btn cif-btn-primary"
          disabled={busy || !decisionId || !abstentionId}
          onClick={() => void generate()}
        >
          <FileCheck2 size={15} /> Generate Explainable Recommendation
        </button>
      </section>

      {errorMsg && (
        <div className="cif-alert cif-alert-error" role="alert">
          <AlertTriangle size={18} />
          <div>
            <strong>Blocked by Safety Gate:</strong> {errorMsg}
          </div>
        </div>
      )}

      {activeRec && (
        <section className="cif-card" aria-label="Recommendation Inspector">
          <div className="cif-section-header">
            <div>
              <h3>
                <CheckCircle2 size={18} /> {activeRec.selected_option_name} (
                <span className="cif-mono">{activeRec.recommendation_id}</span>)
              </h3>
              <p className="cif-muted">{activeRec.explanation.what_is_recommended}</p>
            </div>
            <span className="cif-badge cif-badge-green">{activeRec.status}</span>
          </div>

          <div className="cif-alert cif-alert-info">
            {activeRec.explanation.non_advisory_disclaimer}
          </div>

          <h4>10-Point Structured Explanation</h4>
          <ul>
            <li><strong>Alternatives Evaluated:</strong> {activeRec.explanation.alternatives_evaluated}</li>
            <li><strong>Why Ranked Highest:</strong> {activeRec.explanation.why_selected_ranked_highest}</li>
            <li><strong>Supporting Causal Findings:</strong> {activeRec.explanation.supporting_causal_findings}</li>
            <li><strong>Uncertainty Impact:</strong> {activeRec.explanation.affecting_uncertainty_estimates}</li>
            <li><strong>Robustness Evidence:</strong> {activeRec.explanation.supporting_or_weakening_robustness}</li>
            <li><strong>Constraints Applied:</strong> {activeRec.explanation.constraints_affecting_result}</li>
            <li><strong>Trade-Offs:</strong> {activeRec.explanation.tradeoffs_considered}</li>
            <li><strong>What Would Change Recommendation:</strong> {activeRec.explanation.what_would_change_recommendation.join(' | ')}</li>
          </ul>

          <h4 style={{ marginTop: '1rem' }}>Upstream Evidence Links ({activeRec.explanation.evidence_links.length})</h4>
          <div className="cif-table-wrap">
            <table className="cif-table">
              <thead>
                <tr>
                  <th>Stage</th>
                  <th>Artifact ID</th>
                  <th>Category</th>
                  <th>Contribution</th>
                </tr>
              </thead>
              <tbody>
                {activeRec.explanation.evidence_links.map((l, idx) => (
                  <tr key={`${l.artifact_id}-${idx}`}>
                    <td>Stage {l.stage_number}</td>
                    <td className="cif-mono">{l.artifact_id}</td>
                    <td>{l.evidence_category}</td>
                    <td>{l.summary_contribution}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </section>
      )}
    </div>
  );
}
