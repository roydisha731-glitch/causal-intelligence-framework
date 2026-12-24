import { useState } from 'react';
import { Activity, AlertTriangle, CheckCircle2, ClipboardCheck } from 'lucide-react';
import { AdaptiveGuidanceBanner } from '../components/AdaptiveGuidanceBanner';
import { cifApi } from '../services/api';
import type {
  DatasetMetadata,
  DecisionAuditTrailRecord,
  DecisionSummary,
  HumanFeedbackRecord,
  MonitoringAlertRecord,
  MonitoringRunResultRecord,
  RecommendationSummary,
  RoleCapabilities,
} from '../types/cif';

interface MonitoringPageProps {
  datasets: DatasetMetadata[];
  decisions: DecisionSummary[];
  recommendations: RecommendationSummary[];
  feedbackList: HumanFeedbackRecord[];
  alerts: MonitoringAlertRecord[];
  events: MonitoringRunResultRecord[];
  capabilities?: RoleCapabilities;
  onDataUpdated: () => Promise<void>;
}

export function MonitoringPage({
  datasets,
  decisions,
  recommendations,
  feedbackList,
  alerts,
  events,
  capabilities,
  onDataUpdated,
}: MonitoringPageProps) {
  const canSubmitFeedback = capabilities ? capabilities.can_submit_monitoring_feedback : true;
  const [recId, setRecId] = useState(recommendations[0]?.recommendation_id ?? '');
  const [reviewerId, setReviewerId] = useState('domain_reviewer_01');
  const [humanDecision, setHumanDecision] = useState<'accepted' | 'rejected' | 'modified' | 'not_applicable'>('accepted');
  const [modifiedAction, setModifiedAction] = useState('');
  const [rationale, setRationale] = useState('Reviewed causal evidence, uncertainty, and local feasibility.');

  const [obsMean, setObsMean] = useState('9.5');
  const [obsN, setObsN] = useState('100');
  const [refDsId, setRefDsId] = useState(datasets[0]?.dataset_id ?? '');
  const [evalDsId, setEvalDsId] = useState(datasets[1]?.dataset_id ?? datasets[0]?.dataset_id ?? '');

  const [auditDecisionId, setAuditDecisionId] = useState(decisions[0]?.decision_id ?? '');
  const [auditTrail, setAuditTrail] = useState<DecisionAuditTrailRecord | null>(null);
  const [lastEvent, setLastEvent] = useState<MonitoringRunResultRecord | null>(null);
  const [statusMsg, setStatusMsg] = useState<string | null>(null);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);

  const submitFeedback = async () => {
    setBusy(true);
    setErrorMsg(null);
    setStatusMsg(null);
    try {
      const fb = await cifApi.submitHumanFeedback({
        recommendation_id: recId,
        reviewer_id: reviewerId,
        human_decision: humanDecision,
        modified_action: humanDecision === 'modified' ? modifiedAction : null,
        written_rationale: rationale,
      });
      setStatusMsg(`Recorded immutable feedback ${fb.feedback_id} (${fb.human_decision}); original recommendation preserved unchanged.`);
      await onDataUpdated();
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : 'Feedback submission failed.');
    } finally {
      setBusy(false);
    }
  };

  const recordOutcomeAndMonitor = async () => {
    setBusy(true);
    setErrorMsg(null);
    setStatusMsg(null);
    try {
      await cifApi.recordObservedOutcome({
        recommendation_id: recId,
        observed_outcome_mean: Number(obsMean),
        observed_sample_size: Number(obsN) || 50,
        evaluation_dataset_id: evalDsId || null,
      });
      const mon = await cifApi.runMonitoring({
        recommendation_id: recId,
        reference_dataset_id: refDsId && evalDsId && refDsId !== evalDsId ? refDsId : null,
        evaluation_dataset_id: refDsId && evalDsId && refDsId !== evalDsId ? evalDsId : null,
        auto_create_reassessment_on_alert: true,
      });
      setLastEvent(mon);
      setStatusMsg(mon.summary);
      await onDataUpdated();
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : 'Monitoring run failed.');
    } finally {
      setBusy(false);
    }
  };

  const loadAudit = async () => {
    if (!auditDecisionId) return;
    setBusy(true);
    setErrorMsg(null);
    try {
      setAuditTrail(await cifApi.getDecisionAuditTrail(auditDecisionId));
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : 'Failed to load audit trail.');
    } finally {
      setBusy(false);
    }
  };

  return (
    <div className="cif-stack">
      <section className="cif-card">
        <div className="cif-section-header">
          <div>
            <div className="cif-workspace-eyebrow">
              Meridian 08 · Stage 06 · Post-Decision Audit &amp; Drift Ledger (Feedback → Stage 01)
            </div>
            <h2>Monitoring &amp; Human Feedback</h2>
            <p className="cif-muted">
              Record human review actions without mutating historical recommendations, monitor
              post-decision outcomes and distribution shift, emit human-approved data reassessment
              triggers, and inspect full audit trails.
            </p>
          </div>
          <span className="cif-badge cif-badge-burgundy">
            {feedbackList.length} Feedback · {alerts.length} Alerts · {events.length} Events
          </span>
        </div>

        <AdaptiveGuidanceBanner
          datasetId={refDsId || datasets[0]?.dataset_id}
          workspaceId="monitoring_feedback"
        />

        <div className="cif-form-grid">
          <label className="cif-field">
            <span>Recommendation Artifact</span>
            <select value={recId} onChange={(e) => setRecId(e.target.value)}>
              <option value="">-- Select recommendation --</option>
              {recommendations.map((r) => (
                <option key={r.recommendation_id} value={r.recommendation_id}>
                  {r.recommendation_id} · {r.selected_option_name} {r.is_outdated ? '(OUTDATED)' : ''}
                </option>
              ))}
            </select>
          </label>
          <label className="cif-field">
            <span>Reviewer Identifier</span>
            <input type="text" value={reviewerId} onChange={(e) => setReviewerId(e.target.value)} />
          </label>
          <label className="cif-field">
            <span>Human Decision</span>
            <select
              value={humanDecision}
              onChange={(e) =>
                setHumanDecision(e.target.value as 'accepted' | 'rejected' | 'modified' | 'not_applicable')
              }
            >
              <option value="accepted">Accept Recommendation</option>
              <option value="rejected">Reject Recommendation</option>
              <option value="modified">Modify Proposed Action</option>
              <option value="not_applicable">Mark Not Applicable</option>
            </select>
          </label>
          {humanDecision === 'modified' && (
            <label className="cif-field">
              <span>Modified Action</span>
              <input
                type="text"
                placeholder="Describe modified operational action"
                value={modifiedAction}
                onChange={(e) => setModifiedAction(e.target.value)}
              />
            </label>
          )}
          <label className="cif-field">
            <span>Written Rationale</span>
            <input type="text" value={rationale} onChange={(e) => setRationale(e.target.value)} />
          </label>
        </div>

        <button
          type="button"
          className="cif-btn cif-btn-primary"
          disabled={!canSubmitFeedback || busy || !recId}
          title={canSubmitFeedback ? undefined : 'Submitting human feedback requires Admin permissions'}
          onClick={() => void submitFeedback()}
        >
          <ClipboardCheck size={15} /> {canSubmitFeedback ? 'Submit Human Feedback' : 'Feedback Submission (Admin Only)'}
        </button>
      </section>

      <section className="cif-card">
        <h3>Post-Decision Outcome &amp; Stage 10 Distribution-Shift Monitoring</h3>

        <div className="cif-form-grid">
          <label className="cif-field">
            <span>Observed Outcome Mean</span>
            <input type="number" step="0.1" value={obsMean} onChange={(e) => setObsMean(e.target.value)} />
          </label>
          <label className="cif-field">
            <span>Observed Sample Size</span>
            <input type="number" value={obsN} onChange={(e) => setObsN(e.target.value)} />
          </label>
          <label className="cif-field">
            <span>Reference Dataset (optional shift check)</span>
            <select value={refDsId} onChange={(e) => setRefDsId(e.target.value)}>
              <option value="">-- None --</option>
              {datasets.map((ds) => (
                <option key={ds.dataset_id} value={ds.dataset_id}>
                  {ds.name} ({ds.dataset_id})
                </option>
              ))}
            </select>
          </label>
          <label className="cif-field">
            <span>New Monitoring Dataset (optional shift check)</span>
            <select value={evalDsId} onChange={(e) => setEvalDsId(e.target.value)}>
              <option value="">-- None --</option>
              {datasets.map((ds) => (
                <option key={ds.dataset_id} value={ds.dataset_id}>
                  {ds.name} ({ds.dataset_id})
                </option>
              ))}
            </select>
          </label>
        </div>
        <button
          type="button"
          className="cif-btn cif-btn-secondary"
          disabled={!canSubmitFeedback || busy || !recId}
          title={canSubmitFeedback ? undefined : 'Recording outcomes and running monitoring require Admin permissions'}
          onClick={() => void recordOutcomeAndMonitor()}
        >
          <Activity size={15} />{' '}
          {canSubmitFeedback ? 'Record Outcome & Run Monitoring' : 'Outcome Monitoring (Admin Only)'}
        </button>
      </section>

      {statusMsg && (
        <div className="cif-alert cif-alert-info">
          <CheckCircle2 size={18} />
          <div>{statusMsg}</div>
        </div>
      )}
      {errorMsg && (
        <div className="cif-alert cif-alert-error" role="alert">
          <AlertTriangle size={18} />
          <div>{errorMsg}</div>
        </div>
      )}

      {lastEvent && (
        <section className="cif-card">
          <h3>Latest Monitoring Event: <span className="cif-mono">{lastEvent.event_id}</span></h3>
          <p>{lastEvent.summary}</p>
          {lastEvent.stage2_feedback_signal && (
            <div className="cif-alert cif-alert-info">
              <strong>Stage 15 → Stage 2 Controlled Feedback Trigger Emitted:</strong>{' '}
              {lastEvent.stage2_feedback_signal.signal_id} (mutates_raw_data=
              {String(lastEvent.stage2_feedback_signal.mutates_raw_data)}, requires_human_approval=
              {String(lastEvent.stage2_feedback_signal.requires_human_approval)})
            </div>
          )}
        </section>
      )}

      <section className="cif-card">
        <h3>Immutable Decision Audit Trail (Stages 12–15)</h3>
        <div className="cif-actions-row">
          <select value={auditDecisionId} onChange={(e) => setAuditDecisionId(e.target.value)}>
            <option value="">-- Select decision ID --</option>
            {decisions.map((d) => (
              <option key={d.decision_id} value={d.decision_id}>
                {d.decision_id} · {d.name}
              </option>
            ))}
          </select>
          <button
            type="button"
            className="cif-btn cif-btn-secondary"
            disabled={busy || !auditDecisionId}
            onClick={() => void loadAudit()}
          >
            Load Audit Trail
          </button>
        </div>

        {auditTrail && (
          <div style={{ marginTop: '1rem' }}>
            <p>
              <strong>Decision:</strong> {auditTrail.decision_id} ·{' '}
              <strong>Abstentions:</strong> {auditTrail.abstention_records.length} ·{' '}
              <strong>Recommendations:</strong> {auditTrail.recommendation_records.length} ·{' '}
              <strong>Feedback:</strong> {auditTrail.human_feedback_records.length} ·{' '}
              <strong>Alerts:</strong> {auditTrail.alerts.length} ·{' '}
              <strong>Reassessments:</strong> {auditTrail.reassessment_events.length}
            </p>
          </div>
        )}
      </section>
    </div>
  );
}
