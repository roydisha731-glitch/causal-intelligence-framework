import { type FormEvent, useCallback, useEffect, useState } from 'react';
import { Eye, KeyRound, ShieldAlert, ShieldCheck, Trash2, UserPlus } from 'lucide-react';
import { cifApi, formatApiError } from '../services/api';
import type {
  ArtifactVisibility,
  AuditEventRecord,
  DatasetMetadata,
  DecisionSummary,
  DiscoveryResultRecord,
  EstimationResultRecord,
  ExperimentRecord,
  IdentificationResultRecord,
  RecommendationSummary,
  UserSummary,
  VisibilityRecord,
} from '../types/cif';

interface AccessGovernancePageProps {
  datasets: DatasetMetadata[];
  discoveryResults: DiscoveryResultRecord[];
  identifications: IdentificationResultRecord[];
  estimations: EstimationResultRecord[];
  decisions: DecisionSummary[];
  recommendations: RecommendationSummary[];
  experiments: ExperimentRecord[];
}

export function AccessGovernancePage({
  datasets,
  discoveryResults,
  identifications,
  estimations,
  decisions,
  recommendations,
  experiments,
}: AccessGovernancePageProps) {
  const [activeTab, setActiveTab] = useState<'visibility' | 'reviewers' | 'users' | 'audit'>('visibility');
  const [users, setUsers] = useState<UserSummary[]>([]);
  const [bindings, setBindings] = useState<VisibilityRecord[]>([]);
  const [auditLogs, setAuditLogs] = useState<AuditEventRecord[]>([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [statusMessage, setStatusMessage] = useState<string | null>(null);

  // Promote existing registered user to Reviewer form state
  const [promoteUserId, setPromoteUserId] = useState('');
  const [promoteDays, setPromoteDays] = useState(14);
  const [promoteNotes, setPromoteNotes] = useState('');
  const [promotingReviewer, setPromotingReviewer] = useState(false);

  const loadGovernanceData = useCallback(async () => {
    setLoading(true);
    setError(null);
    try {
      const [usersRes, visRes, auditRes] = await Promise.all([
        cifApi.listAdminUsers(),
        cifApi.listVisibilityBindings(),
        cifApi.listAuditLogs(100),
      ]);
      setUsers(usersRes);
      setBindings(visRes);
      setAuditLogs(auditRes);
    } catch (err) {
      setError(formatApiError(err, 'Unable to load access governance data. Admin authentication is required.'));
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    void loadGovernanceData();
  }, [loadGovernanceData]);

  const bindingMap = new Map<string, VisibilityRecord>();
  for (const b of bindings) {
    bindingMap.set(`${b.artifact_type}:${b.artifact_id}`, b);
  }

  const getBinding = (type: string, id: string): { visibility: ArtifactVisibility; allow_raw_preview: boolean } => {
    const rec = bindingMap.get(`${type}:${id}`);
    return {
      visibility: rec?.visibility ?? 'private',
      allow_raw_preview: rec?.allow_raw_preview ?? false,
    };
  };

  const handleUpdateVisibility = async (
    artifactType: string,
    artifactId: string,
    visibility: 'private' | 'reviewer_demo' | 'published_public',
    allowRawPreview = false
  ) => {
    setError(null);
    setStatusMessage(null);
    try {
      await cifApi.setArtifactVisibility(artifactType, artifactId, {
        visibility,
        allow_raw_preview: artifactType === 'dataset' ? allowRawPreview : false,
      });
      setStatusMessage(`Updated ${artifactType} '${artifactId}' to ${visibility}.`);
      await loadGovernanceData();
    } catch (err) {
      setError(formatApiError(err, 'Failed to update artifact visibility.'));
    }
  };

  const handlePromoteToReviewer = async (e: FormEvent) => {
    e.preventDefault();
    if (!promoteUserId) return;
    setPromotingReviewer(true);
    setError(null);
    setStatusMessage(null);
    try {
      const updated = await cifApi.updateAdminUser(promoteUserId, {
        role: 'reviewer',
        expires_in_days: promoteDays,
        notes: promoteNotes.trim() || undefined,
      });
      setStatusMessage(
        `Promoted '${updated.email || updated.username}' to Academic Reviewer (${promoteDays} days). Existing sessions were revoked so their next sign-in uses Reviewer permissions.`
      );
      setPromoteUserId('');
      setPromoteNotes('');
      await loadGovernanceData();
    } catch (err) {
      setError(formatApiError(err, 'Failed to promote user to Academic Reviewer.'));
    } finally {
      setPromotingReviewer(false);
    }
  };

  const handleQuickPromoteUser = async (u: UserSummary) => {
    setError(null);
    setStatusMessage(null);
    try {
      await cifApi.updateAdminUser(u.user_id, {
        role: 'reviewer',
        expires_in_days: 14,
      });
      setStatusMessage(
        `Promoted '${u.email || u.username}' to Academic Reviewer (14 days).`
      );
      await loadGovernanceData();
    } catch (err) {
      setError(formatApiError(err, 'Failed to promote user to Academic Reviewer.'));
    }
  };

  const handleDemoteReviewer = async (u: UserSummary) => {
    setError(null);
    setStatusMessage(null);
    try {
      await cifApi.updateAdminUser(u.user_id, {
        role: 'user',
        clear_expiration: true,
      });
      setStatusMessage(
        `Returned '${u.email || u.username}' to Registered User role and revoked prior Reviewer sessions.`
      );
      await loadGovernanceData();
    } catch (err) {
      setError(formatApiError(err, 'Failed to return Reviewer to Registered User role.'));
    }
  };

  const handleToggleUserActive = async (u: UserSummary) => {
    setError(null);
    try {
      await cifApi.updateAdminUser(u.user_id, {
        is_active: !u.is_active,
        revoke_sessions: u.is_active,
      });
      setStatusMessage(`${u.is_active ? 'Deactivated' : 'Reactivated'} account '${u.username}'.`);
      await loadGovernanceData();
    } catch (err) {
      setError(formatApiError(err, 'Failed to update user status.'));
    }
  };

  const handlePurgeSandbox = async (u: UserSummary) => {
    setError(null);
    try {
      const res = await cifApi.purgeReviewerSandbox(u.user_id);
      setStatusMessage(`Purged ${res.removed_artifacts} sandbox artifact(s) for '${u.username}'.`);
      await loadGovernanceData();
    } catch (err) {
      setError(formatApiError(err, 'Failed to purge reviewer sandbox.'));
    }
  };

  const handleUpdateUserQuota = async (u: UserSummary, quotaMb: number) => {
    setError(null);
    try {
      await cifApi.updateAdminUser(u.user_id, { storage_quota_mb: quotaMb });
      setStatusMessage(`Updated storage quota for '${u.username}' to ${quotaMb} MB.`);
      await loadGovernanceData();
    } catch (err) {
      setError(formatApiError(err, 'Failed to update storage quota.'));
    }
  };

  const registeredUsers = users.filter((u) => u.role === 'user');
  const reviewerAndAdminUsers = users.filter((u) => u.role !== 'user');

  const artifactRows: Array<{ type: string; id: string; label: string }> = [
    ...datasets.map((d) => ({ type: 'dataset', id: d.dataset_id, label: `${d.name} (${d.domain.domain_type})` })),
    ...discoveryResults.map((r) => ({
      type: 'causal_graph',
      id: r.graph_id || r.result_id,
      label: `Graph ${r.graph_id || r.result_id} · ${r.algorithm}`,
    })),
    ...identifications.map((r) => ({
      type: 'identification',
      id: r.identification_id,
      label: `${r.treatment} → ${r.outcome} (${r.is_identifiable ? 'identifiable' : 'refused'})`,
    })),
    ...estimations.map((r) => ({
      type: 'estimation',
      id: r.estimation_id,
      label: `${r.estimator} · ${r.treatment} → ${r.outcome}`,
    })),
    ...decisions.map((d) => ({
      type: 'decision',
      id: d.decision_id,
      label: d.name || d.decision_id,
    })),
    ...recommendations.map((r) => ({
      type: 'recommendation',
      id: r.recommendation_id,
      label: r.selected_option_name || r.recommendation_id,
    })),
    ...experiments.map((e) => ({
      type: 'experiment',
      id: e.experiment_id,
      label: e.name,
    })),
  ];

  return (
    <section className="cif-page">
      <div className="cif-page-header">
        <div>
          <span className="cif-eyebrow">Admin Governance · Three-Role Access Control</span>
          <h2>Access, Publishing &amp; Security Audit</h2>
          <p className="cif-muted">
            All datasets and historical scientific artifacts default strictly to <strong>private</strong>. Promote
            only vetted synthetic datasets or finalized results to <code>reviewer_demo</code> or{' '}
            <code>published_public</code>.
          </p>
        </div>
      </div>

      {error && (
        <div className="cif-alert cif-alert-error" role="alert">
          <ShieldAlert size={15} aria-hidden="true" /> {error}
        </div>
      )}
      {statusMessage && (
        <div className="cif-alert cif-alert-success" role="status">
          <ShieldCheck size={15} aria-hidden="true" /> {statusMessage}
        </div>
      )}

      <div className="cif-tabs" role="tablist">
        <button
          type="button"
          className={`cif-tab ${activeTab === 'visibility' ? 'active' : ''}`}
          onClick={() => setActiveTab('visibility')}
        >
          <Eye size={14} aria-hidden="true" /> Artifact Visibility ({artifactRows.length})
        </button>
        <button
          type="button"
          className={`cif-tab ${activeTab === 'reviewers' ? 'active' : ''}`}
          onClick={() => setActiveTab('reviewers')}
        >
          <UserPlus size={14} aria-hidden="true" /> Academic Reviewers ({reviewerAndAdminUsers.length})
        </button>
        <button
          type="button"
          className={`cif-tab ${activeTab === 'users' ? 'active' : ''}`}
          onClick={() => setActiveTab('users')}
        >
          <ShieldCheck size={14} aria-hidden="true" /> Registered Users ({registeredUsers.length})
        </button>
        <button
          type="button"
          className={`cif-tab ${activeTab === 'audit' ? 'active' : ''}`}
          onClick={() => setActiveTab('audit')}
        >
          <KeyRound size={14} aria-hidden="true" /> Security Audit Log ({auditLogs.length})
        </button>
      </div>

      {loading ? (
        <div className="cif-card">Loading governance records…</div>
      ) : activeTab === 'visibility' ? (
        <div className="cif-card">
          <h3>Artifact Publishing &amp; Visibility Controls</h3>
          <p className="cif-muted" style={{ marginBottom: 12 }}>
            Enabling <strong>Raw Preview</strong> on a dataset permits paginated row viewing (<code>/preview</code>)
            for authorized Reviewers or Public Viewers. Keep it disabled for any sensitive or non-synthetic dataset.
          </p>
          <div className="cif-table-wrap">
            <table className="cif-table">
              <thead>
                <tr>
                  <th>Type</th>
                  <th>Artifact ID</th>
                  <th>Label</th>
                  <th>Visibility</th>
                  <th>Raw Preview</th>
                </tr>
              </thead>
              <tbody>
                {artifactRows.map((row) => {
                  const cur = getBinding(row.type, row.id);
                  return (
                    <tr key={`${row.type}:${row.id}`}>
                      <td>
                        <code>{row.type}</code>
                      </td>
                      <td>
                        <code>{row.id}</code>
                      </td>
                      <td>{row.label}</td>
                      <td>
                        <select
                          aria-label={`Visibility for ${row.type} ${row.id}`}
                          value={cur.visibility === 'reviewer_sandbox' ? 'private' : cur.visibility}
                          onChange={(e) =>
                            void handleUpdateVisibility(
                              row.type,
                              row.id,
                              e.target.value as 'private' | 'reviewer_demo' | 'published_public',
                              cur.allow_raw_preview
                            )
                          }
                        >
                          <option value="private">private (Admin only)</option>
                          <option value="reviewer_demo">reviewer_demo (Admin + Reviewer)</option>
                          <option value="published_public">published_public (Public Showcase)</option>
                        </select>
                      </td>
                      <td>
                        {row.type === 'dataset' ? (
                          <label style={{ display: 'inline-flex', alignItems: 'center', gap: 6 }}>
                            <input
                              type="checkbox"
                              checked={cur.allow_raw_preview}
                              disabled={cur.visibility === 'private'}
                              onChange={(e) =>
                                void handleUpdateVisibility(
                                  row.type,
                                  row.id,
                                  (cur.visibility === 'reviewer_sandbox' ? 'private' : cur.visibility) as
                                    | 'private'
                                    | 'reviewer_demo'
                                    | 'published_public',
                                  e.target.checked
                                )
                              }
                            />
                            <span>{cur.allow_raw_preview ? 'Allowed' : 'Blocked'}</span>
                          </label>
                        ) : (
                          <span className="cif-muted">N/A</span>
                        )}
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        </div>
      ) : activeTab === 'reviewers' ? (
        <div className="cif-grid-2">
          <div className="cif-card">
            <h3>Promote Registered User to Academic Reviewer</h3>
            <p className="cif-muted" style={{ marginBottom: 12 }}>
              Academic Reviewers sign in with their standard email and password. Select an existing
              registered user to grant time-limited Reviewer permissions and an isolated demo sandbox.
            </p>
            <form onSubmit={handlePromoteToReviewer} className="cif-auth-form">
              <label className="cif-form-field">
                <span>Registered User Account</span>
                <select
                  aria-label="Select registered user to promote"
                  required
                  value={promoteUserId}
                  onChange={(e) => setPromoteUserId(e.target.value)}
                >
                  <option value="">Select a registered user…</option>
                  {registeredUsers
                    .filter((u) => u.is_active)
                    .map((u) => (
                      <option key={u.user_id} value={u.user_id}>
                        {u.full_name || u.username} ({u.email || u.username})
                      </option>
                    ))}
                </select>
              </label>
              <label className="cif-form-field">
                <span>Reviewer Access Duration (days)</span>
                <input
                  type="number"
                  min={1}
                  max={365}
                  value={promoteDays}
                  onChange={(e) => setPromoteDays(Number(e.target.value) || 14)}
                />
              </label>
              <label className="cif-form-field">
                <span>Review Notes</span>
                <input
                  type="text"
                  value={promoteNotes}
                  onChange={(e) => setPromoteNotes(e.target.value)}
                  placeholder="Journal / thesis committee review"
                />
              </label>
              <button
                type="submit"
                className="cif-btn-primary"
                disabled={promotingReviewer || !promoteUserId}
              >
                {promotingReviewer ? 'Promoting…' : 'Promote to Academic Reviewer'}
              </button>
            </form>
          </div>

          <div className="cif-card">
            <h3>Admin &amp; Academic Reviewer Accounts</h3>
            <div className="cif-table-wrap">
              <table className="cif-table">
                <thead>
                  <tr>
                    <th>Account</th>
                    <th>Role</th>
                    <th>Status</th>
                    <th>Expires</th>
                    <th>Actions</th>
                  </tr>
                </thead>
                <tbody>
                  {reviewerAndAdminUsers.map((u) => (
                    <tr key={u.user_id}>
                      <td>{u.email || u.username}</td>
                      <td>
                        <code>{u.role}</code>
                      </td>
                      <td>{u.is_active ? 'Active' : 'Revoked'}</td>
                      <td>{u.expires_at ? new Date(u.expires_at).toLocaleDateString() : 'Never'}</td>
                      <td style={{ display: 'flex', gap: 6, flexWrap: 'wrap' }}>
                        {u.role === 'reviewer' && (
                          <>
                            <button
                              type="button"
                              className="cif-btn-secondary"
                              onClick={() => void handleDemoteReviewer(u)}
                            >
                              Return to User
                            </button>
                            <button
                              type="button"
                              className="cif-btn-secondary"
                              onClick={() => void handleToggleUserActive(u)}
                            >
                              {u.is_active ? 'Revoke' : 'Reactivate'}
                            </button>
                            <button
                              type="button"
                              className="cif-btn-secondary"
                              title="Purge reviewer sandbox artifacts"
                              onClick={() => void handlePurgeSandbox(u)}
                            >
                              <Trash2 size={13} aria-hidden="true" />
                            </button>
                          </>
                        )}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        </div>
      ) : activeTab === 'users' ? (
        <div className="cif-card">
          <h3>Registered User Workspaces ({registeredUsers.length})</h3>
          <p className="cif-muted" style={{ marginBottom: 12 }}>
            Registered users operate in physically isolated workspaces. Dates of birth are encrypted
            at rest and never displayed here. Admins can promote any active registered user to
            Academic Reviewer.
          </p>
          {registeredUsers.length === 0 ? (
            <p className="cif-muted">No registered users yet.</p>
          ) : (
            <div className="cif-table-wrap">
              <table className="cif-table">
                <thead>
                  <tr>
                    <th>Name</th>
                    <th>Email</th>
                    <th>Storage Used / Quota</th>
                    <th>Status</th>
                    <th>Actions</th>
                  </tr>
                </thead>
                <tbody>
                  {registeredUsers.map((u) => {
                    const usedMb = ((u.storage_used_bytes || 0) / (1024 * 1024)).toFixed(2);
                    const quotaMb = Math.max(
                      10,
                      Math.round((u.storage_quota_bytes || 100 * 1024 * 1024) / (1024 * 1024))
                    );
                    return (
                      <tr key={u.user_id}>
                        <td>{u.full_name || u.username}</td>
                        <td>{u.email || u.username}</td>
                        <td>
                          {usedMb} MB /{' '}
                          <select
                            aria-label={`Storage quota for ${u.username}`}
                            value={quotaMb}
                            onChange={(e) => void handleUpdateUserQuota(u, Number(e.target.value))}
                          >
                            <option value={50}>50 MB</option>
                            <option value={100}>100 MB</option>
                            <option value={250}>250 MB</option>
                            <option value={500}>500 MB</option>
                          </select>
                        </td>
                        <td>{u.is_active ? 'Active' : 'Suspended'}</td>
                        <td style={{ display: 'flex', gap: 6, flexWrap: 'wrap' }}>
                          {u.is_active && (
                            <button
                              type="button"
                              className="cif-btn-secondary"
                              onClick={() => void handleQuickPromoteUser(u)}
                            >
                              Promote to Reviewer
                            </button>
                          )}
                          <button
                            type="button"
                            className="cif-btn-secondary"
                            onClick={() => void handleToggleUserActive(u)}
                          >
                            {u.is_active ? 'Suspend' : 'Reactivate'}
                          </button>
                        </td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>
          )}
        </div>
      ) : (
        <div className="cif-card">
          <h3>Recent Security &amp; Governance Audit Events</h3>
          <div className="cif-table-wrap">
            <table className="cif-table">
              <thead>
                <tr>
                  <th>Time</th>
                  <th>Actor Role</th>
                  <th>Action</th>
                  <th>Resource</th>
                  <th>Outcome</th>
                  <th>HTTP</th>
                </tr>
              </thead>
              <tbody>
                {auditLogs.map((ev) => (
                  <tr key={ev.event_id}>
                    <td>{new Date(ev.timestamp).toLocaleString()}</td>
                    <td>
                      <code>{ev.actor_role}</code>
                    </td>
                    <td>
                      <code>{ev.action}</code>
                    </td>
                    <td>{ev.resource_id ? `${ev.resource_type}:${ev.resource_id}` : '—'}</td>
                    <td>{ev.outcome}</td>
                    <td>{ev.status_code ?? '—'}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      )}
    </section>
  );
}
