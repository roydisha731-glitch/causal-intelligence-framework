import { type FormEvent, useCallback, useEffect, useState } from 'react';
import { HardDrive, KeyRound, LogOut, MonitorSmartphone, ShieldAlert, ShieldCheck, Trash2 } from 'lucide-react';
import { cifApi, formatApiError } from '../services/api';
import type { AuthMeResponse, SessionSummary, WorkspaceSummaryResponse } from '../types/cif';

interface AccountSecurityPageProps {
  auth: AuthMeResponse;
  onAccountDeleted: () => void;
  onLoggedOutAll: () => void;
}

function formatMb(bytes: number): string {
  return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
}

export function AccountSecurityPage({
  auth,
  onAccountDeleted,
  onLoggedOutAll,
}: AccountSecurityPageProps) {
  const [sessions, setSessions] = useState<SessionSummary[]>([]);
  const [workspace, setWorkspace] = useState<WorkspaceSummaryResponse | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [statusMessage, setStatusMessage] = useState<string | null>(null);

  // Change password form
  const [currentPassword, setCurrentPassword] = useState('');
  const [newPassword, setNewPassword] = useState('');
  const [confirmPassword, setConfirmPassword] = useState('');
  const [changingPwd, setChangingPwd] = useState(false);

  // Delete account form
  const [deletePassword, setDeletePassword] = useState('');
  const [confirmPhrase, setConfirmPhrase] = useState('');
  const [deletingAccount, setDeletingAccount] = useState(false);

  const loadData = useCallback(async () => {
    setLoading(true);
    setError(null);
    try {
      const [sessRes, wsRes] = await Promise.all([
        cifApi.listSessions(),
        cifApi.getWorkspaceSummary().catch(() => null),
      ]);
      setSessions(sessRes);
      setWorkspace(wsRes);
    } catch (err) {
      setError(formatApiError(err, 'Unable to load account security details.'));
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    void loadData();
  }, [loadData]);

  const handleChangePassword = async (e: FormEvent) => {
    e.preventDefault();
    setError(null);
    setStatusMessage(null);
    if (newPassword !== confirmPassword) {
      setError('New password and confirmation do not match.');
      return;
    }
    setChangingPwd(true);
    try {
      const res = await cifApi.changePassword({
        current_password: currentPassword,
        new_password: newPassword,
        confirm_password: confirmPassword,
      });
      setCurrentPassword('');
      setNewPassword('');
      setConfirmPassword('');
      setStatusMessage(
        `Password updated. ${res.other_sessions_revoked} other session(s) signed out.`
      );
      await loadData();
    } catch (err) {
      setError(formatApiError(err, 'Failed to change password.'));
    } finally {
      setChangingPwd(false);
    }
  };

  const handleRevokeSession = async (sessionId: string) => {
    setError(null);
    try {
      await cifApi.revokeSession(sessionId);
      setStatusMessage(`Revoked session ${sessionId}.`);
      await loadData();
    } catch (err) {
      setError(formatApiError(err, 'Failed to revoke session.'));
    }
  };

  const handleLogoutAll = async () => {
    setError(null);
    try {
      await cifApi.logoutAll();
      cifApi.setCsrfToken(null);
      onLoggedOutAll();
    } catch (err) {
      setError(formatApiError(err, 'Failed to sign out of all sessions.'));
    }
  };

  const handleDeleteAccount = async (e: FormEvent) => {
    e.preventDefault();
    setError(null);
    setDeletingAccount(true);
    try {
      await cifApi.deleteOwnAccount({
        current_password: deletePassword,
        confirm_phrase: confirmPhrase.trim(),
      });
      cifApi.setCsrfToken(null);
      onAccountDeleted();
    } catch (err) {
      setError(formatApiError(err, 'Account deletion failed. Verify your password and confirmation phrase.'));
    } finally {
      setDeletingAccount(false);
    }
  };

  const quota = workspace?.quota ?? auth.workspace_quota ?? null;
  const storagePct = quota
    ? Math.min(100, Math.round((quota.storage_used_bytes / Math.max(1, quota.storage_quota_bytes)) * 100))
    : 0;

  return (
    <section className="cif-page">
      <div className="cif-page-header">
        <div>
          <span className="cif-eyebrow">Account &amp; Workspace Security</span>
          <h2>{auth.full_name || auth.username || 'Account Settings'}</h2>
          <p className="cif-muted">
            Signed in as <strong>{auth.email || auth.username}</strong> · Role:{' '}
            <code>{auth.role}</code> · Workspace Scope:{' '}
            <code>{auth.capabilities.workspace_scope}</code>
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

      {quota && (
        <div className="cif-card" style={{ marginBottom: 18 }}>
          <h3 style={{ display: 'flex', alignItems: 'center', gap: 8 }}>
            <HardDrive size={17} aria-hidden="true" /> Private Workspace Quotas
          </h3>
          <div className="cif-quota-grid">
            <div className="cif-quota-tile">
              <div className="cif-quota-label">Storage Used</div>
              <div className="cif-quota-value">
                {formatMb(quota.storage_used_bytes)} / {formatMb(quota.storage_quota_bytes)}
              </div>
              <div className="cif-quota-bar">
                <span style={{ width: `${storagePct}%` }} />
              </div>
            </div>
            <div className="cif-quota-tile">
              <div className="cif-quota-label">Datasets</div>
              <div className="cif-quota-value">
                {quota.datasets_count} / {quota.max_datasets}
              </div>
              <small className="cif-muted">
                Max upload: {formatMb(quota.max_upload_size_bytes)} per file
              </small>
            </div>
            <div className="cif-quota-tile">
              <div className="cif-quota-label">Trained Models</div>
              <div className="cif-quota-value">
                {quota.models_count} / {quota.max_models}
              </div>
            </div>
            <div className="cif-quota-tile">
              <div className="cif-quota-label">Compute Runs (Last Hour)</div>
              <div className="cif-quota-value">
                {quota.compute_runs_last_hour} / {quota.compute_hourly_limit}
              </div>
            </div>
          </div>
        </div>
      )}

      <div className="cif-grid-2">
        <div className="cif-card">
          <h3 style={{ display: 'flex', alignItems: 'center', gap: 8 }}>
            <KeyRound size={17} aria-hidden="true" /> Change Password
          </h3>
          <form onSubmit={handleChangePassword} className="cif-auth-form">
            <label className="cif-form-field">
              <span>Current Password</span>
              <input
                type="password"
                required
                autoComplete="current-password"
                value={currentPassword}
                onChange={(e) => setCurrentPassword(e.target.value)}
              />
            </label>
            <label className="cif-form-field">
              <span>New Password</span>
              <input
                type="password"
                required
                minLength={12}
                autoComplete="new-password"
                value={newPassword}
                onChange={(e) => setNewPassword(e.target.value)}
                placeholder="12+ chars, letters and numbers"
              />
            </label>
            <label className="cif-form-field">
              <span>Confirm New Password</span>
              <input
                type="password"
                required
                minLength={12}
                autoComplete="new-password"
                value={confirmPassword}
                onChange={(e) => setConfirmPassword(e.target.value)}
              />
            </label>
            <button type="submit" className="cif-btn-primary" disabled={changingPwd}>
              {changingPwd ? 'Updating…' : 'Update Password'}
            </button>
          </form>
        </div>

        <div className="cif-card">
          <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: 12 }}>
            <h3 style={{ display: 'flex', alignItems: 'center', gap: 8, margin: 0 }}>
              <MonitorSmartphone size={17} aria-hidden="true" /> Active Sessions ({sessions.length})
            </h3>
            <button
              type="button"
              className="cif-btn-secondary"
              onClick={() => void handleLogoutAll()}
            >
              <LogOut size={13} aria-hidden="true" /> Sign Out All Devices
            </button>
          </div>
          {loading ? (
            <p className="cif-muted">Loading sessions…</p>
          ) : sessions.length === 0 ? (
            <p className="cif-muted">No active cookie sessions found.</p>
          ) : (
            <div className="cif-table-wrap">
              <table className="cif-table">
                <thead>
                  <tr>
                    <th>Device</th>
                    <th>Expires</th>
                    <th>Action</th>
                  </tr>
                </thead>
                <tbody>
                  {sessions.map((s) => (
                    <tr key={s.session_id}>
                      <td>
                        {s.device_label}
                        {s.is_current && (
                          <span className="cif-badge-inline" style={{ marginLeft: 6 }}>
                            Current
                          </span>
                        )}
                      </td>
                      <td>{new Date(s.expires_at).toLocaleString()}</td>
                      <td>
                        {!s.is_current && (
                          <button
                            type="button"
                            className="cif-btn-secondary"
                            onClick={() => void handleRevokeSession(s.session_id)}
                          >
                            Revoke
                          </button>
                        )}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
        </div>
      </div>

      {auth.role === 'user' && (
        <div className="cif-card cif-danger-card" style={{ marginTop: 18 }}>
          <h3 style={{ display: 'flex', alignItems: 'center', gap: 8 }}>
            <Trash2 size={17} aria-hidden="true" /> Permanently Delete Account &amp; Workspace
          </h3>
          <p className="cif-muted">
            This permanently purges your uploaded datasets, trained models, causal graphs,
            counterfactual runs, and saved results from your isolated CIF workspace, and signs out
            all sessions. This action cannot be undone.
          </p>
          <form onSubmit={handleDeleteAccount} className="cif-auth-form" style={{ maxWidth: 480 }}>
            <label className="cif-form-field">
              <span>Current Password</span>
              <input
                type="password"
                required
                value={deletePassword}
                onChange={(e) => setDeletePassword(e.target.value)}
              />
            </label>
            <label className="cif-form-field">
              <span>
                Type <code>DELETE MY WORKSPACE</code> to confirm
              </span>
              <input
                type="text"
                required
                value={confirmPhrase}
                onChange={(e) => setConfirmPhrase(e.target.value)}
                placeholder="DELETE MY WORKSPACE"
              />
            </label>
            <button
              type="submit"
              className="cif-btn-danger"
              disabled={deletingAccount || confirmPhrase.trim() !== 'DELETE MY WORKSPACE'}
            >
              {deletingAccount ? 'Purging Workspace…' : 'Permanently Delete My Account & Workspace'}
            </button>
          </form>
        </div>
      )}
    </section>
  );
}
