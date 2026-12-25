import { type FormEvent, useEffect, useState } from 'react';
import { KeyRound, Lock, Mail, ShieldCheck } from 'lucide-react';
import { cifApi, formatApiError } from '../services/api';

interface ForgotPasswordPageProps {
  initialResetToken?: string;
  onPasswordResetComplete: () => void;
  onReturnToDashboard: () => void;
}

export function ForgotPasswordPage({
  initialResetToken = '',
  onPasswordResetComplete,
  onReturnToDashboard,
}: ForgotPasswordPageProps) {
  const [step, setStep] = useState<'request' | 'reset' | 'done'>(() =>
    initialResetToken.trim() ? 'reset' : 'request'
  );
  const [email, setEmail] = useState('');
  const [token, setToken] = useState(initialResetToken);
  const [newPassword, setNewPassword] = useState('');
  const [confirmPassword, setConfirmPassword] = useState('');
  const [submitting, setSubmitting] = useState(false);
  const [info, setInfo] = useState<string | null>(
    initialResetToken.trim()
      ? 'Your single-use password reset link is ready. Choose a strong new password below.'
      : null
  );
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    if (initialResetToken.trim()) {
      setToken(initialResetToken.trim());
      setStep('reset');
      setInfo('Your single-use password reset link is ready. Choose a strong new password below.');
      setError(null);
    }
  }, [initialResetToken]);

  const handleRequestLink = async (e: FormEvent) => {
    e.preventDefault();
    setError(null);
    setSubmitting(true);
    try {
      const res = await cifApi.forgotPassword({ email: email.trim().toLowerCase() });
      setInfo(res.message);
    } catch (err) {
      setInfo(null);
      setError(formatApiError(err, 'Unable to send password reset link right now.'));
    } finally {
      setSubmitting(false);
    }
  };

  const handleResetPassword = async (e: FormEvent) => {
    e.preventDefault();
    setError(null);
    if (newPassword !== confirmPassword) {
      setError('New password and confirmation do not match.');
      return;
    }
    setSubmitting(true);
    try {
      const res = await cifApi.resetPassword({
        token: token.trim(),
        new_password: newPassword,
        confirm_password: confirmPassword,
      });
      setNewPassword('');
      setConfirmPassword('');
      setToken('');
      setInfo(res.message);
      setStep('done');
    } catch (err) {
      setError(
        formatApiError(err, 'Unable to reset password. Verify the reset link and password strength.')
      );
    } finally {
      setSubmitting(false);
    }
  };

  return (
    <section className="cif-page cif-auth-page" aria-labelledby="cif-recovery-heading">
      <div className="cif-auth-card">
        <div className="cif-auth-card-head">
          <span className="cif-eyebrow">KARANBODH · Single-Use Password Reset</span>
          <h2 id="cif-recovery-heading">
            <KeyRound size={20} aria-hidden="true" /> Reset Your Password
          </h2>
          <p className="cif-muted">
            Password recovery sends an expiring, single-use reset link to your email address and
            automatically revokes all prior active sessions once completed.
          </p>
        </div>

        {info && (
          <div className="cif-alert cif-alert-success" role="status">
            {info}
          </div>
        )}

        {step === 'request' && (
          <form onSubmit={handleRequestLink} className="cif-auth-form">
            <label className="cif-form-field">
              <span>
                <Mail size={13} aria-hidden="true" /> Account Email Address
              </span>
              <input
                type="email"
                required
                autoComplete="email"
                value={email}
                onChange={(e) => setEmail(e.target.value)}
                placeholder="researcher@institution.edu"
              />
            </label>

            {error && (
              <div className="cif-alert cif-alert-error" role="alert">
                {error}
              </div>
            )}

            <button type="submit" className="cif-btn-primary" disabled={submitting}>
              {submitting ? 'Sending Reset Link…' : 'Send Password Reset Link'}
            </button>

            <div className="cif-auth-card-footer" style={{ marginTop: 6 }}>
              <button
                type="button"
                className="cif-link-btn"
                onClick={() => {
                  setError(null);
                  setStep('reset');
                }}
              >
                Have a reset token? Enter it here
              </button>
            </div>
          </form>
        )}

        {step === 'reset' && (
          <form onSubmit={handleResetPassword} className="cif-auth-form">
            {!initialResetToken.trim() && (
              <label className="cif-form-field">
                <span>Password Reset Token</span>
                <input
                  type="text"
                  required
                  minLength={16}
                  autoComplete="off"
                  value={token}
                  onChange={(e) => setToken(e.target.value)}
                  placeholder="Paste the token from your reset link"
                />
              </label>
            )}

            <label className="cif-form-field">
              <span>
                <Lock size={13} aria-hidden="true" /> New Password
              </span>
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
              <span>
                <Lock size={13} aria-hidden="true" /> Confirm New Password
              </span>
              <input
                type="password"
                required
                minLength={12}
                autoComplete="new-password"
                value={confirmPassword}
                onChange={(e) => setConfirmPassword(e.target.value)}
                placeholder="Repeat new password"
              />
            </label>

            {error && (
              <div className="cif-alert cif-alert-error" role="alert">
                {error}
              </div>
            )}

            <button
              type="submit"
              className="cif-btn-primary"
              disabled={submitting || token.trim().length < 16}
            >
              <ShieldCheck size={15} aria-hidden="true" />
              <span>{submitting ? 'Updating Password…' : 'Update Password & Revoke Sessions'}</span>
            </button>
          </form>
        )}

        {step === 'done' && (
          <div style={{ marginTop: 12 }}>
            <button type="button" className="cif-btn-primary" onClick={onPasswordResetComplete}>
              Return to Dashboard
            </button>
          </div>
        )}

        <div className="cif-auth-card-footer">
          <button type="button" className="cif-link-btn" onClick={onReturnToDashboard}>
            Return to Dashboard
          </button>
        </div>
      </div>
    </section>
  );
}
