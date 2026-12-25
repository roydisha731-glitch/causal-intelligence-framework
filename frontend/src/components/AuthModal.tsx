import { type FormEvent, useEffect, useState } from 'react';
import { Lock, Mail, ShieldCheck, X } from 'lucide-react';
import { cifApi, formatApiError } from '../services/api';
import type { AuthMeResponse } from '../types/cif';

interface AuthModalProps {
  open: boolean;
  onClose: () => void;
  onAuthenticated: (auth: AuthMeResponse) => void;
  onOpenSignUp?: () => void;
  onOpenForgotPassword?: () => void;
}

export function AuthModal({
  open,
  onClose,
  onAuthenticated,
  onOpenSignUp,
  onOpenForgotPassword,
}: AuthModalProps) {
  const [identifier, setIdentifier] = useState('');
  const [password, setPassword] = useState('');
  const [submitting, setSubmitting] = useState(false);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    if (!open) return;
    const onKey = (e: KeyboardEvent) => {
      if (e.key === 'Escape') onClose();
    };
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, [open, onClose]);

  if (!open) return null;

  const handleSubmit = async (e: FormEvent) => {
    e.preventDefault();
    setError(null);
    setSubmitting(true);
    try {
      const trimmed = identifier.trim();
      const payload = trimmed.includes('@')
        ? { email: trimmed.toLowerCase(), password }
        : { username: trimmed, password };
      const res = await cifApi.login(payload);
      cifApi.setCsrfToken(res.csrf_token);
      setPassword('');
      onAuthenticated(res);
      onClose();
    } catch (err) {
      setError(formatApiError(err, 'Sign-in failed. Verify your email and password and try again.'));
    } finally {
      setSubmitting(false);
    }
  };

  return (
    <div
      className="cif-auth-backdrop"
      role="dialog"
      aria-modal="true"
      aria-labelledby="cif-auth-modal-title"
      onClick={(e) => {
        if (e.target === e.currentTarget) onClose();
      }}
    >
      <div className="cif-auth-modal">
        <div className="cif-auth-modal-header">
          <div className="cif-auth-modal-title-group">
            <ShieldCheck size={18} aria-hidden="true" />
            <div>
              <h2 id="cif-auth-modal-title">KARANBODH Sign In</h2>
              <p>CIF — Causal Intelligence Framework · Sign in with your email and password (Users, Academic Reviewers, and Admins)</p>
            </div>
          </div>
          <button
            type="button"
            className="cif-collapse-btn"
            onClick={onClose}
            aria-label="Close sign in dialog"
          >
            <X size={15} />
          </button>
        </div>

        <form onSubmit={handleSubmit} className="cif-auth-form">
          <label className="cif-form-field">
            <span>
              <Mail size={13} aria-hidden="true" /> Email Address
            </span>
            <input
              type="text"
              autoComplete="username"
              required
              value={identifier}
              onChange={(e) => setIdentifier(e.target.value)}
              placeholder="researcher@institution.edu"
            />
          </label>
          <label className="cif-form-field">
            <span>
              <Lock size={13} aria-hidden="true" /> Password
            </span>
            <input
              type="password"
              autoComplete="current-password"
              required
              value={password}
              onChange={(e) => setPassword(e.target.value)}
              placeholder="Enter password"
            />
          </label>

          {error && (
            <div className="cif-alert cif-alert-error" role="alert">
              {error}
            </div>
          )}

          <div className="cif-auth-actions">
            <button type="button" className="cif-btn-secondary" onClick={onClose}>
              Continue as Public Viewer
            </button>
            <button type="submit" className="cif-btn-primary" disabled={submitting}>
              {submitting ? 'Signing In…' : 'Sign In'}
            </button>
          </div>

          {(onOpenSignUp || onOpenForgotPassword) && (
            <div className="cif-auth-modal-links">
              {onOpenSignUp && (
                <div className="cif-auth-signup-callout">
                  <span>New to KARANBODH?</span>
                  <button
                    type="button"
                    className="cif-link-btn cif-link-btn-strong"
                    onClick={() => {
                      onClose();
                      onOpenSignUp();
                    }}
                  >
                    Create Account / Sign Up
                  </button>
                </div>
              )}
              {onOpenForgotPassword && (
                <button
                  type="button"
                  className="cif-link-btn"
                  onClick={() => {
                    onClose();
                    onOpenForgotPassword();
                  }}
                >
                  Forgot password?
                </button>
              )}
            </div>
          )}
        </form>
      </div>
    </div>
  );
}
