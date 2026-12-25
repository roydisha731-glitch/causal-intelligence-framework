import { type FormEvent, useState } from 'react';
import { Calendar, Lock, Mail, ShieldCheck, User, UserPlus } from 'lucide-react';
import { CIFApiError, cifApi, formatApiError } from '../services/api';
import type { AuthMeResponse } from '../types/cif';

interface SignUpPageProps {
  registrationEnabled?: boolean;
  onRegistered: (auth: AuthMeResponse) => void;
  onNavigateSignIn: () => void;
  onNavigateForgotPassword?: () => void;
}

export function SignUpPage({
  registrationEnabled = true,
  onRegistered,
  onNavigateSignIn,
  onNavigateForgotPassword,
}: SignUpPageProps) {
  const [fullName, setFullName] = useState('');
  const [email, setEmail] = useState('');
  const [dateOfBirth, setDateOfBirth] = useState('');
  const [password, setPassword] = useState('');
  const [confirmPassword, setConfirmPassword] = useState('');
  const [submitting, setSubmitting] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [successMessage, setSuccessMessage] = useState<string | null>(null);
  const [duplicateConflict, setDuplicateConflict] = useState(false);

  const hasMinLen = password.length >= 12;
  const hasUpper = /[A-Z]/.test(password);
  const hasLower = /[a-z]/.test(password);
  const hasDigit = /\d/.test(password);
  const passwordsMatch = password.length > 0 && password === confirmPassword;

  const handleSubmit = async (e: FormEvent) => {
    e.preventDefault();
    setError(null);
    setSuccessMessage(null);
    setDuplicateConflict(false);
    if (!passwordsMatch) {
      setError('Password and confirmation do not match.');
      return;
    }
    setSubmitting(true);
    const normalizedEmail = email.trim().toLowerCase();
    try {
      const auth = await cifApi.register({
        full_name: fullName.trim(),
        email: normalizedEmail,
        date_of_birth: dateOfBirth,
        password,
        confirm_password: confirmPassword,
      });
      cifApi.setCsrfToken(auth.csrf_token);
      setPassword('');
      setConfirmPassword('');
      setSuccessMessage(
        `Account created successfully! Welcome to KARANBODH, ${auth.full_name || fullName.trim()}. Your account is active immediately—you can use your workspace now or sign in anytime with your email and password.`
      );
      onRegistered(auth);
    } catch (err) {
      if (err instanceof CIFApiError && err.status === 409) {
        setDuplicateConflict(true);
        setError(err.message);
      } else {
        setError(formatApiError(err, 'Registration failed. Review your details and try again.'));
      }
    } finally {
      setSubmitting(false);
    }
  };

  if (!registrationEnabled) {
    return (
      <section className="cif-page cif-auth-page" aria-labelledby="cif-signup-disabled-heading">
        <div className="cif-auth-card">
          <div className="cif-auth-card-head">
            <span className="cif-eyebrow">KARANBODH · Public Demonstration Mode</span>
            <h2 id="cif-signup-disabled-heading">
              <ShieldCheck size={20} aria-hidden="true" /> Public Registration Currently Disabled
            </h2>
            <p className="cif-muted">
              New account creation is disabled on this public demonstration deployment to protect
              user privacy and avoid storing personal workspaces on ephemeral infrastructure. You
              can continue exploring the read-only Public Showcase or sign in with an authorized
              account.
            </p>
          </div>
          <div className="cif-auth-actions" style={{ marginTop: 12 }}>
            <button type="button" className="cif-btn-primary" onClick={onNavigateSignIn}>
              Sign In With Authorized Account
            </button>
          </div>
        </div>
      </section>
    );
  }

  return (
    <section className="cif-page cif-auth-page" aria-labelledby="cif-signup-heading">
      <div className="cif-auth-card">
        <div className="cif-auth-card-head">
          <span className="cif-eyebrow">KARANBODH · CIF — Causal Intelligence Framework</span>
          <h2 id="cif-signup-heading">
            <UserPlus size={20} aria-hidden="true" /> Create Your Private KARANBODH Workspace
          </h2>
          <p className="cif-muted">
            Register once with your email and password to immediately open your isolated CIF
            workspace for causal discovery, identification, estimation, counterfactuals,
            explainability, robustness, and decision workflows.
          </p>
        </div>

        <form onSubmit={handleSubmit} className="cif-auth-form">
          <label className="cif-form-field">
            <span>
              <User size={13} aria-hidden="true" /> Full Name
            </span>
            <input
              type="text"
              required
              minLength={2}
              maxLength={120}
              autoComplete="name"
              value={fullName}
              onChange={(e) => setFullName(e.target.value)}
              placeholder="Dr. Ada Lovelace"
            />
          </label>

          <label className="cif-form-field">
            <span>
              <Mail size={13} aria-hidden="true" /> Email Address
            </span>
            <input
              type="email"
              required
              autoComplete="email"
              value={email}
              onChange={(e) => {
                setEmail(e.target.value);
                if (duplicateConflict) setDuplicateConflict(false);
              }}
              placeholder="researcher@institution.edu"
            />
          </label>

          <label className="cif-form-field">
            <span>
              <Calendar size={13} aria-hidden="true" /> Date of Birth
            </span>
            <input
              type="date"
              required
              autoComplete="bday"
              value={dateOfBirth}
              onChange={(e) => setDateOfBirth(e.target.value)}
            />
            <small className="cif-field-hint">
              Encrypted at rest for age eligibility only. Never used as a password, recovery key,
              or authentication factor.
            </small>
          </label>

          <div className="cif-grid-2">
            <label className="cif-form-field">
              <span>
                <Lock size={13} aria-hidden="true" /> Password
              </span>
              <input
                type="password"
                required
                minLength={12}
                autoComplete="new-password"
                value={password}
                onChange={(e) => setPassword(e.target.value)}
                placeholder="At least 12 characters"
              />
            </label>

            <label className="cif-form-field">
              <span>
                <Lock size={13} aria-hidden="true" /> Confirm Password
              </span>
              <input
                type="password"
                required
                minLength={12}
                autoComplete="new-password"
                value={confirmPassword}
                onChange={(e) => setConfirmPassword(e.target.value)}
                placeholder="Repeat password"
              />
            </label>
          </div>

          <ul className="cif-password-rules" aria-label="Password strength requirements">
            <li className={hasMinLen ? 'met' : ''}>12+ characters</li>
            <li className={hasUpper ? 'met' : ''}>Uppercase letter</li>
            <li className={hasLower ? 'met' : ''}>Lowercase letter</li>
            <li className={hasDigit ? 'met' : ''}>Number</li>
            <li className={passwordsMatch ? 'met' : ''}>Passwords match</li>
          </ul>

          {successMessage && (
            <div className="cif-alert cif-alert-success" role="status">
              {successMessage}
            </div>
          )}

          {error && (
            <div className="cif-alert cif-alert-error" role="alert">
              <div>{error}</div>
              {duplicateConflict && (
                <div className="cif-auth-actions" style={{ marginTop: 10 }}>
                  <button type="button" className="cif-btn-secondary" onClick={onNavigateSignIn}>
                    Sign In
                  </button>
                  {onNavigateForgotPassword && (
                    <button type="button" className="cif-link-btn" onClick={onNavigateForgotPassword}>
                      Forgot Password?
                    </button>
                  )}
                </div>
              )}
            </div>
          )}

          <button type="submit" className="cif-btn-primary" disabled={submitting}>
            <ShieldCheck size={15} aria-hidden="true" />
            <span>{submitting ? 'Creating Account…' : 'Create Account'}</span>
          </button>
        </form>

        <div className="cif-auth-card-footer">
          <span>Already have an account?</span>
          <button type="button" className="cif-link-btn" onClick={onNavigateSignIn}>
            Sign In
          </button>
          {onNavigateForgotPassword && (
            <>
              <span aria-hidden="true">·</span>
              <button type="button" className="cif-link-btn" onClick={onNavigateForgotPassword}>
                Forgot password?
              </button>
            </>
          )}
        </div>
      </div>
    </section>
  );
}
