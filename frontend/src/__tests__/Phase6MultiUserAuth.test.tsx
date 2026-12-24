import { fireEvent, render, screen, waitFor } from '@testing-library/react';
import { beforeEach, describe, expect, it, vi } from 'vitest';
import { AccountSecurityPage } from '../pages/AccountSecurityPage';
import { ForgotPasswordPage } from '../pages/ForgotPasswordPage';
import { PersonalResultsPage } from '../pages/PersonalResultsPage';
import { SignUpPage } from '../pages/SignUpPage';
import { CIFApiError, cifApi } from '../services/api';
import type { AuthMeResponse } from '../types/cif';

const USER_AUTH: AuthMeResponse = {
  authenticated: true,
  role: 'user',
  auth_mode: 'rbac',
  user_id: 'usr-abc1234567',
  username: 'alice@lab.org',
  full_name: 'Dr. Alice Researcher',
  email: 'alice@lab.org',
  email_verified: true,
  expires_at: '2026-12-30T00:00:00Z',
  csrf_token: 'csrf-test-token',
  capabilities: {
    can_upload_datasets: true,
    can_delete_own_artifacts: true,
    can_clone_public_samples: true,
    can_manage_configs: true,
    can_train_models: true,
    can_run_demos: true,
    can_run_full_analyses: true,
    can_publish_artifacts: false,
    can_manage_users: false,
    can_view_audit_logs: false,
    can_submit_monitoring_feedback: true,
    can_manage_own_account: true,
    is_sandboxed: false,
    has_private_workspace: true,
    workspace_scope: 'personal',
  },
  workspace_quota: {
    storage_used_bytes: 2 * 1024 * 1024,
    storage_quota_bytes: 100 * 1024 * 1024,
    max_upload_size_bytes: 15 * 1024 * 1024,
    datasets_count: 1,
    max_datasets: 10,
    models_count: 1,
    max_models: 10,
    compute_runs_last_hour: 3,
    compute_hourly_limit: 60,
  },
};

describe('Unified Registration, Password Reset Links, Account Security & Workspace UI', () => {
  beforeEach(() => {
    vi.restoreAllMocks();
  });

  it('registers immediately without OTP and establishes session on SignUpPage', async () => {
    const regSpy = vi.spyOn(cifApi, 'register').mockResolvedValue(USER_AUTH);
    const onRegistered = vi.fn();

    render(<SignUpPage onRegistered={onRegistered} onNavigateSignIn={vi.fn()} />);

    expect(screen.getByText(/Never used as a password/i)).toBeInTheDocument();
    expect(screen.queryByText(/Enter Existing OTP/i)).not.toBeInTheDocument();

    fireEvent.change(screen.getByLabelText(/Full Name/i), {
      target: { value: 'Dr. Alice Researcher' },
    });
    fireEvent.change(screen.getByLabelText(/Email Address/i), {
      target: { value: 'alice@lab.org' },
    });
    fireEvent.change(screen.getByLabelText(/Date of Birth/i), {
      target: { value: '1992-04-18' },
    });
    fireEvent.change(screen.getByPlaceholderText(/At least 12 characters/i), {
      target: { value: 'StrongCausal2026!' },
    });
    fireEvent.change(screen.getByPlaceholderText(/Repeat password/i), {
      target: { value: 'StrongCausal2026!' },
    });

    fireEvent.click(screen.getByRole('button', { name: /Create Account/i }));

    await waitFor(() => {
      expect(regSpy).toHaveBeenCalledWith({
        full_name: 'Dr. Alice Researcher',
        email: 'alice@lab.org',
        date_of_birth: '1992-04-18',
        password: 'StrongCausal2026!',
        confirm_password: 'StrongCausal2026!',
      });
      expect(onRegistered).toHaveBeenCalledWith(USER_AUTH);
    });
  });

  it('displays Sign In and Forgot Password actions on HTTP 409 duplicate registration', async () => {
    vi.spyOn(cifApi, 'register').mockRejectedValueOnce(
      new CIFApiError(
        409,
        {
          error_code: 'EMAIL_ALREADY_REGISTERED',
          message:
            'An account with this email address already exists. Sign in with your email and password or use Forgot Password to recover access.',
        },
        'Conflict'
      )
    );
    const onNavigateSignIn = vi.fn();
    const onNavigateForgotPassword = vi.fn();

    render(
      <SignUpPage
        onRegistered={vi.fn()}
        onNavigateSignIn={onNavigateSignIn}
        onNavigateForgotPassword={onNavigateForgotPassword}
      />
    );

    fireEvent.change(screen.getByLabelText(/Full Name/i), { target: { value: 'Existing User' } });
    fireEvent.change(screen.getByLabelText(/Email Address/i), { target: { value: 'alice@lab.org' } });
    fireEvent.change(screen.getByLabelText(/Date of Birth/i), { target: { value: '1991-03-15' } });
    fireEvent.change(screen.getByPlaceholderText(/At least 12 characters/i), {
      target: { value: 'StrongCausal2026!' },
    });
    fireEvent.change(screen.getByPlaceholderText(/Repeat password/i), {
      target: { value: 'StrongCausal2026!' },
    });
    fireEvent.click(screen.getByRole('button', { name: /Create Account/i }));

    await waitFor(() => {
      expect(screen.getByText(/An account with this email address already exists/i)).toBeInTheDocument();
    });
    fireEvent.click(screen.getByRole('button', { name: /Forgot Password\?/i }));
    expect(onNavigateForgotPassword).toHaveBeenCalledTimes(1);
  });

  it('requests a password reset link and redeems a single-use reset token on ForgotPasswordPage', async () => {
    const forgotSpy = vi.spyOn(cifApi, 'forgotPassword').mockResolvedValue({
      accepted: true,
      message: 'If an account exists for that email, a single-use password reset link has been sent.',
    });
    const resetSpy = vi.spyOn(cifApi, 'resetPassword').mockResolvedValue({
      reset: true,
      sessions_revoked: 2,
      message: 'Password updated successfully.',
    });

    const { unmount } = render(
      <ForgotPasswordPage onPasswordResetComplete={vi.fn()} onNavigateSignIn={vi.fn()} />
    );

    fireEvent.change(screen.getByLabelText(/Account Email Address/i), {
      target: { value: 'alice@lab.org' },
    });
    fireEvent.click(screen.getByRole('button', { name: /Send Password Reset Link/i }));

    await waitFor(() => {
      expect(forgotSpy).toHaveBeenCalledWith({ email: 'alice@lab.org' });
      expect(screen.getByText(/single-use password reset link/i)).toBeInTheDocument();
    });
    unmount();

    // Opening ForgotPasswordPage with an initialResetToken from email link goes directly to password entry
    render(
      <ForgotPasswordPage
        initialResetToken="reset_token_example_value_1234567890"
        onPasswordResetComplete={vi.fn()}
        onNavigateSignIn={vi.fn()}
      />
    );

    fireEvent.change(screen.getByLabelText(/^New Password$/i), {
      target: { value: 'RecoveredPass2026!' },
    });
    fireEvent.change(screen.getByLabelText(/Confirm New Password/i), {
      target: { value: 'RecoveredPass2026!' },
    });
    fireEvent.click(screen.getByRole('button', { name: /Update Password & Revoke Sessions/i }));

    await waitFor(() => {
      expect(resetSpy).toHaveBeenCalledWith({
        token: 'reset_token_example_value_1234567890',
        new_password: 'RecoveredPass2026!',
        confirm_password: 'RecoveredPass2026!',
      });
      expect(screen.getByText(/Password updated successfully/i)).toBeInTheDocument();
    });
  });

  it('displays quotas, active sessions, and guarded account deletion on AccountSecurityPage', async () => {
    vi.spyOn(cifApi, 'listSessions').mockResolvedValue([
      {
        session_id: 'sess-current',
        issued_at: '2026-12-22T10:00:00Z',
        expires_at: '2026-12-22T18:00:00Z',
        last_seen_at: '2026-12-22T10:05:00Z',
        device_label: 'Chrome on macOS',
        is_current: true,
      },
      {
        session_id: 'sess-other',
        issued_at: '2026-12-22T09:00:00Z',
        expires_at: '2026-12-22T17:00:00Z',
        last_seen_at: '2026-12-22T09:15:00Z',
        device_label: 'Safari on macOS',
        is_current: false,
      },
    ]);
    vi.spyOn(cifApi, 'getWorkspaceSummary').mockResolvedValue({
      user_id: USER_AUTH.user_id!,
      role: 'user',
      quota: USER_AUTH.workspace_quota!,
      counts: { datasets: 1, models: 1 },
    });

    render(
      <AccountSecurityPage
        auth={USER_AUTH}
        onAccountDeleted={vi.fn()}
        onLoggedOutAll={vi.fn()}
      />
    );

    await waitFor(() => {
      expect(screen.getByText(/Chrome on macOS/i)).toBeInTheDocument();
      expect(screen.getByText(/Safari on macOS/i)).toBeInTheDocument();
    });

    const deleteBtn = screen.getByRole('button', {
      name: /Permanently Delete My Account & Workspace/i,
    });
    expect(deleteBtn).toBeDisabled();
    fireEvent.change(screen.getByPlaceholderText('DELETE MY WORKSPACE'), {
      target: { value: 'DELETE MY WORKSPACE' },
    });
    expect(deleteBtn).not.toBeDisabled();
  });

  it('renders PersonalResultsPage and allows Registered User to delete their own dataset', async () => {
    const delSpy = vi.spyOn(cifApi, 'deleteUserDataset').mockResolvedValue({
      deleted: true,
      dataset_id: 'ds-user-1',
      removed_files: 2,
      storage_used_bytes: 0,
    });
    const refreshSpy = vi.fn().mockResolvedValue(undefined);

    render(
      <PersonalResultsPage
        auth={USER_AUTH}
        datasets={[
          {
            dataset_id: 'ds-user-1',
            name: 'My Clinical Study',
            description: '',
            domain: { domain_type: 'healthcare', adapter_version: '1.0', config: {} },
            features: [],
            missing_data_policy: 'flag_and_preserve',
            record_count: 50,
            feature_count: 4,
            source_uri: 'cif://datasets/ds-user-1',
            extra_attributes: {},
          } as never,
        ]}
        models={[]}
        discoveryResults={[]}
        identifications={[]}
        estimations={[]}
        decisions={[]}
        recommendations={[]}
        experiments={[]}
        onNavigate={vi.fn()}
        onRefreshAll={refreshSpy}
      />
    );

    fireEvent.click(screen.getByRole('button', { name: /Delete dataset ds-user-1/i }));

    await waitFor(() => {
      expect(delSpy).toHaveBeenCalledWith('ds-user-1');
      expect(refreshSpy).toHaveBeenCalled();
    });
  });
});
