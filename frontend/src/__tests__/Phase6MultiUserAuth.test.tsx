import { fireEvent, render, screen, waitFor, within } from '@testing-library/react';
import { beforeEach, describe, expect, it, vi } from 'vitest';
import { Layout } from '../components/Layout';
import { AccountSecurityPage } from '../pages/AccountSecurityPage';
import { ForgotPasswordPage } from '../pages/ForgotPasswordPage';
import { PersonalResultsPage } from '../pages/PersonalResultsPage';
import { SignUpPage } from '../pages/SignUpPage';
import { cifApi } from '../services/api';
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

describe('Public Navigation Isolation & Authenticated Workspace UI', () => {
  beforeEach(() => {
    vi.restoreAllMocks();
  });

  it('omits Account Access, Sign In, Create Account, and Password Recovery from Layout drawer for public visitors while preserving authenticated workspace controls', () => {
    const publicLayout = render(
      <Layout
        activePage="dashboard"
        onNavigate={vi.fn()}
        selectedDomain="healthcare"
        health={null}
        auth={{
          authenticated: false,
          role: 'public_viewer',
          auth_mode: 'rbac',
          public_registration_enabled: false,
          user_id: null,
          username: null,
          expires_at: null,
          csrf_token: null,
          capabilities: {
            ...USER_AUTH.capabilities,
            can_upload_datasets: false,
            can_manage_own_account: false,
            has_private_workspace: false,
            workspace_scope: 'public',
          },
        }}
      >
        <div>Body</div>
      </Layout>
    );

    fireEvent.click(screen.getByRole('button', { name: /Open navigation menu/i }));
    const nav = screen.getByRole('complementary', { name: /Primary Navigation/i });
    expect(within(nav).queryByText(/Account Access/i)).not.toBeInTheDocument();
    expect(within(nav).queryByRole('button', { name: /Create Account|Password Recovery/i })).not.toBeInTheDocument();
    expect(screen.queryByRole('button', { name: /Sign In|Sign Up/i })).not.toBeInTheDocument();
    publicLayout.unmount();

    // Authenticated existing session still sees Account and Sign Out controls cleanly
    const onLogout = vi.fn();
    render(
      <Layout
        activePage="dashboard"
        onNavigate={vi.fn()}
        selectedDomain="healthcare"
        health={null}
        auth={USER_AUTH}
        onLogout={onLogout}
      >
        <div>Authenticated Body</div>
      </Layout>
    );
    expect(screen.getByRole('button', { name: /Account and security settings/i })).toBeInTheDocument();
    fireEvent.click(screen.getByRole('button', { name: /Sign out/i }));
    expect(onLogout).toHaveBeenCalledTimes(1);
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

  it('preserves registration (SignUpPage) and password recovery (ForgotPasswordPage) cleanly without any public Sign In buttons, links, or login handler', async () => {
    expect('login' in cifApi).toBe(false);

    const onReturn = vi.fn();
    const onRegistered = vi.fn();
    const disabledView = render(
      <SignUpPage
        registrationEnabled={false}
        onRegistered={onRegistered}
        onReturnToDashboard={onReturn}
      />
    );
    expect(screen.getByText(/Public Registration Currently Disabled/i)).toBeInTheDocument();
    expect(screen.queryByRole('button', { name: /Sign In|Log In/i })).not.toBeInTheDocument();
    expect(screen.queryByText(/sign in/i)).not.toBeInTheDocument();
    fireEvent.click(screen.getByRole('button', { name: /Explore Workspaces/i }));
    expect(onReturn).toHaveBeenCalledTimes(1);
    disabledView.unmount();

    const enabledView = render(
      <SignUpPage
        registrationEnabled={true}
        onRegistered={onRegistered}
        onReturnToDashboard={onReturn}
      />
    );
    expect(screen.getByRole('heading', { name: /Create Your Private KARANBODH Workspace/i })).toBeInTheDocument();
    expect(screen.queryByRole('button', { name: /Sign In|Log In/i })).not.toBeInTheDocument();
    expect(screen.queryByText(/sign in/i)).not.toBeInTheDocument();
    enabledView.unmount();

    const forgotView = render(
      <ForgotPasswordPage
        onPasswordResetComplete={vi.fn()}
        onReturnToDashboard={onReturn}
      />
    );
    expect(screen.getByRole('heading', { name: /Reset Your Password/i })).toBeInTheDocument();
    expect(screen.queryByRole('button', { name: /Sign In|Log In/i })).not.toBeInTheDocument();
    expect(screen.queryByText(/sign in/i)).not.toBeInTheDocument();
    forgotView.unmount();
  });
});
