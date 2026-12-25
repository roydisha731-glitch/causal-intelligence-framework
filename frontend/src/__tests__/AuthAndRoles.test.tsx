import { fireEvent, render, screen, waitFor } from '@testing-library/react';
import { afterEach, describe, expect, it, vi } from 'vitest';
import { AuthModal } from '../components/AuthModal';
import { Layout } from '../components/Layout';
import { AccessGovernancePage } from '../pages/AccessGovernancePage';
import { DashboardPage } from '../pages/DashboardPage';
import { DatasetsPage } from '../pages/DatasetsPage';
import { ExperimentsPage } from '../pages/ExperimentsPage';
import { MonitoringPage } from '../pages/MonitoringPage';
import { PredictivePage } from '../pages/PredictivePage';
import { SignUpPage } from '../pages/SignUpPage';
import { SystemStatusPage } from '../pages/SystemStatusPage';
import { CIFApiClient } from '../services/api';
import type { AuthMeResponse, DatasetMetadata, RoleCapabilities } from '../types/cif';

const PUBLIC_CAPABILITIES: RoleCapabilities = {
  can_upload_datasets: false,
  can_delete_own_artifacts: false,
  can_clone_public_samples: false,
  can_manage_configs: false,
  can_train_models: false,
  can_run_demos: false,
  can_run_full_analyses: false,
  can_publish_artifacts: false,
  can_manage_users: false,
  can_view_audit_logs: false,
  can_submit_monitoring_feedback: false,
  can_manage_own_account: false,
  is_sandboxed: false,
  has_private_workspace: false,
  workspace_scope: 'public',
};

const SAMPLE_DATASET: DatasetMetadata = {
  dataset_id: 'ds-pub-01',
  name: 'Synthetic Public Cohort',
  version: '1.0.0',
  description: 'Synthetic demo dataset',
  domain: {
    domain_type: 'healthcare',
    adapter_id: 'cif.domain_adapters.healthcare',
    decision_stakes: 'moderate',
  },
  source_uri: 'cif://datasets/ds-pub-01',
  record_count: 100,
  features: [
    { name: 'x1', data_type: 'continuous', role: 'confounder', missing_rate: 0 },
    { name: 't', data_type: 'binary', role: 'treatment', missing_rate: 0 },
    { name: 'y', data_type: 'continuous', role: 'outcome', missing_rate: 0 },
  ],
  missing_data_policy: 'flag_and_preserve',
  provenance: { source_id: 'synthetic-demo' },
};

describe('Unified Authentication, CSRF, Admin Governance & Role-Aware UI', () => {
  afterEach(() => {
    vi.unstubAllGlobals();
  });

  it('sends credentials=include and attaches X-CIF-CSRF-Token on mutating requests', async () => {
    const fetchMock = vi.fn(async () =>
      new Response(JSON.stringify({ logged_out: true }), {
        status: 200,
        headers: { 'Content-Type': 'application/json' },
      })
    );
    vi.stubGlobal('fetch', fetchMock);

    const client = new CIFApiClient('http://127.0.0.1:8000');
    client.setCsrfToken('csrf-test-token-123');
    await client.logout();

    expect(fetchMock).toHaveBeenCalledWith(
      'http://127.0.0.1:8000/api/v1/auth/logout',
      expect.objectContaining({
        method: 'POST',
        credentials: 'include',
        headers: expect.objectContaining({
          'X-CIF-CSRF-Token': 'csrf-test-token-123',
        }),
      })
    );
  });

  it('uses one unified Email & Password form in AuthModal with no Reviewer Access Code tab', async () => {
    const fetchMock = vi.fn(async () =>
      new Response(
        JSON.stringify({
          authenticated: true,
          role: 'reviewer',
          auth_mode: 'rbac',
          user_id: 'rev-01',
          username: 'reviewer_a@university.edu',
          email: 'reviewer_a@university.edu',
          expires_at: '2027-01-01T00:00:00Z',
          csrf_token: 'csrf-rev-01',
          capabilities: { ...PUBLIC_CAPABILITIES, can_run_demos: true, is_sandboxed: true },
        }),
        { status: 200, headers: { 'Content-Type': 'application/json' } }
      )
    );
    vi.stubGlobal('fetch', fetchMock);

    const onAuthenticated = vi.fn();
    const onClose = vi.fn();
    const onOpenSignUp = vi.fn();
    const onOpenForgotPassword = vi.fn();
    render(
      <AuthModal
        open
        onClose={onClose}
        onAuthenticated={onAuthenticated}
        onOpenSignUp={onOpenSignUp}
        onOpenForgotPassword={onOpenForgotPassword}
      />
    );

    expect(screen.queryByRole('tab', { name: /Reviewer Access Code/i })).not.toBeInTheDocument();
    expect(screen.getByText(/New to KARANBODH\?/i)).toBeInTheDocument();
    expect(screen.getByRole('button', { name: /Create Account \/ Sign Up/i })).toBeInTheDocument();
    expect(screen.getByRole('button', { name: /Forgot password\?/i })).toBeInTheDocument();

    fireEvent.change(screen.getByLabelText(/Email Address/i), {
      target: { value: 'reviewer_a@university.edu' },
    });
    fireEvent.change(screen.getByLabelText(/Password/i), {
      target: { value: 'AcademicReviewPass2026!' },
    });
    fireEvent.click(screen.getByRole('button', { name: /^Sign In$/i }));

    await waitFor(() => expect(onAuthenticated).toHaveBeenCalledTimes(1));
    expect(onAuthenticated.mock.calls[0]?.[0]?.role).toBe('reviewer');
    expect(onClose).toHaveBeenCalledTimes(1);
  });

  it('renders Admin AccessGovernancePage, updates visibility, and promotes a registered user to Academic Reviewer', async () => {
    const fetchMock = vi.fn(async (url: RequestInfo | URL, init?: RequestInit) => {
      const target = String(url);
      if (target.includes('/api/v1/admin/users/usr-candidate') && init?.method === 'PATCH') {
        return new Response(
          JSON.stringify({
            user_id: 'usr-candidate',
            username: 'prof.smith@university.edu',
            full_name: 'Prof. Smith',
            email: 'prof.smith@university.edu',
            role: 'reviewer',
            is_active: true,
            expires_at: '2027-01-05T00:00:00Z',
            created_at: '2026-12-22T00:00:00Z',
            created_by: 'self-registration',
            last_login_at: null,
            has_access_code: false,
            notes: 'Committee review',
          }),
          { status: 200, headers: { 'Content-Type': 'application/json' } }
        );
      }
      if (target.includes('/api/v1/admin/users')) {
        return new Response(
          JSON.stringify([
            {
              user_id: 'usr-admin',
              username: 'admin',
              email: 'admin@cif.example.org',
              role: 'admin',
              is_active: true,
              expires_at: null,
              created_at: '2026-12-22T00:00:00Z',
              created_by: 'cli',
              last_login_at: null,
              has_access_code: false,
              notes: '',
            },
            {
              user_id: 'usr-candidate',
              username: 'prof.smith@university.edu',
              full_name: 'Prof. Smith',
              email: 'prof.smith@university.edu',
              role: 'user',
              is_active: true,
              expires_at: null,
              created_at: '2026-12-22T00:00:00Z',
              created_by: 'self-registration',
              last_login_at: null,
              has_access_code: false,
              notes: '',
            },
          ]),
          { status: 200, headers: { 'Content-Type': 'application/json' } }
        );
      }
      if (target.includes('/api/v1/admin/visibility/dataset/ds-pub-01') && init?.method === 'PUT') {
        return new Response(
          JSON.stringify({
            artifact_type: 'dataset',
            artifact_id: 'ds-pub-01',
            visibility: 'published_public',
            owner_id: null,
            allow_raw_preview: false,
            published_by: 'usr-admin',
            published_at: '2026-12-22T00:00:00Z',
            updated_at: '2026-12-22T00:00:00Z',
            notes: '',
          }),
          { status: 200, headers: { 'Content-Type': 'application/json' } }
        );
      }
      if (target.includes('/api/v1/admin/visibility')) {
        return new Response(JSON.stringify([]), { status: 200, headers: { 'Content-Type': 'application/json' } });
      }
      if (target.includes('/api/v1/admin/audit-logs')) {
        return new Response(
          JSON.stringify([
            {
              event_id: 'aud-1',
              timestamp: '2026-12-22T00:00:00Z',
              request_id: 'req-1',
              actor_id: 'usr-admin',
              actor_role: 'admin',
              action: 'auth.login',
              resource_type: null,
              resource_id: null,
              status_code: 200,
              client_ip: '127.0.0.1',
              outcome: 'allowed',
              details: {},
            },
          ]),
          { status: 200, headers: { 'Content-Type': 'application/json' } }
        );
      }
      return new Response(JSON.stringify([]), { status: 200, headers: { 'Content-Type': 'application/json' } });
    });
    vi.stubGlobal('fetch', fetchMock);

    render(
      <AccessGovernancePage
        datasets={[SAMPLE_DATASET]}
        discoveryResults={[]}
        identifications={[]}
        estimations={[]}
        decisions={[]}
        recommendations={[]}
        experiments={[]}
      />
    );

    await waitFor(() => expect(screen.getByText(/Artifact Publishing & Visibility Controls/i)).toBeInTheDocument());

    const select = screen.getByLabelText(/Visibility for dataset ds-pub-01/i);
    fireEvent.change(select, { target: { value: 'published_public' } });
    await waitFor(() =>
      expect(screen.getByText(/Updated dataset 'ds-pub-01' to published_public/i)).toBeInTheDocument()
    );

    // Switch to Academic Reviewers tab and promote existing registered user (no access code UI!)
    fireEvent.click(screen.getByRole('button', { name: /Academic Reviewers/i }));
    expect(screen.queryByText(/Generate Access Code/i)).not.toBeInTheDocument();
    fireEvent.change(screen.getByLabelText(/Select registered user to promote/i), {
      target: { value: 'usr-candidate' },
    });
    fireEvent.click(screen.getByRole('button', { name: /Promote to Academic Reviewer/i }));
    await waitFor(() =>
      expect(screen.getByText(/Promoted 'prof.smith@university.edu' to Academic Reviewer/i)).toBeInTheDocument()
    );

    // Switch to Audit Log tab
    fireEvent.click(screen.getByRole('button', { name: /Security Audit Log/i }));
    expect(screen.getByText('auth.login')).toBeInTheDocument();
  });

  it('hides or disables Admin-only mutation controls in Datasets, Predictive, Monitoring, and Experiments for Public Viewer', () => {
    const { unmount } = render(
      <DatasetsPage
        datasets={[SAMPLE_DATASET]}
        selectedDomain="healthcare"
        capabilities={PUBLIC_CAPABILITIES}
        onDatasetRegistered={vi.fn(async () => {})}
      />
    );
    expect(screen.getByText(/Dataset Ingestion Requires an Account/i)).toBeInTheDocument();
    unmount();

    const p = render(
      <PredictivePage
        datasets={[SAMPLE_DATASET]}
        algorithms={[]}
        models={[]}
        jobs={[]}
        capabilities={PUBLIC_CAPABILITIES}
        onModelTrained={vi.fn(async () => {})}
      />
    );
    expect(screen.getByText(/Model training requires Admin permissions/i)).toBeInTheDocument();
    p.unmount();

    const m = render(
      <MonitoringPage
        datasets={[SAMPLE_DATASET]}
        decisions={[]}
        recommendations={[]}
        feedbackList={[]}
        alerts={[]}
        events={[]}
        capabilities={PUBLIC_CAPABILITIES}
        onDataUpdated={vi.fn(async () => {})}
      />
    );
    expect(screen.getByRole('button', { name: /Feedback Submission \(Admin Only\)/i })).toBeDisabled();
    expect(screen.getByRole('button', { name: /Outcome Monitoring \(Admin Only\)/i })).toBeDisabled();
    m.unmount();

    const e = render(
      <ExperimentsPage
        experiments={[]}
        selectedDomain="healthcare"
        capabilities={PUBLIC_CAPABILITIES}
        onExperimentCreated={vi.fn(async () => {})}
      />
    );
    expect(screen.getByText(/Registering new experiment configurations requires/i)).toBeInTheDocument();
    e.unmount();
  });

  it('displays open Sign Up and Sign In CTAs on Layout and DashboardPage while preserving hero CIF logo', () => {
    const publicAuth: AuthMeResponse = {
      authenticated: false,
      role: 'public_viewer',
      auth_mode: 'rbac',
      user_id: null,
      username: null,
      expires_at: null,
      csrf_token: null,
      capabilities: PUBLIC_CAPABILITIES,
    };

    const layoutRes = render(
      <Layout
        activePage="data_intelligence"
        onNavigate={vi.fn()}
        selectedDomain="healthcare"
        health={null}
        auth={publicAuth}
        onOpenAuthModal={vi.fn()}
      >
        <div>Public Showcase Body</div>
      </Layout>
    );
    expect(screen.getAllByRole('button', { name: /Create account/i }).length).toBeGreaterThanOrEqual(2);
    expect(screen.getAllByRole('button', { name: /Sign In/i }).length).toBeGreaterThanOrEqual(1);
    layoutRes.unmount();

    const onNavigate = vi.fn();
    const dashRes = render(
      <DashboardPage
        auth={publicAuth}
        onOpenAuthModal={vi.fn()}
        health={null}
        domains={[]}
        datasets={[]}
        experiments={[]}
        models={[]}
        discoveryResults={[]}
        identificationResults={[]}
        estimationResults={[]}
        scms={[]}
        counterfactualRuns={[]}
        explanationHistory={[]}
        reliabilityHistory={[]}
        evidenceHistory={[]}
        decisionHistory={[]}
        abstentionHistory={[]}
        recommendationHistory={[]}
        feedbackList={[]}
        monitoringAlerts={[]}
        monitoringEvents={[]}
        selectedDomain="healthcare"
        onNavigate={onNavigate}
      />
    );
    expect(screen.getByRole('button', { name: /Create Free Workspace/i })).toBeInTheDocument();
    expect(screen.getByRole('button', { name: /Sign In/i })).toBeInTheDocument();
    expect(screen.getByText(/New to KARANBODH\?/i)).toBeInTheDocument();
    const createAccountCta = screen.getByRole('button', { name: /Create your account/i });
    expect(createAccountCta).toBeInTheDocument();
    fireEvent.click(createAccountCta);
    expect(onNavigate).toHaveBeenCalledWith('signup');
    expect(screen.getByTestId('hero-cif-logo')).toBeInTheDocument();
    dashRes.unmount();
  });

  it('hides Sign Up actions and shows read-only notice when public_registration_enabled is false, plus wake-up retry banner', () => {
    const demoDisabledAuth: AuthMeResponse = {
      authenticated: false,
      role: 'public_viewer',
      auth_mode: 'rbac',
      public_registration_enabled: false,
      user_id: null,
      username: null,
      expires_at: null,
      csrf_token: null,
      capabilities: PUBLIC_CAPABILITIES,
    };

    const onRetry = vi.fn();
    const wakeMsg =
      'The CIF analytical backend is currently waking up or temporarily unreachable. On cloud demonstration deployments this can take 30–50 seconds after inactivity—please wait a moment and click Retry Connection.';

    const layoutRes = render(
      <Layout
        activePage="data_intelligence"
        onNavigate={vi.fn()}
        selectedDomain="healthcare"
        health={null}
        auth={demoDisabledAuth}
        apiError={wakeMsg}
        onRetryConnection={onRetry}
        onOpenAuthModal={vi.fn()}
      >
        <div>Demo Body</div>
      </Layout>
    );
    expect(screen.queryByRole('button', { name: /Create account/i })).not.toBeInTheDocument();
    expect(screen.queryByRole('button', { name: /Sign Up/i })).not.toBeInTheDocument();
    expect(screen.getByText(/Public account registration is currently disabled/i)).toBeInTheDocument();
    expect(screen.queryByText(/uvicorn/i)).not.toBeInTheDocument();
    fireEvent.click(screen.getByRole('button', { name: /Retry Connection/i }));
    expect(onRetry).toHaveBeenCalledTimes(1);
    layoutRes.unmount();

    const dashRes = render(
      <DashboardPage
        auth={demoDisabledAuth}
        onOpenAuthModal={vi.fn()}
        health={null}
        domains={[]}
        datasets={[]}
        experiments={[]}
        models={[]}
        discoveryResults={[]}
        identificationResults={[]}
        estimationResults={[]}
        scms={[]}
        counterfactualRuns={[]}
        explanationHistory={[]}
        reliabilityHistory={[]}
        evidenceHistory={[]}
        decisionHistory={[]}
        abstentionHistory={[]}
        recommendationHistory={[]}
        feedbackList={[]}
        monitoringAlerts={[]}
        monitoringEvents={[]}
        selectedDomain="healthcare"
        onNavigate={vi.fn()}
      />
    );
    expect(screen.queryByRole('button', { name: /Create Free Workspace/i })).not.toBeInTheDocument();
    expect(screen.queryByRole('button', { name: /Create your account/i })).not.toBeInTheDocument();
    expect(screen.getByRole('button', { name: /Explore Workspaces/i })).toBeInTheDocument();
    expect(screen.getByTestId('hero-cif-logo')).toBeInTheDocument();
    dashRes.unmount();

    const modalRes = render(
      <AuthModal open onClose={vi.fn()} onAuthenticated={vi.fn()} onOpenSignUp={undefined} />
    );
    expect(screen.queryByRole('button', { name: /Create Account \/ Sign Up/i })).not.toBeInTheDocument();
    modalRes.unmount();

    const signupRes = render(
      <SignUpPage
        registrationEnabled={false}
        onRegistered={vi.fn()}
        onNavigateSignIn={vi.fn()}
      />
    );
    expect(screen.getByText(/Public Registration Currently Disabled/i)).toBeInTheDocument();
    expect(screen.queryByLabelText(/Date of Birth/i)).not.toBeInTheDocument();
    signupRes.unmount();

    const statusRetry = vi.fn().mockResolvedValue(undefined);
    const statusRes = render(
      <SystemStatusPage health={null} modules={[]} apiError={wakeMsg} onRefresh={statusRetry} />
    );
    expect(screen.queryByText(/uvicorn/i)).not.toBeInTheDocument();
    fireEvent.click(screen.getByRole('button', { name: /Retry Connection/i }));
    expect(statusRetry).toHaveBeenCalledTimes(1);
    statusRes.unmount();
  });
});
