import { act, render, screen, waitFor, within } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import App, {
  WELCOME_REPLAY_EVENT,
  WELCOME_SESSION_KEY,
  shouldShowWelcomeInitially,
} from '../App';
import type {
  BackendModuleDescriptor,
  DomainAdapterSummary,
  HealthResponse,
  PipelineStageDescriptor,
} from '../types/cif';

const mockHealth: HealthResponse = {
  status: 'ok',
  service: 'Causal Intelligence Framework API',
  version: '0.1.0',
  api_version: 'v1',
  environment: 'test',
  phase: '6-Stage Operational Causal Intelligence Platform',
  timestamp: '2026-12-19T12:00:00Z',
  pipeline_stages_registered: 6,
  legacy_stages_mapped: 15,
  backend_modules_registered: 12,
  domains_registered: ['healthcare', 'education', 'finance', 'business'],
  algorithms_implemented_count: 75,
};

const mockStages: PipelineStageDescriptor[] = [
  {
    stage_number: 1,
    stage_id: 'multi_source_data_input',
    name: 'Multi-Source Data Input',
    backend_module: 'data_input',
    branch: 'input_preprocessing',
    status: 'implemented',
    algorithmic_capabilities_implemented: true,
    description: 'Ingests multi-source datasets with SHA-256 provenance.',
    inputs: ['External Data Sources'],
    outputs: ['DatasetMetadata'],
    upstream_stages: [],
    downstream_stages: [2],
    feedback_targets: [],
    planned_phase: 'Phase 2',
  },
  {
    stage_number: 13,
    stage_id: 'abstain_request_evidence',
    name: 'Abstain / Request More Evidence',
    backend_module: 'abstention',
    branch: 'decision_output',
    status: 'implemented',
    algorithmic_capabilities_implemented: true,
    description: 'Mandatory abstention safety gate.',
    inputs: ['DecisionResultRecord'],
    outputs: ['AbstentionResultRecord'],
    upstream_stages: [12],
    downstream_stages: [15],
    feedback_targets: [],
    planned_phase: 'Phase 10',
  },
  {
    stage_number: 15,
    stage_id: 'human_feedback_monitoring',
    name: 'Human Feedback and Monitoring',
    backend_module: 'monitoring',
    branch: 'feedback_monitoring',
    status: 'implemented',
    algorithmic_capabilities_implemented: true,
    description: 'Human review, drift monitoring, and reassessment trigger.',
    inputs: ['RecommendationResultRecord'],
    outputs: ['Stage2FeedbackSignal'],
    upstream_stages: [13, 14],
    downstream_stages: [],
    feedback_targets: [2],
    planned_phase: 'Phase 10',
  },
];

const mockModules: BackendModuleDescriptor[] = [
  {
    module_id: 'causal_estimation',
    display_name: 'Causal Effect Estimation',
    stage_numbers: [7],
    implementation_status: 'implemented',
    algorithmic_capabilities_implemented: true,
    planned_phase: 'Phase 5',
  },
];

const mockDomains: DomainAdapterSummary[] = [
  {
    domain_type: 'healthcare',
    adapter_id: 'cif.domain_adapters.healthcare',
    display_name: 'Healthcare & Clinical Decision Science',
    description: 'Clinical causal decision support.',
    decision_stakes: 'critical',
    regulatory_context: ['HIPAA'],
    domain_constraints: ['Human review required'],
    default_assumptions: [
      {
        assumption_id: 'hc-sutva',
        name: 'SUTVA',
        description: 'Well-defined clinical intervention.',
        status: 'declared_untested',
        testable: false,
      },
    ],
    prohibited_interventions: ['age', 'race'],
    implementation_status: 'implemented',
  },
  {
    domain_type: 'education',
    adapter_id: 'cif.domain_adapters.education',
    display_name: 'Education & Learning Interventions',
    description: 'Pedagogical causal analysis.',
    decision_stakes: 'high',
    regulatory_context: ['FERPA'],
    domain_constraints: ['Classroom clustering'],
    default_assumptions: [],
    prohibited_interventions: ['student_race'],
    implementation_status: 'implemented',
  },
];

function createMockFetch() {
  return vi.fn(async (input: RequestInfo | URL) => {
    const url = String(input);
    const jsonResponse = (body: unknown, status = 200) =>
      new Response(JSON.stringify(body), {
        status,
        headers: { 'Content-Type': 'application/json' },
      });

    if (url.endsWith('/api/v1/health')) return jsonResponse(mockHealth);
    if (url.endsWith('/api/v1/pipeline/stages')) return jsonResponse(mockStages);
    if (url.endsWith('/api/v1/pipeline/modules')) return jsonResponse(mockModules);
    if (url.endsWith('/api/v1/domains')) return jsonResponse(mockDomains);
    if (url.endsWith('/api/v1/datasets')) return jsonResponse([]);
    if (url.endsWith('/api/v1/experiments')) return jsonResponse([]);
    if (url.endsWith('/api/v1/contracts/schemas')) {
      return jsonResponse({ count: 6, contracts: [] });
    }
    return jsonResponse([], 200);
  });
}

describe('CIF Unified Platform App', () => {
  beforeEach(() => {
    window.sessionStorage.clear();
    vi.stubGlobal('fetch', createMockFetch());
  });

  afterEach(() => {
    window.history.replaceState({}, '', '/');
    vi.restoreAllMocks();
    vi.unstubAllGlobals();
  });

  it('shows the cinematic welcome pop-up on first entry, transitions cleanly via Skip, and renders the full-screen Observatory hero followed immediately and exclusively by the 8 capability workspaces in exact order', async () => {
    const user = userEvent.setup();
    render(<App />);

    // First-entry welcome pop-up appears with Skip button
    expect(screen.getByRole('dialog', { name: /Causal Intelligence Framework Welcome/i })).toBeInTheDocument();
    await user.click(screen.getByRole('button', { name: /Skip welcome animation/i }));

    expect(
      screen.queryByRole('dialog', { name: /Causal Intelligence Framework Welcome/i })
    ).not.toBeInTheDocument();

    await waitFor(() => {
      expect(screen.getAllByText('Backend Online').length).toBeGreaterThan(0);
    });

    // 1. Full-screen burgundy hero
    const welcome = screen.getByRole('region', { name: /Causal Intelligence Framework Welcome/i });
    expect(screen.getByRole('heading', { level: 2, name: 'KARANBODH' })).toBeInTheDocument();
    expect(within(welcome).getByText('CIF — Causal Intelligence Framework')).toBeInTheDocument();
    expect(
      screen.getByText(/Beyond prediction\. Towards understanding causes, interventions and reliable decisions\./i)
    ).toBeInTheDocument();
    expect(within(welcome).getByRole('button', { name: 'Upload a Dataset' })).toBeInTheDocument();

    // 2. Eight Workspaces immediately below the hero in exact required order
    const workspacesRegion = screen.getByRole('region', { name: /CIF Capability Workspaces/i });
    expect(welcome.nextElementSibling).toBe(workspacesRegion);

    const expectedWorkspaceOrder = [
      'Data Intelligence',
      'Predictive and Causal Intelligence',
      'Causal Discovery and Identification',
      'Effect Estimation and Counterfactual Analysis',
      'Explainability and Reliability',
      'Evidence and Robustness',
      'Decision Intelligence and Recommendations',
      'Monitoring and Human Feedback',
    ];
    const workspaceHeadings = within(workspacesRegion)
      .getAllByRole('heading', { level: 4 })
      .map((h) => h.textContent);
    expect(workspaceHeadings).toEqual(expectedWorkspaceOrder);

    // 3. No unrelated sections appear on the dashboard
    expect(screen.queryByText(/Getting Started/i)).not.toBeInTheDocument();
    expect(screen.queryByText(/Instrument Access/i)).not.toBeInTheDocument();
    expect(screen.queryByRole('region', { name: /My Work/i })).not.toBeInTheDocument();
    expect(screen.queryByRole('region', { name: /Recent Activity/i })).not.toBeInTheDocument();
    expect(screen.queryByRole('region', { name: /Saved Results/i })).not.toBeInTheDocument();
    expect(screen.queryByRole('region', { name: /Continue Working/i })).not.toBeInTheDocument();
    expect(screen.queryByRole('region', { name: /Next Steps/i })).not.toBeInTheDocument();
    expect(screen.queryByText(/EPISTEMIC PROTOCOL/i)).not.toBeInTheDocument();
    expect(screen.queryByText(/Core Intelligence Workspaces/i)).not.toBeInTheDocument();
    expect(screen.queryByText(/Live Intelligence Overview/i)).not.toBeInTheDocument();
  });

  it('displays real artifact counts on workspace cards without mock data and opens each workspace module directly on click', async () => {
    const fetchWithDataset = vi.fn(async (input: RequestInfo | URL) => {
      const url = String(input);
      const jsonResponse = (body: unknown, status = 200) =>
        new Response(JSON.stringify(body), {
          status,
          headers: { 'Content-Type': 'application/json' },
        });

      if (url.endsWith('/api/v1/health')) return jsonResponse(mockHealth);
      if (url.endsWith('/api/v1/pipeline/stages')) return jsonResponse(mockStages);
      if (url.endsWith('/api/v1/pipeline/modules')) return jsonResponse(mockModules);
      if (url.endsWith('/api/v1/domains')) return jsonResponse(mockDomains);
      if (url.endsWith('/api/v1/datasets')) {
        return jsonResponse([
          {
            dataset_id: 'ds-real-01',
            name: 'Clinical Cohort Alpha',
            version: '1.0.0',
            description: 'Synthetic cohort',
            domain: {
              domain_type: 'healthcare',
              adapter_id: 'cif.domain_adapters.healthcare',
              decision_stakes: 'critical',
            },
            source_uri: 'file://cohort.csv',
            record_count: 420,
            features: [],
            missing_data_policy: 'flag_and_preserve',
            provenance: { source_id: 'ds-real-01', created_at: '2026-12-19T12:00:00Z', software_version: '0.1.0' },
          },
        ]);
      }
      return jsonResponse([], 200);
    });
    vi.stubGlobal('fetch', fetchWithDataset);

    const user = userEvent.setup();
    render(<App initialSkipWelcome />);

    const workspacesRegion = screen.getByRole('region', { name: /CIF Capability Workspaces/i });
    await waitFor(() => {
      expect(within(workspacesRegion).getByText('1 dataset')).toBeInTheDocument();
    });

    // Clicking a workspace card opens its existing functional module
    await user.click(within(workspacesRegion).getByRole('button', { name: /Causal Discovery and Identification/i }));
    expect(await screen.findByText('Causal Knowledge & Discovery Workspace')).toBeInTheDocument();
  });

  it('supports compact slide-over navigation menu and navigates cleanly across all 8 capabilities and secondary governance views without replaying welcome', async () => {
    const user = userEvent.setup();
    render(<App initialSkipWelcome />);

    await waitFor(() => {
      expect(screen.getAllByText('Backend Online').length).toBeGreaterThan(0);
    });

    const openNavAndClick = async (label: string) => {
      const openBtn = screen.getByRole('button', { name: 'Open navigation menu' });
      await user.click(openBtn);
      const nav = screen.getByRole('complementary', { name: 'Primary Navigation' });
      await user.click(within(nav).getByRole('button', { name: label }));
    };

    // 1. Data Intelligence
    await openNavAndClick('Data Intelligence');
    expect(await screen.findByText('Upload Dataset (CSV / Excel / JSON)')).toBeInTheDocument();

    // 2. Predictive & Causal Intelligence
    await openNavAndClick('Predictive & Causal Intelligence');
    expect(await screen.findByRole('heading', { name: /Predictive & Causal Intelligence/i })).toBeInTheDocument();

    // 3. Causal Discovery & Identification (both integrated tabs)
    await openNavAndClick('Causal Discovery & Identification');
    expect(await screen.findByText('Causal Knowledge & Discovery Workspace')).toBeInTheDocument();
    await user.click(screen.getByRole('tab', { name: /Causal Identification/i }));
    expect(await screen.findByText('Causal Identification Workspace')).toBeInTheDocument();

    // 4. Effect Estimation & Counterfactuals (both integrated tabs)
    await openNavAndClick('Effect Estimation & Counterfactuals');
    expect(await screen.findByText('Causal Effect Estimation Workspace')).toBeInTheDocument();
    await user.click(screen.getByRole('tab', { name: /SCM, Interventions & Counterfactuals/i }));
    expect(await screen.findByText('Counterfactual & Intervention Workspace')).toBeInTheDocument();

    // 5. Explainability & Reliability (both integrated tabs)
    await openNavAndClick('Explainability & Reliability');
    expect(await screen.findByText('Explainability Engine')).toBeInTheDocument();
    await user.click(screen.getByRole('tab', { name: /Reliability, Calibration & Shift/i }));
    expect(await screen.findByText('Reliability & Uncertainty Evaluation')).toBeInTheDocument();

    // 6. Evidence & Robustness
    await openNavAndClick('Evidence & Robustness');
    expect(await screen.findByRole('heading', { name: 'Evidence & Robustness' })).toBeInTheDocument();

    // 7. Decision Intelligence & Recommendations (all 3 integrated tabs: Decision, Abstention, Recommendations)
    await openNavAndClick('Decision Intelligence & Recommendations');
    expect(await screen.findByText('Decision Intelligence & Option Evaluation')).toBeInTheDocument();
    await user.click(screen.getByRole('tab', { name: /Abstention & Evidence Gates/i }));
    expect(await screen.findByText('Abstention & Evidence Sufficiency Gates')).toBeInTheDocument();
    await user.click(screen.getByRole('tab', { name: /Explainable Recommendations/i }));
    expect(await screen.findByText('Explainable Decision Recommendations')).toBeInTheDocument();

    // 8. Monitoring & Human Feedback
    await openNavAndClick('Monitoring & Human Feedback');
    expect(await screen.findByRole('heading', { name: 'Monitoring & Human Feedback' })).toBeInTheDocument();

    // Secondary Research & Governance views (expandable drawer inside compact menu)
    await user.click(screen.getByRole('button', { name: 'Open navigation menu' }));
    const navDrawer = screen.getByRole('complementary', { name: 'Primary Navigation' });
    await user.click(within(navDrawer).getByRole('button', { name: /Research & Governance/i }));
    await user.click(within(navDrawer).getByRole('button', { name: 'Platform Overview' }));
    expect(
      await screen.findByText(/Beyond Predictive Analytics: A Causal Intelligence Framework/i)
    ).toBeInTheDocument();

    await openNavAndClick('Domain Governance');
    expect(await screen.findByText('Education & Learning Interventions')).toBeInTheDocument();

    await openNavAndClick('Experiment Provenance');
    expect(await screen.findByText('Register Reproducible Experiment Configuration')).toBeInTheDocument();

    await openNavAndClick('Technical Architecture');
    expect(await screen.findByText('6-Stage CIF Operational Pipeline Architecture')).toBeInTheDocument();

    await openNavAndClick('System Diagnostics');
    expect(await screen.findByRole('heading', { name: 'System Diagnostics' })).toBeInTheDocument();

    // Welcome splash never replays during navigation
    expect(
      screen.queryByRole('dialog', { name: /Causal Intelligence Framework Welcome/i })
    ).not.toBeInTheDocument();
  }, 18000);

  it('shows the welcome splash on full browser reload even when sessionStorage already recorded cif_welcome_seen', async () => {
    window.sessionStorage.setItem(WELCOME_SESSION_KEY, '1');
    vi.spyOn(window.performance, 'getEntriesByType').mockReturnValue([
      { type: 'reload' } as PerformanceNavigationTiming,
    ]);

    expect(shouldShowWelcomeInitially()).toBe(true);
    render(<App />);
    expect(screen.getByRole('dialog', { name: /Causal Intelligence Framework Welcome/i })).toBeInTheDocument();

    await waitFor(() => {
      expect(screen.getAllByText('Backend Online').length).toBeGreaterThan(0);
    });
  });

  it('supports URL query overrides (?welcome=1 and ?skipWelcome=1) and reliable replay via topbar button and programmatic hooks', async () => {
    const user = userEvent.setup();

    // ?welcome=1 overrides stale sessionStorage
    window.sessionStorage.setItem(WELCOME_SESSION_KEY, '1');
    window.history.replaceState({}, '', '/?welcome=1');
    expect(shouldShowWelcomeInitially()).toBe(true);

    // ?skipWelcome=1 skips even with empty sessionStorage
    window.sessionStorage.clear();
    window.history.replaceState({}, '', '/?skipWelcome=1');
    expect(shouldShowWelcomeInitially()).toBe(false);

    window.history.replaceState({}, '', '/');
    render(<App initialSkipWelcome />);

    expect(
      screen.queryByRole('dialog', { name: /Causal Intelligence Framework Welcome/i })
    ).not.toBeInTheDocument();

    // 1. Replay via topbar "Replay Intro" button
    await user.click(screen.getByRole('button', { name: /Replay welcome animation/i }));
    expect(screen.getByRole('dialog', { name: /Causal Intelligence Framework Welcome/i })).toBeInTheDocument();

    await user.click(screen.getByRole('button', { name: /Skip welcome animation/i }));
    expect(
      screen.queryByRole('dialog', { name: /Causal Intelligence Framework Welcome/i })
    ).not.toBeInTheDocument();

    // 2. Replay via programmatic window hook
    const win = window as Window & { __CIF_REPLAY_WELCOME__?: () => void };
    expect(typeof win.__CIF_REPLAY_WELCOME__).toBe('function');
    act(() => {
      win.__CIF_REPLAY_WELCOME__?.();
    });
    expect(screen.getByRole('dialog', { name: /Causal Intelligence Framework Welcome/i })).toBeInTheDocument();

    await user.click(screen.getByRole('button', { name: /Skip welcome animation/i }));
    expect(
      screen.queryByRole('dialog', { name: /Causal Intelligence Framework Welcome/i })
    ).not.toBeInTheDocument();

    // 3. Replay via custom window event
    act(() => {
      window.dispatchEvent(new Event(WELCOME_REPLAY_EVENT));
    });
    expect(screen.getByRole('dialog', { name: /Causal Intelligence Framework Welcome/i })).toBeInTheDocument();
  });

  it('maintains one single persistent animated CIF logo DOM instance continuously from splash through dashboard and module navigation', async () => {
    const user = userEvent.setup();
    render(<App />);

    // 1. During splash, the single persistent logo is in splash mode
    const splashLogoLayer = screen.getByTestId('persistent-cif-logo');
    const splashSvg = splashLogoLayer.querySelector('[data-cif-animated-logo="true"]');
    expect(splashLogoLayer).toHaveAttribute('data-logo-mode', 'splash');
    expect(splashSvg).not.toBeNull();

    // 2. Dismiss splash -> logo docks seamlessly without unmounting or recreating its SVG
    await user.click(screen.getByRole('button', { name: /Skip welcome animation/i }));
    await waitFor(() => {
      expect(screen.getAllByText('Backend Online').length).toBeGreaterThan(0);
    });

    const dockedLogoLayer = screen.getByTestId('persistent-cif-logo');
    expect(dockedLogoLayer).toBe(splashLogoLayer);
    expect(dockedLogoLayer).toHaveAttribute('data-logo-mode', 'docked');
    expect(dockedLogoLayer.querySelector('[data-cif-animated-logo="true"]')).toBe(splashSvg);

    // 3. Navigate across modules via compact menu -> the exact same logo DOM/SVG instance persists continuously
    await user.click(screen.getByRole('button', { name: 'Open navigation menu' }));
    const nav1 = screen.getByRole('complementary', { name: 'Primary Navigation' });
    await user.click(within(nav1).getByRole('button', { name: 'Data Intelligence' }));
    expect(screen.getByTestId('persistent-cif-logo')).toBe(splashLogoLayer);
    expect(screen.getByTestId('persistent-cif-logo').querySelector('[data-cif-animated-logo="true"]')).toBe(
      splashSvg
    );

    await user.click(screen.getByRole('button', { name: 'Open navigation menu' }));
    const nav2 = screen.getByRole('complementary', { name: 'Primary Navigation' });
    await user.click(within(nav2).getByRole('button', { name: 'Causal Discovery & Identification' }));
    expect(screen.getByTestId('persistent-cif-logo')).toBe(splashLogoLayer);
    expect(screen.getByTestId('persistent-cif-logo')).toHaveAttribute('data-logo-mode', 'docked');

    // 4. Replay intro -> exact same logo instance flies back to splash mode without remounting
    await user.click(screen.getByRole('button', { name: /Replay welcome animation/i }));
    expect(screen.getByTestId('persistent-cif-logo')).toBe(splashLogoLayer);
    expect(screen.getByTestId('persistent-cif-logo')).toHaveAttribute('data-logo-mode', 'splash');
    expect(screen.getByTestId('persistent-cif-logo').querySelector('[data-cif-animated-logo="true"]')).toBe(
      splashSvg
    );
  });

  it('renders the responsive animated CIF hero logo synced to the shared timeline and preserves it across resizes', async () => {
    render(<App initialSkipWelcome />);
    await waitFor(() => {
      expect(screen.getAllByText('Backend Online').length).toBeGreaterThan(0);
    });

    const heroLogoWrap = screen.getByTestId('hero-cif-logo');
    const heroSvg = heroLogoWrap.querySelector('[data-cif-animated-logo="true"]');
    expect(heroSvg).not.toBeNull();
    expect(heroSvg).toHaveAttribute('data-shared-timeline', 'true');
    expect(heroLogoWrap.querySelector('.cif-welcome-orbit-cw')).not.toBeNull();
    expect(heroLogoWrap.querySelector('.cif-welcome-orbit-ccw')).not.toBeNull();

    // Resizing viewport must not unmount or reset the hero animated logo SVG instance
    act(() => {
      window.dispatchEvent(new Event('resize'));
    });
    expect(screen.getByTestId('hero-cif-logo').querySelector('[data-cif-animated-logo="true"]')).toBe(
      heroSvg
    );
  });

  it('keeps Backend Online accurate and shows a non-sensitive auth-policy notice if /health succeeds but catalog endpoints return 401', async () => {
    const jsonResponse = (body: unknown, status = 200) =>
      new Response(JSON.stringify(body), {
        status,
        headers: { 'Content-Type': 'application/json' },
      });
    const authRestrictedFetch = vi.fn(async (input: RequestInfo | URL) => {
      const url = String(input);
      if (url.endsWith('/api/v1/auth/me')) {
        return jsonResponse(
          {
            authenticated: false,
            role: 'public_viewer',
            auth_mode: 'rbac',
            public_registration_enabled: false,
            user_id: null,
            username: null,
            expires_at: null,
            csrf_token: null,
            capabilities: { workspace_scope: 'public' },
          },
          200
        );
      }
      if (url.endsWith('/api/v1/health')) {
        return jsonResponse(
          {
            status: 'ok',
            service: 'Causal Intelligence Framework API',
            version: '0.1.0-phase1',
            api_version: 'v1',
            environment: 'production',
            phase: '6-Stage Operational Causal Intelligence Platform',
            timestamp: new Date().toISOString(),
            pipeline_stages_registered: 6,
            pipeline_stages_implemented_count: 6,
            legacy_stages_mapped: 15,
            backend_modules_registered: 12,
            domains_registered: ['healthcare'],
            algorithms_implemented_count: 76,
            implemented_algorithms_by_stage: {},
          },
          200
        );
      }
      return jsonResponse(
        {
          error_code: 'UNAUTHORIZED',
          message: 'Valid authentication credentials are required to access this CIF endpoint.',
        },
        401
      );
    });
    vi.stubGlobal('fetch', authRestrictedFetch);

    render(<App initialSkipWelcome />);

    await waitFor(() => {
      expect(screen.getAllByText('Backend Online').length).toBeGreaterThan(0);
    });
    expect(screen.getByText('Access Notice:')).toBeInTheDocument();
    expect(screen.queryByText('Backend Wake-Up Notice:')).not.toBeInTheDocument();
    expect(
      screen.getByText(/public read-only catalog access is currently restricted by server authentication policy/i)
    ).toBeInTheDocument();
    expect(screen.queryByText(/CIF_AUTH_ENABLED/i)).not.toBeInTheDocument();
  });

  it('classifies HTTP 404 as an API routing misconfiguration with Service Notice rather than a cold-start wake-up', async () => {
    vi.stubGlobal(
      'fetch',
      vi.fn(async () => new Response('Not Found', { status: 404, headers: { 'Content-Type': 'text/plain' } }))
    );

    render(<App initialSkipWelcome />);

    await waitFor(() => {
      expect(screen.getByText('Service Notice:')).toBeInTheDocument();
    });
    expect(screen.getByText(/HTTP 404.*routing or reverse-proxy misconfiguration/i)).toBeInTheDocument();
    expect(screen.queryByText('Backend Wake-Up Notice:')).not.toBeInTheDocument();
    expect(screen.getAllByText('Backend Offline').length).toBeGreaterThan(0);
  });

  it('classifies HTTP 500 as a backend service error with Service Notice rather than a cold-start wake-up', async () => {
    vi.stubGlobal(
      'fetch',
      vi.fn(
        async () =>
          new Response(JSON.stringify({ error_code: 'INTERNAL_ERROR', message: 'Internal failure' }), {
            status: 500,
            headers: { 'Content-Type': 'application/json' },
          })
      )
    );

    render(<App initialSkipWelcome />);

    await waitFor(() => {
      expect(screen.getByText('Service Notice:')).toBeInTheDocument();
    });
    expect(screen.getByText(/service error \(HTTP 500\)/i)).toBeInTheDocument();
    expect(screen.queryByText('Backend Wake-Up Notice:')).not.toBeInTheDocument();
    expect(screen.getAllByText('Backend Offline').length).toBeGreaterThan(0);
  });

  it('shows Backend Wake-Up Notice only for genuine unreachable/cold-start states (503 or network error)', async () => {
    vi.stubGlobal(
      'fetch',
      vi.fn(async () => new Response('Service Unavailable', { status: 503, headers: { 'Content-Type': 'text/plain' } }))
    );

    const first = render(<App initialSkipWelcome />);

    await waitFor(() => {
      expect(screen.getByText('Backend Wake-Up Notice:')).toBeInTheDocument();
    });
    expect(screen.getByText(/currently waking up or temporarily unreachable/i)).toBeInTheDocument();
    expect(screen.getAllByText('Backend Offline').length).toBeGreaterThan(0);
    first.unmount();

    vi.stubGlobal(
      'fetch',
      vi.fn(async () => {
        throw new TypeError('Failed to fetch');
      })
    );

    render(<App initialSkipWelcome />);

    await waitFor(() => {
      expect(screen.getByText('Backend Wake-Up Notice:')).toBeInTheDocument();
    });
    expect(screen.getByText(/currently waking up or temporarily unreachable/i)).toBeInTheDocument();
    expect(screen.getAllByText('Backend Offline').length).toBeGreaterThan(0);
  });

  it('displays KARANBODH as primary product name with CIF — Causal Intelligence Framework subheading and Decision Science Platform tagline while preserving the animated CIF logo', async () => {
    const user = userEvent.setup();
    render(<App />);

    // Splash screen displays KARANBODH as prominent heading, CIF technical subheading, and tagline
    const splashDialog = screen.getByRole('dialog', { name: /Causal Intelligence Framework Welcome/i });
    expect(within(splashDialog).getByRole('heading', { level: 1, name: 'KARANBODH' })).toBeInTheDocument();
    expect(within(splashDialog).getByText('CIF — Causal Intelligence Framework')).toBeInTheDocument();
    expect(within(splashDialog).getByText('Decision Science Platform')).toBeInTheDocument();

    await user.click(screen.getByRole('button', { name: /Skip welcome animation/i }));

    // Dashboard hero, header, nav drawer, and footer consistently show KARANBODH
    await waitFor(() => {
      expect(screen.getAllByText(/KARANBODH/).length).toBeGreaterThanOrEqual(5);
    });
    expect(screen.getByRole('heading', { level: 2, name: 'KARANBODH' })).toBeInTheDocument();
    expect(screen.getByRole('contentinfo', { name: /KARANBODH Platform Footer/i })).toHaveTextContent(
      /KARANBODH.*CIF — Causal Intelligence Framework.*Decision Science Platform/i
    );
    expect(screen.getByTestId('hero-cif-logo').querySelector('[data-cif-animated-logo="true"]')).not.toBeNull();
  });

  it('opens SignUpPage directly on /signup without welcome splash and shows Account Created banner after registration', async () => {
    window.history.replaceState({}, '', '/signup');
    const fetchWithAuth = vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
      const url = String(input);
      const jsonResponse = (body: unknown, status = 200) =>
        new Response(JSON.stringify(body), {
          status,
          headers: { 'Content-Type': 'application/json' },
        });

      if (url.endsWith('/api/v1/auth/me')) {
        return jsonResponse({
          authenticated: false,
          role: 'public_viewer',
          auth_mode: 'rbac',
          public_registration_enabled: true,
          user_id: null,
          username: null,
          expires_at: null,
          csrf_token: null,
          capabilities: {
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
          },
        });
      }
      if (url.endsWith('/api/v1/auth/register') && init?.method === 'POST') {
        return jsonResponse(
          {
            authenticated: true,
            role: 'user',
            auth_mode: 'rbac',
            public_registration_enabled: true,
            user_id: 'usr-new-01',
            username: 'new.researcher@lab.org',
            full_name: 'Dr. New Researcher',
            email: 'new.researcher@lab.org',
            email_verified: true,
            expires_at: '2026-12-30T00:00:00Z',
            csrf_token: 'csrf-new-01',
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
          },
          201
        );
      }
      if (url.endsWith('/api/v1/health')) return jsonResponse(mockHealth);
      if (url.endsWith('/api/v1/pipeline/stages')) return jsonResponse(mockStages);
      if (url.endsWith('/api/v1/pipeline/modules')) return jsonResponse(mockModules);
      if (url.endsWith('/api/v1/domains')) return jsonResponse(mockDomains);
      return jsonResponse([], 200);
    });
    vi.stubGlobal('fetch', fetchWithAuth);

    const user = userEvent.setup();
    render(<App />);

    // Welcome splash is skipped when navigating directly to /signup
    expect(
      screen.queryByRole('dialog', { name: /Causal Intelligence Framework Welcome/i })
    ).not.toBeInTheDocument();
    const signupRegion = await screen.findByRole('region', {
      name: /Create Your Private KARANBODH Workspace/i,
    });
    expect(signupRegion).toBeInTheDocument();

    await user.type(within(signupRegion).getByLabelText(/Full Name/i), 'Dr. New Researcher');
    await user.type(within(signupRegion).getByLabelText(/Email Address/i), 'new.researcher@lab.org');
    await user.type(within(signupRegion).getByLabelText(/Date of Birth/i), '1991-06-15');
    await user.type(within(signupRegion).getByPlaceholderText(/At least 12 characters/i), 'StrongCausal2026!');
    await user.type(within(signupRegion).getByPlaceholderText(/Repeat password/i), 'StrongCausal2026!');
    await user.click(within(signupRegion).getByRole('button', { name: /^Create Account$/i }));

    await waitFor(() => {
      expect(screen.getByText('Account Created:')).toBeInTheDocument();
    });
    expect(
      screen.getByText(/Welcome to KARANBODH, Dr\. New Researcher\. Your account is active immediately/i)
    ).toBeInTheDocument();
  });
});
