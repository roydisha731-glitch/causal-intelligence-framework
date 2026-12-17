import { render, screen, waitFor } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import App from '../App';
import type {
  BackendModuleDescriptor,
  DomainAdapterSummary,
  HealthResponse,
  PipelineStageDescriptor,
} from '../types/cif';

const mockHealth: HealthResponse = {
  status: 'ok',
  service: 'Causal Intelligence Framework API',
  version: '0.1.0-phase1',
  api_version: 'v1',
  environment: 'test',
  phase: 'Phase 1 - Research Foundation',
  timestamp: '2026-12-17T06:00:00Z',
  pipeline_stages_registered: 15,
  backend_modules_registered: 12,
  domains_registered: ['healthcare', 'education', 'finance', 'business'],
  algorithms_implemented_count: 0,
};

const mockStages: PipelineStageDescriptor[] = [
  {
    stage_number: 1,
    stage_id: 'multi_source_data_input',
    name: 'Multi-Source Data Input',
    backend_module: 'data_input',
    branch: 'input_preprocessing',
    status: 'interface_only',
    algorithmic_capabilities_implemented: false,
    description: 'Stage 1 description',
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
    backend_module: 'decision_engine',
    branch: 'decision_output',
    status: 'interface_only',
    algorithmic_capabilities_implemented: false,
    description: 'Insufficient evidence pathway',
    inputs: ['DecisionPathway == abstain_request_evidence'],
    outputs: ['DecisionRecommendation'],
    upstream_stages: [12],
    downstream_stages: [15],
    feedback_targets: [],
    planned_phase: 'Phase 4',
  },
  {
    stage_number: 15,
    stage_id: 'human_feedback_monitoring',
    name: 'Human Feedback and Monitoring',
    backend_module: 'monitoring',
    branch: 'feedback_monitoring',
    status: 'interface_only',
    algorithmic_capabilities_implemented: false,
    description: 'Feedback loop back to Stage 2',
    inputs: ['DecisionRecommendation'],
    outputs: ['Feedback Signals -> Stage 2'],
    upstream_stages: [13, 14],
    downstream_stages: [],
    feedback_targets: [2],
    planned_phase: 'Phase 5',
  },
];

const mockModules: BackendModuleDescriptor[] = [
  {
    module_id: 'causal_estimation',
    display_name: 'Causal Effect Estimation',
    stage_numbers: [7],
    implementation_status: 'interface_only',
    algorithmic_capabilities_implemented: false,
    planned_phase: 'Phase 3',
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
    implementation_status: 'scaffolded',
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
    implementation_status: 'scaffolded',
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
    return jsonResponse({ error_code: 'NOT_FOUND', message: 'Not found' }, 404);
  });
}

describe('CIF Research Workbench App', () => {
  beforeEach(() => {
    vi.stubGlobal('fetch', createMockFetch());
  });

  afterEach(() => {
    vi.unstubAllGlobals();
  });

  it('renders the main dashboard with live backend status and honest Phase 1 notices', async () => {
    render(<App />);

    expect(screen.getByText('Causal Intelligence Framework')).toBeInTheDocument();
    expect(screen.getByText('Research Workbench Dashboard')).toBeInTheDocument();

    await waitFor(() => {
      expect(screen.getAllByText('Backend Online').length).toBeGreaterThan(0);
    });

    expect(screen.getByText(/Phase 1 Scientific Integrity Notice/i)).toBeInTheDocument();
    expect(screen.getByText(/0 algorithms implemented/i)).toBeInTheDocument();
  });

  it('navigates across all seven CIF workbench pages cleanly', async () => {
    const user = userEvent.setup();
    render(<App />);

    await waitFor(() => {
      expect(screen.getAllByText('Backend Online').length).toBeGreaterThan(0);
    });

    await user.click(screen.getByRole('button', { name: 'Project Overview' }));
    expect(
      screen.getByText(/Beyond Predictive Analytics: A Causal Intelligence Framework/i)
    ).toBeInTheDocument();

    await user.click(screen.getByRole('button', { name: 'Dataset Management' }));
    expect(screen.getByText('Validate & Register Dataset Schema')).toBeInTheDocument();

    await user.click(screen.getByRole('button', { name: 'Domain Selection' }));
    expect(screen.getByText('Multi-Domain Adapter Selection')).toBeInTheDocument();
    expect(screen.getByText('Education & Learning Interventions')).toBeInTheDocument();

    await user.click(screen.getByRole('button', { name: 'Pipeline Architecture' }));
    expect(screen.getByText('15-Stage CIF Pipeline Architecture')).toBeInTheDocument();

    await user.click(screen.getByRole('button', { name: 'Experiment Management' }));
    expect(screen.getByText('Register Reproducible Experiment Configuration')).toBeInTheDocument();

    await user.click(screen.getByRole('button', { name: 'System Status' }));
    expect(screen.getByText('System Status & API Diagnostics')).toBeInTheDocument();
  });
});
