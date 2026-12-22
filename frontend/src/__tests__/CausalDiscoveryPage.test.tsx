import { render, screen, waitFor } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { afterEach, describe, expect, it, vi } from 'vitest';
import { CausalDiscoveryPage } from '../pages/CausalDiscoveryPage';
import type {
  DatasetMetadata,
  DiscoveryAlgorithmDescriptor,
  DiscoveryComparisonReport,
  DiscoveryResultRecord,
} from '../types/cif';

const mockDatasets: DatasetMetadata[] = [
  {
    dataset_id: 'ds-synth-collider',
    name: 'Synthetic Collider Fixture (Test Only)',
    version: '1.0.0',
    description: 'Controlled synthetic test fixture for software testing only.',
    domain: {
      domain_type: 'healthcare',
      adapter_id: 'cif.domain_adapters.healthcare',
      decision_stakes: 'critical',
    },
    source_uri: 'data/raw/synth_collider.csv',
    record_count: 400,
    features: [
      { name: 'x_cause', data_type: 'continuous', role: 'treatment', missing_rate: 0 },
      { name: 'y_cause', data_type: 'continuous', role: 'confounder', missing_rate: 0 },
      { name: 'z_collider', data_type: 'continuous', role: 'mediator', missing_rate: 0 },
      { name: 'w_effect', data_type: 'continuous', role: 'outcome', missing_rate: 0 },
    ],
    missing_data_policy: 'flag_and_preserve',
    provenance: { source_id: 'vitest-synthetic' },
  },
];

const mockAlgorithms: DiscoveryAlgorithmDescriptor[] = [
  {
    algorithm_id: 'pc',
    display_name: 'PC Algorithm (Constraint-Based)',
    paradigm: 'constraint_based',
    library_name: 'causal-learn',
    library_version: '0.1.4.8',
    method_details: 'Conditional independence testing (Fisher-Z / Chi-square / G-square) with skeleton discovery and v-structure orientation.',
    statistical_assumptions: [
      'Causal Sufficiency (no unmeasured confounders)',
      'Causal Markov Condition',
      'Faithfulness Condition',
    ],
    data_requirements: ['Numeric matrix without NaN/Inf'],
    supported_variable_types: ['continuous', 'ordinal'],
    known_limitations: [
      'Identifies only a Markov Equivalence Class (CPDAG), leaving some edges undirected.',
    ],
    reproducibility_notes: 'Deterministic given fixed variable ordering and alpha.',
    default_parameters: { alpha: 0.05, independence_test: 'fisherz' },
  },
  {
    algorithm_id: 'ges',
    display_name: 'GES Algorithm (Score-Based)',
    paradigm: 'score_based',
    library_name: 'causal-learn',
    library_version: '0.1.4.8',
    method_details: 'Greedy Equivalence Search maximizing penalized likelihood scores (BIC/BDeu).',
    statistical_assumptions: ['Causal Sufficiency', 'Causal Markov Condition'],
    data_requirements: ['Numeric matrix without NaN/Inf'],
    supported_variable_types: ['continuous', 'ordinal'],
    known_limitations: ['Score-based search outputs a candidate CPDAG only.'],
    reproducibility_notes: 'Deterministic given fixed data and score function.',
    default_parameters: { score_function: 'local_score_BIC' },
  },
];

const mockDomainKnowledge = {
  required_edges: [
    { source: 'x_cause', target: 'z_collider', rationale: 'Known clinical ordering' },
  ],
  forbidden_edges: [],
  temporal_tiers: [],
  variable_roles: {},
  known_domain_constraints: [],
  potential_confounders: [],
  suspected_latent_confounders: ['unmeasured_severity'],
  background_assumptions: ['Linearity approximately holds'],
};

const mockResultPC: DiscoveryResultRecord = {
  result_id: 'cd-pc-001',
  graph_id: 'cg-pc-001',
  dataset_id: 'ds-synth-collider',
  dataset_version: 'raw',
  schema_hash: 'a'.repeat(64),
  selected_variables: ['x_cause', 'y_cause', 'z_collider', 'w_effect'],
  algorithm: 'pc',
  algorithm_display_name: 'PC Algorithm (Constraint-Based)',
  library_versions: { 'causal-learn': '0.1.4.8', networkx: '3.7' },
  parameters: { alpha: 0.05, independence_test: 'fisherz' },
  random_seed: 42,
  preprocessing_note: 'No silent imputation performed.',
  config: {
    dataset_id: 'ds-synth-collider',
    dataset_version: 'raw',
    selected_variables: ['x_cause', 'y_cause', 'z_collider', 'w_effect'],
    algorithm: 'pc',
    alpha: 0.05,
    independence_test: 'fisherz',
    score_function: 'local_score_BIC',
    max_parents: null,
    missing_data_policy: 'fail_on_missing',
    random_seed: 42,
    domain_knowledge: mockDomainKnowledge,
    stability: { enabled: false, bootstrap_resamples: 10, sample_fraction: 0.8, random_seed: 42 },
    graph_name: 'Synthetic Test PC Graph',
    notes: 'Synthetic test fixture only.',
  },
  config_hash: 'b'.repeat(64),
  user_domain_knowledge: mockDomainKnowledge,
  candidate_graph: {
    graph_id: 'cg-pc-001',
    name: 'Synthetic Test PC Graph',
    dataset_id: 'ds-synth-collider',
    dataset_version: 'raw',
    domain_type: 'healthcare',
    structure_type: 'cpdag_partially_directed',
    epistemic_status: 'causal_hypothesized',
    is_validated_causal_model: false,
    nodes: [
      {
        node_id: 'x_cause',
        feature_name: 'x_cause',
        data_type: 'continuous',
        variable_role: 'treatment',
        source_dataset: 'ds-synth-collider',
        domain_type: 'healthcare',
        temporal_tier: 0,
        is_latent: false,
        domain_metadata: {},
      },
      {
        node_id: 'y_cause',
        feature_name: 'y_cause',
        data_type: 'continuous',
        variable_role: 'confounder',
        source_dataset: 'ds-synth-collider',
        domain_type: 'healthcare',
        temporal_tier: 0,
        is_latent: false,
        domain_metadata: {},
      },
      {
        node_id: 'z_collider',
        feature_name: 'z_collider',
        data_type: 'continuous',
        variable_role: 'mediator',
        source_dataset: 'ds-synth-collider',
        domain_type: 'healthcare',
        temporal_tier: 1,
        is_latent: false,
        domain_metadata: {},
      },
      {
        node_id: 'w_effect',
        feature_name: 'w_effect',
        data_type: 'continuous',
        variable_role: 'outcome',
        source_dataset: 'ds-synth-collider',
        domain_type: 'healthcare',
        temporal_tier: 2,
        is_latent: false,
        domain_metadata: {},
      },
    ],
    edges: [
      {
        edge_id: 'e1',
        source: 'x_cause',
        target: 'z_collider',
        edge_type: 'directed',
        origin: 'user_domain_knowledge',
        orientation_status: 'user_constrained',
        discovery_method: 'domain_knowledge_constraint',
        supporting_metadata: { rationale: 'Known clinical ordering' },
        stability_frequency: null,
      },
      {
        edge_id: 'e2',
        source: 'y_cause',
        target: 'z_collider',
        edge_type: 'directed',
        origin: 'algorithm_candidate',
        orientation_status: 'oriented_by_algorithm',
        discovery_method: 'pc:fisherz',
        supporting_metadata: {},
        stability_frequency: null,
      },
      {
        edge_id: 'e3',
        source: 'z_collider',
        target: 'w_effect',
        edge_type: 'undirected',
        origin: 'algorithm_candidate',
        orientation_status: 'undirected_equivalence',
        discovery_method: 'pc:fisherz',
        supporting_metadata: {},
        stability_frequency: null,
      },
    ],
    directed_edge_count: 2,
    undirected_edge_count: 1,
    partially_directed_edge_count: 0,
    unresolved_edge_count: 0,
    user_specified_edge_count: 1,
    algorithm_candidate_edge_count: 2,
  },
  graph_validation: {
    valid: true,
    structure_type: 'cpdag_partially_directed',
    is_dag: false,
    is_partially_directed: true,
    has_cycles: false,
    cycle_paths: [],
    invalid_node_references: [],
    duplicate_edges: [],
    self_loops: [],
    constraint_violations: [],
    errors: [],
    warnings: ['Contains 1 undirected equivalence edge(s) left intentionally unoriented.'],
  },
  assumptions: [
    {
      assumption_id: 'pc-sufficiency',
      name: 'Causal Sufficiency',
      description: 'No unmeasured common causes.',
      status: 'declared_untested',
      testable: false,
    },
  ],
  limitations: ['Observational discovery alone does not prove causality.'],
  validation_warnings: [],
  stability_results: null,
  stability_disclaimer: null,
  execution_duration_ms: 42.5,
  executed_at: '2026-12-18T17:00:00Z',
  epistemic_disclaimer:
    'Candidate causal graph only — NOT a validated causal model or proven SCM.',
};

const mockResultGES: DiscoveryResultRecord = {
  ...mockResultPC,
  result_id: 'cd-ges-002',
  graph_id: 'cg-ges-002',
  algorithm: 'ges',
  algorithm_display_name: 'GES Algorithm (Score-Based)',
  candidate_graph: {
    ...mockResultPC.candidate_graph,
    graph_id: 'cg-ges-002',
    name: 'Synthetic Test GES Graph',
  },
};

const mockComparison: DiscoveryComparisonReport = {
  result_ids: ['cd-pc-001', 'cd-ges-002'],
  algorithms_compared: { 'cd-pc-001': 'pc', 'cd-ges-002': 'ges' },
  shared_variables: ['x_cause', 'y_cause', 'z_collider', 'w_effect'],
  shared_skeleton_edges: ['x_cause -- z_collider', 'y_cause -- z_collider', 'z_collider -- w_effect'],
  shared_directed_edges: ['x_cause -> z_collider', 'y_cause -> z_collider'],
  unique_edges_by_result: { 'cd-pc-001': [], 'cd-ges-002': [] },
  orientation_disagreements: [],
  skeleton_jaccard_similarity: 1.0,
  directed_jaccard_similarity: 1.0,
  interpretation_note:
    'Agreement across discovery algorithms reflects structural consistency under shared assumptions, not proof of causal truth.',
};

describe('CausalDiscoveryPage', () => {
  afterEach(() => {
    vi.unstubAllGlobals();
  });

  it('displays algorithm assumptions, validates, and runs discovery with honest disclaimers', async () => {
    const user = userEvent.setup();
    const onCompleted = vi.fn(async () => {});

    const fetchMock = vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
      const url = String(input);
      if (url.includes('/processed')) {
        return new Response(JSON.stringify([]), {
          status: 200,
          headers: { 'Content-Type': 'application/json' },
        });
      }
      if (url.endsWith('/api/v1/causal-discovery/run') && init?.method === 'POST') {
        return new Response(JSON.stringify(mockResultPC), {
          status: 201,
          headers: { 'Content-Type': 'application/json' },
        });
      }
      return new Response(JSON.stringify({}), { status: 200 });
    });
    vi.stubGlobal('fetch', fetchMock);

    render(
      <CausalDiscoveryPage
        datasets={mockDatasets}
        algorithms={mockAlgorithms}
        results={[]}
        jobs={[]}
        onDiscoveryCompleted={onCompleted}
      />
    );

    expect(screen.getByText('Causal Knowledge & Discovery Workspace')).toBeInTheDocument();
    expect(screen.getByText(/Candidate Graph Only/i)).toBeInTheDocument();
    expect(screen.getByText(/Causal Sufficiency \(no unmeasured confounders\)/i)).toBeInTheDocument();

    await user.click(screen.getByRole('button', { name: /Run Causal Discovery/i }));

    await waitFor(() => {
      expect(onCompleted).toHaveBeenCalledTimes(1);
    });
    expect(screen.getByText(/Discovery completed: candidate graph cg-pc-001/i)).toBeInTheDocument();
  });

  it('renders React Flow candidate graph, validation report, and algorithm comparison honestly', async () => {
    const user = userEvent.setup();

    const fetchMock = vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
      const url = String(input);
      if (url.includes('/processed')) {
        return new Response(JSON.stringify([]), {
          status: 200,
          headers: { 'Content-Type': 'application/json' },
        });
      }
      if (url.endsWith('/api/v1/causal-discovery/compare') && init?.method === 'POST') {
        return new Response(JSON.stringify(mockComparison), {
          status: 200,
          headers: { 'Content-Type': 'application/json' },
        });
      }
      return new Response(JSON.stringify({}), { status: 200 });
    });
    vi.stubGlobal('fetch', fetchMock);

    render(
      <CausalDiscoveryPage
        datasets={mockDatasets}
        algorithms={mockAlgorithms}
        results={[mockResultPC, mockResultGES]}
        jobs={[]}
        onDiscoveryCompleted={vi.fn(async () => {})}
      />
    );

    // Switch to Candidate Graph & Validation tab
    await user.click(screen.getByRole('tab', { name: /Candidate Graph & Validation/i }));
    expect(screen.getByLabelText('Candidate Causal Graph Canvas')).toBeInTheDocument();
    expect(screen.getByText(/Solid Emerald: User Domain Edge/i)).toBeInTheDocument();
    expect(screen.getByText(/Dashed Amber: Undirected \(Equivalence\)/i)).toBeInTheDocument();
    expect(screen.getByText(/NOT a validated causal model/i)).toBeInTheDocument();

    // Switch to Algorithm Comparison tab
    await user.click(screen.getByRole('tab', { name: /Algorithm Comparison/i }));
    await user.click(screen.getByRole('button', { name: /cd-pc-001/i }));
    await user.click(screen.getByRole('button', { name: /cd-ges-002/i }));
    await user.click(screen.getByRole('button', { name: /Compare Selected Results/i }));

    await waitFor(() => {
      expect(screen.getByText(/Skeleton Jaccard Similarity/i)).toBeInTheDocument();
    });
    expect(
      screen.getByText(/Agreement across discovery algorithms reflects structural consistency/i)
    ).toBeInTheDocument();
  });

  it('handles domain-filtered datasets with non-numeric columns, surfaces invalid config errors inline, and never fails silently', async () => {
    const user = userEvent.setup();
    const multiDomainDataset: DatasetMetadata = {
      ...mockDatasets[0],
      dataset_id: 'ds-c633a099',
      name: 'cif_unified_multidomain_synthetic_1200',
      features: [
        { name: 'record_id', data_type: 'identifier', role: 'unassigned', missing_rate: 0 },
        { name: 'domain', data_type: 'categorical', role: 'unassigned', missing_rate: 0 },
        { name: 'intervention', data_type: 'binary', role: 'unassigned', missing_rate: 0 },
        { name: 'baseline_covariate_1', data_type: 'continuous', role: 'unassigned', missing_rate: 0 },
        { name: 'primary_outcome', data_type: 'continuous', role: 'unassigned', missing_rate: 0 },
        { name: 'source_type', data_type: 'categorical', role: 'unassigned', missing_rate: 0 },
      ],
    };

    const fetchMock = vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
      const url = String(input);
      if (url.includes('/processed')) {
        return new Response(JSON.stringify([]), {
          status: 200,
          headers: { 'Content-Type': 'application/json' },
        });
      }
      if (url.endsWith('/api/v1/causal-discovery/validate') && init?.method === 'POST') {
        const body = JSON.parse(String(init.body));
        const hasDomain = body.selected_variables.includes('domain');
        return new Response(
          JSON.stringify({
            valid: !hasDomain,
            dataset_id: 'ds-c633a099',
            dataset_version: 'raw',
            algorithm: 'pc',
            selected_variables: body.selected_variables,
            row_count: 1200,
            errors: hasDomain
              ? ["Variable 'domain' has non-numeric dtype 'str'. CIF does not silently encode categorical strings."]
              : [],
            warnings: [],
            missing_value_summary: {},
            constant_variables: [],
            unsupported_variables: hasDomain ? ['domain'] : [],
            constraint_conflicts: [],
            sample_size_warnings: [],
          }),
          { status: 200, headers: { 'Content-Type': 'application/json' } }
        );
      }
      if (url.endsWith('/api/v1/causal-discovery/run') && init?.method === 'POST') {
        return new Response(
          JSON.stringify({
            error_code: 'CAUSAL_DISCOVERY_VALIDATION_ERROR',
            message: "Causal discovery validation failed: Variable 'domain' has non-numeric dtype 'str'.",
            details: {
              valid: false,
              errors: ["Variable 'domain' has non-numeric dtype 'str'."],
              warnings: [],
            },
          }),
          { status: 400, headers: { 'Content-Type': 'application/json' } }
        );
      }
      return new Response(JSON.stringify({}), { status: 200 });
    });
    vi.stubGlobal('fetch', fetchMock);

    render(
      <CausalDiscoveryPage
        datasets={[multiDomainDataset]}
        algorithms={mockAlgorithms}
        results={[]}
        jobs={[]}
        onDiscoveryCompleted={vi.fn(async () => {})}
      />
    );

    // Non-numeric columns (record_id, domain, source_type) are NOT pre-selected; 3 numeric columns are selected
    expect(screen.getByText(/Variable Selection \(3 selected, min 2\)/i)).toBeInTheDocument();

    // Selecting fewer than 2 variables and clicking Run shows explicit error (never silent)
    await user.click(screen.getByRole('button', { name: /^Clear$/i }));
    await user.click(screen.getByRole('button', { name: /Run Causal Discovery/i }));
    expect(screen.getByRole('alert')).toHaveTextContent(/Select at least 2 variables/i);

    // Selecting all columns (including non-numeric 'domain') warns upfront and displays backend 400 error on Run
    await user.click(screen.getByRole('button', { name: /Select All/i }));
    expect(screen.getByText(/Selected non-numeric variable\(s\):/i)).toBeInTheDocument();
    await user.click(screen.getByRole('button', { name: /Validate Config & Constraints/i }));
    await waitFor(() => {
      expect(screen.getByText(/Discovery configuration validation failed:/i)).toBeInTheDocument();
    });
    await user.click(screen.getByRole('button', { name: /Run Causal Discovery/i }));
    await waitFor(() => {
      expect(screen.getByRole('alert')).toHaveTextContent(/CAUSAL_DISCOVERY_VALIDATION_ERROR/i);
    });
    expect(screen.queryByText(/Discovery completed/i)).not.toBeInTheDocument();

    // Invalid alpha (outside (0, 0.5)) is caught explicitly even with HTML5 noValidate
    await user.click(screen.getByRole('button', { name: /Select Numeric Only/i }));
    const alphaInput = screen.getByLabelText(/Significance Level \(alpha\)/i);
    await user.clear(alphaInput);
    await user.type(alphaInput, '0.8');
    await user.click(screen.getByRole('button', { name: /Run Causal Discovery/i }));
    expect(screen.getByRole('alert')).toHaveTextContent(/must be strictly between 0 and 0\.5/i);
  });

  it('shows loading state, handles backend network failure, resets loading in finally, and recovers on retry', async () => {
    const user = userEvent.setup();
    const onCompleted = vi.fn(async () => {});
    let attempt = 0;
    let rejectFirst!: (err: Error) => void;

    const fetchMock = vi.fn((input: RequestInfo | URL, init?: RequestInit) => {
      const url = String(input);
      if (url.includes('/processed')) {
        return Promise.resolve(
          new Response(JSON.stringify([]), {
            status: 200,
            headers: { 'Content-Type': 'application/json' },
          })
        );
      }
      if (url.endsWith('/api/v1/causal-discovery/run') && init?.method === 'POST') {
        attempt += 1;
        if (attempt === 1) {
          return new Promise<Response>((_resolve, reject) => {
            rejectFirst = reject;
          });
        }
        return Promise.resolve(
          new Response(JSON.stringify(mockResultPC), {
            status: 201,
            headers: { 'Content-Type': 'application/json' },
          })
        );
      }
      return Promise.resolve(new Response(JSON.stringify({}), { status: 200 }));
    });
    vi.stubGlobal('fetch', fetchMock);

    render(
      <CausalDiscoveryPage
        datasets={mockDatasets}
        algorithms={mockAlgorithms}
        results={[]}
        jobs={[]}
        onDiscoveryCompleted={onCompleted}
      />
    );

    const runBtn = screen.getByRole('button', { name: /Run Causal Discovery/i });
    await user.click(runBtn);

    // Loading state is active while request is in-flight
    await waitFor(() => {
      expect(screen.getByRole('button', { name: /Running Discovery\.\.\./i })).toBeDisabled();
    });

    // Simulate backend unreachable / network failure
    rejectFirst(new TypeError('Failed to fetch'));

    await waitFor(() => {
      expect(screen.getByRole('alert')).toHaveTextContent(/NETWORK_ERROR/i);
    });
    expect(screen.getByRole('alert')).toHaveTextContent(/Failed to fetch/i);
    expect(screen.queryByText(/Discovery completed/i)).not.toBeInTheDocument();

    // Button resets in finally and recovers on retry
    const retryBtn = screen.getByRole('button', { name: /Run Causal Discovery/i });
    expect(retryBtn).not.toBeDisabled();
    await user.click(retryBtn);

    await waitFor(() => {
      expect(screen.getByText(/Discovery completed: candidate graph cg-pc-001/i)).toBeInTheDocument();
    });
    expect(screen.queryByRole('alert')).not.toBeInTheDocument();
    expect(onCompleted).toHaveBeenCalledTimes(1);
  });
});
