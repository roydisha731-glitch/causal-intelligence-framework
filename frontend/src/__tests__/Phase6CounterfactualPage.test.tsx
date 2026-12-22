import { render, screen, waitFor } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { afterEach, describe, expect, it, vi } from 'vitest';
import { CounterfactualPage } from '../pages/CounterfactualPage';
import type {
  CounterfactualResultRecord,
  CounterfactualRunSummary,
  DatasetMetadata,
  DiscoveryResultRecord,
  InterventionResultRecord,
  SCMMethodDescriptor,
  SCMModelRecord,
} from '../types/cif';

const mockDataset: DatasetMetadata = {
  dataset_id: 'ds-p6-scm',
  name: 'Synthetic Linear ANM Fixture (Test Only)',
  version: '1.0.0',
  description: 'Controlled synthetic SCM test fixture only.',
  domain: {
    domain_type: 'healthcare',
    adapter_id: 'cif.domain_adapters.healthcare',
    decision_stakes: 'critical',
  },
  source_uri: 'data/raw/p6_scm.csv',
  record_count: 500,
  features: [
    { name: 'Z', data_type: 'continuous', role: 'confounder', missing_rate: 0 },
    { name: 'T', data_type: 'continuous', role: 'treatment', missing_rate: 0 },
    { name: 'Y', data_type: 'continuous', role: 'outcome', missing_rate: 0 },
  ],
  missing_data_policy: 'flag_and_preserve',
  provenance: { source_id: 'vitest-synthetic' },
};

const mockDiscovery: DiscoveryResultRecord = {
  result_id: 'cd-p6-1',
  graph_id: 'cg-p6-dag',
  dataset_id: 'ds-p6-scm',
  dataset_version: 'raw',
  schema_hash: 'a'.repeat(64),
  selected_variables: ['Z', 'T', 'Y'],
  algorithm: 'pc',
  algorithm_display_name: 'PC',
  library_versions: {},
  parameters: {},
  random_seed: 42,
  preprocessing_note: 'None',
  config: {
    dataset_id: 'ds-p6-scm',
    dataset_version: 'raw',
    selected_variables: ['Z', 'T', 'Y'],
    algorithm: 'pc',
    alpha: 0.05,
    independence_test: 'fisherz',
    score_function: 'local_score_BIC',
    max_parents: null,
    missing_data_policy: 'fail_on_missing',
    random_seed: 42,
    domain_knowledge: {
      required_edges: [],
      forbidden_edges: [],
      temporal_tiers: [],
      variable_roles: {},
      known_domain_constraints: [],
      potential_confounders: [],
      suspected_latent_confounders: [],
      background_assumptions: [],
    },
    stability: { enabled: false, bootstrap_resamples: 10, sample_fraction: 0.85, random_seed: 42 },
    notes: '',
  },
  config_hash: 'b'.repeat(64),
  user_domain_knowledge: {
    required_edges: [],
    forbidden_edges: [],
    temporal_tiers: [],
    variable_roles: {},
    known_domain_constraints: [],
    potential_confounders: [],
    suspected_latent_confounders: [],
    background_assumptions: [],
  },
  candidate_graph: {
    graph_id: 'cg-p6-dag',
    name: 'Synthetic DAG',
    dataset_id: 'ds-p6-scm',
    dataset_version: 'raw',
    domain_type: 'healthcare',
    structure_type: 'dag',
    epistemic_status: 'causal_hypothesized',
    is_validated_causal_model: false,
    nodes: [],
    edges: [],
    directed_edge_count: 3,
    undirected_edge_count: 0,
    partially_directed_edge_count: 0,
    unresolved_edge_count: 0,
    user_specified_edge_count: 3,
    algorithm_candidate_edge_count: 0,
  },
  graph_validation: {
    valid: true,
    structure_type: 'dag',
    is_dag: true,
    is_partially_directed: false,
    has_cycles: false,
    cycle_paths: [],
    invalid_node_references: [],
    duplicate_edges: [],
    self_loops: [],
    constraint_violations: [],
    errors: [],
    warnings: [],
  },
  assumptions: [],
  limitations: [],
  validation_warnings: [],
  stability_results: null,
  stability_disclaimer: null,
  execution_duration_ms: 10,
  executed_at: '2026-12-18T19:00:00Z',
  epistemic_disclaimer: 'Candidate graph only.',
};

const mockMethods: SCMMethodDescriptor[] = [
  {
    method_id: 'linear_additive_noise',
    display_name: 'Linear Additive-Noise Structural Causal Model (Linear ANM)',
    equation_form: 'X_i = beta_0 + sum_{p in PA_i} beta_p * X_p + U_i',
    supported_variable_types: ['continuous numeric'],
    statistical_assumptions: ['Causal Sufficiency', 'Linearity and additive exogenous noise'],
    known_limitations: ['Cannot capture nonlinearities.'],
    supports_do_operator: true,
    supports_abduction: true,
    library_stack: ['statsmodels', 'numpy'],
  },
];

const mockScm: SCMModelRecord = {
  scm_id: 'scm-001',
  scm_name: 'Synthetic Linear ANM',
  dataset_id: 'ds-p6-scm',
  dataset_version: 'raw',
  schema_hash: 'a'.repeat(64),
  graph_id: 'cg-p6-dag',
  graph_name: 'Synthetic DAG',
  graph_structure_type: 'dag',
  graph_is_fully_directed: true,
  graph_independently_validated: false,
  identification_id: null,
  identification_compatible: null,
  method: 'linear_additive_noise',
  method_display_name: 'Linear ANM',
  topological_order: ['Z', 'T', 'Y'],
  equations: [
    {
      variable: 'Z',
      parents: [],
      equation_type: 'linear_additive_noise',
      intercept: 0.0,
      coefficients: {},
      residual_mean: 0.0,
      residual_std: 1.0,
      r_squared: null,
      sample_size: 500,
      observed_min: -3.0,
      observed_max: 3.0,
      observed_p05: -1.6,
      observed_p95: 1.6,
      is_binary_observed: false,
      condition_number: 1.0,
      formula_display: 'Z = 0.0000 + U_Z',
      assumptions: [],
    },
    {
      variable: 'T',
      parents: ['Z'],
      equation_type: 'linear_additive_noise',
      intercept: 1.0,
      coefficients: { Z: 0.8 },
      residual_mean: 0.0,
      residual_std: 0.5,
      r_squared: 0.72,
      sample_size: 500,
      observed_min: -2.0,
      observed_max: 4.0,
      observed_p05: -0.5,
      observed_p95: 2.5,
      is_binary_observed: false,
      condition_number: 1.2,
      formula_display: 'T = 1.0000 + 0.8000*Z + U_T',
      assumptions: [],
    },
    {
      variable: 'Y',
      parents: ['T', 'Z'],
      equation_type: 'linear_additive_noise',
      intercept: 2.0,
      coefficients: { T: 2.5, Z: 0.7 },
      residual_mean: 0.0,
      residual_std: 0.5,
      r_squared: 0.94,
      sample_size: 500,
      observed_min: -5.0,
      observed_max: 15.0,
      observed_p05: 0.0,
      observed_p95: 10.0,
      is_binary_observed: false,
      condition_number: 2.1,
      formula_display: 'Y = 2.0000 + 2.5000*T + 0.7000*Z + U_Y',
      assumptions: [],
    },
  ],
  diagnostics: {
    sample_size: 500,
    rows_dropped_for_missing: 0,
    equation_count: 3,
    mean_r_squared: 0.83,
    max_residual_std: 1.0,
    residual_summary: {},
    collinearity_warnings: [],
    model_fit_caveat: 'High R-squared measures statistical fit ONLY, not causal validity.',
  },
  study_design: 'observational',
  causal_sufficiency_assumed: true,
  unmeasured_confounding_possible: true,
  research_mode_unverified: true,
  assumptions: [],
  limitations: [],
  warnings: [],
  config: {
    dataset_id: 'ds-p6-scm',
    dataset_version: 'raw',
    graph_id: 'cg-p6-dag',
    method: 'linear_additive_noise',
    study_design: 'observational',
    graph_independently_validated: false,
    research_mode_acknowledged: true,
    missing_data_policy: 'fail_on_missing',
    bootstrap_replicates: 50,
    random_seed: 42,
    notes: '',
  },
  config_hash: 'c'.repeat(64),
  random_seed: 42,
  library_versions: { statsmodels: '0.15.0' },
  execution_duration_ms: 14,
  executed_at: '2026-12-18T19:05:00Z',
  epistemic_status: 'causal_hypothesized',
  epistemic_disclaimer: 'Research mode candidate SCM — assumption-dependent and unverified.',
  storage_path: 'experiments/runs/counterfactual/scm-001/result.json',
};

const mockIntResult: InterventionResultRecord = {
  run_id: 'cint-001',
  run_type: 'intervention',
  scm_id: 'scm-001',
  dataset_id: 'ds-p6-scm',
  dataset_version: 'raw',
  schema_hash: 'a'.repeat(64),
  graph_id: 'cg-p6-dag',
  graph_structure_type: 'dag',
  graph_independently_validated: false,
  identification_id: null,
  scenario_name: 'do(T=2)',
  interventions: { T: 2 },
  reference_interventions: null,
  target_outcome: 'Y',
  baseline_outcome_mean: 4.5,
  baseline_outcome_std: 2.1,
  intervened_outcome_mean: 7.0,
  intervened_outcome_std: 1.2,
  outcome_difference: 2.5,
  all_variable_means_baseline: { Z: 0, T: 1, Y: 4.5 },
  all_variable_means_intervened: { Z: 0, T: 2, Y: 7.0 },
  affected_descendants: ['Y'],
  status: 'completed_under_assumptions',
  uncertainty: {
    standard_error: 0.08,
    ci_lower: 2.34,
    ci_upper: 2.66,
    confidence_level: 0.95,
    uncertainty_method: 'hc3_parametric_monte_carlo_difference',
    uncertainty_available: true,
    statistical_uncertainty_note: 'Parametric HC3 SE.',
    model_uncertainty_note: 'Assumes linear ANM.',
    identification_uncertainty_note: 'Conditional on DAG.',
    data_limitations: [],
    narrow_ci_caveat: 'Narrow CI does NOT prove causality.',
  },
  diagnostics: {
    affected_descendants: ['Y'],
    unaffected_variables: ['Z'],
    support_checks: [],
    extrapolation_detected: false,
    extrapolation_warnings: [],
    n_samples_propagated: 500,
    sensitivity_note: 'Depends on linearity.',
  },
  study_design: 'observational',
  research_mode_unverified: true,
  assumptions: [],
  limitations: [],
  warnings: [],
  provenance: {},
  random_seed: 42,
  library_versions: {},
  execution_duration_ms: 15,
  executed_at: '2026-12-18T19:06:00Z',
  epistemic_status: 'causal_estimated_unverified',
  epistemic_disclaimer: 'Observational do-intervention — NOT experimentally proven.',
  storage_path: 'experiments/runs/counterfactual/cint-001/result.json',
};

const mockCfResult: CounterfactualResultRecord = {
  run_id: 'ccf-001',
  run_type: 'counterfactual',
  scm_id: 'scm-001',
  dataset_id: 'ds-p6-scm',
  dataset_version: 'raw',
  schema_hash: 'a'.repeat(64),
  graph_id: 'cg-p6-dag',
  graph_structure_type: 'dag',
  graph_independently_validated: false,
  identification_id: null,
  target_outcome: 'Y',
  factual_inputs: { Z: 1.0, T: 1.0, Y: 5.5 },
  factual_observed_outcome: 5.5,
  interventions: { T: 2.0 },
  abduction: {
    abduction_method: 'exact_additive_noise_inversion',
    exogenous_identifiable: true,
    inferred_exogenous_noise: { Z: 1.0, T: -0.8, Y: 0.3 },
    reconstructed_factual_values: { Z: 1.0, T: 1.0, Y: 5.5 },
    max_factual_reconstruction_error: 0.0,
    explanation: 'Exact additive-noise abduction.',
  },
  counterfactual_values: { Z: 1.0, T: 2.0, Y: 8.0 },
  counterfactual_outcome: 8.0,
  individual_difference: 2.5,
  affected_descendants: ['Y'],
  status: 'completed_under_assumptions',
  uncertainty: mockIntResult.uncertainty,
  diagnostics: mockIntResult.diagnostics,
  study_design: 'observational',
  research_mode_unverified: true,
  assumptions: [],
  limitations: [],
  warnings: [],
  provenance: {},
  random_seed: 42,
  library_versions: {},
  execution_duration_ms: 18,
  executed_at: '2026-12-18T19:07:00Z',
  epistemic_status: 'causal_estimated_unverified',
  epistemic_disclaimer: 'Individual counterfactual — assumption-dependent, never experimentally established.',
  storage_path: 'experiments/runs/counterfactual/ccf-001/result.json',
};

const mockRuns: CounterfactualRunSummary[] = [
  {
    run_id: 'cint-001',
    run_type: 'intervention',
    scm_id: 'scm-001',
    dataset_id: 'ds-p6-scm',
    graph_id: 'cg-p6-dag',
    target_outcome: 'Y',
    interventions: { T: 2 },
    status: 'completed_under_assumptions',
    effect_summary: 2.5,
    extrapolation_detected: false,
    executed_at: '2026-12-18T19:06:00Z',
  },
  {
    run_id: 'ccf-001',
    run_type: 'counterfactual',
    scm_id: 'scm-001',
    dataset_id: 'ds-p6-scm',
    graph_id: 'cg-p6-dag',
    target_outcome: 'Y',
    interventions: { T: 2 },
    status: 'completed_under_assumptions',
    effect_summary: 2.5,
    extrapolation_detected: false,
    executed_at: '2026-12-18T19:07:00Z',
  },
];

describe('Phase 6 CounterfactualPage Workspace', () => {
  afterEach(() => {
    vi.unstubAllGlobals();
  });

  it('fits an SCM, runs a do-intervention, runs an individual counterfactual, and shows refusal errors', async () => {
    const user = userEvent.setup();
    const onUpdated = vi.fn(async () => {});

    vi.stubGlobal(
      'fetch',
      vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
        const url = String(input);
        if (url.endsWith('/api/v1/counterfactual/scm/fit') && init?.method === 'POST') {
          return new Response(JSON.stringify(mockScm), {
            status: 201,
            headers: { 'Content-Type': 'application/json' },
          });
        }
        if (url.endsWith('/api/v1/counterfactual/interventions/run') && init?.method === 'POST') {
          return new Response(JSON.stringify(mockIntResult), {
            status: 201,
            headers: { 'Content-Type': 'application/json' },
          });
        }
        if (url.endsWith('/api/v1/counterfactual/counterfactuals/run') && init?.method === 'POST') {
          return new Response(JSON.stringify(mockCfResult), {
            status: 201,
            headers: { 'Content-Type': 'application/json' },
          });
        }
        return new Response(JSON.stringify({}), { status: 200 });
      })
    );

    render(
      <CounterfactualPage
        datasets={[mockDataset]}
        discoveryResults={[mockDiscovery]}
        identifications={[]}
        scmMethods={mockMethods}
        scms={[mockScm]}
        runs={mockRuns}
        onDataUpdated={onUpdated}
      />
    );

    // 1. SCM Fit & Equations tab
    expect(screen.getByText('Counterfactual & Intervention Workspace')).toBeInTheDocument();
    expect(screen.getByText(/Y = 2.0000 \+ 2.5000\*T \+ 0.7000\*Z \+ U_Y/i)).toBeInTheDocument();
    await user.click(screen.getByRole('button', { name: /Fit Structural Causal Model/i }));
    await waitFor(() => expect(onUpdated).toHaveBeenCalledTimes(1));

    // 2. Interventions do(X=x) tab
    await user.click(screen.getByRole('tab', { name: /Interventions do\(X=x\)/i }));
    await user.click(screen.getByRole('button', { name: /Execute do-Intervention/i }));
    await waitFor(() => expect(screen.getByText('INTERVENTION (do-operator)')).toBeInTheDocument());
    expect(screen.getByText('7.0000')).toBeInTheDocument();

    // 3. Individual Counterfactual tab
    await user.click(screen.getByRole('tab', { name: /Individual Counterfactual/i }));
    await user.click(screen.getByRole('button', { name: /Compute Individual Counterfactual/i }));
    await waitFor(() => expect(screen.getByText('INDIVIDUAL COUNTERFACTUAL')).toBeInTheDocument());
    expect(screen.getByText('8.0000')).toBeInTheDocument();
    expect(screen.getByText(/exact_additive_noise_inversion/i)).toBeInTheDocument();

    // 4. History tab distinguishes intervention vs counterfactual runs
    await user.click(screen.getByRole('tab', { name: /Run History/i }));
    expect(screen.getByText('cint-001')).toBeInTheDocument();
    expect(screen.getByText('ccf-001')).toBeInTheDocument();
  });

  it('surfaces structured HTTP 422 refusal message cleanly when SCM is refused', async () => {
    const user = userEvent.setup();
    vi.stubGlobal(
      'fetch',
      vi.fn(async () =>
        new Response(
          JSON.stringify({
            error_code: 'COUNTERFACTUAL_EXECUTION_REFUSED',
            message: 'Candidate graph requires research_mode_acknowledged=True.',
          }),
          { status: 422, headers: { 'Content-Type': 'application/json' } }
        )
      )
    );

    render(
      <CounterfactualPage
        datasets={[mockDataset]}
        discoveryResults={[mockDiscovery]}
        identifications={[]}
        scmMethods={mockMethods}
        scms={[]}
        runs={[]}
        onDataUpdated={vi.fn(async () => {})}
      />
    );

    await user.click(screen.getByRole('button', { name: /Fit Structural Causal Model/i }));
    await waitFor(() => {
      expect(screen.getByText(/COUNTERFACTUAL_EXECUTION_REFUSED/i)).toBeInTheDocument();
    });
  });

  it('prevents cross-dataset graph pairing and distinguishes statistical fit from causal validity', () => {
    const otherDataset: DatasetMetadata = {
      ...mockDataset,
      dataset_id: 'ds-unmatched',
      name: 'Dataset Without Graph',
    };
    render(
      <CounterfactualPage
        datasets={[otherDataset]}
        discoveryResults={[mockDiscovery]}
        identifications={[]}
        scmMethods={mockMethods}
        scms={[mockScm]}
        runs={[]}
        onDataUpdated={vi.fn(async () => {})}
      />
    );

    expect(screen.getByText(/has no discovered candidate graph yet/i)).toBeInTheDocument();
    expect(screen.getByRole('button', { name: /Fit Structural Causal Model/i })).toBeDisabled();
    expect(screen.getByText(/Statistical Fit ≠ Causal Validity/i)).toBeInTheDocument();
    expect(screen.getByText(/Causal Validity: Unverified \(Research Mode\)/i)).toBeInTheDocument();
    expect(screen.getByLabelText(/Structural Equation Family/i)).toBeInTheDocument();
  });

  it('defaults away from isolated nodes, shows Intervention in history, and surfaces zero-effect warnings', async () => {
    const user = userEvent.setup();
    const scmWithIsolatedRoot: SCMModelRecord = {
      ...mockScm,
      topological_order: ['isolated_cov', 'Z', 'T', 'Y'],
      equations: [
        {
          variable: 'isolated_cov',
          parents: [],
          equation_type: 'linear_additive_noise',
          intercept: 1.5,
          coefficients: {},
          residual_mean: 0,
          residual_std: 1.0,
          r_squared: null,
          sample_size: 500,
          observed_min: 0,
          observed_max: 6,
          observed_p05: 0,
          observed_p95: 3,
          is_binary_observed: false,
          condition_number: 1,
          formula_display: 'isolated_cov = 1.5000 + U_isolated_cov',
          assumptions: [],
        },
        ...mockScm.equations,
      ],
    };

    const zeroWarningInt: InterventionResultRecord = {
      ...mockIntResult,
      run_id: 'cint-zero-1',
      interventions: { isolated_cov: 1.0 },
      target_outcome: 'Y',
      outcome_difference: 0.0,
      affected_descendants: [],
      warnings: [
        "Target outcome 'Y' is NOT a causal descendant of intervened variable(s) ['isolated_cov'] in the SCM DAG; structural effect of this intervention on 'Y' is 0.",
      ],
    };

    vi.stubGlobal(
      'fetch',
      vi.fn(async () =>
        new Response(JSON.stringify(zeroWarningInt), {
          status: 201,
          headers: { 'Content-Type': 'application/json' },
        })
      )
    );

    render(
      <CounterfactualPage
        datasets={[mockDataset]}
        discoveryResults={[mockDiscovery]}
        identifications={[]}
        scmMethods={mockMethods}
        scms={[scmWithIsolatedRoot]}
        runs={[
          {
            ...mockRuns[0],
            run_id: 'cint-zero-1',
            interventions: { isolated_cov: 1.0 },
            effect_summary: 0.0,
          },
        ]}
        onDataUpdated={vi.fn(async () => {})}
      />
    );

    // 1. Intervention tab defaults to connected parent 'Z' rather than isolated_cov
    await user.click(screen.getByRole('tab', { name: /Interventions do\(X=x\)/i }));
    expect((screen.getByLabelText(/Intervene On Variable/i) as HTMLSelectElement).value).toBe('Z');

    // Executing surfaces backend non-descendant zero-effect warning visibly
    await user.click(screen.getByRole('button', { name: /Execute do-Intervention/i }));
    await waitFor(() =>
      expect(screen.getByText(/NOT a causal descendant of intervened variable/i)).toBeInTheDocument()
    );

    // 2. Run History table explicitly displays the Intervention column do(isolated_cov=1)
    await user.click(screen.getByRole('tab', { name: /Run History/i }));
    expect(screen.getByText('do(isolated_cov=1)')).toBeInTheDocument();
  });

  it('rejects CPDAGs before fitting, separates historical read-only SCMs from executable state, flags dataset mismatch & missing Stage 6 link, and warns on mixed binary types', async () => {
    const user = userEvent.setup();

    const ds263: DatasetMetadata = {
      ...mockDataset,
      dataset_id: 'ds-263f78ab',
      name: 'phase4_synthetic_test_fixture_only',
      features: [
        { name: 'x_cause', data_type: 'continuous', role: 'unassigned', missing_rate: 0 },
        { name: 'y_cause', data_type: 'continuous', role: 'unassigned', missing_rate: 0 },
        { name: 'bin_flag', data_type: 'binary', role: 'unassigned', missing_rate: 0 },
      ],
    };

    const cpdagDiscovery: DiscoveryResultRecord = {
      ...mockDiscovery,
      result_id: 'cdres-9d077756',
      graph_id: 'cg-c8c143b6',
      dataset_id: 'ds-263f78ab',
      selected_variables: ['x_cause', 'y_cause', 'bin_flag'],
      candidate_graph: {
        ...mockDiscovery.candidate_graph,
        graph_id: 'cg-c8c143b6',
        dataset_id: 'ds-263f78ab',
        structure_type: 'cpdag_partially_directed',
        directed_edge_count: 1,
        undirected_edge_count: 2,
      },
    };

    const historicalScm: SCMModelRecord = {
      ...mockScm,
      scm_id: 'scm-592528af',
      scm_name: 'Linear ANM SCM (cg-2a081bbd)',
      dataset_id: 'ds-a299080d',
      graph_id: 'cg-2a081bbd',
      runtime_state: {
        status: 'historical_read_only_needs_refit',
        executable: false,
        has_in_memory_residual_state: false,
        requires_refit: true,
        status_label: 'Historical audit artifact (refit required)',
        reason:
          "Persisted SCM 'scm-592528af' has no in-memory residual/exogenous state. Refit an audited SCM on a valid DAG in the current session.",
        dataset_ownership_valid: true,
        graph_ownership_valid: false,
        ownership_warnings: [
          "Historical SCM 'scm-592528af' recorded dataset 'ds-a299080d', but its graph 'cg-2a081bbd' belongs to dataset 'ds-7e1f819d'.",
        ],
      },
    };

    render(
      <CounterfactualPage
        datasets={[ds263]}
        discoveryResults={[cpdagDiscovery]}
        identifications={[]}
        scmMethods={mockMethods}
        scms={[historicalScm]}
        runs={[]}
        onDataUpdated={vi.fn(async () => {})}
      />
    );

    // 1. CPDAG cg-c8c143b6 rejected before fitting & Fit button disabled
    expect(screen.getByText(/CPDAG Rejected for SCM Fitting \(cg-c8c143b6\)/i)).toBeInTheDocument();
    expect(screen.getByText(/never silently orients unresolved edges/i)).toBeInTheDocument();
    expect(screen.getByRole('button', { name: /Fit Structural Causal Model/i })).toBeDisabled();

    // 2. Mixed binary variable warning under linear_additive_noise & Research-Mode Stage 6 explanation
    expect(screen.getByText(/Mixed Variable-Type Check:/i)).toBeInTheDocument();
    expect(screen.getByText(/Research-Mode Fitting \(No Verified Stage 6 Identification Linked\)/i)).toBeInTheDocument();

    // 3. Historical SCM inspection panel distinguishes read-only audit artifact & flags dataset/graph ownership mismatch
    const inspectPanel = screen.getByLabelText(/SCM Inspection Panel/i);
    expect(inspectPanel).toHaveTextContent(/Historical Audit Inspection — Read-Only \(scm-592528af\)/i);
    expect(inspectPanel).toHaveTextContent(/Historical Read-Only \(No Residual State · Refit Required\)/i);
    expect(inspectPanel).toHaveTextContent(/Dataset Ownership Difference:/i);
    expect(inspectPanel).toHaveTextContent(/ds-a299080d/);
    expect(inspectPanel).toHaveTextContent(/ds-263f78ab/);
    expect(inspectPanel).toHaveTextContent(/cg-2a081bbd/);

    // 4. Interventions tab blocks execution on historical SCM without residual state
    await user.click(screen.getByRole('tab', { name: /Interventions do\(X=x\)/i }));
    expect(screen.getByRole('alert')).toHaveTextContent(/Refit Required — No In-Memory Residual State/i);
    expect(screen.getByRole('button', { name: /Execute do-Intervention/i })).toBeDisabled();

    // 5. Individual Counterfactual tab blocks Abduction-Action-Prediction on historical SCM without residual state
    await user.click(screen.getByRole('tab', { name: /Individual Counterfactual/i }));
    expect(screen.getByRole('alert')).toHaveTextContent(/Refit Required — No In-Memory Exogenous State/i);
    expect(screen.getByRole('button', { name: /Compute Individual Counterfactual/i })).toBeDisabled();
  });
});
