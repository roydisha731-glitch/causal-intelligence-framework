import { useState } from 'react';
import { render, screen, waitFor } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { afterEach, describe, expect, it, vi } from 'vitest';
import { CausalEstimationPage } from '../pages/CausalEstimationPage';
import { CausalIdentificationPage } from '../pages/CausalIdentificationPage';
import type {
  DatasetMetadata,
  DiscoveryResultRecord,
  EstimationResultRecord,
  EstimatorDescriptor,
  IdentificationMethodDescriptor,
  IdentificationResultRecord,
} from '../types/cif';

vi.mock('../components/PlotlyChart', () => ({
  PlotlyChart: () => <div data-testid="mock-plotly-balance">Covariate Balance Chart</div>,
}));

const mockDataset: DatasetMetadata = {
  dataset_id: 'ds-p5-synth',
  name: 'Synthetic Phase 5 Fixture (Test Only)',
  version: '1.0.0',
  description: 'Controlled synthetic fixture for software testing only.',
  domain: {
    domain_type: 'healthcare',
    adapter_id: 'cif.domain_adapters.healthcare',
    decision_stakes: 'critical',
  },
  source_uri: 'data/raw/p5_synth.csv',
  record_count: 500,
  features: [
    { name: 'conf1', data_type: 'continuous', role: 'confounder', missing_rate: 0 },
    { name: 'treatment', data_type: 'binary', role: 'treatment', missing_rate: 0 },
    { name: 'outcome', data_type: 'continuous', role: 'outcome', missing_rate: 0 },
  ],
  missing_data_policy: 'flag_and_preserve',
  provenance: { source_id: 'vitest-synthetic' },
};

const mockDiscovery: DiscoveryResultRecord = {
  result_id: 'cd-p5-1',
  graph_id: 'cg-p5-dag',
  dataset_id: 'ds-p5-synth',
  dataset_version: 'raw',
  schema_hash: 'a'.repeat(64),
  selected_variables: ['conf1', 'treatment', 'outcome'],
  algorithm: 'pc',
  algorithm_display_name: 'PC Algorithm',
  library_versions: { 'causal-learn': '0.1.4.8' },
  parameters: {},
  random_seed: 42,
  preprocessing_note: 'None',
  config: {
    dataset_id: 'ds-p5-synth',
    dataset_version: 'raw',
    selected_variables: ['conf1', 'treatment', 'outcome'],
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
    graph_id: 'cg-p5-dag',
    name: 'Synthetic DAG',
    dataset_id: 'ds-p5-synth',
    dataset_version: 'raw',
    domain_type: 'healthcare',
    structure_type: 'dag',
    epistemic_status: 'causal_hypothesized',
    is_validated_causal_model: false,
    nodes: [
      {
        node_id: 'conf1',
        feature_name: 'conf1',
        data_type: 'continuous',
        variable_role: 'confounder',
        source_dataset: 'ds-p5-synth',
        domain_type: 'healthcare',
        temporal_tier: 0,
        is_latent: false,
        domain_metadata: {},
      },
      {
        node_id: 'treatment',
        feature_name: 'treatment',
        data_type: 'binary',
        variable_role: 'treatment',
        source_dataset: 'ds-p5-synth',
        domain_type: 'healthcare',
        temporal_tier: 1,
        is_latent: false,
        domain_metadata: {},
      },
      {
        node_id: 'outcome',
        feature_name: 'outcome',
        data_type: 'continuous',
        variable_role: 'outcome',
        source_dataset: 'ds-p5-synth',
        domain_type: 'healthcare',
        temporal_tier: 2,
        is_latent: false,
        domain_metadata: {},
      },
    ],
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
  execution_duration_ms: 12,
  executed_at: '2026-12-18T18:00:00Z',
  epistemic_disclaimer: 'Candidate graph only.',
};

const mockMethods: IdentificationMethodDescriptor[] = [
  {
    method_id: 'backdoor',
    display_name: 'Backdoor Criterion (Covariate Adjustment)',
    criterion_summary: 'Blocks all non-causal backdoor paths via observed covariates.',
    graphical_requirements: ['Fully directed DAG'],
    statistical_assumptions: ['Conditional Exchangeability / Ignorability'],
    known_limitations: ['Cannot adjust for unmeasured confounders.'],
    supports_cpdag_analysis: true,
    supported_estimands: ['ATE', 'ATT'],
    library_name: 'networkx',
    library_version: '3.7',
  },
];

const mockIdentResult: IdentificationResultRecord = {
  identification_id: 'cid-001',
  dataset_id: 'ds-p5-synth',
  dataset_version: 'raw',
  schema_hash: 'a'.repeat(64),
  graph_id: 'cg-p5-dag',
  graph_name: 'Synthetic DAG',
  graph_structure_type: 'dag',
  graph_is_fully_directed: true,
  graph_is_validated_causal_model: false,
  graph_validation_status: true,
  treatment: 'treatment',
  outcome: 'outcome',
  estimand_type: 'ATE',
  method: 'backdoor',
  status: 'identifiable_under_assumptions',
  is_identifiable: true,
  identified_confounders: ['conf1'],
  recommended_adjustment_set: ['conf1'],
  valid_adjustment_sets: [
    {
      variables: ['conf1'],
      is_minimal: true,
      criterion: 'backdoor',
      blocks_all_backdoor_paths: true,
      contains_descendants_of_treatment: false,
      explanation: 'Blocks all backdoor paths via conf1.',
    },
  ],
  frontdoor_candidates: [],
  iv_assessments: [],
  cpdag_orientation_summary: null,
  study_design: 'observational',
  causal_sufficiency_assumed: true,
  unmeasured_confounding_possible: true,
  consistency_and_positivity_assumed: true,
  conditional_exchangeability_assumed: true,
  measurement_limitations: ['No differential measurement error assumed.'],
  selection_bias_warning: 'Observational dataset.',
  identification_assumptions: [],
  warnings: [],
  failure_explanations: [],
  query: {
    dataset_id: 'ds-p5-synth',
    dataset_version: 'raw',
    graph_id: 'cg-p5-dag',
    treatment: 'treatment',
    outcome: 'outcome',
    method: 'backdoor',
    estimand_type: 'ATE',
    candidate_instruments: [],
    unobserved_confounders: [],
    study_design: 'observational',
    evaluate_admissible_cpdag_orientations: false,
    max_admissible_orientations: 32,
    measurement_limitations: [],
    notes: '',
  },
  config_hash: 'c'.repeat(64),
  sample_size: 500,
  library_versions: { networkx: '3.7' },
  execution_duration_ms: 8.5,
  executed_at: '2026-12-18T18:10:00Z',
  epistemic_status: 'causal_identified',
  epistemic_disclaimer: 'Conditional on candidate graph cg-p5-dag (not a proven SCM).',
  storage_path: 'experiments/runs/causal_identification/cid-001/result.json',
};

const mockEstimators: EstimatorDescriptor[] = [
  {
    estimator_id: 'doubly_robust_aipw',
    display_name: 'Doubly Robust Estimation (AIPW)',
    family: 'doubly_robust',
    supported_treatment_types: ['binary (0/1)'],
    supported_outcome_types: ['continuous', 'binary (0/1)'],
    supported_estimands: ['ATE', 'ATT'],
    statistical_assumptions: ['Double robustness under correct outcome OR propensity model.'],
    data_requirements: ['Binary treatment'],
    known_limitations: ['Does not protect against unmeasured confounding.'],
    default_parameters: {},
    library_stack: ['scikit-learn', 'numpy', 'scipy'],
  },
];

const mockEstResult: EstimationResultRecord = {
  estimation_id: 'cest-001',
  identification_id: 'cid-001',
  dataset_id: 'ds-p5-synth',
  dataset_version: 'raw',
  schema_hash: 'a'.repeat(64),
  graph_id: 'cg-p5-dag',
  graph_structure_type: 'dag',
  graph_is_fully_directed: true,
  graph_is_validated_causal_model: false,
  graph_validation_status: true,
  treatment: 'treatment',
  outcome: 'outcome',
  identification_method: 'backdoor',
  adjustment_set: ['conf1'],
  estimator: 'doubly_robust_aipw',
  estimator_display_name: 'Doubly Robust Estimation (AIPW)',
  estimator_version: 'cif-phase5/1.10.0',
  estimator_selection_reason: 'Researcher selected AIPW.',
  estimator_parameters: {},
  status: 'estimated_under_assumptions',
  refusal_reason: null,
  ate: {
    estimand: 'ATE',
    estimate: 1.985,
    standard_error: 0.082,
    ci_lower: 1.824,
    ci_upper: 2.146,
    confidence_level: 0.95,
    ci_method: 'aipw_influence_function_wald',
    p_value: 0.0,
    supported: true,
    unavailable_reason: null,
  },
  att: {
    estimand: 'ATT',
    estimate: 1.992,
    standard_error: 0.095,
    ci_lower: 1.806,
    ci_upper: 2.178,
    confidence_level: 0.95,
    ci_method: 'aipw_att_influence_function_wald',
    p_value: 0.0,
    supported: true,
    unavailable_reason: null,
  },
  diagnostics: {
    sample_size: 500,
    rows_dropped_for_missing: 0,
    treated_count: 252,
    control_count: 248,
    effective_sample_size: 468.4,
    model_specification: {},
    model_converged: true,
    convergence_notes: [],
    propensity_overlap: {
      applicable: true,
      propensity_min: 0.08,
      propensity_max: 0.91,
      treated_propensity_mean: 0.59,
      control_propensity_mean: 0.41,
      overlap_region_min: 0.1,
      overlap_region_max: 0.89,
      share_outside_common_support: 0.01,
      share_clipped: 0.0,
      positivity_adequate: true,
      warnings: [],
    },
    weight_diagnostics: {
      applicable: true,
      weight_min: 1.1,
      weight_max: 8.5,
      weight_mean: 2.0,
      weight_p95: 4.1,
      weight_p99: 6.2,
      effective_sample_size_total: 468.4,
      effective_sample_size_treated: 234.1,
      effective_sample_size_control: 234.3,
      ess_ratio: 0.9368,
      extreme_weight_count: 0,
      extreme_weight_fraction: 0.0,
      weights_stable: true,
      warnings: [],
    },
    matching_diagnostics: {
      applicable: false,
      matched_treated_count: 0,
      unmatched_treated_count: 0,
      matched_control_count: 0,
      caliper_used: null,
      mean_match_distance: null,
      warnings: [],
    },
    covariate_balance: [
      {
        covariate: 'conf1',
        smd_before: 0.54,
        smd_after: 0.018,
        variance_ratio_before: 1.05,
        variance_ratio_after: 1.01,
        balanced_after: true,
      },
    ],
    max_abs_smd_before: 0.54,
    max_abs_smd_after: 0.018,
    balance_adequate: true,
    specification_sensitivity_note: 'Compare across estimators.',
    diagnostic_warnings: [],
  },
  uncertainty_breakdown: {
    statistical_uncertainty_note: 'Wald influence function SE.',
    model_uncertainty_note: 'Depends on nuisance model specification.',
    identification_uncertainty_note: 'Conditional on candidate graph cg-p5-dag.',
    data_limitations: ['Unobserved confounding cannot be ruled out.'],
    narrow_ci_caveat: 'A narrow confidence interval does NOT prove identification assumptions.',
  },
  causal_effect_identified: true,
  study_design: 'observational',
  causal_sufficiency_assumed: true,
  unmeasured_confounding_possible: true,
  consistency_and_positivity_assumed: true,
  conditional_exchangeability_assumed: true,
  measurement_limitations: [],
  selection_bias_warning: 'Observational dataset.',
  assumptions: [],
  limitations: ['Does not protect against unmeasured confounding.'],
  warnings: [],
  preprocessing_note: 'No rows dropped.',
  random_seed: 42,
  config: {
    identification_id: 'cid-001',
    estimator: 'doubly_robust_aipw',
    estimator_selection_rationale: '',
    estimand_type: 'ATE',
    propensity_model: 'logistic_regression',
    use_cross_fitting: false,
    n_folds: 3,
    propensity_clip_min: 0.01,
    propensity_clip_max: 0.99,
    strict_positivity_refusal: true,
    max_outside_support_fraction: 0.5,
    max_extreme_weight_fraction: 0.35,
    matching_k_neighbors: 1,
    matching_caliper_std: 0.2,
    matching_with_replacement: true,
    include_treatment_covariate_interactions: false,
    confidence_level: 0.95,
    bootstrap_replicates: 100,
    missing_data_policy: 'fail_on_missing',
    random_seed: 42,
    notes: '',
  },
  config_hash: 'd'.repeat(64),
  library_versions: { 'scikit-learn': '1.10.0' },
  execution_duration_ms: 25.0,
  executed_at: '2026-12-18T18:15:00Z',
  epistemic_status: 'causal_estimated_unverified',
  epistemic_disclaimer: 'Observational estimate — NOT experimentally established.',
  storage_path: 'experiments/runs/causal_estimation/cest-001/result.json',
};

describe('Phase 5 Workspaces: CausalIdentificationPage & CausalEstimationPage', () => {
  afterEach(() => {
    vi.unstubAllGlobals();
  });

  it('runs Stage 6 causal identification and displays adjustment sets and integrity notices', async () => {
    const user = userEvent.setup();
    const onDone = vi.fn(async () => {});

    vi.stubGlobal(
      'fetch',
      vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
        if (String(input).endsWith('/api/v1/causal-identification/run') && init?.method === 'POST') {
          return new Response(JSON.stringify(mockIdentResult), {
            status: 201,
            headers: { 'Content-Type': 'application/json' },
          });
        }
        return new Response(JSON.stringify({}), { status: 200 });
      })
    );

    render(
      <CausalIdentificationPage
        datasets={[mockDataset]}
        discoveryResults={[mockDiscovery]}
        methods={mockMethods}
        results={[mockIdentResult]}
        onIdentificationCompleted={onDone}
      />
    );

    expect(screen.getByText('Causal Identification Workspace')).toBeInTheDocument();
    await user.click(screen.getByRole('button', { name: /Run Causal Identification/i }));
    await waitFor(() => expect(onDone).toHaveBeenCalledTimes(1));

    await user.click(screen.getByRole('tab', { name: /Adjustment Sets & Report/i }));
    expect(screen.getByText('Valid Backdoor Adjustment Sets')).toBeInTheDocument();
    expect(screen.getByText(/Conditional on candidate graph cg-p5-dag/i)).toBeInTheDocument();
  });

  it('runs Stage 7 causal effect estimation and renders ATE/ATT, covariate balance, and overlap diagnostics', async () => {
    const user = userEvent.setup();
    const onDone = vi.fn(async () => {});

    vi.stubGlobal(
      'fetch',
      vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
        if (String(input).endsWith('/api/v1/causal-estimation/run') && init?.method === 'POST') {
          return new Response(JSON.stringify(mockEstResult), {
            status: 201,
            headers: { 'Content-Type': 'application/json' },
          });
        }
        return new Response(JSON.stringify({}), { status: 200 });
      })
    );

    render(
      <CausalEstimationPage
        identifications={[mockIdentResult]}
        estimators={mockEstimators}
        results={[mockEstResult]}
        onEstimationCompleted={onDone}
      />
    );

    expect(screen.getByText('Causal Effect Estimation Workspace')).toBeInTheDocument();
    await user.click(screen.getByRole('button', { name: /Run Causal Effect Estimation/i }));
    await waitFor(() => expect(onDone).toHaveBeenCalledTimes(1));

    await user.click(screen.getByRole('tab', { name: /Effect & Diagnostics/i }));
    expect(screen.getByText('1.9850')).toBeInTheDocument();
    expect(screen.getByText('1.9920')).toBeInTheDocument();
    expect(screen.getByTestId('mock-plotly-balance')).toBeInTheDocument();
    expect(screen.getByText(/Positivity, Overlap & Weight Diagnostics/i)).toBeInTheDocument();
    expect(screen.getByText(/A narrow confidence interval does NOT prove/i)).toBeInTheDocument();
  });

  it('blocks Effect Estimation when Stage 6 result is unidentified or missing and prevents cross-dataset graph pairing', async () => {
    const user = userEvent.setup();
    const onNavigateToIdentification = vi.fn();

    // 1. Missing Stage 6 results with discovered graph present -> honest empty state + Stage 6 button
    const { rerender } = render(
      <CausalEstimationPage
        identifications={[]}
        estimators={mockEstimators}
        results={[]}
        discoveryResults={[mockDiscovery]}
        onEstimationCompleted={vi.fn(async () => {})}
        onNavigateToIdentification={onNavigateToIdentification}
      />
    );
    expect(screen.getByText(/No Stage 6 identification results exist yet/i)).toBeInTheDocument();
    expect(screen.getByText(/cg-p5-dag/i)).toBeInTheDocument();
    await user.click(screen.getByRole('button', { name: /Open Causal Identification \(Stage 6\)/i }));
    expect(onNavigateToIdentification).toHaveBeenCalledTimes(1);

    // 2. Unidentified Stage 6 result -> Run Causal Effect Estimation remains strictly disabled
    const unidentifiedResult: IdentificationResultRecord = {
      ...mockIdentResult,
      identification_id: 'cid-unident',
      status: 'not_identifiable',
      is_identifiable: false,
      recommended_adjustment_set: null,
      valid_adjustment_sets: [],
    };
    rerender(
      <CausalEstimationPage
        identifications={[unidentifiedResult]}
        estimators={mockEstimators}
        results={[]}
        onEstimationCompleted={vi.fn(async () => {})}
      />
    );
    expect(
      screen.getByText(/Selected identification \(cid-unident\) is NOT identifiable/i)
    ).toBeInTheDocument();
    expect(screen.getByRole('button', { name: /Run Causal Effect Estimation/i })).toBeDisabled();

    // 3. Cross-dataset graph pairing prevented in CausalIdentificationPage
    const otherDataset: DatasetMetadata = {
      ...mockDataset,
      dataset_id: 'ds-other-no-graph',
      name: 'Other Dataset Without Graph',
    };
    render(
      <CausalIdentificationPage
        datasets={[otherDataset]}
        discoveryResults={[mockDiscovery]}
        methods={mockMethods}
        results={[]}
        onIdentificationCompleted={vi.fn(async () => {})}
      />
    );
    expect(screen.getByText(/has no discovered causal graph yet/i)).toBeInTheDocument();
    expect(screen.getByRole('button', { name: /Run Causal Identification/i })).toBeDisabled();
  });

  it('propagates a newly identified Stage 6 result end-to-end into Effect Estimation and unlocks AIPW/ATE/ATT', async () => {
    const user = userEvent.setup();
    const persistedIds: IdentificationResultRecord[] = [];

    vi.stubGlobal(
      'fetch',
      vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
        const url = String(input);
        if (url.endsWith('/api/v1/causal-identification/run') && init?.method === 'POST') {
          persistedIds.push(mockIdentResult);
          return new Response(JSON.stringify(mockIdentResult), {
            status: 201,
            headers: { 'Content-Type': 'application/json' },
          });
        }
        if (url.includes('/api/v1/causal-identification/results')) {
          return new Response(JSON.stringify(persistedIds), {
            status: 200,
            headers: { 'Content-Type': 'application/json' },
          });
        }
        if (url.endsWith('/api/v1/causal-estimation/run') && init?.method === 'POST') {
          return new Response(JSON.stringify(mockEstResult), {
            status: 201,
            headers: { 'Content-Type': 'application/json' },
          });
        }
        return new Response(JSON.stringify([]), { status: 200 });
      })
    );

    function Stage6To7Harness() {
      const [identList, setIdentList] = useState<IdentificationResultRecord[]>([]);
      const [estList, setEstList] = useState<EstimationResultRecord[]>([]);
      const [preferredId, setPreferredId] = useState<string | null>(null);
      const [view, setView] = useState<'ident' | 'est'>('est');

      return (
        <div>
          <button type="button" onClick={() => setView('ident')}>
            Switch to Stage 6
          </button>
          <button type="button" onClick={() => setView('est')}>
            Switch to Stage 7
          </button>
          {view === 'ident' ? (
            <CausalIdentificationPage
              datasets={[mockDataset]}
              discoveryResults={[mockDiscovery]}
              methods={mockMethods}
              results={identList}
              onIdentificationCompleted={async (rec) => {
                setIdentList((prev) =>
                  prev.some((r) => r.identification_id === rec.identification_id)
                    ? prev
                    : [...prev, rec]
                );
                setPreferredId(rec.identification_id);
              }}
              onProceedToEstimation={(id) => {
                setPreferredId(id);
                setView('est');
              }}
            />
          ) : (
            <CausalEstimationPage
              identifications={identList}
              estimators={mockEstimators}
              results={estList}
              discoveryResults={[mockDiscovery]}
              preferredIdentificationId={preferredId}
              onEstimationCompleted={async (rec) => {
                setEstList((prev) => [...prev, rec]);
              }}
              onNavigateToIdentification={() => setView('ident')}
            />
          )}
        </div>
      );
    }

    render(<Stage6To7Harness />);

    // Initially Stage 7 shows honest empty message & offers direct Stage 6 link
    expect(screen.getByText(/No Stage 6 identification results exist yet/i)).toBeInTheDocument();
    await user.click(screen.getByRole('button', { name: /Open Causal Identification \(Stage 6\)/i }));

    // Run Stage 6 Identification
    await user.click(screen.getByRole('button', { name: /Run Causal Identification/i }));
    await waitFor(() =>
      expect(screen.getByRole('button', { name: /Proceed to Effect Estimation/i })).toBeInTheDocument()
    );

    // Jump into Stage 7 Effect Estimation -> Stage 6 result is immediately selected & estimation unlocked
    await user.click(screen.getByRole('button', { name: /Proceed to Effect Estimation/i }));
    const runBtn = screen.getByRole('button', { name: /Run Causal Effect Estimation/i });
    expect(runBtn).not.toBeDisabled();
    await user.click(runBtn);

    await waitFor(() => expect(screen.getByText(/Estimation complete \(cest-001\)/i)).toBeInTheDocument());
  });

  it('requires explicit treatment/outcome selection when dataset roles are unassigned and flags continuous treatment for AIPW', async () => {
    const user = userEvent.setup();
    const unassignedDataset: DatasetMetadata = {
      ...mockDataset,
      dataset_id: 'ds-unassigned-roles',
      features: [
        { name: 'baseline_severity', data_type: 'continuous', role: 'unassigned', missing_rate: 0 },
        { name: 'treatment_received', data_type: 'binary', role: 'unassigned', missing_rate: 0 },
        { name: 'recovery_score', data_type: 'continuous', role: 'unassigned', missing_rate: 0 },
        { name: 'age', data_type: 'count', role: 'unassigned', missing_rate: 0 },
      ],
    };
    const unassignedDiscovery: DiscoveryResultRecord = {
      ...mockDiscovery,
      dataset_id: 'ds-unassigned-roles',
      candidate_graph: {
        ...mockDiscovery.candidate_graph,
        dataset_id: 'ds-unassigned-roles',
        nodes: unassignedDataset.features.map((f) => ({
          node_id: f.name,
          feature_name: f.name,
          data_type: f.data_type,
          variable_role: 'unassigned',
          source_dataset: 'ds-unassigned-roles',
          domain_type: 'healthcare',
          temporal_tier: null,
          is_latent: false,
          domain_metadata: {},
        })),
      },
    };

    render(
      <CausalIdentificationPage
        datasets={[unassignedDataset]}
        discoveryResults={[unassignedDiscovery]}
        methods={mockMethods}
        results={[]}
        onIdentificationCompleted={vi.fn(async () => {})}
      />
    );

    // Must NOT silently default treatment to baseline_severity or outcome to age
    const treatSelect = screen.getByLabelText(/Treatment Variable/i) as HTMLSelectElement;
    const outSelect = screen.getByLabelText(/Outcome Variable/i) as HTMLSelectElement;
    expect(treatSelect.value).toBe('');
    expect(outSelect.value).toBe('');
    expect(screen.getByRole('button', { name: /Run Causal Identification/i })).toBeDisabled();

    // Selecting continuous baseline_severity surfaces non-binary guidance
    await user.selectOptions(treatSelect, 'baseline_severity');
    expect(screen.getByText(/non-binary/i)).toBeInTheDocument();

    // In Stage 7, genuinely continuous treatment (baseline_severity -> recovery_score) with AIPW is clearly flagged
    // and blocked until linear_adjustment is selected
    const continuousIdent: IdentificationResultRecord = {
      ...mockIdentResult,
      identification_id: 'cid-cont-sev',
      dataset_id: 'ds-unassigned-roles',
      treatment: 'baseline_severity',
      outcome: 'recovery_score',
      recommended_adjustment_set: ['age'],
    };
    render(
      <CausalEstimationPage
        identifications={[continuousIdent]}
        estimators={mockEstimators}
        results={[]}
        datasets={[unassignedDataset]}
        onEstimationCompleted={vi.fn(async () => {})}
      />
    );

    expect(screen.getByText(/requires binary 0\/1 treatment values and will NOT silently binarize/i)).toBeInTheDocument();
    expect(screen.getByRole('button', { name: /Run Causal Effect Estimation/i })).toBeDisabled();

    // Switching to linear_adjustment unblocks estimation for the continuous treatment
    await user.selectOptions(screen.getByLabelText(/Causal Effect Estimator/i), 'linear_adjustment');
    expect(screen.getByRole('button', { name: /Run Causal Effect Estimation/i })).not.toBeDisabled();
  });

  it('gives visible feedback on Causal Identification Validate/Run for missing fields, invalid/mismatched graphs, network failure, and recovery', async () => {
    const user = userEvent.setup();
    const unassignedDataset: DatasetMetadata = {
      ...mockDataset,
      dataset_id: 'ds-unassigned-id',
      features: [
        { name: 'conf1', data_type: 'continuous', role: 'unassigned', missing_rate: 0 },
        { name: 'treatment', data_type: 'binary', role: 'unassigned', missing_rate: 0 },
        { name: 'outcome', data_type: 'continuous', role: 'unassigned', missing_rate: 0 },
      ],
    };
    const matchingDisc: DiscoveryResultRecord = {
      ...mockDiscovery,
      dataset_id: 'ds-unassigned-id',
      candidate_graph: { ...mockDiscovery.candidate_graph, dataset_id: 'ds-unassigned-id' },
    };

    let runAttempt = 0;
    let rejectRun!: (err: Error) => void;
    let validateCall = 0;

    vi.stubGlobal(
      'fetch',
      vi.fn((input: RequestInfo | URL, init?: RequestInit) => {
        const url = String(input);
        if (url.endsWith('/api/v1/causal-identification/validate') && init?.method === 'POST') {
          validateCall += 1;
          if (validateCall === 1) {
            // Simulate invalid/mismatched graph validation response
            return Promise.resolve(
              new Response(
                JSON.stringify({
                  valid: false,
                  dataset_id: 'ds-unassigned-id',
                  dataset_version: 'raw',
                  graph_id: 'cg-p5-dag',
                  treatment: 'treatment',
                  outcome: 'outcome',
                  method: 'backdoor',
                  graph_structure_type: 'dag',
                  dataset_row_count: 500,
                  treatment_support_summary: {},
                  outcome_support_summary: {},
                  errors: [
                    "Candidate graph 'cg-p5-dag' contains 1 temporal/domain contradiction(s): Directed edge 'outcome -> conf1' violates temporal ordering.",
                  ],
                  warnings: [],
                  sample_size_warnings: [],
                }),
                { status: 200, headers: { 'Content-Type': 'application/json' } }
              )
            );
          }
          return Promise.resolve(
            new Response(
              JSON.stringify({
                valid: true,
                dataset_id: 'ds-unassigned-id',
                dataset_version: 'raw',
                graph_id: 'cg-p5-dag',
                treatment: 'treatment',
                outcome: 'outcome',
                method: 'backdoor',
                graph_structure_type: 'dag',
                dataset_row_count: 500,
                treatment_support_summary: {},
                outcome_support_summary: {},
                errors: [],
                warnings: [],
                sample_size_warnings: [],
              }),
              { status: 200, headers: { 'Content-Type': 'application/json' } }
            )
          );
        }
        if (url.endsWith('/api/v1/causal-identification/run') && init?.method === 'POST') {
          runAttempt += 1;
          if (runAttempt === 1) {
            // Backend 400 validation error with details.errors
            return Promise.resolve(
              new Response(
                JSON.stringify({
                  error_code: 'CAUSAL_IDENTIFICATION_VALIDATION_ERROR',
                  message: 'Causal identification query failed validation.',
                  details: {
                    valid: false,
                    errors: ["Candidate graph 'cg-p5-dag' does not match queried dataset."],
                    warnings: [],
                  },
                }),
                { status: 400, headers: { 'Content-Type': 'application/json' } }
              )
            );
          }
          if (runAttempt === 2) {
            // Deferred network failure
            return new Promise<Response>((_resolve, reject) => {
              rejectRun = reject;
            });
          }
          return Promise.resolve(
            new Response(JSON.stringify(mockIdentResult), {
              status: 201,
              headers: { 'Content-Type': 'application/json' },
            })
          );
        }
        return Promise.resolve(new Response(JSON.stringify([]), { status: 200 }));
      })
    );

    const onCompleted = vi.fn(async () => {});
    render(
      <CausalIdentificationPage
        datasets={[unassignedDataset]}
        discoveryResults={[matchingDisc]}
        methods={mockMethods}
        results={[]}
        onIdentificationCompleted={onCompleted}
      />
    );

    // 1. Clicking Validate when treatment/outcome are blank explains missing fields instead of failing silently
    expect(screen.getByText(/Required before running identification:/i)).toBeInTheDocument();
    await user.click(screen.getByRole('button', { name: /Validate Causal Query/i }));
    expect(screen.getByRole('alert')).toHaveTextContent(/Select a Treatment variable/i);

    // 2. Select treatment & outcome -> Validate returns invalid graph errors inline below the buttons
    await user.selectOptions(screen.getByLabelText(/Treatment Variable/i), 'treatment');
    await user.selectOptions(screen.getByLabelText(/Outcome Variable/i), 'outcome');

    await user.click(screen.getByRole('button', { name: /Validate Causal Query/i }));
    await waitFor(() => {
      expect(screen.getByRole('alert')).toHaveTextContent(/Causal query validation failed/i);
    });
    expect(screen.getByRole('alert')).toHaveTextContent(/temporal\/domain contradiction/i);

    // 3. Validate passing shows inline Query Valid feedback
    await user.click(screen.getByRole('button', { name: /Validate Causal Query/i }));
    await waitFor(() => {
      expect(screen.getByText(/Causal query valid \(treatment → outcome/i)).toBeInTheDocument();
    });

    // 4. Run returning 400 surfaces BOTH error code and details.errors without showing success
    await user.click(screen.getByRole('button', { name: /Run Causal Identification/i }));
    await waitFor(() => {
      expect(screen.getByRole('alert')).toHaveTextContent(/does not match queried dataset/i);
    });
    expect(screen.queryByText(/Identification complete/i)).not.toBeInTheDocument();

    // 5. Run hitting network error shows loading indicator, resets in finally, and recovers on retry
    await user.click(screen.getByRole('button', { name: /Run Causal Identification/i }));
    await waitFor(() => {
      expect(screen.getByRole('button', { name: /Running Identification\.\.\./i })).toBeDisabled();
    });
    rejectRun(new TypeError('Failed to fetch'));
    await waitFor(() => {
      expect(screen.getByRole('alert')).toHaveTextContent(/NETWORK_ERROR/i);
    });

    const retryRun = screen.getByRole('button', { name: /Run Causal Identification/i });
    expect(retryRun).not.toBeDisabled();
    await user.click(retryRun);
    await waitFor(() => {
      expect(screen.getByText(/Identification complete \(cid-001\)/i)).toBeInTheDocument();
    });
    expect(onCompleted).toHaveBeenCalledTimes(1);
  });

  it('rejects stale temporally invalid cid-8daf4a15, invalid adjustment sets, and dataset/graph mismatches in Effect Estimation while unlocking valid binary handoff', async () => {
    const user = userEvent.setup();
    const onNavigateToIdentification = vi.fn();

    const hcDataset: DatasetMetadata = {
      ...mockDataset,
      dataset_id: 'ds-7e1f819d',
      name: 'cif_synthetic_healthcare_causal_dataset',
      features: [
        { name: 'age', data_type: 'count', role: 'unassigned', missing_rate: 0 },
        { name: 'baseline_severity', data_type: 'continuous', role: 'unassigned', missing_rate: 0 },
        { name: 'comorbidity_count', data_type: 'count', role: 'unassigned', missing_rate: 0 },
        { name: 'prior_admissions', data_type: 'count', role: 'unassigned', missing_rate: 0 },
        { name: 'treatment_received', data_type: 'binary', role: 'unassigned', missing_rate: 0 },
        { name: 'adherence_pct', data_type: 'count', role: 'unassigned', missing_rate: 0 },
        { name: 'recovery_score', data_type: 'continuous', role: 'unassigned', missing_rate: 0 },
        { name: 'readmission_30d', data_type: 'binary', role: 'unassigned', missing_rate: 0 },
      ],
    };

    const staleCid8daf: IdentificationResultRecord = {
      ...mockIdentResult,
      identification_id: 'cid-8daf4a15',
      dataset_id: 'ds-7e1f819d',
      graph_id: 'cg-f79c7032',
      treatment: 'baseline_severity',
      outcome: 'age',
      is_identifiable: true,
      recommended_adjustment_set: ['recovery_score', 'treatment_received'],
      current_revalidation: {
        eligibility_status: 'rejected_temporal_violation',
        eligible_for_estimation: false,
        status_label: 'Rejected: temporal violation',
        reasons: [
          "Candidate graph 'cg-f79c7032' violates temporal/domain ordering: Directed edge 'treatment_received -> baseline_severity' points into baseline covariate.",
          "Outcome variable 'age' is an immutable baseline attribute in domain 'healthcare'.",
          "Invalid adjustment set: 'recovery_score' is a post-treatment / outcome variable.",
        ],
        temporal_violations: [
          "Candidate graph 'cg-f79c7032' violates temporal/domain ordering.",
          "Outcome variable 'age' is an immutable baseline attribute in domain 'healthcare'.",
        ],
        adjustment_set_violations: [
          "Invalid adjustment set: 'recovery_score' is a post-treatment / outcome variable.",
        ],
        ownership_violations: [],
        validated_against_current_rules: true,
      },
    };

    const invalidAdjIdent: IdentificationResultRecord = {
      ...mockIdentResult,
      identification_id: 'cid-bad-adj',
      dataset_id: 'ds-7e1f819d',
      graph_id: 'cg-valid-hc',
      treatment: 'treatment_received',
      outcome: 'recovery_score',
      is_identifiable: true,
      recommended_adjustment_set: ['treatment_received', 'adherence_pct'],
      current_revalidation: {
        eligibility_status: 'rejected_invalid_adjustment_set',
        eligible_for_estimation: false,
        status_label: 'Rejected: invalid adjustment set',
        reasons: [
          "Invalid adjustment set: treatment variable 'treatment_received' must not be included in its own adjustment set.",
          "Invalid adjustment set: 'adherence_pct' is a post-treatment / outcome variable.",
        ],
        temporal_violations: [],
        adjustment_set_violations: [
          "Invalid adjustment set: treatment variable 'treatment_received' must not be included in its own adjustment set.",
        ],
        ownership_violations: [],
        validated_against_current_rules: true,
      },
    };

    const validHcIdent: IdentificationResultRecord = {
      ...mockIdentResult,
      identification_id: 'cid-valid-hc',
      dataset_id: 'ds-7e1f819d',
      graph_id: 'cg-valid-hc',
      treatment: 'treatment_received',
      outcome: 'recovery_score',
      is_identifiable: true,
      recommended_adjustment_set: ['age', 'baseline_severity', 'comorbidity_count', 'prior_admissions'],
      current_revalidation: {
        eligibility_status: 'validated_and_eligible',
        eligible_for_estimation: true,
        status_label: 'Validated and eligible',
        reasons: [],
        temporal_violations: [],
        adjustment_set_violations: [],
        ownership_violations: [],
        validated_against_current_rules: true,
      },
    };

    // 1. Only stale cid-8daf4a15 present: MUST NOT show [IDENTIFIABLE], MUST show Rejected: temporal violation and block estimation even under linear_adjustment
    const { rerender } = render(
      <CausalEstimationPage
        identifications={[staleCid8daf]}
        estimators={mockEstimators}
        results={[]}
        datasets={[hcDataset]}
        onEstimationCompleted={vi.fn(async () => {})}
        onNavigateToIdentification={onNavigateToIdentification}
      />
    );

    const identSelect = screen.getByLabelText(/Stage 6 Identification Result/i) as HTMLSelectElement;
    expect(identSelect.options[0].textContent).toContain('Rejected: temporal violation');
    expect(identSelect.options[0].textContent).not.toContain('[IDENTIFIABLE');
    expect(screen.getByRole('alert')).toHaveTextContent(/Rejected: temporal violation \(cid-8daf4a15\)/i);
    expect(screen.getByRole('alert')).toHaveTextContent(/immutable baseline attribute/i);
    expect(screen.getByText(/Historical Candidate Adj:/i)).toBeInTheDocument();
    expect(screen.getByRole('button', { name: /Run Causal Effect Estimation/i })).toBeDisabled();
    expect(screen.getByRole('button', { name: /Validate Estimation Config/i })).toBeDisabled();
    expect(screen.getByLabelText(/Causal Effect Estimator/i)).toBeDisabled();

    // 2. Invalid adjustment set record is blocked with explicit status
    rerender(
      <CausalEstimationPage
        identifications={[invalidAdjIdent]}
        estimators={mockEstimators}
        results={[]}
        datasets={[hcDataset]}
        onEstimationCompleted={vi.fn(async () => {})}
      />
    );
    expect(screen.getByRole('alert')).toHaveTextContent(/Rejected: invalid adjustment set \(cid-bad-adj\)/i);
    expect(screen.getByRole('alert')).toHaveTextContent(/must not be included in its own adjustment set/i);
    expect(screen.getByRole('button', { name: /Run Causal Effect Estimation/i })).toBeDisabled();

    // 3. When a validated healthcare identification arrives alongside stale cid-8daf4a15, Stage 7 prefers the validated record and unlocks AIPW
    rerender(
      <CausalEstimationPage
        identifications={[staleCid8daf, validHcIdent]}
        estimators={mockEstimators}
        results={[]}
        datasets={[hcDataset]}
        onEstimationCompleted={vi.fn(async () => {})}
      />
    );
    await user.selectOptions(screen.getByLabelText(/Stage 6 Identification Result/i), 'cid-valid-hc');
    await user.selectOptions(screen.getByLabelText(/Causal Effect Estimator/i), 'doubly_robust_aipw');
    expect(screen.getByText(/Validated Adj Set:/i)).toBeInTheDocument();
    expect(screen.getByRole('button', { name: /Run Causal Effect Estimation/i })).not.toBeDisabled();
  });

  it('separates identification failure, graph ambiguity, and estimator incompatibility, disables unsupported options, and explains frontdoor/2SLS backdoor-only limits', async () => {
    const user = userEvent.setup();
    const contDataset: DatasetMetadata = {
      ...mockDataset,
      dataset_id: 'ds-ux-audit',
      features: [
        { name: 'age', data_type: 'count', role: 'confounder', missing_rate: 0 },
        { name: 'dose_mg', data_type: 'continuous', role: 'treatment', missing_rate: 0 },
        { name: 'recovery_score', data_type: 'continuous', role: 'outcome', missing_rate: 0 },
      ],
    };

    // 1. Unidentified CPDAG with continuous treatment -> separates Identification Failure, Graph Ambiguity, and Estimator Incompatibility;
    //    disables ALL estimation actions and does NOT suggest switching to linear_adjustment.
    const cpdagUnident: IdentificationResultRecord = {
      ...mockIdentResult,
      identification_id: 'cid-cpdag-unident',
      dataset_id: 'ds-ux-audit',
      graph_id: 'cg-cpdag-1',
      graph_structure_type: 'cpdag_partially_directed',
      graph_is_fully_directed: false,
      treatment: 'dose_mg',
      outcome: 'recovery_score',
      method: 'backdoor',
      status: 'insufficient_graph_information',
      is_identifiable: false,
      recommended_adjustment_set: null,
      valid_adjustment_sets: [],
      cpdag_orientation_summary: {
        has_unresolved_orientations: true,
        unresolved_edge_count: 3,
        orientations_evaluated: 0,
        orientations_truncated: false,
        all_orientations_identifiable: false,
        invariant_adjustment_sets: [],
        explanation: "Graph 'cg-cpdag-1' contains 3 undirected/unresolved edge(s) that CIF refuses to silently orient.",
      },
      failure_explanations: [
        'No invariant backdoor adjustment set was established under unresolved edge orientations.',
      ],
    };

    const { rerender } = render(
      <CausalEstimationPage
        identifications={[cpdagUnident]}
        estimators={mockEstimators}
        results={[]}
        datasets={[contDataset]}
        onEstimationCompleted={vi.fn(async () => {})}
      />
    );

    const alertBox = screen.getByRole('alert');
    expect(alertBox).toHaveTextContent(/Identification Failure/i);
    expect(alertBox).toHaveTextContent(/Graph Ambiguity/i);
    expect(alertBox).toHaveTextContent(/3 undirected\/unresolved edge\(s\)/i);
    expect(alertBox).toHaveTextContent(/Estimator Incompatibility/i);
    expect(alertBox).toHaveTextContent(/Changing the Stage 7 estimator cannot resolve an unidentified causal query/i);
    expect(alertBox.textContent).not.toMatch(/Select 'linear_adjustment'/i);

    // All estimation actions & estimator dropdown are disabled
    expect(screen.getByRole('button', { name: /Run Causal Effect Estimation/i })).toBeDisabled();
    expect(screen.getByRole('button', { name: /Validate Estimation Config/i })).toBeDisabled();
    expect(screen.getByLabelText(/Causal Effect Estimator/i)).toBeDisabled();

    // 2. Frontdoor & 2SLS (instrumental_variable) clearly state backdoor-only Stage 7 support and disable actions
    const frontdoorIdent: IdentificationResultRecord = {
      ...mockIdentResult,
      identification_id: 'cid-frontdoor',
      dataset_id: 'ds-ux-audit',
      treatment: 'dose_mg',
      outcome: 'recovery_score',
      method: 'frontdoor',
      is_identifiable: true,
      recommended_adjustment_set: ['mediator_1'],
    };
    rerender(
      <CausalEstimationPage
        identifications={[frontdoorIdent]}
        estimators={mockEstimators}
        results={[]}
        datasets={[contDataset]}
        onEstimationCompleted={vi.fn(async () => {})}
      />
    );
    expect(screen.getByRole('alert')).toHaveTextContent(/Frontdoor criterion/i);
    expect(screen.getByRole('alert')).toHaveTextContent(/supports backdoor covariate adjustment only/i);
    expect(screen.getByRole('button', { name: /Run Causal Effect Estimation/i })).toBeDisabled();
    expect(screen.getByRole('button', { name: /Validate Estimation Config/i })).toBeDisabled();

    const ivIdent: IdentificationResultRecord = {
      ...mockIdentResult,
      identification_id: 'cid-iv-2sls',
      dataset_id: 'ds-ux-audit',
      treatment: 'dose_mg',
      outcome: 'recovery_score',
      method: 'instrumental_variable',
      is_identifiable: true,
      recommended_adjustment_set: null,
    };
    rerender(
      <CausalEstimationPage
        identifications={[ivIdent]}
        estimators={mockEstimators}
        results={[]}
        datasets={[contDataset]}
        onEstimationCompleted={vi.fn(async () => {})}
      />
    );
    expect(screen.getByRole('alert')).toHaveTextContent(/Instrumental Variable \(2SLS\)/i);
    expect(screen.getByRole('alert')).toHaveTextContent(/supports backdoor covariate adjustment only/i);
    expect(screen.getByRole('button', { name: /Run Causal Effect Estimation/i })).toBeDisabled();
    expect(screen.getByRole('button', { name: /Validate Estimation Config/i })).toBeDisabled();

    // 3. Valid continuous treatment distinguishes linear_adjustment from disabled binary-only options before submission
    const validContIdent: IdentificationResultRecord = {
      ...mockIdentResult,
      identification_id: 'cid-valid-cont',
      dataset_id: 'ds-ux-audit',
      treatment: 'dose_mg',
      outcome: 'recovery_score',
      method: 'backdoor',
      is_identifiable: true,
      recommended_adjustment_set: ['age'],
    };
    rerender(
      <CausalEstimationPage
        identifications={[validContIdent]}
        estimators={mockEstimators}
        results={[]}
        datasets={[contDataset]}
        onEstimationCompleted={vi.fn(async () => {})}
      />
    );

    const compatSection = screen.getByLabelText(/Treatment and Estimator Compatibility/i);
    expect(compatSection).toHaveTextContent(/Treatment: dose_mg · Type: continuous/i);
    expect(compatSection).toHaveTextContent(/Supported for continuous treatment:/i);
    expect(compatSection).toHaveTextContent(/Binary-only \(0\/1 required — not executable\):/i);

    // Binary-only options are disabled in the estimator dropdown; linear_adjustment is enabled
    const estSelect = screen.getByLabelText(/Causal Effect Estimator/i) as HTMLSelectElement;
    expect(estSelect).not.toBeDisabled();
    const aipwOpt = Array.from(estSelect.options).find((o) => o.value === 'doubly_robust_aipw');
    const gcompOpt = Array.from(estSelect.options).find((o) => o.value === 'outcome_regression_g_computation');
    const linearOpt = Array.from(estSelect.options).find((o) => o.value === 'linear_adjustment');
    expect(aipwOpt?.disabled).toBe(true);
    expect(gcompOpt?.disabled).toBe(true);
    expect(linearOpt?.disabled).toBe(false);

    // Selecting linear_adjustment enables both Run and Validate cleanly
    await user.selectOptions(estSelect, 'linear_adjustment');
    expect(screen.getByRole('button', { name: /Run Causal Effect Estimation/i })).not.toBeDisabled();
    expect(screen.getByRole('button', { name: /Validate Estimation Config/i })).not.toBeDisabled();
  });

  it('displays 4 admissible CPDAG orientations, empty adjustment sets, disagreement edges, and stages documented constraints into Stage 4 without auto-orienting', async () => {
    const user = userEvent.setup();
    const onStageConstraints = vi.fn();

    const cpdagResult: IdentificationResultRecord = {
      ...mockIdentResult,
      identification_id: 'cid-d77b4bb2',
      dataset_id: 'ds-p5-synth',
      graph_id: 'cg-c8c143b6',
      graph_structure_type: 'cpdag_partially_directed',
      graph_is_fully_directed: false,
      treatment: 'x_cause',
      outcome: 'y_cause',
      status: 'insufficient_graph_information',
      is_identifiable: false,
      recommended_adjustment_set: null,
      valid_adjustment_sets: [],
      cpdag_orientation_summary: {
        has_unresolved_orientations: true,
        unresolved_edge_count: 2,
        orientations_evaluated: 4,
        orientations_truncated: false,
        all_orientations_identifiable: false,
        invariant_adjustment_sets: [],
        explanation:
          'Evaluated 4 acyclic CPDAG orientation(s); no single adjustment set is invariant across all admissible orientations.',
        evaluated_orientations: [
          {
            orientation_id: 'O1',
            oriented_edges: ['c_node -> x_cause', 'a_node -> b_node'],
            edge_directions: { 'c_node -- x_cause': 'c_node -> x_cause', 'a_node -- b_node': 'a_node -> b_node' },
            differences_from_reference: [],
            is_identifiable: true,
            valid_adjustment_sets: [['c_node']],
            minimal_adjustment_sets: [['c_node']],
            explanation: 'Backdoor-identifiable with [c_node].',
          },
          {
            orientation_id: 'O2',
            oriented_edges: ['c_node -> x_cause', 'b_node -> a_node'],
            edge_directions: { 'c_node -- x_cause': 'c_node -> x_cause', 'a_node -- b_node': 'b_node -> a_node' },
            differences_from_reference: ['a_node -- b_node: b_node -> a_node (vs a_node -> b_node in O1)'],
            is_identifiable: true,
            valid_adjustment_sets: [['c_node']],
            minimal_adjustment_sets: [['c_node']],
            explanation: 'Backdoor-identifiable with [c_node].',
          },
          {
            orientation_id: 'O3',
            oriented_edges: ['x_cause -> c_node', 'a_node -> b_node'],
            edge_directions: { 'c_node -- x_cause': 'x_cause -> c_node', 'a_node -- b_node': 'a_node -> b_node' },
            differences_from_reference: ['c_node -- x_cause: x_cause -> c_node (vs c_node -> x_cause in O1)'],
            is_identifiable: true,
            valid_adjustment_sets: [[]],
            minimal_adjustment_sets: [[]],
            explanation: 'Backdoor-identifiable with empty set.',
          },
          {
            orientation_id: 'O4',
            oriented_edges: ['x_cause -> c_node', 'b_node -> a_node'],
            edge_directions: { 'c_node -- x_cause': 'x_cause -> c_node', 'a_node -- b_node': 'b_node -> a_node' },
            differences_from_reference: [
              'c_node -- x_cause: x_cause -> c_node (vs c_node -> x_cause in O1)',
              'a_node -- b_node: b_node -> a_node (vs a_node -> b_node in O1)',
            ],
            is_identifiable: true,
            valid_adjustment_sets: [[]],
            minimal_adjustment_sets: [[]],
            explanation: 'Backdoor-identifiable with empty set.',
          },
        ],
        unresolved_edge_diagnostics: [
          {
            edge_key: 'c_node -- x_cause',
            node_a: 'c_node',
            node_b: 'x_cause',
            causes_adjustment_disagreement: true,
            causes_identifiability_disagreement: false,
            affected_orientation_pairs: ['O1 vs O3', 'O2 vs O4'],
            adjustment_sets_when_forward: [['c_node']],
            adjustment_sets_when_reverse: [[]],
            explanation: "Flipping 'c_node -- x_cause' changes valid backdoor adjustment sets.",
            suggested_constraint_guidance: "Document temporal_tiers between 'c_node' and 'x_cause'.",
          },
          {
            edge_key: 'a_node -- b_node',
            node_a: 'a_node',
            node_b: 'b_node',
            causes_adjustment_disagreement: false,
            causes_identifiability_disagreement: false,
            affected_orientation_pairs: [],
            adjustment_sets_when_forward: [[], ['c_node']],
            adjustment_sets_when_reverse: [[], ['c_node']],
            explanation: "Orienting 'a_node -- b_node' does not cause disagreement.",
            suggested_constraint_guidance: "Optional temporal ordering between 'a_node' and 'b_node'.",
          },
        ],
        disagreement_edges: ['c_node -- x_cause'],
        constraint_guidance: ["Document temporal ordering between 'c_node' and 'x_cause' in Stage 4."],
      },
    };

    render(
      <CausalIdentificationPage
        datasets={[mockDataset]}
        discoveryResults={[mockDiscovery]}
        methods={mockMethods}
        results={[cpdagResult]}
        onIdentificationCompleted={vi.fn(async () => {})}
        onStageConstraintsForDiscovery={onStageConstraints}
      />
    );

    await user.click(screen.getByRole('tab', { name: /Adjustment Sets & Report/i }));

    const cpdagCard = screen.getByLabelText(/CPDAG Orientation Diagnostics/i);
    expect(cpdagCard).toHaveTextContent(/Admissible DAGs Evaluated: 4/i);
    expect(cpdagCard).toHaveTextContent(/O1/);
    expect(cpdagCard).toHaveTextContent(/O4/);
    expect(cpdagCard).toHaveTextContent(/∅ \(Empty Set\)/);
    expect(cpdagCard).toHaveTextContent(/Causes Disagreement/i);
    expect(cpdagCard).toHaveTextContent(/No Adjustment Impact/i);
    expect(cpdagCard).toHaveTextContent(/O1 vs O3, O2 vs O4/);

    // Refuses to stage undocumented constraint without rationale
    await user.click(screen.getByRole('button', { name: /Add Documented Constraint/i }));
    expect(screen.getByRole('alert')).toHaveTextContent(/Document a scientific or temporal rationale/i);
    expect(screen.getByRole('button', { name: /Stage in Stage 4 Discovery & Re-run/i })).toBeDisabled();

    // Documented rationale allows staging into Stage 4 Discovery without mutating the original CPDAG
    await user.type(
      screen.getByLabelText(/Scientific \/ Temporal Rationale/i),
      'c_node is measured prior to x_cause intervention assignment'
    );
    await user.click(screen.getByRole('button', { name: /Add Documented Constraint/i }));
    await user.click(screen.getByRole('button', { name: /Stage in Stage 4 Discovery & Re-run/i }));

    expect(onStageConstraints).toHaveBeenCalledTimes(1);
    expect(onStageConstraints).toHaveBeenCalledWith(
      expect.objectContaining({
        datasetId: 'ds-p5-synth',
        sourceGraphId: 'cg-c8c143b6',
        forbiddenEdges: [
          expect.objectContaining({
            source: 'x_cause',
            target: 'c_node',
            rationale: 'c_node is measured prior to x_cause intervention assignment',
          }),
        ],
      })
    );
  });
});
