import { render, screen, waitFor } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { afterEach, describe, expect, it, vi } from 'vitest';
import { ExplainabilityPage } from '../pages/ExplainabilityPage';
import { cifApi } from '../services/api';
import type {
  CounterfactualRunSummary,
  DiscoveryResultRecord,
  EstimationResultRecord,
  ExplainabilityMethodDescriptor,
  ExplanationResultRecord,
  ExplanationSummary,
  IdentificationResultRecord,
  SCMModelRecord,
  TrainedModelMetadata,
} from '../types/cif';

const mockMethods: ExplainabilityMethodDescriptor[] = [
  {
    method_id: 'permutation_importance',
    display_name: 'Permutation Feature Importance',
    category: 'predictive_associational',
    scope: 'global',
    supported_model_families: ['all'],
    assumptions: ['Features evaluated by marginal shuffling'],
    limitations: ['Distorted under correlated features'],
    produces_causal_evidence: false,
    library_stack: ['scikit-learn'],
  },
  {
    method_id: 'scm_pathway_decomposition',
    display_name: 'Linear SCM Pathway Decomposition',
    category: 'causal_structural',
    scope: 'structural',
    supported_model_families: ['linear_additive_noise_scm'],
    assumptions: ['Linear additive noise'],
    limitations: ['Assumption dependent'],
    produces_causal_evidence: true,
    library_stack: ['networkx'],
  },
];

const mockModels: TrainedModelMetadata[] = [
  {
    model_id: 'mdl-lin-1',
    model_name: 'Synthetic Linear Regressor',
    model_version: 'v1',
    dataset_id: 'ds-1',
    dataset_version: 'raw',
    domain_type: 'business',
    task_type: 'regression',
    algorithm: 'linear_regression',
    algorithm_display_name: 'Linear Regression',
    target_column: 'Y',
    feature_columns: ['x_a', 'x_b'],
    class_labels: [],
    hyperparameters: {},
    split: { test_size: 0.2, validation_size: 0.15, random_seed: 42, stratify: false },
    preprocessing: {
      numeric_imputation: 'none',
      categorical_imputation: 'none',
      numeric_scaling: 'standard',
      categorical_encoding: 'one_hot',
    },
    split_sizes: { train: 130, validation: 30, test: 40 },
    training_duration_ms: 12.5,
    created_at: '2026-12-18T12:00:00Z',
    artifact_path: 'models/mdl-lin-1.joblib',
    epistemic_status: 'associational_only',
    epistemic_disclaimer: 'Associational only',
    notes: '',
  } as unknown as TrainedModelMetadata,
];

const mockDiscoveryResults = [
  {
    result_id: 'cd-1',
    graph_id: 'cg-1',
    dataset_id: 'ds-1',
    algorithm: 'pc',
  },
] as unknown as DiscoveryResultRecord[];

const mockIdentifications = [
  {
    identification_id: 'cid-1',
    treatment: 'T',
    outcome: 'Y',
    method: 'backdoor',
  },
] as unknown as IdentificationResultRecord[];

const mockEstimations = [
  {
    estimation_id: 'cest-1',
    estimator: 'outcome_regression_g_computation',
    treatment: 'T',
    outcome: 'Y',
  },
] as unknown as EstimationResultRecord[];

const mockScms = [
  {
    scm_id: 'scm-1',
    topological_order: ['Z', 'T', 'M', 'Y'],
  },
] as unknown as SCMModelRecord[];

const mockCfRuns: CounterfactualRunSummary[] = [
  {
    run_id: 'cint-1',
    run_type: 'intervention',
    scm_id: 'scm-1',
    dataset_id: 'ds-1',
    graph_id: 'cg-1',
    target_outcome: 'Y',
    interventions: { T: 1 },
    status: 'completed_under_assumptions',
    effect_summary: 4.2,
    extrapolation_detected: false,
    executed_at: '2026-12-18T12:00:00Z',
  },
  {
    run_id: 'ccf-1',
    run_type: 'counterfactual',
    scm_id: 'scm-1',
    dataset_id: 'ds-1',
    graph_id: 'cg-1',
    target_outcome: 'Y',
    interventions: { T: 2 },
    status: 'completed_under_assumptions',
    effect_summary: 4.2,
    extrapolation_detected: false,
    executed_at: '2026-12-18T12:01:00Z',
  },
];

const mockHistory: ExplanationSummary[] = [
  {
    explanation_id: 'exp-pred-1',
    explanation_type: 'predictive_global',
    method: 'permutation_importance',
    status: 'qualified_with_warnings',
    is_causal_claim: false,
    epistemic_status: 'associational_only',
    dataset_id: 'ds-1',
    source_artifact_id: 'mdl-lin-1',
    summary: 'Global associational permutation importance',
    executed_at: '2026-12-18T12:02:00Z',
  },
];

const buildMockExplanation = (overrides: Partial<ExplanationResultRecord>): ExplanationResultRecord => ({
  explanation_id: 'exp-new-1',
  explanation_type: 'predictive_global',
  method: 'permutation_importance',
  method_display_name: 'Permutation Feature Importance',
  status: 'qualified_with_warnings',
  dataset_id: 'ds-1',
  dataset_schema_hash: 'hash1',
  model_id: 'mdl-lin-1',
  prediction_id: null,
  graph_id: null,
  graph_structure_type: null,
  identification_id: null,
  estimation_id: null,
  scm_id: null,
  counterfactual_run_id: null,
  is_causal_claim: false,
  epistemic_status: 'associational_only',
  epistemic_disclaimer: 'Associational predictive explanation only; NOT causal.',
  association_vs_causation_notice: 'Feature importance is not causation.',
  summary: 'Top associational feature: x_a',
  feature_attributions: [
    {
      feature: 'x_a',
      attribution_value: 0.85,
      abs_attribution: 0.85,
      std_error: 0.04,
      rank: 1,
      direction: 'positive',
      transformed_terms: ['num__x_a'],
    },
  ],
  baseline_value: null,
  predicted_value: null,
  prediction_target: 'Y',
  pathways: [],
  structured_breakdown: { model_algorithm: 'linear_regression' },
  assumptions: [],
  warnings: ['Detected 1 highly correlated feature pair(s) (x_a~x_b).'],
  limitations: ['Associational only'],
  diagnostics: {
    correlated_feature_pairs: [{ feature_a: 'x_a', feature_b: 'x_b', pearson_r: 0.98 }],
    attribution_stability_warnings: ['Correlated predictors detected.'],
    additivity_check_error: null,
    graph_unresolved_edge_count: 0,
    assumption_gaps: [],
    quality_notes: [],
  },
  uncertainty: {
    statistical_uncertainty_note: 'Finite-sample variance',
    model_uncertainty_note: 'Model specific',
    identification_uncertainty_note: 'Zero causal identification',
    structural_uncertainty_note: 'Not structural',
    data_limitations: [],
    method_limitations: [],
    reliability_engine_notice: 'Stage 10 Reliability Engine remains unimplemented.',
  },
  reference_data_summary: {},
  provenance: { model_id: 'mdl-lin-1' },
  random_seed: 42,
  library_versions: { scikit_learn: '1.10.0' },
  execution_duration_ms: 11.4,
  executed_at: '2026-12-18T12:05:00Z',
  storage_path: 'experiments/runs/explainability/exp-new-1/result.json',
  ...overrides,
});

describe('Phase 7 ExplainabilityPage workspace', () => {
  afterEach(() => {
    vi.restoreAllMocks();
  });

  it('submits predictive global explanation and displays associational epistemic warning', async () => {
    const user = userEvent.setup();
    const onDataUpdated = vi.fn().mockResolvedValue(undefined);
    const spy = vi
      .spyOn(cifApi, 'explainPredictiveGlobal')
      .mockResolvedValue(buildMockExplanation({}));

    render(
      <ExplainabilityPage
        methods={mockMethods}
        models={mockModels}
        discoveryResults={mockDiscoveryResults}
        identifications={mockIdentifications}
        estimations={mockEstimations}
        scms={mockScms}
        counterfactualRuns={mockCfRuns}
        history={mockHistory}
        onDataUpdated={onDataUpdated}
      />
    );

    expect(screen.getByText('Explainability Engine')).toBeInTheDocument();
    await user.click(screen.getByRole('button', { name: 'Run Predictive Explanation' }));

    await waitFor(() => {
      expect(spy).toHaveBeenCalledWith({
        model_id: 'mdl-lin-1',
        method: 'permutation_importance',
        random_seed: 42,
      });
    });

    expect(await screen.findByText('ASSOCIATIONAL ONLY (NOT CAUSAL)')).toBeInTheDocument();
    expect(screen.getByText(/Detected 1 highly correlated feature pair/i)).toBeInTheDocument();
    expect(onDataUpdated).toHaveBeenCalled();
  });

  it('explains SCM pathways, mediation, interventions, counterfactuals with redaction, and displays refusal errors', async () => {
    const user = userEvent.setup();
    const onDataUpdated = vi.fn().mockResolvedValue(undefined);

    const pathwaySpy = vi.spyOn(cifApi, 'explainCausalPathways').mockResolvedValue(
      buildMockExplanation({
        explanation_id: 'exp-pw-1',
        explanation_type: 'causal_pathways',
        method: 'scm_pathway_decomposition',
        method_display_name: 'Linear SCM Pathway Decomposition',
        is_causal_claim: true,
        epistemic_status: 'causal_hypothesized',
        feature_attributions: [],
        pathways: [
          {
            path_id: 'scm-path-1',
            nodes: ['T', 'Y'],
            path_display: 'T -> Y',
            pathway_type: 'direct',
            edge_coefficients: [1.2],
            path_contribution: 1.2,
            is_fully_directed: true,
            note: 'Direct linear coefficient',
          },
          {
            path_id: 'scm-path-2',
            nodes: ['T', 'M', 'Y'],
            path_display: 'T -> M -> Y',
            pathway_type: 'indirect_mediated',
            edge_coefficients: [1.5, 2.0],
            path_contribution: 3.0,
            is_fully_directed: true,
            note: 'Mediated path product',
          },
        ],
        structured_breakdown: {
          direct_effect_linear_scm: 1.2,
          indirect_effect_linear_scm: 3.0,
          total_effect_linear_scm: 4.2,
        },
        warnings: [],
      })
    );

    const cfSpy = vi.spyOn(cifApi, 'explainCounterfactual').mockResolvedValue(
      buildMockExplanation({
        explanation_id: 'exp-cf-1',
        explanation_type: 'counterfactual',
        method: 'counterfactual_abduction_explanation',
        method_display_name: 'Individual Counterfactual Abduction-Action-Prediction Explanation',
        is_causal_claim: true,
        epistemic_status: 'causal_estimated_unverified',
        feature_attributions: [],
        warnings: ['Factual reconstruction error is 0.00e+00; MUST NOT be interpreted as certainty.'],
      })
    );

    const refusedSpy = vi
      .spyOn(cifApi, 'explainCausalGraph')
      .mockRejectedValue(new Error('Graph cg-1 is cyclic_invalid and refused.'));

    render(
      <ExplainabilityPage
        methods={mockMethods}
        models={mockModels}
        discoveryResults={mockDiscoveryResults}
        identifications={mockIdentifications}
        estimations={mockEstimations}
        scms={mockScms}
        counterfactualRuns={mockCfRuns}
        history={mockHistory}
        onDataUpdated={onDataUpdated}
      />
    );

    // 1. Pathway tab
    await user.click(screen.getByRole('tab', { name: /SCM Pathways/i }));
    await user.type(screen.getByLabelText('SCM Treatment'), 'T');
    await user.type(screen.getByLabelText('SCM Outcome'), 'Y');
    await user.click(screen.getByRole('button', { name: 'Decompose SCM Pathways' }));

    await waitFor(() => {
      expect(pathwaySpy).toHaveBeenCalledWith({
        scm_id: 'scm-1',
        treatment: 'T',
        outcome: 'Y',
      });
    });
    expect(await screen.findByText('T -> M -> Y')).toBeInTheDocument();

    // 2. Interventions & Counterfactuals tab (redaction checkbox defaults to true)
    await user.click(screen.getByRole('tab', { name: /Interventions & Counterfactuals/i }));
    await user.click(screen.getByRole('button', { name: 'Explain Individual Counterfactual' }));
    await waitFor(() => {
      expect(cfSpy).toHaveBeenCalledWith('ccf-1', true);
    });
    expect(await screen.findByText(/MUST NOT be interpreted as certainty/i)).toBeInTheDocument();

    // 3. Causal graph refusal alert display
    await user.click(screen.getByRole('tab', { name: /Graph, Identification & Effects/i }));
    await user.click(screen.getByRole('button', { name: 'Explain Candidate Graph' }));
    await waitFor(() => {
      expect(refusedSpy).toHaveBeenCalled();
    });
    expect(await screen.findByRole('alert')).toHaveTextContent(/cyclic_invalid/i);
  });
});
