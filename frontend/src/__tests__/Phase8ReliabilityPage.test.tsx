import { render, screen, waitFor } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { afterEach, describe, expect, it, vi } from 'vitest';
import { ReliabilityPage } from '../pages/ReliabilityPage';
import { cifApi } from '../services/api';
import type {
  CounterfactualRunSummary,
  DatasetMetadata,
  EstimationResultRecord,
  IdentificationResultRecord,
  ReliabilityMethodDescriptor,
  ReliabilityResultRecord,
  ReliabilitySummary,
  SCMModelRecord,
  TrainedModelMetadata,
} from '../types/cif';

const mockMethods: ReliabilityMethodDescriptor[] = [
  {
    method_id: 'classification_calibration_diagnostics',
    display_name: 'Classification Calibration Diagnostics',
    category: 'calibration',
    assumptions: ['Held-out labels'],
    limitations: ['Associational only'],
    outputs_summary: ['ECE', 'Brier'],
    library_stack: ['scikit-learn'],
  },
];

const mockDatasets = [
  { dataset_id: 'ds-ref', name: 'Reference Fixture' },
  { dataset_id: 'ds-eval', name: 'Shifted Fixture' },
] as unknown as DatasetMetadata[];

const mockModels = [
  {
    model_id: 'mdl-1',
    model_name: 'LR Baseline',
    algorithm: 'logistic_regression',
  },
] as unknown as TrainedModelMetadata[];

const mockIdentifications = [
  { identification_id: 'cid-1', treatment: 'T', outcome: 'Y', method: 'backdoor' },
] as unknown as IdentificationResultRecord[];

const mockEstimations = [
  { estimation_id: 'cest-1', estimator: 'iptw', treatment: 'T', outcome: 'Y' },
] as unknown as EstimationResultRecord[];

const mockScms = [
  { scm_id: 'scm-1', topological_order: ['Z', 'T', 'Y'] },
] as unknown as SCMModelRecord[];

const mockRuns: CounterfactualRunSummary[] = [
  {
    run_id: 'ccf-1',
    run_type: 'counterfactual',
    scm_id: 'scm-1',
    dataset_id: 'ds-ref',
    graph_id: 'cg-1',
    target_outcome: 'Y',
    interventions: { T: 1.0 },
    status: 'completed_under_assumptions',
    effect_summary: 2.0,
    extrapolation_detected: false,
    executed_at: '2026-12-18T14:00:00Z',
  },
];

const mockHistory: ReliabilitySummary[] = [
  {
    reliability_id: 'rel-hist-1',
    evaluation_type: 'predictive_calibration',
    overall_status: 'reliable_with_caveats',
    epistemic_status: 'associational_only',
    source_artifact_id: 'mdl-1',
    critical_failure_count: 0,
    warning_count: 1,
    summary: 'Raw ECE=0.04',
    evaluated_at: '2026-12-18T14:00:00Z',
  },
];

const buildMockResult = (overrides: Partial<ReliabilityResultRecord>): ReliabilityResultRecord => ({
  reliability_id: 'rel-new-1',
  evaluation_type: 'predictive_calibration',
  methods_used: ['classification_calibration_diagnostics', 'integrated_reliability_gate'],
  overall_status: 'reliable_within_evaluated_scope',
  gate_decision_rule: 'Worst-case precedence rule (zero hidden weights).',
  dataset_ids: ['ds-ref'],
  model_id: 'mdl-1',
  identification_id: null,
  estimation_id: null,
  scm_id: null,
  counterfactual_run_id: null,
  epistemic_status: 'associational_only',
  epistemic_disclaimer: 'Calibration is associational only and never implies causal validity.',
  summary: 'Calibration evaluation: raw ECE=0.032',
  findings: [
    {
      dimension: 'predictive_calibration',
      status: 'reliable_within_evaluated_scope',
      evidence: { raw_ece: 0.032 },
      threshold_or_criterion: 'ECE <= 0.05',
      reason: 'Probability calibration within threshold on evaluated split.',
      severity: 'info',
      limitations: ['Calibration != causality'],
      recommended_additional_evidence: [],
    },
  ],
  uncertainty_decomposition: {
    components: [
      {
        component: 'statistical',
        evaluated: true,
        available: true,
        quantified_or_qualitative: 'quantified',
        method_used: 'classification_calibration_diagnostics',
        available_evidence: 'n=100',
        result_summary: 'ECE=0.032',
        numeric_estimate: 0.032,
        limitations: [],
      },
      {
        component: 'identification',
        evaluated: false,
        available: false,
        quantified_or_qualitative: 'unavailable',
        method_used: null,
        available_evidence: 'Not evaluated',
        result_summary: 'Unavailable',
        numeric_estimate: null,
        limitations: [],
      },
    ],
    no_arbitrary_aggregation_notice:
      'All 7 uncertainty dimensions are reported separately without arbitrary score collapsing.',
  },
  predictive_metrics: null,
  calibration_metrics: {
    raw_calibration: {
      ece: 0.032,
      brier_score: 0.14,
      reliability_diagram: [
        { bin_index: 0, bin_lower: 0, bin_upper: 0.5, count: 50, mean_predicted_probability: 0.25, empirical_positive_rate: 0.24, abs_calibration_gap: 0.01 },
      ],
    },
  },
  predictive_uncertainty: null,
  causal_reliability: null,
  scm_reliability: null,
  counterfactual_reliability: null,
  distribution_shift: null,
  warnings: [],
  limitations: ['Calibration never implies causality'],
  diagnostics: {
    dimensions_evaluated: ['predictive_calibration'],
    dimensions_not_evaluated: [],
    critical_failure_count: 0,
    warning_count: 0,
    missing_evidence_flags: [],
    abstention_signals: [],
    quality_notes: [],
  },
  thresholds_used: {},
  configuration: {},
  provenance: { model_id: 'mdl-1' },
  random_seed: 42,
  library_versions: {},
  cif_phase: 'Phase 8 - Reliability & Uncertainty Evaluation',
  cif_stage: 10,
  execution_duration_ms: 14.2,
  evaluated_at: '2026-12-18T14:05:00Z',
  storage_path: 'experiments/runs/reliability/rel-new-1/result.json',
  ...overrides,
});

describe('Phase 8 ReliabilityPage workspace', () => {
  afterEach(() => {
    vi.restoreAllMocks();
  });

  it('runs calibration evaluation and renders gate findings and 7-way uncertainty decomposition', async () => {
    const user = userEvent.setup();
    const onDataUpdated = vi.fn().mockResolvedValue(undefined);
    const calSpy = vi
      .spyOn(cifApi, 'evaluatePredictiveCalibration')
      .mockResolvedValue(buildMockResult({}));

    render(
      <ReliabilityPage
        methods={mockMethods}
        datasets={mockDatasets}
        models={mockModels}
        identifications={mockIdentifications}
        estimations={mockEstimations}
        scms={mockScms}
        counterfactualRuns={mockRuns}
        history={mockHistory}
        onDataUpdated={onDataUpdated}
      />
    );

    expect(screen.getByText('Reliability & Uncertainty Evaluation')).toBeInTheDocument();
    await user.click(screen.getByRole('button', { name: 'Run Calibration Evaluation' }));

    await waitFor(() => {
      expect(calSpy).toHaveBeenCalledWith({
        model_id: 'mdl-1',
        calibration_method: 'none_evaluate_only',
        n_bins: 10,
        random_seed: 42,
      });
    });

    expect(await screen.findByText(/7-Way Separated Uncertainty Decomposition/i)).toBeInTheDocument();
    expect(screen.getAllByText('reliable_within_evaluated_scope').length).toBeGreaterThan(0);
    expect(onDataUpdated).toHaveBeenCalled();
  });

  it('runs causal audit, distribution shift, and surfaces refusal alerts cleanly', async () => {
    const user = userEvent.setup();
    const onDataUpdated = vi.fn().mockResolvedValue(undefined);

    const causalSpy = vi.spyOn(cifApi, 'evaluateCausalReliability').mockResolvedValue(
      buildMockResult({
        reliability_id: 'rel-causal-1',
        evaluation_type: 'causal_reliability',
        overall_status: 'unreliable',
        epistemic_status: 'abstained',
        findings: [
          {
            dimension: 'causal_overlap_positivity',
            status: 'unreliable',
            evidence: { share_outside_common_support: 0.45 },
            threshold_or_criterion: 'outside_support <= 0.20',
            reason: 'Severe positivity failure.',
            severity: 'critical',
            limitations: [],
            recommended_additional_evidence: [],
          },
        ],
      })
    );

    const shiftSpy = vi
      .spyOn(cifApi, 'evaluateDistributionShift')
      .mockRejectedValue(new Error('Datasets share zero common columns.'));

    render(
      <ReliabilityPage
        methods={mockMethods}
        datasets={mockDatasets}
        models={mockModels}
        identifications={mockIdentifications}
        estimations={mockEstimations}
        scms={mockScms}
        counterfactualRuns={mockRuns}
        history={mockHistory}
        onDataUpdated={onDataUpdated}
      />
    );

    await user.click(screen.getByRole('tab', { name: /Causal Reliability/i }));
    await user.click(screen.getByRole('button', { name: 'Run Causal Reliability Audit' }));
    await waitFor(() => {
      expect(causalSpy).toHaveBeenCalled();
    });
    expect(await screen.findByText('Severe positivity failure.')).toBeInTheDocument();

    await user.click(screen.getByRole('tab', { name: /Distribution Shift/i }));
    await user.click(screen.getByRole('button', { name: 'Run Distribution Shift Audit' }));
    await waitFor(() => {
      expect(shiftSpy).toHaveBeenCalled();
    });
    expect(await screen.findByRole('alert')).toHaveTextContent(/zero common columns/i);
  });
});
