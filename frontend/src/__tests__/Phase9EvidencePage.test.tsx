import { render, screen, waitFor } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { afterEach, describe, expect, it, vi } from 'vitest';
import { EvidencePage } from '../pages/EvidencePage';
import { cifApi } from '../services/api';
import type {
  DatasetMetadata,
  DiscoveryResultRecord,
  EstimationResultRecord,
  EvidenceMethodDescriptor,
  EvidenceResultRecord,
  EvidenceSummary,
  IdentificationResultRecord,
  ReliabilitySummary,
} from '../types/cif';

const mockMethods: EvidenceMethodDescriptor[] = [
  {
    method_id: 'random_common_cause_refutation',
    display_name: 'Random Common Cause Refutation',
    category: 'refutation',
    assumptions: ['Independent noise covariate should not shift estimate'],
    limitations: ['Passing never proves absence of confounding'],
    outputs_summary: ['perturbed_ate_mean', 'abs_difference'],
    library_stack: ['numpy', 'statsmodels'],
  },
  {
    method_id: 'partial_r2_ovb_sensitivity',
    display_name: 'Cinelli-Hazlett Partial R2 Sensitivity',
    category: 'sensitivity',
    assumptions: ['Linear omitted-variable bias formulation'],
    limitations: ['Hypothetical sensitivity only'],
    outputs_summary: ['RV_q', 'contour_grid'],
    library_stack: ['scipy', 'numpy'],
  },
];

const mockDatasets = [
  { dataset_id: 'ds-ev-1', name: 'Synthetic Causal Fixture' },
] as unknown as DatasetMetadata[];

const mockDiscovery = [
  {
    result_id: 'cd-1',
    candidate_graph: { graph_id: 'cg-1', structure_type: 'cpdag' },
  },
] as unknown as DiscoveryResultRecord[];

const mockIdentifications = [
  {
    identification_id: 'cid-1',
    status: 'identifiable_under_assumptions',
    treatment: 'treatment',
    outcome: 'outcome',
  },
] as unknown as IdentificationResultRecord[];

const mockEstimations = [
  {
    estimation_id: 'cest-1',
    estimator: 'linear_adjustment',
    treatment: 'treatment',
    outcome: 'outcome',
    ate: { estimate: 2.01 },
  },
  {
    estimation_id: 'cest-2',
    estimator: 'doubly_robust_aipw',
    treatment: 'treatment',
    outcome: 'outcome',
    ate: { estimate: 1.97 },
  },
] as unknown as EstimationResultRecord[];

const mockReliabilityHistory: ReliabilitySummary[] = [
  {
    reliability_id: 'rel-1',
    evaluation_type: 'causal_reliability',
    overall_status: 'reliable_with_caveats',
    epistemic_status: 'causal_identified_under_assumptions',
    source_artifact_id: 'cest-1',
    critical_failure_count: 0,
    warning_count: 1,
    summary: 'Overlap within range',
    evaluated_at: '2026-12-19T10:00:00Z',
  },
];

const mockHistory: EvidenceSummary[] = [
  {
    evidence_id: 'ev-hist-1',
    evaluation_type: 'refutation_random_common_cause',
    overall_status: 'supports_with_caveats',
    epistemic_status: 'causal_identified_under_assumptions',
    source_artifact_id: 'cest-1',
    failed_test_count: 0,
    warning_count: 0,
    summary: 'Stable under synthetic random common cause.',
    evaluated_at: '2026-12-19T10:05:00Z',
  },
];

const buildMockEvidenceResult = (
  overrides: Partial<EvidenceResultRecord>
): EvidenceResultRecord => ({
  evidence_id: 'ev-new-1',
  evaluation_type: 'refutation_random_common_cause',
  methods_used: ['random_common_cause_refutation'],
  overall_status: 'supports_with_caveats',
  assessment_rule: 'Explicit worst-case precedence rule (zero unexplained numerical robustness score).',
  dataset_ids: ['ds-ev-1'],
  graph_id: 'cg-1',
  identification_id: 'cid-1',
  estimation_ids: ['cest-1'],
  reliability_id: null,
  scm_id: null,
  counterfactual_run_id: null,
  epistemic_status: 'causal_identified_under_assumptions',
  epistemic_disclaimer: 'Passing refutation tests never proves a causal model is correct.',
  summary: 'ATE remained stable under independent random covariate addition.',
  findings: [
    {
      dimension: 'refutation_tests',
      test_or_method: 'random_common_cause_refutation',
      input_artifact_references: ['cest-1'],
      status: 'supports_with_caveats',
      result: { abs_difference: 0.01 },
      evidence: { n_simulations: 5 },
      assumptions: ['Independent noise covariate'],
      limitations: ['Never proves absence of unmeasured confounding'],
      severity: 'info',
      interpretation: 'ATE drifted by only 0.01 under random covariate injection.',
      recommended_additional_evidence: [],
    },
  ],
  refutation_results: { perturbed_ate_mean: 2.0, abs_difference: 0.01 },
  sensitivity_results: null,
  e_value_results: null,
  rosenbaum_results: null,
  adjustment_set_robustness: null,
  estimator_robustness: null,
  graph_robustness: null,
  specification_robustness: null,
  stage10_reliability_context: null,
  tested_assumptions: ['Independent noise covariate'],
  warnings: [],
  limitations: ['Never proves unmeasured confounding is absent'],
  diagnostics: {
    dimensions_evaluated: ['refutation_tests'],
    dimensions_missing: ['unmeasured_confounding_sensitivity'],
    failed_tests: [],
    sign_flip_detected: false,
    stage10_reliability_warnings_propagated: [],
    critical_count: 0,
    warning_count: 0,
    quality_notes: [],
  },
  configuration: { random_seed: 42 },
  provenance: { estimation_id: 'cest-1' },
  random_seed: 42,
  library_versions: { numpy: '2.0' },
  cif_phase: 'Phase 9 - Evidence & Robustness Check',
  cif_stage: 11,
  execution_duration_ms: 21.5,
  evaluated_at: '2026-12-19T10:10:00Z',
  storage_path: 'experiments/runs/evidence/ev-new-1/result.json',
  ...overrides,
});

describe('Phase 9 EvidencePage workspace', () => {
  afterEach(() => {
    vi.restoreAllMocks();
  });

  it('runs random common cause refutation and displays findings, missing dimensions, and provenance', async () => {
    const user = userEvent.setup();
    const onDataUpdated = vi.fn().mockResolvedValue(undefined);
    const rccSpy = vi
      .spyOn(cifApi, 'runRandomCommonCause')
      .mockResolvedValue(buildMockEvidenceResult({}));

    render(
      <EvidencePage
        methods={mockMethods}
        datasets={mockDatasets}
        discoveryResults={mockDiscovery}
        identifications={mockIdentifications}
        estimations={mockEstimations}
        reliabilityHistory={mockReliabilityHistory}
        history={mockHistory}
        onDataUpdated={onDataUpdated}
      />
    );

    expect(screen.getByText('Evidence & Robustness')).toBeInTheDocument();
    await user.click(screen.getByRole('button', { name: 'Run Random Common Cause' }));

    await waitFor(() => {
      expect(rccSpy).toHaveBeenCalledWith({
        estimation_id: 'cest-1',
        n_simulations: 5,
        random_seed: 42,
      });
    });

    expect(await screen.findByText(/ATE drifted by only 0.01/i)).toBeInTheDocument();
    expect(screen.getByText(/unmeasured_confounding_sensitivity/i)).toBeInTheDocument();
    expect(screen.getByText(/experiments\/runs\/evidence\/ev-new-1\/result\.json/i)).toBeInTheDocument();
    expect(onDataUpdated).toHaveBeenCalled();
  });

  it('executes E-value sensitivity, estimator comparison, history inspection, and surfaces refusal alerts', async () => {
    const user = userEvent.setup();
    const onDataUpdated = vi.fn().mockResolvedValue(undefined);

    const eValSpy = vi
      .spyOn(cifApi, 'runEValueSensitivity')
      .mockRejectedValue(new Error('Risk difference requires a valid baseline_risk in (0, 1).'));

    const estSpy = vi.spyOn(cifApi, 'runEstimatorRobustness').mockResolvedValue(
      buildMockEvidenceResult({
        evidence_id: 'ev-est-comp',
        evaluation_type: 'robustness_estimators',
        overall_status: 'supports_with_caveats',
        estimator_robustness: {
          items: [
            { estimator: 'linear_adjustment', ate: 2.01, ci_lower: 1.7, ci_upper: 2.3 },
            { estimator: 'doubly_robust_aipw', ate: 1.97, ci_lower: 1.65, ci_upper: 2.29 },
          ],
        },
        findings: [
          {
            dimension: 'estimator_robustness',
            test_or_method: 'estimator_robustness_comparison',
            input_artifact_references: ['cest-1', 'cest-2'],
            status: 'supports_with_caveats',
            result: { ate_spread: 0.04 },
            evidence: {},
            assumptions: ['Shared backdoor identification assumptions'],
            limitations: ['Agreement does not prove causality'],
            severity: 'info',
            interpretation: 'Consistent direction across 2 estimators.',
            recommended_additional_evidence: [],
          },
        ],
      })
    );

    const histSpy = vi.spyOn(cifApi, 'getEvidenceResult').mockResolvedValue(
      buildMockEvidenceResult({
        evidence_id: 'ev-hist-1',
        summary: 'Loaded historical Stage 11 artifact.',
      })
    );

    render(
      <EvidencePage
        methods={mockMethods}
        datasets={mockDatasets}
        discoveryResults={mockDiscovery}
        identifications={mockIdentifications}
        estimations={mockEstimations}
        reliabilityHistory={mockReliabilityHistory}
        history={mockHistory}
        onDataUpdated={onDataUpdated}
      />
    );

    // 1. Trigger refusal alert on Sensitivity tab
    await user.click(screen.getByRole('tab', { name: /Sensitivity, E-value/i }));
    await user.click(screen.getByRole('button', { name: 'Compute E-Value Bounds' }));
    await waitFor(() => expect(eValSpy).toHaveBeenCalled());
    expect(await screen.findByRole('alert')).toHaveTextContent(/baseline_risk/i);

    // 2. Estimator robustness tab
    await user.click(screen.getByRole('tab', { name: /Adjustment & Estimators/i }));
    await user.click(screen.getByRole('button', { name: /Compare Selected Estimators/i }));
    await waitFor(() => expect(estSpy).toHaveBeenCalled());
    expect(await screen.findByText(/Consistent direction across 2 estimators/i)).toBeInTheDocument();

    // 3. History tab inspect
    await user.click(screen.getByRole('tab', { name: /History & Provenance/i }));
    await user.click(screen.getByRole('button', { name: 'Inspect' }));
    await waitFor(() => expect(histSpy).toHaveBeenCalledWith('ev-hist-1'));
    expect(await screen.findByText(/Loaded historical Stage 11 artifact/i)).toBeInTheDocument();
  });
});
