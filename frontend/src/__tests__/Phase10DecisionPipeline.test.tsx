import { render, screen, waitFor } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { afterEach, describe, expect, it, vi } from 'vitest';
import { AbstentionPage } from '../pages/AbstentionPage';
import { DecisionPage } from '../pages/DecisionPage';
import { MonitoringPage } from '../pages/MonitoringPage';
import { RecommendationsPage } from '../pages/RecommendationsPage';
import { cifApi } from '../services/api';
import type {
  AbstentionResultRecord,
  AbstentionSummary,
  DatasetMetadata,
  DecisionResultRecord,
  DecisionSummary,
  EstimationResultRecord,
  HumanFeedbackRecord,
  MonitoringRunResultRecord,
  RecommendationResultRecord,
  RecommendationSummary,
} from '../types/cif';

const mockDecisions: DecisionSummary[] = [
  {
    decision_id: 'dec-1',
    decision_problem_id: 'prob-1',
    name: 'Clinical Dosage Choice',
    domain_type: 'healthcare',
    target_outcome: 'outcome',
    preferred_option_id: 'opt_primary',
    feasible: true,
    options_count: 2,
    warning_count: 0,
    summary: 'Preferred opt_primary',
    evaluated_at: '2026-12-19T12:00:00Z',
  },
];

const mockAbstentions: AbstentionSummary[] = [
  {
    abstention_id: 'abs-1',
    decision_id: 'dec-1',
    status: 'recommendation_permitted_with_caveats',
    recommendation_permitted: true,
    blocking_gates_count: 0,
    evidence_requests_count: 0,
    summary: 'Permitted with caveats',
    evaluated_at: '2026-12-19T12:01:00Z',
  },
];

const mockRecommendations: RecommendationSummary[] = [
  {
    recommendation_id: 'rec-1',
    decision_id: 'dec-1',
    abstention_id: 'abs-1',
    domain_type: 'healthcare',
    status: 'recommended_with_caveats',
    selected_option_name: 'Standard Treatment',
    estimated_causal_effect: 2.1,
    expected_utility: 1.85,
    is_outdated: false,
    generated_at: '2026-12-19T12:02:00Z',
  },
];

describe('Phase 10 Stages 12-15 Workspaces', () => {
  afterEach(() => {
    vi.restoreAllMocks();
  });

  it('evaluates Stage 12 Decision Intelligence options and renders utility & effect table', async () => {
    const user = userEvent.setup();
    const onDataUpdated = vi.fn().mockResolvedValue(undefined);
    const spy = vi.spyOn(cifApi, 'evaluateDecision').mockResolvedValue({
      decision_id: 'dec-new',
      decision_problem_id: 'prob-1',
      name: 'Intervention Comparison Decision',
      domain_type: 'healthcare',
      target_population: 'Target study population',
      target_outcome: 'outcome',
      desired_direction: 'maximize',
      decision_horizon: '12 months',
      methods_used: ['weighted_utility'],
      epistemic_status: 'causal_identified',
      epistemic_disclaimer: 'Utility != causal proof',
      summary: 'Evaluated 2 options; top option Primary Candidate Intervention.',
      evaluated_options: [
        {
          option_id: 'opt_primary',
          name: 'Primary Candidate Intervention',
          is_baseline: false,
          intervention_variable: 'treatment',
          intervention_value: 1,
          expected_outcome: 12.1,
          baseline_outcome: 10.0,
          estimated_effect: 2.1,
          oriented_benefit: 2.1,
          effect_estimand: 'ATE',
          effect_standard_error: 0.2,
          effect_ci_lower: 1.7,
          effect_ci_upper: 2.5,
          direct_cost: 250,
          indirect_cost: null,
          total_cost: 250,
          cost_source: 'user_supplied_estimate',
          expected_harm: 0.05,
          net_benefit: 800,
          incremental_net_benefit: 800,
          cost_per_unit_improvement: 119,
          expected_utility: 1.85,
          risk_adjusted_utility: 1.85,
          utility_ci_lower: 1.45,
          utility_ci_upper: 2.25,
          mcda_score: null,
          mcda_criterion_contributions: {},
          feasible: true,
          constraint_violations: [],
          dominated_by: [],
          population_applicable: true,
          extrapolation_detected: false,
          support_warnings: [],
          source_artifact_ids: ['cest-1'],
          assumptions: [],
          rank: 1,
        },
      ],
      preferred_option_id: 'opt_primary',
      second_best_option_id: 'opt_baseline',
      baseline_option_id: 'opt_baseline',
      utility_documentation: {},
      cost_benefit_summary: {},
      mcda_summary: {},
      weight_sensitivity: [],
      optimization: {
        objective: 'maximize_expected_utility',
        feasible: true,
        selected_option_id: 'opt_primary',
        selected_option_name: 'Primary Candidate Intervention',
        objective_value: 1.85,
        feasible_option_ids: ['opt_primary'],
        infeasible_option_ids: [],
        active_constraints: [],
        infeasibility_reason: null,
        solver_method: 'exact_discrete_constrained_enumeration',
      },
      risk_summary: {},
      assumptions: [],
      warnings: [],
      limitations: [],
      diagnostics: {
        feasible_options_count: 1,
        infeasible_options_count: 0,
        missing_cost_options: [],
        missing_causal_evidence_options: [],
        extrapolation_flagged_options: [],
        population_mismatch_options: [],
        ranking_sensitive_to_weights: false,
        upstream_warnings_propagated: [],
        quality_notes: [],
      },
      evaluated_at: '2026-12-19T12:00:00Z',
      storage_path: 'experiments/runs/decisions/dec-new/result.json',
    } as DecisionResultRecord);

    render(
      <DecisionPage
        methods={[]}
        selectedDomain="healthcare"
        identifications={[]}
        estimations={[{ estimation_id: 'cest-1', estimator: 'linear_adjustment', treatment: 'treatment', outcome: 'outcome' } as unknown as EstimationResultRecord]}
        counterfactualRuns={[]}
        reliabilityHistory={[]}
        evidenceHistory={[]}
        history={mockDecisions}
        onDataUpdated={onDataUpdated}
      />
    );

    await user.click(screen.getByRole('button', { name: /Evaluate Decision Options/i }));
    await waitFor(() => expect(spy).toHaveBeenCalled());
    expect((await screen.findAllByText(/dec-new/i)).length).toBeGreaterThanOrEqual(1);
  });

  it('evaluates Stage 13 Abstention gates and renders structured evidence requests when abstaining', async () => {
    const user = userEvent.setup();
    const onDataUpdated = vi.fn().mockResolvedValue(undefined);
    vi.spyOn(cifApi, 'evaluateAbstention').mockResolvedValue({
      abstention_id: 'abs-block',
      status: 'abstain_reliability_failure',
      recommendation_permitted: false,
      precedence_rule: 'Deterministic safety precedence',
      epistemic_status: 'abstained',
      summary: 'Stage 13 ABSTAINED due to Stage 10 reliability failure.',
      baseline_vs_abstention_note: 'Abstention is distinct from baseline.',
      decision_id: 'dec-1',
      identification_id: 'cid-1',
      estimation_ids: ['cest-1'],
      reliability_id: 'rel-1',
      evidence_id: null,
      gate_evaluations: [
        {
          gate_id: 'gate_reliability_critical_failure',
          gate_category: 'reliability',
          trigger_condition: 'Stage 10 unreliable',
          threshold: '!= unreliable',
          observed_value: 'unreliable',
          severity: 'critical',
          evaluation_status: 'failed',
          blocks_recommendation: true,
          explanation: 'Critical Stage 10 positivity failure.',
          provenance: ['rel-1'],
        },
      ],
      blocking_reasons: ['Critical Stage 10 positivity failure.'],
      caveats: [],
      evidence_requests: [
        {
          request_id: 'evreq-1',
          missing_evidence: 'Improved covariate overlap',
          why_it_matters: 'Positivity violation',
          affected_gate_or_assumption: 'gate_reliability_critical_failure',
          required_data_or_validation: 'Collect additional treated/control units in overlap region.',
          target_cif_stage: 10,
          could_change_decision: true,
          non_guarantee_note: 'Data alone cannot resolve non-identifiability.',
          priority: 'high',
        },
      ],
      evaluated_at: '2026-12-19T12:01:00Z',
      storage_path: 'experiments/runs/abstention/abs-block/result.json',
    } as AbstentionResultRecord);

    render(
      <AbstentionPage
        gates={[]}
        decisions={mockDecisions}
        history={mockAbstentions}
        onDataUpdated={onDataUpdated}
      />
    );

    await user.click(screen.getByRole('button', { name: /Evaluate Abstention Safety Gates/i }));
    expect(await screen.findByText(/abstain_reliability_failure/i)).toBeInTheDocument();
    expect(screen.getByText(/Improved covariate overlap/i)).toBeInTheDocument();
  });

  it('generates Stage 14 Recommendation with 10-point explanation and runs Stage 15 Feedback & Monitoring', async () => {
    const user = userEvent.setup();
    const onDataUpdated = vi.fn().mockResolvedValue(undefined);
    vi.spyOn(cifApi, 'generateRecommendation').mockResolvedValue({
      recommendation_id: 'rec-new',
      decision_id: 'dec-1',
      decision_problem_id: 'prob-1',
      abstention_id: 'abs-1',
      domain_type: 'healthcare',
      status: 'recommended_with_caveats',
      epistemic_status: 'causal_identified',
      selected_option_id: 'opt_primary',
      selected_option_name: 'Standard Treatment',
      expected_outcome: 12.1,
      baseline_outcome: 10.0,
      estimated_causal_effect: 2.1,
      effect_ci: [1.7, 2.5],
      expected_utility: 1.85,
      cost_benefit_summary: {},
      uncertainty_summary: {},
      alternatives: [],
      tradeoffs: [],
      explanation: {
        what_is_recommended: 'Recommend Standard Treatment with human review.',
        alternatives_evaluated: '2 options evaluated.',
        why_selected_ranked_highest: 'Highest feasible expected utility.',
        supporting_causal_findings: 'ATE = 2.1 (cest-1)',
        affecting_uncertainty_estimates: 'CI [1.7, 2.5]',
        supporting_or_weakening_robustness: 'Stage 11 supports_with_caveats',
        constraints_affecting_result: 'No constraints violated.',
        tradeoffs_considered: 'Higher benefit vs $250 cost.',
        unverified_assumptions: ['Causal sufficiency'],
        what_would_change_recommendation: ['Unmeasured confounding'],
        epistemic_separation: {},
        evidence_links: [
          {
            stage_number: 7,
            stage_name: 'Causal Effect Estimation',
            artifact_id: 'cest-1',
            evidence_category: 'causal_effect_estimation',
            summary_contribution: 'ATE=2.1',
          },
        ],
        audience_summaries: {},
        non_advisory_disclaimer: 'Not automated medical advice.',
      },
      assumptions: [],
      applicability: 'Adult cohort',
      limitations: [],
      caveats: [],
      human_review_required: true,
      generated_at: '2026-12-19T12:02:00Z',
      storage_path: 'experiments/runs/recommendations/rec-new/result.json',
    } as RecommendationResultRecord);

    const { unmount } = render(
      <RecommendationsPage
        decisions={mockDecisions}
        abstentions={mockAbstentions}
        history={mockRecommendations}
        onDataUpdated={onDataUpdated}
      />
    );

    await user.click(screen.getByRole('button', { name: /Generate Explainable Recommendation/i }));
    expect(await screen.findByText(/10-Point Structured Explanation/i)).toBeInTheDocument();
    expect(screen.getAllByText(/cest-1/).length).toBeGreaterThanOrEqual(2);
    unmount();

    // Stage 15 Feedback & Monitoring
    vi.spyOn(cifApi, 'submitHumanFeedback').mockResolvedValue({
      feedback_id: 'fb-1',
      recommendation_id: 'rec-1',
      decision_id: 'dec-1',
      reviewer_id: 'domain_reviewer_01',
      original_recommended_action: 'Standard Treatment',
      original_recommendation_preserved: true,
      human_decision: 'accepted',
      modified_action: null,
      actual_decision_made: 'Standard Treatment',
      implementation_status: 'unknown',
      feedback_category: 'domain_judgment',
      written_rationale: 'Reviewed.',
      recorded_at: '2026-12-19T12:05:00Z',
      storage_path: 'experiments/runs/monitoring/fb-1/result.json',
    } as HumanFeedbackRecord);

    vi.spyOn(cifApi, 'recordObservedOutcome').mockResolvedValue({
      outcome_record_id: 'out-1',
      recommendation_id: 'rec-1',
      decision_id: 'dec-1',
      expected_outcome: 12.1,
      observed_outcome_mean: 9.5,
      outcome_deviation: -2.6,
      observed_sample_size: 100,
      implementation_rate: null,
      missingness_rate: null,
      causal_monitoring_disclaimer: 'Monitoring signal only.',
      recorded_at: '2026-12-19T12:06:00Z',
    });

    vi.spyOn(cifApi, 'runMonitoring').mockResolvedValue({
      event_id: 'mev-1',
      event_type: 'monitoring_run',
      recommendation_id: 'rec-1',
      decision_id: 'dec-1',
      summary: 'Monitoring run emitted 1 alert and created reassessment.',
      alerts_generated: [],
      distribution_shift_reliability_id: null,
      reassessment_event: null,
      stage2_feedback_signal: {
        signal_id: 'fb2-1',
        source_stage: 15,
        target_stage: 2,
        trigger_reason: 'Outcome deviation',
        affected_dataset_ids: ['ds-1'],
        recommended_stage2_actions: ['Audit Stage 2'],
        requires_human_approval: true,
        mutates_raw_data: false,
        emitted_at: '2026-12-19T12:06:00Z',
      },
      recorded_at: '2026-12-19T12:06:00Z',
    } as MonitoringRunResultRecord);

    render(
      <MonitoringPage
        datasets={[{ dataset_id: 'ds-1', name: 'Ref' } as unknown as DatasetMetadata]}
        decisions={mockDecisions}
        recommendations={mockRecommendations}
        feedbackList={[]}
        alerts={[]}
        events={[]}
        onDataUpdated={onDataUpdated}
      />
    );

    await user.click(screen.getByRole('button', { name: /Submit Human Feedback/i }));
    expect(await screen.findByText(/original recommendation preserved unchanged/i)).toBeInTheDocument();

    await user.click(screen.getByRole('button', { name: /Record Outcome & Run Monitoring/i }));
    expect(await screen.findByText(/Stage 15 → Stage 2 Controlled Feedback Trigger Emitted/i)).toBeInTheDocument();
  });

  it('inspects each historical decision by its own ID, separates chart from explanatory text, handles loading/error/empty states, and supports Close/reopen', async () => {
    const user = userEvent.setup();
    const onDataUpdated = vi.fn().mockResolvedValue(undefined);

    const makeRecord = (id: string, name: string, effect: number, util: number, feasible: boolean) =>
      ({
        decision_id: id,
        decision_problem_id: `prob-${id}`,
        name,
        domain_type: 'healthcare',
        target_population: 'Clinical cohort',
        target_outcome: 'recovery_score',
        desired_direction: 'maximize',
        decision_horizon: '30d',
        methods_used: ['weighted_utility', 'cost_benefit_analysis'],
        epistemic_status: 'causal_identified',
        epistemic_disclaimer: 'Higher utility never proves causality.',
        summary: `Historical summary for ${id}.`,
        evaluated_options: [
          {
            option_id: 'opt_baseline',
            name: 'No Intervention (Baseline)',
            is_baseline: true,
            intervention_variable: null,
            intervention_value: null,
            expected_outcome: 10,
            baseline_outcome: 10,
            estimated_effect: 0,
            oriented_benefit: 0,
            effect_estimand: 'baseline',
            effect_standard_error: 0,
            effect_ci_lower: 0,
            effect_ci_upper: 0,
            direct_cost: 0,
            indirect_cost: null,
            total_cost: 0,
            cost_source: 'measured',
            expected_harm: 0,
            net_benefit: 0,
            incremental_net_benefit: 0,
            cost_per_unit_improvement: null,
            expected_utility: 0,
            risk_adjusted_utility: 0,
            utility_ci_lower: 0,
            utility_ci_upper: 0,
            mcda_score: null,
            mcda_criterion_contributions: {},
            feasible: true,
            constraint_violations: [],
            dominated_by: [],
            population_applicable: true,
            extrapolation_detected: false,
            support_warnings: [],
            source_artifact_ids: [],
            assumptions: [],
            rank: 2,
          },
          {
            option_id: 'opt_primary',
            name: 'Primary Candidate Intervention',
            is_baseline: false,
            intervention_variable: 'treatment_received',
            intervention_value: 1,
            expected_outcome: 10 + effect,
            baseline_outcome: 10,
            estimated_effect: effect,
            oriented_benefit: effect,
            effect_estimand: 'ATE',
            effect_standard_error: 0.25,
            effect_ci_lower: effect - 0.5,
            effect_ci_upper: effect + 0.5,
            direct_cost: 250,
            indirect_cost: null,
            total_cost: 250,
            cost_source: 'user_supplied_estimate',
            expected_harm: 0.05,
            net_benefit: 900,
            incremental_net_benefit: 900,
            cost_per_unit_improvement: 100,
            expected_utility: util,
            risk_adjusted_utility: util,
            utility_ci_lower: util - 0.2,
            utility_ci_upper: util + 0.2,
            mcda_score: null,
            mcda_criterion_contributions: {},
            feasible,
            constraint_violations: feasible ? [] : ['Exceeds max budget'],
            dominated_by: [],
            population_applicable: true,
            extrapolation_detected: false,
            support_warnings: [],
            source_artifact_ids: ['cest-1'],
            assumptions: ['Assumes conditional exchangeability.'],
            rank: 1,
          },
        ],
        preferred_option_id: feasible ? 'opt_primary' : null,
        second_best_option_id: 'opt_baseline',
        baseline_option_id: 'opt_baseline',
        utility_documentation: {
          interpretation_note: 'Utility encodes stakeholder trade-offs distinct from causal validity.',
        },
        cost_benefit_summary: {
          cost_integrity_note: 'CIF never invents missing costs.',
        },
        mcda_summary: {},
        weight_sensitivity: [],
        optimization: {
          objective: 'maximize_expected_utility',
          feasible,
          selected_option_id: feasible ? 'opt_primary' : null,
          selected_option_name: feasible ? 'Primary Candidate Intervention' : null,
          objective_value: feasible ? util : null,
          feasible_option_ids: feasible ? ['opt_baseline', 'opt_primary'] : ['opt_baseline'],
          infeasible_option_ids: feasible ? [] : ['opt_primary'],
          active_constraints: ['max_budget <= 500'],
          infeasibility_reason: feasible ? null : 'Exceeds max budget',
          solver_method: 'exact_discrete_constrained_enumeration',
        },
        risk_summary: {
          risk_disclaimer: 'Intervals capture statistical uncertainty only.',
        },
        assumptions: ['Assumes candidate DAG is correctly specified.'],
        warnings: ['Requires Stage 13 abstention clearance.'],
        limitations: ['Stage 12 is not a recommendation.'],
        diagnostics: {
          feasible_options_count: feasible ? 2 : 1,
          infeasible_options_count: feasible ? 0 : 1,
          missing_cost_options: [],
          missing_causal_evidence_options: [],
          extrapolation_flagged_options: [],
          population_mismatch_options: [],
          ranking_sensitive_to_weights: false,
          upstream_warnings_propagated: [],
          quality_notes: [],
        },
        identification_id: 'cid-1',
        reliability_id: 'rel-1',
        evidence_id: 'evd-1',
        estimation_ids: ['cest-1'],
        counterfactual_run_ids: [],
        provenance: { configuration_hash: `hash-${id}` },
        evaluated_at: '2026-12-22T08:01:00Z',
        storage_path: `experiments/runs/decisions/${id}/result.json`,
      }) as DecisionResultRecord;

    const recA = makeRecord('dec-1a3810b0', 'Decision Run Alpha', 2.4, 1.85, true);
    const recB = makeRecord('dec-81fa9cf7', 'Decision Run Beta', 0.9, -0.1, false);

    let resolveDeferred!: (v: DecisionResultRecord) => void;
    const getSpy = vi
      .spyOn(cifApi, 'getDecisionResult')
      .mockImplementationOnce(
        () =>
          new Promise<DecisionResultRecord>((resolve) => {
            resolveDeferred = resolve;
          })
      )
      .mockResolvedValueOnce(recA)
      .mockRejectedValueOnce(new Error('HTTP 404: Decision record not found'));

    render(
      <DecisionPage
        methods={[]}
        selectedDomain="healthcare"
        identifications={[]}
        estimations={[]}
        counterfactualRuns={[]}
        reliabilityHistory={[]}
        evidenceHistory={[]}
        abstentionHistory={[]}
        history={[
          {
            decision_id: 'dec-1a3810b0',
            decision_problem_id: 'prob-dec-1a3810b0',
            name: 'Decision Run Alpha',
            domain_type: 'healthcare',
            target_outcome: 'recovery_score',
            preferred_option_id: 'opt_primary',
            feasible: true,
            options_count: 2,
            warning_count: 1,
            summary: 'Alpha summary',
            evaluated_at: '2026-12-22T08:01:45Z',
          },
          {
            decision_id: 'dec-81fa9cf7',
            decision_problem_id: 'prob-dec-81fa9cf7',
            name: 'Decision Run Beta',
            domain_type: 'healthcare',
            target_outcome: 'recovery_score',
            preferred_option_id: null,
            feasible: false,
            options_count: 2,
            warning_count: 1,
            summary: 'Beta summary',
            evaluated_at: '2026-12-22T08:00:47Z',
          },
        ]}
        onDataUpdated={onDataUpdated}
      />
    );

    // Click Inspect on the SECOND row (dec-81fa9cf7) — must NOT open latest (dec-1a3810b0)
    await user.click(screen.getByRole('button', { name: 'Inspect decision dec-81fa9cf7' }));
    expect(screen.getByText(/Loading immutable decision record/i)).toBeInTheDocument();
    expect(getSpy).toHaveBeenCalledWith('dec-81fa9cf7');

    // Resolve deferred fetch -> exact details for dec-81fa9cf7 appear
    resolveDeferred(recB);
    expect(await screen.findByText(/Historical summary for dec-81fa9cf7/i)).toBeInTheDocument();
    expect(screen.getByText(/Not Approved \(Infeasible\)/i)).toBeInTheDocument();
    expect(screen.getByText(/hash-dec-81fa9cf7/i)).toBeInTheDocument();

    // Chart shell and explanatory section are genuinely separate siblings (no text inside chart mount)
    const chartShell = screen.getByTestId('decision-chart-shell');
    const explainSection = screen.getByTestId('decision-explanatory-section');
    expect(chartShell.contains(explainSection)).toBe(false);
    expect(explainSection.contains(chartShell)).toBe(false);

    // Click Inspect on FIRST row (dec-1a3810b0) -> fetches dec-1a3810b0 and updates panel
    await user.click(screen.getByRole('button', { name: 'Inspect decision dec-1a3810b0' }));
    expect(await screen.findByText(/Historical summary for dec-1a3810b0/i)).toBeInTheDocument();
    expect(screen.getByText(/Stage 13 Gate: Pending \(Not Approved\)/i)).toBeInTheDocument();

    // Close details and verify panel unmounts cleanly
    await user.click(screen.getByRole('button', { name: 'Close decision details' }));
    expect(screen.queryByTestId('decision-detail-panel')).not.toBeInTheDocument();

    // Reopen on error -> visible alert without swallowing error
    await user.click(screen.getByRole('button', { name: 'Inspect decision dec-1a3810b0' }));
    expect(await screen.findByText(/Unable to load decision details:/i)).toBeInTheDocument();
    expect(screen.getByText(/Decision record not found/i)).toBeInTheDocument();
  });
});
