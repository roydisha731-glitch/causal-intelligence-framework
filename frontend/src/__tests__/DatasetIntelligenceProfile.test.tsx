import { render, screen, waitFor } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { beforeEach, describe, expect, it, vi } from 'vitest';
import { AdaptiveGuidanceBanner } from '../components/AdaptiveGuidanceBanner';
import { DatasetsPage } from '../pages/DatasetsPage';
import { cifApi } from '../services/api';
import type {
  DatasetIntelligenceProfile,
  DatasetMetadata,
  DomainSliceResponse,
  MultiDomainComparisonReport,
} from '../types/cif';

function makeMultidomainDataset(): DatasetMetadata {
  return {
    dataset_id: 'ds-multi-01',
    name: 'Unified Multidomain Cohort',
    version: '1.0.0',
    description: 'Four-domain synthetic table',
    domain: {
      domain_type: 'healthcare',
      adapter_id: 'cif.domain_adapters.healthcare',
      decision_stakes: 'critical',
      regulatory_context: ['HIPAA'],
      domain_constraints: ['Clinician review required'],
    },
    source_uri: 'data/raw/ds-multi-01.csv',
    record_count: 1200,
    features: [
      { name: 'record_id', data_type: 'identifier', role: 'identifier', missing_rate: 0 },
      { name: 'domain', data_type: 'categorical', role: 'unassigned', missing_rate: 0 },
      { name: 'intervention', data_type: 'binary', role: 'treatment', missing_rate: 0 },
      { name: 'baseline_covariate_1', data_type: 'continuous', role: 'confounder', missing_rate: 0 },
      { name: 'followup_measure', data_type: 'continuous', role: 'unassigned', missing_rate: 0 },
      { name: 'primary_outcome', data_type: 'continuous', role: 'outcome', missing_rate: 0 },
    ],
    missing_data_policy: 'flag_and_preserve',
    provenance: { source_id: 'upload', audit_notes: [] },
  };
}

function makeProfile(version = 1): DatasetIntelligenceProfile {
  return {
    profile_id: `dip-ds-multi-01-v${version}`,
    profile_version: version,
    dataset_id: 'ds-multi-01',
    dataset_name: 'Unified Multidomain Cohort',
    dataset_version: 'raw',
    schema_hash: 'abc123',
    generated_at: '2026-12-22T07:30:00Z',
    trigger_reason: version === 1 ? 'dataset_upload' : 'user_override_confirmed',
    executive_summary:
      "'Unified Multidomain Cohort' contains 1200 records across 6 columns. Detected 4 distinct domains in column 'domain'.",
    recommended_next_steps: [
      "Extract a single-domain slice from 'domain' before running causal discovery or effect estimation.",
    ],
    quality_summary: {
      row_count: 1200,
      column_count: 6,
      total_missing_cells: 0,
      overall_missing_rate: 0,
      duplicate_row_count: 0,
      duplicate_row_rate: 0,
      constant_columns: [],
      invalid_type_columns: {},
      categorical_columns: ['domain'],
      identifier_columns: ['record_id'],
      temporal_columns: [],
      quality_warnings: [],
      raw_data_modified: false,
    },
    domain_detection: {
      declared_domain: 'healthcare',
      detected_domain: 'general',
      detection_confidence: 0.94,
      detection_uncertainty: 'low',
      detection_evidence: ["Multi-domain column 'domain' contains 4 strata."],
      user_confirmed_domain: version > 1 ? 'healthcare' : null,
      multi_domain_detected: true,
      domain_column: 'domain',
      domain_values: ['healthcare', 'education', 'finance', 'business'],
      domain_strata: [
        {
          domain_value: 'healthcare',
          canonical_domain: 'healthcare',
          row_count: 300,
          row_share: 0.25,
          missing_rate: 0,
          treatment_column: 'intervention',
          treatment_positive_rate: 0.48,
          outcome_column: 'primary_outcome',
          outcome_mean: 52.1,
          outcome_std: 8.4,
          eligible_for_standalone_analysis: true,
          warnings: [],
        },
        {
          domain_value: 'finance',
          canonical_domain: 'finance',
          row_count: 300,
          row_share: 0.25,
          missing_rate: 0,
          treatment_column: 'intervention',
          treatment_positive_rate: 0.51,
          outcome_column: 'primary_outcome',
          outcome_mean: 0.14,
          outcome_std: 0.05,
          eligible_for_standalone_analysis: true,
          warnings: [],
        },
      ],
      pooling_allowed_by_default: false,
      pooling_risk_warning:
        "Multi-domain dataset detected via column 'domain'. Pooling heterogeneous domain populations can induce Simpson's paradox.",
      cross_domain_semantic_warning:
        "Standardized column names must NOT be assumed to carry identical semantic meaning across domains.",
      heterogeneity_score: 4.12,
    },
    variables: [
      {
        name: 'domain',
        raw_dtype: 'object',
        declared_data_type: 'categorical',
        declared_role: 'unassigned',
        inferred_measurement_type: 'categorical',
        measurement_type_confidence: 0.9,
        inferred_role: 'domain_stratifier',
        role_confidence: 0.95,
        role_uncertainty: 'low',
        role_rationale: "Column 'domain' partitions the dataset into multiple distinct domains.",
        alternative_roles: ['confounder'],
        effective_measurement_type: 'categorical',
        effective_role: 'domain_stratifier',
        user_confirmed: false,
        user_override: null,
        non_null_count: 1200,
        missing_count: 0,
        missing_rate: 0,
        unique_count: 4,
        cardinality_ratio: 0.0033,
        is_constant: false,
        is_numeric_native: false,
        is_binary_01_numeric: false,
        invalid_type_count: 0,
        sample_values: ['healthcare', 'education', 'finance', 'business'],
        target_leakage_risk: false,
        target_leakage_reason: null,
        post_treatment_risk: false,
        post_treatment_reason: null,
        temporal_tier_hint: 0,
        categorical_handling_note: 'Categorical column preserved as raw labels without silent numeric conversion.',
        warnings: [],
      },
      {
        name: 'followup_measure',
        raw_dtype: 'float64',
        declared_data_type: 'continuous',
        declared_role: 'unassigned',
        inferred_measurement_type: 'continuous',
        measurement_type_confidence: 0.92,
        inferred_role: 'post_treatment',
        role_confidence: 0.75,
        role_uncertainty: 'moderate',
        role_rationale: "Name 'followup_measure' suggests measurement after treatment assignment.",
        alternative_roles: ['mediator', 'outcome'],
        effective_measurement_type: 'continuous',
        effective_role: version > 1 ? 'mediator' : 'post_treatment',
        user_confirmed: version > 1,
        user_override:
          version > 1
            ? {
                column_name: 'followup_measure',
                measurement_type: 'continuous',
                role: 'mediator',
                is_post_treatment: null,
                is_target_leakage: null,
                temporal_tier: null,
                rationale: '',
                updated_at: '2026-12-22T07:31:00Z',
              }
            : null,
        non_null_count: 1200,
        missing_count: 0,
        missing_rate: 0,
        unique_count: 250,
        cardinality_ratio: 0.2,
        is_constant: false,
        is_numeric_native: true,
        is_binary_01_numeric: false,
        invalid_type_count: 0,
        sample_values: ['33', '105'],
        target_leakage_risk: true,
        target_leakage_reason: 'Post-treatment measurement leaks post-assignment information.',
        post_treatment_risk: true,
        post_treatment_reason: 'Do not condition on post-treatment variables as baseline confounders.',
        temporal_tier_hint: 2,
        categorical_handling_note: null,
        warnings: [],
      },
    ],
    leakage_and_temporal_alerts: [
      {
        column_name: 'followup_measure',
        alert_type: 'post_treatment',
        severity: 'high',
        confidence: 0.75,
        plain_language_message:
          "'followup_measure' appears to be measured after treatment — do not control for it as a baseline confounder.",
        researcher_detail: 'Conditioning on post-treatment variables biases total effects.',
      },
    ],
    workspace_recommendations: [
      {
        workspace_number: 1,
        workspace_id: 'data_intelligence',
        workspace_name: 'Data Intelligence',
        nav_page_id: 'data_intelligence',
        readiness: 'caution',
        plain_language_summary: 'Extract a single-domain slice before causal modeling.',
        recommended_action: 'Extract a single domain slice.',
        compatible_methods: ['Data Quality Profiling', 'Domain Slice Extraction'],
        incompatible_or_blocked_methods: ['Silent categorical-to-numeric coercion'],
        prerequisites: [],
        warnings: ['Multi-domain pooling blocked by default.'],
        assumptions: ['Raw data remains immutable.'],
        researcher_diagnostics: { multi_domain_detected: true },
      },
      {
        workspace_number: 2,
        workspace_id: 'predictive_intelligence',
        workspace_name: 'Predictive and Causal Intelligence',
        nav_page_id: 'predictive_causal',
        readiness: 'caution',
        plain_language_summary: 'Ready for associational baselines with leakage exclusion.',
        recommended_action: 'Exclude followup_measure from baseline predictors.',
        compatible_methods: ['Ridge Regression', 'Random Forest Regressor'],
        incompatible_or_blocked_methods: ['Classifiers (continuous target)'],
        prerequisites: [],
        warnings: ['Exclude followup_measure.'],
        assumptions: ['Associational only.'],
        researcher_diagnostics: { trained_models_for_dataset: 0 },
      },
      {
        workspace_number: 3,
        workspace_id: 'causal_discovery_identification',
        workspace_name: 'Causal Discovery and Identification',
        nav_page_id: 'causal_discovery_identification',
        readiness: 'caution',
        plain_language_summary: 'Extract a domain slice before running PC/GES discovery.',
        recommended_action: 'Run Stage 4 on a single domain slice with temporal tiers.',
        compatible_methods: ['PC (Fisher-Z)', 'GES (BIC)'],
        incompatible_or_blocked_methods: ['Raw categorical columns'],
        prerequisites: [],
        warnings: ['Do not pool domains.'],
        assumptions: ['Candidate graphs only.'],
        researcher_diagnostics: { existing_graphs: 0 },
      },
      {
        workspace_number: 4,
        workspace_id: 'effect_counterfactuals',
        workspace_name: 'Effect Estimation and Counterfactual Analysis',
        nav_page_id: 'effect_counterfactuals',
        readiness: 'blocked',
        plain_language_summary: 'Blocked until a verified Stage 6 backdoor identification exists.',
        recommended_action: 'Complete Stage 4 and Stage 6 first.',
        compatible_methods: ['Doubly Robust AIPW', 'Mixed Linear + Logistic SCM'],
        incompatible_or_blocked_methods: [],
        prerequisites: ['Verified Stage 6 identification'],
        warnings: ['No Stage 6 identification yet.'],
        assumptions: ['SUTVA, positivity, exchangeability.'],
        researcher_diagnostics: { valid_backdoor_identifications: 0 },
      },
      {
        workspace_number: 5,
        workspace_id: 'explainability_reliability',
        workspace_name: 'Explainability and Reliability',
        nav_page_id: 'explainability_reliability',
        readiness: 'caution',
        plain_language_summary: 'Train a model or causal estimate to unlock explanations.',
        recommended_action: 'Run upstream modeling first.',
        compatible_methods: ['Distribution Shift Monitoring'],
        incompatible_or_blocked_methods: ['SHAP as causality'],
        prerequisites: [],
        warnings: [],
        assumptions: [],
        researcher_diagnostics: {},
      },
      {
        workspace_number: 6,
        workspace_id: 'evidence_robustness',
        workspace_name: 'Evidence and Robustness',
        nav_page_id: 'evidence_robustness',
        readiness: 'blocked',
        plain_language_summary: 'Blocked until a Stage 7 causal estimate exists.',
        recommended_action: 'Run Stage 7 estimation first.',
        compatible_methods: [],
        incompatible_or_blocked_methods: [],
        prerequisites: ['Stage 7 estimate'],
        warnings: [],
        assumptions: [],
        researcher_diagnostics: {},
      },
      {
        workspace_number: 7,
        workspace_id: 'decision_recommendations',
        workspace_name: 'Decision Intelligence and Recommendations',
        nav_page_id: 'decision_recommendations',
        readiness: 'blocked',
        plain_language_summary: 'Abstention required until validated causal estimates exist.',
        recommended_action: 'Complete Stages 4–11 first.',
        compatible_methods: ['Mandatory Abstention Safety Gates'],
        incompatible_or_blocked_methods: [],
        prerequisites: [],
        warnings: [],
        assumptions: [],
        researcher_diagnostics: {},
      },
      {
        workspace_number: 8,
        workspace_id: 'monitoring_feedback',
        workspace_name: 'Monitoring and Human Feedback',
        nav_page_id: 'monitoring_feedback',
        readiness: 'caution',
        plain_language_summary: 'Monitor drift separately per domain stratum.',
        recommended_action: 'Record human role feedback.',
        compatible_methods: ['Drift Monitoring'],
        incompatible_or_blocked_methods: [],
        prerequisites: [],
        warnings: [],
        assumptions: [],
        researcher_diagnostics: {},
      },
    ],
    adaptive_validation: {
      dataset_id: 'ds-multi-01',
      version_id: 'raw',
      target_workspace: null,
      overall_status: 'warning',
      can_execute_safely: true,
      checks: [
        {
          check_id: 'data_compatibility',
          check_name: 'Data Compatibility & Quality',
          status: 'warning',
          plain_language_summary: 'Multi-domain table detected; extract domain slice before causal modeling.',
          researcher_detail: 'n=1200, multi_domain=True',
          blocking_reasons: [],
          warnings: ['Pooling blocked by default.'],
        },
        {
          check_id: 'identification_assumptions',
          check_name: 'Causal Identification Assumptions',
          status: 'warning',
          plain_language_summary: 'No Stage 6 result yet; Stage 7 estimation remains refused.',
          researcher_detail: 'latest_identification=none',
          blocking_reasons: [],
          warnings: [],
        },
      ],
      limitations: ['Pooled cross-domain analysis is not equivalent to domain-specific inference.'],
      uncertainty_notes: ['Automated roles are hypotheses until confirmed.'],
      refusal_safeguards_intact: true,
      validated_at: '2026-12-22T07:30:00Z',
    },
    warnings: [],
    unresolved_assumptions: ['Automated variable roles are empirical hypotheses until user-confirmed.'],
    user_overrides:
      version > 1
        ? [
            {
              column_name: 'followup_measure',
              measurement_type: 'continuous',
              role: 'mediator',
              is_post_treatment: null,
              is_target_leakage: null,
              temporal_tier: null,
              rationale: '',
              updated_at: '2026-12-22T07:31:00Z',
            },
          ]
        : [],
    reviewer_note: '',
    provenance: { source_id: 'dataset_intelligence:ds-multi-01:raw', audit_notes: [] },
  };
}

const mockComparison: MultiDomainComparisonReport = {
  dataset_id: 'ds-multi-01',
  version_id: 'raw',
  multi_domain_detected: true,
  domain_column: 'domain',
  strata: [],
  comparison_statistically_appropriate: true,
  comparison_rationale: 'Descriptive comparison available across 2+ strata; do not pool raw populations.',
  pooling_prohibited_reason: 'Heterogeneous populations.',
  semantic_caveat: 'Shared column names do not guarantee identical semantic meaning.',
  variable_comparisons: [
    {
      variable_name: 'primary_outcome',
      measurement_type: 'continuous',
      per_domain_mean: { healthcare: 52.1, finance: 0.14 },
      per_domain_std: { healthcare: 8.4, finance: 0.05 },
      per_domain_missing_rate: { healthcare: 0, finance: 0 },
      max_standardized_mean_diff: 8.74,
      heterogeneity_flag: true,
      semantic_equivalence_assumed: false,
      interpretation_note: 'Substantial cross-domain distributional shift; do not pool.',
    },
  ],
  existing_domain_slice_datasets: [],
  generated_at: '2026-12-22T07:30:00Z',
};

describe('Dataset Intelligence Profile & Adaptive Workspace Guidance', () => {
  beforeEach(() => {
    vi.restoreAllMocks();
  });

  it('renders Dataset Intelligence Profile, anti-pooling safeguards, 8 workspaces, supports user overrides and domain slice extraction', async () => {
    const user = userEvent.setup();
    const onDatasetRegistered = vi.fn().mockResolvedValue(undefined);
    const onNavigateWorkspace = vi.fn();

    vi.spyOn(cifApi, 'getDatasetIntelligenceProfile').mockResolvedValue(makeProfile(1));
    vi.spyOn(cifApi, 'getDatasetIntelligenceVersions').mockResolvedValue([]);
    vi.spyOn(cifApi, 'compareDatasetDomains').mockResolvedValue(mockComparison);
    const saveOverrideSpy = vi
      .spyOn(cifApi, 'saveDatasetIntelligenceOverrides')
      .mockResolvedValue(makeProfile(2));
    const sliceResp: DomainSliceResponse = {
      parent_dataset_id: 'ds-multi-01',
      child_dataset_id: 'ds-hc-slice',
      domain_column: 'domain',
      domain_value: 'healthcare',
      resolved_domain_type: 'healthcare',
      row_count: 300,
      column_count: 6,
      raw_storage_path: 'data/raw/ds-hc-slice.csv',
      already_existed: false,
      provenance: { source_id: 'slice', audit_notes: [] },
    };
    const extractSpy = vi
      .spyOn(cifApi, 'extractDatasetDomainSlice')
      .mockResolvedValue(sliceResp);

    render(
      <DatasetsPage
        datasets={[makeMultidomainDataset()]}
        selectedDomain="healthcare"
        onDatasetRegistered={onDatasetRegistered}
        onNavigateWorkspace={onNavigateWorkspace}
      />
    );

    // Open Dataset Intelligence Profile tab
    await user.click(screen.getByRole('tab', { name: /Dataset Intelligence Profile/i }));

    await waitFor(() => {
      expect(screen.getByText(/Anti-Pooling Safeguard:/i)).toBeInTheDocument();
    });

    expect(screen.getByText(/Semantic Non-Equivalence Warning:/i)).toBeInTheDocument();
    expect(screen.getByText(/Adaptive Workflow Orchestration \(All 8 CIF Workspaces\)/i)).toBeInTheDocument();
    expect(screen.getByText(/4\. Effect Estimation and Counterfactual Analysis/i)).toBeInTheDocument();
    expect(screen.getByText(/Preserved Raw \(No Silent Coercion\)/i)).toBeInTheDocument();

    // Expand researcher cross-domain comparison diagnostics
    await user.click(screen.getByRole('button', { name: /Researcher Diagnostics: Cross-Domain Heterogeneity/i }));
    expect(screen.getAllByText(/primary_outcome/i).length).toBeGreaterThanOrEqual(1);
    expect(screen.getByText('8.74')).toBeInTheDocument();

    // Modify a variable's role and save confirmed classification override
    const roleSelect = screen.getByLabelText('Role for followup_measure');
    await user.selectOptions(roleSelect, 'mediator');
    await user.click(screen.getByRole('button', { name: /Save Confirmed Classifications/i }));

    await waitFor(() => {
      expect(saveOverrideSpy).toHaveBeenCalledTimes(1);
    });
    expect(screen.getByText(/Saved confirmed classifications as Profile v2/i)).toBeInTheDocument();

    // Extract single-domain slice
    await user.click(screen.getByRole('button', { name: /Extract 'healthcare' Slice/i }));
    await waitFor(() => {
      expect(extractSpy).toHaveBeenCalledWith('ds-multi-01', {
        domain_value: 'healthcare',
        domain_column: 'domain',
      });
    });
    expect(screen.getByText(/Created provenance-linked domain slice ds-hc-slice/i)).toBeInTheDocument();
  });

  it('renders AdaptiveGuidanceBanner inside downstream workspaces with expandable researcher diagnostics', async () => {
    const user = userEvent.setup();
    vi.spyOn(cifApi, 'getDatasetIntelligenceProfile').mockResolvedValue(makeProfile(1));

    render(
      <AdaptiveGuidanceBanner
        datasetId="ds-multi-01"
        workspaceId="causal_discovery_identification"
      />
    );

    await waitFor(() => {
      expect(screen.getByTestId('adaptive-guidance-causal_discovery_identification')).toBeInTheDocument();
    });
    expect(screen.getByText(/Multi-Domain Guard:/i)).toBeInTheDocument();

    await user.click(screen.getByRole('button', { name: /Researcher Diagnostics/i }));
    expect(screen.getByText(/PC \(Fisher-Z\)/i)).toBeInTheDocument();
  });
});
