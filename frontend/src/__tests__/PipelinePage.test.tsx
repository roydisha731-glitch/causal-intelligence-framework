import { render, screen, waitFor } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { beforeEach, describe, expect, it, vi } from 'vitest';
import { PipelineArchitecturePage } from '../pages/PipelineArchitecturePage';
import { cifApi } from '../services/api';
import type {
  DatasetMetadata,
  DatasetPipelineStatus,
  PipelineExecutionRun,
  PipelineStageDescriptor,
  WorkspaceStageMapping,
} from '../types/cif';

const sixStages: PipelineStageDescriptor[] = [
  {
    stage_number: 1,
    stage_id: 'data_intelligence',
    name: 'Data Intelligence',
    backend_module: 'data_input',
    backend_modules: ['data_input', 'preprocessing', 'dataset_intelligence'],
    branch: 'input_preprocessing',
    status: 'implemented',
    algorithmic_capabilities_implemented: true,
    description: 'Dataset ingestion, schema/type profiling, quality checks, and multi-domain detection.',
    internal_operations: ['Dataset ingestion', 'Schema & variable-type detection'],
    connected_workspaces: ['data_intelligence'],
    mandatory_safeguards: ['No silent categorical-to-numeric coercion'],
    legacy_stage_numbers: [1, 2],
    inputs: ['CSV / Excel / JSON'],
    outputs: ['DatasetIntelligenceProfile'],
    upstream_stages: [6],
    downstream_stages: [2, 3],
    feedback_targets: [],
    planned_phase: 'Core Operational Stage 1',
  },
  {
    stage_number: 2,
    stage_id: 'predictive_intelligence',
    name: 'Predictive Intelligence',
    backend_module: 'predictive_engine',
    backend_modules: ['predictive_engine'],
    branch: 'predictive_branch',
    status: 'implemented',
    algorithmic_capabilities_implemented: true,
    description: 'Associational classification and regression baselines.',
    internal_operations: ['Model training and validation'],
    connected_workspaces: ['predictive_causal'],
    mandatory_safeguards: ['Locked to associational_only'],
    legacy_stage_numbers: [3],
    inputs: ['Audited Dataset'],
    outputs: ['TrainedModelMetadata'],
    upstream_stages: [1],
    downstream_stages: [6],
    feedback_targets: [],
    planned_phase: 'Core Operational Stage 2',
  },
  {
    stage_number: 3,
    stage_id: 'causal_discovery',
    name: 'Causal Discovery',
    backend_module: 'causal_discovery',
    backend_modules: ['causal_discovery'],
    branch: 'causal_branch',
    status: 'implemented',
    algorithmic_capabilities_implemented: true,
    description: 'Structure discovery with temporal and domain constraints.',
    internal_operations: ['PC / GES search', 'CPDAG ambiguity assessment'],
    connected_workspaces: ['causal_discovery_identification'],
    mandatory_safeguards: ['Never silently converts CPDAG into DAG'],
    legacy_stage_numbers: [4, 5],
    inputs: ['Audited Numeric Dataset'],
    outputs: ['CandidateCausalGraph'],
    upstream_stages: [1],
    downstream_stages: [4],
    feedback_targets: [],
    planned_phase: 'Core Operational Stage 3',
  },
  {
    stage_number: 4,
    stage_id: 'causal_identification',
    name: 'Causal Identification',
    backend_module: 'causal_identification',
    backend_modules: ['causal_identification'],
    branch: 'causal_branch',
    status: 'implemented',
    algorithmic_capabilities_implemented: true,
    description: 'Formal backdoor/frontdoor/IV identifiability and refusal gating.',
    internal_operations: ['Adjustment-set identification', 'Refusal decisions'],
    connected_workspaces: ['causal_discovery_identification'],
    mandatory_safeguards: ['Never bypasses failed identification'],
    legacy_stage_numbers: [6],
    inputs: ['CandidateCausalGraph'],
    outputs: ['IdentificationResultRecord'],
    upstream_stages: [3],
    downstream_stages: [5],
    feedback_targets: [],
    planned_phase: 'Core Operational Stage 4',
  },
  {
    stage_number: 5,
    stage_id: 'causal_estimation_counterfactuals',
    name: 'Causal Estimation & Counterfactuals',
    backend_module: 'causal_estimation',
    backend_modules: ['causal_estimation', 'counterfactual_engine'],
    branch: 'causal_branch',
    status: 'implemented',
    algorithmic_capabilities_implemented: true,
    description: 'Treatment-effect estimation and DAG-only SCM interventions/counterfactuals.',
    internal_operations: ['AIPW/G-Comp/IPTW/PSM/Linear', 'SCM fitting & counterfactuals'],
    connected_workspaces: ['effect_counterfactuals'],
    mandatory_safeguards: ['Requires Stage 4 identification for estimation'],
    legacy_stage_numbers: [7, 8],
    inputs: ['Verified Stage 4 Identification'],
    outputs: ['EstimationResultRecord', 'SCMModelRecord'],
    upstream_stages: [4],
    downstream_stages: [6],
    feedback_targets: [],
    planned_phase: 'Core Operational Stage 5',
  },
  {
    stage_number: 6,
    stage_id: 'decision_evidence_monitoring',
    name: 'Decision, Evidence & Monitoring',
    backend_module: 'decision_engine',
    backend_modules: ['explainability', 'reliability', 'evidence_check', 'decision_engine', 'abstention', 'recommendations', 'monitoring'],
    branch: 'decision_output',
    status: 'implemented',
    algorithmic_capabilities_implemented: true,
    description: 'Explainability, reliability, robustness, abstention-gated recommendations, and monitoring.',
    internal_operations: ['Refutation & E-values', 'Mandatory abstention gate', 'Monitoring feedback'],
    connected_workspaces: ['explainability_reliability', 'evidence_robustness', 'decision_recommendations', 'monitoring_feedback'],
    mandatory_safeguards: ['Mandatory deterministic abstention safety gates'],
    legacy_stage_numbers: [9, 10, 11, 12, 13, 14, 15],
    inputs: ['Stage 2 Models', 'Stage 5 Estimates'],
    outputs: ['RecommendationResultRecord', 'MonitoringAlertRecord'],
    upstream_stages: [2, 5],
    downstream_stages: [],
    feedback_targets: [1],
    planned_phase: 'Core Operational Stage 6',
  },
];

const mockDatasets: DatasetMetadata[] = [
  {
    dataset_id: 'ds-6stage-01',
    name: 'Clinical Trial Cohort',
    version: '1.0.0',
    description: 'Test dataset',
    domain: {
      domain_type: 'healthcare',
      adapter_id: 'cif.domain_adapters.healthcare',
      decision_stakes: 'critical',
      regulatory_context: [],
      domain_constraints: [],
    },
    source_uri: 'data/raw/ds-6stage-01.csv',
    record_count: 200,
    features: [
      { name: 'treatment', data_type: 'binary', role: 'treatment', missing_rate: 0 },
      { name: 'outcome', data_type: 'continuous', role: 'outcome', missing_rate: 0 },
    ],
    missing_data_policy: 'flag_and_preserve',
    provenance: { source_id: 'upload', audit_notes: [] },
  },
];

describe('PipelineArchitecturePage (6 Core Operational Stages)', () => {
  beforeEach(() => {
    vi.restoreAllMocks();
  });

  it('displays all 6 core operational stages, legacy 15-stage traceability, and Stage 6 -> Stage 1 feedback loop', () => {
    vi.spyOn(cifApi, 'getWorkspaceStageMappings').mockResolvedValue([]);
    render(<PipelineArchitecturePage stages={sixStages} />);

    expect(screen.getByText('6-Stage CIF Operational Pipeline Architecture')).toBeInTheDocument();
    expect(screen.getAllByText('Data Intelligence').length).toBeGreaterThan(0);
    expect(screen.getAllByText('Causal Identification').length).toBeGreaterThan(0);
    expect(screen.getAllByText('Decision, Evidence & Monitoring').length).toBeGreaterThan(0);
    expect(screen.getByText(/Legacy 9, 10, 11, 12, 13, 14, 15/i)).toBeInTheDocument();
    expect(screen.getByText(/↺ Stage 1/)).toBeInTheDocument();
  });

  it('shows live dependency status, invalidation warnings, and executes workspace-scoped orchestration', async () => {
    const user = userEvent.setup();
    const mappings: WorkspaceStageMapping[] = [
      {
        workspace_number: 2,
        workspace_id: 'predictive_causal',
        workspace_name: 'Predictive and Causal Intelligence',
        required_stages: [1, 2],
        optional_reused_stages: [],
        primary_stage: 2,
        legacy_stage_numbers: [3],
        description: 'Associational baselines.',
      },
    ];
    const status: DatasetPipelineStatus = {
      dataset_id: 'ds-6stage-01',
      dataset_name: 'Clinical Trial Cohort',
      dataset_version: 'raw',
      schema_hash: 'h1',
      multi_domain_detected: false,
      domain_column: null,
      stages: [
        {
          stage_number: 1,
          stage_id: 'data_intelligence',
          stage_name: 'Data Intelligence',
          status: 'completed',
          reusable_artifact_ids: ['dip-ds-6stage-01-v1'],
          latest_artifact_id: 'dip-ds-6stage-01-v1',
          upstream_invalidated: false,
          invalidation_reason: null,
          blocking_reasons: [],
          warnings: [],
          detail: 'Profile ready.',
        },
        {
          stage_number: 4,
          stage_id: 'causal_identification',
          stage_name: 'Causal Identification',
          status: 'blocked',
          reusable_artifact_ids: [],
          latest_artifact_id: 'cid-stale',
          upstream_invalidated: true,
          invalidation_reason: 'Superseded by newer graph cg-new.',
          blocking_reasons: ['Identification refused on CPDAG.'],
          warnings: [],
          detail: 'Blocked.',
        },
      ],
      workspace_readiness: { predictive_causal: 'pending' },
      evaluated_at: '2026-12-22T08:00:00Z',
    };
    const runResult: PipelineExecutionRun = {
      run_id: 'prun-abc123',
      trigger_type: 'workspace',
      target_stage: 2,
      target_workspace: 'predictive_causal',
      dataset_id: 'ds-6stage-01',
      dataset_version: 'raw',
      required_stages: [1, 2],
      overall_status: 'reused',
      steps: [],
      reused_stages: [1, 2],
      executed_stages: [],
      blocked_stages: [],
      skipped_stages: [3, 4, 5, 6],
      refusal_safeguards_enforced: true,
      started_at: '2026-12-22T08:00:00Z',
      completed_at: '2026-12-22T08:00:01Z',
    };

    vi.spyOn(cifApi, 'getWorkspaceStageMappings').mockResolvedValue(mappings);
    vi.spyOn(cifApi, 'getDatasetPipelineStatus').mockResolvedValue(status);
    const execSpy = vi.spyOn(cifApi, 'executeWorkspacePipeline').mockResolvedValue(runResult);

    render(<PipelineArchitecturePage stages={sixStages} datasets={mockDatasets} />);

    await waitFor(() => {
      expect(screen.getByText(/Superseded by newer graph cg-new/i)).toBeInTheDocument();
    });
    expect(screen.getByText(/Identification refused on CPDAG/i)).toBeInTheDocument();

    await user.click(screen.getByRole('button', { name: /Execute \/ Reuse/i }));
    await waitFor(() => {
      expect(execSpy).toHaveBeenCalledWith('predictive_causal', {
        dataset_id: 'ds-6stage-01',
        force_rerun: false,
      });
    });
    expect(screen.getByText(/Latest Run \(prun-abc123/i)).toBeInTheDocument();
    expect(screen.getByText(/Skipped: \[3, 4, 5, 6\]/i)).toBeInTheDocument();
  });
});
