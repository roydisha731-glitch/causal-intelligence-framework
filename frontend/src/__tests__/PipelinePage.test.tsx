import { render, screen } from '@testing-library/react';
import { describe, expect, it } from 'vitest';
import { PipelineArchitecturePage } from '../pages/PipelineArchitecturePage';
import type { PipelineStageDescriptor } from '../types/cif';

const all15Stages: PipelineStageDescriptor[] = [
  'Multi-Source Data Input',
  'Data Quality and Preprocessing',
  'Predictive Intelligence Engine',
  'Causal Knowledge and Discovery Engine',
  'Causal Graph / Structural Causal Model',
  'Causal Identification',
  'Causal Effect Estimation',
  'Counterfactual and Intervention Engine',
  'Explainability Engine',
  'Reliability and Uncertainty Evaluation',
  'Evidence and Robustness Check',
  'Decision Intelligence Engine',
  'Abstain / Request More Evidence',
  'Explainable Decision Recommendations',
  'Human Feedback and Monitoring',
].map((name, idx) => ({
  stage_number: idx + 1,
  stage_id: `stage_${idx + 1}`,
  name,
  backend_module: idx === 14 ? 'monitoring' : 'decision_engine',
  branch: idx < 2 ? 'input_preprocessing' : idx === 2 ? 'predictive_branch' : idx < 8 ? 'causal_branch' : idx < 11 ? 'integration_evaluation' : idx < 14 ? 'decision_output' : 'feedback_monitoring',
  status: 'interface_only',
  algorithmic_capabilities_implemented: false,
  description: `Description for ${name}`,
  inputs: ['Input Contract'],
  outputs: ['Output Contract'],
  upstream_stages: idx === 0 ? [] : [idx],
  downstream_stages: idx === 14 ? [] : [idx + 2],
  feedback_targets: idx === 14 ? [2] : [],
  planned_phase: 'Phase 2',
}));

describe('PipelineArchitecturePage', () => {
  it('displays all 15 CIF pipeline stages and the Stage 15 -> Stage 2 feedback loop indicator', () => {
    render(<PipelineArchitecturePage stages={all15Stages} />);

    expect(screen.getByText('15-Stage CIF Pipeline Architecture')).toBeInTheDocument();
    expect(screen.getAllByText('Multi-Source Data Input').length).toBeGreaterThan(0);
    expect(screen.getAllByText('Abstain / Request More Evidence').length).toBeGreaterThan(0);
    expect(screen.getAllByText('Human Feedback and Monitoring').length).toBeGreaterThan(0);
    expect(screen.getByText(/↺ Stage 2/)).toBeInTheDocument();
  });
});
