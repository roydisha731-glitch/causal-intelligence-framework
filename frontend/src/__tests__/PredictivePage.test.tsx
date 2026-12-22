import { render, screen, waitFor } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { afterEach, describe, expect, it, vi } from 'vitest';
import { PredictivePage } from '../pages/PredictivePage';
import type {
  AlgorithmDescriptor,
  DatasetMetadata,
  TrainedModelMetadata,
} from '../types/cif';

const sampleDataset: DatasetMetadata = {
  dataset_id: 'ds-pred-01',
  name: 'Clinical Risk Dataset',
  version: '1.0.0',
  description: 'Observed raw dataset for predictive modeling.',
  domain: {
    domain_type: 'healthcare',
    adapter_id: 'cif.domain_adapters.healthcare',
    decision_stakes: 'critical',
  },
  source_uri: 'data/raw/ds-pred-01.csv',
  record_count: 80,
  features: [
    { name: 'x1', data_type: 'continuous', role: 'confounder', missing_rate: 0 },
    { name: 'x2', data_type: 'continuous', role: 'covariate', missing_rate: 0 },
    { name: 'label', data_type: 'binary', role: 'outcome', missing_rate: 0 },
  ],
  missing_data_policy: 'flag_and_preserve',
  provenance: { source_id: 'upload:clinical.csv' },
};

const sampleAlgorithms: AlgorithmDescriptor[] = [
  {
    algorithm_id: 'logistic_regression',
    display_name: 'Logistic Regression',
    task_type: 'classification',
    supports_probabilities: true,
    default_hyperparameters: { max_iter: 1000 },
    description: 'Linear associational classifier.',
  },
  {
    algorithm_id: 'linear_regression',
    display_name: 'Linear Regression',
    task_type: 'regression',
    supports_probabilities: false,
    default_hyperparameters: { fit_intercept: true },
    description: 'OLS associational regressor.',
  },
];

const trainedModelFixture: TrainedModelMetadata = {
  model_id: 'mdl-001',
  model_version: 'v1',
  model_name: 'Logistic Regression (label) v1',
  dataset_id: 'ds-pred-01',
  dataset_version: 'raw',
  domain_type: 'healthcare',
  task_type: 'classification',
  algorithm: 'logistic_regression',
  algorithm_display_name: 'Logistic Regression',
  target_column: 'label',
  feature_columns: ['x1', 'x2'],
  feature_dtypes: { x1: 'float64', x2: 'float64' },
  numeric_features: ['x1', 'x2'],
  categorical_features: [],
  class_labels: ['negative', 'positive'],
  supports_probabilities: true,
  config: {
    dataset_id: 'ds-pred-01',
    dataset_version: 'raw',
    task_type: 'classification',
    target_column: 'label',
    feature_columns: ['x1', 'x2'],
    algorithm: 'logistic_regression',
    hyperparameters: {},
    split: { test_size: 0.2, validation_size: 0.15, random_seed: 42, stratify: true },
    preprocessing: {
      numeric_imputation: 'none',
      categorical_imputation: 'none',
      numeric_scaling: 'standard',
      categorical_encoding: 'one_hot',
    },
    model_name: null,
    notes: '',
  },
  config_hash: 'a'.repeat(64),
  split_summary: {
    total_rows: 80,
    train_rows: 52,
    validation_rows: 12,
    test_rows: 16,
    test_size_requested: 0.2,
    validation_size_requested: 0.15,
    random_seed: 42,
    stratified: true,
  },
  preprocessing_fitted_on: 'train_split_only',
  artifact_path: 'models/mdl-001/v1/model.joblib',
  training_duration_ms: 18.4,
  epistemic_status: 'associational_only',
  causal_interpretation_allowed: false,
  evaluation: {
    model_id: 'mdl-001',
    model_version: 'v1',
    task_type: 'classification',
    algorithm: 'logistic_regression',
    epistemic_status: 'associational_only',
    causal_interpretation_allowed: false,
    classification_metrics: {
      train: {
        split_name: 'train',
        sample_count: 52,
        accuracy: 0.88,
        precision: 0.87,
        recall: 0.89,
        f1_score: 0.88,
        roc_auc: 0.93,
        roc_auc_unavailable_reason: null,
        confusion_matrix: [
          [22, 4],
          [2, 24],
        ],
        class_labels: ['negative', 'positive'],
      },
      validation: {
        split_name: 'validation',
        sample_count: 12,
        accuracy: 0.8333,
        precision: 0.8333,
        recall: 0.8333,
        f1_score: 0.8333,
        roc_auc: 0.88,
        roc_auc_unavailable_reason: null,
        confusion_matrix: [
          [5, 1],
          [1, 5],
        ],
        class_labels: ['negative', 'positive'],
      },
      test: {
        split_name: 'test',
        sample_count: 16,
        accuracy: 0.875,
        precision: 0.875,
        recall: 0.875,
        f1_score: 0.875,
        roc_auc: 0.91,
        roc_auc_unavailable_reason: null,
        confusion_matrix: [
          [7, 1],
          [1, 7],
        ],
        class_labels: ['negative', 'positive'],
      },
    },
    regression_metrics: null,
    unavailable_metrics: {},
    uncertainty_readiness: {
      probabilities_supported: true,
      calibration_evaluated: false,
      uncertainty_estimation_implemented: false,
      status_notice: 'Full uncertainty quantification is scheduled for Stage 10.',
      evaluation_config: {},
      dataset_limitations: ['Small dataset size (80 rows).'],
      model_limitations: ['Associational predictor only.'],
    },
    evaluated_at: '2026-12-18T12:15:00Z',
  },
  validation_warnings: [],
  trained_at: '2026-12-18T12:15:00Z',
};

describe('PredictivePage dashboard', () => {
  afterEach(() => {
    vi.unstubAllGlobals();
  });

  it('trains a classification model, displays split evaluation & uncertainty notice, and runs single prediction', async () => {
    const fetchMock = vi.fn(async (input: RequestInfo | URL) => {
      const url = String(input);
      const json = (body: unknown, status = 200) =>
        new Response(JSON.stringify(body), {
          status,
          headers: { 'Content-Type': 'application/json' },
        });

      if (url.endsWith('/processed')) return json([]);
      if (url.endsWith('/api/v1/predictive/train')) return json(trainedModelFixture, 201);
      if (url.endsWith('/api/v1/predictive/models/mdl-001/predict')) {
        return json({
          prediction: {
            prediction_id: 'pred-123',
            model_id: 'mdl-001',
            dataset_id: 'ds-pred-01',
            target_variable: 'label',
            epistemic_status: 'associational_only',
            causal_interpretation_allowed: false,
            point_estimate: 'positive',
            predicted_probabilities: { negative: 0.18, positive: 0.82 },
            calibration_status: 'unverified',
            warnings: ['Associational prediction only.'],
            created_at: '2026-12-18T12:16:00Z',
          },
          model_version: 'v1',
          algorithm: 'logistic_regression',
          task_type: 'classification',
          probabilities_calibrated: false,
          uncertainty_notice: 'Predicted probabilities are raw estimator outputs and uncalibrated.',
        });
      }
      return json({}, 404);
    });
    vi.stubGlobal('fetch', fetchMock);

    const onModelTrained = vi.fn(async () => undefined);
    const user = userEvent.setup();

    const { rerender } = render(
      <PredictivePage
        datasets={[sampleDataset]}
        algorithms={sampleAlgorithms}
        models={[]}
        jobs={[]}
        onModelTrained={onModelTrained}
      />
    );

    expect(screen.getByText('Predictive & Causal Intelligence')).toBeInTheDocument();
    expect(screen.getByText(/Associational Only · Non-Causal/i)).toBeInTheDocument();

    await user.click(screen.getByRole('button', { name: /Train Predictive Model/i }));

    await waitFor(() => {
      expect(screen.getByText(/Trained Logistic Regression \(v1/i)).toBeInTheDocument();
    });
    expect(onModelTrained).toHaveBeenCalledTimes(1);

    // Re-render with trained model populated and inspect Evaluation + Comparison + Prediction tabs
    rerender(
      <PredictivePage
        datasets={[sampleDataset]}
        algorithms={sampleAlgorithms}
        models={[trainedModelFixture]}
        jobs={[]}
        onModelTrained={onModelTrained}
      />
    );

    await user.click(screen.getByRole('tab', { name: /Evaluation & Plots/i }));
    expect(screen.getByText('87.50%')).toBeInTheDocument();
    expect(screen.getByText('Calibration Evaluated: false')).toBeInTheDocument();
    expect(screen.getByText('Uncertainty Engine Implemented: false')).toBeInTheDocument();

    await user.click(screen.getByRole('tab', { name: /Model Comparison & History/i }));
    expect(screen.getByText(/mdl-001 \(v1\)/i)).toBeInTheDocument();

    await user.click(screen.getByRole('tab', { name: /Prediction Interface/i }));
    await user.type(screen.getByLabelText('x1'), '1.4');
    await user.type(screen.getByLabelText('x2'), '4.1');
    await user.click(screen.getByRole('button', { name: /Generate Prediction/i }));

    await waitFor(() => {
      expect(screen.getByText('Associational Prediction Output')).toBeInTheDocument();
      expect(screen.getByText('82.00%')).toBeInTheDocument();
      expect(screen.getByText(/probabilities_calibrated=false/i)).toBeInTheDocument();
    });
  });
});
