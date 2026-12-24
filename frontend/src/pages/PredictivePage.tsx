import { useCallback, useEffect, useMemo, useState } from 'react';
import {
  AlertTriangle,
  BarChart2,
  BrainCircuit,
  CheckCircle2,
  History,
  Play,
  ShieldAlert,
  Sparkles,
} from 'lucide-react';
import { PlotlyChart } from '../components/PlotlyChart';
import { StatusBadge } from '../components/StatusBadge';
import { AdaptiveGuidanceBanner } from '../components/AdaptiveGuidanceBanner';
import { cifApi, CIFApiError } from '../services/api';
import type {
  AlgorithmDescriptor,
  BatchPredictionResponse,
  CategoricalImputationMode,
  DatasetMetadata,
  NumericImputationMode,
  PipelineScalingMode,
  PredictiveAlgorithmId,
  PredictiveTaskConfig,
  PredictiveTaskType,
  PredictiveValidationReport,
  PreprocessingResult,
  RoleCapabilities,
  SinglePredictionResponse,
  TrainedModelMetadata,
  TrainingJobStatus,
} from '../types/cif';

interface PredictivePageProps {
  datasets: DatasetMetadata[];
  algorithms: AlgorithmDescriptor[];
  models: TrainedModelMetadata[];
  jobs: TrainingJobStatus[];
  capabilities?: RoleCapabilities;
  onModelTrained: (model: TrainedModelMetadata) => Promise<void>;
}

type PredictiveTab = 'configure' | 'evaluation' | 'comparison' | 'predict';

export function PredictivePage({
  datasets,
  algorithms,
  models,
  jobs,
  capabilities,
  onModelTrained,
}: PredictivePageProps) {
  const canTrainModels = capabilities ? capabilities.can_run_full_analyses : true;
  const canRunDemos = capabilities ? capabilities.can_run_demos : true;
  const [activeTab, setActiveTab] = useState<PredictiveTab>('configure');

  // Task configuration state
  const [datasetId, setDatasetId] = useState<string>(datasets[0]?.dataset_id ?? '');
  const [datasetVersion, setDatasetVersion] = useState<string>('raw');
  const [processedVersions, setProcessedVersions] = useState<PreprocessingResult[]>([]);
  const [taskType, setTaskType] = useState<PredictiveTaskType>('classification');
  const [targetColumn, setTargetColumn] = useState<string>('');
  const [featureColumns, setFeatureColumns] = useState<string[]>([]);
  const [algorithm, setAlgorithm] = useState<PredictiveAlgorithmId>('logistic_regression');
  const [modelName, setModelName] = useState<string>('');

  // Split & preprocessing state (defaults preserve non-silent missingness)
  const [testSize, setTestSize] = useState<number>(0.2);
  const [validationSize, setValidationSize] = useState<number>(0.15);
  const [randomSeed, setRandomSeed] = useState<number>(42);
  const [stratify, setStratify] = useState<boolean>(true);
  const [numericImputation, setNumericImputation] = useState<NumericImputationMode>('none');
  const [categoricalImputation, setCategoricalImputation] =
    useState<CategoricalImputationMode>('none');
  const [numericScaling, setNumericScaling] = useState<PipelineScalingMode>('standard');

  // Execution state
  const [validating, setValidating] = useState(false);
  const [training, setTraining] = useState(false);
  const [validationReport, setValidationReport] = useState<PredictiveValidationReport | null>(null);
  const [trainError, setTrainError] = useState<string | null>(null);
  const [trainNotice, setTrainNotice] = useState<string | null>(null);

  // Evaluation & inference selection state
  const [selectedModelId, setSelectedModelId] = useState<string | null>(models[0]?.model_id ?? null);
  const [evalSplit, setEvalSplit] = useState<'test' | 'validation' | 'train'>('test');
  const [singleInputs, setSingleInputs] = useState<Record<string, string>>({});
  const [singleResult, setSingleResult] = useState<SinglePredictionResponse | null>(null);
  const [batchJson, setBatchJson] = useState<string>('[]');
  const [batchResult, setBatchResult] = useState<BatchPredictionResponse | null>(null);
  const [predicting, setPredicting] = useState(false);
  const [predictError, setPredictError] = useState<string | null>(null);

  const selectedDataset = datasets.find((d) => d.dataset_id === datasetId) ?? datasets[0] ?? null;
  const availableAlgorithms = useMemo(
    () => algorithms.filter((a) => a.task_type === taskType),
    [algorithms, taskType]
  );
  const activeModel =
    models.find((m) => m.model_id === selectedModelId) ?? models[models.length - 1] ?? null;

  // Keep datasetId synced when datasets arrive
  useEffect(() => {
    if (!datasetId && datasets.length > 0) {
      setDatasetId(datasets[0].dataset_id);
    }
  }, [datasets, datasetId]);

  // Keep algorithm compatible with taskType
  useEffect(() => {
    if (availableAlgorithms.length > 0 && !availableAlgorithms.some((a) => a.algorithm_id === algorithm)) {
      setAlgorithm(availableAlgorithms[0].algorithm_id);
    }
    if (taskType === 'regression') {
      setStratify(false);
    }
  }, [taskType, availableAlgorithms, algorithm]);

  // Fetch processed versions & initialize columns for selected dataset
  useEffect(() => {
    if (!selectedDataset) return;
    setDatasetVersion('raw');
    const cols = selectedDataset.features.map((f) => f.name);
    const outcomeFeature = selectedDataset.features.find((f) => f.role === 'outcome');
    const defaultTarget = outcomeFeature?.name ?? cols[cols.length - 1] ?? '';
    setTargetColumn(defaultTarget);
    setFeatureColumns(cols.filter((c) => c !== defaultTarget));
    setValidationReport(null);

    let active = true;
    cifApi
      .getProcessedVersions(selectedDataset.dataset_id)
      .then((list) => {
        if (active) setProcessedVersions(list);
      })
      .catch(() => {
        if (active) setProcessedVersions([]);
      });
    return () => {
      active = false;
    };
  }, [selectedDataset]);

  // Initialize prediction input fields when active model changes
  useEffect(() => {
    if (!activeModel) return;
    const init: Record<string, string> = {};
    for (const col of activeModel.feature_columns) {
      init[col] = '';
    }
    setSingleInputs(init);
    setBatchJson(JSON.stringify([init], null, 2));
    setSingleResult(null);
    setBatchResult(null);
    setPredictError(null);
  }, [activeModel?.model_id]);

  const availableColumns = useMemo(() => {
    if (!selectedDataset) return [];
    if (datasetVersion !== 'raw') {
      const proc = processedVersions.find((p) => p.processed_dataset_id === datasetVersion);
      if (proc) return proc.output_columns;
    }
    return selectedDataset.features.map((f) => f.name);
  }, [selectedDataset, datasetVersion, processedVersions]);

  const buildConfig = useCallback((): PredictiveTaskConfig => {
    return {
      dataset_id: selectedDataset?.dataset_id ?? '',
      dataset_version: datasetVersion,
      task_type: taskType,
      target_column: targetColumn,
      feature_columns: featureColumns,
      algorithm,
      hyperparameters: {},
      split: {
        test_size: Number(testSize),
        validation_size: Number(validationSize),
        random_seed: Number(randomSeed),
        stratify: taskType === 'classification' ? stratify : false,
      },
      preprocessing: {
        numeric_imputation: numericImputation,
        categorical_imputation: categoricalImputation,
        numeric_scaling: numericScaling,
        categorical_encoding: 'one_hot',
      },
      model_name: modelName.trim() || null,
      notes: '',
    };
  }, [
    selectedDataset,
    datasetVersion,
    taskType,
    targetColumn,
    featureColumns,
    algorithm,
    testSize,
    validationSize,
    randomSeed,
    stratify,
    numericImputation,
    categoricalImputation,
    numericScaling,
    modelName,
  ]);

  const toggleFeature = (col: string) => {
    if (col === targetColumn) return;
    setFeatureColumns((prev) =>
      prev.includes(col) ? prev.filter((c) => c !== col) : [...prev, col]
    );
  };

  const handleValidate = async () => {
    if (!selectedDataset) return;
    setValidating(true);
    setTrainError(null);
    setTrainNotice(null);
    try {
      const report = await cifApi.validatePredictiveTask(buildConfig());
      setValidationReport(report);
    } catch (err) {
      setTrainError(
        err instanceof CIFApiError ? `${err.errorCode}: ${err.message}` : 'Validation request failed.'
      );
    } finally {
      setValidating(false);
    }
  };

  const handleTrain = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!selectedDataset) return;
    setTraining(true);
    setTrainError(null);
    setTrainNotice(null);
    try {
      const trained = await cifApi.trainPredictiveModel(buildConfig());
      setSelectedModelId(trained.model_id);
      setEvalSplit('test');
      setTrainNotice(
        `Trained ${trained.algorithm_display_name} (${trained.model_version}, id=${trained.model_id}) in ${trained.training_duration_ms} ms.`
      );
      await onModelTrained(trained);
    } catch (err) {
      setTrainError(
        err instanceof CIFApiError ? `${err.errorCode}: ${err.message}` : 'Model training failed.'
      );
    } finally {
      setTraining(false);
    }
  };

  const handleSinglePredict = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!activeModel) return;
    setPredicting(true);
    setPredictError(null);
    setSingleResult(null);
    try {
      const numericSet = new Set(activeModel.numeric_features);
      const record: Record<string, unknown> = {};
      for (const col of activeModel.feature_columns) {
        const raw = singleInputs[col] ?? '';
        if (raw.trim() === '') {
          record[col] = null;
        } else if (numericSet.has(col)) {
          record[col] = Number(raw);
        } else {
          record[col] = raw;
        }
      }
      const res = await cifApi.predictSingle(activeModel.model_id, record);
      setSingleResult(res);
    } catch (err) {
      setPredictError(
        err instanceof CIFApiError ? `${err.errorCode}: ${err.message}` : 'Single prediction failed.'
      );
    } finally {
      setPredicting(false);
    }
  };

  const handleBatchPredict = async () => {
    if (!activeModel) return;
    setPredicting(true);
    setPredictError(null);
    setBatchResult(null);
    try {
      const parsed = JSON.parse(batchJson) as Array<Record<string, unknown>>;
      if (!Array.isArray(parsed)) {
        throw new Error('Batch payload must be a JSON array of feature objects.');
      }
      const res = await cifApi.predictBatch(activeModel.model_id, parsed);
      setBatchResult(res);
    } catch (err) {
      setPredictError(
        err instanceof CIFApiError
          ? `${err.errorCode}: ${err.message}`
          : err instanceof Error
            ? err.message
            : 'Batch prediction failed.'
      );
    } finally {
      setPredicting(false);
    }
  };

  // Current evaluation split data
  const activeClfSplit =
    activeModel?.evaluation.classification_metrics?.[evalSplit] ??
    activeModel?.evaluation.classification_metrics?.test ??
    null;
  const activeRegSplit =
    activeModel?.evaluation.regression_metrics?.[evalSplit] ??
    activeModel?.evaluation.regression_metrics?.test ??
    null;

  return (
    <>
      <div className="cif-page-header">
        <div>
          <div className="cif-workspace-eyebrow">
            Meridian 02 · Stage 02 · Associational Baseline Bench
          </div>
          <h2>Predictive &amp; Causal Intelligence</h2>
          <p>
            Train reproducible classification and regression baselines with leak-free train-only
            pipelines, split-separated evaluation, and versioned model persistence — strictly
            separated from interventional causal claims.
          </p>
        </div>
        <div style={{ display: 'flex', gap: '0.45rem', flexWrap: 'wrap', alignItems: 'center' }}>
          <span className="cif-epistemic-stamp associational">P(Y | X) · Observational</span>
          <span className="cif-badge cif-badge-amber">Associational Only · Non-Causal</span>
        </div>
      </div>

      <div className="cif-banner cif-banner-warning">
        <ShieldAlert size={20} style={{ color: 'var(--amber-accent)', flexShrink: 0, marginTop: 2 }} />
        <div>
          <strong>Epistemic Boundary:</strong> Predictive accuracy, F1-score, ROC-AUC, and R&sup2;
          measure statistical association <span className="cif-mono">P(Y | X)</span> only and never
          prove causality. Classifier probabilities are raw uncalibrated scores until audited in{' '}
          <strong>Explainability &amp; Reliability</strong>.
        </div>
      </div>

      <AdaptiveGuidanceBanner
        datasetId={selectedDataset?.dataset_id}
        workspaceId="predictive_intelligence"
      />

      <div className="cif-tabs" role="tablist" aria-label="Predictive Engine Sections">
        <button
          type="button"
          role="tab"
          aria-selected={activeTab === 'configure'}
          className={`cif-tab-btn ${activeTab === 'configure' ? 'active' : ''}`}
          onClick={() => setActiveTab('configure')}
        >
          <BrainCircuit size={15} /> Configure &amp; Train
        </button>
        <button
          type="button"
          role="tab"
          aria-selected={activeTab === 'evaluation'}
          className={`cif-tab-btn ${activeTab === 'evaluation' ? 'active' : ''}`}
          onClick={() => setActiveTab('evaluation')}
        >
          <BarChart2 size={15} /> Evaluation &amp; Plots
        </button>
        <button
          type="button"
          role="tab"
          aria-selected={activeTab === 'comparison'}
          className={`cif-tab-btn ${activeTab === 'comparison' ? 'active' : ''}`}
          onClick={() => setActiveTab('comparison')}
        >
          <History size={15} /> Model Comparison &amp; History ({models.length})
        </button>
        <button
          type="button"
          role="tab"
          aria-selected={activeTab === 'predict'}
          className={`cif-tab-btn ${activeTab === 'predict' ? 'active' : ''}`}
          onClick={() => setActiveTab('predict')}
        >
          <Sparkles size={15} /> Prediction Interface
        </button>
      </div>

      {activeTab === 'configure' && (
        <div className="cif-datasets-layout">
          <div className="cif-card">
            <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', flexWrap: 'wrap', gap: '0.5rem' }}>
              <h3 style={{ margin: 0 }}>Predictive Task &amp; Training Configuration</h3>
              <span className={`cif-badge ${training ? 'cif-badge-amber' : 'cif-badge-blue'}`}>
                {training ? 'Training Running...' : 'Train-Only Pipeline Fit'}
              </span>
            </div>

            {datasets.length === 0 ? (
              <p style={{ color: 'var(--text-muted)', fontSize: '0.88rem', marginTop: '0.9rem' }}>
                No datasets available yet. Upload a CSV, Excel, or JSON dataset in{' '}
                <strong>Dataset Management</strong> before configuring a predictive model.
              </p>
            ) : (
              <form className="cif-form" style={{ marginTop: '1rem' }} onSubmit={handleTrain}>
                <div className="cif-form-row-2">
                  <div className="cif-field">
                    <label htmlFor="pred-dataset">Dataset</label>
                    <select
                      id="pred-dataset"
                      className="cif-select cif-mono"
                      value={selectedDataset?.dataset_id ?? ''}
                      onChange={(e) => setDatasetId(e.target.value)}
                    >
                      {datasets.map((ds) => (
                        <option key={ds.dataset_id} value={ds.dataset_id}>
                          {ds.dataset_id} — {ds.name}
                        </option>
                      ))}
                    </select>
                  </div>

                  <div className="cif-field">
                    <label htmlFor="pred-version">Dataset Version</label>
                    <select
                      id="pred-version"
                      className="cif-select cif-mono"
                      value={datasetVersion}
                      onChange={(e) => setDatasetVersion(e.target.value)}
                    >
                      <option value="raw">raw (Observed Original)</option>
                      {processedVersions.map((p) => (
                        <option key={p.processed_dataset_id} value={p.processed_dataset_id}>
                          {p.processed_dataset_id} (Processed)
                        </option>
                      ))}
                    </select>
                  </div>
                </div>

                <div className="cif-form-row-2">
                  <div className="cif-field">
                    <label htmlFor="pred-task-type">Task Type</label>
                    <select
                      id="pred-task-type"
                      className="cif-select"
                      value={taskType}
                      onChange={(e) => setTaskType(e.target.value as PredictiveTaskType)}
                    >
                      <option value="classification">Classification</option>
                      <option value="regression">Regression</option>
                    </select>
                  </div>

                  <div className="cif-field">
                    <label htmlFor="pred-algorithm">Baseline Algorithm</label>
                    <select
                      id="pred-algorithm"
                      className="cif-select"
                      value={algorithm}
                      onChange={(e) => setAlgorithm(e.target.value as PredictiveAlgorithmId)}
                    >
                      {availableAlgorithms.map((a) => (
                        <option key={a.algorithm_id} value={a.algorithm_id}>
                          {a.display_name}
                        </option>
                      ))}
                    </select>
                  </div>
                </div>

                <div className="cif-form-row-2">
                  <div className="cif-field">
                    <label htmlFor="pred-target">Target Column</label>
                    <select
                      id="pred-target"
                      className="cif-select cif-mono"
                      value={targetColumn}
                      onChange={(e) => {
                        const nextTarget = e.target.value;
                        setTargetColumn(nextTarget);
                        setFeatureColumns((prev) => prev.filter((c) => c !== nextTarget));
                      }}
                    >
                      {availableColumns.map((col) => (
                        <option key={col} value={col}>
                          {col}
                        </option>
                      ))}
                    </select>
                  </div>

                  <div className="cif-field">
                    <label htmlFor="pred-model-name">Optional Model Name</label>
                    <input
                      id="pred-model-name"
                      className="cif-input"
                      placeholder="Auto-named with version if left blank"
                      value={modelName}
                      onChange={(e) => setModelName(e.target.value)}
                    />
                  </div>
                </div>

                <div className="cif-form-section">
                  <div className="cif-form-section-header">
                    <h4 className="cif-form-section-title">
                      Feature Selection ({featureColumns.length} selected)
                    </h4>
                    <div style={{ display: 'flex', gap: '0.45rem' }}>
                      <button
                        type="button"
                        className="cif-chip-toggle"
                        onClick={() =>
                          setFeatureColumns(availableColumns.filter((c) => c !== targetColumn))
                        }
                      >
                        Select All
                      </button>
                      <button
                        type="button"
                        className="cif-chip-toggle"
                        onClick={() => setFeatureColumns([])}
                      >
                        Clear
                      </button>
                    </div>
                  </div>
                  <div className="cif-chip-selector">
                    {availableColumns
                      .filter((c) => c !== targetColumn)
                      .map((col) => {
                        const selected = featureColumns.includes(col);
                        return (
                          <button
                            key={col}
                            type="button"
                            className={`cif-chip-toggle ${selected ? 'selected' : ''}`}
                            onClick={() => toggleFeature(col)}
                          >
                            {selected ? `✓ ${col}` : col}
                          </button>
                        );
                      })}
                  </div>
                </div>

                <div className="cif-form-section">
                  <h4 className="cif-form-section-title">
                    Reproducible Split &amp; Leak-Free Train-Only Pipeline
                  </h4>
                  <div className="cif-causal-features-grid">
                    <div className="cif-field">
                      <label htmlFor="pred-test-size">Test Fraction</label>
                      <input
                        id="pred-test-size"
                        type="number"
                        step="0.05"
                        min="0.05"
                        max="0.5"
                        className="cif-input cif-mono"
                        value={testSize}
                        onChange={(e) => setTestSize(Number(e.target.value))}
                      />
                    </div>
                    <div className="cif-field">
                      <label htmlFor="pred-val-size">Validation Fraction</label>
                      <input
                        id="pred-val-size"
                        type="number"
                        step="0.05"
                        min="0"
                        max="0.4"
                        className="cif-input cif-mono"
                        value={validationSize}
                        onChange={(e) => setValidationSize(Number(e.target.value))}
                      />
                    </div>
                    <div className="cif-field">
                      <label htmlFor="pred-seed">Random Seed</label>
                      <input
                        id="pred-seed"
                        type="number"
                        min="0"
                        className="cif-input cif-mono"
                        value={randomSeed}
                        onChange={(e) => setRandomSeed(Number(e.target.value))}
                      />
                    </div>
                  </div>

                  <div className="cif-causal-features-grid">
                    <div className="cif-field">
                      <label htmlFor="pred-num-imp">Numeric Imputation (Train Only)</label>
                      <select
                        id="pred-num-imp"
                        className="cif-select cif-mono"
                        value={numericImputation}
                        onChange={(e) => setNumericImputation(e.target.value as NumericImputationMode)}
                      >
                        <option value="none">none (fail if missing)</option>
                        <option value="median">median</option>
                        <option value="mean">mean</option>
                      </select>
                    </div>
                    <div className="cif-field">
                      <label htmlFor="pred-cat-imp">Categorical Imputation (Train Only)</label>
                      <select
                        id="pred-cat-imp"
                        className="cif-select cif-mono"
                        value={categoricalImputation}
                        onChange={(e) =>
                          setCategoricalImputation(e.target.value as CategoricalImputationMode)
                        }
                      >
                        <option value="none">none (fail if missing)</option>
                        <option value="most_frequent">most_frequent</option>
                        <option value="constant_missing">constant_missing</option>
                      </select>
                    </div>
                    <div className="cif-field">
                      <label htmlFor="pred-scaling">Numeric Scaling (Train Only)</label>
                      <select
                        id="pred-scaling"
                        className="cif-select cif-mono"
                        value={numericScaling}
                        onChange={(e) => setNumericScaling(e.target.value as PipelineScalingMode)}
                      >
                        <option value="standard">standard</option>
                        <option value="minmax">minmax</option>
                        <option value="none">none</option>
                      </select>
                    </div>
                  </div>

                  {taskType === 'classification' && (
                    <label className="cif-checkbox-row">
                      <input
                        type="checkbox"
                        checked={stratify}
                        onChange={(e) => setStratify(e.target.checked)}
                      />
                      Stratify train/validation/test splits by target class
                    </label>
                  )}
                </div>

                <div className="cif-form-actions">
                  {canTrainModels ? (
                    <button
                      type="submit"
                      className="cif-btn"
                      disabled={training || featureColumns.length === 0 || !targetColumn}
                    >
                      <Play size={15} /> {training ? 'Training Model...' : 'Train Predictive Model'}
                    </button>
                  ) : (
                    <span className="cif-muted" role="note">
                      Model training requires Admin permissions.
                    </span>
                  )}
                  <button
                    type="button"
                    className="cif-btn cif-btn-secondary"
                    disabled={!canRunDemos || validating || featureColumns.length === 0 || !targetColumn}
                    onClick={handleValidate}
                  >
                    {validating ? 'Validating...' : 'Validate Dataset & Leakage Risks'}
                  </button>
                </div>
              </form>
            )}

            {trainError && (
              <div className="cif-banner cif-banner-error" style={{ marginTop: '1rem' }}>
                <AlertTriangle size={18} style={{ color: '#fb7185', flexShrink: 0 }} />
                <span>{trainError}</span>
              </div>
            )}

            {trainNotice && (
              <div className="cif-banner" style={{ marginTop: '1rem' }}>
                <CheckCircle2 size={18} style={{ color: '#34d399', flexShrink: 0 }} />
                <div>
                  <strong>{trainNotice}</strong>{' '}
                  <button
                    type="button"
                    className="cif-btn cif-btn-secondary"
                    style={{ padding: '0.22rem 0.6rem', fontSize: '0.76rem', marginLeft: '0.5rem' }}
                    onClick={() => setActiveTab('evaluation')}
                  >
                    Inspect Evaluation
                  </button>
                </div>
              </div>
            )}
          </div>

          <div style={{ display: 'flex', flexDirection: 'column', gap: '1.15rem' }}>
            <div className="cif-card">
              <h3>Pre-Training Validation Report</h3>
              {!validationReport ? (
                <p style={{ color: 'var(--text-muted)', fontSize: '0.86rem', marginBottom: 0 }}>
                  Click <strong>Validate Dataset &amp; Leakage Risks</strong> to inspect missing
                  values, constant columns, target compatibility, and leakage heuristics before
                  fitting.
                </p>
              ) : (
                <div style={{ display: 'flex', flexDirection: 'column', gap: '0.7rem' }}>
                  <div style={{ display: 'flex', gap: '0.5rem', flexWrap: 'wrap' }}>
                    <span
                      className={`cif-badge ${
                        validationReport.valid ? 'cif-badge-emerald' : 'cif-badge-rose'
                      }`}
                    >
                      {validationReport.valid ? 'Validation Passed' : 'Validation Failed'}
                    </span>
                    <span className="cif-badge cif-badge-blue">
                      Rows: {validationReport.row_count}
                    </span>
                  </div>

                  {validationReport.errors.length > 0 && (
                    <div className="cif-banner cif-banner-error">
                      <div>
                        <strong>Blocking Errors ({validationReport.errors.length})</strong>
                        <ul className="cif-list">
                          {validationReport.errors.map((e) => (
                            <li key={e}>{e}</li>
                          ))}
                        </ul>
                      </div>
                    </div>
                  )}

                  {validationReport.warnings.length > 0 && (
                    <div className="cif-banner cif-banner-warning">
                      <div>
                        <strong>Warnings &amp; Leakage Checks ({validationReport.warnings.length})</strong>
                        <ul className="cif-list">
                          {validationReport.warnings.map((w) => (
                            <li key={w}>{w}</li>
                          ))}
                        </ul>
                      </div>
                    </div>
                  )}
                </div>
              )}
            </div>

            <div className="cif-card">
              <h3>Training Status Log ({jobs.length})</h3>
              {jobs.length === 0 ? (
                <p style={{ color: 'var(--text-muted)', fontSize: '0.86rem', marginBottom: 0 }}>
                  No training jobs executed yet.
                </p>
              ) : (
                <div className="cif-table-wrap">
                  <table className="cif-table">
                    <thead>
                      <tr>
                        <th>Job</th>
                        <th>Algorithm</th>
                        <th>Status</th>
                        <th>Model</th>
                      </tr>
                    </thead>
                    <tbody>
                      {jobs.slice(-6).reverse().map((job) => (
                        <tr key={job.job_id}>
                          <td className="cif-mono">{job.job_id}</td>
                          <td className="cif-mono">{job.algorithm}</td>
                          <td>
                            <span
                              className={`cif-badge ${
                                job.status === 'completed'
                                  ? 'cif-badge-emerald'
                                  : job.status === 'failed'
                                    ? 'cif-badge-rose'
                                    : 'cif-badge-amber'
                              }`}
                            >
                              {job.status}
                            </span>
                          </td>
                          <td className="cif-mono">
                            {job.model_id ? `${job.model_id} (${job.model_version})` : '—'}
                          </td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              )}
            </div>
          </div>
        </div>
      )}

      {activeTab === 'evaluation' && (
        <>
          {!activeModel ? (
            <div className="cif-card">
              <p style={{ color: 'var(--text-muted)', margin: 0 }}>
                No trained predictive models yet. Configure and train a model in the{' '}
                <strong>Configure &amp; Train</strong> tab to view genuine split-separated metrics
                and Plotly diagnostic charts.
              </p>
            </div>
          ) : (
            <div style={{ display: 'flex', flexDirection: 'column', gap: '1.15rem' }}>
              <div className="cif-card">
                <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', flexWrap: 'wrap', gap: '0.75rem' }}>
                  <div>
                    <h3 style={{ margin: 0 }}>{activeModel.model_name}</h3>
                    <div className="cif-mono" style={{ fontSize: '0.78rem', color: 'var(--text-muted)', marginTop: 4 }}>
                      {activeModel.model_id} · {activeModel.model_version} · seed=
                      {activeModel.split_summary.random_seed} · train=
                      {activeModel.split_summary.train_rows} / val=
                      {activeModel.split_summary.validation_rows} / test=
                      {activeModel.split_summary.test_rows}
                    </div>
                  </div>
                  <div style={{ display: 'flex', gap: '0.5rem', flexWrap: 'wrap', alignItems: 'center' }}>
                    <select
                      aria-label="Select evaluated model"
                      className="cif-select cif-mono"
                      style={{ width: 'auto' }}
                      value={activeModel.model_id}
                      onChange={(e) => setSelectedModelId(e.target.value)}
                    >
                      {models.map((m) => (
                        <option key={m.model_id} value={m.model_id}>
                          {m.model_id} ({m.model_version}) — {m.algorithm_display_name}
                        </option>
                      ))}
                    </select>
                    <select
                      aria-label="Evaluation split selector"
                      className="cif-select cif-mono"
                      style={{ width: 'auto' }}
                      value={evalSplit}
                      onChange={(e) =>
                        setEvalSplit(e.target.value as 'test' | 'validation' | 'train')
                      }
                    >
                      <option value="test">Test Split</option>
                      {activeModel.split_summary.validation_rows > 0 && (
                        <option value="validation">Validation Split</option>
                      )}
                      <option value="train">Train Split</option>
                    </select>
                  </div>
                </div>
              </div>

              {activeModel.task_type === 'classification' && activeClfSplit && (
                <>
                  <div className="cif-grid cif-grid-4">
                    <div className="cif-card">
                      <div className="cif-kpi-label">{activeClfSplit.split_name} Accuracy</div>
                      <div className="cif-kpi-value">{(activeClfSplit.accuracy * 100).toFixed(2)}%</div>
                      <div className="cif-kpi-sub">n = {activeClfSplit.sample_count}</div>
                    </div>
                    <div className="cif-card">
                      <div className="cif-kpi-label">{activeClfSplit.split_name} Precision</div>
                      <div className="cif-kpi-value">{activeClfSplit.precision.toFixed(4)}</div>
                      <div className="cif-kpi-sub">Associational metric</div>
                    </div>
                    <div className="cif-card">
                      <div className="cif-kpi-label">{activeClfSplit.split_name} Recall / F1</div>
                      <div className="cif-kpi-value">
                        {activeClfSplit.recall.toFixed(3)} / {activeClfSplit.f1_score.toFixed(3)}
                      </div>
                      <div className="cif-kpi-sub">Recall / F1-score</div>
                    </div>
                    <div className="cif-card">
                      <div className="cif-kpi-label">{activeClfSplit.split_name} ROC-AUC</div>
                      <div className="cif-kpi-value">
                        {activeClfSplit.roc_auc !== null ? activeClfSplit.roc_auc.toFixed(4) : 'N/A'}
                      </div>
                      <div className="cif-kpi-sub">
                        {activeClfSplit.roc_auc_unavailable_reason ?? 'Raw score ranking AUC'}
                      </div>
                    </div>
                  </div>

                  <div className="cif-grid cif-grid-2">
                    <div className="cif-card">
                      <h3>Confusion Matrix ({activeClfSplit.split_name} split)</h3>
                      <PlotlyChart
                        title={`Confusion Matrix (${activeClfSplit.split_name})`}
                        data={[
                          {
                            type: 'heatmap',
                            z: activeClfSplit.confusion_matrix,
                            x: activeClfSplit.class_labels,
                            y: activeClfSplit.class_labels,
                            colorscale: [
                              [0, '#FFF3E8'],
                              [0.5, '#C97F67'],
                              [1, '#59171B'],
                            ],
                            texttemplate: '%{z}',
                            hoverongaps: false,
                          },
                        ]}
                        layout={{
                          xaxis: { title: 'Predicted Class' },
                          yaxis: { title: 'Actual Class', autorange: 'reversed' },
                        }}
                      />
                    </div>

                    <div className="cif-card">
                      <h3>Train vs. Validation vs. Test Split Breakdown</h3>
                      <div className="cif-table-wrap">
                        <table className="cif-table">
                          <thead>
                            <tr>
                              <th>Split</th>
                              <th>n</th>
                              <th>Accuracy</th>
                              <th>F1</th>
                              <th>ROC-AUC</th>
                            </tr>
                          </thead>
                          <tbody>
                            {Object.values(activeModel.evaluation.classification_metrics ?? {}).map(
                              (sp) => (
                                <tr key={sp.split_name}>
                                  <td className="cif-mono">{sp.split_name}</td>
                                  <td className="cif-mono">{sp.sample_count}</td>
                                  <td className="cif-mono">{sp.accuracy.toFixed(4)}</td>
                                  <td className="cif-mono">{sp.f1_score.toFixed(4)}</td>
                                  <td className="cif-mono">
                                    {sp.roc_auc !== null ? sp.roc_auc.toFixed(4) : 'Unavailable'}
                                  </td>
                                </tr>
                              )
                            )}
                          </tbody>
                        </table>
                      </div>
                    </div>
                  </div>
                </>
              )}

              {activeModel.task_type === 'regression' && activeRegSplit && (
                <>
                  <div className="cif-grid cif-grid-4">
                    <div className="cif-card">
                      <div className="cif-kpi-label">{activeRegSplit.split_name} MAE</div>
                      <div className="cif-kpi-value">{activeRegSplit.mae.toFixed(4)}</div>
                      <div className="cif-kpi-sub">Mean Absolute Error (n={activeRegSplit.sample_count})</div>
                    </div>
                    <div className="cif-card">
                      <div className="cif-kpi-label">{activeRegSplit.split_name} MSE</div>
                      <div className="cif-kpi-value">{activeRegSplit.mse.toFixed(4)}</div>
                      <div className="cif-kpi-sub">Mean Squared Error</div>
                    </div>
                    <div className="cif-card">
                      <div className="cif-kpi-label">{activeRegSplit.split_name} RMSE</div>
                      <div className="cif-kpi-value">{activeRegSplit.rmse.toFixed(4)}</div>
                      <div className="cif-kpi-sub">Root Mean Squared Error</div>
                    </div>
                    <div className="cif-card">
                      <div className="cif-kpi-label">{activeRegSplit.split_name} R&sup2;</div>
                      <div className="cif-kpi-value">
                        {activeRegSplit.r2 !== null ? activeRegSplit.r2.toFixed(4) : 'N/A'}
                      </div>
                      <div className="cif-kpi-sub">
                        {activeRegSplit.r2_unavailable_reason ?? 'Coefficient of determination'}
                      </div>
                    </div>
                  </div>

                  <div className="cif-grid cif-grid-2">
                    <div className="cif-card">
                      <h3>Actual vs. Predicted ({activeRegSplit.split_name})</h3>
                      <PlotlyChart
                        title={`Actual vs. Predicted (${activeRegSplit.split_name})`}
                        data={[
                          {
                            type: 'scatter',
                            mode: 'markers',
                            name: 'Observed',
                            x: activeRegSplit.actual_vs_predicted.map((p) => p.actual),
                            y: activeRegSplit.actual_vs_predicted.map((p) => p.predicted),
                            marker: { color: '#38bdf8', size: 7 },
                          },
                          {
                            type: 'scatter',
                            mode: 'lines',
                            name: 'Ideal y = x',
                            x: activeRegSplit.actual_vs_predicted.map((p) => p.actual),
                            y: activeRegSplit.actual_vs_predicted.map((p) => p.actual),
                            line: { color: '#f59e0b', dash: 'dash' },
                          },
                        ]}
                        layout={{
                          xaxis: { title: 'Actual Target' },
                          yaxis: { title: 'Predicted Target' },
                        }}
                      />
                    </div>

                    <div className="cif-card">
                      <h3>Residuals vs. Predicted ({activeRegSplit.split_name})</h3>
                      <PlotlyChart
                        title={`Residual Plot (${activeRegSplit.split_name})`}
                        data={[
                          {
                            type: 'scatter',
                            mode: 'markers',
                            name: 'Residuals',
                            x: activeRegSplit.actual_vs_predicted.map((p) => p.predicted),
                            y: activeRegSplit.actual_vs_predicted.map((p) => p.residual),
                            marker: { color: '#60a5fa', size: 7 },
                          },
                        ]}
                        layout={{
                          xaxis: { title: 'Predicted Value' },
                          yaxis: { title: 'Residual (Actual - Predicted)' },
                        }}
                      />
                    </div>
                  </div>
                </>
              )}

              <div className="cif-card">
                <h3>Uncertainty &amp; Reliability Readiness (Stage 10 Preparation)</h3>
                <p style={{ color: 'var(--text-secondary)', fontSize: '0.88rem', lineHeight: 1.55 }}>
                  {activeModel.evaluation.uncertainty_readiness.status_notice}
                </p>
                <div style={{ display: 'flex', gap: '0.5rem', flexWrap: 'wrap', marginBottom: '0.75rem' }}>
                  <span className="cif-badge cif-badge-amber">Calibration Evaluated: false</span>
                  <span className="cif-badge cif-badge-amber">
                    Uncertainty Engine Implemented: false
                  </span>
                  <span className="cif-badge cif-badge-blue">
                    Probabilities Supported:{' '}
                    {String(activeModel.evaluation.uncertainty_readiness.probabilities_supported)}
                  </span>
                </div>
                <div className="cif-grid cif-grid-2">
                  <div>
                    <div className="cif-kpi-label">Model Limitations</div>
                    <ul className="cif-list">
                      {activeModel.evaluation.uncertainty_readiness.model_limitations.map((lim) => (
                        <li key={lim}>{lim}</li>
                      ))}
                    </ul>
                  </div>
                  <div>
                    <div className="cif-kpi-label">Dataset &amp; Split Limitations</div>
                    <ul className="cif-list">
                      {activeModel.evaluation.uncertainty_readiness.dataset_limitations.length >
                      0 ? (
                        activeModel.evaluation.uncertainty_readiness.dataset_limitations.map(
                          (lim) => <li key={lim}>{lim}</li>
                        )
                      ) : (
                        <li>No additional dataset warnings flagged on this split.</li>
                      )}
                    </ul>
                  </div>
                </div>
              </div>
            </div>
          )}
        </>
      )}

      {activeTab === 'comparison' && (
        <div style={{ display: 'flex', flexDirection: 'column', gap: '1.15rem' }}>
          <div className="cif-card">
            <h3>Trained Model Comparison &amp; Version History ({models.length})</h3>
            {models.length === 0 ? (
              <p style={{ color: 'var(--text-muted)', marginBottom: 0 }}>
                No models trained yet. Train baseline models to compare genuine held-out test
                performance across algorithms and versions.
              </p>
            ) : (
              <div className="cif-table-wrap">
                <table className="cif-table">
                  <thead>
                    <tr>
                      <th>Model / Version</th>
                      <th>Dataset</th>
                      <th>Task / Algorithm</th>
                      <th>Seed</th>
                      <th>Test Primary Metric</th>
                      <th>Actions</th>
                    </tr>
                  </thead>
                  <tbody>
                    {models.map((m) => {
                      const clfTest = m.evaluation.classification_metrics?.test;
                      const regTest = m.evaluation.regression_metrics?.test;
                      return (
                        <tr key={m.model_id}>
                          <td className="cif-mono" style={{ color: 'var(--text-primary)' }}>
                            {m.model_id} ({m.model_version})
                            <div style={{ fontSize: '0.75rem', color: 'var(--text-muted)' }}>
                              {m.model_name}
                            </div>
                          </td>
                          <td className="cif-mono">
                            {m.dataset_id} ({m.dataset_version})
                          </td>
                          <td>
                            <StatusBadge status="implemented" />{' '}
                            <span className="cif-mono">{m.algorithm_display_name}</span>
                          </td>
                          <td className="cif-mono">{m.split_summary.random_seed}</td>
                          <td className="cif-mono">
                            {clfTest
                              ? `Acc=${clfTest.accuracy.toFixed(3)} | F1=${clfTest.f1_score.toFixed(3)}`
                              : regTest
                                ? `RMSE=${regTest.rmse.toFixed(3)} | R²=${regTest.r2?.toFixed(3) ?? 'N/A'}`
                                : '—'}
                          </td>
                          <td>
                            <div style={{ display: 'flex', gap: '0.4rem' }}>
                              <button
                                type="button"
                                className="cif-btn cif-btn-secondary"
                                style={{ padding: '0.28rem 0.55rem', fontSize: '0.75rem' }}
                                onClick={() => {
                                  setSelectedModelId(m.model_id);
                                  setActiveTab('evaluation');
                                }}
                              >
                                Evaluate
                              </button>
                              <button
                                type="button"
                                className="cif-btn cif-btn-secondary"
                                style={{ padding: '0.28rem 0.55rem', fontSize: '0.75rem' }}
                                onClick={() => {
                                  setSelectedModelId(m.model_id);
                                  setActiveTab('predict');
                                }}
                              >
                                Predict
                              </button>
                            </div>
                          </td>
                        </tr>
                      );
                    })}
                  </tbody>
                </table>
              </div>
            )}
          </div>

          {models.length > 0 && (
            <div className="cif-card">
              <h3>Test Split Comparison Chart</h3>
              <PlotlyChart
                title="Trained Models — Held-Out Test Performance"
                data={[
                  {
                    type: 'bar',
                    x: models.map((m) => `${m.algorithm_display_name} (${m.model_version})`),
                    y: models.map((m) =>
                      m.task_type === 'classification'
                        ? (m.evaluation.classification_metrics?.test?.f1_score ?? 0)
                        : (m.evaluation.regression_metrics?.test?.rmse ?? 0)
                    ),
                    marker: { color: '#3b82f6' },
                  },
                ]}
                layout={{
                  yaxis: { title: 'Test F1-Score (Clf) / RMSE (Reg)' },
                }}
              />
            </div>
          )}
        </div>
      )}

      {activeTab === 'predict' && (
        <>
          {!activeModel ? (
            <div className="cif-card">
              <p style={{ color: 'var(--text-muted)', margin: 0 }}>
                Train at least one model to generate single-record or batch associational
                predictions.
              </p>
            </div>
          ) : (
            <div className="cif-datasets-layout">
              <div className="cif-card">
                <h3>Single-Record Prediction</h3>
                <div className="cif-field" style={{ marginBottom: '0.85rem' }}>
                  <label htmlFor="infer-model">Active Model Version</label>
                  <select
                    id="infer-model"
                    className="cif-select cif-mono"
                    value={activeModel.model_id}
                    onChange={(e) => setSelectedModelId(e.target.value)}
                  >
                    {models.map((m) => (
                      <option key={m.model_id} value={m.model_id}>
                        {m.model_id} ({m.model_version}) — {m.algorithm_display_name}
                      </option>
                    ))}
                  </select>
                </div>

                <form className="cif-form" onSubmit={handleSinglePredict}>
                  <div className="cif-form-row-2">
                    {activeModel.feature_columns.map((col) => (
                      <div key={col} className="cif-field">
                        <label htmlFor={`pred-input-${col}`}>{col}</label>
                        <input
                          id={`pred-input-${col}`}
                          className="cif-input cif-mono"
                          placeholder={activeModel.feature_dtypes[col] ?? 'value'}
                          value={singleInputs[col] ?? ''}
                          onChange={(e) =>
                            setSingleInputs((prev) => ({ ...prev, [col]: e.target.value }))
                          }
                        />
                      </div>
                    ))}
                  </div>
                  <div className="cif-form-actions">
                    <button type="submit" className="cif-btn" disabled={predicting}>
                      <Sparkles size={15} /> {predicting ? 'Predicting...' : 'Generate Prediction'}
                    </button>
                  </div>
                </form>

                {predictError && (
                  <div className="cif-banner cif-banner-error" style={{ marginTop: '1rem' }}>
                    <AlertTriangle size={18} style={{ color: '#fb7185', flexShrink: 0 }} />
                    <span>{predictError}</span>
                  </div>
                )}

                {singleResult && (
                  <div className="cif-form-section" style={{ marginTop: '1rem' }}>
                    <div style={{ display: 'flex', justifyContent: 'space-between', flexWrap: 'wrap', gap: '0.5rem' }}>
                      <h4 className="cif-form-section-title">Associational Prediction Output</h4>
                      <span className="cif-badge cif-badge-amber">
                        {singleResult.prediction.epistemic_status} · non-causal
                      </span>
                    </div>
                    <div className="cif-kpi-value" style={{ fontSize: '1.45rem' }}>
                      {String(singleResult.prediction.point_estimate)}
                    </div>
                    <div className="cif-mono" style={{ fontSize: '0.78rem', color: 'var(--text-muted)' }}>
                      model={singleResult.prediction.model_id} ({singleResult.model_version}) |
                      calibration={singleResult.prediction.calibration_status} |
                      probabilities_calibrated=false
                    </div>
                    {singleResult.prediction.predicted_probabilities && (
                      <div>
                        <div className="cif-kpi-label" style={{ marginBottom: '0.35rem' }}>
                          Raw Uncalibrated Class Probabilities (Not Causal Certainty)
                        </div>
                        {Object.entries(singleResult.prediction.predicted_probabilities).map(
                          ([cls, prob]) => (
                            <div key={cls} style={{ marginBottom: '0.4rem' }}>
                              <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: '0.8rem' }}>
                                <span className="cif-mono">{cls}</span>
                                <span className="cif-mono">{(prob * 100).toFixed(2)}%</span>
                              </div>
                              <div className="cif-bar-track">
                                <div className="cif-bar-fill" style={{ width: `${prob * 100}%` }} />
                              </div>
                            </div>
                          )
                        )}
                      </div>
                    )}
                    <p style={{ fontSize: '0.78rem', color: 'var(--text-muted)', margin: 0 }}>
                      {singleResult.uncertainty_notice}
                    </p>
                  </div>
                )}
              </div>

              <div className="cif-card">
                <h3>Batch Prediction (JSON Array)</h3>
                <p style={{ color: 'var(--text-secondary)', fontSize: '0.84rem', marginTop: 0 }}>
                  Provide an array of records containing all required features:{' '}
                  <span className="cif-mono">{activeModel.feature_columns.join(', ')}</span>.
                </p>
                <div className="cif-field">
                  <label htmlFor="batch-json-input">Batch Input Records</label>
                  <textarea
                    id="batch-json-input"
                    rows={8}
                    className="cif-textarea cif-mono"
                    value={batchJson}
                    onChange={(e) => setBatchJson(e.target.value)}
                  />
                </div>
                <div className="cif-form-actions">
                  <button
                    type="button"
                    className="cif-btn cif-btn-secondary"
                    disabled={predicting}
                    onClick={handleBatchPredict}
                  >
                    Run Batch Prediction
                  </button>
                </div>

                {batchResult && (
                  <div style={{ marginTop: '1rem' }}>
                    <div className="cif-mono" style={{ fontSize: '0.78rem', color: 'var(--blue-bright)', marginBottom: '0.5rem' }}>
                      Generated {batchResult.count} associational prediction(s) using{' '}
                      {batchResult.model_id} ({batchResult.model_version})
                    </div>
                    <div className="cif-table-wrap">
                      <table className="cif-table">
                        <thead>
                          <tr>
                            <th>#</th>
                            <th>Prediction</th>
                            <th>Epistemic Status</th>
                            <th>Raw Probabilities</th>
                          </tr>
                        </thead>
                        <tbody>
                          {batchResult.predictions.map((p, idx) => (
                            <tr key={p.prediction_id}>
                              <td className="cif-mono">{idx + 1}</td>
                              <td className="cif-mono" style={{ color: 'var(--text-primary)' }}>
                                {String(p.point_estimate)}
                              </td>
                              <td className="cif-mono">{p.epistemic_status}</td>
                              <td className="cif-mono">
                                {p.predicted_probabilities
                                  ? JSON.stringify(p.predicted_probabilities)
                                  : 'N/A (regression)'}
                              </td>
                            </tr>
                          ))}
                        </tbody>
                      </table>
                    </div>
                  </div>
                )}
              </div>
            </div>
          )}
        </>
      )}
    </>
  );
}
