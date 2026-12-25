export type DomainType = 'healthcare' | 'education' | 'finance' | 'business' | 'general';

export type ImplementationStatus =
  | 'not_implemented'
  | 'interface_only'
  | 'scaffolded'
  | 'in_development'
  | 'implemented'
  | 'validated';

export type PipelineBranch =
  | 'input_preprocessing'
  | 'predictive_branch'
  | 'causal_branch'
  | 'integration_evaluation'
  | 'decision_output'
  | 'feedback_monitoring';

export type MissingDataPolicy =
  | 'fail_on_missing'
  | 'flag_and_preserve'
  | 'complete_case_explicit'
  | 'explicit_model_based';

export interface HealthResponse {
  status: string;
  service: string;
  version: string;
  api_version: string;
  environment: string;
  phase: string;
  timestamp: string;
  pipeline_stages_registered: number;
  pipeline_stages_implemented_count?: number;
  legacy_stages_mapped?: number;
  backend_modules_registered: number;
  domains_registered: string[];
  algorithms_implemented_count: number;
  implemented_algorithms_by_stage?: Record<string, number>;
}

export interface PipelineStageDescriptor {
  stage_number: number;
  stage_id: string;
  name: string;
  backend_module: string;
  backend_modules?: string[];
  branch: PipelineBranch;
  status: ImplementationStatus;
  algorithmic_capabilities_implemented: boolean;
  description: string;
  internal_operations?: string[];
  connected_workspaces?: string[];
  mandatory_safeguards?: string[];
  legacy_stage_numbers?: number[];
  inputs: string[];
  outputs: string[];
  upstream_stages: number[];
  downstream_stages: number[];
  feedback_targets: number[];
  planned_phase: string;
}

export type StageExecutionStatus =
  | 'pending'
  | 'running'
  | 'completed'
  | 'reused'
  | 'failed'
  | 'blocked'
  | 'skipped';

export interface WorkspaceStageMapping {
  workspace_number: number;
  workspace_id: string;
  workspace_name: string;
  required_stages: number[];
  optional_reused_stages: number[];
  primary_stage: number;
  legacy_stage_numbers: number[];
  description: string;
}

export interface DatasetStageStatusRecord {
  stage_number: number;
  stage_id: string;
  stage_name: string;
  status: StageExecutionStatus;
  reusable_artifact_ids: string[];
  latest_artifact_id: string | null;
  upstream_invalidated: boolean;
  invalidation_reason: string | null;
  blocking_reasons: string[];
  warnings: string[];
  detail: string;
}

export interface DatasetPipelineStatus {
  dataset_id: string;
  dataset_name: string;
  dataset_version: string;
  schema_hash: string | null;
  multi_domain_detected: boolean;
  domain_column: string | null;
  stages: DatasetStageStatusRecord[];
  workspace_readiness: Record<string, StageExecutionStatus>;
  evaluated_at: string;
}

export interface StageExecutionRequest {
  dataset_id: string;
  dataset_version?: string;
  force_rerun?: boolean;
  allow_pooled_multidomain?: boolean;
  predictive_config?: Record<string, unknown> | null;
  discovery_config?: Record<string, unknown> | null;
  identification_query?: Record<string, unknown> | null;
  estimation_config?: Record<string, unknown> | null;
  scm_config?: Record<string, unknown> | null;
}

export interface StageExecutionStepResult {
  stage_number: number;
  stage_id: string;
  stage_name: string;
  status: StageExecutionStatus;
  reused_existing_artifact: boolean;
  artifact_id: string | null;
  upstream_invalidated: boolean;
  reason: string;
  blocking_reasons: string[];
  warnings: string[];
  duration_ms: number;
}

export interface PipelineExecutionRun {
  run_id: string;
  trigger_type: string;
  target_stage: number | null;
  target_workspace: string | null;
  dataset_id: string;
  dataset_version: string;
  required_stages: number[];
  overall_status: StageExecutionStatus;
  steps: StageExecutionStepResult[];
  reused_stages: number[];
  executed_stages: number[];
  blocked_stages: number[];
  skipped_stages: number[];
  refusal_safeguards_enforced: boolean;
  started_at: string;
  completed_at: string;
}

export interface BackendModuleDescriptor {
  module_id: string;
  display_name: string;
  stage_numbers: number[];
  implementation_status: ImplementationStatus;
  algorithmic_capabilities_implemented: boolean;
  planned_phase: string;
}

export interface CausalAssumption {
  assumption_id: string;
  name: string;
  description: string;
  status: string;
  testable: boolean;
  verification_method?: string | null;
}

export interface DomainAdapterSummary {
  domain_type: DomainType;
  adapter_id: string;
  display_name: string;
  description: string;
  decision_stakes: string;
  regulatory_context: string[];
  domain_constraints: string[];
  default_assumptions: CausalAssumption[];
  prohibited_interventions: string[];
  implementation_status: ImplementationStatus;
}

export interface FeatureMetadata {
  name: string;
  data_type: 'binary' | 'categorical' | 'ordinal' | 'continuous' | 'count' | 'datetime' | 'text' | 'identifier';
  role:
    | 'treatment'
    | 'outcome'
    | 'confounder'
    | 'mediator'
    | 'instrument'
    | 'collider'
    | 'effect_modifier'
    | 'covariate'
    | 'identifier'
    | 'unassigned';
  description?: string;
  unit?: string | null;
  missing_rate: number;
  missingness_mechanism?: 'mcar' | 'mar' | 'mnar' | 'unknown';
  sensitive_attribute?: boolean;
}

export interface DatasetMetadata {
  dataset_id: string;
  name: string;
  version: string;
  description: string;
  domain: {
    domain_type: DomainType;
    subdomain?: string | null;
    adapter_id: string;
    decision_stakes: 'low' | 'moderate' | 'high' | 'critical';
    regulatory_context?: string[];
    domain_constraints?: string[];
  };
  source_uri: string;
  record_count?: number | null;
  features: FeatureMetadata[];
  missing_data_policy: MissingDataPolicy;
  created_at?: string;
  provenance: {
    source_id: string;
    assumptions_preserved?: string[];
    audit_notes?: string[];
  };
}

export interface DatasetValidationResponse {
  valid: boolean;
  registered: boolean;
  dataset_id: string;
  feature_count: number;
  missing_data_policy: MissingDataPolicy;
  domain_issues: string[];
}

export interface ExperimentCreateRequest {
  name: string;
  domain: DomainType;
  dataset_id?: string | null;
  config_path: string;
  random_seed: number;
  missing_data_policy: MissingDataPolicy;
  hypothesis: string;
  notes?: string;
}

export interface ExperimentRecord {
  experiment_id: string;
  name: string;
  domain: DomainType;
  dataset_id: string | null;
  status: 'configured' | 'registered' | 'not_executed';
  config_path: string;
  random_seed: number;
  missing_data_policy: MissingDataPolicy;
  hypothesis: string;
  notes: string;
  results_available: boolean;
  created_at: string;
}

export interface ContractSchemasSummary {
  count: number;
  contracts: Array<{
    name: string;
    title: string;
    required_fields: string[];
  }>;
}

export interface ApiErrorBody {
  error_code: string;
  message: string;
  details?: unknown;
  request_id?: string | null;
  timestamp?: string;
}

export type DatasetRecordState = 'observed_raw' | 'transformed_processed';

export interface DatasetUploadResponse {
  dataset_id: string;
  metadata: DatasetMetadata;
  file_format: 'csv' | 'xlsx' | 'json';
  original_filename: string;
  file_size_bytes: number;
  sha256_checksum: string;
  raw_storage_path: string;
  record_state: 'observed_raw';
  domain_issues: string[];
  provenance: {
    source_id: string;
    created_at?: string;
    software_version?: string;
    config_hash?: string | null;
    assumptions_preserved?: string[];
    audit_notes?: string[];
    extra_metadata?: Record<string, unknown>;
  };
}

export interface DatasetPreviewResponse {
  dataset_id: string;
  version_id: string;
  record_state: DatasetRecordState;
  total_rows: number;
  total_columns: number;
  offset: number;
  limit: number;
  columns: string[];
  column_roles: Record<string, FeatureMetadata['role']>;
  rows: Array<Record<string, unknown>>;
}

export interface NumericFeatureProfile {
  count: number;
  missing_count: number;
  missing_rate: number;
  mean: number | null;
  std: number | null;
  min: number | null;
  q25: number | null;
  median: number | null;
  q75: number | null;
  max: number | null;
  zero_count: number;
  negative_count: number;
}

export interface CategoryFrequency {
  value: string;
  count: number;
  share: number;
}

export interface CategoricalFeatureProfile {
  count: number;
  missing_count: number;
  missing_rate: number;
  unique_count: number;
  top_values: CategoryFrequency[];
}

export interface FeatureQualityProfile {
  name: string;
  detected_data_type: FeatureMetadata['data_type'];
  role: FeatureMetadata['role'];
  non_null_count: number;
  missing_count: number;
  missing_rate: number;
  unique_count: number;
  is_constant: boolean;
  invalid_type_count: number;
  invalid_examples: string[];
  numeric_stats: NumericFeatureProfile | null;
  categorical_stats: CategoricalFeatureProfile | null;
  warnings: string[];
}

export interface DataQualityReport {
  dataset_id: string;
  version_id: string;
  record_state: DatasetRecordState;
  row_count: number;
  column_count: number;
  total_missing_cells: number;
  overall_missing_rate: number;
  duplicate_row_count: number;
  duplicate_row_rate: number;
  constant_columns: string[];
  invalid_type_columns: Record<string, number>;
  feature_profiles: FeatureQualityProfile[];
  quality_warnings: string[];
  raw_data_modified: false;
  generated_at: string;
}

export type MissingValueStrategy =
  | 'preserve_only'
  | 'flag_and_preserve'
  | 'drop_rows_with_missing'
  | 'mean_impute_explicit'
  | 'median_impute_explicit'
  | 'mode_impute_explicit'
  | 'constant_impute_explicit';

export type ScalingStrategy = 'none' | 'standard_zscore' | 'minmax' | 'robust_iqr';
export type EncodingStrategy = 'none' | 'one_hot' | 'ordinal_explicit';
export type DuplicateStrategy = 'keep_all' | 'drop_exact_duplicates';

export interface PreprocessingConfig {
  duplicates: {
    strategy: DuplicateStrategy;
    subset?: string[] | null;
  };
  feature_selection: {
    include_columns?: string[] | null;
    exclude_columns: string[];
    drop_constant_columns: boolean;
    preserve_causal_roles: boolean;
  };
  missing_values: {
    strategy: MissingValueStrategy;
    columns?: string[] | null;
    fill_value?: string | number | null;
    add_missing_indicators: boolean;
  };
  scaling: {
    strategy: ScalingStrategy;
    columns?: string[] | null;
  };
  encoding: {
    strategy: EncodingStrategy;
    columns?: string[] | null;
    drop_first: boolean;
  };
  notes: string;
}

export interface PreprocessingConfigRecord {
  dataset_id: string;
  config: PreprocessingConfig;
  config_hash: string;
  updated_at: string;
}

export interface TransformationStepAudit {
  step_name: string;
  operation: string;
  parameters: Record<string, unknown>;
  affected_columns: string[];
  rows_before: number;
  rows_after: number;
  columns_before: number;
  columns_after: number;
  cells_modified: number;
  summary: string;
  warnings: string[];
}

export interface PreprocessingResult {
  processed_dataset_id: string;
  source_dataset_id: string;
  record_state: 'transformed_processed';
  raw_dataset_preserved: true;
  config: PreprocessingConfig;
  config_hash: string;
  rows_before: number;
  rows_after: number;
  columns_before: number;
  columns_after: number;
  output_columns: string[];
  preserved_causal_roles: Record<string, string[]>;
  steps_audit: TransformationStepAudit[];
  output_storage_path: string;
  warnings: string[];
  executed_at: string;
}

export interface DatasetDetailResponse {
  dataset_id: string;
  metadata: DatasetMetadata;
  has_tabular_data: boolean;
  record_state: DatasetRecordState;
  file_format?: string | null;
  original_filename?: string | null;
  file_size_bytes?: number | null;
  sha256_checksum?: string | null;
  processed_versions: string[];
  saved_preprocessing_config?: PreprocessingConfigRecord | null;
}

export type PredictiveTaskType = 'classification' | 'regression';

export type PredictiveAlgorithmId =
  | 'logistic_regression'
  | 'decision_tree_classifier'
  | 'random_forest_classifier'
  | 'gradient_boosting_classifier'
  | 'linear_regression'
  | 'decision_tree_regressor'
  | 'random_forest_regressor'
  | 'gradient_boosting_regressor';

export type TrainingStatus = 'pending' | 'running' | 'completed' | 'failed';
export type NumericImputationMode = 'none' | 'mean' | 'median';
export type CategoricalImputationMode = 'none' | 'most_frequent' | 'constant_missing';
export type PipelineScalingMode = 'none' | 'standard' | 'minmax';

export interface SplitConfig {
  test_size: number;
  validation_size: number;
  random_seed: number;
  stratify: boolean;
}

export interface PipelinePreprocessingConfig {
  numeric_imputation: NumericImputationMode;
  categorical_imputation: CategoricalImputationMode;
  numeric_scaling: PipelineScalingMode;
  categorical_encoding: 'one_hot';
}

export interface PredictiveTaskConfig {
  dataset_id: string;
  dataset_version: string;
  task_type: PredictiveTaskType;
  target_column: string;
  feature_columns: string[];
  algorithm: PredictiveAlgorithmId;
  hyperparameters: Record<string, unknown>;
  split: SplitConfig;
  preprocessing: PipelinePreprocessingConfig;
  model_name?: string | null;
  notes: string;
}

export interface AlgorithmDescriptor {
  algorithm_id: PredictiveAlgorithmId;
  display_name: string;
  task_type: PredictiveTaskType;
  supports_probabilities: boolean;
  default_hyperparameters: Record<string, unknown>;
  description: string;
}

export interface PredictiveValidationReport {
  valid: boolean;
  dataset_id: string;
  dataset_version: string;
  task_type: PredictiveTaskType;
  target_column: string;
  feature_columns: string[];
  row_count: number;
  errors: string[];
  warnings: string[];
  missing_value_summary: Record<string, number>;
  constant_features: string[];
  target_leakage_risks: string[];
  unsupported_features: string[];
  inferred_class_labels: string[] | null;
}

export interface ClassificationSplitMetrics {
  split_name: 'train' | 'validation' | 'test';
  sample_count: number;
  accuracy: number;
  precision: number;
  recall: number;
  f1_score: number;
  roc_auc: number | null;
  roc_auc_unavailable_reason: string | null;
  confusion_matrix: number[][];
  class_labels: string[];
}

export interface RegressionPoint {
  actual: number;
  predicted: number;
  residual: number;
}

export interface RegressionSplitMetrics {
  split_name: 'train' | 'validation' | 'test';
  sample_count: number;
  mae: number;
  mse: number;
  rmse: number;
  r2: number | null;
  r2_unavailable_reason: string | null;
  actual_vs_predicted: RegressionPoint[];
}

export interface UncertaintyReadinessSummary {
  probabilities_supported: boolean;
  calibration_evaluated: false;
  uncertainty_estimation_implemented: false;
  status_notice: string;
  evaluation_config: Record<string, unknown>;
  dataset_limitations: string[];
  model_limitations: string[];
}

export interface ModelEvaluationReport {
  model_id: string;
  model_version: string;
  task_type: PredictiveTaskType;
  algorithm: PredictiveAlgorithmId;
  epistemic_status: 'associational_only';
  causal_interpretation_allowed: false;
  classification_metrics: Record<string, ClassificationSplitMetrics> | null;
  regression_metrics: Record<string, RegressionSplitMetrics> | null;
  unavailable_metrics: Record<string, string>;
  uncertainty_readiness: UncertaintyReadinessSummary;
  evaluated_at: string;
}

export interface SplitSummary {
  total_rows: number;
  train_rows: number;
  validation_rows: number;
  test_rows: number;
  test_size_requested: number;
  validation_size_requested: number;
  random_seed: number;
  stratified: boolean;
}

export interface TrainedModelMetadata {
  model_id: string;
  model_version: string;
  model_name: string;
  dataset_id: string;
  dataset_version: string;
  domain_type: DomainType;
  task_type: PredictiveTaskType;
  algorithm: PredictiveAlgorithmId;
  algorithm_display_name: string;
  target_column: string;
  feature_columns: string[];
  feature_dtypes: Record<string, string>;
  numeric_features: string[];
  categorical_features: string[];
  class_labels: string[] | null;
  supports_probabilities: boolean;
  config: PredictiveTaskConfig;
  config_hash: string;
  split_summary: SplitSummary;
  preprocessing_fitted_on: 'train_split_only';
  artifact_path: string;
  training_duration_ms: number;
  epistemic_status: 'associational_only';
  causal_interpretation_allowed: false;
  evaluation: ModelEvaluationReport;
  validation_warnings: string[];
  trained_at: string;
}

export interface TrainingJobStatus {
  job_id: string;
  status: TrainingStatus;
  model_id: string | null;
  model_version: string | null;
  dataset_id: string;
  algorithm: PredictiveAlgorithmId;
  task_type: PredictiveTaskType;
  started_at: string;
  completed_at: string | null;
  error_message: string | null;
}

export interface PredictionResult {
  prediction_id: string;
  model_id: string;
  dataset_id: string;
  target_variable: string;
  epistemic_status: 'associational_only';
  causal_interpretation_allowed: false;
  point_estimate: number | string | null;
  predicted_probabilities: Record<string, number> | null;
  calibration_status: string;
  warnings: string[];
  created_at: string;
}

export interface SinglePredictionResponse {
  prediction: PredictionResult;
  model_version: string;
  algorithm: PredictiveAlgorithmId;
  task_type: PredictiveTaskType;
  probabilities_calibrated: false;
  uncertainty_notice: string;
}

export interface BatchPredictionResponse {
  model_id: string;
  model_version: string;
  algorithm: PredictiveAlgorithmId;
  task_type: PredictiveTaskType;
  count: number;
  predictions: PredictionResult[];
  probabilities_calibrated: false;
  uncertainty_notice: string;
}

export type DiscoveryAlgorithmId = 'pc' | 'ges';
export type PCIndependenceTest = 'fisherz' | 'chisq' | 'gsq';
export type GESScoreFunction = 'local_score_BIC' | 'local_score_BIC_from_cov' | 'local_score_BDeu';
export type GraphStructureType = 'dag' | 'cpdag_partially_directed' | 'undirected' | 'cyclic_invalid';
export type StandardEdgeType = 'directed' | 'undirected' | 'partially_directed' | 'unresolved';
export type EdgeOrigin = 'user_domain_knowledge' | 'algorithm_candidate' | 'algorithm_constrained';

export interface DirectedEdgeSpec {
  source: string;
  target: string;
  rationale: string;
}

export interface TemporalTier {
  tier: number;
  variables: string[];
  description: string;
}

export interface DomainKnowledgeConstraints {
  required_edges: DirectedEdgeSpec[];
  forbidden_edges: DirectedEdgeSpec[];
  temporal_tiers: TemporalTier[];
  variable_roles: Record<string, FeatureMetadata['role']>;
  known_domain_constraints: string[];
  potential_confounders: string[];
  suspected_latent_confounders: string[];
  background_assumptions: string[];
}

export interface DiscoveryStabilityConfig {
  enabled: boolean;
  bootstrap_resamples: number;
  sample_fraction: number;
  random_seed: number;
}

export interface DiscoveryConfig {
  dataset_id: string;
  dataset_version: string;
  selected_variables: string[];
  algorithm: DiscoveryAlgorithmId;
  alpha: number;
  independence_test: PCIndependenceTest;
  score_function: GESScoreFunction;
  max_parents: number | null;
  missing_data_policy: MissingDataPolicy;
  random_seed: number;
  domain_knowledge: DomainKnowledgeConstraints;
  stability: DiscoveryStabilityConfig;
  graph_name?: string | null;
  notes: string;
}

export interface DiscoveryAlgorithmDescriptor {
  algorithm_id: DiscoveryAlgorithmId;
  display_name: string;
  paradigm: 'constraint_based' | 'score_based';
  library_name: string;
  library_version: string;
  method_details: string;
  statistical_assumptions: string[];
  data_requirements: string[];
  supported_variable_types: string[];
  known_limitations: string[];
  reproducibility_notes: string;
  default_parameters: Record<string, unknown>;
}

export interface DiscoveryValidationReport {
  valid: boolean;
  dataset_id: string;
  dataset_version: string;
  algorithm: DiscoveryAlgorithmId;
  selected_variables: string[];
  row_count: number;
  errors: string[];
  warnings: string[];
  missing_value_summary: Record<string, number>;
  constant_variables: string[];
  unsupported_variables: string[];
  constraint_conflicts: string[];
  sample_size_warnings: string[];
}

export interface CandidateGraphNode {
  node_id: string;
  feature_name: string;
  data_type: FeatureMetadata['data_type'];
  variable_role: FeatureMetadata['role'];
  source_dataset: string;
  domain_type: DomainType;
  temporal_tier: number | null;
  is_latent: boolean;
  domain_metadata: Record<string, unknown>;
}

export interface CandidateGraphEdge {
  edge_id: string;
  source: string;
  target: string;
  edge_type: StandardEdgeType;
  discovery_method: string;
  origin: EdgeOrigin;
  orientation_status: string;
  stability_frequency: number | null;
  supporting_metadata: Record<string, unknown>;
}

export interface CandidateCausalGraph {
  graph_id: string;
  name: string;
  dataset_id: string;
  dataset_version: string;
  domain_type: DomainType;
  structure_type: GraphStructureType;
  epistemic_status: 'causal_hypothesized';
  is_validated_causal_model: false;
  nodes: CandidateGraphNode[];
  edges: CandidateGraphEdge[];
  directed_edge_count: number;
  undirected_edge_count: number;
  partially_directed_edge_count: number;
  unresolved_edge_count: number;
  user_specified_edge_count: number;
  algorithm_candidate_edge_count: number;
}

export interface GraphValidationReport {
  valid: boolean;
  structure_type: GraphStructureType;
  is_dag: boolean;
  is_partially_directed: boolean;
  has_cycles: boolean;
  cycle_paths: string[][];
  invalid_node_references: string[];
  duplicate_edges: string[];
  self_loops: string[];
  constraint_violations: string[];
  errors: string[];
  warnings: string[];
}

export interface EdgeStabilitySummary {
  edge_key: string;
  source: string;
  target: string;
  edge_type: StandardEdgeType;
  resample_frequency: number;
  resamples_present: number;
  total_resamples: number;
  interpretation_note: string;
}

export interface DiscoveryResultRecord {
  result_id: string;
  graph_id: string;
  dataset_id: string;
  dataset_version: string;
  schema_hash: string | null;
  selected_variables: string[];
  algorithm: DiscoveryAlgorithmId;
  algorithm_display_name: string;
  library_versions: Record<string, string>;
  parameters: Record<string, unknown>;
  random_seed: number;
  preprocessing_note: string;
  config: DiscoveryConfig;
  config_hash: string;
  user_domain_knowledge: DomainKnowledgeConstraints;
  candidate_graph: CandidateCausalGraph;
  graph_validation: GraphValidationReport;
  assumptions: CausalAssumption[];
  limitations: string[];
  validation_warnings: string[];
  stability_results: EdgeStabilitySummary[] | null;
  stability_disclaimer: string | null;
  execution_duration_ms: number;
  executed_at: string;
  epistemic_disclaimer: string;
}

export interface DiscoveryJobStatus {
  job_id: string;
  status: 'pending' | 'running' | 'completed' | 'failed';
  result_id: string | null;
  graph_id: string | null;
  dataset_id: string;
  algorithm: DiscoveryAlgorithmId;
  started_at: string;
  completed_at: string | null;
  error_message: string | null;
}

export interface DiscoveryComparisonReport {
  result_ids: string[];
  algorithms_compared: Record<string, string>;
  shared_variables: string[];
  shared_skeleton_edges: string[];
  shared_directed_edges: string[];
  unique_edges_by_result: Record<string, string[]>;
  orientation_disagreements: Array<{
    pair: string;
    orientations_by_result: Record<string, string>;
  }>;
  skeleton_jaccard_similarity: number;
  directed_jaccard_similarity: number;
  interpretation_note: string;
}

// ==================================================
// Phase 5: Causal Identification (Stage 6) & Effect Estimation (Stage 7)
// ==================================================

export type IdentificationMethodId = 'backdoor' | 'frontdoor' | 'instrumental_variable';
export type IdentificationStatus =
  | 'identifiable_under_assumptions'
  | 'not_identifiable'
  | 'insufficient_graph_information'
  | 'unsupported_identification_method'
  | 'invalid_causal_query';
export type Stage7EligibilityStatus =
  | 'validated_and_eligible'
  | 'requires_revalidation'
  | 'rejected_temporal_violation'
  | 'rejected_invalid_adjustment_set'
  | 'rejected_dataset_graph_mismatch'
  | 'rejected_not_identifiable'
  | 'rejected_unsupported_method';

export interface IdentificationRevalidationSummary {
  eligibility_status: Stage7EligibilityStatus;
  eligible_for_estimation: boolean;
  status_label: string;
  reasons: string[];
  temporal_violations: string[];
  adjustment_set_violations: string[];
  ownership_violations: string[];
  graph_ambiguity_reasons?: string[];
  identification_failure_reasons?: string[];
  estimator_incompatibility_reasons?: string[];
  validated_against_current_rules: boolean;
}
export type StudyDesignType = 'observational' | 'experimental_rct' | 'quasi_experimental';
export type EstimandType = 'ATE' | 'ATT' | 'ATC' | 'CATE' | 'ITE' | 'NDE' | 'NIE';

export interface IdentificationMethodDescriptor {
  method_id: IdentificationMethodId;
  display_name: string;
  criterion_summary: string;
  graphical_requirements: string[];
  statistical_assumptions: string[];
  known_limitations: string[];
  supports_cpdag_analysis: boolean;
  supported_estimands: EstimandType[];
  library_name: string;
  library_version: string;
}

export interface CausalQuery {
  dataset_id: string;
  dataset_version: string;
  graph_id?: string | null;
  inline_graph?: CandidateCausalGraph | null;
  treatment: string;
  outcome: string;
  method: IdentificationMethodId;
  estimand_type: EstimandType;
  candidate_instruments: string[];
  unobserved_confounders: string[];
  study_design: StudyDesignType;
  evaluate_admissible_cpdag_orientations: boolean;
  max_admissible_orientations: number;
  measurement_limitations: string[];
  notes: string;
}

export interface CausalQueryValidationReport {
  valid: boolean;
  dataset_id: string;
  dataset_version: string;
  graph_id: string | null;
  treatment: string;
  outcome: string;
  method: IdentificationMethodId;
  graph_structure_type: GraphStructureType | null;
  dataset_row_count: number;
  treatment_support_summary: Record<string, unknown>;
  outcome_support_summary: Record<string, unknown>;
  errors: string[];
  warnings: string[];
  sample_size_warnings: string[];
}

export interface AdjustmentSetCandidate {
  variables: string[];
  is_minimal: boolean;
  criterion: IdentificationMethodId;
  blocks_all_backdoor_paths: boolean;
  contains_descendants_of_treatment: boolean;
  explanation: string;
}

export interface FrontdoorCandidate {
  mediators: string[];
  intercepts_all_directed_paths: boolean;
  no_unblocked_treatment_mediator_backdoor: boolean;
  treatment_blocks_mediator_outcome_backdoor: boolean;
  satisfies_frontdoor: boolean;
  explanation: string;
}

export interface InstrumentalVariableAssessment {
  instrument: string;
  relevance_graph_supported: boolean;
  exclusion_graph_supported: boolean;
  independence_graph_supported: boolean;
  eligible_under_graph: boolean;
  untestable_assumptions: string[];
  warnings: string[];
  explanation: string;
}

export interface CPDAGAdmissibleOrientation {
  orientation_id: string;
  oriented_edges: string[];
  edge_directions: Record<string, string>;
  differences_from_reference: string[];
  is_identifiable: boolean;
  valid_adjustment_sets: string[][];
  minimal_adjustment_sets: string[][];
  explanation: string;
}

export interface CPDAGUnresolvedEdgeDiagnostic {
  edge_key: string;
  node_a: string;
  node_b: string;
  causes_adjustment_disagreement: boolean;
  causes_identifiability_disagreement: boolean;
  affected_orientation_pairs: string[];
  adjustment_sets_when_forward: string[][];
  adjustment_sets_when_reverse: string[][];
  explanation: string;
  suggested_constraint_guidance: string;
}

export interface CPDAGOrientationSummary {
  has_unresolved_orientations: boolean;
  unresolved_edge_count: number;
  orientations_evaluated: number;
  orientations_truncated: boolean;
  all_orientations_identifiable: boolean;
  invariant_adjustment_sets: string[][];
  explanation: string;
  evaluated_orientations?: CPDAGAdmissibleOrientation[];
  unresolved_edge_diagnostics?: CPDAGUnresolvedEdgeDiagnostic[];
  disagreement_edges?: string[];
  constraint_guidance?: string[];
}

export interface StagedDiscoveryConstraintDraft {
  datasetId: string;
  sourceGraphId: string;
  requiredEdges: DirectedEdgeSpec[];
  forbiddenEdges: DirectedEdgeSpec[];
  temporalTiers: TemporalTier[];
  note: string;
}

export interface IdentificationResultRecord {
  identification_id: string;
  dataset_id: string;
  dataset_version: string;
  schema_hash: string | null;
  graph_id: string;
  graph_name: string;
  graph_structure_type: GraphStructureType;
  graph_is_fully_directed: boolean;
  graph_is_validated_causal_model: false;
  graph_validation_status: boolean;
  treatment: string;
  outcome: string;
  estimand_type: EstimandType;
  method: IdentificationMethodId;
  status: IdentificationStatus;
  is_identifiable: boolean;
  identified_confounders: string[];
  recommended_adjustment_set: string[] | null;
  valid_adjustment_sets: AdjustmentSetCandidate[];
  frontdoor_candidates: FrontdoorCandidate[];
  iv_assessments: InstrumentalVariableAssessment[];
  cpdag_orientation_summary: CPDAGOrientationSummary | null;
  study_design: StudyDesignType;
  causal_sufficiency_assumed: boolean;
  unmeasured_confounding_possible: boolean;
  consistency_and_positivity_assumed: boolean;
  conditional_exchangeability_assumed: boolean;
  measurement_limitations: string[];
  selection_bias_warning: string;
  identification_assumptions: CausalAssumption[];
  warnings: string[];
  failure_explanations: string[];
  query: CausalQuery;
  config_hash: string;
  sample_size: number;
  library_versions: Record<string, string>;
  execution_duration_ms: number;
  executed_at: string;
  epistemic_status: string;
  epistemic_disclaimer: string;
  storage_path: string;
  current_revalidation?: IdentificationRevalidationSummary | null;
}

export type EstimatorId =
  | 'outcome_regression_g_computation'
  | 'iptw'
  | 'propensity_score_matching'
  | 'doubly_robust_aipw'
  | 'linear_adjustment';

export type NuisanceModelType =
  | 'linear_regression'
  | 'ridge'
  | 'logistic_regression'
  | 'random_forest'
  | 'gradient_boosting';

export type EstimationStatus =
  | 'estimated_under_assumptions'
  | 'refused_unidentified'
  | 'refused_positivity_violation'
  | 'refused_invalid_configuration'
  | 'failed';

export interface EstimatorDescriptor {
  estimator_id: EstimatorId;
  display_name: string;
  family: string;
  supported_treatment_types: string[];
  supported_outcome_types: string[];
  supported_estimands: EstimandType[];
  statistical_assumptions: string[];
  data_requirements: string[];
  known_limitations: string[];
  default_parameters: Record<string, unknown>;
  library_stack: string[];
}

export interface EstimationConfig {
  identification_id: string;
  estimator: EstimatorId;
  estimator_selection_rationale: string;
  adjustment_variables?: string[] | null;
  estimand_type: EstimandType;
  outcome_model?: NuisanceModelType | null;
  propensity_model: NuisanceModelType;
  use_cross_fitting: boolean;
  n_folds: number;
  propensity_clip_min: number;
  propensity_clip_max: number;
  strict_positivity_refusal: boolean;
  max_outside_support_fraction: number;
  max_extreme_weight_fraction: number;
  matching_k_neighbors: number;
  matching_caliper_std: number | null;
  matching_with_replacement: boolean;
  include_treatment_covariate_interactions: boolean;
  confidence_level: number;
  bootstrap_replicates: number;
  missing_data_policy: MissingDataPolicy;
  random_seed: number;
  notes: string;
}

export interface EstimationValidationReport {
  valid: boolean;
  can_proceed: boolean;
  identification_id: string;
  estimator: EstimatorId;
  eligibility_status?: Stage7EligibilityStatus | null;
  refusal_reason: string | null;
  sample_size: number;
  treated_count: number | null;
  control_count: number | null;
  adjustment_variables: string[];
  missing_value_summary: Record<string, number>;
  errors: string[];
  warnings: string[];
}

export interface EffectQuantityEstimate {
  estimand: EstimandType;
  estimate: number | null;
  standard_error: number | null;
  ci_lower: number | null;
  ci_upper: number | null;
  confidence_level: number;
  ci_method: string;
  p_value: number | null;
  supported: boolean;
  unavailable_reason: string | null;
}

export interface CovariateBalanceMetric {
  covariate: string;
  smd_before: number | null;
  smd_after: number | null;
  variance_ratio_before: number | null;
  variance_ratio_after: number | null;
  balanced_after: boolean | null;
}

export interface PropensityOverlapDiagnostics {
  applicable: boolean;
  propensity_min: number | null;
  propensity_max: number | null;
  treated_propensity_mean: number | null;
  control_propensity_mean: number | null;
  overlap_region_min: number | null;
  overlap_region_max: number | null;
  share_outside_common_support: number | null;
  share_clipped: number | null;
  positivity_adequate: boolean | null;
  warnings: string[];
}

export interface WeightDiagnostics {
  applicable: boolean;
  weight_min: number | null;
  weight_max: number | null;
  weight_mean: number | null;
  weight_p95: number | null;
  weight_p99: number | null;
  effective_sample_size_total: number | null;
  effective_sample_size_treated: number | null;
  effective_sample_size_control: number | null;
  ess_ratio: number | null;
  extreme_weight_count: number;
  extreme_weight_fraction: number;
  weights_stable: boolean | null;
  warnings: string[];
}

export interface MatchingDiagnostics {
  applicable: boolean;
  matched_treated_count: number;
  unmatched_treated_count: number;
  matched_control_count: number;
  caliper_used: number | null;
  mean_match_distance: number | null;
  warnings: string[];
}

export interface UncertaintyBreakdown {
  statistical_uncertainty_note: string;
  model_uncertainty_note: string;
  identification_uncertainty_note: string;
  data_limitations: string[];
  narrow_ci_caveat: string;
}

export interface EstimationDiagnosticsReport {
  sample_size: number;
  rows_dropped_for_missing: number;
  treated_count: number | null;
  control_count: number | null;
  effective_sample_size: number | null;
  model_specification: Record<string, unknown>;
  model_converged: boolean;
  convergence_notes: string[];
  propensity_overlap: PropensityOverlapDiagnostics;
  weight_diagnostics: WeightDiagnostics;
  matching_diagnostics: MatchingDiagnostics;
  covariate_balance: CovariateBalanceMetric[];
  max_abs_smd_before: number | null;
  max_abs_smd_after: number | null;
  balance_adequate: boolean | null;
  specification_sensitivity_note: string;
  diagnostic_warnings: string[];
}

export interface EstimationResultRecord {
  estimation_id: string;
  identification_id: string;
  dataset_id: string;
  dataset_version: string;
  schema_hash: string | null;
  graph_id: string;
  graph_structure_type: GraphStructureType;
  graph_is_fully_directed: boolean;
  graph_is_validated_causal_model: false;
  graph_validation_status: boolean;
  treatment: string;
  outcome: string;
  identification_method: IdentificationMethodId;
  adjustment_set: string[];
  estimator: EstimatorId;
  estimator_display_name: string;
  estimator_version: string;
  estimator_selection_reason: string;
  estimator_parameters: Record<string, unknown>;
  status: EstimationStatus;
  refusal_reason: string | null;
  ate: EffectQuantityEstimate;
  att: EffectQuantityEstimate;
  diagnostics: EstimationDiagnosticsReport;
  uncertainty_breakdown: UncertaintyBreakdown;
  causal_effect_identified: boolean;
  study_design: StudyDesignType;
  causal_sufficiency_assumed: boolean;
  unmeasured_confounding_possible: boolean;
  consistency_and_positivity_assumed: boolean;
  conditional_exchangeability_assumed: boolean;
  measurement_limitations: string[];
  selection_bias_warning: string;
  assumptions: CausalAssumption[];
  limitations: string[];
  warnings: string[];
  preprocessing_note: string;
  random_seed: number;
  config: EstimationConfig;
  config_hash: string;
  library_versions: Record<string, string>;
  execution_duration_ms: number;
  executed_at: string;
  epistemic_status: string;
  epistemic_disclaimer: string;
  storage_path: string;
}

export interface EstimationComparisonItem {
  estimation_id: string;
  identification_id: string;
  estimator: EstimatorId;
  estimator_display_name: string;
  status: EstimationStatus;
  ate_estimate: number | null;
  ate_se: number | null;
  ate_ci_lower: number | null;
  ate_ci_upper: number | null;
  att_estimate: number | null;
  max_abs_smd_after: number | null;
  effective_sample_size: number | null;
  positivity_adequate: boolean | null;
}

export interface EstimationComparisonReport {
  estimation_ids: string[];
  same_identification_context: boolean;
  treatment: string | null;
  outcome: string | null;
  items: EstimationComparisonItem[];
  ate_min: number | null;
  ate_max: number | null;
  ate_spread: number | null;
  all_ate_cis_overlap: boolean | null;
  sign_consistent: boolean | null;
  interpretation_note: string;
}

// ==================================================
// Phase 6: Counterfactual and Intervention Engine (Stage 8)
// ==================================================

export type SCMMethodId = 'linear_additive_noise' | 'mixed_linear_logistic';
export type CounterfactualRunType = 'scm_fit' | 'intervention' | 'counterfactual';
export type CounterfactualExecutionStatus =
  | 'completed_under_assumptions'
  | 'refused_ineligible'
  | 'refused_non_identifiable'
  | 'failed';

export interface SCMMethodDescriptor {
  method_id: SCMMethodId;
  display_name: string;
  equation_form: string;
  supported_variable_types: string[];
  statistical_assumptions: string[];
  known_limitations: string[];
  supports_do_operator: boolean;
  supports_abduction: boolean;
  library_stack: string[];
}

export interface SCMConfig {
  dataset_id: string;
  dataset_version: string;
  graph_id?: string | null;
  inline_graph?: CandidateCausalGraph | null;
  identification_id?: string | null;
  method: SCMMethodId;
  study_design: StudyDesignType;
  graph_independently_validated: boolean;
  research_mode_acknowledged: boolean;
  missing_data_policy: MissingDataPolicy;
  bootstrap_replicates: number;
  random_seed: number;
  scm_name?: string | null;
  notes: string;
}

export type SCMRuntimeStatus =
  | 'executable_in_memory'
  | 'historical_read_only_needs_refit';

export interface SCMRuntimeState {
  status: SCMRuntimeStatus;
  executable: boolean;
  has_in_memory_residual_state: boolean;
  requires_refit: boolean;
  status_label: string;
  reason: string;
  dataset_ownership_valid: boolean;
  graph_ownership_valid: boolean;
  ownership_warnings: string[];
}

export interface SCMValidationReport {
  valid: boolean;
  eligible: boolean;
  refusal_reason: string | null;
  dataset_id: string;
  dataset_version: string;
  graph_id: string | null;
  identification_id: string | null;
  graph_structure_type: GraphStructureType | null;
  topological_order: string[];
  sample_size: number;
  missing_value_summary: Record<string, number>;
  unsupported_columns: string[];
  binary_variables?: string[];
  binary_endogenous_children?: string[];
  continuous_variables?: string[];
  recommended_method?: SCMMethodId | null;
  errors: string[];
  warnings: string[];
}

export interface StructuralEquationSpec {
  variable: string;
  parents: string[];
  equation_type: string;
  intercept: number;
  coefficients: Record<string, number>;
  residual_mean: number;
  residual_std: number;
  r_squared: number | null;
  sample_size: number;
  observed_min: number;
  observed_max: number;
  observed_p05: number;
  observed_p95: number;
  is_binary_observed: boolean;
  condition_number: number | null;
  formula_display: string;
  assumptions: string[];
}

export interface SCMDiagnosticsReport {
  sample_size: number;
  rows_dropped_for_missing: number;
  equation_count: number;
  mean_r_squared: number | null;
  max_residual_std: number | null;
  residual_summary: Record<string, Record<string, number>>;
  collinearity_warnings: string[];
  model_fit_caveat: string;
}

export interface SCMModelRecord {
  scm_id: string;
  scm_name: string;
  dataset_id: string;
  dataset_version: string;
  schema_hash: string | null;
  graph_id: string;
  graph_name: string;
  graph_structure_type: GraphStructureType;
  graph_is_fully_directed: boolean;
  graph_independently_validated: boolean;
  identification_id: string | null;
  identification_compatible: boolean | null;
  method: SCMMethodId;
  method_display_name: string;
  topological_order: string[];
  equations: StructuralEquationSpec[];
  diagnostics: SCMDiagnosticsReport;
  study_design: StudyDesignType;
  causal_sufficiency_assumed: boolean;
  unmeasured_confounding_possible: boolean;
  research_mode_unverified: boolean;
  assumptions: CausalAssumption[];
  limitations: string[];
  warnings: string[];
  config: SCMConfig;
  config_hash: string;
  random_seed: number;
  library_versions: Record<string, string>;
  execution_duration_ms: number;
  executed_at: string;
  epistemic_status: string;
  epistemic_disclaimer: string;
  storage_path: string;
  runtime_state?: SCMRuntimeState | null;
}

export interface CounterfactualUncertaintyInfo {
  standard_error: number | null;
  ci_lower: number | null;
  ci_upper: number | null;
  confidence_level: number;
  uncertainty_method: string;
  uncertainty_available: boolean;
  statistical_uncertainty_note: string;
  model_uncertainty_note: string;
  identification_uncertainty_note: string;
  data_limitations: string[];
  narrow_ci_caveat: string;
}

export interface InterventionSupportCheck {
  variable: string;
  intervened_value: number;
  observed_min: number;
  observed_max: number;
  observed_p05: number;
  observed_p95: number;
  is_binary_observed: boolean;
  out_of_observed_range: boolean;
  out_of_core_support: boolean;
  warning: string | null;
}

export interface InterventionDiagnosticsReport {
  affected_descendants: string[];
  unaffected_variables: string[];
  support_checks: InterventionSupportCheck[];
  extrapolation_detected: boolean;
  extrapolation_warnings: string[];
  n_samples_propagated: number;
  sensitivity_note: string;
}

export interface InterventionRequest {
  scm_id: string;
  interventions: Record<string, number>;
  target_outcome: string;
  reference_interventions?: Record<string, number> | null;
  confidence_level: number;
  allow_extrapolation: boolean;
  random_seed: number;
  scenario_name?: string | null;
  notes: string;
}

export interface InterventionValidationReport {
  valid: boolean;
  eligible: boolean;
  refusal_reason: string | null;
  scm_id: string;
  target_outcome: string;
  intervened_variables: string[];
  affected_descendants: string[];
  out_of_range_variables: string[];
  support_checks: InterventionSupportCheck[];
  extrapolation_warnings: string[];
  errors: string[];
  warnings: string[];
}

export interface InterventionResultRecord {
  run_id: string;
  run_type: 'intervention';
  scm_id: string;
  dataset_id: string;
  dataset_version: string;
  schema_hash: string | null;
  graph_id: string;
  graph_structure_type: GraphStructureType;
  graph_independently_validated: boolean;
  identification_id: string | null;
  scenario_name: string;
  interventions: Record<string, number>;
  reference_interventions: Record<string, number> | null;
  target_outcome: string;
  baseline_outcome_mean: number;
  baseline_outcome_std: number;
  intervened_outcome_mean: number;
  intervened_outcome_std: number;
  outcome_difference: number;
  all_variable_means_baseline: Record<string, number>;
  all_variable_means_intervened: Record<string, number>;
  affected_descendants: string[];
  status: CounterfactualExecutionStatus;
  uncertainty: CounterfactualUncertaintyInfo;
  diagnostics: InterventionDiagnosticsReport;
  study_design: StudyDesignType;
  research_mode_unverified: boolean;
  assumptions: CausalAssumption[];
  limitations: string[];
  warnings: string[];
  provenance: Record<string, unknown>;
  random_seed: number;
  library_versions: Record<string, string>;
  execution_duration_ms: number;
  executed_at: string;
  epistemic_status: string;
  epistemic_disclaimer: string;
  storage_path: string;
  runtime_state?: SCMRuntimeState | null;
}

export interface CounterfactualRequest {
  scm_id: string;
  factual_observation?: Record<string, number> | null;
  dataset_row_index?: number | null;
  interventions: Record<string, number>;
  target_outcome: string;
  confidence_level: number;
  allow_extrapolation: boolean;
  random_seed: number;
  notes: string;
}

export interface AbductionSummary {
  abduction_method: string;
  exogenous_identifiable: boolean;
  inferred_exogenous_noise: Record<string, number>;
  reconstructed_factual_values: Record<string, number>;
  max_factual_reconstruction_error: number;
  explanation: string;
}

export interface CounterfactualResultRecord {
  run_id: string;
  run_type: 'counterfactual';
  scm_id: string;
  dataset_id: string;
  dataset_version: string;
  schema_hash: string | null;
  graph_id: string;
  graph_structure_type: GraphStructureType;
  graph_independently_validated: boolean;
  identification_id: string | null;
  target_outcome: string;
  factual_inputs: Record<string, number>;
  factual_observed_outcome: number;
  interventions: Record<string, number>;
  abduction: AbductionSummary;
  counterfactual_values: Record<string, number>;
  counterfactual_outcome: number;
  individual_difference: number;
  affected_descendants: string[];
  status: CounterfactualExecutionStatus;
  uncertainty: CounterfactualUncertaintyInfo;
  diagnostics: InterventionDiagnosticsReport;
  study_design: StudyDesignType;
  research_mode_unverified: boolean;
  assumptions: CausalAssumption[];
  limitations: string[];
  warnings: string[];
  provenance: Record<string, unknown>;
  random_seed: number;
  library_versions: Record<string, string>;
  execution_duration_ms: number;
  executed_at: string;
  epistemic_status: string;
  epistemic_disclaimer: string;
  storage_path: string;
  runtime_state?: SCMRuntimeState | null;
}

export interface CounterfactualRunSummary {
  run_id: string;
  run_type: CounterfactualRunType;
  scm_id: string;
  dataset_id: string;
  graph_id: string;
  target_outcome: string;
  interventions: Record<string, number>;
  status: CounterfactualExecutionStatus;
  effect_summary: number | null;
  extrapolation_detected: boolean;
  executed_at: string;
}

export interface InterventionComparisonItem {
  run_id: string;
  scm_id: string;
  scenario_name: string;
  target_outcome: string;
  interventions: Record<string, number>;
  baseline_outcome_mean: number;
  intervened_outcome_mean: number;
  outcome_difference: number;
  standard_error: number | null;
  ci_lower: number | null;
  ci_upper: number | null;
  extrapolation_detected: boolean;
}

export interface InterventionComparisonReport {
  run_ids: string[];
  same_scm_and_outcome: boolean;
  target_outcome: string | null;
  items: InterventionComparisonItem[];
  best_scenario_run_id: string | null;
  outcome_range: [number, number] | null;
  interpretation_note: string;
}

// ==================================================
// Phase 7: Explainability Engine (Stage 9)
// ==================================================

export type ExplanationType =
  | 'predictive_global'
  | 'predictive_local'
  | 'predictive_comparison'
  | 'causal_graph'
  | 'causal_identification'
  | 'causal_effect'
  | 'causal_pathways'
  | 'causal_mediation'
  | 'intervention'
  | 'counterfactual';

export type ExplainabilityMethodId =
  | 'permutation_importance'
  | 'model_coefficients'
  | 'tree_feature_importance'
  | 'shap_linear_exact'
  | 'shap_interventional_sampling'
  | 'local_linear_decomposition'
  | 'causal_graph_structure'
  | 'identification_explanation'
  | 'effect_estimation_explanation'
  | 'scm_pathway_decomposition'
  | 'scm_mediation_analysis'
  | 'intervention_mechanism_explanation'
  | 'counterfactual_abduction_explanation';

export type ExplanationStatus =
  | 'completed_under_assumptions'
  | 'qualified_with_warnings'
  | 'refused_ineligible';

export interface ExplainabilityMethodDescriptor {
  method_id: ExplainabilityMethodId;
  display_name: string;
  category: 'predictive_associational' | 'causal_structural';
  scope: 'global' | 'local' | 'structural';
  supported_model_families: string[];
  assumptions: string[];
  limitations: string[];
  produces_causal_evidence: boolean;
  library_stack: string[];
}

export interface ExplanationValidationRequest {
  explanation_type: ExplanationType;
  method: ExplainabilityMethodId;
  model_id?: string | null;
  graph_id?: string | null;
  identification_id?: string | null;
  estimation_id?: string | null;
  scm_id?: string | null;
  run_id?: string | null;
  treatment?: string | null;
  outcome?: string | null;
}

export interface ExplanationValidationReport {
  valid: boolean;
  eligible: boolean;
  refusal_reason: string | null;
  explanation_type: ExplanationType;
  method: ExplainabilityMethodId;
  errors: string[];
  warnings: string[];
}

export interface PredictiveGlobalExplanationRequest {
  model_id: string;
  method: ExplainabilityMethodId;
  n_repeats?: number;
  max_background_samples?: number;
  random_seed?: number;
}

export interface PredictiveLocalExplanationRequest {
  model_id: string;
  method: ExplainabilityMethodId;
  record?: Record<string, unknown> | null;
  dataset_row_index?: number | null;
  prediction_id?: string | null;
  max_background_samples?: number;
  n_shapley_permutations?: number;
  random_seed?: number;
}

export interface CausalGraphExplanationRequest {
  graph_id: string;
  treatment?: string | null;
  outcome?: string | null;
  max_paths?: number;
}

export interface CausalPathwayExplanationRequest {
  scm_id: string;
  treatment: string;
  outcome: string;
  max_paths?: number;
}

export interface CausalMediationExplanationRequest {
  scm_id: string;
  treatment: string;
  outcome: string;
  mediators?: string[] | null;
  identification_id?: string | null;
  assume_sequential_ignorability?: boolean;
}

export interface FeatureAttributionItem {
  feature: string;
  attribution_value: number;
  abs_attribution: number;
  std_error: number | null;
  rank: number;
  direction: 'positive' | 'negative' | 'unsigned';
  transformed_terms: string[];
}

export interface CausalPathwayItem {
  path_id: string;
  nodes: string[];
  path_display: string;
  pathway_type: 'direct' | 'indirect_mediated' | 'confounding_backdoor' | 'undirected_ambiguous';
  edge_coefficients: number[];
  path_contribution: number | null;
  is_fully_directed: boolean;
  note: string;
}

export interface ExplanationUncertaintyInfo {
  statistical_uncertainty_note: string;
  model_uncertainty_note: string;
  identification_uncertainty_note: string;
  structural_uncertainty_note: string;
  data_limitations: string[];
  method_limitations: string[];
  reliability_engine_notice: string;
}

export interface ExplanationDiagnosticsReport {
  correlated_feature_pairs: Array<Record<string, unknown>>;
  attribution_stability_warnings: string[];
  additivity_check_error: number | null;
  graph_unresolved_edge_count: number;
  assumption_gaps: string[];
  quality_notes: string[];
}

export interface ExplanationResultRecord {
  explanation_id: string;
  explanation_type: ExplanationType;
  method: ExplainabilityMethodId;
  method_display_name: string;
  status: ExplanationStatus;
  dataset_id: string | null;
  dataset_schema_hash: string | null;
  model_id: string | null;
  prediction_id: string | null;
  graph_id: string | null;
  graph_structure_type: GraphStructureType | null;
  identification_id: string | null;
  estimation_id: string | null;
  scm_id: string | null;
  counterfactual_run_id: string | null;
  is_causal_claim: boolean;
  epistemic_status: string;
  epistemic_disclaimer: string;
  association_vs_causation_notice: string;
  summary: string;
  feature_attributions: FeatureAttributionItem[];
  baseline_value: number | null;
  predicted_value: number | null;
  prediction_target: string | null;
  pathways: CausalPathwayItem[];
  structured_breakdown: Record<string, unknown>;
  assumptions: CausalAssumption[];
  warnings: string[];
  limitations: string[];
  diagnostics: ExplanationDiagnosticsReport;
  uncertainty: ExplanationUncertaintyInfo;
  reference_data_summary: Record<string, unknown>;
  provenance: Record<string, unknown>;
  random_seed: number | null;
  library_versions: Record<string, string>;
  execution_duration_ms: number;
  executed_at: string;
  storage_path: string;
}

export interface ExplanationSummary {
  explanation_id: string;
  explanation_type: ExplanationType;
  method: ExplainabilityMethodId;
  status: ExplanationStatus;
  is_causal_claim: boolean;
  epistemic_status: string;
  dataset_id: string | null;
  source_artifact_id: string | null;
  summary: string;
  executed_at: string;
}

export interface PredictiveComparisonReport {
  explanation_ids: string[];
  same_model_id: boolean;
  model_id: string | null;
  methods_compared: Record<string, string>;
  shared_features: string[];
  top3_overlap_jaccard: number | null;
  spearman_rank_correlation: number | null;
  feature_ranks_by_explanation: Record<string, Record<string, number>>;
  interpretation_note: string;
}

// ==================================================
// Phase 8: Reliability & Uncertainty Evaluation (Stage 10)
// ==================================================

export type ReliabilityGateStatus =
  | 'reliable_within_evaluated_scope'
  | 'reliable_with_caveats'
  | 'insufficient_evidence'
  | 'unreliable'
  | 'not_evaluable';

export type ReliabilityEvaluationType =
  | 'predictive_reliability'
  | 'predictive_calibration'
  | 'predictive_uncertainty'
  | 'causal_reliability'
  | 'scm_reliability'
  | 'counterfactual_reliability'
  | 'distribution_shift'
  | 'integrated_reliability';

export type CalibrationMethodOption =
  | 'none_evaluate_only'
  | 'platt_scaling'
  | 'isotonic_regression';

export type UncertaintyComponentType =
  | 'statistical'
  | 'model'
  | 'data'
  | 'identification'
  | 'structural'
  | 'methodological'
  | 'distribution_shift';

export interface ReliabilityMethodDescriptor {
  method_id: string;
  display_name: string;
  category: string;
  assumptions: string[];
  limitations: string[];
  outputs_summary: string[];
  library_stack: string[];
}

export interface ReliabilityFinding {
  dimension: string;
  status: ReliabilityGateStatus;
  evidence: Record<string, unknown>;
  threshold_or_criterion: string;
  reason: string;
  severity: 'info' | 'warning' | 'critical';
  limitations: string[];
  recommended_additional_evidence: string[];
}

export interface UncertaintyComponentEntry {
  component: UncertaintyComponentType;
  evaluated: boolean;
  available: boolean;
  quantified_or_qualitative: 'quantified' | 'qualitative' | 'unavailable';
  method_used: string | null;
  available_evidence: string;
  result_summary: string;
  numeric_estimate: number | null;
  limitations: string[];
}

export interface UncertaintyDecompositionReport {
  components: UncertaintyComponentEntry[];
  no_arbitrary_aggregation_notice: string;
}

export interface ReliabilityDiagnosticsReport {
  dimensions_evaluated: string[];
  dimensions_not_evaluated: string[];
  critical_failure_count: number;
  warning_count: number;
  missing_evidence_flags: string[];
  abstention_signals: string[];
  quality_notes: string[];
}

export interface ReliabilityResultRecord {
  reliability_id: string;
  evaluation_type: ReliabilityEvaluationType;
  methods_used: string[];
  overall_status: ReliabilityGateStatus;
  gate_decision_rule: string;
  dataset_ids: string[];
  model_id: string | null;
  identification_id: string | null;
  estimation_id: string | null;
  scm_id: string | null;
  counterfactual_run_id: string | null;
  epistemic_status: string;
  epistemic_disclaimer: string;
  summary: string;
  findings: ReliabilityFinding[];
  uncertainty_decomposition: UncertaintyDecompositionReport;
  predictive_metrics: Record<string, unknown> | null;
  calibration_metrics: Record<string, unknown> | null;
  predictive_uncertainty: Record<string, unknown> | null;
  causal_reliability: Record<string, unknown> | null;
  scm_reliability: Record<string, unknown> | null;
  counterfactual_reliability: Record<string, unknown> | null;
  distribution_shift: Record<string, unknown> | null;
  warnings: string[];
  limitations: string[];
  diagnostics: ReliabilityDiagnosticsReport;
  thresholds_used: Record<string, unknown>;
  configuration: Record<string, unknown>;
  provenance: Record<string, unknown>;
  random_seed: number | null;
  library_versions: Record<string, string>;
  cif_phase: string;
  cif_stage: number;
  execution_duration_ms: number;
  evaluated_at: string;
  storage_path: string;
}

export interface ReliabilitySummary {
  reliability_id: string;
  evaluation_type: ReliabilityEvaluationType;
  overall_status: ReliabilityGateStatus;
  epistemic_status: string;
  source_artifact_id: string | null;
  critical_failure_count: number;
  warning_count: number;
  summary: string;
  evaluated_at: string;
}

// ==================================================
// Phase 9: Evidence and Robustness Check (Stage 11)
// ==================================================

export type EvidenceStatus =
  | 'supports_robustness_within_scope'
  | 'supports_with_caveats'
  | 'sensitive_to_assumptions'
  | 'contradictory_evidence'
  | 'insufficient_evidence'
  | 'not_evaluable';

export type EvidenceEvaluationType =
  | 'refutation_random_common_cause'
  | 'refutation_placebo_treatment'
  | 'refutation_placebo_outcome'
  | 'refutation_subsample'
  | 'refutation_bootstrap'
  | 'sensitivity_unmeasured_confounding'
  | 'sensitivity_e_value'
  | 'sensitivity_rosenbaum'
  | 'robustness_adjustment_sets'
  | 'robustness_estimators'
  | 'robustness_graph'
  | 'robustness_specification'
  | 'integrated_evidence_assessment';

export type EvidenceMethodId =
  | 'random_common_cause_refutation'
  | 'placebo_treatment_refutation'
  | 'placebo_outcome_negative_control'
  | 'subsample_stability_refutation'
  | 'bootstrap_stability_refutation'
  | 'partial_r2_ovb_sensitivity'
  | 'e_value_sensitivity'
  | 'rosenbaum_bounds_sensitivity'
  | 'alternative_adjustment_set_robustness'
  | 'estimator_robustness_comparison'
  | 'graph_cpdag_orientation_robustness'
  | 'specification_data_robustness';

export type EValueEffectMeasure =
  | 'risk_ratio'
  | 'odds_ratio_rare_outcome'
  | 'odds_ratio_common_outcome_sqrt'
  | 'risk_difference_with_baseline_risk';

export interface EvidenceMethodDescriptor {
  method_id: EvidenceMethodId;
  display_name: string;
  category: 'refutation' | 'sensitivity' | 'robustness';
  assumptions: string[];
  limitations: string[];
  outputs_summary: string[];
  library_stack: string[];
}

export interface EvidenceValidationReport {
  valid: boolean;
  eligible: boolean;
  refusal_reason: string | null;
  evaluation_type: EvidenceEvaluationType;
  errors: string[];
  warnings: string[];
}

export interface EvidenceFinding {
  dimension: string;
  test_or_method: string;
  input_artifact_references: string[];
  status: EvidenceStatus;
  result: Record<string, unknown>;
  evidence: Record<string, unknown>;
  assumptions: string[];
  limitations: string[];
  severity: 'info' | 'warning' | 'critical';
  interpretation: string;
  recommended_additional_evidence: string[];
}

export interface EvidenceDiagnosticsReport {
  dimensions_evaluated: string[];
  dimensions_missing: string[];
  failed_tests: string[];
  sign_flip_detected: boolean;
  stage10_reliability_warnings_propagated: string[];
  critical_count: number;
  warning_count: number;
  quality_notes: string[];
}

export interface EvidenceResultRecord {
  evidence_id: string;
  evaluation_type: EvidenceEvaluationType;
  methods_used: EvidenceMethodId[];
  overall_status: EvidenceStatus;
  assessment_rule: string;
  dataset_ids: string[];
  graph_id: string | null;
  identification_id: string | null;
  estimation_ids: string[];
  reliability_id: string | null;
  scm_id: string | null;
  counterfactual_run_id: string | null;
  epistemic_status: string;
  epistemic_disclaimer: string;
  summary: string;
  findings: EvidenceFinding[];
  refutation_results: Record<string, unknown> | null;
  sensitivity_results: Record<string, unknown> | null;
  e_value_results: Record<string, unknown> | null;
  rosenbaum_results: Record<string, unknown> | null;
  adjustment_set_robustness: Record<string, unknown> | null;
  estimator_robustness: Record<string, unknown> | null;
  graph_robustness: Record<string, unknown> | null;
  specification_robustness: Record<string, unknown> | null;
  stage10_reliability_context: Record<string, unknown> | null;
  tested_assumptions: string[];
  warnings: string[];
  limitations: string[];
  diagnostics: EvidenceDiagnosticsReport;
  configuration: Record<string, unknown>;
  provenance: Record<string, unknown>;
  random_seed: number | null;
  library_versions: Record<string, string>;
  cif_phase: string;
  cif_stage: number;
  execution_duration_ms: number;
  evaluated_at: string;
  storage_path: string;
}

export interface EvidenceSummary {
  evidence_id: string;
  evaluation_type: EvidenceEvaluationType;
  overall_status: EvidenceStatus;
  epistemic_status: string;
  source_artifact_id: string | null;
  failed_test_count: number;
  warning_count: number;
  summary: string;
  evaluated_at: string;
}

// ==================================================
// Phase 10: Decision, Abstention, Recommendations & Monitoring (Stages 12-15)
// ==================================================

export type OutcomeDirection = 'maximize' | 'minimize';
export type CostSourceType = 'measured' | 'user_supplied_estimate' | 'hypothetical_assumption' | 'unavailable';
export type OptimizationObjective =
  | 'maximize_expected_utility'
  | 'minimize_expected_cost_under_benefit_constraint'
  | 'maximize_benefit_under_budget_constraint'
  | 'maximize_mcda_score';

export interface DecisionMethodDescriptor {
  method_id: string;
  display_name: string;
  category: 'utility' | 'cost_benefit' | 'mcda' | 'optimization';
  assumptions: string[];
  limitations: string[];
  required_inputs: string[];
  outputs_summary: string[];
}

export interface EvaluatedOptionResult {
  option_id: string;
  name: string;
  is_baseline: boolean;
  intervention_variable: string | null;
  intervention_value: number | string | null;
  expected_outcome: number | null;
  baseline_outcome: number | null;
  estimated_effect: number | null;
  oriented_benefit: number | null;
  effect_estimand: string | null;
  effect_standard_error: number | null;
  effect_ci_lower: number | null;
  effect_ci_upper: number | null;
  direct_cost: number | null;
  indirect_cost: number | null;
  total_cost: number | null;
  cost_source: CostSourceType;
  expected_harm: number | null;
  net_benefit: number | null;
  incremental_net_benefit: number | null;
  cost_per_unit_improvement: number | null;
  expected_utility: number | null;
  risk_adjusted_utility: number | null;
  utility_ci_lower: number | null;
  utility_ci_upper: number | null;
  mcda_score: number | null;
  mcda_criterion_contributions: Record<string, number>;
  feasible: boolean;
  constraint_violations: string[];
  dominated_by: string[];
  population_applicable: boolean;
  extrapolation_detected: boolean;
  support_warnings: string[];
  source_artifact_ids: string[];
  assumptions: string[];
  rank: number | null;
}

export interface WeightSensitivityEntry {
  scenario_name: string;
  perturbed_weights: Record<string, number>;
  top_option_id: string | null;
  ranking_order: string[];
  rank_changed_from_baseline: boolean;
}

export interface OptimizationSummary {
  objective: OptimizationObjective;
  feasible: boolean;
  selected_option_id: string | null;
  selected_option_name: string | null;
  objective_value: number | null;
  feasible_option_ids: string[];
  infeasible_option_ids: string[];
  active_constraints: string[];
  infeasibility_reason: string | null;
  solver_method: string;
}

export interface DecisionDiagnosticsReport {
  feasible_options_count: number;
  infeasible_options_count: number;
  missing_cost_options: string[];
  missing_causal_evidence_options: string[];
  extrapolation_flagged_options: string[];
  population_mismatch_options: string[];
  ranking_sensitive_to_weights: boolean;
  upstream_warnings_propagated: string[];
  quality_notes: string[];
}

export interface DecisionResultRecord {
  decision_id: string;
  decision_problem_id: string;
  name: string;
  domain_type: DomainType;
  target_population: string;
  target_outcome: string;
  desired_direction: OutcomeDirection;
  decision_horizon: string;
  methods_used: string[];
  epistemic_status: string;
  epistemic_disclaimer: string;
  summary: string;
  evaluated_options: EvaluatedOptionResult[];
  preferred_option_id: string | null;
  second_best_option_id: string | null;
  baseline_option_id: string | null;
  utility_documentation: Record<string, unknown>;
  cost_benefit_summary: Record<string, unknown>;
  mcda_summary: Record<string, unknown>;
  weight_sensitivity: WeightSensitivityEntry[];
  optimization: OptimizationSummary;
  risk_summary: Record<string, unknown>;
  assumptions: string[];
  warnings: string[];
  limitations: string[];
  diagnostics: DecisionDiagnosticsReport;
  identification_id?: string | null;
  reliability_id?: string | null;
  evidence_id?: string | null;
  estimation_ids?: string[];
  counterfactual_run_ids?: string[];
  configuration?: Record<string, unknown>;
  provenance?: Record<string, unknown>;
  random_seed?: number;
  evaluated_at: string;
  storage_path: string;
}

export interface DecisionSummary {
  decision_id: string;
  decision_problem_id: string;
  name: string;
  domain_type: DomainType;
  target_outcome: string;
  preferred_option_id: string | null;
  feasible: boolean;
  options_count: number;
  warning_count: number;
  summary: string;
  evaluated_at: string;
}

export type AbstentionStatus =
  | 'recommendation_permitted'
  | 'recommendation_permitted_with_caveats'
  | 'abstain_insufficient_identification'
  | 'abstain_reliability_failure'
  | 'abstain_evidence_failure'
  | 'abstain_unsafe_decision'
  | 'abstain_missing_information'
  | 'abstain_infeasible_constraints';

export interface DecisionGateDescriptor {
  gate_id: string;
  category: 'identification' | 'reliability' | 'evidence' | 'decision';
  display_name: string;
  trigger_condition: string;
  default_threshold: string;
  blocks_by_default: boolean;
  target_cif_stage: number;
}

export interface DecisionGateEvaluation {
  gate_id: string;
  gate_category: 'identification' | 'reliability' | 'evidence' | 'decision';
  trigger_condition: string;
  threshold: string;
  observed_value: string;
  severity: 'info' | 'warning' | 'critical';
  evaluation_status: 'passed' | 'warning' | 'failed' | 'not_evaluable';
  blocks_recommendation: boolean;
  explanation: string;
  provenance: string[];
}

export interface EvidenceRequestItem {
  request_id: string;
  missing_evidence: string;
  why_it_matters: string;
  affected_gate_or_assumption: string;
  required_data_or_validation: string;
  target_cif_stage: number;
  could_change_decision: boolean;
  non_guarantee_note: string;
  priority: 'high' | 'medium' | 'low';
}

export interface AbstentionResultRecord {
  abstention_id: string;
  status: AbstentionStatus;
  recommendation_permitted: boolean;
  precedence_rule: string;
  epistemic_status: string;
  summary: string;
  baseline_vs_abstention_note: string;
  decision_id: string | null;
  identification_id: string | null;
  estimation_ids: string[];
  reliability_id: string | null;
  evidence_id: string | null;
  gate_evaluations: DecisionGateEvaluation[];
  blocking_reasons: string[];
  caveats: string[];
  evidence_requests: EvidenceRequestItem[];
  evaluated_at: string;
  storage_path: string;
}

export interface AbstentionSummary {
  abstention_id: string;
  decision_id: string | null;
  status: AbstentionStatus;
  recommendation_permitted: boolean;
  blocking_gates_count: number;
  evidence_requests_count: number;
  summary: string;
  evaluated_at: string;
}

export interface RankedAlternativeEntry {
  option_id: string;
  name: string;
  classification: string;
  rank: number | null;
  estimated_effect: number | null;
  expected_utility: number | null;
  total_cost: number | null;
  rationale: string;
}

export interface EvidenceLinkEntry {
  stage_number: number;
  stage_name: string;
  artifact_id: string;
  evidence_category: string;
  summary_contribution: string;
}

export interface RecommendationExplanation {
  what_is_recommended: string;
  alternatives_evaluated: string;
  why_selected_ranked_highest: string;
  supporting_causal_findings: string;
  affecting_uncertainty_estimates: string;
  supporting_or_weakening_robustness: string;
  constraints_affecting_result: string;
  tradeoffs_considered: string;
  unverified_assumptions: string[];
  what_would_change_recommendation: string[];
  epistemic_separation: Record<string, string>;
  evidence_links: EvidenceLinkEntry[];
  audience_summaries: Record<string, string>;
  non_advisory_disclaimer: string;
}

export interface RecommendationResultRecord {
  recommendation_id: string;
  decision_id: string;
  decision_problem_id: string;
  abstention_id: string;
  domain_type: DomainType;
  status: 'recommended' | 'recommended_with_caveats' | 'outdated_pending_reassessment';
  epistemic_status: string;
  selected_option_id: string;
  selected_option_name: string;
  expected_outcome: number | null;
  baseline_outcome: number | null;
  estimated_causal_effect: number | null;
  effect_ci: number[] | null;
  expected_utility: number | null;
  cost_benefit_summary: Record<string, unknown>;
  uncertainty_summary: Record<string, unknown>;
  alternatives: RankedAlternativeEntry[];
  tradeoffs: Array<Record<string, unknown>>;
  explanation: RecommendationExplanation;
  assumptions: string[];
  applicability: string;
  limitations: string[];
  caveats: string[];
  human_review_required: boolean;
  generated_at: string;
  storage_path: string;
}

export interface RecommendationSummary {
  recommendation_id: string;
  decision_id: string;
  abstention_id: string;
  domain_type: DomainType;
  status: string;
  selected_option_name: string;
  estimated_causal_effect: number | null;
  expected_utility: number | null;
  is_outdated: boolean;
  generated_at: string;
}

export interface HumanFeedbackRecord {
  feedback_id: string;
  recommendation_id: string;
  decision_id: string;
  reviewer_id: string;
  original_recommended_action: string;
  original_recommendation_preserved: boolean;
  human_decision: 'accepted' | 'rejected' | 'modified' | 'not_applicable';
  modified_action: string | null;
  actual_decision_made: string;
  implementation_status: string;
  feedback_category: string;
  written_rationale: string;
  recorded_at: string;
  storage_path: string;
}

export interface ObservedOutcomeRecord {
  outcome_record_id: string;
  recommendation_id: string;
  decision_id: string;
  expected_outcome: number | null;
  observed_outcome_mean: number;
  outcome_deviation: number | null;
  observed_sample_size: number;
  implementation_rate: number | null;
  missingness_rate: number | null;
  causal_monitoring_disclaimer: string;
  recorded_at: string;
}

export interface MonitoringAlertRecord {
  alert_id: string;
  recommendation_id: string;
  decision_id: string;
  alert_type: string;
  severity: 'info' | 'warning' | 'critical';
  observed_metric: string;
  threshold: string;
  message: string;
  recommended_upstream_stages: number[];
  created_at: string;
}

export interface Stage2FeedbackSignal {
  signal_id: string;
  source_stage: number;
  target_stage: number;
  trigger_reason: string;
  affected_dataset_ids: string[];
  recommended_stage2_actions: string[];
  requires_human_approval: boolean;
  mutates_raw_data: boolean;
  emitted_at: string;
}

export interface ReassessmentEventRecord {
  reassessment_id: string;
  recommendation_id: string;
  decision_id: string;
  trigger_reason: string;
  required_upstream_stages: number[];
  previous_recommendation_marked_outdated: boolean;
  previous_recommendation_preserved_immutable: boolean;
  automatic_retraining_performed: boolean;
  stage2_feedback_signal: Stage2FeedbackSignal | null;
  created_at: string;
}

export interface MonitoringRunResultRecord {
  event_id: string;
  event_type: string;
  recommendation_id: string;
  decision_id: string;
  summary: string;
  alerts_generated: MonitoringAlertRecord[];
  distribution_shift_reliability_id: string | null;
  reassessment_event: ReassessmentEventRecord | null;
  stage2_feedback_signal: Stage2FeedbackSignal | null;
  recorded_at: string;
}

export interface DecisionAuditTrailRecord {
  decision_id: string;
  decision_summary: Record<string, unknown>;
  abstention_records: Array<Record<string, unknown>>;
  recommendation_records: Array<Record<string, unknown>>;
  outdated_recommendation_ids: string[];
  human_feedback_records: HumanFeedbackRecord[];
  observed_outcome_records: ObservedOutcomeRecord[];
  alerts: MonitoringAlertRecord[];
  reassessment_events: ReassessmentEventRecord[];
  stage2_feedback_signals: Stage2FeedbackSignal[];
  audit_generated_at: string;
}

// ── Dataset-Adaptive Intelligence Architecture (Phases 1–6) ────────────────

export type AdaptiveMeasurementType =
  | 'continuous'
  | 'count'
  | 'binary'
  | 'ordinal'
  | 'categorical'
  | 'temporal'
  | 'identifier'
  | 'text'
  | 'constant';

export type AdaptiveVariableRole =
  | 'target'
  | 'treatment'
  | 'outcome'
  | 'confounder'
  | 'mediator'
  | 'post_treatment'
  | 'identifier'
  | 'domain_stratifier'
  | 'temporal_index'
  | 'covariate'
  | 'unassigned';

export type UncertaintyLevel = 'low' | 'moderate' | 'high';
export type WorkspaceReadinessStatus = 'ready' | 'caution' | 'blocked';
export type ValidationCheckStatus = 'pass' | 'warning' | 'blocked' | 'not_applicable';

export interface VariableOverrideInput {
  column_name: string;
  measurement_type?: AdaptiveMeasurementType | null;
  role?: AdaptiveVariableRole | null;
  is_post_treatment?: boolean | null;
  is_target_leakage?: boolean | null;
  temporal_tier?: number | null;
  rationale?: string;
}

export interface DatasetIntelligenceOverrideRequest {
  confirmed_domain?: DomainType | null;
  domain_column_override?: string | null;
  variable_overrides: VariableOverrideInput[];
  reviewer_note?: string;
}

export interface VariableOverrideRecord {
  column_name: string;
  measurement_type: AdaptiveMeasurementType | null;
  role: AdaptiveVariableRole | null;
  is_post_treatment: boolean | null;
  is_target_leakage: boolean | null;
  temporal_tier: number | null;
  rationale: string;
  updated_at: string;
}

export interface VariableIntelligenceProfile {
  name: string;
  raw_dtype: string;
  declared_data_type: FeatureMetadata['data_type'];
  declared_role: FeatureMetadata['role'];
  inferred_measurement_type: AdaptiveMeasurementType;
  measurement_type_confidence: number;
  inferred_role: AdaptiveVariableRole;
  role_confidence: number;
  role_uncertainty: UncertaintyLevel;
  role_rationale: string;
  alternative_roles: AdaptiveVariableRole[];
  effective_measurement_type: AdaptiveMeasurementType;
  effective_role: AdaptiveVariableRole;
  user_confirmed: boolean;
  user_override: VariableOverrideRecord | null;
  non_null_count: number;
  missing_count: number;
  missing_rate: number;
  unique_count: number;
  cardinality_ratio: number;
  is_constant: boolean;
  is_numeric_native: boolean;
  is_binary_01_numeric: boolean;
  invalid_type_count: number;
  sample_values: string[];
  target_leakage_risk: boolean;
  target_leakage_reason: string | null;
  post_treatment_risk: boolean;
  post_treatment_reason: string | null;
  temporal_tier_hint: number | null;
  categorical_handling_note: string | null;
  warnings: string[];
}

export interface LeakageAndTemporalAlert {
  column_name: string;
  alert_type: 'target_leakage' | 'post_treatment' | 'identifier_in_features' | 'temporal_ambiguity';
  severity: 'warning' | 'high';
  confidence: number;
  plain_language_message: string;
  researcher_detail: string;
}

export interface DomainStratumSummary {
  domain_value: string;
  canonical_domain: DomainType | null;
  row_count: number;
  row_share: number;
  missing_rate: number;
  treatment_column: string | null;
  treatment_positive_rate: number | null;
  outcome_column: string | null;
  outcome_mean: number | null;
  outcome_std: number | null;
  eligible_for_standalone_analysis: boolean;
  warnings: string[];
}

export interface DomainDetectionSummary {
  declared_domain: DomainType;
  detected_domain: DomainType;
  detection_confidence: number;
  detection_uncertainty: UncertaintyLevel;
  detection_evidence: string[];
  user_confirmed_domain: DomainType | null;
  multi_domain_detected: boolean;
  domain_column: string | null;
  domain_values: string[];
  domain_strata: DomainStratumSummary[];
  pooling_allowed_by_default: boolean;
  pooling_risk_warning: string | null;
  cross_domain_semantic_warning: string | null;
  heterogeneity_score: number | null;
}

export interface MultiDomainComparisonMetric {
  variable_name: string;
  measurement_type: AdaptiveMeasurementType;
  per_domain_mean: Record<string, number | null>;
  per_domain_std: Record<string, number | null>;
  per_domain_missing_rate: Record<string, number>;
  max_standardized_mean_diff: number | null;
  heterogeneity_flag: boolean;
  semantic_equivalence_assumed: false;
  interpretation_note: string;
}

export interface MultiDomainComparisonReport {
  dataset_id: string;
  version_id: string;
  multi_domain_detected: boolean;
  domain_column: string | null;
  strata: DomainStratumSummary[];
  comparison_statistically_appropriate: boolean;
  comparison_rationale: string;
  pooling_prohibited_reason: string | null;
  semantic_caveat: string;
  variable_comparisons: MultiDomainComparisonMetric[];
  existing_domain_slice_datasets: Array<{
    dataset_id: string;
    name: string;
    domain_value: string;
    domain_type: string;
  }>;
  generated_at: string;
}

export interface DomainSliceRequest {
  domain_value: string;
  domain_column?: string | null;
  dataset_name?: string | null;
}

export interface DomainSliceResponse {
  parent_dataset_id: string;
  child_dataset_id: string;
  domain_column: string;
  domain_value: string;
  resolved_domain_type: DomainType;
  row_count: number;
  column_count: number;
  raw_storage_path: string;
  already_existed: boolean;
  provenance: DatasetMetadata['provenance'];
}

export interface AdaptiveWorkspaceRecommendation {
  workspace_number: number;
  workspace_id: string;
  workspace_name: string;
  nav_page_id: string;
  readiness: WorkspaceReadinessStatus;
  plain_language_summary: string;
  recommended_action: string;
  compatible_methods: string[];
  incompatible_or_blocked_methods: string[];
  prerequisites: string[];
  warnings: string[];
  assumptions: string[];
  researcher_diagnostics: Record<string, unknown>;
}

export interface AdaptiveValidationCheck {
  check_id: string;
  check_name: string;
  status: ValidationCheckStatus;
  plain_language_summary: string;
  researcher_detail: string;
  blocking_reasons: string[];
  warnings: string[];
}

export interface AdaptiveValidationRequest {
  target_workspace?: string | null;
  version_id?: string;
  graph_id?: string | null;
  identification_id?: string | null;
  scm_id?: string | null;
  treatment?: string | null;
  outcome?: string | null;
  estimator?: string | null;
}

export interface AdaptiveValidationSummary {
  dataset_id: string;
  version_id: string;
  target_workspace: string | null;
  overall_status: ValidationCheckStatus;
  can_execute_safely: boolean;
  checks: AdaptiveValidationCheck[];
  limitations: string[];
  uncertainty_notes: string[];
  refusal_safeguards_intact: true;
  validated_at: string;
}

export interface DataQualitySnapshot {
  row_count: number;
  column_count: number;
  total_missing_cells: number;
  overall_missing_rate: number;
  duplicate_row_count: number;
  duplicate_row_rate: number;
  constant_columns: string[];
  invalid_type_columns: Record<string, number>;
  categorical_columns: string[];
  identifier_columns: string[];
  temporal_columns: string[];
  quality_warnings: string[];
  raw_data_modified: false;
}

export interface DatasetIntelligenceProfileVersionSummary {
  profile_id: string;
  profile_version: number;
  dataset_id: string;
  dataset_version: string;
  schema_hash: string | null;
  override_count: number;
  generated_at: string;
  trigger_reason: string;
}

export interface DatasetIntelligenceProfile {
  profile_id: string;
  profile_version: number;
  dataset_id: string;
  dataset_name: string;
  dataset_version: string;
  schema_hash: string | null;
  generated_at: string;
  trigger_reason: string;
  executive_summary: string;
  recommended_next_steps: string[];
  quality_summary: DataQualitySnapshot;
  domain_detection: DomainDetectionSummary;
  variables: VariableIntelligenceProfile[];
  leakage_and_temporal_alerts: LeakageAndTemporalAlert[];
  workspace_recommendations: AdaptiveWorkspaceRecommendation[];
  adaptive_validation: AdaptiveValidationSummary;
  warnings: string[];
  unresolved_assumptions: string[];
  user_overrides: VariableOverrideRecord[];
  reviewer_note: string;
  provenance: DatasetMetadata['provenance'];
}

// ── Multi-User Auth, Three-Role RBAC, Sessions & Artifact Visibility ───────

export type CIFRole = 'public_viewer' | 'user' | 'reviewer' | 'admin';

export type ArtifactVisibility =
  | 'private'
  | 'reviewer_demo'
  | 'published_public'
  | 'reviewer_sandbox';

export interface WorkspaceQuotaSummary {
  storage_used_bytes: number;
  storage_quota_bytes: number;
  max_upload_size_bytes: number;
  datasets_count: number;
  max_datasets: number;
  models_count: number;
  max_models: number;
  compute_runs_last_hour: number;
  compute_hourly_limit: number;
}

export interface RoleCapabilities {
  can_upload_datasets: boolean;
  can_delete_own_artifacts: boolean;
  can_clone_public_samples: boolean;
  can_manage_configs: boolean;
  can_train_models: boolean;
  can_run_demos: boolean;
  can_run_full_analyses: boolean;
  can_publish_artifacts: boolean;
  can_manage_users: boolean;
  can_view_audit_logs: boolean;
  can_submit_monitoring_feedback: boolean;
  can_manage_own_account: boolean;
  is_sandboxed: boolean;
  has_private_workspace: boolean;
  workspace_scope: 'public' | 'anonymous_ephemeral' | 'personal' | 'reviewer_sandbox' | 'platform';
}

export interface AuthMeResponse {
  authenticated: boolean;
  role: CIFRole;
  auth_mode: string;
  public_registration_enabled?: boolean;
  user_id: string | null;
  username: string | null;
  full_name?: string | null;
  email?: string | null;
  email_verified?: boolean;
  expires_at: string | null;
  csrf_token: string | null;
  capabilities: RoleCapabilities;
  workspace_quota?: WorkspaceQuotaSummary | null;
}

export interface LoginRequest {
  email?: string;
  username?: string;
  password: string;
}

export interface RegisterRequest {
  full_name: string;
  email: string;
  date_of_birth: string;
  password: string;
  confirm_password: string;
}

export interface ForgotPasswordRequest {
  email: string;
}

export interface ResetPasswordRequest {
  token: string;
  new_password: string;
  confirm_password: string;
}

export interface ChangePasswordRequest {
  current_password: string;
  new_password: string;
  confirm_password: string;
}

export interface DeleteAccountRequest {
  current_password: string;
  confirm_phrase: string;
}

export interface SessionSummary {
  session_id: string;
  issued_at: string;
  expires_at: string;
  last_seen_at: string;
  device_label: string | null;
  is_current: boolean;
}

export interface WorkspaceSummaryResponse {
  user_id: string;
  role: CIFRole;
  quota: WorkspaceQuotaSummary | null;
  counts: Record<string, number>;
}

export interface UserSummary {
  user_id: string;
  username: string;
  full_name?: string | null;
  email: string | null;
  role: CIFRole;
  is_active: boolean;
  email_verified?: boolean;
  storage_quota_bytes?: number;
  storage_used_bytes?: number;
  expires_at: string | null;
  created_at: string;
  created_by: string | null;
  last_login_at: string | null;
  has_access_code: boolean;
  notes: string;
}

export interface CreateReviewerRequest {
  username?: string;
  full_name?: string;
  email: string;
  password: string;
  expires_in_days?: number;
  notes?: string;
}

export interface CreateReviewerResponse {
  user: UserSummary;
}

export interface UpdateUserRequest {
  role?: 'user' | 'reviewer';
  is_active?: boolean;
  expires_in_days?: number;
  clear_expiration?: boolean;
  revoke_sessions?: boolean;
  storage_quota_mb?: number;
  notes?: string;
}

export interface VisibilityRecord {
  artifact_type: string;
  artifact_id: string;
  visibility: ArtifactVisibility;
  owner_id: string | null;
  allow_raw_preview: boolean;
  published_by: string | null;
  published_at: string | null;
  updated_at: string;
  notes: string;
}

export interface UpdateVisibilityRequest {
  visibility: 'private' | 'reviewer_demo' | 'published_public';
  allow_raw_preview?: boolean;
  notes?: string;
}

export interface AuditEventRecord {
  event_id: string;
  timestamp: string;
  request_id: string | null;
  actor_id: string | null;
  actor_role: string;
  action: string;
  resource_type: string | null;
  resource_id: string | null;
  status_code: number | null;
  client_ip: string | null;
  outcome: string;
  details: Record<string, unknown>;
}

export interface PublicShowcaseResponse {
  role: CIFRole;
  published_datasets: Array<Record<string, unknown>>;
  published_graphs: Array<Record<string, unknown>>;
  published_identifications: Array<Record<string, unknown>>;
  published_estimates: Array<Record<string, unknown>>;
  published_decisions: Array<Record<string, unknown>>;
  published_recommendations: Array<Record<string, unknown>>;
  published_experiments: Array<Record<string, unknown>>;
  notice: string;
}




