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
  backend_modules_registered: number;
  domains_registered: string[];
  algorithms_implemented_count: number;
}

export interface PipelineStageDescriptor {
  stage_number: number;
  stage_id: string;
  name: string;
  backend_module: string;
  branch: PipelineBranch;
  status: ImplementationStatus;
  algorithmic_capabilities_implemented: boolean;
  description: string;
  inputs: string[];
  outputs: string[];
  upstream_stages: number[];
  downstream_stages: number[];
  feedback_targets: number[];
  planned_phase: string;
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
