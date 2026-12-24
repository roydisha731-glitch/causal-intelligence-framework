import type {
  AbstentionResultRecord,
  AbstentionSummary,
  AdaptiveValidationRequest,
  AdaptiveValidationSummary,
  AdjustmentSetCandidate,
  AlgorithmDescriptor,
  ApiErrorBody,
  AuditEventRecord,
  AuthMeResponse,
  BackendModuleDescriptor,
  BatchPredictionResponse,
  CandidateCausalGraph,
  CausalGraphExplanationRequest,
  CausalMediationExplanationRequest,
  CausalPathwayExplanationRequest,
  CausalQuery,
  CausalQueryValidationReport,
  ChangePasswordRequest,
  CIFRole,
  ContractSchemasSummary,
  CounterfactualRequest,
  CounterfactualResultRecord,
  CounterfactualRunSummary,
  CreateReviewerRequest,
  CreateReviewerResponse,
  DataQualityReport,
  DatasetDetailResponse,
  DatasetIntelligenceOverrideRequest,
  DatasetIntelligenceProfile,
  DatasetIntelligenceProfileVersionSummary,
  DatasetMetadata,
  DatasetPipelineStatus,
  DatasetPreviewResponse,
  DatasetUploadResponse,
  DatasetValidationResponse,
  DecisionAuditTrailRecord,
  DecisionDiagnosticsReport,
  DecisionGateDescriptor,
  DecisionMethodDescriptor,
  DecisionResultRecord,
  DecisionSummary,
  DeleteAccountRequest,
  DiscoveryAlgorithmDescriptor,
  DiscoveryComparisonReport,
  DiscoveryConfig,
  DiscoveryJobStatus,
  DiscoveryResultRecord,
  DiscoveryValidationReport,
  DomainAdapterSummary,
  DomainSliceRequest,
  DomainSliceResponse,
  DomainType,
  EstimationComparisonReport,
  EstimationConfig,
  EstimationDiagnosticsReport,
  EstimationResultRecord,
  EstimationValidationReport,
  EstimatorDescriptor,
  EValueEffectMeasure,
  EvidenceDiagnosticsReport,
  EvidenceEvaluationType,
  EvidenceMethodDescriptor,
  EvidenceResultRecord,
  EvidenceRequestItem,
  EvidenceSummary,
  EvidenceValidationReport,
  ExperimentCreateRequest,
  ExperimentRecord,
  ExplainabilityMethodDescriptor,
  ExplanationDiagnosticsReport,
  ExplanationResultRecord,
  ExplanationSummary,
  ExplanationValidationReport,
  ExplanationValidationRequest,
  ForgotPasswordRequest,
  GraphValidationReport,
  HealthResponse,
  HumanFeedbackRecord,
  IdentificationMethodDescriptor,
  IdentificationResultRecord,
  InterventionComparisonReport,
  InterventionDiagnosticsReport,
  InterventionRequest,
  InterventionResultRecord,
  InterventionValidationReport,
  LoginRequest,
  MissingDataPolicy,
  ModelEvaluationReport,
  MonitoringAlertRecord,
  MonitoringRunResultRecord,
  MultiDomainComparisonReport,
  ObservedOutcomeRecord,
  PipelineExecutionRun,
  PipelineStageDescriptor,
  PredictiveComparisonReport,
  PredictiveGlobalExplanationRequest,
  PredictiveLocalExplanationRequest,
  PredictiveTaskConfig,
  PredictiveTaskType,
  PredictiveValidationReport,
  PreprocessingConfig,
  PreprocessingConfigRecord,
  PreprocessingResult,
  CalibrationMethodOption,
  PublicShowcaseResponse,
  ReassessmentEventRecord,
  RecommendationExplanation,
  RecommendationResultRecord,
  RecommendationSummary,
  RegisterRequest,
  ReliabilityDiagnosticsReport,
  ReliabilityMethodDescriptor,
  ReliabilityResultRecord,
  ReliabilitySummary,
  ResetPasswordRequest,
  SCMConfig,
  SCMDiagnosticsReport,
  SCMMethodDescriptor,
  SCMModelRecord,
  SCMValidationReport,
  SessionSummary,
  SinglePredictionResponse,
  StageExecutionRequest,
  StructuralEquationSpec,
  TrainedModelMetadata,
  TrainingJobStatus,
  UpdateUserRequest,
  UpdateVisibilityRequest,
  UserSummary,
  VisibilityRecord,
  WorkspaceStageMapping,
  WorkspaceSummaryResponse,
} from '../types/cif';

export interface ApiBaseResolutionEnv {
  configuredBase?: string;
  mode?: string;
  hasWindow?: boolean;
  protocol?: string;
  userAgent?: string;
}

export function resolveApiBaseUrl(env: ApiBaseResolutionEnv): string {
  if (env.configuredBase !== undefined && env.configuredBase.trim() !== '') {
    return env.configuredBase.trim().replace(/\/+$/, '');
  }
  const isBrowserSession =
    env.mode !== 'test' &&
    Boolean(env.hasWindow) &&
    !(env.userAgent ?? '').includes('jsdom') &&
    (env.protocol ?? '').startsWith('http');
  if (isBrowserSession) {
    // Route through same-origin /api and /health (Vite proxy in dev, reverse proxy/Nginx in production).
    return '';
  }
  return 'http://127.0.0.1:8000';
}

function resolveDefaultApiBase(): string {
  return resolveApiBaseUrl({
    configuredBase: import.meta.env.VITE_API_BASE_URL as string | undefined,
    mode: import.meta.env.MODE,
    hasWindow: typeof window !== 'undefined',
    protocol: typeof window !== 'undefined' ? window.location.protocol : undefined,
    userAgent: typeof navigator !== 'undefined' ? navigator.userAgent : undefined,
  });
}

const DEFAULT_API_BASE = resolveDefaultApiBase();

export class CIFApiError extends Error {
  public readonly status: number;
  public readonly errorCode: string;
  public readonly details?: unknown;
  public readonly requestId?: string | null;

  constructor(status: number, body: Partial<ApiErrorBody>, fallbackMessage: string) {
    super(body.message || fallbackMessage);
    this.name = 'CIFApiError';
    this.status = status;
    this.errorCode = body.error_code || 'HTTP_ERROR';
    this.details = body.details;
    this.requestId = body.request_id;
  }
}

export function formatApiError(err: unknown, fallbackMessage: string): string {
  if (err instanceof CIFApiError) {
    const base = `${err.errorCode}: ${err.message}`;
    const extraLines: string[] = [];

    if (err.details && typeof err.details === 'object') {
      if (Array.isArray(err.details)) {
        for (const item of err.details) {
          if (item && typeof item === 'object') {
            const rec = item as { loc?: unknown[]; msg?: unknown };
            const loc = Array.isArray(rec.loc)
              ? rec.loc.filter((p) => p !== 'body').join('.')
              : '';
            const msg = typeof rec.msg === 'string' ? rec.msg : '';
            if (msg) {
              const formatted = loc ? `${loc}: ${msg}` : msg;
              if (!base.includes(formatted)) extraLines.push(formatted);
            }
          }
        }
      } else {
        const rec = err.details as Record<string, unknown>;
        if (Array.isArray(rec.errors)) {
          for (const e of rec.errors) {
            if (typeof e === 'string' && e.trim() && !base.includes(e.trim())) {
              extraLines.push(e.trim());
            }
          }
        }
        if (
          typeof rec.refusal_reason === 'string' &&
          rec.refusal_reason.trim() &&
          !base.includes(rec.refusal_reason.trim())
        ) {
          extraLines.push(rec.refusal_reason.trim());
        }
      }
    }

    return extraLines.length > 0 ? `${base} — ${extraLines.join(' | ')}` : base;
  }

  if (err instanceof Error && err.message.trim()) {
    return `${fallbackMessage} (${err.message.trim()})`;
  }

  return fallbackMessage;
}

export function extractValidationReportFromError<T extends { valid?: boolean; errors?: unknown[] }>(
  err: unknown
): T | null {
  if (!(err instanceof CIFApiError) || !err.details || typeof err.details !== 'object') {
    return null;
  }
  if (Array.isArray(err.details)) return null;
  const candidate = err.details as Record<string, unknown>;
  if (typeof candidate.valid === 'boolean' && Array.isArray(candidate.errors)) {
    return candidate as unknown as T;
  }
  return null;
}

export interface DatasetUploadParams {
  file: File;
  domainType: DomainType;
  datasetName?: string;
  description?: string;
  missingDataPolicy?: MissingDataPolicy;
  treatmentColumn?: string;
  outcomeColumn?: string;
  confounderColumns?: string;
}

export class CIFApiClient {
  private readonly baseUrl: string;
  private csrfToken: string | null = null;

  constructor(baseUrl: string = DEFAULT_API_BASE) {
    this.baseUrl = baseUrl.replace(/\/$/, '');
  }

  public getBaseUrl(): string {
    return this.baseUrl || (typeof window !== 'undefined' ? window.location.origin : '');
  }

  public setCsrfToken(token: string | null): void {
    this.csrfToken = token && token.trim() ? token.trim() : null;
  }

  private async request<T>(path: string, init?: RequestInit): Promise<T> {
    const isFormData = typeof FormData !== 'undefined' && init?.body instanceof FormData;
    const headers: Record<string, string> = isFormData
      ? {}
      : { 'Content-Type': 'application/json' };
    const method = (init?.method || 'GET').toUpperCase();
    if (this.csrfToken && ['POST', 'PUT', 'PATCH', 'DELETE'].includes(method)) {
      headers['X-CIF-CSRF-Token'] = this.csrfToken;
    }

    const targetUrl = `${this.baseUrl}${path}`;
    let response: Response;
    try {
      response = await fetch(targetUrl, {
        credentials: 'include',
        ...init,
        headers: {
          ...headers,
          ...((init?.headers as Record<string, string> | undefined) || {}),
        },
      });
    } catch (err) {
      const reason = err instanceof Error && err.message ? err.message : 'Network failure';
      throw new CIFApiError(
        0,
        {
          error_code: 'NETWORK_ERROR',
          message: `Unable to reach CIF backend API at ${targetUrl} (${reason}). Verify that the backend server is running.`,
        },
        `Unable to reach CIF backend API (${reason})`
      );
    }

    const contentType = response.headers.get('content-type') || '';
    const isJson = contentType.includes('application/json');
    let parsed: unknown = null;
    let rawText = '';

    if (isJson) {
      try {
        parsed = await response.json();
      } catch {
        parsed = null;
      }
    } else {
      try {
        rawText = (await response.text()).trim();
      } catch {
        rawText = '';
      }
    }

    if (!response.ok) {
      let body: Partial<ApiErrorBody> = {};
      if (parsed && typeof parsed === 'object') {
        const rec = parsed as Record<string, unknown>;
        const detailObj =
          rec.detail && typeof rec.detail === 'object' && !Array.isArray(rec.detail)
            ? (rec.detail as Record<string, unknown>)
            : null;
        body = {
          error_code:
            typeof rec.error_code === 'string'
              ? rec.error_code
              : detailObj && typeof detailObj.error_code === 'string'
                ? detailObj.error_code
                : undefined,
          message:
            typeof rec.message === 'string'
              ? rec.message
              : typeof rec.detail === 'string'
                ? rec.detail
                : detailObj && typeof detailObj.message === 'string'
                  ? detailObj.message
                  : undefined,
          details:
            rec.details !== undefined
              ? rec.details
              : detailObj && detailObj.details !== undefined
                ? detailObj.details
                : rec.detail,
          request_id: typeof rec.request_id === 'string' ? rec.request_id : undefined,
        };
      } else if (rawText) {
        body = {
          message: rawText.slice(0, 300),
        };
      }

      throw new CIFApiError(
        response.status,
        body,
        `Request to ${path} failed with HTTP ${response.status}`
      );
    }

    if (isJson && parsed === null && response.status !== 204) {
      throw new CIFApiError(
        response.status,
        {
          error_code: 'INVALID_RESPONSE',
          message: `Received invalid or empty JSON response from ${path} (HTTP ${response.status}).`,
        },
        `Invalid JSON response from ${path}`
      );
    }

    return parsed as T;
  }

  public getHealth(): Promise<HealthResponse> {
    return this.request<HealthResponse>('/api/v1/health');
  }

  public getPipelineStages(): Promise<PipelineStageDescriptor[]> {
    return this.request<PipelineStageDescriptor[]>('/api/v1/pipeline/stages');
  }

  public getBackendModules(): Promise<BackendModuleDescriptor[]> {
    return this.request<BackendModuleDescriptor[]>('/api/v1/pipeline/modules');
  }

  public probeModuleExecution(moduleId: string): Promise<Record<string, unknown>> {
    return this.request<Record<string, unknown>>(`/api/v1/pipeline/modules/${moduleId}/execute`, {
      method: 'POST',
      body: JSON.stringify({}),
    });
  }

  public getDomains(): Promise<DomainAdapterSummary[]> {
    return this.request<DomainAdapterSummary[]>('/api/v1/domains');
  }

  public getDatasets(): Promise<DatasetMetadata[]> {
    return this.request<DatasetMetadata[]>('/api/v1/datasets');
  }

  public uploadDataset(params: DatasetUploadParams): Promise<DatasetUploadResponse> {
    const form = new FormData();
    form.append('file', params.file);
    form.append('domain_type', params.domainType);
    if (params.datasetName?.trim()) form.append('dataset_name', params.datasetName.trim());
    if (params.description?.trim()) form.append('description', params.description.trim());
    if (params.missingDataPolicy) form.append('missing_data_policy', params.missingDataPolicy);
    if (params.treatmentColumn?.trim()) form.append('treatment_column', params.treatmentColumn.trim());
    if (params.outcomeColumn?.trim()) form.append('outcome_column', params.outcomeColumn.trim());
    if (params.confounderColumns?.trim()) {
      form.append('confounder_columns', params.confounderColumns.trim());
    }

    return this.request<DatasetUploadResponse>('/api/v1/datasets/upload', {
      method: 'POST',
      body: form,
    });
  }

  public getDatasetDetail(datasetId: string): Promise<DatasetDetailResponse> {
    return this.request<DatasetDetailResponse>(`/api/v1/datasets/${encodeURIComponent(datasetId)}/metadata`);
  }

  public getDatasetPreview(
    datasetId: string,
    options?: { version?: string; offset?: number; limit?: number }
  ): Promise<DatasetPreviewResponse> {
    const search = new URLSearchParams();
    if (options?.version) search.set('version', options.version);
    if (options?.offset !== undefined) search.set('offset', String(options.offset));
    if (options?.limit !== undefined) search.set('limit', String(options.limit));
    const qs = search.toString() ? `?${search.toString()}` : '';
    return this.request<DatasetPreviewResponse>(
      `/api/v1/datasets/${encodeURIComponent(datasetId)}/preview${qs}`
    );
  }

  public getDatasetQuality(datasetId: string, version = 'raw'): Promise<DataQualityReport> {
    const qs = `?version=${encodeURIComponent(version)}`;
    return this.request<DataQualityReport>(
      `/api/v1/datasets/${encodeURIComponent(datasetId)}/quality${qs}`
    );
  }

  public getPreprocessingConfig(datasetId: string): Promise<PreprocessingConfigRecord> {
    return this.request<PreprocessingConfigRecord>(
      `/api/v1/datasets/${encodeURIComponent(datasetId)}/preprocessing/config`
    );
  }

  public savePreprocessingConfig(
    datasetId: string,
    config: PreprocessingConfig
  ): Promise<PreprocessingConfigRecord> {
    return this.request<PreprocessingConfigRecord>(
      `/api/v1/datasets/${encodeURIComponent(datasetId)}/preprocessing/config`,
      {
        method: 'PUT',
        body: JSON.stringify(config),
      }
    );
  }

  public executePreprocessing(
    datasetId: string,
    config?: PreprocessingConfig
  ): Promise<PreprocessingResult> {
    return this.request<PreprocessingResult>(
      `/api/v1/datasets/${encodeURIComponent(datasetId)}/preprocess`,
      {
        method: 'POST',
        body: config ? JSON.stringify(config) : undefined,
      }
    );
  }

  public getProcessedVersions(datasetId: string): Promise<PreprocessingResult[]> {
    return this.request<PreprocessingResult[]>(
      `/api/v1/datasets/${encodeURIComponent(datasetId)}/processed`
    );
  }

  public validateDataset(
    dataset: DatasetMetadata,
    register = false
  ): Promise<DatasetValidationResponse> {
    const query = register ? '?register=true' : '';
    return this.request<DatasetValidationResponse>(`/api/v1/datasets/validate${query}`, {
      method: 'POST',
      body: JSON.stringify(dataset),
    });
  }

  public getExperiments(): Promise<ExperimentRecord[]> {
    return this.request<ExperimentRecord[]>('/api/v1/experiments');
  }

  public registerExperiment(payload: ExperimentCreateRequest): Promise<ExperimentRecord> {
    return this.request<ExperimentRecord>('/api/v1/experiments', {
      method: 'POST',
      body: JSON.stringify(payload),
    });
  }

  public getContractSchemas(): Promise<ContractSchemasSummary> {
    return this.request<ContractSchemasSummary>('/api/v1/contracts/schemas');
  }

  public getPredictiveAlgorithms(taskType?: PredictiveTaskType): Promise<AlgorithmDescriptor[]> {
    const qs = taskType ? `?task_type=${encodeURIComponent(taskType)}` : '';
    return this.request<AlgorithmDescriptor[]>(`/api/v1/predictive/algorithms${qs}`);
  }

  public validatePredictiveTask(
    config: PredictiveTaskConfig
  ): Promise<PredictiveValidationReport> {
    return this.request<PredictiveValidationReport>('/api/v1/predictive/validate', {
      method: 'POST',
      body: JSON.stringify(config),
    });
  }

  public trainPredictiveModel(config: PredictiveTaskConfig): Promise<TrainedModelMetadata> {
    return this.request<TrainedModelMetadata>('/api/v1/predictive/train', {
      method: 'POST',
      body: JSON.stringify(config),
    });
  }

  public getTrainingJobs(): Promise<TrainingJobStatus[]> {
    return this.request<TrainingJobStatus[]>('/api/v1/predictive/jobs');
  }

  public getPredictiveModels(): Promise<TrainedModelMetadata[]> {
    return this.request<TrainedModelMetadata[]>('/api/v1/predictive/models');
  }

  public getPredictiveModel(modelId: string): Promise<TrainedModelMetadata> {
    return this.request<TrainedModelMetadata>(
      `/api/v1/predictive/models/${encodeURIComponent(modelId)}`
    );
  }

  public getModelEvaluation(modelId: string): Promise<ModelEvaluationReport> {
    return this.request<ModelEvaluationReport>(
      `/api/v1/predictive/models/${encodeURIComponent(modelId)}/evaluation`
    );
  }

  public predictSingle(
    modelId: string,
    record: Record<string, unknown>
  ): Promise<SinglePredictionResponse> {
    return this.request<SinglePredictionResponse>(
      `/api/v1/predictive/models/${encodeURIComponent(modelId)}/predict`,
      {
        method: 'POST',
        body: JSON.stringify({ record }),
      }
    );
  }

  public predictBatch(
    modelId: string,
    records: Array<Record<string, unknown>>
  ): Promise<BatchPredictionResponse> {
    return this.request<BatchPredictionResponse>(
      `/api/v1/predictive/models/${encodeURIComponent(modelId)}/predict/batch`,
      {
        method: 'POST',
        body: JSON.stringify({ records }),
      }
    );
  }

  public getDiscoveryAlgorithms(): Promise<DiscoveryAlgorithmDescriptor[]> {
    return this.request<DiscoveryAlgorithmDescriptor[]>('/api/v1/causal-discovery/algorithms');
  }

  public validateDiscoveryConfig(config: DiscoveryConfig): Promise<DiscoveryValidationReport> {
    return this.request<DiscoveryValidationReport>('/api/v1/causal-discovery/validate', {
      method: 'POST',
      body: JSON.stringify(config),
    });
  }

  public runCausalDiscovery(config: DiscoveryConfig): Promise<DiscoveryResultRecord> {
    return this.request<DiscoveryResultRecord>('/api/v1/causal-discovery/run', {
      method: 'POST',
      body: JSON.stringify(config),
    });
  }

  public getDiscoveryJobs(): Promise<DiscoveryJobStatus[]> {
    return this.request<DiscoveryJobStatus[]>('/api/v1/causal-discovery/jobs');
  }

  public getDiscoveryResults(): Promise<DiscoveryResultRecord[]> {
    return this.request<DiscoveryResultRecord[]>('/api/v1/causal-discovery/results');
  }

  public getDiscoveryGraph(graphId: string): Promise<CandidateCausalGraph> {
    return this.request<CandidateCausalGraph>(
      `/api/v1/causal-discovery/graphs/${encodeURIComponent(graphId)}`
    );
  }

  public validateCandidateGraph(graph: CandidateCausalGraph): Promise<GraphValidationReport> {
    return this.request<GraphValidationReport>('/api/v1/causal-discovery/graphs/validate', {
      method: 'POST',
      body: JSON.stringify({ graph }),
    });
  }

  public compareDiscoveryResults(resultIds: string[]): Promise<DiscoveryComparisonReport> {
    return this.request<DiscoveryComparisonReport>('/api/v1/causal-discovery/compare', {
      method: 'POST',
      body: JSON.stringify({ result_ids: resultIds }),
    });
  }

  // Stage 6: Causal Identification
  public getIdentificationMethods(): Promise<IdentificationMethodDescriptor[]> {
    return this.request<IdentificationMethodDescriptor[]>('/api/v1/causal-identification/methods');
  }

  public validateCausalQuery(query: CausalQuery): Promise<CausalQueryValidationReport> {
    return this.request<CausalQueryValidationReport>('/api/v1/causal-identification/validate', {
      method: 'POST',
      body: JSON.stringify(query),
    });
  }

  public runCausalIdentification(query: CausalQuery): Promise<IdentificationResultRecord> {
    return this.request<IdentificationResultRecord>('/api/v1/causal-identification/run', {
      method: 'POST',
      body: JSON.stringify(query),
    });
  }

  public getIdentificationResults(filters?: {
    dataset_id?: string;
    graph_id?: string;
    identifiable_only?: boolean;
  }): Promise<IdentificationResultRecord[]> {
    const params = new URLSearchParams();
    if (filters?.dataset_id) params.set('dataset_id', filters.dataset_id);
    if (filters?.graph_id) params.set('graph_id', filters.graph_id);
    if (filters?.identifiable_only) params.set('identifiable_only', 'true');
    const qs = params.toString();
    return this.request<IdentificationResultRecord[]>(
      `/api/v1/causal-identification/results${qs ? `?${qs}` : ''}`
    );
  }

  public getIdentificationResult(identificationId: string): Promise<IdentificationResultRecord> {
    return this.request<IdentificationResultRecord>(
      `/api/v1/causal-identification/results/${encodeURIComponent(identificationId)}`
    );
  }

  public getIdentificationAdjustmentSets(
    identificationId: string
  ): Promise<AdjustmentSetCandidate[]> {
    return this.request<AdjustmentSetCandidate[]>(
      `/api/v1/causal-identification/results/${encodeURIComponent(identificationId)}/adjustment-sets`
    );
  }

  // Stage 7: Causal Effect Estimation
  public getEffectEstimators(): Promise<EstimatorDescriptor[]> {
    return this.request<EstimatorDescriptor[]>('/api/v1/causal-estimation/estimators');
  }

  public validateEstimationConfig(config: EstimationConfig): Promise<EstimationValidationReport> {
    return this.request<EstimationValidationReport>('/api/v1/causal-estimation/validate', {
      method: 'POST',
      body: JSON.stringify(config),
    });
  }

  public runCausalEstimation(config: EstimationConfig): Promise<EstimationResultRecord> {
    return this.request<EstimationResultRecord>('/api/v1/causal-estimation/run', {
      method: 'POST',
      body: JSON.stringify(config),
    });
  }

  public getEstimationResults(): Promise<EstimationResultRecord[]> {
    return this.request<EstimationResultRecord[]>('/api/v1/causal-estimation/results');
  }

  public getEstimationResult(estimationId: string): Promise<EstimationResultRecord> {
    return this.request<EstimationResultRecord>(
      `/api/v1/causal-estimation/results/${encodeURIComponent(estimationId)}`
    );
  }

  public getEstimationDiagnostics(estimationId: string): Promise<EstimationDiagnosticsReport> {
    return this.request<EstimationDiagnosticsReport>(
      `/api/v1/causal-estimation/results/${encodeURIComponent(estimationId)}/diagnostics`
    );
  }

  public compareEstimationResults(estimationIds: string[]): Promise<EstimationComparisonReport> {
    return this.request<EstimationComparisonReport>('/api/v1/causal-estimation/compare', {
      method: 'POST',
      body: JSON.stringify({ estimation_ids: estimationIds }),
    });
  }

  // Stage 8: Counterfactual and Intervention Engine
  public getSCMMethods(): Promise<SCMMethodDescriptor[]> {
    return this.request<SCMMethodDescriptor[]>('/api/v1/counterfactual/methods');
  }

  public validateSCMConfig(config: SCMConfig): Promise<SCMValidationReport> {
    return this.request<SCMValidationReport>('/api/v1/counterfactual/scm/validate', {
      method: 'POST',
      body: JSON.stringify(config),
    });
  }

  public fitSCM(config: SCMConfig): Promise<SCMModelRecord> {
    return this.request<SCMModelRecord>('/api/v1/counterfactual/scm/fit', {
      method: 'POST',
      body: JSON.stringify(config),
    });
  }

  public getSCMs(): Promise<SCMModelRecord[]> {
    return this.request<SCMModelRecord[]>('/api/v1/counterfactual/scm');
  }

  public getSCMEquations(scmId: string): Promise<StructuralEquationSpec[]> {
    return this.request<StructuralEquationSpec[]>(
      `/api/v1/counterfactual/scm/${encodeURIComponent(scmId)}/equations`
    );
  }

  public validateIntervention(request: InterventionRequest): Promise<InterventionValidationReport> {
    return this.request<InterventionValidationReport>('/api/v1/counterfactual/interventions/validate', {
      method: 'POST',
      body: JSON.stringify(request),
    });
  }

  public runIntervention(request: InterventionRequest): Promise<InterventionResultRecord> {
    return this.request<InterventionResultRecord>('/api/v1/counterfactual/interventions/run', {
      method: 'POST',
      body: JSON.stringify(request),
    });
  }

  public runCounterfactual(request: CounterfactualRequest): Promise<CounterfactualResultRecord> {
    return this.request<CounterfactualResultRecord>('/api/v1/counterfactual/counterfactuals/run', {
      method: 'POST',
      body: JSON.stringify(request),
    });
  }

  public getCounterfactualRuns(): Promise<CounterfactualRunSummary[]> {
    return this.request<CounterfactualRunSummary[]>('/api/v1/counterfactual/runs');
  }

  public getCounterfactualRun(
    runId: string
  ): Promise<InterventionResultRecord | CounterfactualResultRecord> {
    return this.request<InterventionResultRecord | CounterfactualResultRecord>(
      `/api/v1/counterfactual/runs/${encodeURIComponent(runId)}`
    );
  }

  public getCounterfactualDiagnostics(
    runId: string
  ): Promise<InterventionDiagnosticsReport | SCMDiagnosticsReport> {
    return this.request<InterventionDiagnosticsReport | SCMDiagnosticsReport>(
      `/api/v1/counterfactual/runs/${encodeURIComponent(runId)}/diagnostics`
    );
  }

  public compareInterventions(runIds: string[]): Promise<InterventionComparisonReport> {
    return this.request<InterventionComparisonReport>('/api/v1/counterfactual/interventions/compare', {
      method: 'POST',
      body: JSON.stringify({ run_ids: runIds }),
    });
  }

  // Stage 9: Explainability Engine
  public getExplainabilityMethods(): Promise<ExplainabilityMethodDescriptor[]> {
    return this.request<ExplainabilityMethodDescriptor[]>('/api/v1/explainability/methods');
  }

  public validateExplanation(
    request: ExplanationValidationRequest
  ): Promise<ExplanationValidationReport> {
    return this.request<ExplanationValidationReport>('/api/v1/explainability/validate', {
      method: 'POST',
      body: JSON.stringify(request),
    });
  }

  public explainPredictiveGlobal(
    request: PredictiveGlobalExplanationRequest
  ): Promise<ExplanationResultRecord> {
    return this.request<ExplanationResultRecord>('/api/v1/explainability/predictive/global', {
      method: 'POST',
      body: JSON.stringify(request),
    });
  }

  public explainPredictiveLocal(
    request: PredictiveLocalExplanationRequest
  ): Promise<ExplanationResultRecord> {
    return this.request<ExplanationResultRecord>('/api/v1/explainability/predictive/local', {
      method: 'POST',
      body: JSON.stringify(request),
    });
  }

  public comparePredictiveExplanations(
    explanationIds: string[]
  ): Promise<PredictiveComparisonReport> {
    return this.request<PredictiveComparisonReport>('/api/v1/explainability/predictive/compare', {
      method: 'POST',
      body: JSON.stringify({ explanation_ids: explanationIds }),
    });
  }

  public explainCausalGraph(
    request: CausalGraphExplanationRequest
  ): Promise<ExplanationResultRecord> {
    return this.request<ExplanationResultRecord>('/api/v1/explainability/causal/graph', {
      method: 'POST',
      body: JSON.stringify(request),
    });
  }

  public explainCausalIdentification(identificationId: string): Promise<ExplanationResultRecord> {
    return this.request<ExplanationResultRecord>('/api/v1/explainability/causal/identification', {
      method: 'POST',
      body: JSON.stringify({ identification_id: identificationId }),
    });
  }

  public explainCausalEffect(estimationId: string): Promise<ExplanationResultRecord> {
    return this.request<ExplanationResultRecord>('/api/v1/explainability/causal/effect', {
      method: 'POST',
      body: JSON.stringify({ estimation_id: estimationId }),
    });
  }

  public explainCausalPathways(
    request: CausalPathwayExplanationRequest
  ): Promise<ExplanationResultRecord> {
    return this.request<ExplanationResultRecord>('/api/v1/explainability/causal/pathways', {
      method: 'POST',
      body: JSON.stringify(request),
    });
  }

  public explainCausalMediation(
    request: CausalMediationExplanationRequest
  ): Promise<ExplanationResultRecord> {
    return this.request<ExplanationResultRecord>('/api/v1/explainability/causal/mediation', {
      method: 'POST',
      body: JSON.stringify(request),
    });
  }

  public explainIntervention(runId: string): Promise<ExplanationResultRecord> {
    return this.request<ExplanationResultRecord>('/api/v1/explainability/intervention', {
      method: 'POST',
      body: JSON.stringify({ run_id: runId }),
    });
  }

  public explainCounterfactual(
    runId: string,
    redactRawExogenousValues = false
  ): Promise<ExplanationResultRecord> {
    return this.request<ExplanationResultRecord>('/api/v1/explainability/counterfactual', {
      method: 'POST',
      body: JSON.stringify({
        run_id: runId,
        redact_raw_exogenous_values: redactRawExogenousValues,
      }),
    });
  }

  public getExplanationResults(): Promise<ExplanationSummary[]> {
    return this.request<ExplanationSummary[]>('/api/v1/explainability/results');
  }

  public getExplanationResult(explanationId: string): Promise<ExplanationResultRecord> {
    return this.request<ExplanationResultRecord>(
      `/api/v1/explainability/results/${encodeURIComponent(explanationId)}`
    );
  }

  public getExplanationDiagnostics(explanationId: string): Promise<ExplanationDiagnosticsReport> {
    return this.request<ExplanationDiagnosticsReport>(
      `/api/v1/explainability/results/${encodeURIComponent(explanationId)}/diagnostics`
    );
  }

  // Stage 10: Reliability & Uncertainty Evaluation Engine
  public getReliabilityMethods(): Promise<ReliabilityMethodDescriptor[]> {
    return this.request<ReliabilityMethodDescriptor[]>('/api/v1/reliability/methods');
  }

  public evaluatePredictiveReliability(request: {
    model_id: string;
    evaluation_dataset_id?: string | null;
    n_bins?: number;
    nominal_coverage?: number;
    random_seed?: number;
  }): Promise<ReliabilityResultRecord> {
    return this.request<ReliabilityResultRecord>('/api/v1/reliability/predictive/evaluate', {
      method: 'POST',
      body: JSON.stringify(request),
    });
  }

  public evaluatePredictiveCalibration(request: {
    model_id: string;
    calibration_method: CalibrationMethodOption;
    n_bins?: number;
    random_seed?: number;
  }): Promise<ReliabilityResultRecord> {
    return this.request<ReliabilityResultRecord>('/api/v1/reliability/predictive/calibration', {
      method: 'POST',
      body: JSON.stringify(request),
    });
  }

  public evaluatePredictiveUncertainty(request: {
    model_id: string;
    n_bootstrap?: number;
    confidence_level?: number;
    random_seed?: number;
  }): Promise<ReliabilityResultRecord> {
    return this.request<ReliabilityResultRecord>('/api/v1/reliability/predictive/uncertainty', {
      method: 'POST',
      body: JSON.stringify(request),
    });
  }

  public evaluateCausalReliability(request: {
    estimation_id?: string | null;
    identification_id?: string | null;
  }): Promise<ReliabilityResultRecord> {
    return this.request<ReliabilityResultRecord>('/api/v1/reliability/causal/evaluate', {
      method: 'POST',
      body: JSON.stringify(request),
    });
  }

  public evaluateSCMReliability(scmId: string): Promise<ReliabilityResultRecord> {
    return this.request<ReliabilityResultRecord>('/api/v1/reliability/scm/evaluate', {
      method: 'POST',
      body: JSON.stringify({ scm_id: scmId }),
    });
  }

  public evaluateCounterfactualReliability(runId: string): Promise<ReliabilityResultRecord> {
    return this.request<ReliabilityResultRecord>('/api/v1/reliability/counterfactual/evaluate', {
      method: 'POST',
      body: JSON.stringify({ run_id: runId }),
    });
  }

  public evaluateDistributionShift(request: {
    reference_dataset_id: string;
    evaluation_dataset_id: string;
    target_column?: string | null;
    model_id?: string | null;
  }): Promise<ReliabilityResultRecord> {
    return this.request<ReliabilityResultRecord>('/api/v1/reliability/distribution-shift/evaluate', {
      method: 'POST',
      body: JSON.stringify(request),
    });
  }

  public evaluateIntegratedReliability(request: {
    model_id?: string | null;
    identification_id?: string | null;
    estimation_id?: string | null;
    scm_id?: string | null;
    run_id?: string | null;
    reference_dataset_id?: string | null;
    evaluation_dataset_id?: string | null;
    n_bootstrap?: number;
    random_seed?: number;
  }): Promise<ReliabilityResultRecord> {
    return this.request<ReliabilityResultRecord>('/api/v1/reliability/evaluate', {
      method: 'POST',
      body: JSON.stringify(request),
    });
  }

  public getReliabilityResults(): Promise<ReliabilitySummary[]> {
    return this.request<ReliabilitySummary[]>('/api/v1/reliability/results');
  }

  public getReliabilityResult(reliabilityId: string): Promise<ReliabilityResultRecord> {
    return this.request<ReliabilityResultRecord>(
      `/api/v1/reliability/results/${encodeURIComponent(reliabilityId)}`
    );
  }

  public getReliabilityDiagnostics(reliabilityId: string): Promise<ReliabilityDiagnosticsReport> {
    return this.request<ReliabilityDiagnosticsReport>(
      `/api/v1/reliability/results/${encodeURIComponent(reliabilityId)}/diagnostics`
    );
  }

  // Stage 11: Evidence and Robustness Check Engine
  public getEvidenceMethods(): Promise<EvidenceMethodDescriptor[]> {
    return this.request<EvidenceMethodDescriptor[]>('/api/v1/evidence/methods');
  }

  public validateEvidenceRequest(request: {
    evaluation_type: EvidenceEvaluationType;
    estimation_id?: string | null;
    estimation_ids?: string[] | null;
    identification_id?: string | null;
    graph_id?: string | null;
    reliability_id?: string | null;
    placebo_outcome_column?: string | null;
    negative_control_role_confirmed?: boolean;
  }): Promise<EvidenceValidationReport> {
    return this.request<EvidenceValidationReport>('/api/v1/evidence/validate', {
      method: 'POST',
      body: JSON.stringify(request),
    });
  }

  public runRandomCommonCause(request: {
    estimation_id: string;
    n_simulations?: number;
    relative_tolerance?: number;
    absolute_tolerance?: number;
    random_seed?: number;
  }): Promise<EvidenceResultRecord> {
    return this.request<EvidenceResultRecord>('/api/v1/evidence/refutation/random-common-cause', {
      method: 'POST',
      body: JSON.stringify(request),
    });
  }

  public runPlaceboTreatment(request: {
    estimation_id: string;
    placebo_method?: 'permutation' | 'independent_draw';
    n_simulations?: number;
    null_tolerance?: number;
    alpha?: number;
    random_seed?: number;
  }): Promise<EvidenceResultRecord> {
    return this.request<EvidenceResultRecord>('/api/v1/evidence/refutation/placebo-treatment', {
      method: 'POST',
      body: JSON.stringify(request),
    });
  }

  public runPlaceboOutcome(request: {
    estimation_id: string;
    placebo_outcome_column: string;
    negative_control_role_confirmed: boolean;
    scientific_rationale: string;
    alpha?: number;
    random_seed?: number;
  }): Promise<EvidenceResultRecord> {
    return this.request<EvidenceResultRecord>('/api/v1/evidence/refutation/placebo-outcome', {
      method: 'POST',
      body: JSON.stringify(request),
    });
  }

  public runSubsampleStability(request: {
    estimation_id: string;
    subsample_fraction?: number;
    n_subsamples?: number;
    random_seed?: number;
  }): Promise<EvidenceResultRecord> {
    return this.request<EvidenceResultRecord>('/api/v1/evidence/refutation/subsample', {
      method: 'POST',
      body: JSON.stringify(request),
    });
  }

  public runBootstrapStability(request: {
    estimation_id: string;
    n_bootstrap?: number;
    confidence_level?: number;
    random_seed?: number;
  }): Promise<EvidenceResultRecord> {
    return this.request<EvidenceResultRecord>('/api/v1/evidence/refutation/bootstrap', {
      method: 'POST',
      body: JSON.stringify(request),
    });
  }

  public runUnmeasuredConfounding(request: {
    estimation_id: string;
    practical_effect_threshold?: number;
    alpha?: number;
  }): Promise<EvidenceResultRecord> {
    return this.request<EvidenceResultRecord>('/api/v1/evidence/sensitivity/unmeasured-confounding', {
      method: 'POST',
      body: JSON.stringify(request),
    });
  }

  public runEValueSensitivity(request: {
    effect_measure: EValueEffectMeasure;
    point_estimate: number;
    ci_lower?: number | null;
    ci_upper?: number | null;
    baseline_risk?: number | null;
    estimation_id?: string | null;
    notes?: string;
  }): Promise<EvidenceResultRecord> {
    return this.request<EvidenceResultRecord>('/api/v1/evidence/sensitivity/e-value', {
      method: 'POST',
      body: JSON.stringify(request),
    });
  }

  public runRosenbaumBounds(request: {
    treated_outcomes: number[];
    control_outcomes: number[];
    gamma_grid?: number[];
    alternative?: 'greater' | 'less' | 'two_sided';
    alpha?: number;
    matching_design_description?: string;
    estimation_id?: string | null;
  }): Promise<EvidenceResultRecord> {
    return this.request<EvidenceResultRecord>('/api/v1/evidence/sensitivity/rosenbaum', {
      method: 'POST',
      body: JSON.stringify(request),
    });
  }

  public runAdjustmentSetRobustness(request: {
    estimation_id: string;
    max_sets?: number;
    candidate_adjustment_sets?: string[][] | null;
    random_seed?: number;
  }): Promise<EvidenceResultRecord> {
    return this.request<EvidenceResultRecord>('/api/v1/evidence/robustness/adjustment-sets', {
      method: 'POST',
      body: JSON.stringify(request),
    });
  }

  public runEstimatorRobustness(request: {
    estimation_ids: string[];
    practical_difference_threshold?: number;
  }): Promise<EvidenceResultRecord> {
    return this.request<EvidenceResultRecord>('/api/v1/evidence/robustness/estimators', {
      method: 'POST',
      body: JSON.stringify(request),
    });
  }

  public runGraphRobustness(request: {
    graph_id: string;
    dataset_id: string;
    dataset_version?: string;
    treatment: string;
    outcome: string;
    max_orientations?: number;
    reestimate_effects?: boolean;
    random_seed?: number;
  }): Promise<EvidenceResultRecord> {
    return this.request<EvidenceResultRecord>('/api/v1/evidence/robustness/graph', {
      method: 'POST',
      body: JSON.stringify(request),
    });
  }

  public runSpecificationRobustness(request: {
    estimation_id: string;
    include_alternative_outcome_model?: boolean;
    include_trimming_sensitivity?: boolean;
    trim_quantile?: number;
    include_propensity_clip_sensitivity?: boolean;
    include_subsample_sensitivity?: boolean;
    random_seed?: number;
  }): Promise<EvidenceResultRecord> {
    return this.request<EvidenceResultRecord>('/api/v1/evidence/robustness/specification', {
      method: 'POST',
      body: JSON.stringify(request),
    });
  }

  public evaluateIntegratedEvidence(request: {
    estimation_id?: string | null;
    estimation_ids?: string[] | null;
    identification_id?: string | null;
    graph_id?: string | null;
    reliability_id?: string | null;
    run_random_common_cause?: boolean;
    run_placebo_treatment?: boolean;
    run_subsample_stability?: boolean;
    run_unmeasured_confounding?: boolean;
    run_adjustment_set_robustness?: boolean;
    run_specification_robustness?: boolean;
    practical_effect_threshold?: number;
    random_seed?: number;
  }): Promise<EvidenceResultRecord> {
    return this.request<EvidenceResultRecord>('/api/v1/evidence/evaluate', {
      method: 'POST',
      body: JSON.stringify(request),
    });
  }

  public getEvidenceResults(): Promise<EvidenceSummary[]> {
    return this.request<EvidenceSummary[]>('/api/v1/evidence/results');
  }

  public getEvidenceResult(evidenceId: string): Promise<EvidenceResultRecord> {
    return this.request<EvidenceResultRecord>(
      `/api/v1/evidence/results/${encodeURIComponent(evidenceId)}`
    );
  }

  public getEvidenceDiagnostics(evidenceId: string): Promise<EvidenceDiagnosticsReport> {
    return this.request<EvidenceDiagnosticsReport>(
      `/api/v1/evidence/results/${encodeURIComponent(evidenceId)}/diagnostics`
    );
  }

  // Stage 12: Decision Intelligence Engine
  public getDecisionMethods(): Promise<DecisionMethodDescriptor[]> {
    return this.request<DecisionMethodDescriptor[]>('/api/v1/decisions/methods');
  }

  public evaluateDecision(payload: Record<string, unknown>): Promise<DecisionResultRecord> {
    return this.request<DecisionResultRecord>('/api/v1/decisions/evaluate', {
      method: 'POST',
      body: JSON.stringify(payload),
    });
  }

  public optimizeDecision(payload: Record<string, unknown>): Promise<DecisionResultRecord> {
    return this.request<DecisionResultRecord>('/api/v1/decisions/optimize', {
      method: 'POST',
      body: JSON.stringify(payload),
    });
  }

  public getDecisionResults(): Promise<DecisionSummary[]> {
    return this.request<DecisionSummary[]>('/api/v1/decisions/results');
  }

  public getDecisionResult(decisionId: string): Promise<DecisionResultRecord> {
    return this.request<DecisionResultRecord>(
      `/api/v1/decisions/results/${encodeURIComponent(decisionId)}`
    );
  }

  public getDecisionDiagnostics(decisionId: string): Promise<DecisionDiagnosticsReport> {
    return this.request<DecisionDiagnosticsReport>(
      `/api/v1/decisions/results/${encodeURIComponent(decisionId)}/diagnostics`
    );
  }

  // Stage 13: Abstain / Request More Evidence
  public getAbstentionGates(): Promise<DecisionGateDescriptor[]> {
    return this.request<DecisionGateDescriptor[]>('/api/v1/abstention/gates');
  }

  public evaluateAbstention(payload: Record<string, unknown>): Promise<AbstentionResultRecord> {
    return this.request<AbstentionResultRecord>('/api/v1/abstention/evaluate', {
      method: 'POST',
      body: JSON.stringify(payload),
    });
  }

  public getAbstentionResults(): Promise<AbstentionSummary[]> {
    return this.request<AbstentionSummary[]>('/api/v1/abstention/results');
  }

  public getAbstentionResult(abstentionId: string): Promise<AbstentionResultRecord> {
    return this.request<AbstentionResultRecord>(
      `/api/v1/abstention/results/${encodeURIComponent(abstentionId)}`
    );
  }

  public getAbstentionEvidenceRequests(abstentionId: string): Promise<EvidenceRequestItem[]> {
    return this.request<EvidenceRequestItem[]>(
      `/api/v1/abstention/results/${encodeURIComponent(abstentionId)}/evidence-requests`
    );
  }

  // Stage 14: Explainable Decision Recommendations
  public generateRecommendation(payload: {
    decision_id: string;
    abstention_id: string;
    explainability_id?: string | null;
    notes?: string;
  }): Promise<RecommendationResultRecord> {
    return this.request<RecommendationResultRecord>('/api/v1/recommendations/generate', {
      method: 'POST',
      body: JSON.stringify(payload),
    });
  }

  public getRecommendationResults(): Promise<RecommendationSummary[]> {
    return this.request<RecommendationSummary[]>('/api/v1/recommendations/results');
  }

  public getRecommendationResult(recommendationId: string): Promise<RecommendationResultRecord> {
    return this.request<RecommendationResultRecord>(
      `/api/v1/recommendations/results/${encodeURIComponent(recommendationId)}`
    );
  }

  public getRecommendationExplanation(recommendationId: string): Promise<RecommendationExplanation> {
    return this.request<RecommendationExplanation>(
      `/api/v1/recommendations/results/${encodeURIComponent(recommendationId)}/explanation`
    );
  }

  // Stage 15: Human Feedback & Monitoring
  public submitHumanFeedback(payload: Record<string, unknown>): Promise<HumanFeedbackRecord> {
    return this.request<HumanFeedbackRecord>('/api/v1/monitoring/feedback', {
      method: 'POST',
      body: JSON.stringify(payload),
    });
  }

  public getHumanFeedback(): Promise<HumanFeedbackRecord[]> {
    return this.request<HumanFeedbackRecord[]>('/api/v1/monitoring/feedback');
  }

  public recordObservedOutcome(payload: Record<string, unknown>): Promise<ObservedOutcomeRecord> {
    return this.request<ObservedOutcomeRecord>('/api/v1/monitoring/outcomes', {
      method: 'POST',
      body: JSON.stringify(payload),
    });
  }

  public runMonitoring(payload: Record<string, unknown>): Promise<MonitoringRunResultRecord> {
    return this.request<MonitoringRunResultRecord>('/api/v1/monitoring/monitor', {
      method: 'POST',
      body: JSON.stringify(payload),
    });
  }

  public getMonitoringAlerts(): Promise<MonitoringAlertRecord[]> {
    return this.request<MonitoringAlertRecord[]>('/api/v1/monitoring/alerts');
  }

  public triggerReassessment(payload: Record<string, unknown>): Promise<ReassessmentEventRecord> {
    return this.request<ReassessmentEventRecord>('/api/v1/monitoring/reassess', {
      method: 'POST',
      body: JSON.stringify(payload),
    });
  }

  public getMonitoringEvents(): Promise<MonitoringRunResultRecord[]> {
    return this.request<MonitoringRunResultRecord[]>('/api/v1/monitoring/events');
  }

  public getDecisionAuditTrail(decisionId: string): Promise<DecisionAuditTrailRecord> {
    return this.request<DecisionAuditTrailRecord>(
      `/api/v1/monitoring/decisions/${encodeURIComponent(decisionId)}/audit`
    );
  }

  // Dataset-Adaptive Intelligence Architecture (Phases 1–6)
  public getDatasetIntelligenceProfile(
    datasetId: string,
    options?: { version?: string; persistNewVersion?: boolean }
  ): Promise<DatasetIntelligenceProfile> {
    const params = new URLSearchParams();
    if (options?.version) params.set('version', options.version);
    if (options?.persistNewVersion) params.set('persist_new_version', 'true');
    const qs = params.toString() ? `?${params.toString()}` : '';
    return this.request<DatasetIntelligenceProfile>(
      `/api/v1/datasets/${encodeURIComponent(datasetId)}/intelligence${qs}`
    );
  }

  public getDatasetIntelligenceVersions(
    datasetId: string
  ): Promise<DatasetIntelligenceProfileVersionSummary[]> {
    return this.request<DatasetIntelligenceProfileVersionSummary[]>(
      `/api/v1/datasets/${encodeURIComponent(datasetId)}/intelligence/versions`
    );
  }

  public saveDatasetIntelligenceOverrides(
    datasetId: string,
    payload: DatasetIntelligenceOverrideRequest,
    version = 'raw'
  ): Promise<DatasetIntelligenceProfile> {
    return this.request<DatasetIntelligenceProfile>(
      `/api/v1/datasets/${encodeURIComponent(datasetId)}/intelligence/overrides?version=${encodeURIComponent(version)}`,
      {
        method: 'PUT',
        body: JSON.stringify(payload),
      }
    );
  }

  public validateDatasetAdaptively(
    datasetId: string,
    payload: AdaptiveValidationRequest = {}
  ): Promise<AdaptiveValidationSummary> {
    return this.request<AdaptiveValidationSummary>(
      `/api/v1/datasets/${encodeURIComponent(datasetId)}/intelligence/validate`,
      {
        method: 'POST',
        body: JSON.stringify(payload),
      }
    );
  }

  public compareDatasetDomains(
    datasetId: string,
    version = 'raw'
  ): Promise<MultiDomainComparisonReport> {
    return this.request<MultiDomainComparisonReport>(
      `/api/v1/datasets/${encodeURIComponent(datasetId)}/intelligence/domain-comparison?version=${encodeURIComponent(version)}`
    );
  }

  public extractDatasetDomainSlice(
    datasetId: string,
    payload: DomainSliceRequest
  ): Promise<DomainSliceResponse> {
    return this.request<DomainSliceResponse>(
      `/api/v1/datasets/${encodeURIComponent(datasetId)}/intelligence/extract-domain`,
      {
        method: 'POST',
        body: JSON.stringify(payload),
      }
    );
  }

  // 6-Stage Dependency-Aware Pipeline Orchestration
  public getWorkspaceStageMappings(): Promise<WorkspaceStageMapping[]> {
    return this.request<WorkspaceStageMapping[]>('/api/v1/pipeline/workspaces');
  }

  public getDatasetPipelineStatus(
    datasetId: string,
    version = 'raw'
  ): Promise<DatasetPipelineStatus> {
    return this.request<DatasetPipelineStatus>(
      `/api/v1/pipeline/status/${encodeURIComponent(datasetId)}?version=${encodeURIComponent(version)}`
    );
  }

  public executePipelineStage(
    stageNumber: number,
    payload: StageExecutionRequest
  ): Promise<PipelineExecutionRun> {
    return this.request<PipelineExecutionRun>(`/api/v1/pipeline/execute/stage/${stageNumber}`, {
      method: 'POST',
      body: JSON.stringify(payload),
    });
  }

  public executeWorkspacePipeline(
    workspaceId: string,
    payload: StageExecutionRequest
  ): Promise<PipelineExecutionRun> {
    return this.request<PipelineExecutionRun>(
      `/api/v1/pipeline/execute/workspace/${encodeURIComponent(workspaceId)}`,
      {
        method: 'POST',
        body: JSON.stringify(payload),
      }
    );
  }

  public getPipelineRuns(datasetId?: string): Promise<PipelineExecutionRun[]> {
    const qs = datasetId ? `?dataset_id=${encodeURIComponent(datasetId)}` : '';
    return this.request<PipelineExecutionRun[]>(`/api/v1/pipeline/runs${qs}`);
  }

  // Unified Email/Password Auth, Immediate Registration, Password Recovery, Workspace & Admin Governance
  public getAuthMe(): Promise<AuthMeResponse> {
    return this.request<AuthMeResponse>('/api/v1/auth/me');
  }

  public register(payload: RegisterRequest): Promise<AuthMeResponse> {
    return this.request<AuthMeResponse>('/api/v1/auth/register', {
      method: 'POST',
      body: JSON.stringify(payload),
    });
  }

  public login(payload: LoginRequest): Promise<AuthMeResponse> {
    return this.request<AuthMeResponse>('/api/v1/auth/login', {
      method: 'POST',
      body: JSON.stringify(payload),
    });
  }

  public logout(): Promise<{ logged_out: boolean }> {
    return this.request<{ logged_out: boolean }>('/api/v1/auth/logout', {
      method: 'POST',
    });
  }

  public logoutAll(): Promise<{ logged_out_all: boolean; sessions_revoked: number }> {
    return this.request<{ logged_out_all: boolean; sessions_revoked: number }>(
      '/api/v1/auth/logout-all',
      { method: 'POST' }
    );
  }

  public forgotPassword(payload: ForgotPasswordRequest): Promise<{
    accepted: boolean;
    message: string;
  }> {
    return this.request('/api/v1/auth/forgot-password', {
      method: 'POST',
      body: JSON.stringify(payload),
    });
  }

  public resetPassword(payload: ResetPasswordRequest): Promise<{
    reset: boolean;
    sessions_revoked: number;
    message: string;
  }> {
    return this.request('/api/v1/auth/reset-password', {
      method: 'POST',
      body: JSON.stringify(payload),
    });
  }

  public changePassword(payload: ChangePasswordRequest): Promise<{
    changed: boolean;
    other_sessions_revoked: number;
  }> {
    return this.request('/api/v1/auth/change-password', {
      method: 'POST',
      body: JSON.stringify(payload),
    });
  }

  public listSessions(): Promise<SessionSummary[]> {
    return this.request<SessionSummary[]>('/api/v1/auth/sessions');
  }

  public revokeSession(sessionId: string): Promise<{ revoked: boolean; session_id: string }> {
    return this.request(`/api/v1/auth/sessions/${encodeURIComponent(sessionId)}`, {
      method: 'DELETE',
    });
  }

  public getWorkspaceSummary(): Promise<WorkspaceSummaryResponse> {
    return this.request<WorkspaceSummaryResponse>('/api/v1/workspace/summary');
  }

  public clonePublicSample(datasetId: string): Promise<DatasetUploadResponse> {
    return this.request<DatasetUploadResponse>(
      `/api/v1/workspace/clone-sample/${encodeURIComponent(datasetId)}`,
      { method: 'POST' }
    );
  }

  public deleteUserDataset(datasetId: string): Promise<{
    deleted: boolean;
    dataset_id: string;
    removed_files: number;
    storage_used_bytes: number;
  }> {
    return this.request(`/api/v1/workspace/datasets/${encodeURIComponent(datasetId)}`, {
      method: 'DELETE',
    });
  }

  public deleteUserArtifact(
    artifactType: string,
    artifactId: string
  ): Promise<{
    deleted: boolean;
    artifact_type: string;
    artifact_id: string;
    storage_used_bytes: number;
  }> {
    return this.request(
      `/api/v1/workspace/artifacts/${encodeURIComponent(artifactType)}/${encodeURIComponent(artifactId)}`,
      { method: 'DELETE' }
    );
  }

  public deleteOwnAccount(payload: DeleteAccountRequest): Promise<{
    account_deleted: boolean;
    workspace_purged: boolean;
  }> {
    return this.request('/api/v1/workspace/account', {
      method: 'DELETE',
      body: JSON.stringify(payload),
    });
  }

  public getPublicShowcase(): Promise<PublicShowcaseResponse> {
    return this.request<PublicShowcaseResponse>('/api/v1/public/showcase');
  }

  public listAdminUsers(role?: CIFRole): Promise<UserSummary[]> {
    const qs = role ? `?role=${encodeURIComponent(role)}` : '';
    return this.request<UserSummary[]>(`/api/v1/admin/users${qs}`);
  }

  public createReviewer(payload: CreateReviewerRequest): Promise<CreateReviewerResponse> {
    return this.request<CreateReviewerResponse>('/api/v1/admin/reviewers', {
      method: 'POST',
      body: JSON.stringify(payload),
    });
  }

  public updateAdminUser(userId: string, payload: UpdateUserRequest): Promise<UserSummary> {
    return this.request<UserSummary>(`/api/v1/admin/users/${encodeURIComponent(userId)}`, {
      method: 'PATCH',
      body: JSON.stringify(payload),
    });
  }

  public listVisibilityBindings(artifactType?: string): Promise<VisibilityRecord[]> {
    const qs = artifactType ? `?artifact_type=${encodeURIComponent(artifactType)}` : '';
    return this.request<VisibilityRecord[]>(`/api/v1/admin/visibility${qs}`);
  }

  public setArtifactVisibility(
    artifactType: string,
    artifactId: string,
    payload: UpdateVisibilityRequest
  ): Promise<VisibilityRecord> {
    return this.request<VisibilityRecord>(
      `/api/v1/admin/visibility/${encodeURIComponent(artifactType)}/${encodeURIComponent(artifactId)}`,
      {
        method: 'PUT',
        body: JSON.stringify(payload),
      }
    );
  }

  public listAuditLogs(limit = 100): Promise<AuditEventRecord[]> {
    return this.request<AuditEventRecord[]>(`/api/v1/admin/audit-logs?limit=${limit}`);
  }

  public purgeReviewerSandbox(userId: string): Promise<{ user_id: string; removed_artifacts: number }> {
    return this.request<{ user_id: string; removed_artifacts: number }>(
      `/api/v1/admin/reviewer-sandboxes/${encodeURIComponent(userId)}`,
      {
        method: 'DELETE',
      }
    );
  }
}

export const cifApi = new CIFApiClient();
