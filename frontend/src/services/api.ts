import type {
  ApiErrorBody,
  BackendModuleDescriptor,
  ContractSchemasSummary,
  DatasetMetadata,
  DatasetValidationResponse,
  DomainAdapterSummary,
  ExperimentCreateRequest,
  ExperimentRecord,
  HealthResponse,
  PipelineStageDescriptor,
} from '../types/cif';

const DEFAULT_API_BASE =
  (import.meta.env.VITE_API_BASE_URL as string | undefined) || 'http://127.0.0.1:8000';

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

export class CIFApiClient {
  private readonly baseUrl: string;

  constructor(baseUrl: string = DEFAULT_API_BASE) {
    this.baseUrl = baseUrl.replace(/\/$/, '');
  }

  public getBaseUrl(): string {
    return this.baseUrl;
  }

  private async request<T>(path: string, init?: RequestInit): Promise<T> {
    const response = await fetch(`${this.baseUrl}${path}`, {
      headers: {
        'Content-Type': 'application/json',
        ...(init?.headers || {}),
      },
      ...init,
    });

    const contentType = response.headers.get('content-type') || '';
    const isJson = contentType.includes('application/json');
    const parsed = isJson ? await response.json() : null;

    if (!response.ok) {
      throw new CIFApiError(
        response.status,
        (parsed as Partial<ApiErrorBody>) || {},
        `Request to ${path} failed with HTTP ${response.status}`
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
}

export const cifApi = new CIFApiClient();
