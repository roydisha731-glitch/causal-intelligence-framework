import { afterEach, describe, expect, it, vi } from 'vitest';
import { CIFApiClient, CIFApiError } from '../services/api';

describe('CIFApiClient frontend/backend connectivity', () => {
  afterEach(() => {
    vi.unstubAllGlobals();
  });

  it('calls /api/v1/health and returns typed health telemetry', async () => {
    const fetchMock = vi.fn(async () =>
      new Response(
        JSON.stringify({
          status: 'ok',
          service: 'Causal Intelligence Framework API',
          version: '0.1.0-phase1',
          api_version: 'v1',
          environment: 'development',
          phase: 'Phase 1 - Research Foundation',
          timestamp: '2026-12-17T06:00:00Z',
          pipeline_stages_registered: 15,
          backend_modules_registered: 12,
          domains_registered: ['healthcare', 'education', 'finance', 'business'],
          algorithms_implemented_count: 0,
        }),
        { status: 200, headers: { 'Content-Type': 'application/json' } }
      )
    );
    vi.stubGlobal('fetch', fetchMock);

    const client = new CIFApiClient('http://127.0.0.1:8000');
    const health = await client.getHealth();

    expect(fetchMock).toHaveBeenCalledWith(
      'http://127.0.0.1:8000/api/v1/health',
      expect.objectContaining({
        headers: expect.objectContaining({ 'Content-Type': 'application/json' }),
      })
    );
    expect(health.status).toBe('ok');
    expect(health.pipeline_stages_registered).toBe(15);
    expect(health.algorithms_implemented_count).toBe(0);
  });

  it('surfaces structured HTTP 501 CIFApiError for unimplemented placeholder stages', async () => {
    const fetchMock = vi.fn(async () =>
      new Response(
        JSON.stringify({
          error_code: 'STAGE_NOT_IMPLEMENTED',
          message: 'Module causal_estimation is an interface placeholder in Phase 1.',
          request_id: 'req-501-test',
        }),
        { status: 501, headers: { 'Content-Type': 'application/json' } }
      )
    );
    vi.stubGlobal('fetch', fetchMock);

    const client = new CIFApiClient('http://127.0.0.1:8000');

    await expect(client.probeModuleExecution('causal_estimation')).rejects.toThrow(CIFApiError);

    try {
      await client.probeModuleExecution('causal_estimation');
    } catch (err) {
      expect(err).toBeInstanceOf(CIFApiError);
      const apiErr = err as CIFApiError;
      expect(apiErr.status).toBe(501);
      expect(apiErr.errorCode).toBe('STAGE_NOT_IMPLEMENTED');
      expect(apiErr.requestId).toBe('req-501-test');
    }
  });

  it('sends POST payload to /api/v1/datasets/validate with register flag', async () => {
    const fetchMock = vi.fn(async () =>
      new Response(
        JSON.stringify({
          valid: true,
          registered: true,
          dataset_id: 'ds-01',
          feature_count: 1,
          missing_data_policy: 'flag_and_preserve',
          domain_issues: [],
        }),
        { status: 200, headers: { 'Content-Type': 'application/json' } }
      )
    );
    vi.stubGlobal('fetch', fetchMock);

    const client = new CIFApiClient('http://127.0.0.1:8000');
    const res = await client.validateDataset(
      {
        dataset_id: 'ds-01',
        name: 'Schema 01',
        version: '1.0.0',
        description: 'Test',
        domain: {
          domain_type: 'finance',
          adapter_id: 'cif.domain_adapters.finance',
          decision_stakes: 'high',
        },
        source_uri: 'data/raw/test.csv',
        features: [{ name: 't', data_type: 'binary', role: 'treatment', missing_rate: 0 }],
        missing_data_policy: 'flag_and_preserve',
        provenance: { source_id: 'vitest' },
      },
      true
    );

    expect(res.valid).toBe(true);
    expect(res.registered).toBe(true);
    expect(fetchMock).toHaveBeenCalledWith(
      'http://127.0.0.1:8000/api/v1/datasets/validate?register=true',
      expect.objectContaining({ method: 'POST' })
    );
  });
});
