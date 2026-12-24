import { afterEach, describe, expect, it, vi } from 'vitest';
import { CIFApiClient, CIFApiError, formatApiError, resolveApiBaseUrl } from '../services/api';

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
          pipeline_stages_registered: 6,
          legacy_stages_mapped: 15,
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
    expect(health.pipeline_stages_registered).toBe(6);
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

  it('uploads multipart FormData without overriding Content-Type to JSON', async () => {
    const fetchMock = vi.fn(async (_url: RequestInfo | URL, _init?: RequestInit) =>
      new Response(
        JSON.stringify({
          dataset_id: 'ds-up-01',
          metadata: {
            dataset_id: 'ds-up-01',
            name: 'sample',
            version: '1.0.0',
            description: 'raw',
            domain: {
              domain_type: 'business',
              adapter_id: 'cif.domain_adapters.business',
              decision_stakes: 'moderate',
            },
            source_uri: 'data/raw/ds-up-01_sample.csv',
            record_count: 1,
            features: [],
            missing_data_policy: 'flag_and_preserve',
            provenance: { source_id: 'upload:sample.csv' },
          },
          file_format: 'csv',
          original_filename: 'sample.csv',
          file_size_bytes: 12,
          sha256_checksum: 'c'.repeat(64),
          raw_storage_path: 'data/raw/ds-up-01_sample.csv',
          record_state: 'observed_raw',
          domain_issues: [],
          provenance: { source_id: 'upload:sample.csv' },
        }),
        { status: 201, headers: { 'Content-Type': 'application/json' } }
      )
    );
    vi.stubGlobal('fetch', fetchMock);

    const client = new CIFApiClient('http://127.0.0.1:8000');
    const file = new File(['a,b\n1,2\n'], 'sample.csv', { type: 'text/csv' });
    const uploaded = await client.uploadDataset({
      file,
      domainType: 'business',
      treatmentColumn: 'a',
      outcomeColumn: 'b',
    });

    expect(uploaded.dataset_id).toBe('ds-up-01');
    const [, init] = fetchMock.mock.calls[0] ?? [];
    expect(init?.body).toBeInstanceOf(FormData);
    expect((init?.headers as Record<string, string>)['Content-Type']).toBeUndefined();
  });

  it('calls /api/v1/predictive/models/{id}/predict and preserves non-causal metadata', async () => {
    const fetchMock = vi.fn(async () =>
      new Response(
        JSON.stringify({
          prediction: {
            prediction_id: 'pred-01',
            model_id: 'mdl-01',
            dataset_id: 'ds-01',
            target_variable: 'y',
            epistemic_status: 'associational_only',
            causal_interpretation_allowed: false,
            point_estimate: 12.5,
            predicted_probabilities: null,
            calibration_status: 'unverified',
            warnings: ['Associational prediction only.'],
            created_at: '2026-12-18T12:00:00Z',
          },
          model_version: 'v1',
          algorithm: 'linear_regression',
          task_type: 'regression',
          probabilities_calibrated: false,
          uncertainty_notice: 'Associational prediction only.',
        }),
        { status: 200, headers: { 'Content-Type': 'application/json' } }
      )
    );
    vi.stubGlobal('fetch', fetchMock);

    const client = new CIFApiClient('http://127.0.0.1:8000');
    const res = await client.predictSingle('mdl-01', { x1: 2.5 });
    expect(res.prediction.epistemic_status).toBe('associational_only');
    expect(res.prediction.causal_interpretation_allowed).toBe(false);
    expect(res.probabilities_calibrated).toBe(false);
    expect(fetchMock).toHaveBeenCalledWith(
      'http://127.0.0.1:8000/api/v1/predictive/models/mdl-01/predict',
      expect.objectContaining({ method: 'POST' })
    );
  });

  it('calls /api/v1/causal-discovery/compare and preserves non-proof scientific notice', async () => {
    const fetchMock = vi.fn(async () =>
      new Response(
        JSON.stringify({
          result_ids: ['cd-1', 'cd-2'],
          algorithms_compared: { 'cd-1': 'pc', 'cd-2': 'ges' },
          shared_variables: ['x', 'y'],
          shared_skeleton_edges: ['x -- y'],
          shared_directed_edges: [],
          unique_edges_by_result: { 'cd-1': [], 'cd-2': [] },
          orientation_disagreements: [
            { pair: 'x -- y', orientations_by_result: { 'cd-1': 'x -> y', 'cd-2': 'x -- y' } },
          ],
          skeleton_jaccard_similarity: 1.0,
          directed_jaccard_similarity: 0.0,
          interpretation_note:
            'Agreement reflects structural consistency under shared assumptions, not proof of causal truth.',
        }),
        { status: 200, headers: { 'Content-Type': 'application/json' } }
      )
    );
    vi.stubGlobal('fetch', fetchMock);

    const client = new CIFApiClient('http://127.0.0.1:8000');
    const report = await client.compareDiscoveryResults(['cd-1', 'cd-2']);
    expect(report.skeleton_jaccard_similarity).toBe(1.0);
    expect(report.interpretation_note).toContain('not proof of causal truth');
    expect(fetchMock).toHaveBeenCalledWith(
      'http://127.0.0.1:8000/api/v1/causal-discovery/compare',
      expect.objectContaining({ method: 'POST' })
    );
  });

  it('calls /api/v1/causal-estimation/compare and preserves non-proof sensitivity notice', async () => {
    const fetchMock = vi.fn(async () =>
      new Response(
        JSON.stringify({
          estimation_ids: ['cest-1', 'cest-2'],
          same_identification_context: true,
          treatment: 'treatment',
          outcome: 'outcome',
          items: [],
          ate_min: 1.92,
          ate_max: 2.04,
          ate_spread: 0.12,
          all_ate_cis_overlap: true,
          sign_consistent: true,
          interpretation_note:
            'Consistent estimates across estimators do NOT prove causal identification or rule out unmeasured confounding.',
        }),
        { status: 200, headers: { 'Content-Type': 'application/json' } }
      )
    );
    vi.stubGlobal('fetch', fetchMock);

    const client = new CIFApiClient('http://127.0.0.1:8000');
    const report = await client.compareEstimationResults(['cest-1', 'cest-2']);
    expect(report.ate_spread).toBe(0.12);
    expect(report.interpretation_note).toContain('do NOT prove causal identification');
    expect(fetchMock).toHaveBeenCalledWith(
      'http://127.0.0.1:8000/api/v1/causal-estimation/compare',
      expect.objectContaining({ method: 'POST' })
    );
  });

  it('calls /api/v1/counterfactual/interventions/compare and preserves non-experimental notice', async () => {
    const fetchMock = vi.fn(async () =>
      new Response(
        JSON.stringify({
          run_ids: ['cint-1', 'cint-2'],
          same_scm_and_outcome: true,
          target_outcome: 'Y',
          items: [],
          best_scenario_run_id: 'cint-2',
          outcome_range: [4.5, 7.0],
          interpretation_note:
            'Scenario comparison reflects model-implied differences and does NOT constitute an experimentally validated policy ranking.',
        }),
        { status: 200, headers: { 'Content-Type': 'application/json' } }
      )
    );
    vi.stubGlobal('fetch', fetchMock);

    const client = new CIFApiClient('http://127.0.0.1:8000');
    const report = await client.compareInterventions(['cint-1', 'cint-2']);
    expect(report.best_scenario_run_id).toBe('cint-2');
    expect(report.interpretation_note).toContain('does NOT constitute an experimentally validated');
    expect(fetchMock).toHaveBeenCalledWith(
      'http://127.0.0.1:8000/api/v1/counterfactual/interventions/compare',
      expect.objectContaining({ method: 'POST' })
    );
  });

  it('calls /api/v1/explainability/predictive/compare and preserves non-causal notice', async () => {
    const fetchMock = vi.fn(async () =>
      new Response(
        JSON.stringify({
          explanation_ids: ['exp-1', 'exp-2'],
          same_model_id: true,
          model_id: 'mdl-1',
          methods_compared: { 'exp-1': 'shap_linear_exact', 'exp-2': 'permutation_importance' },
          shared_features: ['x1', 'x2'],
          top3_overlap_jaccard: 1.0,
          spearman_rank_correlation: 1.0,
          feature_ranks_by_explanation: {},
          interpretation_note:
            'Agreement across predictive attribution methods reflects consistency of associational reliance and does NOT prove causal validity.',
        }),
        { status: 200, headers: { 'Content-Type': 'application/json' } }
      )
    );
    vi.stubGlobal('fetch', fetchMock);

    const client = new CIFApiClient('http://127.0.0.1:8000');
    const report = await client.comparePredictiveExplanations(['exp-1', 'exp-2']);
    expect(report.top3_overlap_jaccard).toBe(1.0);
    expect(report.interpretation_note).toContain('does NOT prove causal validity');
    expect(fetchMock).toHaveBeenCalledWith(
      'http://127.0.0.1:8000/api/v1/explainability/predictive/compare',
      expect.objectContaining({ method: 'POST' })
    );
  });

  it('calls /api/v1/reliability/evaluate and preserves separated uncertainty decomposition', async () => {
    const fetchMock = vi.fn(async () =>
      new Response(
        JSON.stringify({
          reliability_id: 'rel-1',
          evaluation_type: 'integrated_reliability',
          overall_status: 'unreliable',
          uncertainty_decomposition: {
            components: [],
            no_arbitrary_aggregation_notice:
              'Statistical, model, data, identification, structural, methodological, and distribution-shift uncertainties are reported separately.',
          },
        }),
        { status: 201, headers: { 'Content-Type': 'application/json' } }
      )
    );
    vi.stubGlobal('fetch', fetchMock);

    const client = new CIFApiClient('http://127.0.0.1:8000');
    const res = await client.evaluateIntegratedReliability({ model_id: 'mdl-1', identification_id: 'cid-1' });
    expect(res.overall_status).toBe('unreliable');
    expect(fetchMock).toHaveBeenCalledWith(
      'http://127.0.0.1:8000/api/v1/reliability/evaluate',
      expect.objectContaining({ method: 'POST' })
    );
  });

  it('calls /api/v1/evidence/evaluate and preserves rule-based evidence status without arbitrary scores', async () => {
    const fetchMock = vi.fn(async () =>
      new Response(
        JSON.stringify({
          evidence_id: 'ev-1',
          evaluation_type: 'integrated_evidence_assessment',
          overall_status: 'contradictory_evidence',
          assessment_rule: 'Explicit worst-case precedence rule (zero unexplained numerical robustness score).',
          findings: [],
        }),
        { status: 201, headers: { 'Content-Type': 'application/json' } }
      )
    );
    vi.stubGlobal('fetch', fetchMock);

    const client = new CIFApiClient('http://127.0.0.1:8000');
    const res = await client.evaluateIntegratedEvidence({
      estimation_id: 'cest-1',
      reliability_id: 'rel-1',
    });
    expect(res.overall_status).toBe('contradictory_evidence');
    expect(fetchMock).toHaveBeenCalledWith(
      'http://127.0.0.1:8000/api/v1/evidence/evaluate',
      expect.objectContaining({ method: 'POST' })
    );
  });

  it('surfaces HTTP 422 RECOMMENDATION_BLOCKED_BY_ABSTENTION when Stage 13 blocks Stage 14', async () => {
    const fetchMock = vi.fn(async () =>
      new Response(
        JSON.stringify({
          error_code: 'RECOMMENDATION_BLOCKED_BY_ABSTENTION',
          message: 'Stage 13 abstained due to critical reliability failure.',
          request_id: 'req-422-abs',
        }),
        { status: 422, headers: { 'Content-Type': 'application/json' } }
      )
    );
    vi.stubGlobal('fetch', fetchMock);

    const client = new CIFApiClient('http://127.0.0.1:8000');
    await expect(
      client.generateRecommendation({ decision_id: 'dec-1', abstention_id: 'abs-1' })
    ).rejects.toThrow(CIFApiError);
  });

  it('wraps network failures as NETWORK_ERROR CIFApiError and formats details.errors / Pydantic details cleanly', async () => {
    vi.stubGlobal(
      'fetch',
      vi.fn(async () => {
        throw new TypeError('Failed to fetch');
      })
    );

    const client = new CIFApiClient('http://127.0.0.1:8000');
    try {
      await client.getHealth();
      expect.unreachable('Expected getHealth to throw CIFApiError');
    } catch (err) {
      expect(err).toBeInstanceOf(CIFApiError);
      const apiErr = err as CIFApiError;
      expect(apiErr.errorCode).toBe('NETWORK_ERROR');
      expect(apiErr.status).toBe(0);
      expect(formatApiError(err, 'Fallback')).toContain('Failed to fetch');
    }

    // Non-JSON 502 error from proxy does not throw raw SyntaxError
    vi.stubGlobal(
      'fetch',
      vi.fn(async () => new Response('Bad Gateway', { status: 502, headers: { 'Content-Type': 'text/plain' } }))
    );
    try {
      await client.getHealth();
      expect.unreachable('Expected 502 to throw CIFApiError');
    } catch (err) {
      expect(err).toBeInstanceOf(CIFApiError);
      expect(formatApiError(err, 'Fallback')).toContain('Bad Gateway');
    }

    // formatApiError extracts both details.errors and Pydantic validation error arrays
    const valErr = new CIFApiError(
      400,
      {
        error_code: 'CAUSAL_IDENTIFICATION_VALIDATION_ERROR',
        message: 'Causal identification query failed validation.',
        details: { valid: false, errors: ['Temporal contradiction detected.'] },
      },
      'Fallback'
    );
    expect(formatApiError(valErr, 'Fallback')).toContain('Temporal contradiction detected.');

    const pydanticErr = new CIFApiError(
      422,
      {
        error_code: 'VALIDATION_ERROR',
        message: 'Request payload failed CIF data contract validation.',
        details: [{ loc: ['body', 'alpha'], msg: 'Input should be less than 0.5' }],
      },
      'Fallback'
    );
    expect(formatApiError(pydanticErr, 'Fallback')).toContain('alpha: Input should be less than 0.5');

    // Nested FastAPI HTTPException detail objects (e.g., 503 email delivery errors) are extracted cleanly
    vi.stubGlobal(
      'fetch',
      vi.fn(async () =>
        new Response(
          JSON.stringify({
            detail: {
              error_code: 'EMAIL_PROVIDER_NOT_CONFIGURED',
              message:
                'Verification email delivery is not configured on this CIF server. Please contact the administrator.',
            },
          }),
          { status: 503, headers: { 'Content-Type': 'application/json' } }
        )
      )
    );
    try {
      await client.register({
        full_name: 'Test User',
        email: 'user@example.org',
        date_of_birth: '1992-01-01',
        password: 'StrongPassword2026!',
        confirm_password: 'StrongPassword2026!',
      });
      expect.unreachable('Expected 503 email config error to throw CIFApiError');
    } catch (err) {
      expect(err).toBeInstanceOf(CIFApiError);
      const apiErr = err as CIFApiError;
      expect(apiErr.status).toBe(503);
      expect(apiErr.errorCode).toBe('EMAIL_PROVIDER_NOT_CONFIGURED');
      expect(apiErr.message).toContain('Verification email delivery is not configured');
      expect(formatApiError(err, 'Fallback')).toContain('EMAIL_PROVIDER_NOT_CONFIGURED');
    }
  });

  it('resolves same-origin relative API base in production browser sessions when VITE_API_BASE_URL is unset', () => {
    expect(
      resolveApiBaseUrl({
        configuredBase: undefined,
        mode: 'production',
        hasWindow: true,
        protocol: 'https:',
        userAgent: 'Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7)',
      })
    ).toBe('');

    expect(
      resolveApiBaseUrl({
        configuredBase: 'https://api.cif.example.org/',
        mode: 'production',
        hasWindow: true,
        protocol: 'https:',
        userAgent: 'Mozilla/5.0',
      })
    ).toBe('https://api.cif.example.org');

    expect(
      resolveApiBaseUrl({
        configuredBase: undefined,
        mode: 'test',
        hasWindow: true,
        protocol: 'http:',
        userAgent: 'Mozilla/5.0 jsdom/25.0.0',
      })
    ).toBe('http://127.0.0.1:8000');
  });
});
