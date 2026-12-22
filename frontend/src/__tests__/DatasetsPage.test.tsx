import { render, screen, waitFor } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { afterEach, describe, expect, it, vi } from 'vitest';
import { DatasetsPage } from '../pages/DatasetsPage';
import type { DatasetMetadata } from '../types/cif';

const uploadedDatasetMeta: DatasetMetadata = {
  dataset_id: 'ds-phase2-01',
  name: 'Clinical Cohort CSV',
  version: '1.0.0',
  description: 'Observed raw CSV dataset.',
  domain: {
    domain_type: 'healthcare',
    adapter_id: 'cif.domain_adapters.healthcare',
    decision_stakes: 'critical',
  },
  source_uri: 'data/raw/ds-phase2-01_cohort.csv',
  record_count: 2,
  features: [
    { name: 'treatment_flag', data_type: 'binary', role: 'treatment', missing_rate: 0 },
    { name: 'outcome_score', data_type: 'continuous', role: 'outcome', missing_rate: 0 },
    { name: 'baseline_bmi', data_type: 'continuous', role: 'confounder', missing_rate: 0.5 },
  ],
  missing_data_policy: 'flag_and_preserve',
  provenance: { source_id: 'upload:cohort.csv' },
};

describe('DatasetsPage Phase 2 upload, preview, quality, preprocessing, and Phase 1 schema validator', () => {
  afterEach(() => {
    vi.unstubAllGlobals();
  });

  it('uploads a CSV file, displays preview nulls, quality metrics, and preprocessing audit trail', async () => {
    const fetchMock = vi.fn(async (input: RequestInfo | URL) => {
      const url = String(input);
      const json = (body: unknown, status = 200) =>
        new Response(JSON.stringify(body), {
          status,
          headers: { 'Content-Type': 'application/json' },
        });

      if (url.endsWith('/api/v1/datasets/upload')) {
        return json(
          {
            dataset_id: 'ds-phase2-01',
            metadata: uploadedDatasetMeta,
            file_format: 'csv',
            original_filename: 'cohort.csv',
            file_size_bytes: 128,
            sha256_checksum: 'a'.repeat(64),
            raw_storage_path: 'data/raw/ds-phase2-01_cohort.csv',
            record_state: 'observed_raw',
            domain_issues: [],
            provenance: { source_id: 'upload:cohort.csv' },
          },
          201
        );
      }

      if (url.includes('/preview')) {
        return json({
          dataset_id: 'ds-phase2-01',
          version_id: 'raw',
          record_state: 'observed_raw',
          total_rows: 2,
          total_columns: 3,
          offset: 0,
          limit: 25,
          columns: ['treatment_flag', 'outcome_score', 'baseline_bmi'],
          column_roles: {
            treatment_flag: 'treatment',
            outcome_score: 'outcome',
            baseline_bmi: 'confounder',
          },
          rows: [
            { treatment_flag: 1, outcome_score: 82.5, baseline_bmi: 24.1 },
            { treatment_flag: 0, outcome_score: 70.0, baseline_bmi: null },
          ],
        });
      }

      if (url.includes('/quality')) {
        return json({
          dataset_id: 'ds-phase2-01',
          version_id: 'raw',
          record_state: 'observed_raw',
          row_count: 2,
          column_count: 3,
          total_missing_cells: 1,
          overall_missing_rate: 0.166667,
          duplicate_row_count: 0,
          duplicate_row_rate: 0,
          constant_columns: [],
          invalid_type_columns: {},
          feature_profiles: [
            {
              name: 'baseline_bmi',
              detected_data_type: 'continuous',
              role: 'confounder',
              non_null_count: 1,
              missing_count: 1,
              missing_rate: 0.5,
              unique_count: 1,
              is_constant: true,
              invalid_type_count: 0,
              invalid_examples: [],
              numeric_stats: {
                count: 1,
                missing_count: 1,
                missing_rate: 0.5,
                mean: 24.1,
                std: 0,
                min: 24.1,
                q25: 24.1,
                median: 24.1,
                q75: 24.1,
                max: 24.1,
                zero_count: 0,
                negative_count: 0,
              },
              categorical_stats: null,
              warnings: ['Contains 1 missing value(s)'],
            },
          ],
          quality_warnings: ['Dataset contains 1 missing cell(s).'],
          raw_data_modified: false,
          generated_at: '2026-12-18T12:00:00Z',
        });
      }

      if (url.includes('/preprocessing/config')) {
        return json({
          dataset_id: 'ds-phase2-01',
          config: {
            duplicates: { strategy: 'keep_all', subset: null },
            feature_selection: {
              include_columns: null,
              exclude_columns: [],
              drop_constant_columns: false,
              preserve_causal_roles: true,
            },
            missing_values: {
              strategy: 'flag_and_preserve',
              columns: null,
              fill_value: null,
              add_missing_indicators: true,
            },
            scaling: { strategy: 'none', columns: null },
            encoding: { strategy: 'none', columns: null, drop_first: false },
            notes: '',
          },
          config_hash: 'b'.repeat(64),
          updated_at: '2026-12-18T12:00:00Z',
        });
      }

      if (url.endsWith('/processed')) {
        return json([]);
      }

      return json({}, 404);
    });
    vi.stubGlobal('fetch', fetchMock);

    const onDatasetRegistered = vi.fn(async () => undefined);
    const user = userEvent.setup();

    const { rerender } = render(
      <DatasetsPage
        datasets={[]}
        selectedDomain="healthcare"
        onDatasetRegistered={onDatasetRegistered}
      />
    );

    // Optional Causal Role Declarations section is intentionally omitted from Upload & Registry
    expect(screen.queryByText(/Optional Causal Role Declarations/i)).not.toBeInTheDocument();
    expect(screen.queryByLabelText(/Treatment Column/i)).not.toBeInTheDocument();
    expect(screen.queryByLabelText(/Outcome Column/i)).not.toBeInTheDocument();
    expect(screen.queryByLabelText(/Confounder Columns/i)).not.toBeInTheDocument();

    const fileInput = screen.getByLabelText(/Dataset File/i);
    const csvFile = new File(
      ['treatment_flag,outcome_score,baseline_bmi\n1,82.5,24.1\n0,70.0,\n'],
      'cohort.csv',
      { type: 'text/csv' }
    );
    await user.upload(fileInput, csvFile);
    await user.click(screen.getByRole('button', { name: /Upload & Register Dataset/i }));

    await waitFor(() => {
      expect(screen.getByText(/Dataset Uploaded & Registered \(CSV\)/i)).toBeInTheDocument();
    });
    expect(onDatasetRegistered).toHaveBeenCalledTimes(1);

    // Re-render with registered dataset and verify Preview & Quality tabs
    rerender(
      <DatasetsPage
        datasets={[uploadedDatasetMeta]}
        selectedDomain="healthcare"
        onDatasetRegistered={onDatasetRegistered}
      />
    );

    await user.click(screen.getByRole('tab', { name: /Dataset Preview/i }));
    await waitFor(() => {
      expect(screen.getByText('Observed Raw Data')).toBeInTheDocument();
      expect(screen.getByText('24.1')).toBeInTheDocument();
      expect(screen.getAllByText('null').length).toBeGreaterThan(0);
    });

    await user.click(screen.getByRole('tab', { name: /Quality & Feature Profiling/i }));
    await waitFor(() => {
      expect(screen.getByText('Raw Data Unmodified')).toBeInTheDocument();
      expect(screen.getByText('Numerical Distribution Statistics')).toBeInTheDocument();
    });
  });

  it('preserves Phase 1 Schema Contract Validator with visible Treatment, Outcome, and Confounder inputs', async () => {
    const fetchMock = vi.fn(async (_input: RequestInfo | URL, _init?: RequestInit) =>
      new Response(
        JSON.stringify({
          valid: true,
          registered: true,
          dataset_id: 'ds-schema-001',
          feature_count: 3,
          missing_data_policy: 'flag_and_preserve',
          domain_issues: [],
        }),
        { status: 200, headers: { 'Content-Type': 'application/json' } }
      )
    );
    vi.stubGlobal('fetch', fetchMock);

    const onDatasetRegistered = vi.fn(async () => undefined);
    const user = userEvent.setup();

    render(
      <DatasetsPage
        datasets={[]}
        selectedDomain="healthcare"
        onDatasetRegistered={onDatasetRegistered}
      />
    );

    await user.click(screen.getByRole('tab', { name: /Schema Contract Validator/i }));

    const nameInput = screen.getByLabelText('Dataset Name');
    const treatmentInput = screen.getByLabelText('Treatment Feature');
    const outcomeInput = screen.getByLabelText('Outcome Feature');
    const confounderInput = screen.getByLabelText('Confounder Feature');

    expect(treatmentInput).toBeVisible();
    expect(outcomeInput).toBeVisible();
    expect(confounderInput).toBeVisible();

    await user.type(nameInput, 'Clinical Intervention Cohort');
    await user.clear(confounderInput);
    await user.type(confounderInput, 'baseline_severity');
    await user.click(screen.getByRole('button', { name: 'Validate & Register Schema' }));

    await waitFor(() => {
      expect(screen.getByText('Schema Validated & Registered')).toBeInTheDocument();
    });

    expect(onDatasetRegistered).toHaveBeenCalledTimes(1);
    const requestInit = fetchMock.mock.calls[0]?.[1];
    const sentPayload = JSON.parse(String(requestInit?.body));
    expect(sentPayload.features.map((f: { name: string; role: string }) => [f.name, f.role])).toEqual([
      ['intervention_flag', 'treatment'],
      ['primary_outcome', 'outcome'],
      ['baseline_severity', 'confounder'],
    ]);
  });
});
