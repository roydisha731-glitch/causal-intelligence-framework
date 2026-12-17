import { render, screen, waitFor } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { afterEach, describe, expect, it, vi } from 'vitest';
import { DatasetsPage } from '../pages/DatasetsPage';

describe('DatasetsPage form layout and contract submission', () => {
  afterEach(() => {
    vi.unstubAllGlobals();
  });

  it('renders Treatment, Outcome, and Confounder feature inputs with accessible labels and validates contracts', async () => {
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

    const nameInput = screen.getByLabelText('Dataset Name');
    const treatmentInput = screen.getByLabelText('Treatment Feature');
    const outcomeInput = screen.getByLabelText('Outcome Feature');
    const confounderInput = screen.getByLabelText('Confounder Feature');

    expect(treatmentInput).toBeVisible();
    expect(outcomeInput).toBeVisible();
    expect(confounderInput).toBeVisible();
    expect(treatmentInput).toHaveValue('intervention_flag');
    expect(outcomeInput).toHaveValue('primary_outcome');
    expect(confounderInput).toHaveValue('baseline_covariate');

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
