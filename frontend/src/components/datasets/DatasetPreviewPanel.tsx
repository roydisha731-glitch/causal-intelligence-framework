import { ChevronLeft, ChevronRight, Table2 } from 'lucide-react';
import type { DatasetPreviewResponse, PreprocessingResult } from '../../types/cif';

interface DatasetPreviewPanelProps {
  preview: DatasetPreviewResponse | null;
  loading: boolean;
  error: string | null;
  selectedVersion: string;
  processedVersions: PreprocessingResult[];
  onVersionChange: (version: string) => void;
  onPageChange: (nextOffset: number) => void;
}

export function DatasetPreviewPanel({
  preview,
  loading,
  error,
  selectedVersion,
  processedVersions,
  onVersionChange,
  onPageChange,
}: DatasetPreviewPanelProps) {
  if (loading) {
    return (
      <div className="cif-card">
        <p style={{ color: 'var(--text-secondary)', margin: 0 }}>Loading dataset preview...</p>
      </div>
    );
  }

  if (error) {
    return (
      <div className="cif-banner cif-banner-warning">
        <span>{error}</span>
      </div>
    );
  }

  if (!preview) {
    return (
      <div className="cif-card">
        <p style={{ color: 'var(--text-muted)', margin: 0 }}>
          Upload or select a tabular dataset to preview its rows.
        </p>
      </div>
    );
  }

  const startRow = preview.total_rows === 0 ? 0 : preview.offset + 1;
  const endRow = Math.min(preview.offset + preview.rows.length, preview.total_rows);
  const canPrev = preview.offset > 0;
  const canNext = preview.offset + preview.limit < preview.total_rows;

  return (
    <div className="cif-card">
      <div
        style={{
          display: 'flex',
          justifyContent: 'space-between',
          alignItems: 'center',
          flexWrap: 'wrap',
          gap: '0.75rem',
          marginBottom: '1rem',
        }}
      >
        <div>
          <h3 style={{ margin: 0, display: 'flex', alignItems: 'center', gap: '0.5rem' }}>
            <Table2 size={18} color="var(--brand-burgundy)" /> Dataset Preview Table
          </h3>
          <div className="cif-mono" style={{ color: 'var(--text-muted)', fontSize: '0.78rem', marginTop: '0.25rem' }}>
            Showing rows {startRow}–{endRow} of {preview.total_rows} ({preview.total_columns} columns)
          </div>
        </div>

        <div style={{ display: 'flex', alignItems: 'center', gap: '0.65rem', flexWrap: 'wrap' }}>
          <span
            className={`cif-badge ${
              preview.record_state === 'observed_raw' ? 'cif-badge-emerald' : 'cif-badge-blue'
            }`}
          >
            {preview.record_state === 'observed_raw'
              ? 'Observed Raw Data'
              : 'Transformed Processed Data'}
          </span>

          <select
            aria-label="Preview dataset version"
            className="cif-select cif-mono"
            style={{ width: 'auto', minWidth: '210px' }}
            value={selectedVersion}
            onChange={(e) => onVersionChange(e.target.value)}
          >
            <option value="raw">raw (Observed Original)</option>
            {processedVersions.map((proc) => (
              <option key={proc.processed_dataset_id} value={proc.processed_dataset_id}>
                {proc.processed_dataset_id} (Transformed)
              </option>
            ))}
          </select>
        </div>
      </div>

      <div className="cif-table-wrap">
        <table className="cif-table">
          <thead>
            <tr>
              <th>#</th>
              {preview.columns.map((col) => {
                const role = preview.column_roles[col];
                return (
                  <th key={col}>
                    <div style={{ display: 'flex', flexDirection: 'column', gap: '0.25rem' }}>
                      <span className="cif-mono" style={{ color: 'var(--text-primary)', textTransform: 'none' }}>
                        {col}
                      </span>
                      {role && role !== 'unassigned' && (
                        <span className="cif-field-role" style={{ width: 'fit-content' }}>
                          {role}
                        </span>
                      )}
                    </div>
                  </th>
                );
              })}
            </tr>
          </thead>
          <tbody>
            {preview.rows.map((row, idx) => (
              <tr key={`${preview.offset}-${idx}`}>
                <td className="cif-mono" style={{ color: 'var(--text-muted)' }}>
                  {preview.offset + idx + 1}
                </td>
                {preview.columns.map((col) => {
                  const val = row[col];
                  return (
                    <td key={col} className="cif-mono">
                      {val === null || val === undefined ? (
                        <span className="cif-null-pill">null</span>
                      ) : (
                        String(val)
                      )}
                    </td>
                  );
                })}
              </tr>
            ))}
          </tbody>
        </table>
      </div>

      <div
        style={{
          display: 'flex',
          justifyContent: 'space-between',
          alignItems: 'center',
          marginTop: '0.9rem',
          flexWrap: 'wrap',
          gap: '0.5rem',
        }}
      >
        <span style={{ fontSize: '0.8rem', color: 'var(--text-muted)' }}>
          Missing values are rendered explicitly as <span className="cif-null-pill">null</span> — never silently filled.
        </span>
        <div style={{ display: 'flex', gap: '0.5rem' }}>
          <button
            type="button"
            className="cif-btn cif-btn-secondary"
            disabled={!canPrev}
            onClick={() => onPageChange(Math.max(0, preview.offset - preview.limit))}
          >
            <ChevronLeft size={15} /> Previous
          </button>
          <button
            type="button"
            className="cif-btn cif-btn-secondary"
            disabled={!canNext}
            onClick={() => onPageChange(preview.offset + preview.limit)}
          >
            Next <ChevronRight size={15} />
          </button>
        </div>
      </div>
    </div>
  );
}
