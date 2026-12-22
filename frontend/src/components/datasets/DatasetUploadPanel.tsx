import { useState } from 'react';
import { AlertTriangle, CheckCircle2, FileUp, Loader2 } from 'lucide-react';
import { cifApi, CIFApiError } from '../../services/api';
import type {
  DatasetUploadResponse,
  DomainType,
  MissingDataPolicy,
} from '../../types/cif';

interface DatasetUploadPanelProps {
  selectedDomain: DomainType;
  onUploadSuccess: (uploaded: DatasetUploadResponse) => Promise<void>;
}

export function DatasetUploadPanel({
  selectedDomain,
  onUploadSuccess,
}: DatasetUploadPanelProps) {
  const [file, setFile] = useState<File | null>(null);
  const [domain, setDomain] = useState<DomainType>(selectedDomain);
  const [datasetName, setDatasetName] = useState('');
  const [missingPolicy, setMissingPolicy] = useState<MissingDataPolicy>('flag_and_preserve');
  const [uploading, setUploading] = useState(false);
  const [uploadResult, setUploadResult] = useState<DatasetUploadResponse | null>(null);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);

  const handleUpload = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!file) {
      setErrorMsg('Please select a .csv, .xlsx, or .json dataset file first.');
      return;
    }

    setUploading(true);
    setErrorMsg(null);
    setUploadResult(null);

    try {
      const response = await cifApi.uploadDataset({
        file,
        domainType: domain,
        datasetName,
        missingDataPolicy: missingPolicy,
      });
      setUploadResult(response);
      await onUploadSuccess(response);
    } catch (err) {
      if (err instanceof CIFApiError) {
        setErrorMsg(`${err.errorCode}: ${err.message}`);
      } else {
        setErrorMsg('Failed to upload dataset to /api/v1/datasets/upload.');
      }
    } finally {
      setUploading(false);
    }
  };

  return (
    <div className="cif-card">
      <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', gap: '0.75rem', flexWrap: 'wrap' }}>
        <h3 style={{ margin: 0, display: 'flex', alignItems: 'center', gap: '0.5rem' }}>
          <FileUp size={18} color="var(--brand-burgundy)" /> Upload Dataset (CSV / Excel / JSON)
        </h3>
        <span className={`cif-badge ${uploading ? 'cif-badge-amber' : 'cif-badge-emerald'}`}>
          {uploading ? 'Ingesting & Profiling...' : 'Ready for Upload'}
        </span>
      </div>
      <p style={{ color: 'var(--text-secondary)', fontSize: '0.86rem', margin: '0.45rem 0 1rem', lineHeight: 1.5 }}>
        Raw uploads are validated for format and size, hashed with SHA-256, and stored immutably as{' '}
        <span className="cif-mono">observed_raw</span> data with zero silent value modifications.
      </p>

      <form className="cif-form" onSubmit={handleUpload}>
        <div className="cif-dropzone">
          <label htmlFor="upload-dataset-file" style={{ fontWeight: 600, fontSize: '0.86rem', color: 'var(--text-primary)' }}>
            Dataset File (.csv, .xlsx, .json — max 25 MB)
          </label>
          <input
            id="upload-dataset-file"
            type="file"
            accept=".csv,.xlsx,.json"
            className="cif-input"
            onChange={(e) => {
              const picked = e.target.files?.[0] ?? null;
              setFile(picked);
              if (picked && !datasetName) {
                setDatasetName(picked.name.replace(/\.[^.]+$/, ''));
              }
            }}
          />
          {file && (
            <div className="cif-mono" style={{ fontSize: '0.78rem', color: 'var(--blue-bright)' }}>
              Selected: {file.name} ({(file.size / 1024).toFixed(1)} KB)
            </div>
          )}
        </div>

        <div className="cif-form-row-2">
          <div className="cif-field">
            <label htmlFor="upload-ds-name">Dataset Name</label>
            <input
              id="upload-ds-name"
              className="cif-input"
              placeholder="e.g., Observational Clinical Cohort"
              value={datasetName}
              onChange={(e) => setDatasetName(e.target.value)}
            />
          </div>
          <div className="cif-field">
            <label htmlFor="upload-ds-domain">Domain Adapter</label>
            <select
              id="upload-ds-domain"
              className="cif-select"
              value={domain}
              onChange={(e) => setDomain(e.target.value as DomainType)}
            >
              <option value="healthcare">Healthcare</option>
              <option value="education">Education</option>
              <option value="finance">Finance</option>
              <option value="business">Business</option>
            </select>
          </div>
        </div>

        <div className="cif-field">
          <label htmlFor="upload-ds-policy">Declared Missing Data Policy</label>
          <select
            id="upload-ds-policy"
            className="cif-select cif-mono"
            value={missingPolicy}
            onChange={(e) => setMissingPolicy(e.target.value as MissingDataPolicy)}
          >
            <option value="flag_and_preserve">flag_and_preserve</option>
            <option value="fail_on_missing">fail_on_missing</option>
            <option value="complete_case_explicit">complete_case_explicit</option>
            <option value="explicit_model_based">explicit_model_based</option>
          </select>
        </div>

        <div className="cif-form-actions">
          <button type="submit" className="cif-btn" disabled={uploading || !file}>
            {uploading ? (
              <>
                <Loader2 size={15} /> Uploading &amp; Registering...
              </>
            ) : (
              <>
                <FileUp size={15} /> Upload &amp; Register Dataset
              </>
            )}
          </button>
        </div>
      </form>

      {errorMsg && (
        <div className="cif-banner cif-banner-error" style={{ marginTop: '1rem' }}>
          <AlertTriangle size={18} style={{ color: '#fb7185', flexShrink: 0 }} />
          <span>{errorMsg}</span>
        </div>
      )}

      {uploadResult && (
        <div
          className={`cif-banner ${uploadResult.domain_issues.length > 0 ? 'cif-banner-warning' : ''}`}
          style={{ marginTop: '1rem' }}
        >
          <CheckCircle2
            size={18}
            style={{
              color: uploadResult.domain_issues.length > 0 ? '#fbbf24' : '#34d399',
              flexShrink: 0,
            }}
          />
          <div>
            <strong>Dataset Uploaded &amp; Registered ({uploadResult.file_format.toUpperCase()})</strong>
            <div className="cif-mono" style={{ fontSize: '0.78rem', marginTop: '0.25rem' }}>
              id={uploadResult.dataset_id} | rows={uploadResult.metadata.record_count} | cols=
              {uploadResult.metadata.features.length} | sha256=
              {uploadResult.sha256_checksum.slice(0, 12)}...
            </div>
            {uploadResult.domain_issues.length > 0 && (
              <ul className="cif-list">
                {uploadResult.domain_issues.map((issue) => (
                  <li key={issue}>{issue}</li>
                ))}
              </ul>
            )}
          </div>
        </div>
      )}
    </div>
  );
}
