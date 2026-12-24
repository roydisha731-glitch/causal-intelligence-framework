import { useCallback, useEffect, useState } from 'react';
import {
  AlertTriangle,
  BarChart3,
  CheckCircle2,
  CopyPlus,
  Database,
  FileCheck2,
  FileUp,
  SlidersHorizontal,
  Sparkles,
  Table2,
  Trash2,
} from 'lucide-react';
import { DataQualityPanel } from '../components/datasets/DataQualityPanel';
import { DatasetIntelligenceProfilePanel } from '../components/datasets/DatasetIntelligenceProfilePanel';
import { DatasetPreviewPanel } from '../components/datasets/DatasetPreviewPanel';
import { DatasetUploadPanel } from '../components/datasets/DatasetUploadPanel';
import { PreprocessingPanel } from '../components/datasets/PreprocessingPanel';
import type { NavPageId } from './DashboardPage';
import { cifApi, CIFApiError } from '../services/api';
import type {
  DataQualityReport,
  DatasetMetadata,
  DatasetPreviewResponse,
  DatasetUploadResponse,
  DatasetValidationResponse,
  DomainType,
  MissingDataPolicy,
  PreprocessingResult,
  RoleCapabilities,
} from '../types/cif';

interface DatasetsPageProps {
  datasets: DatasetMetadata[];
  selectedDomain: DomainType;
  capabilities?: RoleCapabilities;
  onDatasetRegistered: () => Promise<void>;
  onNavigateWorkspace?: (pageId: NavPageId) => void;
}

type DatasetTab = 'upload' | 'intelligence' | 'preview' | 'quality' | 'preprocessing' | 'schema';

export function DatasetsPage({
  datasets,
  selectedDomain,
  capabilities,
  onDatasetRegistered,
  onNavigateWorkspace,
}: DatasetsPageProps) {
  const canUpload = capabilities ? capabilities.can_upload_datasets : true;
  const canManageConfigs = capabilities ? capabilities.can_manage_configs : true;
  const canDeleteOwn = Boolean(capabilities?.can_delete_own_artifacts);
  const canCloneSamples = Boolean(capabilities?.can_clone_public_samples);
  const [activeTab, setActiveTab] = useState<DatasetTab>('upload');
  const [publicSamples, setPublicSamples] = useState<Array<Record<string, unknown>>>([]);
  const [workspaceActionBusy, setWorkspaceActionBusy] = useState<string | null>(null);
  const [workspaceActionMsg, setWorkspaceActionMsg] = useState<string | null>(null);
  const [workspaceActionErr, setWorkspaceActionErr] = useState<string | null>(null);
  const [selectedDatasetId, setSelectedDatasetId] = useState<string | null>(
    datasets[0]?.dataset_id ?? null
  );

  // Preview, quality, and processed state for the active dataset
  const [previewVersion, setPreviewVersion] = useState<string>('raw');
  const [previewOffset, setPreviewOffset] = useState<number>(0);
  const [preview, setPreview] = useState<DatasetPreviewResponse | null>(null);
  const [previewLoading, setPreviewLoading] = useState(false);
  const [previewError, setPreviewError] = useState<string | null>(null);

  const [qualityReport, setQualityReport] = useState<DataQualityReport | null>(null);
  const [qualityLoading, setQualityLoading] = useState(false);
  const [qualityError, setQualityError] = useState<string | null>(null);

  const [processedVersions, setProcessedVersions] = useState<PreprocessingResult[]>([]);

  // Phase 1 Schema Contract Validator state (preserved intact)
  const [datasetId, setDatasetId] = useState('ds-schema-001');
  const [name, setName] = useState('');
  const [sourceUri, setSourceUri] = useState('data/raw/dataset_manifest.parquet');
  const [domain, setDomain] = useState<DomainType>(selectedDomain);
  const [missingPolicy, setMissingPolicy] = useState<MissingDataPolicy>('flag_and_preserve');
  const [treatmentCol, setTreatmentCol] = useState('intervention_flag');
  const [outcomeCol, setOutcomeCol] = useState('primary_outcome');
  const [confounderCol, setConfounderCol] = useState('baseline_covariate');
  const [submitting, setSubmitting] = useState(false);
  const [result, setResult] = useState<DatasetValidationResponse | null>(null);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);

  const activeDataset =
    datasets.find((d) => d.dataset_id === selectedDatasetId) ?? datasets[0] ?? null;

  useEffect(() => {
    if (!selectedDatasetId && datasets.length > 0) {
      setSelectedDatasetId(datasets[0].dataset_id);
    }
  }, [datasets, selectedDatasetId]);

  useEffect(() => {
    if (!canCloneSamples) return;
    let active = true;
    cifApi
      .getPublicShowcase()
      .then((res) => {
        if (!active) return;
        const clonable = (res.published_datasets || []).filter(
          (ds) => Boolean(ds.allow_raw_preview) && typeof ds.dataset_id === 'string'
        );
        setPublicSamples(clonable);
      })
      .catch(() => {
        if (active) setPublicSamples([]);
      });
    return () => {
      active = false;
    };
  }, [canCloneSamples]);

  const handleCloneSample = async (sampleId: string) => {
    setWorkspaceActionBusy(`clone:${sampleId}`);
    setWorkspaceActionErr(null);
    setWorkspaceActionMsg(null);
    try {
      const cloned = await cifApi.clonePublicSample(sampleId);
      setWorkspaceActionMsg(`Cloned sample dataset into your private workspace as ${cloned.dataset_id}.`);
      await onDatasetRegistered();
      setSelectedDatasetId(cloned.dataset_id);
    } catch (err) {
      setWorkspaceActionErr(
        err instanceof CIFApiError ? err.message : 'Unable to clone public sample dataset.'
      );
    } finally {
      setWorkspaceActionBusy(null);
    }
  };

  const handleDeleteOwnDataset = async (dsId: string) => {
    setWorkspaceActionBusy(`del:${dsId}`);
    setWorkspaceActionErr(null);
    setWorkspaceActionMsg(null);
    try {
      await cifApi.deleteUserDataset(dsId);
      setWorkspaceActionMsg(`Deleted dataset '${dsId}' and reclaimed workspace storage.`);
      if (selectedDatasetId === dsId) {
        setSelectedDatasetId(null);
      }
      await onDatasetRegistered();
    } catch (err) {
      setWorkspaceActionErr(
        err instanceof CIFApiError ? err.message : 'Unable to delete dataset.'
      );
    } finally {
      setWorkspaceActionBusy(null);
    }
  };

  const loadPreview = useCallback(
    async (dsId: string, version: string, offset: number) => {
      setPreviewLoading(true);
      setPreviewError(null);
      try {
        const res = await cifApi.getDatasetPreview(dsId, { version, offset, limit: 25 });
        setPreview(res);
      } catch (err) {
        setPreview(null);
        setPreviewError(
          err instanceof CIFApiError
            ? `${err.errorCode}: ${err.message}`
            : 'Tabular preview is available for uploaded CSV, Excel, or JSON datasets.'
        );
      } finally {
        setPreviewLoading(false);
      }
    },
    []
  );

  const loadQuality = useCallback(async (dsId: string) => {
    setQualityLoading(true);
    setQualityError(null);
    try {
      const report = await cifApi.getDatasetQuality(dsId, 'raw');
      setQualityReport(report);
    } catch (err) {
      setQualityReport(null);
      setQualityError(
        err instanceof CIFApiError
          ? `${err.errorCode}: ${err.message}`
          : 'Data quality audit requires an uploaded tabular dataset.'
      );
    } finally {
      setQualityLoading(false);
    }
  }, []);

  const loadProcessed = useCallback(async (dsId: string) => {
    try {
      const list = await cifApi.getProcessedVersions(dsId);
      setProcessedVersions(list);
    } catch {
      setProcessedVersions([]);
    }
  }, []);

  useEffect(() => {
    const dsId = activeDataset?.dataset_id;
    if (!dsId) return;
    if (activeTab === 'preview') {
      void loadPreview(dsId, previewVersion, previewOffset);
      void loadProcessed(dsId);
    } else if (activeTab === 'quality') {
      void loadQuality(dsId);
    } else if (activeTab === 'preprocessing') {
      void loadProcessed(dsId);
    }
  }, [
    activeDataset?.dataset_id,
    activeTab,
    previewVersion,
    previewOffset,
    loadPreview,
    loadQuality,
    loadProcessed,
  ]);

  const handleUploadSuccess = async (uploaded: DatasetUploadResponse) => {
    await onDatasetRegistered();
    setSelectedDatasetId(uploaded.dataset_id);
    setPreviewVersion('raw');
    setPreviewOffset(0);
    setProcessedVersions([]);
    await Promise.all([
      loadPreview(uploaded.dataset_id, 'raw', 0),
      loadQuality(uploaded.dataset_id),
    ]);
  };

  const handleSelectDataset = (dsId: string, nextTab?: DatasetTab) => {
    setSelectedDatasetId(dsId);
    setPreviewVersion('raw');
    setPreviewOffset(0);
    if (nextTab) {
      setActiveTab(nextTab);
    }
  };

  const handlePreprocessComplete = async (res: PreprocessingResult) => {
    if (activeDataset) {
      await loadProcessed(activeDataset.dataset_id);
    }
    setPreviewVersion(res.processed_dataset_id);
    setPreviewOffset(0);
  };

  const handleSchemaValidateSubmit = async (e: React.FormEvent, register: boolean) => {
    e.preventDefault();
    setSubmitting(true);
    setErrorMsg(null);
    setResult(null);

    const payload: DatasetMetadata = {
      dataset_id: datasetId.trim(),
      name: name.trim() || `${domain} dataset schema declaration`,
      version: '1.0.0',
      description: 'Metadata contract declaration (no fabricated data rows).',
      domain: {
        domain_type: domain,
        adapter_id: `cif.domain_adapters.${domain}`,
        decision_stakes: domain === 'healthcare' ? 'critical' : 'high',
      },
      source_uri: sourceUri.trim(),
      features: [
        {
          name: treatmentCol.trim(),
          data_type: 'binary',
          role: 'treatment',
          missing_rate: 0.0,
        },
        {
          name: outcomeCol.trim(),
          data_type: 'continuous',
          role: 'outcome',
          missing_rate: 0.0,
        },
        {
          name: confounderCol.trim(),
          data_type: 'continuous',
          role: 'confounder',
          missing_rate: 0.0,
        },
      ],
      missing_data_policy: missingPolicy,
      provenance: {
        source_id: 'cif-research-workbench',
        audit_notes: ['Validated through DatasetMetadata contract form.'],
      },
    };

    try {
      const response = await cifApi.validateDataset(payload, register);
      setResult(response);
      if (response.registered) {
        await onDatasetRegistered();
      }
    } catch (err) {
      if (err instanceof CIFApiError) {
        setErrorMsg(`${err.errorCode}: ${err.message}`);
      } else {
        setErrorMsg('Unable to reach backend /api/v1/datasets/validate endpoint.');
      }
    } finally {
      setSubmitting(false);
    }
  };

  return (
    <>
      <div className="cif-page-header">
        <div>
          <div className="cif-workspace-eyebrow">
            Meridian 01 · Stage 01 · Data Intelligence &amp; Provenance
          </div>
          <h2>Data Intelligence</h2>
          <p>
            Ingest CSV, Excel, or JSON datasets with immutable raw provenance, audit data quality
            and feature distributions without silent mutations, and execute auditable preprocessing
            pipelines.
          </p>
        </div>
        <div style={{ display: 'flex', gap: '0.5rem', flexWrap: 'wrap', alignItems: 'center' }}>
          {activeDataset && (
            <span className="cif-badge cif-badge-burgundy">Active: {activeDataset.dataset_id}</span>
          )}
        </div>
      </div>

      <div className="cif-tabs" role="tablist" aria-label="Dataset Management Sections">
        <button
          type="button"
          role="tab"
          aria-selected={activeTab === 'upload'}
          className={`cif-tab-btn ${activeTab === 'upload' ? 'active' : ''}`}
          onClick={() => setActiveTab('upload')}
        >
          <FileUp size={15} /> Upload &amp; Registry ({datasets.length})
        </button>
        <button
          type="button"
          role="tab"
          aria-selected={activeTab === 'intelligence'}
          className={`cif-tab-btn ${activeTab === 'intelligence' ? 'active' : ''}`}
          onClick={() => setActiveTab('intelligence')}
        >
          <Sparkles size={15} /> Dataset Intelligence Profile
        </button>
        <button
          type="button"
          role="tab"
          aria-selected={activeTab === 'preview'}
          className={`cif-tab-btn ${activeTab === 'preview' ? 'active' : ''}`}
          onClick={() => setActiveTab('preview')}
        >
          <Table2 size={15} /> Dataset Preview
        </button>
        <button
          type="button"
          role="tab"
          aria-selected={activeTab === 'quality'}
          className={`cif-tab-btn ${activeTab === 'quality' ? 'active' : ''}`}
          onClick={() => setActiveTab('quality')}
        >
          <BarChart3 size={15} /> Quality &amp; Feature Profiling
        </button>
        <button
          type="button"
          role="tab"
          aria-selected={activeTab === 'preprocessing'}
          className={`cif-tab-btn ${activeTab === 'preprocessing' ? 'active' : ''}`}
          onClick={() => setActiveTab('preprocessing')}
        >
          <SlidersHorizontal size={15} /> Preprocessing Engine
        </button>
        <button
          type="button"
          role="tab"
          aria-selected={activeTab === 'schema'}
          className={`cif-tab-btn ${activeTab === 'schema' ? 'active' : ''}`}
          onClick={() => setActiveTab('schema')}
        >
          <FileCheck2 size={15} /> Schema Contract Validator
        </button>
      </div>

      {activeTab === 'upload' && (
        <div className="cif-datasets-layout">
          {canUpload ? (
            <DatasetUploadPanel
              selectedDomain={selectedDomain}
              onUploadSuccess={handleUploadSuccess}
            />
          ) : (
            <div className="cif-card" role="note" aria-label="Dataset upload restricted">
              <h3>Dataset Ingestion Requires an Account</h3>
              <p className="cif-muted">
                Uploading new datasets requires a verified <strong>Registered User</strong> workspace
                or <strong>Admin</strong> permissions. Sign in or create a free account to analyze your
                own datasets, or inspect published public showcase datasets on the right.
              </p>
            </div>
          )}

          <div className="cif-card">
            <h3 style={{ display: 'flex', alignItems: 'center', gap: '0.5rem' }}>
              <Database size={17} color="var(--brand-burgundy)" /> Registered Datasets ({datasets.length})
            </h3>
            {workspaceActionMsg && (
              <div className="cif-alert cif-alert-success" role="status" style={{ marginBottom: 10 }}>
                {workspaceActionMsg}
              </div>
            )}
            {workspaceActionErr && (
              <div className="cif-alert cif-alert-error" role="alert" style={{ marginBottom: 10 }}>
                {workspaceActionErr}
              </div>
            )}
            {datasets.length === 0 ? (
              <div
                style={{
                  border: '1px dashed var(--border-subtle)',
                  borderRadius: '10px',
                  padding: '1.5rem',
                  color: 'var(--text-muted)',
                  fontSize: '0.88rem',
                  lineHeight: 1.55,
                }}
              >
                No datasets registered yet. Upload a <span className="cif-mono">.csv</span>,{' '}
                <span className="cif-mono">.xlsx</span>, or <span className="cif-mono">.json</span>{' '}
                file on the left to inspect its preview, quality report, and preprocessing options.
              </div>
            ) : (
              <div className="cif-table-wrap">
                <table className="cif-table">
                  <thead>
                    <tr>
                      <th>Dataset</th>
                      <th>Domain</th>
                      <th>Shape</th>
                      <th>Actions</th>
                    </tr>
                  </thead>
                  <tbody>
                    {datasets.map((ds) => {
                      const isSelected = activeDataset?.dataset_id === ds.dataset_id;
                      return (
                        <tr
                          key={ds.dataset_id}
                          style={{
                            background: isSelected ? 'rgba(59, 130, 246, 0.12)' : undefined,
                          }}
                        >
                          <td className="cif-mono" style={{ color: 'var(--text-primary)' }}>
                            {ds.dataset_id}
                            <div style={{ color: 'var(--text-muted)', fontSize: '0.76rem' }}>
                              {ds.name}
                            </div>
                          </td>
                          <td className="cif-mono">{ds.domain.domain_type}</td>
                          <td className="cif-mono">
                            {ds.record_count ?? 'schema'} × {ds.features.length}
                          </td>
                          <td>
                            <div style={{ display: 'flex', gap: '0.35rem', flexWrap: 'wrap' }}>
                              <button
                                type="button"
                                className="cif-btn cif-btn-secondary"
                                style={{ padding: '0.28rem 0.55rem', fontSize: '0.75rem' }}
                                onClick={() => handleSelectDataset(ds.dataset_id, 'intelligence')}
                              >
                                Intelligence
                              </button>
                              <button
                                type="button"
                                className="cif-btn cif-btn-secondary"
                                style={{ padding: '0.28rem 0.55rem', fontSize: '0.75rem' }}
                                onClick={() => handleSelectDataset(ds.dataset_id, 'preview')}
                              >
                                Preview
                              </button>
                              <button
                                type="button"
                                className="cif-btn cif-btn-secondary"
                                style={{ padding: '0.28rem 0.55rem', fontSize: '0.75rem' }}
                                onClick={() => handleSelectDataset(ds.dataset_id, 'quality')}
                              >
                                Quality
                              </button>
                              <button
                                type="button"
                                className="cif-btn cif-btn-secondary"
                                style={{ padding: '0.28rem 0.55rem', fontSize: '0.75rem' }}
                                onClick={() => handleSelectDataset(ds.dataset_id, 'preprocessing')}
                              >
                                Preprocess
                              </button>
                              {canDeleteOwn && (
                                <button
                                  type="button"
                                  className="cif-btn cif-btn-secondary"
                                  style={{ padding: '0.28rem 0.55rem', fontSize: '0.75rem' }}
                                  disabled={workspaceActionBusy === `del:${ds.dataset_id}`}
                                  onClick={() => void handleDeleteOwnDataset(ds.dataset_id)}
                                  aria-label={`Delete dataset ${ds.dataset_id}`}
                                  title="Delete dataset from your private workspace"
                                >
                                  <Trash2 size={12} aria-hidden="true" /> Delete
                                </button>
                              )}
                            </div>
                          </td>
                        </tr>
                      );
                    })}
                  </tbody>
                </table>
              </div>
            )}

            {canCloneSamples && publicSamples.length > 0 && (
              <div className="cif-sample-clone-box">
                <h4>
                  <CopyPlus size={14} aria-hidden="true" /> Published Sample Datasets (Clone to Your Workspace)
                </h4>
                <div className="cif-sample-clone-list">
                  {publicSamples.map((sample) => {
                    const sid = String(sample.dataset_id);
                    const sname = String(sample.name || sid);
                    return (
                      <div key={sid} className="cif-sample-clone-row">
                        <div>
                          <strong>{sname}</strong> <code className="cif-muted">{sid}</code>
                        </div>
                        <button
                          type="button"
                          className="cif-btn-secondary"
                          disabled={workspaceActionBusy === `clone:${sid}`}
                          onClick={() => void handleCloneSample(sid)}
                        >
                          {workspaceActionBusy === `clone:${sid}` ? 'Cloning…' : 'Clone Sample'}
                        </button>
                      </div>
                    );
                  })}
                </div>
              </div>
            )}
          </div>
        </div>
      )}

      {activeTab === 'intelligence' && (
        <DatasetIntelligenceProfilePanel
          datasetId={activeDataset?.dataset_id ?? null}
          onDatasetCreatedOrUpdated={onDatasetRegistered}
          onSelectDataset={(nextId) => {
            setSelectedDatasetId(nextId);
            setPreviewVersion('raw');
            setPreviewOffset(0);
          }}
          onNavigateWorkspace={onNavigateWorkspace}
        />
      )}

      {activeTab === 'preview' && (
        <DatasetPreviewPanel
          preview={preview}
          loading={previewLoading}
          error={previewError}
          selectedVersion={previewVersion}
          processedVersions={processedVersions}
          onVersionChange={(nextVer) => {
            setPreviewVersion(nextVer);
            setPreviewOffset(0);
          }}
          onPageChange={(nextOffset) => setPreviewOffset(nextOffset)}
        />
      )}

      {activeTab === 'quality' && (
        <DataQualityPanel
          report={qualityReport}
          loading={qualityLoading}
          error={qualityError}
        />
      )}

      {activeTab === 'preprocessing' && (
        canManageConfigs ? (
          <PreprocessingPanel
          dataset={activeDataset}
          processedVersions={processedVersions}
          onPreprocessComplete={handlePreprocessComplete}
          onPreviewProcessed={(procId) => {
            setPreviewVersion(procId);
            setPreviewOffset(0);
            setActiveTab('preview');
          }}
        />
        ) : (
          <div className="cif-card" role="note" aria-label="Preprocessing restricted">
            <h3>Preprocessing Configuration (Admin Only)</h3>
            <p className="cif-muted">
              Modifying preprocessing configurations and materializing transformed datasets require{' '}
              <strong>Admin</strong> permissions.
            </p>
          </div>
        )
      )}

      {activeTab === 'schema' && (
        <div className="cif-datasets-layout">
          <div className="cif-card">
            <h3>Validate &amp; Register Dataset Schema</h3>
            <p style={{ color: 'var(--text-secondary)', fontSize: '0.86rem', margin: '0 0 1.1rem', lineHeight: 1.5 }}>
              Declare and validate typed <span className="cif-mono">DatasetMetadata</span> contracts
              against Pydantic rules and domain-specific prohibited-intervention guards.
            </p>

            <form className="cif-form" onSubmit={(e) => handleSchemaValidateSubmit(e, true)}>
              <div className="cif-form-row-2">
                <div className="cif-field">
                  <label htmlFor="ds-id">Dataset ID</label>
                  <input
                    id="ds-id"
                    className="cif-input cif-mono"
                    placeholder="e.g., ds-schema-001"
                    value={datasetId}
                    onChange={(e) => setDatasetId(e.target.value)}
                    required
                  />
                </div>
                <div className="cif-field">
                  <label htmlFor="ds-domain">Domain Adapter</label>
                  <select
                    id="ds-domain"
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
                <label htmlFor="ds-name">Dataset Name</label>
                <input
                  id="ds-name"
                  className="cif-input"
                  placeholder="e.g., Clinical Intervention Cohort Schema"
                  value={name}
                  onChange={(e) => setName(e.target.value)}
                  required
                />
              </div>

              <div className="cif-form-row-2">
                <div className="cif-field">
                  <label htmlFor="ds-uri">Immutable Source URI</label>
                  <input
                    id="ds-uri"
                    className="cif-input cif-mono"
                    placeholder="e.g., data/raw/dataset_manifest.parquet"
                    value={sourceUri}
                    onChange={(e) => setSourceUri(e.target.value)}
                    required
                  />
                </div>

                <div className="cif-field">
                  <label htmlFor="ds-policy">Missing Data Policy</label>
                  <select
                    id="ds-policy"
                    className="cif-select cif-mono"
                    value={missingPolicy}
                    onChange={(e) => setMissingPolicy(e.target.value as MissingDataPolicy)}
                    aria-describedby="ds-policy-hint"
                  >
                    <option value="flag_and_preserve">flag_and_preserve</option>
                    <option value="fail_on_missing">fail_on_missing</option>
                    <option value="complete_case_explicit">complete_case_explicit</option>
                    <option value="explicit_model_based">explicit_model_based</option>
                  </select>
                  <span id="ds-policy-hint" className="cif-form-section-subtitle">
                    Silent imputation is disallowed by CIF contracts.
                  </span>
                </div>
              </div>

              <div className="cif-form-section" role="group" aria-labelledby="causal-roles-heading">
                <div className="cif-form-section-header">
                  <h4 id="causal-roles-heading" className="cif-form-section-title">
                    Causal Variable Declarations
                  </h4>
                  <p className="cif-form-section-subtitle">
                    Explicit structural roles validated against domain constraints
                  </p>
                </div>

                <div className="cif-causal-features-grid">
                  <div className="cif-field">
                    <div className="cif-field-label-row">
                      <label htmlFor="ds-treatment">Treatment Feature</label>
                      <span className="cif-field-role">treatment</span>
                    </div>
                    <input
                      id="ds-treatment"
                      className="cif-input cif-mono"
                      placeholder="e.g., intervention_flag"
                      value={treatmentCol}
                      onChange={(e) => setTreatmentCol(e.target.value)}
                      required
                    />
                  </div>

                  <div className="cif-field">
                    <div className="cif-field-label-row">
                      <label htmlFor="ds-outcome">Outcome Feature</label>
                      <span className="cif-field-role">outcome</span>
                    </div>
                    <input
                      id="ds-outcome"
                      className="cif-input cif-mono"
                      placeholder="e.g., primary_outcome"
                      value={outcomeCol}
                      onChange={(e) => setOutcomeCol(e.target.value)}
                      required
                    />
                  </div>

                  <div className="cif-field">
                    <div className="cif-field-label-row">
                      <label htmlFor="ds-confounder">Confounder Feature</label>
                      <span className="cif-field-role">confounder</span>
                    </div>
                    <input
                      id="ds-confounder"
                      className="cif-input cif-mono"
                      placeholder="e.g., baseline_covariate"
                      value={confounderCol}
                      onChange={(e) => setConfounderCol(e.target.value)}
                      required
                    />
                  </div>
                </div>
              </div>

              <div className="cif-form-actions">
                <button type="submit" className="cif-btn" disabled={submitting}>
                  {submitting ? 'Validating...' : 'Validate & Register Schema'}
                </button>
                <button
                  type="button"
                  className="cif-btn cif-btn-secondary"
                  disabled={submitting}
                  onClick={(e) => handleSchemaValidateSubmit(e, false)}
                >
                  Dry-Run Contract Check
                </button>
              </div>
            </form>

            {errorMsg && (
              <div className="cif-banner cif-banner-error" style={{ marginTop: '1rem' }}>
                <AlertTriangle size={18} style={{ color: '#fb7185', flexShrink: 0 }} />
                <span>{errorMsg}</span>
              </div>
            )}

            {result && (
              <div
                className={`cif-banner ${result.valid ? '' : 'cif-banner-warning'}`}
                style={{ marginTop: '1rem' }}
              >
                <CheckCircle2
                  size={18}
                  style={{ color: result.valid ? '#34d399' : '#fbbf24', flexShrink: 0 }}
                />
                <div>
                  <strong>
                    {result.valid
                      ? result.registered
                        ? 'Schema Validated & Registered'
                        : 'Contract Validation Passed'
                      : 'Domain Adapter Flagged Policy Violations'}
                  </strong>
                  <div className="cif-mono" style={{ fontSize: '0.78rem', marginTop: '0.25rem' }}>
                    dataset_id={result.dataset_id} | features={result.feature_count} | policy=
                    {result.missing_data_policy}
                  </div>
                  {result.domain_issues.length > 0 && (
                    <ul className="cif-list">
                      {result.domain_issues.map((issue) => (
                        <li key={issue}>{issue}</li>
                      ))}
                    </ul>
                  )}
                </div>
              </div>
            )}
          </div>

          <div className="cif-card">
            <h3 style={{ display: 'flex', alignItems: 'center', gap: '0.5rem' }}>
              <Database size={17} color="var(--brand-burgundy)" /> Registered Dataset Contracts ({datasets.length})
            </h3>
            {datasets.length === 0 ? (
              <div
                style={{
                  border: '1px dashed var(--border-subtle)',
                  borderRadius: '10px',
                  padding: '1.5rem',
                  color: 'var(--text-muted)',
                  fontSize: '0.88rem',
                  lineHeight: 1.55,
                }}
              >
                No dataset schemas registered yet. Validate a schema on the left or upload a real
                tabular file in the <strong>Upload &amp; Registry</strong> tab.
              </div>
            ) : (
              <div className="cif-table-wrap">
                <table className="cif-table">
                  <thead>
                    <tr>
                      <th>ID</th>
                      <th>Domain</th>
                      <th>Policy</th>
                      <th>Features</th>
                    </tr>
                  </thead>
                  <tbody>
                    {datasets.map((ds) => (
                      <tr key={ds.dataset_id}>
                        <td className="cif-mono" style={{ color: 'var(--text-primary)' }}>
                          {ds.dataset_id}
                          <div style={{ color: 'var(--text-muted)', fontSize: '0.76rem' }}>
                            {ds.name}
                          </div>
                        </td>
                        <td className="cif-mono">{ds.domain.domain_type}</td>
                        <td className="cif-mono">{ds.missing_data_policy}</td>
                        <td>{ds.features.length}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            )}
          </div>
        </div>
      )}
    </>
  );
}
