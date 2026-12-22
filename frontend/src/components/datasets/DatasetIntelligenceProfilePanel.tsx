import { useCallback, useEffect, useState } from 'react';
import {
  AlertTriangle,
  ArrowRight,
  CheckCircle2,
  ChevronDown,
  ChevronRight,
  Compass,
  GitBranch,
  History,
  Layers,
  RefreshCw,
  Save,
  ShieldAlert,
  ShieldCheck,
  Sparkles,
} from 'lucide-react';
import { cifApi, CIFApiError } from '../../services/api';
import type { NavPageId } from '../../pages/DashboardPage';
import type {
  AdaptiveMeasurementType,
  AdaptiveVariableRole,
  DatasetIntelligenceProfile,
  DatasetIntelligenceProfileVersionSummary,
  DomainType,
  MultiDomainComparisonReport,
  ValidationCheckStatus,
  WorkspaceReadinessStatus,
} from '../../types/cif';

interface DatasetIntelligenceProfilePanelProps {
  datasetId: string | null;
  onDatasetCreatedOrUpdated?: () => Promise<void>;
  onSelectDataset?: (datasetId: string) => void;
  onNavigateWorkspace?: (pageId: NavPageId) => void;
}

const MEASUREMENT_TYPE_OPTIONS: AdaptiveMeasurementType[] = [
  'continuous',
  'count',
  'binary',
  'ordinal',
  'categorical',
  'temporal',
  'identifier',
  'text',
  'constant',
];

const ROLE_OPTIONS: AdaptiveVariableRole[] = [
  'treatment',
  'outcome',
  'target',
  'confounder',
  'mediator',
  'post_treatment',
  'covariate',
  'identifier',
  'domain_stratifier',
  'temporal_index',
  'unassigned',
];

const DOMAIN_OPTIONS: DomainType[] = ['healthcare', 'education', 'finance', 'business', 'general'];

function readinessBadgeClass(status: WorkspaceReadinessStatus | ValidationCheckStatus): string {
  if (status === 'ready' || status === 'pass') return 'cif-badge cif-badge-emerald';
  if (status === 'blocked') return 'cif-badge cif-badge-burgundy';
  return 'cif-badge cif-badge-amber';
}

function uncertaintyBadgeClass(level: 'low' | 'moderate' | 'high'): string {
  if (level === 'low') return 'cif-badge cif-badge-emerald';
  if (level === 'high') return 'cif-badge cif-badge-burgundy';
  return 'cif-badge cif-badge-amber';
}

interface PendingVarEdit {
  role: AdaptiveVariableRole;
  measurement_type: AdaptiveMeasurementType;
  rationale: string;
}

export function DatasetIntelligenceProfilePanel({
  datasetId,
  onDatasetCreatedOrUpdated,
  onSelectDataset,
  onNavigateWorkspace,
}: DatasetIntelligenceProfilePanelProps) {
  const [profile, setProfile] = useState<DatasetIntelligenceProfile | null>(null);
  const [versions, setVersions] = useState<DatasetIntelligenceProfileVersionSummary[]>([]);
  const [domainComparison, setDomainComparison] = useState<MultiDomainComparisonReport | null>(null);
  const [loading, setLoading] = useState(false);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);
  const [noticeMsg, setNoticeMsg] = useState<string | null>(null);

  // Interactive user-override state
  const [confirmedDomain, setConfirmedDomain] = useState<DomainType>('healthcare');
  const [reviewerNote, setReviewerNote] = useState('');
  const [pendingEdits, setPendingEdits] = useState<Record<string, PendingVarEdit>>({});
  const [savingOverrides, setSavingOverrides] = useState(false);
  const [extractingDomain, setExtractingDomain] = useState<string | null>(null);

  // Expandable researcher-level diagnostic drawers
  const [showResearcherValidation, setShowResearcherValidation] = useState(false);
  const [showDomainComparison, setShowDomainComparison] = useState(false);
  const [showVersionHistory, setShowVersionHistory] = useState(false);
  const [expandedWorkspaceDiag, setExpandedWorkspaceDiag] = useState<Record<string, boolean>>({});

  const loadIntelligence = useCallback(
    async (dsId: string, persistNewVersion = false) => {
      setLoading(true);
      setErrorMsg(null);
      try {
        const [prof, vers] = await Promise.all([
          cifApi.getDatasetIntelligenceProfile(dsId, { persistNewVersion }),
          cifApi.getDatasetIntelligenceVersions(dsId).catch(() => []),
        ]);
        setProfile(prof);
        setVersions(vers);
        setConfirmedDomain(prof.domain_detection.user_confirmed_domain ?? prof.domain_detection.detected_domain);
        setReviewerNote(prof.reviewer_note || '');
        setPendingEdits({});

        if (prof.domain_detection.multi_domain_detected) {
          try {
            const comp = await cifApi.compareDatasetDomains(dsId);
            setDomainComparison(comp);
          } catch {
            setDomainComparison(null);
          }
        } else {
          setDomainComparison(null);
        }
      } catch (err) {
        setProfile(null);
        setErrorMsg(
          err instanceof CIFApiError
            ? `${err.errorCode}: ${err.message}`
            : 'Unable to compute Dataset Intelligence Profile. Upload a tabular CSV, Excel, or JSON dataset first.'
        );
      } finally {
        setLoading(false);
      }
    },
    []
  );

  useEffect(() => {
    if (!datasetId) {
      setProfile(null);
      return;
    }
    void loadIntelligence(datasetId, false);
  }, [datasetId, loadIntelligence]);

  if (!datasetId) {
    return (
      <div className="cif-card">
        <h3>Dataset Intelligence Profile</h3>
        <p style={{ color: 'var(--text-muted)', fontSize: '0.88rem' }}>
          Select or upload a dataset to generate its adaptive intelligence profile, variable role classifications,
          multi-domain checks, and 8-workspace workflow recommendations.
        </p>
      </div>
    );
  }

  const handleVarChange = (
    colName: string,
    currentRole: AdaptiveVariableRole,
    currentType: AdaptiveMeasurementType,
    patch: Partial<PendingVarEdit>
  ) => {
    setPendingEdits((prev) => {
      const base = prev[colName] ?? {
        role: currentRole,
        measurement_type: currentType,
        rationale: '',
      };
      return { ...prev, [colName]: { ...base, ...patch } };
    });
  };

  const handleSaveOverrides = async () => {
    if (!profile) return;
    setSavingOverrides(true);
    setErrorMsg(null);
    setNoticeMsg(null);
    try {
      const variableOverrides = Object.entries(pendingEdits).map(([colName, edit]) => ({
        column_name: colName,
        role: edit.role,
        measurement_type: edit.measurement_type,
        rationale: edit.rationale,
      }));
      const updated = await cifApi.saveDatasetIntelligenceOverrides(profile.dataset_id, {
        confirmed_domain: confirmedDomain,
        variable_overrides: variableOverrides,
        reviewer_note: reviewerNote,
      });
      setProfile(updated);
      setPendingEdits({});
      const vers = await cifApi.getDatasetIntelligenceVersions(profile.dataset_id).catch(() => []);
      setVersions(vers);
      setNoticeMsg(
        `Saved confirmed classifications as Profile v${updated.profile_version} (${updated.user_overrides.length} active override(s)). Raw data remains unmodified.`
      );
      if (onDatasetCreatedOrUpdated) {
        await onDatasetCreatedOrUpdated();
      }
    } catch (err) {
      setErrorMsg(
        err instanceof CIFApiError
          ? `${err.errorCode}: ${err.message}`
          : 'Failed to save variable classification overrides.'
      );
    } finally {
      setSavingOverrides(false);
    }
  };

  const handleExtractDomainSlice = async (domainValue: string) => {
    if (!profile) return;
    setExtractingDomain(domainValue);
    setErrorMsg(null);
    setNoticeMsg(null);
    try {
      const res = await cifApi.extractDatasetDomainSlice(profile.dataset_id, {
        domain_value: domainValue,
        domain_column: profile.domain_detection.domain_column,
      });
      setNoticeMsg(
        res.already_existed
          ? `Domain slice '${res.domain_value}' already exists as ${res.child_dataset_id} (${res.row_count} rows).`
          : `Created provenance-linked domain slice ${res.child_dataset_id} for '${res.domain_value}' (${res.row_count} rows). Parent raw dataset preserved untouched.`
      );
      if (onDatasetCreatedOrUpdated) {
        await onDatasetCreatedOrUpdated();
      }
      const comp = await cifApi.compareDatasetDomains(profile.dataset_id).catch(() => null);
      if (comp) setDomainComparison(comp);
      if (onSelectDataset) {
        onSelectDataset(res.child_dataset_id);
      }
    } catch (err) {
      setErrorMsg(
        err instanceof CIFApiError
          ? `${err.errorCode}: ${err.message}`
          : `Failed to extract domain slice '${domainValue}'.`
      );
    } finally {
      setExtractingDomain(null);
    }
  };

  const editedCount = Object.keys(pendingEdits).length;
  const domainChanged =
    profile != null &&
    confirmedDomain !== (profile.domain_detection.user_confirmed_domain ?? profile.domain_detection.detected_domain);
  const noteChanged = profile != null && reviewerNote.trim() !== (profile.reviewer_note || '').trim();
  const hasUnsavedChanges = editedCount > 0 || domainChanged || noteChanged;

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: '1.15rem' }}>
      {loading && (
        <div className="cif-card" style={{ color: 'var(--text-muted)', fontSize: '0.88rem' }}>
          Profiling dataset structure, variable types, multi-domain strata, and 8-workspace compatibility…
        </div>
      )}

      {errorMsg && (
        <div
          role="alert"
          style={{
            padding: '0.85rem 1rem',
            borderRadius: '10px',
            background: 'rgba(139, 30, 38, 0.08)',
            border: '1px solid rgba(139, 30, 38, 0.28)',
            color: 'var(--brand-burgundy)',
            fontSize: '0.86rem',
            display: 'flex',
            alignItems: 'center',
            gap: '0.5rem',
          }}
        >
          <AlertTriangle size={16} />
          <span>{errorMsg}</span>
        </div>
      )}

      {noticeMsg && (
        <div
          role="status"
          style={{
            padding: '0.85rem 1rem',
            borderRadius: '10px',
            background: 'rgba(16, 185, 129, 0.09)',
            border: '1px solid rgba(16, 185, 129, 0.28)',
            color: '#065f46',
            fontSize: '0.86rem',
            display: 'flex',
            alignItems: 'center',
            gap: '0.5rem',
          }}
        >
          <CheckCircle2 size={16} />
          <span>{noticeMsg}</span>
        </div>
      )}

      {profile && (
        <>
          {/* 1. Plain-Language Executive Summary Card */}
          <div className="cif-card" style={{ borderLeft: '4px solid var(--brand-burgundy)' }}>
            <div
              style={{
                display: 'flex',
                justifyContent: 'space-between',
                alignItems: 'flex-start',
                flexWrap: 'wrap',
                gap: '0.75rem',
                marginBottom: '0.75rem',
              }}
            >
              <div>
                <div
                  style={{
                    fontSize: '0.72rem',
                    letterSpacing: '0.09em',
                    textTransform: 'uppercase',
                    color: 'var(--brand-burgundy)',
                    fontWeight: 700,
                    marginBottom: '0.2rem',
                  }}
                >
                  Dataset Intelligence Profile · v{profile.profile_version} · {profile.dataset_id}
                </div>
                <h3 style={{ margin: 0, display: 'flex', alignItems: 'center', gap: '0.5rem' }}>
                  <Sparkles size={18} color="var(--brand-burgundy)" />
                  {profile.dataset_name}
                </h3>
              </div>
              <div style={{ display: 'flex', gap: '0.45rem', flexWrap: 'wrap', alignItems: 'center' }}>
                <span className={readinessBadgeClass(profile.adaptive_validation.overall_status)}>
                  Validation: {profile.adaptive_validation.overall_status.toUpperCase()}
                </span>
                <span className="cif-badge cif-badge-burgundy">
                  Domain: {profile.domain_detection.detected_domain} (
                  {Math.round(profile.domain_detection.detection_confidence * 100)}%)
                </span>
                {profile.domain_detection.multi_domain_detected && (
                  <span className="cif-badge cif-badge-amber">
                    Multi-Domain ({profile.domain_detection.domain_values.length} strata)
                  </span>
                )}
                <button
                  type="button"
                  className="cif-btn cif-btn-secondary"
                  style={{ padding: '0.32rem 0.65rem', fontSize: '0.78rem' }}
                  onClick={() => void loadIntelligence(profile.dataset_id, true)}
                  disabled={loading}
                >
                  <RefreshCw size={13} /> Snapshot Profile
                </button>
              </div>
            </div>

            <p style={{ margin: '0 0 0.8rem', fontSize: '0.92rem', lineHeight: 1.55, color: 'var(--text-primary)' }}>
              {profile.executive_summary}
            </p>

            {/* Key KPI Strip */}
            <div
              style={{
                display: 'grid',
                gridTemplateColumns: 'repeat(auto-fit, minmax(150px, 1fr))',
                gap: '0.65rem',
                marginBottom: '0.85rem',
              }}
            >
              <div className="cif-kpi-mini">
                <div className="cif-kpi-mini-label">Rows × Columns</div>
                <div className="cif-kpi-mini-value cif-mono">
                  {profile.quality_summary.row_count.toLocaleString()} × {profile.quality_summary.column_count}
                </div>
              </div>
              <div className="cif-kpi-mini">
                <div className="cif-kpi-mini-label">Missing Cells</div>
                <div className="cif-kpi-mini-value cif-mono">
                  {profile.quality_summary.total_missing_cells} (
                  {(profile.quality_summary.overall_missing_rate * 100).toFixed(2)}%)
                </div>
              </div>
              <div className="cif-kpi-mini">
                <div className="cif-kpi-mini-label">Categorical (Raw)</div>
                <div className="cif-kpi-mini-value cif-mono">
                  {profile.quality_summary.categorical_columns.length}
                </div>
              </div>
              <div className="cif-kpi-mini">
                <div className="cif-kpi-mini-label">Leakage / Post-Treat Alerts</div>
                <div className="cif-kpi-mini-value cif-mono">
                  {profile.leakage_and_temporal_alerts.filter((a) => a.severity === 'high').length} high
                </div>
              </div>
              <div className="cif-kpi-mini">
                <div className="cif-kpi-mini-label">User-Confirmed Roles</div>
                <div className="cif-kpi-mini-value cif-mono">
                  {profile.user_overrides.length} / {profile.variables.length}
                </div>
              </div>
            </div>

            {profile.recommended_next_steps.length > 0 && (
              <div
                style={{
                  background: 'rgba(89, 23, 27, 0.04)',
                  border: '1px solid var(--border-subtle)',
                  borderRadius: '8px',
                  padding: '0.7rem 0.9rem',
                }}
              >
                <div
                  style={{
                    fontSize: '0.76rem',
                    fontWeight: 700,
                    textTransform: 'uppercase',
                    letterSpacing: '0.06em',
                    color: 'var(--brand-burgundy)',
                    marginBottom: '0.35rem',
                  }}
                >
                  Recommended Next Steps
                </div>
                <ul style={{ margin: 0, paddingLeft: '1.1rem', fontSize: '0.85rem', lineHeight: 1.5 }}>
                  {profile.recommended_next_steps.map((step, idx) => (
                    <li key={idx}>{step}</li>
                  ))}
                </ul>
              </div>
            )}
          </div>

          {/* 2. Phase 3 Multi-Domain Intelligence Panel (when multi-domain detected, or domain confirmation summary) */}
          <div className="cif-card">
            <h3 style={{ display: 'flex', alignItems: 'center', gap: '0.5rem', marginTop: 0 }}>
              <Layers size={17} color="var(--brand-burgundy)" />
              Domain Intelligence &amp; Multi-Domain Governance
            </h3>

            <div style={{ fontSize: '0.86rem', color: 'var(--text-secondary)', marginBottom: '0.65rem' }}>
              <strong>Declared Domain:</strong>{' '}
              <span className="cif-mono">{profile.domain_detection.declared_domain}</span> ·{' '}
              <strong>Detected Domain:</strong>{' '}
              <span className="cif-mono">{profile.domain_detection.detected_domain}</span> ·{' '}
              <strong>Confidence:</strong>{' '}
              <span className="cif-mono">
                {Math.round(profile.domain_detection.detection_confidence * 100)}%
              </span>{' '}
              <span className={uncertaintyBadgeClass(profile.domain_detection.detection_uncertainty)}>
                Uncertainty: {profile.domain_detection.detection_uncertainty}
              </span>
            </div>

            {profile.domain_detection.detection_evidence.length > 0 && (
              <ul style={{ margin: '0 0 0.75rem', paddingLeft: '1.1rem', fontSize: '0.83rem', color: 'var(--text-muted)' }}>
                {profile.domain_detection.detection_evidence.map((ev, i) => (
                  <li key={i}>{ev}</li>
                ))}
              </ul>
            )}

            {profile.domain_detection.multi_domain_detected && (
              <div style={{ display: 'flex', flexDirection: 'column', gap: '0.75rem' }}>
                {profile.domain_detection.pooling_risk_warning && (
                  <div
                    role="alert"
                    style={{
                      padding: '0.75rem 0.95rem',
                      borderRadius: '8px',
                      background: 'rgba(139, 30, 38, 0.08)',
                      border: '1px solid rgba(139, 30, 38, 0.28)',
                      color: 'var(--brand-burgundy)',
                      fontSize: '0.84rem',
                      lineHeight: 1.5,
                    }}
                  >
                    <strong>Anti-Pooling Safeguard:</strong> {profile.domain_detection.pooling_risk_warning}
                  </div>
                )}

                {profile.domain_detection.cross_domain_semantic_warning && (
                  <div
                    style={{
                      padding: '0.7rem 0.95rem',
                      borderRadius: '8px',
                      background: 'rgba(217, 119, 6, 0.09)',
                      border: '1px solid rgba(217, 119, 6, 0.3)',
                      color: '#78350f',
                      fontSize: '0.83rem',
                      lineHeight: 1.5,
                    }}
                  >
                    <strong>Semantic Non-Equivalence Warning:</strong>{' '}
                    {profile.domain_detection.cross_domain_semantic_warning}
                  </div>
                )}

                <div
                  style={{
                    display: 'grid',
                    gridTemplateColumns: 'repeat(auto-fit, minmax(220px, 1fr))',
                    gap: '0.7rem',
                  }}
                >
                  {profile.domain_detection.domain_strata.map((stratum) => (
                    <div
                      key={stratum.domain_value}
                      style={{
                        border: '1px solid var(--border-subtle)',
                        borderRadius: '10px',
                        padding: '0.8rem',
                        background: 'var(--bg-surface)',
                        display: 'flex',
                        flexDirection: 'column',
                        gap: '0.4rem',
                      }}
                    >
                      <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
                        <strong style={{ textTransform: 'capitalize' }}>{stratum.domain_value}</strong>
                        <span className="cif-badge cif-badge-burgundy">
                          {stratum.row_count} rows ({(stratum.row_share * 100).toFixed(1)}%)
                        </span>
                      </div>
                      <div style={{ fontSize: '0.79rem', color: 'var(--text-muted)' }}>
                        Missing: {(stratum.missing_rate * 100).toFixed(2)}%
                        {stratum.treatment_column && stratum.treatment_positive_rate !== null && (
                          <>
                            {' '}
                            · Treated ({stratum.treatment_column}):{' '}
                            {(stratum.treatment_positive_rate * 100).toFixed(1)}%
                          </>
                        )}
                        {stratum.outcome_column && stratum.outcome_mean !== null && (
                          <>
                            <br />
                            Outcome ({stratum.outcome_column}): mean {stratum.outcome_mean.toFixed(2)}
                            {stratum.outcome_std !== null ? ` (SD ${stratum.outcome_std.toFixed(2)})` : ''}
                          </>
                        )}
                      </div>
                      <button
                        type="button"
                        className="cif-btn cif-btn-secondary"
                        style={{ marginTop: 'auto', fontSize: '0.78rem', padding: '0.35rem 0.65rem' }}
                        disabled={extractingDomain !== null}
                        onClick={() => void handleExtractDomainSlice(stratum.domain_value)}
                      >
                        <GitBranch size={13} />
                        {extractingDomain === stratum.domain_value
                          ? `Extracting ${stratum.domain_value}…`
                          : `Extract '${stratum.domain_value}' Slice`}
                      </button>
                    </div>
                  ))}
                </div>

                {domainComparison && domainComparison.variable_comparisons.length > 0 && (
                  <div>
                    <button
                      type="button"
                      className="cif-btn cif-btn-secondary"
                      style={{ fontSize: '0.8rem', padding: '0.35rem 0.7rem' }}
                      onClick={() => setShowDomainComparison((v) => !v)}
                    >
                      {showDomainComparison ? <ChevronDown size={14} /> : <ChevronRight size={14} />}
                      Researcher Diagnostics: Cross-Domain Heterogeneity Comparison (
                      {domainComparison.variable_comparisons.length} numeric variables
                      {profile.domain_detection.heterogeneity_score !== null
                        ? ` · Mean Max-SMD ${profile.domain_detection.heterogeneity_score.toFixed(2)}`
                        : ''}
                      )
                    </button>
                    {showDomainComparison && (
                      <div className="cif-table-wrap" style={{ marginTop: '0.65rem' }}>
                        <p style={{ fontSize: '0.8rem', color: 'var(--text-muted)', marginTop: 0 }}>
                          {domainComparison.comparison_rationale}
                        </p>
                        <table className="cif-table">
                          <thead>
                            <tr>
                              <th>Variable</th>
                              <th>Max SMD</th>
                              <th>Heterogeneity</th>
                              <th>Per-Domain Mean</th>
                              <th>Semantic Note</th>
                            </tr>
                          </thead>
                          <tbody>
                            {domainComparison.variable_comparisons.map((mc) => (
                              <tr key={mc.variable_name}>
                                <td className="cif-mono">{mc.variable_name}</td>
                                <td className="cif-mono">
                                  {mc.max_standardized_mean_diff !== null
                                    ? mc.max_standardized_mean_diff.toFixed(2)
                                    : '—'}
                                </td>
                                <td>
                                  <span
                                    className={
                                      mc.heterogeneity_flag
                                        ? 'cif-badge cif-badge-burgundy'
                                        : 'cif-badge cif-badge-emerald'
                                    }
                                  >
                                    {mc.heterogeneity_flag ? 'Heterogeneous' : 'Overlapping'}
                                  </span>
                                </td>
                                <td className="cif-mono" style={{ fontSize: '0.76rem' }}>
                                  {Object.entries(mc.per_domain_mean)
                                    .map(([d, val]) => `${d}: ${val !== null ? val.toFixed(2) : 'n/a'}`)
                                    .join(' · ')}
                                </td>
                                <td style={{ fontSize: '0.78rem' }}>{mc.interpretation_note}</td>
                              </tr>
                            ))}
                          </tbody>
                        </table>
                      </div>
                    )}
                  </div>
                )}
              </div>
            )}
          </div>

          {/* 3. Phase 1 Variable Classifications & User-Confirmed Corrections */}
          <div className="cif-card">
            <div
              style={{
                display: 'flex',
                justifyContent: 'space-between',
                alignItems: 'center',
                flexWrap: 'wrap',
                gap: '0.75rem',
                marginBottom: '0.75rem',
              }}
            >
              <div>
                <h3 style={{ margin: 0 }}>
                  Variable Classifications &amp; User Corrections ({profile.variables.length} columns)
                </h3>
                <p style={{ margin: '0.2rem 0 0', fontSize: '0.82rem', color: 'var(--text-muted)' }}>
                  Automated classifications carry explicit confidence &amp; uncertainty. Categorical variables are
                  never silently converted to numbers. Correct any role or type below to create a new versioned profile.
                </p>
              </div>
              <div style={{ display: 'flex', gap: '0.5rem', alignItems: 'center', flexWrap: 'wrap' }}>
                <label style={{ fontSize: '0.78rem', display: 'flex', alignItems: 'center', gap: '0.35rem' }}>
                  Confirmed Domain:
                  <select
                    aria-label="Confirmed Domain"
                    className="cif-select"
                    style={{ width: 'auto', padding: '0.3rem 0.5rem', fontSize: '0.8rem' }}
                    value={confirmedDomain}
                    onChange={(e) => setConfirmedDomain(e.target.value as DomainType)}
                  >
                    {DOMAIN_OPTIONS.map((dom) => (
                      <option key={dom} value={dom}>
                        {dom}
                      </option>
                    ))}
                  </select>
                </label>
                <button
                  type="button"
                  className="cif-btn cif-btn-primary"
                  disabled={!hasUnsavedChanges || savingOverrides}
                  onClick={() => void handleSaveOverrides()}
                >
                  <Save size={14} />
                  {savingOverrides
                    ? 'Saving…'
                    : `Save Confirmed Classifications${editedCount > 0 ? ` (${editedCount})` : ''}`}
                </button>
              </div>
            </div>

            {profile.leakage_and_temporal_alerts.length > 0 && (
              <div style={{ display: 'flex', flexDirection: 'column', gap: '0.45rem', marginBottom: '0.85rem' }}>
                {profile.leakage_and_temporal_alerts.map((al, idx) => (
                  <div
                    key={`${al.column_name}-${al.alert_type}-${idx}`}
                    style={{
                      padding: '0.6rem 0.85rem',
                      borderRadius: '8px',
                      background:
                        al.severity === 'high' ? 'rgba(139, 30, 38, 0.07)' : 'rgba(217, 119, 6, 0.08)',
                      border:
                        al.severity === 'high'
                          ? '1px solid rgba(139, 30, 38, 0.24)'
                          : '1px solid rgba(217, 119, 6, 0.25)',
                      fontSize: '0.82rem',
                    }}
                  >
                    <strong>
                      {al.alert_type.replace('_', ' ').toUpperCase()} ({al.column_name}):
                    </strong>{' '}
                    {al.plain_language_message}{' '}
                    <span style={{ color: 'var(--text-muted)' }}>[{al.researcher_detail}]</span>
                  </div>
                ))}
              </div>
            )}

            <div className="cif-table-wrap">
              <table className="cif-table">
                <thead>
                  <tr>
                    <th>Variable</th>
                    <th>Measurement Type</th>
                    <th>Structural Role</th>
                    <th>Confidence / Uncertainty</th>
                    <th>Quality &amp; Scientific Risks</th>
                  </tr>
                </thead>
                <tbody>
                  {profile.variables.map((v) => {
                    const edit = pendingEdits[v.name];
                    const selectedRole = edit?.role ?? v.effective_role;
                    const selectedType = edit?.measurement_type ?? v.effective_measurement_type;
                    return (
                      <tr key={v.name}>
                        <td>
                          <div className="cif-mono" style={{ fontWeight: 600 }}>
                            {v.name}
                          </div>
                          <div style={{ fontSize: '0.74rem', color: 'var(--text-muted)' }}>
                            dtype: {v.raw_dtype} · unique: {v.unique_count}
                            {v.is_binary_01_numeric ? ' · binary 0/1' : ''}
                          </div>
                          {v.user_confirmed && (
                            <span
                              className="cif-badge cif-badge-emerald"
                              style={{ marginTop: '0.2rem', display: 'inline-block' }}
                            >
                              User Confirmed
                            </span>
                          )}
                        </td>
                        <td>
                          <select
                            aria-label={`Measurement type for ${v.name}`}
                            className="cif-select"
                            style={{ fontSize: '0.78rem', padding: '0.25rem 0.45rem', minWidth: '125px' }}
                            value={selectedType}
                            onChange={(e) =>
                              handleVarChange(v.name, v.effective_role, v.effective_measurement_type, {
                                measurement_type: e.target.value as AdaptiveMeasurementType,
                              })
                            }
                          >
                            {MEASUREMENT_TYPE_OPTIONS.map((opt) => (
                              <option key={opt} value={opt}>
                                {opt}
                              </option>
                            ))}
                          </select>
                        </td>
                        <td>
                          <select
                            aria-label={`Role for ${v.name}`}
                            className="cif-select"
                            style={{ fontSize: '0.78rem', padding: '0.25rem 0.45rem', minWidth: '138px' }}
                            value={selectedRole}
                            onChange={(e) =>
                              handleVarChange(v.name, v.effective_role, v.effective_measurement_type, {
                                role: e.target.value as AdaptiveVariableRole,
                              })
                            }
                          >
                            {ROLE_OPTIONS.map((opt) => (
                              <option key={opt} value={opt}>
                                {opt}
                              </option>
                            ))}
                          </select>
                        </td>
                        <td style={{ fontSize: '0.79rem' }}>
                          <div className="cif-mono">{Math.round(v.role_confidence * 100)}%</div>
                          <span className={uncertaintyBadgeClass(v.role_uncertainty)}>
                            {v.role_uncertainty} uncertainty
                          </span>
                        </td>
                        <td style={{ fontSize: '0.78rem', maxWidth: '320px' }}>
                          <div style={{ color: 'var(--text-secondary)' }}>{v.role_rationale}</div>
                          <div style={{ display: 'flex', gap: '0.3rem', flexWrap: 'wrap', marginTop: '0.25rem' }}>
                            {v.missing_count > 0 && (
                              <span className="cif-badge cif-badge-amber">
                                Missing {(v.missing_rate * 100).toFixed(1)}%
                              </span>
                            )}
                            {v.is_constant && <span className="cif-badge cif-badge-burgundy">Constant</span>}
                            {v.post_treatment_risk && (
                              <span className="cif-badge cif-badge-burgundy">Post-Treatment</span>
                            )}
                            {v.target_leakage_risk && (
                              <span className="cif-badge cif-badge-burgundy">Leakage Risk</span>
                            )}
                            {v.categorical_handling_note && (
                              <span className="cif-badge cif-badge-amber">Preserved Raw (No Silent Coercion)</span>
                            )}
                          </div>
                        </td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>

            <div style={{ marginTop: '0.75rem' }}>
              <label style={{ display: 'block', fontSize: '0.78rem', color: 'var(--text-muted)', marginBottom: '0.25rem' }}>
                Optional Reviewer Note (recorded in versioned profile provenance)
              </label>
              <input
                type="text"
                className="cif-input"
                placeholder="e.g., Confirmed pre-treatment covariates and post-treatment mediators with domain expert."
                value={reviewerNote}
                onChange={(e) => setReviewerNote(e.target.value)}
              />
            </div>
          </div>

          {/* 4. Phase 2 Adaptive Workflow Recommendations across all 8 Workspaces */}
          <div className="cif-card">
            <h3 style={{ display: 'flex', alignItems: 'center', gap: '0.5rem', marginTop: 0 }}>
              <Compass size={17} color="var(--brand-burgundy)" />
              Adaptive Workflow Orchestration (All 8 CIF Workspaces)
            </h3>
            <p style={{ margin: '0 0 0.85rem', fontSize: '0.84rem', color: 'var(--text-muted)' }}>
              Grounded strictly in observed data types, multi-domain status, and existing verified artifacts — never
              weakening scientific refusal safeguards.
            </p>
            <div
              style={{
                display: 'grid',
                gridTemplateColumns: 'repeat(auto-fit, minmax(290px, 1fr))',
                gap: '0.8rem',
              }}
            >
              {profile.workspace_recommendations.map((ws) => {
                const diagOpen = Boolean(expandedWorkspaceDiag[ws.workspace_id]);
                return (
                  <div
                    key={ws.workspace_id}
                    style={{
                      border: '1px solid var(--border-subtle)',
                      borderRadius: '10px',
                      padding: '0.9rem',
                      background: 'var(--bg-surface)',
                      display: 'flex',
                      flexDirection: 'column',
                      gap: '0.45rem',
                    }}
                  >
                    <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', gap: '0.4rem' }}>
                      <strong style={{ fontSize: '0.88rem' }}>
                        {ws.workspace_number}. {ws.workspace_name}
                      </strong>
                      <span className={readinessBadgeClass(ws.readiness)}>{ws.readiness.toUpperCase()}</span>
                    </div>
                    <p style={{ margin: 0, fontSize: '0.82rem', lineHeight: 1.45, color: 'var(--text-primary)' }}>
                      {ws.plain_language_summary}
                    </p>
                    <div style={{ fontSize: '0.79rem', color: 'var(--brand-burgundy)' }}>
                      <strong>Next:</strong> {ws.recommended_action}
                    </div>
                    {ws.compatible_methods.length > 0 && (
                      <div style={{ fontSize: '0.76rem', color: 'var(--text-muted)' }}>
                        <strong>Compatible:</strong> {ws.compatible_methods.slice(0, 3).join(' · ')}
                      </div>
                    )}
                    {ws.warnings.length > 0 && (
                      <div style={{ fontSize: '0.76rem', color: '#92400e' }}>
                        <strong>Watch:</strong> {ws.warnings[0]}
                      </div>
                    )}
                    <div
                      style={{
                        display: 'flex',
                        justifyContent: 'space-between',
                        alignItems: 'center',
                        marginTop: 'auto',
                        paddingTop: '0.4rem',
                      }}
                    >
                      <button
                        type="button"
                        className="cif-btn cif-btn-secondary"
                        style={{ padding: '0.24rem 0.5rem', fontSize: '0.73rem' }}
                        onClick={() =>
                          setExpandedWorkspaceDiag((prev) => ({
                            ...prev,
                            [ws.workspace_id]: !prev[ws.workspace_id],
                          }))
                        }
                      >
                        {diagOpen ? 'Hide Diagnostics' : 'Researcher Details'}
                      </button>
                      {onNavigateWorkspace && (
                        <button
                          type="button"
                          className="cif-btn cif-btn-secondary"
                          style={{ padding: '0.24rem 0.55rem', fontSize: '0.74rem' }}
                          onClick={() => onNavigateWorkspace(ws.nav_page_id as NavPageId)}
                        >
                          Open <ArrowRight size={12} />
                        </button>
                      )}
                    </div>
                    {diagOpen && (
                      <div
                        style={{
                          marginTop: '0.35rem',
                          padding: '0.55rem',
                          borderRadius: '6px',
                          background: 'rgba(89, 23, 27, 0.03)',
                          fontSize: '0.74rem',
                          color: 'var(--text-secondary)',
                        }}
                      >
                        {ws.incompatible_or_blocked_methods.length > 0 && (
                          <div>
                            <strong>Blocked/Unsupported:</strong> {ws.incompatible_or_blocked_methods.join('; ')}
                          </div>
                        )}
                        {ws.assumptions.length > 0 && (
                          <div style={{ marginTop: '0.25rem' }}>
                            <strong>Assumptions:</strong> {ws.assumptions.join(' ')}
                          </div>
                        )}
                        <pre
                          className="cif-mono"
                          style={{
                            margin: '0.35rem 0 0',
                            fontSize: '0.7rem',
                            whiteSpace: 'pre-wrap',
                            wordBreak: 'break-word',
                          }}
                        >
                          {JSON.stringify(ws.researcher_diagnostics, null, 2)}
                        </pre>
                      </div>
                    )}
                  </div>
                );
              })}
            </div>
          </div>

          {/* 5. Phase 4 Pre-Execution Adaptive Scientific Validation Matrix */}
          <div className="cif-card">
            <div
              style={{
                display: 'flex',
                justifyContent: 'space-between',
                alignItems: 'center',
                flexWrap: 'wrap',
                gap: '0.6rem',
                marginBottom: '0.65rem',
              }}
            >
              <h3 style={{ display: 'flex', alignItems: 'center', gap: '0.5rem', margin: 0 }}>
                {profile.adaptive_validation.can_execute_safely ? (
                  <ShieldCheck size={17} color="#065f46" />
                ) : (
                  <ShieldAlert size={17} color="var(--brand-burgundy)" />
                )}
                Adaptive Scientific Validation Gates
              </h3>
              <button
                type="button"
                className="cif-btn cif-btn-secondary"
                style={{ fontSize: '0.78rem', padding: '0.3rem 0.65rem' }}
                onClick={() => setShowResearcherValidation((v) => !v)}
              >
                {showResearcherValidation ? <ChevronDown size={14} /> : <ChevronRight size={14} />}
                {showResearcherValidation ? 'Hide Researcher Diagnostics' : 'Expand Researcher Diagnostics'}
              </button>
            </div>

            <div style={{ display: 'flex', flexDirection: 'column', gap: '0.5rem' }}>
              {profile.adaptive_validation.checks.map((chk) => (
                <div
                  key={chk.check_id}
                  style={{
                    border: '1px solid var(--border-subtle)',
                    borderRadius: '8px',
                    padding: '0.65rem 0.85rem',
                    background: 'var(--bg-surface)',
                  }}
                >
                  <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', gap: '0.5rem' }}>
                    <strong style={{ fontSize: '0.84rem' }}>{chk.check_name}</strong>
                    <span className={readinessBadgeClass(chk.status)}>{chk.status.toUpperCase()}</span>
                  </div>
                  <div style={{ fontSize: '0.81rem', color: 'var(--text-secondary)', marginTop: '0.2rem' }}>
                    {chk.plain_language_summary}
                  </div>
                  {chk.blocking_reasons.length > 0 && (
                    <ul style={{ margin: '0.3rem 0 0', paddingLeft: '1.1rem', fontSize: '0.79rem', color: 'var(--brand-burgundy)' }}>
                      {chk.blocking_reasons.map((r, idx) => (
                        <li key={idx}>{r}</li>
                      ))}
                    </ul>
                  )}
                  {showResearcherValidation && (
                    <div style={{ marginTop: '0.35rem', fontSize: '0.76rem', color: 'var(--text-muted)' }}>
                      <div className="cif-mono">{chk.researcher_detail}</div>
                      {chk.warnings.length > 0 && (
                        <ul style={{ margin: '0.25rem 0 0', paddingLeft: '1.1rem' }}>
                          {chk.warnings.map((w, idx) => (
                            <li key={idx}>{w}</li>
                          ))}
                        </ul>
                      )}
                    </div>
                  )}
                </div>
              ))}
            </div>
          </div>

          {/* 6. Unresolved Assumptions & Versioned Profile Provenance */}
          <div className="cif-card">
            <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', flexWrap: 'wrap', gap: '0.5rem' }}>
              <h3 style={{ margin: 0, display: 'flex', alignItems: 'center', gap: '0.5rem' }}>
                <History size={16} color="var(--brand-burgundy)" />
                Unresolved Assumptions &amp; Profile Provenance
              </h3>
              <button
                type="button"
                className="cif-btn cif-btn-secondary"
                style={{ fontSize: '0.78rem', padding: '0.3rem 0.65rem' }}
                onClick={() => setShowVersionHistory((v) => !v)}
              >
                {showVersionHistory ? <ChevronDown size={14} /> : <ChevronRight size={14} />}
                Version History ({versions.length || 1})
              </button>
            </div>
            <ul style={{ margin: '0.6rem 0 0', paddingLeft: '1.15rem', fontSize: '0.83rem', color: 'var(--text-secondary)', lineHeight: 1.5 }}>
              {profile.unresolved_assumptions.map((a, idx) => (
                <li key={idx}>{a}</li>
              ))}
            </ul>
            {showVersionHistory && (
              <div className="cif-table-wrap" style={{ marginTop: '0.75rem' }}>
                <table className="cif-table">
                  <thead>
                    <tr>
                      <th>Version</th>
                      <th>Profile ID</th>
                      <th>Trigger</th>
                      <th>Overrides</th>
                      <th>Timestamp</th>
                    </tr>
                  </thead>
                  <tbody>
                    {(versions.length > 0
                      ? versions
                      : [
                          {
                            profile_id: profile.profile_id,
                            profile_version: profile.profile_version,
                            dataset_id: profile.dataset_id,
                            dataset_version: profile.dataset_version,
                            schema_hash: profile.schema_hash,
                            override_count: profile.user_overrides.length,
                            generated_at: profile.generated_at,
                            trigger_reason: profile.trigger_reason,
                          },
                        ]
                    ).map((ver) => (
                      <tr key={ver.profile_id}>
                        <td className="cif-mono">v{ver.profile_version}</td>
                        <td className="cif-mono">{ver.profile_id}</td>
                        <td>{ver.trigger_reason}</td>
                        <td className="cif-mono">{ver.override_count}</td>
                        <td className="cif-mono">{new Date(ver.generated_at).toLocaleString()}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            )}
          </div>
        </>
      )}
    </div>
  );
}
