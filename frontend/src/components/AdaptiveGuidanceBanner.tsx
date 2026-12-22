import { useEffect, useState } from 'react';
import { ChevronDown, ChevronRight, Sparkles } from 'lucide-react';
import { cifApi } from '../services/api';
import type { DatasetIntelligenceProfile } from '../types/cif';

interface AdaptiveGuidanceBannerProps {
  datasetId: string | null | undefined;
  workspaceId:
    | 'data_intelligence'
    | 'predictive_intelligence'
    | 'causal_discovery_identification'
    | 'effect_counterfactuals'
    | 'explainability_reliability'
    | 'evidence_robustness'
    | 'decision_recommendations'
    | 'monitoring_feedback';
}

export function AdaptiveGuidanceBanner({ datasetId, workspaceId }: AdaptiveGuidanceBannerProps) {
  const [profile, setProfile] = useState<DatasetIntelligenceProfile | null>(null);
  const [expanded, setExpanded] = useState(false);

  useEffect(() => {
    if (!datasetId) {
      setProfile(null);
      return;
    }
    let cancelled = false;
    (async () => {
      try {
        const res = await cifApi.getDatasetIntelligenceProfile(datasetId);
        if (!cancelled && res && Array.isArray(res.workspace_recommendations)) {
          setProfile(res);
        }
      } catch {
        if (!cancelled) {
          setProfile(null);
        }
      }
    })();
    return () => {
      cancelled = true;
    };
  }, [datasetId]);

  if (!profile) return null;

  const rec = profile.workspace_recommendations.find((w) => w.workspace_id === workspaceId);
  if (!rec) return null;

  const badgeClass =
    rec.readiness === 'ready'
      ? 'cif-badge cif-badge-emerald'
      : rec.readiness === 'blocked'
        ? 'cif-badge cif-badge-burgundy'
        : 'cif-badge cif-badge-amber';

  return (
    <div
      className="cif-card"
      data-testid={`adaptive-guidance-${workspaceId}`}
      style={{
        marginBottom: '1rem',
        padding: '0.85rem 1rem',
        borderLeft: '4px solid var(--brand-burgundy)',
        background: 'rgba(89, 23, 27, 0.03)',
      }}
    >
      <div
        style={{
          display: 'flex',
          justifyContent: 'space-between',
          alignItems: 'center',
          flexWrap: 'wrap',
          gap: '0.5rem',
        }}
      >
        <div style={{ display: 'flex', alignItems: 'center', gap: '0.45rem', flexWrap: 'wrap' }}>
          <Sparkles size={15} color="var(--brand-burgundy)" />
          <strong style={{ fontSize: '0.84rem' }}>
            Dataset-Adaptive Guidance ({profile.dataset_id} · v{profile.profile_version})
          </strong>
          <span className={badgeClass}>{rec.readiness.toUpperCase()}</span>
          {profile.domain_detection.multi_domain_detected && (
            <span className="cif-badge cif-badge-amber">
              Multi-Domain ({profile.domain_detection.domain_values.length} strata · Anti-Pooling Active)
            </span>
          )}
        </div>
        <button
          type="button"
          className="cif-btn cif-btn-secondary"
          style={{ padding: '0.22rem 0.55rem', fontSize: '0.74rem' }}
          onClick={() => setExpanded((v) => !v)}
        >
          {expanded ? <ChevronDown size={13} /> : <ChevronRight size={13} />}
          {expanded ? 'Hide Researcher Diagnostics' : 'Researcher Diagnostics'}
        </button>
      </div>

      <p style={{ margin: '0.4rem 0 0.25rem', fontSize: '0.83rem', color: 'var(--text-primary)', lineHeight: 1.45 }}>
        {rec.plain_language_summary} <strong>Recommended:</strong> {rec.recommended_action}
      </p>

      {profile.domain_detection.multi_domain_detected && profile.domain_detection.pooling_risk_warning && (
        <div style={{ fontSize: '0.79rem', color: 'var(--brand-burgundy)', marginTop: '0.25rem' }}>
          <strong>Multi-Domain Guard:</strong> {profile.domain_detection.pooling_risk_warning}
        </div>
      )}

      {expanded && (
        <div
          style={{
            marginTop: '0.55rem',
            paddingTop: '0.55rem',
            borderTop: '1px solid var(--border-subtle)',
            fontSize: '0.78rem',
            color: 'var(--text-secondary)',
            display: 'flex',
            flexDirection: 'column',
            gap: '0.3rem',
          }}
        >
          {rec.compatible_methods.length > 0 && (
            <div>
              <strong>Compatible Methods:</strong> {rec.compatible_methods.join(' · ')}
            </div>
          )}
          {rec.incompatible_or_blocked_methods.length > 0 && (
            <div>
              <strong>Incompatible / Blocked:</strong> {rec.incompatible_or_blocked_methods.join(' · ')}
            </div>
          )}
          {rec.warnings.length > 0 && (
            <div>
              <strong>Warnings:</strong> {rec.warnings.join(' ')}
            </div>
          )}
          {rec.assumptions.length > 0 && (
            <div>
              <strong>Assumptions:</strong> {rec.assumptions.join(' ')}
            </div>
          )}
        </div>
      )}
    </div>
  );
}
