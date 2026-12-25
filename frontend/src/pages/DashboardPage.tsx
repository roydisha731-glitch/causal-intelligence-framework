import { type CSSProperties, useMemo } from 'react';
import {
  ArrowRight,
  BrainCircuit,
  CheckCircle2,
  ChevronDown,
  ClipboardCheck,
  Database,
  GitBranch,
  Network,
  Scale,
  ShieldCheck,
  Sparkles,
  Upload,
  UserPlus,
} from 'lucide-react';
import { CifAnimatedLogoSvg } from '../components/CifAnimatedLogo';
import { detectReducedMotion } from '../components/WelcomeSplash';
import type {
  AbstentionSummary,
  AuthMeResponse,
  CounterfactualRunSummary,
  DatasetMetadata,
  DecisionSummary,
  DiscoveryResultRecord,
  DomainAdapterSummary,
  DomainType,
  EstimationResultRecord,
  EvidenceSummary,
  ExperimentRecord,
  ExplanationSummary,
  HealthResponse,
  HumanFeedbackRecord,
  IdentificationResultRecord,
  MonitoringAlertRecord,
  MonitoringRunResultRecord,
  RecommendationSummary,
  ReliabilitySummary,
  SCMModelRecord,
  TrainedModelMetadata,
} from '../types/cif';

export type NavPageId =
  | 'dashboard'
  | 'data_intelligence'
  | 'predictive_causal'
  | 'causal_discovery_identification'
  | 'effect_counterfactuals'
  | 'explainability_reliability'
  | 'evidence_robustness'
  | 'decision_recommendations'
  | 'monitoring_feedback'
  | 'overview'
  | 'domains'
  | 'experiments'
  | 'pipeline'
  | 'status'
  | 'access_governance'
  | 'signup'
  | 'forgot_password'
  | 'account_security'
  | 'personal_results';

interface DashboardPageProps {
  auth?: AuthMeResponse | null;
  onOpenAuthModal?: () => void;
  health: HealthResponse | null;
  domains: DomainAdapterSummary[];
  datasets: DatasetMetadata[];
  experiments?: ExperimentRecord[];
  models: TrainedModelMetadata[];
  discoveryResults: DiscoveryResultRecord[];
  identificationResults: IdentificationResultRecord[];
  estimationResults: EstimationResultRecord[];
  scms: SCMModelRecord[];
  counterfactualRuns: CounterfactualRunSummary[];
  explanationHistory: ExplanationSummary[];
  reliabilityHistory: ReliabilitySummary[];
  evidenceHistory: EvidenceSummary[];
  decisionHistory: DecisionSummary[];
  abstentionHistory: AbstentionSummary[];
  recommendationHistory: RecommendationSummary[];
  feedbackList?: HumanFeedbackRecord[];
  monitoringAlerts: MonitoringAlertRecord[];
  monitoringEvents?: MonitoringRunResultRecord[];
  selectedDomain: DomainType;
  loading?: boolean;
  reducedMotion?: boolean;
  onNavigate: (page: NavPageId, subTab?: string) => void;
}

interface WorkspaceCardConfig {
  id: NavPageId;
  number: string;
  stageTag: string;
  name: string;
  description: string;
  icon: typeof Database;
  accent: string;
  tint: string;
  artifactCount: number;
  artifactUnit: string;
}

export function DashboardPage({
  auth,
  onOpenAuthModal,
  datasets,
  models,
  discoveryResults,
  identificationResults,
  estimationResults,
  scms,
  counterfactualRuns,
  explanationHistory,
  reliabilityHistory,
  evidenceHistory,
  decisionHistory,
  abstentionHistory,
  recommendationHistory,
  feedbackList = [],
  monitoringAlerts,
  monitoringEvents = [],
  selectedDomain,
  reducedMotion,
  onNavigate,
}: DashboardPageProps) {
  const effectiveReducedMotion =
    reducedMotion !== undefined ? reducedMotion : detectReducedMotion();

  const workspaces = useMemo<WorkspaceCardConfig[]>(
    () => [
      {
        id: 'data_intelligence',
        number: '01',
        stageTag: 'Stage 01',
        name: 'Data Intelligence',
        description:
          'Ingest datasets with SHA-256 provenance, audit missingness without silent mutation, and run reproducible preprocessing.',
        icon: Database,
        accent: '#59171B',
        tint: '#FDF3E8',
        artifactCount: datasets.length,
        artifactUnit: datasets.length === 1 ? 'dataset' : 'datasets',
      },
      {
        id: 'predictive_causal',
        number: '02',
        stageTag: 'Stage 02',
        name: 'Predictive and Causal Intelligence',
        description:
          'Train leak-free classification and regression baselines explicitly separated from interventional causal claims.',
        icon: BrainCircuit,
        accent: '#4C3B78',
        tint: '#F3F0FA',
        artifactCount: models.length,
        artifactUnit: models.length === 1 ? 'model' : 'models',
      },
      {
        id: 'causal_discovery_identification',
        number: '03',
        stageTag: 'Stages 03–04',
        name: 'Causal Discovery and Identification',
        description:
          'Discover candidate causal structures with domain priors and verify backdoor, frontdoor, and IV identifiability.',
        icon: Network,
        accent: '#7A2227',
        tint: '#FCF2EE',
        artifactCount: discoveryResults.length + identificationResults.length,
        artifactUnit:
          discoveryResults.length + identificationResults.length === 1 ? 'artifact' : 'artifacts',
      },
      {
        id: 'effect_counterfactuals',
        number: '04',
        stageTag: 'Stage 05',
        name: 'Effect Estimation and Counterfactual Analysis',
        description:
          'Estimate population effects (ATE/ATT), fit Structural Causal Models, and evaluate do-interventions and counterfactuals.',
        icon: Scale,
        accent: '#1A6852',
        tint: '#EBF6F2',
        artifactCount: estimationResults.length + scms.length + counterfactualRuns.length,
        artifactUnit:
          estimationResults.length + scms.length + counterfactualRuns.length === 1
            ? 'analysis'
            : 'analyses',
      },
      {
        id: 'explainability_reliability',
        number: '05',
        stageTag: 'Stage 06',
        name: 'Explainability and Reliability',
        description:
          'Inspect separated predictive attributions and causal pathways alongside calibration, uncertainty, and shift diagnostics.',
        icon: Sparkles,
        accent: '#0F6B6B',
        tint: '#EDF7F7',
        artifactCount: explanationHistory.length + reliabilityHistory.length,
        artifactUnit:
          explanationHistory.length + reliabilityHistory.length === 1 ? 'audit' : 'audits',
      },
      {
        id: 'evidence_robustness',
        number: '06',
        stageTag: 'Stage 06',
        name: 'Evidence and Robustness',
        description:
          'Stress-test causal conclusions via refutation checks, E-values, Rosenbaum bounds, and estimator stability.',
        icon: ShieldCheck,
        accent: '#9A5A12',
        tint: '#FCF4E4',
        artifactCount: evidenceHistory.length,
        artifactUnit: evidenceHistory.length === 1 ? 'check' : 'checks',
      },
      {
        id: 'decision_recommendations',
        number: '07',
        stageTag: 'Stage 06',
        name: 'Decision Intelligence and Recommendations',
        description:
          'Compare intervention alternatives under explicit costs and constraints, enforce abstention gates, and issue recommendations.',
        icon: CheckCircle2,
        accent: '#8E1F34',
        tint: '#FCF0F3',
        artifactCount:
          decisionHistory.length + abstentionHistory.length + recommendationHistory.length,
        artifactUnit:
          decisionHistory.length + abstentionHistory.length + recommendationHistory.length === 1
            ? 'record'
            : 'records',
      },
      {
        id: 'monitoring_feedback',
        number: '08',
        stageTag: 'Stage 06 → 01',
        name: 'Monitoring and Human Feedback',
        description:
          'Record immutable human reviews, monitor post-decision outcomes and drift, and trigger human-approved reassessments.',
        icon: ClipboardCheck,
        accent: '#6B3A2C',
        tint: '#F8F1EC',
        artifactCount: feedbackList.length + monitoringAlerts.length + monitoringEvents.length,
        artifactUnit:
          feedbackList.length + monitoringAlerts.length + monitoringEvents.length === 1
            ? 'event'
            : 'events',
      },
    ],
    [
      datasets.length,
      models.length,
      discoveryResults.length,
      identificationResults.length,
      estimationResults.length,
      scms.length,
      counterfactualRuns.length,
      explanationHistory.length,
      reliabilityHistory.length,
      evidenceHistory.length,
      decisionHistory.length,
      abstentionHistory.length,
      recommendationHistory.length,
      feedbackList.length,
      monitoringAlerts.length,
      monitoringEvents.length,
    ]
  );

  const activeWorkspaceCount = workspaces.filter((w) => w.artifactCount > 0).length;

  const primaryNextAction: {
    label: string;
    target: NavPageId;
    subTab?: string;
    helper: string;
  } =
    datasets.length === 0
      ? {
          label: 'Upload a Dataset',
          target: 'data_intelligence',
          helper:
            'Start by uploading a dataset to explore causal structure, interventions, and reliable decisions.',
        }
      : discoveryResults.length === 0
        ? {
            label: 'Discover Causal Structure',
            target: 'causal_discovery_identification',
            subTab: 'discovery',
            helper:
              'Your dataset is ready. Explore candidate causal graphs or build a predictive baseline.',
          }
        : estimationResults.length === 0
          ? {
              label: 'Estimate Causal Effects',
              target: 'effect_counterfactuals',
              subTab: 'estimation',
              helper:
                'Continue from your candidate graph to identify and estimate causal effects.',
            }
          : {
              label: 'Review Decisions & Recommendations',
              target: 'decision_recommendations',
              subTab: 'decisions',
              helper:
                'Compare intervention options, evaluate safety gates, or review recent recommendations.',
            };

  const handleScrollToWorkspaces = () => {
    const el = document.getElementById('cif-dashboard-workspaces');
    el?.scrollIntoView({ behavior: effectiveReducedMotion ? 'auto' : 'smooth', block: 'start' });
  };

  return (
    <div className="cif-dash-minimal">
      {/* 1. Full-Viewport Dark Burgundy Opening Hero */}
      <section
        className="cif-hero cif-hero-fullscreen"
        aria-label="Causal Intelligence Framework Welcome"
      >
        <span className="cif-obs-reticle tl" aria-hidden="true" />
        <span className="cif-obs-reticle tr" aria-hidden="true" />
        <span className="cif-obs-reticle bl" aria-hidden="true" />
        <span className="cif-obs-reticle br" aria-hidden="true" />

        <div className="cif-hero-minimal-grid">
          <div className="cif-hero-copy">
            <div className="cif-hero-kicker">
              <span>Decision Science Platform</span>
              <span className="cif-hero-kicker-sep" aria-hidden="true">
                /
              </span>
              <span>{selectedDomain}</span>
            </div>
            <h2>KARANBODH</h2>
            <p className="cif-hero-framework">CIF — Causal Intelligence Framework</p>
            <p className="cif-hero-tagline">
              Beyond prediction. Towards understanding causes, interventions and reliable decisions.
            </p>
            <p className="cif-hero-sub">{primaryNextAction.helper}</p>

            <div className="cif-hero-actions">
              {auth?.auth_mode === 'rbac' && auth.role === 'public_viewer' ? (
                <>
                  {auth.public_registration_enabled !== false ? (
                    <button
                      type="button"
                      className="cif-btn-blush"
                      onClick={() => onNavigate('signup')}
                    >
                      <UserPlus size={14} aria-hidden="true" />
                      <span>Create Free Workspace</span>
                    </button>
                  ) : (
                    <button
                      type="button"
                      className="cif-btn-blush"
                      onClick={handleScrollToWorkspaces}
                    >
                      <ArrowRight size={14} aria-hidden="true" />
                      <span>Explore Workspaces</span>
                    </button>
                  )}
                  {onOpenAuthModal && (
                    <button
                      type="button"
                      className="cif-btn-hero-ghost"
                      onClick={onOpenAuthModal}
                    >
                      <ArrowRight size={14} aria-hidden="true" />
                      <span>Sign In</span>
                    </button>
                  )}
                </>
              ) : (
                <>
                  <button
                    type="button"
                    className="cif-btn-blush"
                    onClick={() => onNavigate(primaryNextAction.target, primaryNextAction.subTab)}
                  >
                    {datasets.length === 0 ? (
                      <Upload size={14} aria-hidden="true" />
                    ) : (
                      <ArrowRight size={14} aria-hidden="true" />
                    )}
                    <span>{primaryNextAction.label}</span>
                  </button>

                  {datasets.length > 0 ? (
                    <button
                      type="button"
                      className="cif-btn-hero-ghost"
                      onClick={() => onNavigate('data_intelligence')}
                    >
                      <Upload size={14} aria-hidden="true" />
                      <span>Upload Dataset</span>
                    </button>
                  ) : (
                    <button
                      type="button"
                      className="cif-btn-hero-ghost"
                      onClick={() => onNavigate('pipeline')}
                    >
                      <GitBranch size={14} aria-hidden="true" />
                      <span>Inspect 6-Stage Map</span>
                    </button>
                  )}
                </>
              )}
            </div>

            {!auth?.authenticated && auth?.public_registration_enabled !== false && (
              <div className="cif-hero-register-cta">
                <span>New to KARANBODH?</span>
                <button
                  type="button"
                  className="cif-hero-register-link"
                  onClick={() => onNavigate('signup')}
                >
                  Create your account
                </button>
              </div>
            )}
          </div>

          <div
            className="cif-hero-emblem"
            data-testid="hero-cif-logo"
            data-reduced-motion={effectiveReducedMotion ? 'true' : 'false'}
            aria-hidden="true"
          >
            <div className="cif-hero-logo-stage">
              <CifAnimatedLogoSvg
                activeStepIndex="all"
                reducedMotion={effectiveReducedMotion}
                syncToSharedTimeline
              />
            </div>
            <div className="cif-hero-constellation-caption">
              {activeWorkspaceCount > 0
                ? `KARANBODH · ${activeWorkspaceCount}/8 Active Workspaces`
                : 'KARANBODH · Awaiting Dataset'}
            </div>
          </div>
        </div>

        <button
          type="button"
          className="cif-hero-scroll-cue"
          onClick={handleScrollToWorkspaces}
          aria-label="Scroll to CIF Workspaces"
        >
          <span>Explore Workspaces</span>
          <ChevronDown size={14} className="cif-hero-scroll-chevron" aria-hidden="true" />
        </button>
      </section>

      {/* 2. Eight CIF Capability Workspaces — First and Only Main Content Section Below Hero */}
      <section
        id="cif-dashboard-workspaces"
        className="cif-workspaces-section"
        aria-label="CIF Capability Workspaces"
      >
        <div className="cif-workspaces-inner">
          <header className="cif-workspaces-header">
            <div>
              <div className="cif-band-eyebrow">KARANBODH · CIF Modules 01–08</div>
              <h3 className="cif-workspaces-title">Eight Capability Workspaces</h3>
            </div>
            <p className="cif-workspaces-subtitle">
              Select a workspace to launch its analytical module across the 15-stage causal intelligence pipeline.
            </p>
          </header>

          <div className="cif-workspaces-grid">
            {workspaces.map((ws) => {
              const Icon = ws.icon;
              const cardStyle = {
                '--ws-accent': ws.accent,
                '--ws-tint': ws.tint,
              } as CSSProperties;

              return (
                <button
                  key={ws.id}
                  type="button"
                  className="cif-workspace-card"
                  style={cardStyle}
                  onClick={() => onNavigate(ws.id)}
                >
                  <div className="cif-workspace-card-top">
                    <span className="cif-workspace-icon-box" aria-hidden="true">
                      <Icon size={18} />
                    </span>
                    <div className="cif-workspace-meta-col">
                      <span className="cif-workspace-number">{ws.number}</span>
                      <span className="cif-workspace-stage">{ws.stageTag}</span>
                    </div>
                  </div>

                  <div className="cif-workspace-card-body">
                    <h4>{ws.name}</h4>
                    <p>{ws.description}</p>
                  </div>

                  <div className="cif-workspace-card-footer">
                    <span className="cif-workspace-open">
                      Open Workspace <ArrowRight size={13} aria-hidden="true" />
                    </span>
                    {ws.artifactCount > 0 && (
                      <span className="cif-workspace-count">
                        {ws.artifactCount} {ws.artifactUnit}
                      </span>
                    )}
                  </div>
                </button>
              );
            })}
          </div>
        </div>
      </section>
    </div>
  );
}
