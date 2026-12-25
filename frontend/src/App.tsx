import { lazy, Suspense, useCallback, useEffect, useState } from 'react';
import { AuthModal } from './components/AuthModal';
import { CapabilityWorkspaceShell } from './components/CapabilityWorkspaceShell';
import { PersistentCifLogo } from './components/CifAnimatedLogo';
import { Layout, type ApiErrorKind } from './components/Layout';
import { detectReducedMotion, WelcomeSplash } from './components/WelcomeSplash';
import { DashboardPage, type NavPageId } from './pages/DashboardPage';

const AbstentionPage = lazy(() =>
  import('./pages/AbstentionPage').then((m) => ({ default: m.AbstentionPage }))
);
const AccessGovernancePage = lazy(() =>
  import('./pages/AccessGovernancePage').then((m) => ({ default: m.AccessGovernancePage }))
);
const AccountSecurityPage = lazy(() =>
  import('./pages/AccountSecurityPage').then((m) => ({ default: m.AccountSecurityPage }))
);
const CausalDiscoveryPage = lazy(() =>
  import('./pages/CausalDiscoveryPage').then((m) => ({ default: m.CausalDiscoveryPage }))
);
const CausalEstimationPage = lazy(() =>
  import('./pages/CausalEstimationPage').then((m) => ({ default: m.CausalEstimationPage }))
);
const CausalIdentificationPage = lazy(() =>
  import('./pages/CausalIdentificationPage').then((m) => ({ default: m.CausalIdentificationPage }))
);
const CounterfactualPage = lazy(() =>
  import('./pages/CounterfactualPage').then((m) => ({ default: m.CounterfactualPage }))
);
const DatasetsPage = lazy(() =>
  import('./pages/DatasetsPage').then((m) => ({ default: m.DatasetsPage }))
);
const DecisionPage = lazy(() =>
  import('./pages/DecisionPage').then((m) => ({ default: m.DecisionPage }))
);
const DomainsPage = lazy(() =>
  import('./pages/DomainsPage').then((m) => ({ default: m.DomainsPage }))
);
const EvidencePage = lazy(() =>
  import('./pages/EvidencePage').then((m) => ({ default: m.EvidencePage }))
);
const ExperimentsPage = lazy(() =>
  import('./pages/ExperimentsPage').then((m) => ({ default: m.ExperimentsPage }))
);
const ExplainabilityPage = lazy(() =>
  import('./pages/ExplainabilityPage').then((m) => ({ default: m.ExplainabilityPage }))
);
const ForgotPasswordPage = lazy(() =>
  import('./pages/ForgotPasswordPage').then((m) => ({ default: m.ForgotPasswordPage }))
);
const MonitoringPage = lazy(() =>
  import('./pages/MonitoringPage').then((m) => ({ default: m.MonitoringPage }))
);
const PersonalResultsPage = lazy(() =>
  import('./pages/PersonalResultsPage').then((m) => ({ default: m.PersonalResultsPage }))
);
const PipelineArchitecturePage = lazy(() =>
  import('./pages/PipelineArchitecturePage').then((m) => ({ default: m.PipelineArchitecturePage }))
);
const PredictivePage = lazy(() =>
  import('./pages/PredictivePage').then((m) => ({ default: m.PredictivePage }))
);
const ProjectOverviewPage = lazy(() =>
  import('./pages/ProjectOverviewPage').then((m) => ({ default: m.ProjectOverviewPage }))
);
const RecommendationsPage = lazy(() =>
  import('./pages/RecommendationsPage').then((m) => ({ default: m.RecommendationsPage }))
);
const ReliabilityPage = lazy(() =>
  import('./pages/ReliabilityPage').then((m) => ({ default: m.ReliabilityPage }))
);
const SignUpPage = lazy(() =>
  import('./pages/SignUpPage').then((m) => ({ default: m.SignUpPage }))
);
const SystemStatusPage = lazy(() =>
  import('./pages/SystemStatusPage').then((m) => ({ default: m.SystemStatusPage }))
);
import { CIFApiError, cifApi } from './services/api';
import type {
  AbstentionSummary,
  AlgorithmDescriptor,
  AuthMeResponse,
  BackendModuleDescriptor,
  CounterfactualRunSummary,
  DatasetMetadata,
  DecisionGateDescriptor,
  DecisionMethodDescriptor,
  DecisionSummary,
  DiscoveryAlgorithmDescriptor,
  DiscoveryJobStatus,
  DiscoveryResultRecord,
  DomainAdapterSummary,
  DomainType,
  EstimationResultRecord,
  EstimatorDescriptor,
  EvidenceMethodDescriptor,
  EvidenceSummary,
  ExperimentRecord,
  ExplainabilityMethodDescriptor,
  ExplanationSummary,
  HealthResponse,
  HumanFeedbackRecord,
  IdentificationMethodDescriptor,
  IdentificationResultRecord,
  MonitoringAlertRecord,
  MonitoringRunResultRecord,
  PipelineStageDescriptor,
  RecommendationSummary,
  ReliabilityMethodDescriptor,
  ReliabilitySummary,
  SCMMethodDescriptor,
  SCMModelRecord,
  StagedDiscoveryConstraintDraft,
  TrainedModelMetadata,
  TrainingJobStatus,
} from './types/cif';

export const WELCOME_SESSION_KEY = 'cif_welcome_seen';
export const WELCOME_REPLAY_EVENT = 'cif:replay-welcome';

function getNavigationEntryType(): string | undefined {
  if (typeof window === 'undefined' || typeof window.performance === 'undefined') {
    return undefined;
  }
  try {
    const entries = window.performance.getEntriesByType?.('navigation');
    if (entries && entries.length > 0) {
      return (entries[0] as PerformanceNavigationTiming).type;
    }
  } catch {
    // Ignore unsupported performance navigation APIs
  }
  return undefined;
}

export function shouldShowWelcomeInitially(): boolean {
  if (typeof window === 'undefined') return false;

  try {
    const params = new URLSearchParams(window.location.search);
    const welcomeParam = params.get('welcome')?.toLowerCase();
    const replayParam = params.get('replayWelcome')?.toLowerCase();
    const skipParam = params.get('skipWelcome')?.toLowerCase();

    if (
      skipParam === '1' ||
      skipParam === 'true' ||
      welcomeParam === '0' ||
      welcomeParam === 'false'
    ) {
      return false;
    }

    if (
      welcomeParam === '1' ||
      welcomeParam === 'true' ||
      replayParam === '1' ||
      replayParam === 'true'
    ) {
      try {
        window.sessionStorage.removeItem(WELCOME_SESSION_KEY);
      } catch {
        // Ignore storage restrictions
      }
      return true;
    }
  } catch {
    // Ignore malformed query string
  }

  // Treat an explicit full browser reload as a fresh application launch so
  // stale sessionStorage from an earlier tab visit never permanently hides the splash.
  if (getNavigationEntryType() === 'reload') {
    try {
      window.sessionStorage.removeItem(WELCOME_SESSION_KEY);
    } catch {
      // Ignore storage restrictions
    }
    return true;
  }

  try {
    return window.sessionStorage.getItem(WELCOME_SESSION_KEY) !== '1';
  } catch {
    return true;
  }
}

const COLD_START_WAKEUP_MESSAGE =
  'The CIF analytical backend is currently waking up or temporarily unreachable. On cloud demonstration deployments this can take 30–50 seconds after inactivity—please wait a moment and click Retry Connection.';

function classifyBackendError(
  err: unknown,
  healthOnline: boolean
): { kind: ApiErrorKind; message: string } {
  if (err instanceof CIFApiError) {
    if (err.status === 404) {
      return {
        kind: 'routing',
        message:
          'The CIF API endpoint returned HTTP 404 (Not Found). This usually indicates an API routing or reverse-proxy misconfiguration rather than a sleeping backend.',
      };
    }
    if (err.status === 401 || err.status === 403) {
      return {
        kind: 'access_policy',
        message: healthOnline
          ? 'The CIF backend is online, but public read-only catalog access is currently restricted by server authentication policy. Sign in with an authorized account to continue.'
          : `The CIF backend restricted access under server authentication policy (HTTP ${err.status}). Sign in with an authorized account to continue.`,
      };
    }
    if (err.status === 0 || err.status === 502 || err.status === 503 || err.status === 504) {
      return {
        kind: 'offline',
        message: COLD_START_WAKEUP_MESSAGE,
      };
    }
    if (err.status >= 500) {
      return {
        kind: 'server_error',
        message: `The CIF backend returned a service error (HTTP ${err.status}). Please wait a moment and click Retry Connection.`,
      };
    }
  }
  return {
    kind: 'offline',
    message: COLD_START_WAKEUP_MESSAGE,
  };
}

function getInitialPageFromLocation(): NavPageId {
  if (typeof window === 'undefined') return 'dashboard';
  const normalized = window.location.pathname.replace(/\/+$/, '').toLowerCase();
  if (normalized === '/signup' || normalized === '/register') return 'signup';
  if (normalized === '/forgot-password' || normalized === '/reset-password') return 'forgot_password';
  return 'dashboard';
}

export interface AppProps {
  initialSkipWelcome?: boolean;
}

export function App({ initialSkipWelcome = false }: AppProps = {}) {
  const initialRoutePage = getInitialPageFromLocation();
  const skipSplash = initialSkipWelcome || initialRoutePage !== 'dashboard';
  const [showWelcome, setShowWelcome] = useState<boolean>(() =>
    skipSplash ? false : shouldShowWelcomeInitially()
  );
  const [logoMode, setLogoMode] = useState<'splash' | 'docked'>(() =>
    (skipSplash ? false : shouldShowWelcomeInitially()) ? 'splash' : 'docked'
  );
  const [splashStepIndex, setSplashStepIndex] = useState<number>(0);
  const [reducedMotion, setReducedMotion] = useState<boolean>(() => detectReducedMotion());
  const [welcomeReplayKey, setWelcomeReplayKey] = useState<number>(0);

  const [activePage, setActivePage] = useState<NavPageId>(initialRoutePage);
  const [discoveryTab, setDiscoveryTab] = useState<string>('discovery');
  const [effectTab, setEffectTab] = useState<string>('estimation');
  const [explainTab, setExplainTab] = useState<string>('explainability');
  const [decisionTab, setDecisionTab] = useState<string>('decisions');

  const [selectedDomain, setSelectedDomain] = useState<DomainType>('healthcare');
  const [initialLoading, setInitialLoading] = useState<boolean>(true);
  const [auth, setAuth] = useState<AuthMeResponse | null>(null);
  const [authModalOpen, setAuthModalOpen] = useState<boolean>(false);
  const [passwordResetToken, setPasswordResetToken] = useState<string>('');

  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [stages, setStages] = useState<PipelineStageDescriptor[]>([]);
  const [modules, setModules] = useState<BackendModuleDescriptor[]>([]);
  const [domains, setDomains] = useState<DomainAdapterSummary[]>([]);
  const [datasets, setDatasets] = useState<DatasetMetadata[]>([]);
  const [experiments, setExperiments] = useState<ExperimentRecord[]>([]);

  const [algorithms, setAlgorithms] = useState<AlgorithmDescriptor[]>([]);
  const [models, setModels] = useState<TrainedModelMetadata[]>([]);
  const [jobs, setJobs] = useState<TrainingJobStatus[]>([]);

  const [discoveryAlgorithms, setDiscoveryAlgorithms] = useState<DiscoveryAlgorithmDescriptor[]>([]);
  const [discoveryResults, setDiscoveryResults] = useState<DiscoveryResultRecord[]>([]);
  const [discoveryJobs, setDiscoveryJobs] = useState<DiscoveryJobStatus[]>([]);

  const [identificationMethods, setIdentificationMethods] = useState<IdentificationMethodDescriptor[]>([]);
  const [identificationResults, setIdentificationResults] = useState<IdentificationResultRecord[]>([]);
  const [effectEstimators, setEffectEstimators] = useState<EstimatorDescriptor[]>([]);
  const [estimationResults, setEstimationResults] = useState<EstimationResultRecord[]>([]);

  const [scmMethods, setScmMethods] = useState<SCMMethodDescriptor[]>([]);
  const [scms, setScms] = useState<SCMModelRecord[]>([]);
  const [counterfactualRuns, setCounterfactualRuns] = useState<CounterfactualRunSummary[]>([]);

  const [explainabilityMethods, setExplainabilityMethods] = useState<
    ExplainabilityMethodDescriptor[]
  >([]);
  const [explanationHistory, setExplanationHistory] = useState<ExplanationSummary[]>([]);

  const [reliabilityMethods, setReliabilityMethods] = useState<ReliabilityMethodDescriptor[]>([]);
  const [reliabilityHistory, setReliabilityHistory] = useState<ReliabilitySummary[]>([]);

  const [evidenceMethods, setEvidenceMethods] = useState<EvidenceMethodDescriptor[]>([]);
  const [evidenceHistory, setEvidenceHistory] = useState<EvidenceSummary[]>([]);

  const [decisionMethods, setDecisionMethods] = useState<DecisionMethodDescriptor[]>([]);
  const [decisionHistory, setDecisionHistory] = useState<DecisionSummary[]>([]);
  const [abstentionGates, setAbstentionGates] = useState<DecisionGateDescriptor[]>([]);
  const [abstentionHistory, setAbstentionHistory] = useState<AbstentionSummary[]>([]);
  const [recommendationHistory, setRecommendationHistory] = useState<RecommendationSummary[]>([]);
  const [feedbackList, setFeedbackList] = useState<HumanFeedbackRecord[]>([]);
  const [monitoringAlerts, setMonitoringAlerts] = useState<MonitoringAlertRecord[]>([]);
  const [monitoringEvents, setMonitoringEvents] = useState<MonitoringRunResultRecord[]>([]);

  const [apiError, setApiError] = useState<string | null>(null);
  const [apiErrorKind, setApiErrorKind] = useState<ApiErrorKind | null>(null);
  const [successNotice, setSuccessNotice] = useState<string | null>(null);

  useEffect(() => {
    if (typeof window === 'undefined' || typeof window.matchMedia !== 'function') return;
    const mq = window.matchMedia('(prefers-reduced-motion: reduce)');
    const onChange = (e: MediaQueryListEvent) => setReducedMotion(e.matches);
    setReducedMotion(mq.matches);
    mq.addEventListener?.('change', onChange);
    return () => mq.removeEventListener?.('change', onChange);
  }, []);

  const handleWelcomeBeginExit = useCallback(() => {
    setLogoMode('docked');
  }, []);

  const handleWelcomeComplete = useCallback(() => {
    try {
      window.sessionStorage.setItem(WELCOME_SESSION_KEY, '1');
    } catch {
      // Ignore storage access restrictions
    }
    setLogoMode('docked');
    setShowWelcome(false);
  }, []);

  const handleWelcomeError = useCallback(() => {
    // Close gracefully without marking the intro as seen so a transient render
    // fault never permanently suppresses the welcome splash in sessionStorage.
    setLogoMode('docked');
    setShowWelcome(false);
  }, []);

  const handleReplayWelcome = useCallback(() => {
    try {
      window.sessionStorage.removeItem(WELCOME_SESSION_KEY);
    } catch {
      // Ignore storage access restrictions
    }
    setSplashStepIndex(0);
    setLogoMode('splash');
    setWelcomeReplayKey((k) => k + 1);
    setShowWelcome(true);
  }, []);

  useEffect(() => {
    if (typeof window === 'undefined') return;
    try {
      const params = new URLSearchParams(window.location.search);
      const token = params.get('reset_token')?.trim();
      if (token) {
        setPasswordResetToken(token);
        setActivePage('forgot_password');
        setShowWelcome(false);
        setLogoMode('docked');
        params.delete('reset_token');
        const nextQuery = params.toString();
        const cleanUrl = `${window.location.pathname}${nextQuery ? `?${nextQuery}` : ''}${window.location.hash}`;
        window.history.replaceState({}, document.title, cleanUrl);
      }
    } catch {
      // Ignore malformed query string
    }
  }, []);

  useEffect(() => {
    if (typeof window === 'undefined') return;
    const win = window as Window & { __CIF_REPLAY_WELCOME__?: () => void };
    win.__CIF_REPLAY_WELCOME__ = handleReplayWelcome;
    const onReplayEvent = () => handleReplayWelcome();
    window.addEventListener(WELCOME_REPLAY_EVENT, onReplayEvent);
    return () => {
      window.removeEventListener(WELCOME_REPLAY_EVENT, onReplayEvent);
      if (win.__CIF_REPLAY_WELCOME__ === handleReplayWelcome) {
        delete win.__CIF_REPLAY_WELCOME__;
      }
    };
  }, [handleReplayWelcome]);

  const handleNavigate = useCallback((page: NavPageId, subTab?: string) => {
    setActivePage(page);
    if (subTab) {
      if (page === 'causal_discovery_identification') setDiscoveryTab(subTab);
      if (page === 'effect_counterfactuals') setEffectTab(subTab);
      if (page === 'explainability_reliability') setExplainTab(subTab);
      if (page === 'decision_recommendations') setDecisionTab(subTab);
    }
  }, []);

  const loadBackendData = useCallback(async () => {
    try {
      const authRes = await cifApi.getAuthMe().catch(() => null);
      if (authRes && typeof authRes.role === 'string') {
        setAuth(authRes);
        cifApi.setCsrfToken(authRes.csrf_token ?? null);
      }
      const isPublicRbac = authRes?.auth_mode === 'rbac' && authRes.role === 'public_viewer';

      const healthRes = await cifApi.getHealth();
      setHealth(healthRes);

      let catalogErr: unknown = null;
      const captureCatalogError = <T,>(fallback: T) => (err: unknown): T => {
        if (err instanceof CIFApiError && (err.status === 401 || err.status === 403 || err.status === 404 || (err.status >= 500 && err.status !== 502 && err.status !== 503 && err.status !== 504))) {
          if (catalogErr === null) {
            catalogErr = err;
          }
          return fallback;
        }
        throw err;
      };

      const [
        stagesRes,
        modulesRes,
        domainsRes,
        datasetsRes,
        experimentsRes,
      ] = await Promise.all([
        cifApi.getPipelineStages().catch(captureCatalogError<PipelineStageDescriptor[]>([])),
        cifApi.getBackendModules().catch(captureCatalogError<BackendModuleDescriptor[]>([])),
        cifApi.getDomains().catch(captureCatalogError<DomainAdapterSummary[]>([])),
        cifApi.getDatasets().catch(captureCatalogError<DatasetMetadata[]>([])),
        cifApi.getExperiments().catch(captureCatalogError<ExperimentRecord[]>([])),
      ]);

      setStages(stagesRes);
      setModules(modulesRes);
      setDomains(domainsRes);
      setDatasets(datasetsRes);
      setExperiments(experimentsRes);
      if (catalogErr !== null) {
        const classified = classifyBackendError(catalogErr, true);
        setApiError(classified.message);
        setApiErrorKind(classified.kind);
      } else {
        setApiError(null);
        setApiErrorKind(null);
      }

      const [
        algosRes,
        modelsRes,
        jobsRes,
        cdAlgosRes,
        cdResultsRes,
        cdJobsRes,
        idMethodsRes,
        idResultsRes,
        estListRes,
        estResultsRes,
        scmMethodsRes,
        scmsRes,
        cfRunsRes,
        expMethodsRes,
        expResultsRes,
        relMethodsRes,
        relResultsRes,
        evMethodsRes,
        evResultsRes,
        decMethodsRes,
        decResultsRes,
        absGatesRes,
        absResultsRes,
        recResultsRes,
        fbRes,
        alertsRes,
        eventsRes,
      ] = await Promise.all([
        cifApi.getPredictiveAlgorithms().catch(() => []),
        cifApi.getPredictiveModels().catch(() => []),
        cifApi.getTrainingJobs().catch(() => []),
        cifApi.getDiscoveryAlgorithms().catch(() => []),
        cifApi.getDiscoveryResults().catch(() => []),
        cifApi.getDiscoveryJobs().catch(() => []),
        cifApi.getIdentificationMethods().catch(() => []),
        cifApi.getIdentificationResults().catch(() => []),
        cifApi.getEffectEstimators().catch(() => []),
        cifApi.getEstimationResults().catch(() => []),
        cifApi.getSCMMethods().catch(() => []),
        cifApi.getSCMs().catch(() => []),
        cifApi.getCounterfactualRuns().catch(() => []),
        cifApi.getExplainabilityMethods().catch(() => []),
        cifApi.getExplanationResults().catch(() => []),
        cifApi.getReliabilityMethods().catch(() => []),
        cifApi.getReliabilityResults().catch(() => []),
        cifApi.getEvidenceMethods().catch(() => []),
        cifApi.getEvidenceResults().catch(() => []),
        cifApi.getDecisionMethods().catch(() => []),
        cifApi.getDecisionResults().catch(() => []),
        cifApi.getAbstentionGates().catch(() => []),
        cifApi.getAbstentionResults().catch(() => []),
        cifApi.getRecommendationResults().catch(() => []),
        isPublicRbac ? Promise.resolve([]) : cifApi.getHumanFeedback().catch(() => []),
        isPublicRbac ? Promise.resolve([]) : cifApi.getMonitoringAlerts().catch(() => []),
        isPublicRbac ? Promise.resolve([]) : cifApi.getMonitoringEvents().catch(() => []),
      ]);
      setAlgorithms(algosRes);
      setModels(modelsRes);
      setJobs(jobsRes);
      setDiscoveryAlgorithms(cdAlgosRes);
      setDiscoveryResults(cdResultsRes);
      setDiscoveryJobs(cdJobsRes);
      setIdentificationMethods(idMethodsRes);
      setIdentificationResults(idResultsRes);
      setEffectEstimators(estListRes);
      setEstimationResults(estResultsRes);
      setScmMethods(scmMethodsRes);
      setScms(scmsRes);
      setCounterfactualRuns(cfRunsRes);
      setExplainabilityMethods(expMethodsRes);
      setExplanationHistory(expResultsRes);
      setReliabilityMethods(relMethodsRes);
      setReliabilityHistory(relResultsRes);
      setEvidenceMethods(evMethodsRes);
      setEvidenceHistory(evResultsRes);
      setDecisionMethods(decMethodsRes);
      setDecisionHistory(decResultsRes);
      setAbstentionGates(absGatesRes);
      setAbstentionHistory(absResultsRes);
      setRecommendationHistory(recResultsRes);
      setFeedbackList(fbRes);
      setMonitoringAlerts(alertsRes);
      setMonitoringEvents(eventsRes);
    } catch (err) {
      setHealth(null);
      const classified = classifyBackendError(err, false);
      setApiError(classified.message);
      setApiErrorKind(classified.kind);
    } finally {
      setInitialLoading(false);
    }
  }, []);

  useEffect(() => {
    void loadBackendData();
  }, [loadBackendData]);

  const refreshDatasets = useCallback(async () => {
    const [updated, authRes] = await Promise.all([
      cifApi.getDatasets(),
      cifApi.getAuthMe().catch(() => null),
    ]);
    setDatasets(updated);
    if (authRes && typeof authRes.role === 'string') {
      setAuth(authRes);
    }
  }, []);

  const refreshExperiments = useCallback(async () => {
    const updated = await cifApi.getExperiments();
    setExperiments(updated);
  }, []);

  const refreshPredictive = useCallback(async () => {
    const [modelsRes, jobsRes] = await Promise.all([
      cifApi.getPredictiveModels().catch(() => []),
      cifApi.getTrainingJobs().catch(() => []),
    ]);
    setModels(modelsRes);
    setJobs(jobsRes);
  }, []);

  const [preferredIdentificationId, setPreferredIdentificationId] = useState<string | null>(null);
  const [stagedDiscoveryDraft, setStagedDiscoveryDraft] =
    useState<StagedDiscoveryConstraintDraft | null>(null);

  const refreshDiscovery = useCallback(async (latest?: DiscoveryResultRecord) => {
    if (latest) {
      setDiscoveryResults((prev) =>
        prev.some((r) => r.result_id === latest.result_id) ? prev : [...prev, latest]
      );
    }
    const [resultsRes, jobsRes] = await Promise.all([
      cifApi.getDiscoveryResults().catch(() => null),
      cifApi.getDiscoveryJobs().catch(() => null),
    ]);
    if (resultsRes !== null) setDiscoveryResults(resultsRes);
    if (jobsRes !== null) setDiscoveryJobs(jobsRes);
  }, []);

  const refreshIdentification = useCallback(async (latest?: IdentificationResultRecord) => {
    if (latest) {
      setIdentificationResults((prev) =>
        prev.some((r) => r.identification_id === latest.identification_id)
          ? prev
          : [...prev, latest]
      );
      setPreferredIdentificationId(latest.identification_id);
    }
    const updated = await cifApi.getIdentificationResults().catch(() => null);
    if (updated !== null) setIdentificationResults(updated);
  }, []);

  const refreshEstimation = useCallback(async (latest?: EstimationResultRecord) => {
    if (latest) {
      setEstimationResults((prev) =>
        prev.some((r) => r.estimation_id === latest.estimation_id) ? prev : [...prev, latest]
      );
    }
    const updated = await cifApi.getEstimationResults().catch(() => null);
    if (updated !== null) setEstimationResults(updated);
  }, []);

  const refreshCounterfactuals = useCallback(async () => {
    const [scmsRes, runsRes] = await Promise.all([
      cifApi.getSCMs().catch(() => null),
      cifApi.getCounterfactualRuns().catch(() => null),
    ]);
    if (scmsRes !== null) setScms(scmsRes);
    if (runsRes !== null) setCounterfactualRuns(runsRes);
  }, []);

  // Re-sync persisted Stage 4 / 6 / 7 / 8 artifacts whenever entering causal workspaces
  useEffect(() => {
    if (activePage === 'causal_discovery_identification') {
      void refreshDiscovery();
      void refreshIdentification();
    } else if (activePage === 'effect_counterfactuals') {
      void refreshDiscovery();
      void refreshIdentification();
      void refreshEstimation();
      void refreshCounterfactuals();
    }
  }, [
    activePage,
    discoveryTab,
    effectTab,
    refreshDiscovery,
    refreshIdentification,
    refreshEstimation,
    refreshCounterfactuals,
  ]);

  const refreshExplainability = useCallback(async () => {
    const updated = await cifApi.getExplanationResults().catch(() => []);
    setExplanationHistory(updated);
  }, []);

  const refreshReliability = useCallback(async () => {
    const updated = await cifApi.getReliabilityResults().catch(() => []);
    setReliabilityHistory(updated);
  }, []);

  const refreshEvidence = useCallback(async () => {
    const updated = await cifApi.getEvidenceResults().catch(() => []);
    setEvidenceHistory(updated);
  }, []);

  const refreshDecisions = useCallback(async () => {
    const updated = await cifApi.getDecisionResults().catch(() => []);
    setDecisionHistory(updated);
  }, []);

  const refreshAbstention = useCallback(async () => {
    const updated = await cifApi.getAbstentionResults().catch(() => []);
    setAbstentionHistory(updated);
  }, []);

  const refreshRecommendations = useCallback(async () => {
    const updated = await cifApi.getRecommendationResults().catch(() => []);
    setRecommendationHistory(updated);
  }, []);

  const refreshMonitoring = useCallback(async () => {
    const [fbRes, alertsRes, eventsRes, recsRes] = await Promise.all([
      cifApi.getHumanFeedback().catch(() => []),
      cifApi.getMonitoringAlerts().catch(() => []),
      cifApi.getMonitoringEvents().catch(() => []),
      cifApi.getRecommendationResults().catch(() => []),
    ]);
    setFeedbackList(fbRes);
    setMonitoringAlerts(alertsRes);
    setMonitoringEvents(eventsRes);
    setRecommendationHistory(recsRes);
  }, []);

  return (
    <>
      <PersistentCifLogo
        mode={logoMode}
        activeStepIndex={logoMode === 'splash' ? splashStepIndex : 'all'}
        reducedMotion={reducedMotion}
      />

      {showWelcome && (
        <WelcomeSplash
          key={welcomeReplayKey}
          externalLogoManaged
          onBeginExit={handleWelcomeBeginExit}
          onStepChange={setSplashStepIndex}
          onComplete={handleWelcomeComplete}
          onError={handleWelcomeError}
        />
      )}

      <AuthModal
        open={authModalOpen}
        onClose={() => setAuthModalOpen(false)}
        onAuthenticated={(nextAuth) => {
          setAuth(nextAuth);
          cifApi.setCsrfToken(nextAuth.csrf_token);
          if (activePage === 'signup' || activePage === 'forgot_password') {
            setActivePage('dashboard');
          }
          void loadBackendData();
        }}
        onOpenSignUp={
          auth?.public_registration_enabled === false ? undefined : () => handleNavigate('signup')
        }
        onOpenForgotPassword={() => handleNavigate('forgot_password')}
      />

      <Layout
        activePage={activePage}
        onNavigate={handleNavigate}
        selectedDomain={selectedDomain}
        health={health}
        auth={auth}
        apiError={apiError}
        apiErrorKind={apiErrorKind}
        successNotice={successNotice}
        onDismissSuccessNotice={() => setSuccessNotice(null)}
        onRetryConnection={() => {
          void loadBackendData();
        }}
        onOpenAuthModal={() => setAuthModalOpen(true)}
        onLogout={() => {
          void cifApi
            .logout()
            .catch(() => null)
            .finally(() => {
              cifApi.setCsrfToken(null);
              if (
                activePage === 'access_governance' ||
                activePage === 'account_security' ||
                activePage === 'personal_results'
              ) {
                setActivePage('dashboard');
              }
              void loadBackendData();
            });
        }}
        onReplayWelcome={handleReplayWelcome}
      >
        {activePage === 'dashboard' && (
          <DashboardPage
            auth={auth}
            onOpenAuthModal={() => setAuthModalOpen(true)}
            health={health}
            domains={domains}
            datasets={datasets}
            experiments={experiments}
            models={models}
            discoveryResults={discoveryResults}
            identificationResults={identificationResults}
            estimationResults={estimationResults}
            scms={scms}
            counterfactualRuns={counterfactualRuns}
            explanationHistory={explanationHistory}
            reliabilityHistory={reliabilityHistory}
            evidenceHistory={evidenceHistory}
            decisionHistory={decisionHistory}
            abstentionHistory={abstentionHistory}
            recommendationHistory={recommendationHistory}
            feedbackList={feedbackList}
            monitoringAlerts={monitoringAlerts}
            monitoringEvents={monitoringEvents}
            selectedDomain={selectedDomain}
            loading={initialLoading}
            reducedMotion={reducedMotion}
            onNavigate={handleNavigate}
          />
        )}

        <Suspense
          fallback={
            <div className="cif-card" role="status" aria-live="polite" style={{ margin: '1rem 0' }}>
              Loading KARANBODH workspace module…
            </div>
          }
        >
        {/* 1. Data Intelligence */}
        {activePage === 'data_intelligence' && (
          <DatasetsPage
            datasets={datasets}
            selectedDomain={selectedDomain}
            capabilities={auth?.capabilities}
            onDatasetRegistered={refreshDatasets}
            onNavigateWorkspace={handleNavigate}
          />
        )}

        {/* 2. Predictive & Causal Intelligence */}
        {activePage === 'predictive_causal' && (
          <PredictivePage
            datasets={datasets}
            algorithms={algorithms}
            models={models}
            jobs={jobs}
            capabilities={auth?.capabilities}
            onModelTrained={refreshPredictive}
          />
        )}

        {/* 3. Causal Discovery & Identification */}
        {activePage === 'causal_discovery_identification' && (
          <CapabilityWorkspaceShell
            eyebrow="Meridian 03 · Stages 03–04 · Causal Discovery & Identification"
            title="Causal Discovery & Identification"
            description="Discover candidate causal structures using constraint-based and score-based algorithms with domain priors, then formally verify backdoor, frontdoor, and instrumental-variable identifiability without silently orienting unresolved edges."
            activeTabId={discoveryTab}
            onTabChange={setDiscoveryTab}
            tabs={[
              {
                id: 'discovery',
                label: 'Causal Discovery & Graphs',
                badge: discoveryResults.length,
                content: (
                  <CausalDiscoveryPage
                    datasets={datasets}
                    algorithms={discoveryAlgorithms}
                    results={discoveryResults}
                    jobs={discoveryJobs}
                    onDiscoveryCompleted={refreshDiscovery}
                    onProceedToIdentification={() => {
                      setDiscoveryTab('identification');
                    }}
                    stagedConstraintDraft={stagedDiscoveryDraft}
                    onClearStagedConstraintDraft={() => setStagedDiscoveryDraft(null)}
                  />
                ),
              },
              {
                id: 'identification',
                label: 'Causal Identification & Adjustment Sets',
                badge: identificationResults.length,
                content: (
                  <CausalIdentificationPage
                    datasets={datasets}
                    discoveryResults={discoveryResults}
                    methods={identificationMethods}
                    results={identificationResults}
                    onIdentificationCompleted={refreshIdentification}
                    onProceedToEstimation={(identId) => {
                      setPreferredIdentificationId(identId);
                      setEffectTab('estimation');
                      handleNavigate('effect_counterfactuals');
                    }}
                    onStageConstraintsForDiscovery={(draft) => {
                      setStagedDiscoveryDraft(draft);
                      setDiscoveryTab('discovery');
                    }}
                  />
                ),
              },
            ]}
          />
        )}

        {/* 4. Effect Estimation & Counterfactuals */}
        {activePage === 'effect_counterfactuals' && (
          <CapabilityWorkspaceShell
            eyebrow="Meridian 04 · Stage 05 · Causal Estimation & Counterfactuals"
            title="Effect Estimation & Counterfactuals"
            description="Estimate population causal effects (ATE/ATT) with balance and positivity diagnostics, fit transparent Structural Causal Models, and evaluate do-operator interventions and individual counterfactual queries."
            activeTabId={effectTab}
            onTabChange={setEffectTab}
            tabs={[
              {
                id: 'estimation',
                label: 'Causal Effect Estimation',
                badge: estimationResults.length,
                content: (
                  <CausalEstimationPage
                    identifications={identificationResults}
                    estimators={effectEstimators}
                    results={estimationResults}
                    onEstimationCompleted={refreshEstimation}
                    datasets={datasets}
                    discoveryResults={discoveryResults}
                    preferredIdentificationId={preferredIdentificationId}
                    onRefreshIdentifications={() => refreshIdentification()}
                    onNavigateToIdentification={() => {
                      setDiscoveryTab('identification');
                      handleNavigate('causal_discovery_identification');
                    }}
                  />
                ),
              },
              {
                id: 'counterfactuals',
                label: 'SCM, Interventions & Counterfactuals',
                badge: counterfactualRuns.length,
                content: (
                  <CounterfactualPage
                    datasets={datasets}
                    discoveryResults={discoveryResults}
                    identifications={identificationResults}
                    scmMethods={scmMethods}
                    scms={scms}
                    runs={counterfactualRuns}
                    onDataUpdated={refreshCounterfactuals}
                  />
                ),
              },
            ]}
          />
        )}

        {/* 5. Explainability & Reliability */}
        {activePage === 'explainability_reliability' && (
          <CapabilityWorkspaceShell
            eyebrow="Meridian 05 · Stage 06 · Dual-Lens Attribution & Reliability"
            title="Explainability & Reliability"
            description="Inspect predictive feature attributions strictly separated from causal pathways and counterfactual decompositions, and evaluate calibration, multi-source uncertainty, causal reliability, and distribution shift."
            activeTabId={explainTab}
            onTabChange={setExplainTab}
            tabs={[
              {
                id: 'explainability',
                label: 'Explainability',
                badge: explanationHistory.length,
                content: (
                  <ExplainabilityPage
                    methods={explainabilityMethods}
                    models={models}
                    discoveryResults={discoveryResults}
                    identifications={identificationResults}
                    estimations={estimationResults}
                    scms={scms}
                    counterfactualRuns={counterfactualRuns}
                    history={explanationHistory}
                    onDataUpdated={refreshExplainability}
                  />
                ),
              },
              {
                id: 'reliability',
                label: 'Reliability, Calibration & Shift',
                badge: reliabilityHistory.length,
                content: (
                  <ReliabilityPage
                    methods={reliabilityMethods}
                    datasets={datasets}
                    models={models}
                    identifications={identificationResults}
                    estimations={estimationResults}
                    scms={scms}
                    counterfactualRuns={counterfactualRuns}
                    history={reliabilityHistory}
                    onDataUpdated={refreshReliability}
                  />
                ),
              },
            ]}
          />
        )}

        {/* 6. Evidence & Robustness */}
        {activePage === 'evidence_robustness' && (
          <EvidencePage
            methods={evidenceMethods}
            datasets={datasets}
            discoveryResults={discoveryResults}
            identifications={identificationResults}
            estimations={estimationResults}
            reliabilityHistory={reliabilityHistory}
            history={evidenceHistory}
            onDataUpdated={refreshEvidence}
          />
        )}

        {/* 7. Decision Intelligence & Recommendations */}
        {activePage === 'decision_recommendations' && (
          <CapabilityWorkspaceShell
            eyebrow="Meridian 07 · Stage 06 · Decision Utility & Mandatory Abstention"
            title="Decision Intelligence & Recommendations"
            description="Compare intervention alternatives under explicit costs, MCDA weights, and constraints, evaluate mandatory abstention safety gates, and issue evidence-linked recommendations with structured explanations."
            activeTabId={decisionTab}
            onTabChange={setDecisionTab}
            tabs={[
              {
                id: 'decisions',
                label: 'Decision Evaluation & Optimization',
                badge: decisionHistory.length,
                content: (
                  <DecisionPage
                    methods={decisionMethods}
                    selectedDomain={selectedDomain}
                    identifications={identificationResults}
                    estimations={estimationResults}
                    counterfactualRuns={counterfactualRuns}
                    reliabilityHistory={reliabilityHistory}
                    evidenceHistory={evidenceHistory}
                    abstentionHistory={abstentionHistory}
                    history={decisionHistory}
                    onDataUpdated={refreshDecisions}
                  />
                ),
              },
              {
                id: 'abstention',
                label: 'Abstention & Evidence Gates',
                badge: abstentionHistory.length,
                content: (
                  <AbstentionPage
                    gates={abstentionGates}
                    decisions={decisionHistory}
                    history={abstentionHistory}
                    onDataUpdated={refreshAbstention}
                  />
                ),
              },
              {
                id: 'recommendations',
                label: 'Explainable Recommendations',
                badge: recommendationHistory.length,
                content: (
                  <RecommendationsPage
                    decisions={decisionHistory}
                    abstentions={abstentionHistory}
                    history={recommendationHistory}
                    onDataUpdated={refreshRecommendations}
                  />
                ),
              },
            ]}
          />
        )}

        {/* 8. Monitoring & Human Feedback */}
        {activePage === 'monitoring_feedback' && (
          <MonitoringPage
            datasets={datasets}
            decisions={decisionHistory}
            recommendations={recommendationHistory}
            feedbackList={feedbackList}
            alerts={monitoringAlerts}
            events={monitoringEvents}
            capabilities={auth?.capabilities}
            onDataUpdated={refreshMonitoring}
          />
        )}

        {/* Secondary Research & Governance Views */}
        {activePage === 'overview' && <ProjectOverviewPage />}
        {activePage === 'domains' && (
          <DomainsPage
            domains={domains}
            selectedDomain={selectedDomain}
            onSelectDomain={setSelectedDomain}
          />
        )}
        {activePage === 'experiments' && (
          <ExperimentsPage
            experiments={experiments}
            selectedDomain={selectedDomain}
            capabilities={auth?.capabilities}
            onExperimentCreated={refreshExperiments}
          />
        )}
        {activePage === 'pipeline' && <PipelineArchitecturePage stages={stages} datasets={datasets} />}
        {activePage === 'status' && (
          <SystemStatusPage
            health={health}
            modules={modules}
            apiError={apiError}
            onRefresh={loadBackendData}
          />
        )}
        {activePage === 'access_governance' && auth?.role === 'admin' && (
          <AccessGovernancePage
            datasets={datasets}
            discoveryResults={discoveryResults}
            identifications={identificationResults}
            estimations={estimationResults}
            decisions={decisionHistory}
            recommendations={recommendationHistory}
            experiments={experiments}
          />
        )}

        {/* Unified Registration, Password Recovery & Personal Workspace Pages */}
        {activePage === 'signup' && (
          <SignUpPage
            registrationEnabled={auth?.public_registration_enabled !== false}
            onRegistered={(nextAuth) => {
              setAuth(nextAuth);
              cifApi.setCsrfToken(nextAuth.csrf_token);
              setSuccessNotice(
                `Welcome to KARANBODH, ${nextAuth.full_name || nextAuth.email || 'researcher'}. Your account is active immediately—you can use your private workspace now or sign in anytime with your email and password.`
              );
              handleNavigate('dashboard');
              void loadBackendData();
            }}
            onNavigateSignIn={() => setAuthModalOpen(true)}
            onNavigateForgotPassword={() => handleNavigate('forgot_password')}
          />
        )}
        {activePage === 'forgot_password' && (
          <ForgotPasswordPage
            initialResetToken={passwordResetToken}
            onPasswordResetComplete={() => {
              setPasswordResetToken('');
              handleNavigate('dashboard');
              setAuthModalOpen(true);
            }}
            onNavigateSignIn={() => setAuthModalOpen(true)}
          />
        )}
        {activePage === 'account_security' && auth?.authenticated && (
          <AccountSecurityPage
            auth={auth}
            onAccountDeleted={() => {
              handleNavigate('dashboard');
              void loadBackendData();
            }}
            onLoggedOutAll={() => {
              handleNavigate('dashboard');
              void loadBackendData();
            }}
          />
        )}
        {activePage === 'personal_results' && auth?.authenticated && (
          <PersonalResultsPage
            auth={auth}
            datasets={datasets}
            models={models}
            discoveryResults={discoveryResults}
            identifications={identificationResults}
            estimations={estimationResults}
            decisions={decisionHistory}
            recommendations={recommendationHistory}
            experiments={experiments}
            onNavigate={handleNavigate}
            onRefreshAll={loadBackendData}
          />
        )}
        </Suspense>
      </Layout>
    </>
  );
}

export default App;
