import { type ReactNode, useEffect, useRef, useState } from 'react';
import {
  Activity,
  BookOpen,
  BrainCircuit,
  CheckCircle2,
  ChevronDown,
  ChevronRight,
  ClipboardCheck,
  Database,
  FlaskConical,
  FolderKanban,
  GitBranch,
  KeyRound,
  Layers,
  LayoutDashboard,
  Lock,
  LogIn,
  LogOut,
  Menu,
  Network,
  Scale,
  Settings2,
  ShieldCheck,
  Sparkles,
  UserPlus,
  X,
} from 'lucide-react';
import { StatusBadge } from './StatusBadge';
import type { NavPageId } from '../pages/DashboardPage';
import type { AuthMeResponse, DomainType, HealthResponse } from '../types/cif';

export type ApiErrorKind = 'offline' | 'access_policy' | 'routing' | 'server_error';

interface LayoutProps {
  activePage: NavPageId;
  onNavigate: (page: NavPageId, subTab?: string) => void;
  selectedDomain: DomainType;
  health: HealthResponse | null;
  auth?: AuthMeResponse | null;
  apiError?: string | null;
  apiErrorKind?: ApiErrorKind | null;
  successNotice?: string | null;
  onDismissSuccessNotice?: () => void;
  onRetryConnection?: () => void;
  onOpenAuthModal?: () => void;
  onLogout?: () => void;
  onReplayWelcome?: () => void;
  children: ReactNode;
}

export interface NavItemConfig {
  id: NavPageId;
  label: string;
  code: string;
  shortLabel?: string;
  icon: typeof LayoutDashboard;
}

export const MAIN_NAV_ITEMS: NavItemConfig[] = [
  { id: 'dashboard', label: 'Dashboard', code: '00', icon: LayoutDashboard },
];

export const CORE_INTELLIGENCE_ITEMS: NavItemConfig[] = [
  { id: 'data_intelligence', label: 'Data Intelligence', code: '01', icon: Database },
  { id: 'predictive_causal', label: 'Predictive & Causal Intelligence', code: '02', icon: BrainCircuit },
  {
    id: 'causal_discovery_identification',
    label: 'Causal Discovery & Identification',
    code: '03',
    icon: Network,
  },
  { id: 'effect_counterfactuals', label: 'Effect Estimation & Counterfactuals', code: '04', icon: Scale },
  { id: 'explainability_reliability', label: 'Explainability & Reliability', code: '05', icon: Sparkles },
  { id: 'evidence_robustness', label: 'Evidence & Robustness', code: '06', icon: ShieldCheck },
  {
    id: 'decision_recommendations',
    label: 'Decision Intelligence & Recommendations',
    code: '07',
    icon: CheckCircle2,
  },
  { id: 'monitoring_feedback', label: 'Monitoring & Human Feedback', code: '08', icon: ClipboardCheck },
];

export const SECONDARY_NAV_ITEMS: NavItemConfig[] = [
  { id: 'overview', label: 'Platform Overview', code: 'R1', icon: BookOpen },
  { id: 'domains', label: 'Domain Governance', code: 'R2', icon: Layers },
  { id: 'experiments', label: 'Experiment Provenance', code: 'R3', icon: FlaskConical },
  { id: 'pipeline', label: 'Technical Architecture', code: 'R4', icon: GitBranch },
  { id: 'status', label: 'System Diagnostics', code: 'R5', icon: Activity },
];

export const ADMIN_GOVERNANCE_ITEM: NavItemConfig = {
  id: 'access_governance',
  label: 'Access & Publishing',
  code: 'R6',
  icon: Lock,
};

export const PERSONAL_NAV_ITEMS: NavItemConfig[] = [
  { id: 'personal_results', label: 'My Results & History', code: 'W1', icon: FolderKanban },
  { id: 'account_security', label: 'Account & Security', code: 'W2', icon: Settings2 },
];

const AUTH_FLOW_NAV_ITEMS: NavItemConfig[] = [
  { id: 'signup', label: 'Create Account', code: 'A1', icon: UserPlus },
  { id: 'forgot_password', label: 'Password Recovery', code: 'A2', icon: KeyRound },
];

const ALL_NAV_ITEMS = [
  ...MAIN_NAV_ITEMS,
  ...CORE_INTELLIGENCE_ITEMS,
  ...SECONDARY_NAV_ITEMS,
  ...PERSONAL_NAV_ITEMS,
  ...AUTH_FLOW_NAV_ITEMS,
  ADMIN_GOVERNANCE_ITEM,
];

export function Layout({
  activePage,
  onNavigate,
  selectedDomain,
  health,
  auth,
  apiError,
  apiErrorKind,
  successNotice,
  onDismissSuccessNotice,
  onRetryConnection,
  onOpenAuthModal,
  onLogout,
  onReplayWelcome,
  children,
}: LayoutProps) {
  const [menuOpen, setMenuOpen] = useState(false);
  const [utilitiesExpanded, setUtilitiesExpanded] = useState(() =>
    SECONDARY_NAV_ITEMS.some((item) => item.id === activePage)
  );
  const closeButtonRef = useRef<HTMLButtonElement | null>(null);

  useEffect(() => {
    if (SECONDARY_NAV_ITEMS.some((item) => item.id === activePage)) {
      setUtilitiesExpanded(true);
    }
  }, [activePage]);

  useEffect(() => {
    if (!menuOpen) return;
    closeButtonRef.current?.focus({ preventScroll: true });
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === 'Escape') setMenuOpen(false);
    };
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, [menuOpen]);

  const currentNav = ALL_NAV_ITEMS.find((n) => n.id === activePage);
  const isDashboard = activePage === 'dashboard';
  const showAdminGovernance = Boolean(
    auth?.capabilities?.can_manage_users || auth?.capabilities?.can_publish_artifacts
  );
  const showPersonalAccount = Boolean(auth?.authenticated);
  const registrationEnabled = auth?.public_registration_enabled !== false;
  const roleLabel =
    auth?.role === 'admin'
      ? auth.authenticated
        ? `Admin · ${auth.username ?? 'owner'}`
        : 'Local Dev'
      : auth?.role === 'reviewer'
        ? `Reviewer · ${auth.username ?? 'guest'}`
        : auth?.role === 'user'
          ? `Workspace · ${auth.full_name || auth.username || 'researcher'}`
          : 'Public Showcase';

  const handleSelect = (id: NavPageId) => {
    onNavigate(id);
    setMenuOpen(false);
    if (
      typeof window !== 'undefined' &&
      !navigator.userAgent.includes('jsdom') &&
      typeof window.scrollTo === 'function'
    ) {
      window.scrollTo({ top: 0 });
    }
  };

  const renderNavButton = (
    { id, label, code, icon: Icon }: NavItemConfig,
    isMeridian = false
  ) => {
    const isActive = activePage === id;
    return (
      <button
        key={id}
        type="button"
        className={`cif-nav-btn ${isMeridian ? 'meridian-item' : ''} ${isActive ? 'active' : ''}`}
        onClick={() => handleSelect(id)}
        aria-current={isActive ? 'page' : undefined}
        title={`${code} · ${label}`}
        aria-label={label}
      >
        {isMeridian ? (
          <span className="cif-meridian-node" aria-hidden="true">
            {code}
          </span>
        ) : (
          <Icon size={16} aria-hidden="true" />
        )}
        <span className="cif-nav-btn-label">{label}</span>
      </button>
    );
  };

  return (
    <div className="cif-shell cif-shell-immersive">
      {menuOpen && (
        <div
          className="cif-nav-drawer-backdrop"
          onClick={() => setMenuOpen(false)}
          aria-hidden="true"
        />
      )}

      {/* Compact On-Demand Slide-Over Navigation Drawer (no permanent left sidebar) */}
      <aside
        id="cif-nav-drawer"
        className={`cif-nav-drawer ${menuOpen ? 'open' : ''}`}
        aria-label="Primary Navigation"
        aria-hidden={!menuOpen}
      >
        <div className="cif-brand-row">
          <div className="cif-brand-lockup">
            <span className="cif-brand-mark" aria-hidden="true">
              CIF
            </span>
            <div className="cif-brand-text">
              <h1>KARANBODH</h1>
              <p>CIF — Causal Intelligence Framework</p>
            </div>
          </div>

          <button
            ref={closeButtonRef}
            type="button"
            className="cif-collapse-btn"
            onClick={() => setMenuOpen(false)}
            aria-label="Close navigation menu"
            title="Close navigation menu"
          >
            <X size={15} />
          </button>
        </div>

        <nav className="cif-nav">
          <div className="cif-nav-section">
            <div className="cif-nav-section-label">Observatory</div>
            {MAIN_NAV_ITEMS.map((item) => renderNavButton(item, false))}
          </div>

          <div className="cif-nav-section">
            <div className="cif-nav-section-label">Epistemic Meridian</div>
            <div className="cif-meridian-track">
              {CORE_INTELLIGENCE_ITEMS.map((item) => renderNavButton(item, true))}
            </div>
          </div>

          {showPersonalAccount && (
            <div className="cif-nav-section">
              <div className="cif-nav-section-label">Personal Workspace</div>
              {PERSONAL_NAV_ITEMS.map((item) => renderNavButton(item, false))}
            </div>
          )}

          {!showPersonalAccount && (
            <div className="cif-nav-section">
              <div className="cif-nav-section-label">Account Access</div>
              {AUTH_FLOW_NAV_ITEMS.filter((item) => item.id !== 'signup' || registrationEnabled).map(
                (item) => renderNavButton(item, false)
              )}
            </div>
          )}

          <div className="cif-nav-section" style={{ marginTop: 'auto' }}>
            <button
              type="button"
              className="cif-nav-utility-toggle"
              onClick={() => setUtilitiesExpanded((v) => !v)}
              aria-expanded={utilitiesExpanded}
            >
              <span>Research &amp; Governance</span>
              {utilitiesExpanded ? <ChevronDown size={13} /> : <ChevronRight size={13} />}
            </button>
            {utilitiesExpanded && (
              <>
                {SECONDARY_NAV_ITEMS.map((item) => renderNavButton(item, false))}
                {showAdminGovernance && renderNavButton(ADMIN_GOVERNANCE_ITEM, false)}
              </>
            )}
          </div>
        </nav>

        <div className="cif-sidebar-footer">
          <div className="cif-epistemic-pill">P(Y|X) ≠ P(Y|do(X))</div>
          <div className="cif-sidebar-footnote">KARANBODH · Decision Science Platform</div>
        </div>
      </aside>

      <div className="cif-main-area">
        <header className={`cif-topbar ${isDashboard ? 'cif-topbar-hero' : ''}`}>
          <div className="cif-topbar-left">
            <button
              type="button"
              className="cif-menu-trigger-btn"
              onClick={() => setMenuOpen((o) => !o)}
              aria-label={menuOpen ? 'Close navigation menu' : 'Open navigation menu'}
              aria-expanded={menuOpen}
              aria-controls="cif-nav-drawer"
              title="Open CIF navigation menu"
            >
              {menuOpen ? <X size={16} aria-hidden="true" /> : <Menu size={16} aria-hidden="true" />}
              <span className="cif-menu-trigger-label">Menu</span>
            </button>

            <button
              type="button"
              className="cif-header-logo-dock"
              data-cif-logo-dock="true"
              onClick={() => handleSelect('dashboard')}
              aria-label="KARANBODH Home"
              title="KARANBODH | CIF — Causal Intelligence Framework · Decision Science Platform"
            />
            <span className="cif-topbar-coord" aria-hidden="true">
              {currentNav?.code ?? '00'}
            </span>
            <div className="cif-topbar-title">
              KARANBODH / <strong>{currentNav?.label ?? 'Dashboard'}</strong>
            </div>
          </div>

          <div className="cif-topbar-meta">
            {onReplayWelcome && (
              <button
                type="button"
                className="cif-replay-intro-btn"
                onClick={onReplayWelcome}
                aria-label="Replay welcome animation"
                title="Replay CIF welcome intro"
              >
                <Sparkles size={12} aria-hidden="true" />
                <span>Replay Intro</span>
              </button>
            )}
            <button
              type="button"
              className="cif-domain-pill-btn"
              onClick={() => handleSelect('domains')}
              title="Inspect or switch active domain governance lens"
            >
              <Layers size={12} aria-hidden="true" />
              <span>Domain: {selectedDomain}</span>
            </button>
            {auth?.role && (
              <div className="cif-auth-controls">
                <span className={`cif-role-pill cif-role-${auth.role}`} title={`Active access role: ${auth.role}`}>
                  <ShieldCheck size={12} aria-hidden="true" />
                  <span>{roleLabel}</span>
                </span>
                {auth.authenticated ? (
                  <>
                    <button
                      type="button"
                      className="cif-auth-action-btn"
                      onClick={() => handleSelect('account_security')}
                      aria-label="Account and security settings"
                      title="Manage password, active sessions, and workspace quotas"
                    >
                      <Settings2 size={12} aria-hidden="true" />
                      <span>Account</span>
                    </button>
                    {onLogout && (
                      <button
                        type="button"
                        className="cif-auth-action-btn"
                        onClick={onLogout}
                        aria-label="Sign out"
                        title="Sign out of CIF"
                      >
                        <LogOut size={12} aria-hidden="true" />
                        <span>Sign Out</span>
                      </button>
                    )}
                  </>
                ) : (
                  <>
                    {registrationEnabled && (
                      <button
                        type="button"
                        className="cif-auth-action-btn cif-auth-action-accent"
                        onClick={() => handleSelect('signup')}
                        aria-label="Create account"
                        title="Create your KARANBODH account"
                      >
                        <UserPlus size={12} aria-hidden="true" />
                        <span>Sign Up</span>
                      </button>
                    )}
                    {onOpenAuthModal && (
                      <button
                        type="button"
                        className="cif-auth-action-btn"
                        onClick={onOpenAuthModal}
                        aria-label="Sign in"
                        title="Sign in to CIF"
                      >
                        <LogIn size={12} aria-hidden="true" />
                        <span>Sign In</span>
                      </button>
                    )}
                  </>
                )}
              </div>
            )}
            <StatusBadge status={health ? 'online' : 'offline'} />
          </div>
        </header>

        {successNotice && (
          <div className="cif-role-banner cif-role-banner-success" role="status">
            <span>
              <strong>Account Created:</strong> {successNotice}
            </span>
            {onDismissSuccessNotice && (
              <button
                type="button"
                className="cif-role-banner-btn"
                onClick={onDismissSuccessNotice}
              >
                Dismiss
              </button>
            )}
          </div>
        )}
        {apiError && (
          <div className="cif-role-banner cif-role-banner-public" role="alert">
            <span>
              <strong>
                {apiErrorKind === 'access_policy'
                  ? 'Access Notice:'
                  : apiErrorKind === 'routing' || apiErrorKind === 'server_error' || health
                    ? 'Service Notice:'
                    : 'Backend Wake-Up Notice:'}
              </strong>{' '}
              {apiError}
            </span>
            {onRetryConnection && (
              <button
                type="button"
                className="cif-role-banner-btn"
                onClick={onRetryConnection}
              >
                Retry Connection
              </button>
            )}
          </div>
        )}
        {!isDashboard && auth?.auth_mode === 'rbac' && auth.role === 'public_viewer' && (
          <div className="cif-role-banner cif-role-banner-public" role="status">
            <span>
              <strong>Public Showcase Mode (Read-Only):</strong>{' '}
              {registrationEnabled
                ? 'Showing explicitly published scientific artifacts. Create an account to upload your own datasets and run real CIF causal analyses.'
                : 'Showing explicitly published scientific artifacts. Public account registration is currently disabled on this demonstration deployment.'}
            </span>
            <div style={{ display: 'flex', gap: 8 }}>
              {registrationEnabled && (
                <button
                  type="button"
                  className="cif-role-banner-btn"
                  onClick={() => handleSelect('signup')}
                >
                  Create Account
                </button>
              )}
              {onOpenAuthModal && (
                <button type="button" className="cif-role-banner-btn" onClick={onOpenAuthModal}>
                  Sign In
                </button>
              )}
            </div>
          </div>
        )}
        {!isDashboard && auth?.auth_mode === 'rbac' && auth.role === 'user' && (
          <div className="cif-role-banner cif-role-banner-user" role="status">
            <span>
              <strong>Private Research Workspace:</strong> Your uploaded datasets, models, graphs,
              and results are isolated to your account.
              {auth.workspace_quota
                ? ` Storage: ${(auth.workspace_quota.storage_used_bytes / (1024 * 1024)).toFixed(1)} / ${(auth.workspace_quota.storage_quota_bytes / (1024 * 1024)).toFixed(0)} MB · Datasets: ${auth.workspace_quota.datasets_count}/${auth.workspace_quota.max_datasets}.`
                : ''}
            </span>
            <button
              type="button"
              className="cif-role-banner-btn"
              onClick={() => handleSelect('personal_results')}
            >
              My Results
            </button>
          </div>
        )}
        {!isDashboard && auth?.auth_mode === 'rbac' && auth.role === 'reviewer' && (
          <div className="cif-role-banner cif-role-banner-reviewer" role="status">
            <span>
              <strong>Academic Reviewer Mode:</strong> Interactive demonstrations run in your isolated reviewer sandbox
              without modifying Admin records.
            </span>
          </div>
        )}

        <main className={`cif-content ${isDashboard ? 'cif-content-dashboard' : ''}`}>
          {children}
        </main>

        <footer className="cif-app-footer" aria-label="KARANBODH Platform Footer">
          <span className="cif-app-footer-brand">KARANBODH</span>
          <span className="cif-app-footer-sep" aria-hidden="true">·</span>
          <span>CIF — Causal Intelligence Framework</span>
          <span className="cif-app-footer-sep" aria-hidden="true">·</span>
          <span>Decision Science Platform</span>
        </footer>
      </div>
    </div>
  );
}
