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
  GitBranch,
  Layers,
  LayoutDashboard,
  Menu,
  Network,
  Scale,
  ShieldCheck,
  Sparkles,
  X,
} from 'lucide-react';
import { StatusBadge } from './StatusBadge';
import type { NavPageId } from '../pages/DashboardPage';
import type { DomainType, HealthResponse } from '../types/cif';

interface LayoutProps {
  activePage: NavPageId;
  onNavigate: (page: NavPageId, subTab?: string) => void;
  selectedDomain: DomainType;
  health: HealthResponse | null;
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

const ALL_NAV_ITEMS = [...MAIN_NAV_ITEMS, ...CORE_INTELLIGENCE_ITEMS, ...SECONDARY_NAV_ITEMS];

export function Layout({
  activePage,
  onNavigate,
  selectedDomain,
  health,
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
              <h1>Causal Intelligence</h1>
              <p>Causal Observatory</p>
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
            {utilitiesExpanded && SECONDARY_NAV_ITEMS.map((item) => renderNavButton(item, false))}
          </div>
        </nav>

        <div className="cif-sidebar-footer">
          <div className="cif-epistemic-pill">P(Y|X) ≠ P(Y|do(X))</div>
          <div className="cif-sidebar-footnote">Evidence-Gated · Human-in-the-Loop</div>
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
              aria-label="Causal Intelligence Framework Home"
              title="Causal Intelligence Framework — Observatory Bench"
            />
            <span className="cif-topbar-coord" aria-hidden="true">
              {currentNav?.code ?? '00'}
            </span>
            <div className="cif-topbar-title">
              CIF Observatory / <strong>{currentNav?.label ?? 'Dashboard'}</strong>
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
            <StatusBadge status={health ? 'online' : 'offline'} />
          </div>
        </header>

        <main className={`cif-content ${isDashboard ? 'cif-content-dashboard' : ''}`}>
          {children}
        </main>
      </div>
    </div>
  );
}
