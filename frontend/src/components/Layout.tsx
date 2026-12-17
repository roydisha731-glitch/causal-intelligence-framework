import type { ReactNode } from 'react';
import {
  Activity,
  BookOpen,
  Database,
  FlaskConical,
  GitBranch,
  Layers,
  LayoutDashboard,
} from 'lucide-react';
import { StatusBadge } from './StatusBadge';
import type { NavPageId } from '../pages/DashboardPage';
import type { DomainType, HealthResponse } from '../types/cif';

interface LayoutProps {
  activePage: NavPageId;
  onNavigate: (page: NavPageId) => void;
  selectedDomain: DomainType;
  health: HealthResponse | null;
  children: ReactNode;
}

const NAV_ITEMS: Array<{ id: NavPageId; label: string; icon: typeof LayoutDashboard }> = [
  { id: 'dashboard', label: 'Main Dashboard', icon: LayoutDashboard },
  { id: 'overview', label: 'Project Overview', icon: BookOpen },
  { id: 'datasets', label: 'Dataset Management', icon: Database },
  { id: 'domains', label: 'Domain Selection', icon: Layers },
  { id: 'pipeline', label: 'Pipeline Architecture', icon: GitBranch },
  { id: 'experiments', label: 'Experiment Management', icon: FlaskConical },
  { id: 'status', label: 'System Status', icon: Activity },
];

export function Layout({
  activePage,
  onNavigate,
  selectedDomain,
  health,
  children,
}: LayoutProps) {
  const currentNav = NAV_ITEMS.find((n) => n.id === activePage);

  return (
    <div className="cif-shell">
      <aside className="cif-sidebar" aria-label="Primary Navigation">
        <div className="cif-brand">
          <span className="cif-brand-badge">CIF · Phase 1</span>
          <h1>Causal Intelligence Framework</h1>
          <p>Reliable &amp; Explainable AI-Driven Decision Science</p>
        </div>

        <nav className="cif-nav">
          {NAV_ITEMS.map(({ id, label, icon: Icon }) => (
            <button
              key={id}
              type="button"
              className={`cif-nav-btn ${activePage === id ? 'active' : ''}`}
              onClick={() => onNavigate(id)}
              aria-current={activePage === id ? 'page' : undefined}
            >
              <Icon size={17} />
              <span>{label}</span>
            </button>
          ))}
        </nav>

        <div className="cif-sidebar-footer">
          <div>
            <strong>Epistemic Rule:</strong> Association ≠ Causation
          </div>
          <div className="cif-mono">API {health?.api_version ?? 'v1'} · {health?.version ?? '0.1.0-phase1'}</div>
        </div>
      </aside>

      <div className="cif-main-area">
        <header className="cif-topbar">
          <div className="cif-topbar-title">
            CIF Research Workbench / <strong>{currentNav?.label}</strong>
          </div>
          <div className="cif-topbar-meta">
            <span className="cif-badge cif-badge-blue">Domain: {selectedDomain}</span>
            <StatusBadge status={health ? 'online' : 'offline'} />
          </div>
        </header>

        <main className="cif-content">{children}</main>
      </div>
    </div>
  );
}
