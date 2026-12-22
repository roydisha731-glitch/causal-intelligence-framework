import type { ReactNode } from 'react';

export interface CapabilityTab {
  id: string;
  label: string;
  badge?: string | number;
  content: ReactNode;
}

interface CapabilityWorkspaceShellProps {
  title: string;
  description: string;
  eyebrow?: string;
  tabs: CapabilityTab[];
  activeTabId: string;
  onTabChange: (tabId: string) => void;
  headerRight?: ReactNode;
}

export function CapabilityWorkspaceShell({
  title,
  description,
  eyebrow,
  tabs,
  activeTabId,
  onTabChange,
  headerRight,
}: CapabilityWorkspaceShellProps) {
  const activeTab = tabs.find((t) => t.id === activeTabId) ?? tabs[0];

  return (
    <div className="cif-workspace-shell">
      <div className="cif-workspace-banner">
        <div className="cif-workspace-banner-top">
          <div>
            {eyebrow && <div className="cif-workspace-eyebrow">{eyebrow}</div>}
            <h2>{title}</h2>
            <p>{description}</p>
          </div>
          {headerRight}
        </div>

        {tabs.length > 1 && (
          <div className="cif-subtabs" role="tablist" aria-label={`${title} views`}>
            {tabs.map((tab) => {
              const isActive = tab.id === activeTab?.id;
              return (
                <button
                  key={tab.id}
                  type="button"
                  role="tab"
                  aria-selected={isActive}
                  className={`cif-subtab-btn ${isActive ? 'active' : ''}`}
                  onClick={() => onTabChange(tab.id)}
                >
                  <span>{tab.label}</span>
                  {tab.badge !== undefined && (
                    <span
                      style={{
                        fontSize: '0.68rem',
                        fontFamily: 'var(--font-mono)',
                        opacity: isActive ? 0.92 : 0.72,
                      }}
                    >
                      [{tab.badge}]
                    </span>
                  )}
                </button>
              );
            })}
          </div>
        )}
      </div>

      <div className="cif-workspace-body">{activeTab?.content}</div>
    </div>
  );
}
