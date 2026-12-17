import type { ImplementationStatus } from '../types/cif';

interface StatusBadgeProps {
  status: ImplementationStatus | 'online' | 'offline' | 'not_executed' | 'configured' | 'registered';
}

const LABELS: Record<StatusBadgeProps['status'], { text: string; tone: string }> = {
  not_implemented: { text: 'Not Implemented', tone: 'cif-badge-rose' },
  interface_only: { text: 'Interface Only', tone: 'cif-badge-amber' },
  scaffolded: { text: 'Scaffolded', tone: 'cif-badge-blue' },
  in_development: { text: 'In Development', tone: 'cif-badge-blue' },
  implemented: { text: 'Implemented', tone: 'cif-badge-emerald' },
  validated: { text: 'Validated', tone: 'cif-badge-emerald' },
  online: { text: 'Backend Online', tone: 'cif-badge-emerald' },
  offline: { text: 'Backend Offline', tone: 'cif-badge-rose' },
  not_executed: { text: 'Not Executed', tone: 'cif-badge-amber' },
  configured: { text: 'Configured', tone: 'cif-badge-blue' },
  registered: { text: 'Registered', tone: 'cif-badge-blue' },
};

export function StatusBadge({ status }: StatusBadgeProps) {
  const meta = LABELS[status] ?? { text: status, tone: 'cif-badge-blue' };
  return <span className={`cif-badge ${meta.tone}`}>{meta.text}</span>;
}
