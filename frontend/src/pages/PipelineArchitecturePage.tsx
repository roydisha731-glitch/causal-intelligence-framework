import { useCallback, useEffect, useMemo, useState } from 'react';
import {
  Background,
  Controls,
  MarkerType,
  ReactFlow,
  type Edge,
  type Node,
} from '@xyflow/react';
import '@xyflow/react/dist/style.css';
import { AlertTriangle, Play, RefreshCw, ShieldCheck } from 'lucide-react';
import { StatusBadge } from '../components/StatusBadge';
import { cifApi, CIFApiError } from '../services/api';
import type {
  DatasetMetadata,
  DatasetPipelineStatus,
  PipelineBranch,
  PipelineExecutionRun,
  PipelineStageDescriptor,
  StageExecutionStatus,
  WorkspaceStageMapping,
} from '../types/cif';

interface PipelineArchitecturePageProps {
  stages: PipelineStageDescriptor[];
  datasets?: DatasetMetadata[];
}

const BRANCH_STYLES: Record<PipelineBranch, { bg: string; border: string; label: string }> = {
  input_preprocessing: { bg: '#FFFDFA', border: '#59171B', label: 'Stage 1 · Data Intelligence' },
  predictive_branch: { bg: '#F7F5FC', border: '#4C3B78', label: 'Stage 2 · Predictive Branch (Associational)' },
  causal_branch: { bg: '#FDF5EE', border: '#7A2227', label: 'Stages 3–5 · Causal Inference Backbone' },
  integration_evaluation: { bg: '#F2FAF8', border: '#0F6B6B', label: 'Evaluation & Evidence' },
  decision_output: { bg: '#FFFDFA', border: '#59171B', label: 'Stage 6 · Decision, Evidence & Monitoring' },
  feedback_monitoring: { bg: '#FCF7EC', border: '#9A5A12', label: 'Feedback & Monitoring' },
};

const NODE_POSITIONS: Record<number, { x: number; y: number }> = {
  1: { x: 20, y: 175 },
  2: { x: 310, y: 40 },
  3: { x: 290, y: 270 },
  4: { x: 560, y: 270 },
  5: { x: 830, y: 270 },
  6: { x: 1110, y: 175 },
};

function executionBadgeClass(status: StageExecutionStatus): string {
  if (status === 'completed' || status === 'reused') return 'cif-badge cif-badge-emerald';
  if (status === 'blocked' || status === 'failed') return 'cif-badge cif-badge-burgundy';
  if (status === 'running') return 'cif-badge cif-badge-amber';
  return 'cif-badge';
}

export function PipelineArchitecturePage({ stages, datasets = [] }: PipelineArchitecturePageProps) {
  const [selectedStageNum, setSelectedStageNum] = useState<number>(1);
  const [selectedDatasetId, setSelectedDatasetId] = useState<string>(datasets[0]?.dataset_id ?? '');
  const [workspaceMappings, setWorkspaceMappings] = useState<WorkspaceStageMapping[]>([]);
  const [liveStatus, setLiveStatus] = useState<DatasetPipelineStatus | null>(null);
  const [latestRun, setLatestRun] = useState<PipelineExecutionRun | null>(null);
  const [statusLoading, setStatusLoading] = useState(false);
  const [runningWorkspaceId, setRunningWorkspaceId] = useState<string | null>(null);
  const [orchError, setOrchError] = useState<string | null>(null);

  useEffect(() => {
    if (!selectedDatasetId && datasets.length > 0) {
      setSelectedDatasetId(datasets[0].dataset_id);
    }
  }, [datasets, selectedDatasetId]);

  useEffect(() => {
    let cancelled = false;
    (async () => {
      try {
        const mappings = await cifApi.getWorkspaceStageMappings();
        if (!cancelled && Array.isArray(mappings)) {
          setWorkspaceMappings(mappings);
        }
      } catch {
        // Optional live fetch; gracefully ignored in isolated unit tests
      }
    })();
    return () => {
      cancelled = true;
    };
  }, []);

  const loadDatasetStatus = useCallback(async (dsId: string) => {
    if (!dsId) {
      setLiveStatus(null);
      return;
    }
    setStatusLoading(true);
    setOrchError(null);
    try {
      const st = await cifApi.getDatasetPipelineStatus(dsId);
      setLiveStatus(st);
    } catch (err) {
      setLiveStatus(null);
      if (err instanceof CIFApiError) {
        setOrchError(`${err.errorCode}: ${err.message}`);
      }
    } finally {
      setStatusLoading(false);
    }
  }, []);

  useEffect(() => {
    if (selectedDatasetId) {
      void loadDatasetStatus(selectedDatasetId);
    }
  }, [selectedDatasetId, loadDatasetStatus]);

  const handleTriggerWorkspace = async (workspaceId: string) => {
    if (!selectedDatasetId) return;
    setRunningWorkspaceId(workspaceId);
    setOrchError(null);
    try {
      const run = await cifApi.executeWorkspacePipeline(workspaceId, {
        dataset_id: selectedDatasetId,
        force_rerun: false,
      });
      setLatestRun(run);
      await loadDatasetStatus(selectedDatasetId);
    } catch (err) {
      setOrchError(
        err instanceof CIFApiError
          ? `${err.errorCode}: ${err.message}`
          : `Unable to trigger workspace '${workspaceId}'.`
      );
    } finally {
      setRunningWorkspaceId(null);
    }
  };

  const selectedStage =
    stages.find((s) => s.stage_number === selectedStageNum) ?? stages[0] ?? null;

  const liveStageByNum = useMemo(() => {
    const map = new Map<number, DatasetPipelineStatus['stages'][number]>();
    for (const s of liveStatus?.stages ?? []) {
      map.set(s.stage_number, s);
    }
    return map;
  }, [liveStatus]);

  const nodes: Node[] = useMemo(
    () =>
      stages.map((stage) => {
        const styleMeta = BRANCH_STYLES[stage.branch] ?? BRANCH_STYLES.causal_branch;
        const live = liveStageByNum.get(stage.stage_number);
        const borderColor =
          live?.status === 'blocked' || live?.status === 'failed'
            ? '#A61C3C'
            : live?.status === 'completed' || live?.status === 'reused'
              ? '#1A6852'
              : styleMeta.border;

        return {
          id: String(stage.stage_number),
          position: NODE_POSITIONS[stage.stage_number] ?? { x: stage.stage_number * 220, y: 180 },
          data: {
            label: (
              <div style={{ textAlign: 'left', lineHeight: 1.3 }}>
                <div
                  style={{
                    fontSize: '0.66rem',
                    fontFamily: 'var(--font-mono)',
                    color: borderColor,
                    fontWeight: 700,
                  }}
                >
                  STAGE {String(stage.stage_number).padStart(2, '0')}
                  {stage.legacy_stage_numbers && stage.legacy_stage_numbers.length > 0
                    ? ` · Legacy ${stage.legacy_stage_numbers.join(',')}`
                    : ''}
                </div>
                <div style={{ fontSize: '0.84rem', fontWeight: 700, color: '#231214', marginTop: 2 }}>
                  {stage.name}
                </div>
                <div
                  style={{
                    fontSize: '0.66rem',
                    color: '#7C6568',
                    fontFamily: 'var(--font-mono)',
                    marginTop: 4,
                  }}
                >
                  [{live ? live.status : stage.status}]
                </div>
              </div>
            ),
          },
          style: {
            width: 224,
            background: styleMeta.bg,
            border: '1px solid rgba(89, 23, 27, 0.2)',
            borderTop: `3px solid ${borderColor}`,
            borderRadius: 6,
            padding: '9px 11px',
            boxShadow:
              selectedStageNum === stage.stage_number
                ? `0 0 0 2px ${borderColor}, 0 6px 18px rgba(42, 9, 12, 0.14)`
                : '0 2px 6px rgba(42, 9, 12, 0.06)',
          },
        };
      }),
    [stages, selectedStageNum, liveStageByNum]
  );

  const edges: Edge[] = useMemo(() => {
    const built: Edge[] = [];
    for (const stage of stages) {
      for (const target of stage.downstream_stages) {
        const isParallelPredictive = stage.stage_number === 1 && target === 2;
        const isIdentGate = stage.stage_number === 4 && target === 5;
        built.push({
          id: `e-${stage.stage_number}-${target}`,
          source: String(stage.stage_number),
          target: String(target),
          label: isParallelPredictive
            ? 'Associational Branch'
            : isIdentGate
              ? 'Identifiability Gate'
              : undefined,
          labelStyle: { fill: isIdentGate ? '#047857' : '#4C3B78', fontSize: 10, fontWeight: 700 },
          labelBgStyle: { fill: '#FFFFFF', fillOpacity: 0.94 },
          style: {
            stroke: isParallelPredictive ? '#4C3B78' : isIdentGate ? '#047857' : '#8F2D32',
            strokeWidth: 2,
          },
          markerEnd: {
            type: MarkerType.ArrowClosed,
            color: isParallelPredictive ? '#4C3B78' : isIdentGate ? '#047857' : '#8F2D32',
          },
        });
      }
      for (const fbTarget of stage.feedback_targets) {
        built.push({
          id: `fb-${stage.stage_number}-${fbTarget}`,
          source: String(stage.stage_number),
          target: String(fbTarget),
          animated: true,
          type: 'smoothstep',
          label: 'Controlled Feedback Loop: Monitoring & Drift → Data Intelligence',
          labelStyle: { fill: '#B45309', fontSize: 11, fontWeight: 700 },
          labelBgStyle: { fill: '#FFFBEB', fillOpacity: 0.96 },
          style: {
            stroke: '#B45309',
            strokeWidth: 2.2,
            strokeDasharray: '6 4',
          },
          markerEnd: {
            type: MarkerType.ArrowClosed,
            color: '#B45309',
          },
        });
      }
    }
    return built;
  }, [stages]);

  return (
    <div className="cif-stack">
      <div className="cif-page-header">
        <div>
          <h2>6-Stage CIF Operational Pipeline Architecture</h2>
          <p>
            Six core operational stages powering all eight CIF capability workspaces with
            dependency-aware execution, upstream artifact reuse, downstream invalidation, strict
            scientific refusal gates, and a controlled Stage 6 → Stage 1 feedback loop.
          </p>
        </div>
        <span className="cif-badge cif-badge-burgundy">6 Operational Stages · 8 Workspaces</span>
      </div>

      <div className="cif-flow-canvas" aria-label="CIF 6-Stage Operational Pipeline Architecture Graph">
        <ReactFlow
          nodes={nodes}
          edges={edges}
          fitView
          fitViewOptions={{ padding: 0.16 }}
          onNodeClick={(_, node) => setSelectedStageNum(Number(node.id))}
          nodesDraggable={false}
          nodesConnectable={false}
        >
          <Background color="rgba(89, 23, 27, 0.1)" gap={24} />
          <Controls showInteractive={false} />
        </ReactFlow>
      </div>

      {selectedStage && (
        <div className="cif-card">
          <div
            style={{
              display: 'flex',
              justifyContent: 'space-between',
              alignItems: 'center',
              flexWrap: 'wrap',
              gap: '0.75rem',
            }}
          >
            <div>
              <div className="cif-kpi-label">
                Stage {String(selectedStage.stage_number).padStart(2, '0')} Inspector ·{' '}
                {(BRANCH_STYLES[selectedStage.branch] ?? BRANCH_STYLES.causal_branch).label}
              </div>
              <h3 style={{ marginTop: '0.3rem', fontSize: '1.12rem' }}>{selectedStage.name}</h3>
            </div>
            <div style={{ display: 'flex', gap: '0.5rem', alignItems: 'center', flexWrap: 'wrap' }}>
              {selectedStage.legacy_stage_numbers && selectedStage.legacy_stage_numbers.length > 0 && (
                <span className="cif-badge cif-badge-amber">
                  Consolidates Legacy Stage(s): {selectedStage.legacy_stage_numbers.join(', ')}
                </span>
              )}
              <StatusBadge status={selectedStage.status} />
            </div>
          </div>

          <p style={{ color: 'var(--text-secondary)', fontSize: '0.9rem', lineHeight: 1.55 }}>
            {selectedStage.description}
          </p>

          <div className="cif-grid cif-grid-3" style={{ marginTop: '0.85rem' }}>
            <div>
              <div className="cif-kpi-label">Independent Backend Modules</div>
              <div className="cif-mono" style={{ marginTop: '0.35rem', color: 'var(--brand-burgundy)', fontSize: '0.82rem' }}>
                {(selectedStage.backend_modules && selectedStage.backend_modules.length > 0
                  ? selectedStage.backend_modules
                  : [selectedStage.backend_module]
                ).join(', ')}
              </div>
              <div className="cif-mono" style={{ marginTop: '0.45rem', color: 'var(--text-muted)', fontSize: '0.78rem' }}>
                upstream: [{selectedStage.upstream_stages.join(', ') || 'none'}]
                <br />
                downstream: [{selectedStage.downstream_stages.join(', ') || 'none'}]
                {selectedStage.feedback_targets.length > 0 && (
                  <>
                    <br />
                    feedback_loop → Stage {selectedStage.feedback_targets.join(', ')}
                  </>
                )}
              </div>
            </div>

            <div>
              <div className="cif-kpi-label">Internal Operations</div>
              <ul className="cif-list">
                {(selectedStage.internal_operations && selectedStage.internal_operations.length > 0
                  ? selectedStage.internal_operations
                  : selectedStage.inputs
                ).map((op) => (
                  <li key={op}>{op}</li>
                ))}
              </ul>
            </div>

            <div>
              <div className="cif-kpi-label">Scientific Safeguards &amp; Outputs</div>
              <ul className="cif-list">
                {(selectedStage.mandatory_safeguards && selectedStage.mandatory_safeguards.length > 0
                  ? selectedStage.mandatory_safeguards
                  : selectedStage.outputs
                ).map((item) => (
                  <li key={item}>{item}</li>
                ))}
              </ul>
            </div>
          </div>
        </div>
      )}

      {/* Live Dependency-Aware Execution & Reuse Monitor */}
      {datasets.length > 0 && (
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
              <h3 style={{ margin: 0, display: 'flex', alignItems: 'center', gap: '0.45rem' }}>
                <ShieldCheck size={17} color="var(--brand-burgundy)" />
                Live Dependency-Aware Pipeline Status &amp; Workspace Execution
              </h3>
              <p className="cif-muted" style={{ margin: '0.2rem 0 0', fontSize: '0.83rem' }}>
                Inspect reusable upstream artifacts, stale invalidations, and refusal gates per dataset,
                or trigger workspace-scoped execution without running unrelated stages.
              </p>
            </div>
            <div style={{ display: 'flex', gap: '0.5rem', alignItems: 'center', flexWrap: 'wrap' }}>
              <select
                aria-label="Inspect pipeline status for dataset"
                className="cif-select"
                style={{ width: 'auto', minWidth: 220 }}
                value={selectedDatasetId}
                onChange={(e) => setSelectedDatasetId(e.target.value)}
              >
                {datasets.map((ds) => (
                  <option key={ds.dataset_id} value={ds.dataset_id}>
                    {ds.dataset_id} · {ds.name}
                  </option>
                ))}
              </select>
              <button
                type="button"
                className="cif-btn cif-btn-secondary"
                disabled={statusLoading || !selectedDatasetId}
                onClick={() => void loadDatasetStatus(selectedDatasetId)}
              >
                <RefreshCw size={14} /> Refresh
              </button>
            </div>
          </div>

          {orchError && (
            <div role="alert" className="cif-banner cif-banner-error" style={{ marginBottom: '0.75rem' }}>
              <AlertTriangle size={16} />
              <span>{orchError}</span>
            </div>
          )}

          {liveStatus && (
            <div className="cif-table-wrap" style={{ marginBottom: '0.9rem' }}>
              <table className="cif-table">
                <thead>
                  <tr>
                    <th>Stage</th>
                    <th>Live Status</th>
                    <th>Reusable Artifact</th>
                    <th>Invalidation / Refusal Explanation</th>
                  </tr>
                </thead>
                <tbody>
                  {liveStatus.stages.map((st) => (
                    <tr key={st.stage_number}>
                      <td className="cif-mono">
                        Stage {st.stage_number} · {st.stage_name}
                      </td>
                      <td>
                        <span className={executionBadgeClass(st.status)}>
                          {st.status.toUpperCase()}
                        </span>
                      </td>
                      <td className="cif-mono" style={{ fontSize: '0.78rem' }}>
                        {st.reusable_artifact_ids[0] ?? '—'}
                      </td>
                      <td style={{ fontSize: '0.8rem' }}>
                        <div>{st.detail}</div>
                        {st.upstream_invalidated && st.invalidation_reason && (
                          <div style={{ color: '#92400e', marginTop: 2 }}>
                            <strong>Invalidated:</strong> {st.invalidation_reason}
                          </div>
                        )}
                        {st.blocking_reasons.length > 0 && (
                          <div style={{ color: 'var(--brand-burgundy)', marginTop: 2 }}>
                            <strong>Blocked:</strong> {st.blocking_reasons[0]}
                          </div>
                        )}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}

          {latestRun && (
            <div
              style={{
                padding: '0.75rem 0.9rem',
                borderRadius: 8,
                background: 'rgba(89, 23, 27, 0.04)',
                border: '1px solid var(--border-subtle)',
                marginBottom: '0.9rem',
                fontSize: '0.82rem',
              }}
            >
              <strong>
                Latest Run ({latestRun.run_id} · {latestRun.target_workspace ?? `Stage ${latestRun.target_stage}`}):
              </strong>{' '}
              <span className={executionBadgeClass(latestRun.overall_status)}>
                {latestRun.overall_status.toUpperCase()}
              </span>{' '}
              · Reused: [{latestRun.reused_stages.join(', ') || 'none'}] · Executed: [
              {latestRun.executed_stages.join(', ') || 'none'}] · Blocked: [
              {latestRun.blocked_stages.join(', ') || 'none'}] · Skipped: [
              {latestRun.skipped_stages.join(', ') || 'none'}]
            </div>
          )}

          {workspaceMappings.length > 0 && (
            <div className="cif-table-wrap">
              <table className="cif-table">
                <thead>
                  <tr>
                    <th>#</th>
                    <th>Capability Workspace</th>
                    <th>Required Operational Stages</th>
                    <th>Legacy Stages</th>
                    <th>Run Dependency Check</th>
                  </tr>
                </thead>
                <tbody>
                  {workspaceMappings.map((ws) => (
                    <tr key={ws.workspace_id}>
                      <td className="cif-mono">0{ws.workspace_number}</td>
                      <td>
                        <strong>{ws.workspace_name}</strong>
                      </td>
                      <td className="cif-mono">
                        Stages [{ws.required_stages.join(' → ')}]
                      </td>
                      <td className="cif-mono" style={{ fontSize: '0.78rem', color: 'var(--text-muted)' }}>
                        [{ws.legacy_stage_numbers.join(', ')}]
                      </td>
                      <td>
                        <button
                          type="button"
                          className="cif-btn cif-btn-secondary"
                          style={{ padding: '0.26rem 0.55rem', fontSize: '0.75rem' }}
                          disabled={runningWorkspaceId !== null || !selectedDatasetId}
                          onClick={() => void handleTriggerWorkspace(ws.workspace_id)}
                        >
                          <Play size={12} />
                          {runningWorkspaceId === ws.workspace_id ? 'Running…' : 'Execute / Reuse'}
                        </button>
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
        </div>
      )}

      {/* Stage Registry & Legacy 15 -> 6 Traceability Table */}
      <div className="cif-card">
        <h3>6 Core Operational Stages &amp; Legacy 15-Stage Consolidation Map</h3>
        <div className="cif-table-wrap">
          <table className="cif-table">
            <thead>
              <tr>
                <th>Stage</th>
                <th>Operational Stage Name</th>
                <th>Legacy Stages Mapped</th>
                <th>Independent Modules</th>
                <th>Status</th>
                <th>Flow</th>
              </tr>
            </thead>
            <tbody>
              {stages.map((stage) => (
                <tr
                  key={stage.stage_number}
                  onClick={() => setSelectedStageNum(stage.stage_number)}
                  style={{ cursor: 'pointer' }}
                >
                  <td className="cif-mono">{String(stage.stage_number).padStart(2, '0')}</td>
                  <td style={{ color: 'var(--text-primary)', fontWeight: 600 }}>{stage.name}</td>
                  <td className="cif-mono">
                    {stage.legacy_stage_numbers && stage.legacy_stage_numbers.length > 0
                      ? `Legacy ${stage.legacy_stage_numbers.join(', ')}`
                      : '—'}
                  </td>
                  <td className="cif-mono" style={{ fontSize: '0.78rem' }}>
                    {(stage.backend_modules && stage.backend_modules.length > 0
                      ? stage.backend_modules
                      : [stage.backend_module]
                    ).join(', ')}
                  </td>
                  <td>
                    <StatusBadge status={stage.status} />
                  </td>
                  <td className="cif-mono">
                    {stage.downstream_stages.length > 0
                      ? `→ ${stage.downstream_stages.join(', ')}`
                      : stage.feedback_targets.length > 0
                        ? `↺ Stage ${stage.feedback_targets.join(', ')}`
                        : 'Terminal'}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>
    </div>
  );
}
