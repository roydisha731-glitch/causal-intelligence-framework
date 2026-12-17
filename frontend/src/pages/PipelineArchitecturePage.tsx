import { useMemo, useState } from 'react';
import {
  Background,
  Controls,
  MarkerType,
  ReactFlow,
  type Edge,
  type Node,
} from '@xyflow/react';
import '@xyflow/react/dist/style.css';
import { StatusBadge } from '../components/StatusBadge';
import type { PipelineBranch, PipelineStageDescriptor } from '../types/cif';

interface PipelineArchitecturePageProps {
  stages: PipelineStageDescriptor[];
}

const BRANCH_STYLES: Record<PipelineBranch, { bg: string; border: string; label: string }> = {
  input_preprocessing: { bg: '#0f274d', border: '#38bdf8', label: 'Input & Quality' },
  predictive_branch: { bg: '#1e1b4b', border: '#818cf8', label: 'Predictive Branch (Associational)' },
  causal_branch: { bg: '#0c2d48', border: '#3b82f6', label: 'Causal Branch (Interventional)' },
  integration_evaluation: { bg: '#0b323d', border: '#14b8a6', label: 'Integration & Robustness' },
  decision_output: { bg: '#1e293b', border: '#60a5fa', label: 'Decision & Abstention Gate' },
  feedback_monitoring: { bg: '#172554', border: '#f59e0b', label: 'Feedback & Monitoring' },
};

const NODE_POSITIONS: Record<number, { x: number; y: number }> = {
  1: { x: 20, y: 185 },
  2: { x: 230, y: 185 },
  // Predictive parallel branch (top)
  3: { x: 460, y: 40 },
  // Causal parallel branch (bottom)
  4: { x: 450, y: 270 },
  5: { x: 660, y: 270 },
  6: { x: 870, y: 270 },
  7: { x: 1080, y: 270 },
  8: { x: 1290, y: 270 },
  // Integration & evaluation
  9: { x: 1520, y: 60 },
  10: { x: 1520, y: 200 },
  11: { x: 1520, y: 340 },
  // Decision gate & dual pathways
  12: { x: 1760, y: 200 },
  13: { x: 2000, y: 95 },
  14: { x: 2000, y: 305 },
  // Monitoring & feedback loop back to Stage 2
  15: { x: 2240, y: 200 },
};

export function PipelineArchitecturePage({ stages }: PipelineArchitecturePageProps) {
  const [selectedStageNum, setSelectedStageNum] = useState<number>(12);

  const selectedStage =
    stages.find((s) => s.stage_number === selectedStageNum) ?? stages[0] ?? null;

  const nodes: Node[] = useMemo(
    () =>
      stages.map((stage) => {
        const styleMeta = BRANCH_STYLES[stage.branch];
        const isAbstain = stage.stage_number === 13;
        const isRecommend = stage.stage_number === 14;
        const borderColor = isAbstain
          ? '#f43f5e'
          : isRecommend
            ? '#10b981'
            : styleMeta.border;

        return {
          id: String(stage.stage_number),
          position: NODE_POSITIONS[stage.stage_number] ?? { x: stage.stage_number * 160, y: 180 },
          data: {
            label: (
              <div style={{ textAlign: 'left', lineHeight: 1.3 }}>
                <div
                  style={{
                    fontSize: '0.68rem',
                    fontFamily: 'var(--font-mono)',
                    color: borderColor,
                    fontWeight: 700,
                  }}
                >
                  STAGE {String(stage.stage_number).padStart(2, '0')} · {stage.planned_phase}
                </div>
                <div style={{ fontSize: '0.8rem', fontWeight: 600, color: '#eaf2ff', marginTop: 2 }}>
                  {stage.name}
                </div>
                <div
                  style={{
                    fontSize: '0.66rem',
                    color: '#fbbf24',
                    fontFamily: 'var(--font-mono)',
                    marginTop: 4,
                  }}
                >
                  [{stage.status}]
                </div>
              </div>
            ),
          },
          style: {
            width: 192,
            background: styleMeta.bg,
            border: `1.5px solid ${borderColor}`,
            borderRadius: 10,
            padding: '8px 10px',
            boxShadow:
              selectedStageNum === stage.stage_number
                ? `0 0 0 2px ${borderColor}, 0 0 22px rgba(56, 189, 248, 0.3)`
                : '0 4px 16px rgba(2, 6, 20, 0.45)',
          },
        };
      }),
    [stages, selectedStageNum]
  );

  const edges: Edge[] = useMemo(() => {
    const built: Edge[] = [];
    for (const stage of stages) {
      for (const target of stage.downstream_stages) {
        const isAbstainEdge = stage.stage_number === 12 && target === 13;
        const isRecommendEdge = stage.stage_number === 12 && target === 14;
        built.push({
          id: `e-${stage.stage_number}-${target}`,
          source: String(stage.stage_number),
          target: String(target),
          label: isAbstainEdge
            ? 'Insufficient Evidence'
            : isRecommendEdge
              ? 'Evidence Verified'
              : undefined,
          labelStyle: { fill: isAbstainEdge ? '#fda4af' : '#6ee7b7', fontSize: 10, fontWeight: 600 },
          labelBgStyle: { fill: '#081226', fillOpacity: 0.9 },
          style: {
            stroke: isAbstainEdge ? '#f43f5e' : isRecommendEdge ? '#10b981' : '#60a5fa',
            strokeWidth: 1.8,
          },
          markerEnd: {
            type: MarkerType.ArrowClosed,
            color: isAbstainEdge ? '#f43f5e' : isRecommendEdge ? '#10b981' : '#60a5fa',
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
          label: 'Feedback Loop: Monitoring → Data Quality & Preprocessing',
          labelStyle: { fill: '#fbbf24', fontSize: 11, fontWeight: 700 },
          labelBgStyle: { fill: '#081226', fillOpacity: 0.95 },
          style: {
            stroke: '#f59e0b',
            strokeWidth: 2.2,
            strokeDasharray: '6 4',
          },
          markerEnd: {
            type: MarkerType.ArrowClosed,
            color: '#f59e0b',
          },
        });
      }
    }
    return built;
  }, [stages]);

  return (
    <>
      <div className="cif-page-header">
        <div>
          <h2>15-Stage CIF Pipeline Architecture</h2>
          <p>
            Interactive directed architecture graph highlighting the parallel Predictive (Stage 3) and
            Causal (Stages 4–8) branches, Explainability/Reliability/Evidence integration (Stages 9–11),
            the Insufficient-Evidence Abstention gate (Stage 12 → 13), and the closed feedback loop
            (Stage 15 → 2). Click any stage node to inspect its contracts.
          </p>
        </div>
        <span className="cif-badge cif-badge-amber">All 15 Stages: Interface Only (Phase 1)</span>
      </div>

      <div className="cif-flow-canvas" aria-label="CIF 15-Stage Pipeline Architecture Graph">
        <ReactFlow
          nodes={nodes}
          edges={edges}
          fitView
          fitViewOptions={{ padding: 0.14 }}
          onNodeClick={(_, node) => setSelectedStageNum(Number(node.id))}
          nodesDraggable={false}
          nodesConnectable={false}
        >
          <Background color="rgba(96, 165, 250, 0.14)" gap={24} />
          <Controls showInteractive={false} />
        </ReactFlow>
      </div>

      {selectedStage && (
        <div className="cif-card">
          <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', flexWrap: 'wrap', gap: '0.75rem' }}>
            <div>
              <div className="cif-kpi-label">
                Stage {String(selectedStage.stage_number).padStart(2, '0')} Inspector ·{' '}
                {BRANCH_STYLES[selectedStage.branch].label}
              </div>
              <h3 style={{ marginTop: '0.3rem', fontSize: '1.15rem' }}>{selectedStage.name}</h3>
            </div>
            <div style={{ display: 'flex', gap: '0.5rem', alignItems: 'center' }}>
              <StatusBadge status={selectedStage.status} />
              <span className="cif-badge cif-badge-blue">{selectedStage.planned_phase}</span>
            </div>
          </div>

          <p style={{ color: 'var(--text-secondary)', fontSize: '0.9rem', lineHeight: 1.55 }}>
            {selectedStage.description}
          </p>

          <div className="cif-grid cif-grid-3" style={{ marginTop: '0.85rem' }}>
            <div>
              <div className="cif-kpi-label">Backend Package</div>
              <div className="cif-mono" style={{ marginTop: '0.35rem', color: 'var(--blue-bright)' }}>
                backend/cif/{selectedStage.backend_module}/
              </div>
              <div className="cif-mono" style={{ marginTop: '0.35rem', color: 'var(--text-muted)', fontSize: '0.78rem' }}>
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
              <div className="cif-kpi-label">Typed Inputs</div>
              <ul className="cif-list">
                {selectedStage.inputs.map((inp) => (
                  <li key={inp}>{inp}</li>
                ))}
              </ul>
            </div>

            <div>
              <div className="cif-kpi-label">Typed Outputs</div>
              <ul className="cif-list">
                {selectedStage.outputs.map((out) => (
                  <li key={out}>{out}</li>
                ))}
              </ul>
            </div>
          </div>
        </div>
      )}

      <div className="cif-card">
        <h3>Complete 15-Stage Architecture Specification</h3>
        <div className="cif-table-wrap">
          <table className="cif-table">
            <thead>
              <tr>
                <th>#</th>
                <th>Stage Name</th>
                <th>Branch</th>
                <th>Module</th>
                <th>Downstream / Feedback</th>
                <th>Status</th>
              </tr>
            </thead>
            <tbody>
              {stages.map((stage) => (
                <tr
                  key={stage.stage_id}
                  onClick={() => setSelectedStageNum(stage.stage_number)}
                  style={{ cursor: 'pointer' }}
                >
                  <td className="cif-mono">{String(stage.stage_number).padStart(2, '0')}</td>
                  <td style={{ color: 'var(--text-primary)', fontWeight: 600 }}>{stage.name}</td>
                  <td>{BRANCH_STYLES[stage.branch].label}</td>
                  <td className="cif-mono">{stage.backend_module}</td>
                  <td className="cif-mono">
                    {stage.downstream_stages.length > 0
                      ? `→ ${stage.downstream_stages.join(', ')}`
                      : '—'}
                    {stage.feedback_targets.length > 0 && (
                      <span style={{ color: '#fbbf24' }}>
                        {' '}
                        ↺ Stage {stage.feedback_targets.join(', ')}
                      </span>
                    )}
                  </td>
                  <td>
                    <StatusBadge status={stage.status} />
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>
    </>
  );
}
