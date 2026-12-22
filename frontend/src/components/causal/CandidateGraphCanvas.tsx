import { useMemo } from 'react';
import {
  Background,
  Controls,
  MarkerType,
  ReactFlow,
  type Edge,
  type Node,
} from '@xyflow/react';
import '@xyflow/react/dist/style.css';
import type {
  CandidateCausalGraph,
  CandidateGraphEdge,
  CandidateGraphNode,
} from '../../types/cif';

interface CandidateGraphCanvasProps {
  graph: CandidateCausalGraph;
  selectedNodeId: string | null;
  selectedEdgeId: string | null;
  onSelectNode: (node: CandidateGraphNode) => void;
  onSelectEdge: (edge: CandidateGraphEdge) => void;
}

const ROLE_COLORS: Record<string, string> = {
  treatment: '#59171B',
  outcome: '#1A6852',
  confounder: '#9A5A12',
  mediator: '#4C3B78',
  instrument: '#0F6B6B',
  unassigned: '#786063',
};

export function CandidateGraphCanvas({
  graph,
  selectedNodeId,
  selectedEdgeId,
  onSelectNode,
  onSelectEdge,
}: CandidateGraphCanvasProps) {
  const nodes: Node[] = useMemo(() => {
    const hasTiers = graph.nodes.some((n) => n.temporal_tier !== null);
    const tierBuckets = new Map<number, CandidateGraphNode[]>();

    if (hasTiers) {
      for (const n of graph.nodes) {
        const tier = n.temporal_tier ?? 99;
        const arr = tierBuckets.get(tier) ?? [];
        arr.push(n);
        tierBuckets.set(tier, arr);
      }
    }

    const sortedTiers = Array.from(tierBuckets.keys()).sort((a, b) => a - b);

    return graph.nodes.map((node, idx) => {
      let x = 0;
      let y = 0;

      if (hasTiers) {
        const tier = node.temporal_tier ?? 99;
        const tierColIdx = sortedTiers.indexOf(tier);
        const bucket = tierBuckets.get(tier) ?? [];
        const rowIdx = bucket.findIndex((b) => b.node_id === node.node_id);
        x = 60 + tierColIdx * 260;
        y = 70 + rowIdx * 130;
      } else {
        const count = Math.max(graph.nodes.length, 1);
        const radius = Math.max(150, count * 38);
        const angle = (2 * Math.PI * idx) / count - Math.PI / 2;
        x = Math.round(320 + radius * Math.cos(angle));
        y = Math.round(220 + radius * Math.sin(angle));
      }

      const accent = ROLE_COLORS[node.variable_role] ?? '#59171B';
      const isSelected = selectedNodeId === node.node_id;

      return {
        id: node.node_id,
        position: { x, y },
        data: {
          label: (
            <div style={{ textAlign: 'left', lineHeight: 1.3 }}>
              <div style={{ fontSize: '0.66rem', fontFamily: 'var(--font-mono)', color: accent, fontWeight: 700 }}>
                {node.variable_role.toUpperCase()}
                {node.temporal_tier !== null ? ` · T${node.temporal_tier}` : ''}
              </div>
              <div style={{ fontSize: '0.84rem', fontWeight: 700, color: '#231214', marginTop: 2 }}>
                {node.feature_name}
              </div>
              <div style={{ fontSize: '0.65rem', fontFamily: 'var(--font-mono)', color: '#7C6568', marginTop: 2 }}>
                {node.data_type}
              </div>
            </div>
          ),
        },
        style: {
          width: 178,
          background: '#FFFDFA',
          border: '1px solid rgba(89, 23, 27, 0.22)',
          borderTop: `3px solid ${accent}`,
          borderRadius: 4,
          padding: '8px 10px',
          boxShadow: isSelected
            ? `0 0 0 2px ${accent}, 0 6px 18px rgba(42, 9, 12, 0.16)`
            : '0 2px 6px rgba(42, 9, 12, 0.06)',
        },
      };
    });
  }, [graph.nodes, selectedNodeId]);

  const edges: Edge[] = useMemo(
    () =>
      graph.edges.map((edge) => {
        const isUser = edge.origin === 'user_domain_knowledge';
        const isUndirected = edge.edge_type === 'undirected';
        const isPartial = edge.edge_type === 'partially_directed';
        const isUnresolved = edge.edge_type === 'unresolved';
        const isSelected = selectedEdgeId === edge.edge_id;

        const color = isUser
          ? '#1A6852'
          : isUndirected
            ? '#9A5A12'
            : isPartial
              ? '#4C3B78'
              : isUnresolved
                ? '#A61C3C'
                : '#59171B';

        const labelParts: string[] = [];
        if (isUser) labelParts.push('domain');
        if (isUndirected) labelParts.push('undirected');
        if (isPartial) labelParts.push('partial');
        if (isUnresolved) labelParts.push('unresolved');
        if (edge.stability_frequency !== null) {
          labelParts.push(`stab ${(edge.stability_frequency * 100).toFixed(0)}%`);
        }

        return {
          id: edge.edge_id,
          source: edge.source,
          target: edge.target,
          label: labelParts.length > 0 ? labelParts.join(' · ') : undefined,
          labelStyle: { fill: color, fontSize: 10, fontWeight: 600, fontFamily: 'IBM Plex Mono, monospace' },
          labelBgStyle: { fill: '#FFFDFA', fillOpacity: 0.96 },
          style: {
            stroke: color,
            strokeWidth: isSelected ? 3.2 : 2,
            strokeDasharray: isUndirected
              ? '7 4'
              : isPartial
                ? '4 3'
                : isUnresolved
                  ? '2 3'
                  : undefined,
          },
          markerEnd:
            isUndirected
              ? undefined
              : {
                  type: MarkerType.ArrowClosed,
                  color,
                },
          markerStart: isUnresolved
            ? {
                type: MarkerType.ArrowClosed,
                color,
              }
            : undefined,
        };
      }),
    [graph.edges, selectedEdgeId]
  );

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: '0.65rem' }}>
      <div style={{ display: 'flex', gap: '0.55rem', flexWrap: 'wrap', fontSize: '0.76rem' }}>
        <span className="cif-badge cif-badge-emerald">Solid Emerald: User Domain Edge</span>
        <span className="cif-badge cif-badge-burgundy">Solid Burgundy: Candidate Directed Edge</span>
        <span className="cif-badge cif-badge-amber">Dashed Amber: Undirected (Equivalence)</span>
        <span className="cif-badge cif-badge-rose">Dotted Rose: Unresolved / Bidirected</span>
      </div>

      <div className="cif-flow-canvas" style={{ height: 470 }} aria-label="Candidate Causal Graph Canvas">
        <ReactFlow
          nodes={nodes}
          edges={edges}
          fitView
          fitViewOptions={{ padding: 0.22 }}
          onNodeClick={(_, n) => {
            const matched = graph.nodes.find((gn) => gn.node_id === n.id);
            if (matched) onSelectNode(matched);
          }}
          onEdgeClick={(_, e) => {
            const matched = graph.edges.find((ge) => ge.edge_id === e.id);
            if (matched) onSelectEdge(matched);
          }}
          nodesConnectable={false}
        >
          <Background color="rgba(89, 23, 27, 0.1)" gap={24} />
          <Controls showInteractive={false} />
        </ReactFlow>
      </div>
    </div>
  );
}
