import { useState } from 'react';
import { ArrowRight, FolderKanban, ShieldAlert, ShieldCheck, Trash2 } from 'lucide-react';
import type { NavPageId } from './DashboardPage';
import { cifApi, formatApiError } from '../services/api';
import type {
  AuthMeResponse,
  DatasetMetadata,
  DecisionSummary,
  DiscoveryResultRecord,
  EstimationResultRecord,
  ExperimentRecord,
  IdentificationResultRecord,
  RecommendationSummary,
  TrainedModelMetadata,
} from '../types/cif';

interface PersonalResultsPageProps {
  auth: AuthMeResponse | null;
  datasets: DatasetMetadata[];
  models: TrainedModelMetadata[];
  discoveryResults: DiscoveryResultRecord[];
  identifications: IdentificationResultRecord[];
  estimations: EstimationResultRecord[];
  decisions: DecisionSummary[];
  recommendations: RecommendationSummary[];
  experiments: ExperimentRecord[];
  onNavigate: (page: NavPageId, subTab?: string) => void;
  onRefreshAll: () => Promise<void>;
}

export function PersonalResultsPage({
  auth,
  datasets,
  models,
  discoveryResults,
  identifications,
  estimations,
  decisions,
  recommendations,
  experiments,
  onNavigate,
  onRefreshAll,
}: PersonalResultsPageProps) {
  const canDelete = Boolean(auth?.capabilities?.can_delete_own_artifacts);
  const [busyId, setBusyId] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [statusMessage, setStatusMessage] = useState<string | null>(null);

  const handleDeleteDataset = async (datasetId: string) => {
    setBusyId(datasetId);
    setError(null);
    setStatusMessage(null);
    try {
      await cifApi.deleteUserDataset(datasetId);
      setStatusMessage(`Deleted dataset '${datasetId}' from your workspace.`);
      await onRefreshAll();
    } catch (err) {
      setError(formatApiError(err, 'Failed to delete dataset.'));
    } finally {
      setBusyId(null);
    }
  };

  const handleDeleteArtifact = async (artifactType: string, artifactId: string) => {
    setBusyId(`${artifactType}:${artifactId}`);
    setError(null);
    setStatusMessage(null);
    try {
      await cifApi.deleteUserArtifact(artifactType, artifactId);
      setStatusMessage(`Deleted ${artifactType} '${artifactId}'.`);
      await onRefreshAll();
    } catch (err) {
      setError(formatApiError(err, 'Failed to delete artifact.'));
    } finally {
      setBusyId(null);
    }
  };

  const rows: Array<{
    type: string;
    id: string;
    label: string;
    targetPage: NavPageId;
    subTab?: string;
  }> = [
    ...datasets.map((d) => ({
      type: 'dataset',
      id: d.dataset_id,
      label: `${d.name} (${d.record_count ?? 'schema'} × ${d.features.length})`,
      targetPage: 'data_intelligence' as NavPageId,
    })),
    ...models.map((m) => ({
      type: 'model',
      id: m.model_id,
      label: `${m.algorithm} · target ${m.target_column}`,
      targetPage: 'predictive_causal' as NavPageId,
    })),
    ...discoveryResults.map((r) => ({
      type: 'discovery_result',
      id: r.result_id,
      label: `Graph ${r.graph_id || r.result_id} · ${r.algorithm}`,
      targetPage: 'causal_discovery_identification' as NavPageId,
      subTab: 'discovery',
    })),
    ...identifications.map((r) => ({
      type: 'identification',
      id: r.identification_id,
      label: `${r.treatment} → ${r.outcome} (${r.is_identifiable ? 'identifiable' : 'refused'})`,
      targetPage: 'causal_discovery_identification' as NavPageId,
      subTab: 'identification',
    })),
    ...estimations.map((r) => ({
      type: 'estimation',
      id: r.estimation_id,
      label: `${r.estimator} · ${r.treatment} → ${r.outcome}`,
      targetPage: 'effect_counterfactuals' as NavPageId,
      subTab: 'estimation',
    })),
    ...decisions.map((d) => ({
      type: 'decision',
      id: d.decision_id,
      label: d.name || d.decision_id,
      targetPage: 'decision_recommendations' as NavPageId,
      subTab: 'decisions',
    })),
    ...recommendations.map((r) => ({
      type: 'recommendation',
      id: r.recommendation_id,
      label: r.selected_option_name || r.recommendation_id,
      targetPage: 'decision_recommendations' as NavPageId,
      subTab: 'recommendations',
    })),
    ...experiments.map((e) => ({
      type: 'experiment',
      id: e.experiment_id,
      label: e.name,
      targetPage: 'experiments' as NavPageId,
    })),
  ];

  return (
    <section className="cif-page">
      <div className="cif-page-header">
        <div>
          <span className="cif-eyebrow">Personal Workspace · Results &amp; Provenance History</span>
          <h2 style={{ display: 'flex', alignItems: 'center', gap: 10 }}>
            <FolderKanban size={20} aria-hidden="true" /> My Workspace Results ({rows.length})
          </h2>
          <p className="cif-muted">
            All datasets, trained predictive models, causal graphs, identification proofs,
            estimations, decisions, and experiments persisted in your isolated workspace.
          </p>
        </div>
      </div>

      {error && (
        <div className="cif-alert cif-alert-error" role="alert">
          <ShieldAlert size={15} aria-hidden="true" /> {error}
        </div>
      )}
      {statusMessage && (
        <div className="cif-alert cif-alert-success" role="status">
          <ShieldCheck size={15} aria-hidden="true" /> {statusMessage}
        </div>
      )}

      <div className="cif-card">
        {rows.length === 0 ? (
          <div style={{ padding: '1.25rem 0' }}>
            <p className="cif-muted">
              Your private workspace has no saved datasets or analysis artifacts yet.
            </p>
            <button
              type="button"
              className="cif-btn-primary"
              onClick={() => onNavigate('data_intelligence')}
            >
              Upload Your First Dataset <ArrowRight size={14} aria-hidden="true" />
            </button>
          </div>
        ) : (
          <div className="cif-table-wrap">
            <table className="cif-table">
              <thead>
                <tr>
                  <th>Category</th>
                  <th>Artifact ID</th>
                  <th>Summary</th>
                  <th>Actions</th>
                </tr>
              </thead>
              <tbody>
                {rows.map((row) => {
                  const key = `${row.type}:${row.id}`;
                  return (
                    <tr key={key}>
                      <td>
                        <code>{row.type}</code>
                      </td>
                      <td>
                        <code>{row.id}</code>
                      </td>
                      <td>{row.label}</td>
                      <td style={{ display: 'flex', gap: 6 }}>
                        <button
                          type="button"
                          className="cif-btn-secondary"
                          onClick={() => onNavigate(row.targetPage, row.subTab)}
                        >
                          Open <ArrowRight size={12} aria-hidden="true" />
                        </button>
                        {canDelete && (
                          <button
                            type="button"
                            className="cif-btn-secondary"
                            disabled={busyId === row.id || busyId === key}
                            onClick={() =>
                              row.type === 'dataset'
                                ? void handleDeleteDataset(row.id)
                                : void handleDeleteArtifact(row.type, row.id)
                            }
                            aria-label={`Delete ${row.type} ${row.id}`}
                          >
                            <Trash2 size={13} aria-hidden="true" />
                          </button>
                        )}
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        )}
      </div>
    </section>
  );
}
