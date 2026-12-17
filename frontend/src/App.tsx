import { useCallback, useEffect, useState } from 'react';
import { Layout } from './components/Layout';
import { DashboardPage, type NavPageId } from './pages/DashboardPage';
import { DatasetsPage } from './pages/DatasetsPage';
import { DomainsPage } from './pages/DomainsPage';
import { ExperimentsPage } from './pages/ExperimentsPage';
import { PipelineArchitecturePage } from './pages/PipelineArchitecturePage';
import { ProjectOverviewPage } from './pages/ProjectOverviewPage';
import { SystemStatusPage } from './pages/SystemStatusPage';
import { cifApi } from './services/api';
import type {
  BackendModuleDescriptor,
  ContractSchemasSummary,
  DatasetMetadata,
  DomainAdapterSummary,
  DomainType,
  ExperimentRecord,
  HealthResponse,
  PipelineStageDescriptor,
} from './types/cif';

export function App() {
  const [activePage, setActivePage] = useState<NavPageId>('dashboard');
  const [selectedDomain, setSelectedDomain] = useState<DomainType>('healthcare');

  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [stages, setStages] = useState<PipelineStageDescriptor[]>([]);
  const [modules, setModules] = useState<BackendModuleDescriptor[]>([]);
  const [domains, setDomains] = useState<DomainAdapterSummary[]>([]);
  const [datasets, setDatasets] = useState<DatasetMetadata[]>([]);
  const [experiments, setExperiments] = useState<ExperimentRecord[]>([]);
  const [schemas, setSchemas] = useState<ContractSchemasSummary | null>(null);
  const [apiError, setApiError] = useState<string | null>(null);

  const loadBackendData = useCallback(async () => {
    try {
      const [
        healthRes,
        stagesRes,
        modulesRes,
        domainsRes,
        datasetsRes,
        experimentsRes,
        schemasRes,
      ] = await Promise.all([
        cifApi.getHealth(),
        cifApi.getPipelineStages(),
        cifApi.getBackendModules(),
        cifApi.getDomains(),
        cifApi.getDatasets(),
        cifApi.getExperiments(),
        cifApi.getContractSchemas(),
      ]);

      setHealth(healthRes);
      setStages(stagesRes);
      setModules(modulesRes);
      setDomains(domainsRes);
      setDatasets(datasetsRes);
      setExperiments(experimentsRes);
      setSchemas(schemasRes);
      setApiError(null);
    } catch {
      setHealth(null);
      setApiError(
        `Backend API at ${cifApi.getBaseUrl()} is unreachable. Start FastAPI with 'uvicorn cif.main:app --reload' in backend/.`
      );
    }
  }, []);

  useEffect(() => {
    void loadBackendData();
  }, [loadBackendData]);

  const refreshDatasets = useCallback(async () => {
    const updated = await cifApi.getDatasets();
    setDatasets(updated);
  }, []);

  const refreshExperiments = useCallback(async () => {
    const updated = await cifApi.getExperiments();
    setExperiments(updated);
  }, []);

  return (
    <Layout
      activePage={activePage}
      onNavigate={setActivePage}
      selectedDomain={selectedDomain}
      health={health}
    >
      {activePage === 'dashboard' && (
        <DashboardPage
          health={health}
          stages={stages}
          domains={domains}
          datasets={datasets}
          experiments={experiments}
          schemas={schemas}
          selectedDomain={selectedDomain}
          onNavigate={setActivePage}
        />
      )}
      {activePage === 'overview' && <ProjectOverviewPage />}
      {activePage === 'datasets' && (
        <DatasetsPage
          datasets={datasets}
          selectedDomain={selectedDomain}
          onDatasetRegistered={refreshDatasets}
        />
      )}
      {activePage === 'domains' && (
        <DomainsPage
          domains={domains}
          selectedDomain={selectedDomain}
          onSelectDomain={setSelectedDomain}
        />
      )}
      {activePage === 'pipeline' && <PipelineArchitecturePage stages={stages} />}
      {activePage === 'experiments' && (
        <ExperimentsPage
          experiments={experiments}
          selectedDomain={selectedDomain}
          onExperimentCreated={refreshExperiments}
        />
      )}
      {activePage === 'status' && (
        <SystemStatusPage
          health={health}
          modules={modules}
          apiError={apiError}
          onRefresh={loadBackendData}
        />
      )}
    </Layout>
  );
}

export default App;
