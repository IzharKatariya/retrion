import { useCallback, useEffect, useState } from 'react';
import { api } from './api/client';
import { Sidebar } from './components/Sidebar';
import { BenchmarkPage } from './pages/BenchmarkPage';
import { InspectorPage } from './pages/InspectorPage';
import { OverviewPage } from './pages/OverviewPage';
import { ResultsPage } from './pages/ResultsPage';
import type { HealthResponse, PageId, RunSummary } from './types/api';

export default function App() {
  const [activePage, setActivePage] = useState<PageId>('overview');
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [healthError, setHealthError] = useState<string | null>(null);
  const [runs, setRuns] = useState<RunSummary[]>([]);
  const [selectedRunId, setSelectedRunId] = useState<string | null>(null);
  const [refreshing, setRefreshing] = useState(false);

  const refreshAll = useCallback(async (preferRunId?: string) => {
    setRefreshing(true);
    try {
      const [h, r] = await Promise.allSettled([
        api.getHealth(),
        api.listRuns(20),
      ]);

      if (h.status === 'fulfilled') {
        setHealth(h.value);
        setHealthError(null);
      } else {
        setHealth(null);
        setHealthError('API Unreachable');
      }

      if (r.status === 'fulfilled') {
        const list = r.value.runs ?? [];
        setRuns(list);
        setSelectedRunId((current) => {
          if (preferRunId) return preferRunId;
          if (current && list.some((x) => x.run_id === current)) return current;
          return list[0]?.run_id ?? null;
        });
      }
    } finally {
      setRefreshing(false);
    }
  }, []);

  useEffect(() => {
    void refreshAll();
  }, [refreshAll]);

  return (
    <div className="flex min-h-screen bg-[#0B1120] text-slate-100">
      <Sidebar
        activePage={activePage}
        onNavigate={setActivePage}
        health={health}
        healthError={healthError}
        runs={runs}
        selectedRunId={selectedRunId}
        onSelectRun={setSelectedRunId}
        onRefresh={() => void refreshAll()}
        refreshing={refreshing}
      />

      <main className="h-screen flex-1 overflow-y-auto px-6 py-6 lg:px-10 lg:py-8">
        <div className="mx-auto max-w-7xl">
          {activePage === 'overview' && (
            <OverviewPage
              health={health}
              runs={runs}
              onNavigate={setActivePage}
              onSelectRun={setSelectedRunId}
            />
          )}

          {activePage === 'benchmark' && (
            <BenchmarkPage
              onDataChanged={() => void refreshAll()}
              onBenchmarkComplete={(runId) => void refreshAll(runId)}
              onNavigate={setActivePage}
            />
          )}

          {activePage === 'results' && (
            <ResultsPage
              runId={selectedRunId}
              onRunDeleted={() => void refreshAll()}
            />
          )}

          {activePage === 'inspector' && (
            <InspectorPage runId={selectedRunId} />
          )}
        </div>
      </main>
    </div>
  );
}
