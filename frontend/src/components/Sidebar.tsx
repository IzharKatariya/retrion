import {
  Activity,
  BarChart3,
  Cpu,
  Database,
  FlaskConical,
  Layers,
  LayoutDashboard,
  RefreshCw,
  SearchCheck,
} from 'lucide-react';
import type { HealthResponse, PageId, RunSummary } from '../types/api';

interface SidebarProps {
  activePage: PageId;
  onNavigate: (page: PageId) => void;
  health: HealthResponse | null;
  healthError: string | null;
  runs: RunSummary[];
  selectedRunId: string | null;
  onSelectRun: (runId: string) => void;
  onRefresh: () => void;
  refreshing: boolean;
}

const NAV_ITEMS: { id: PageId; label: string; icon: typeof LayoutDashboard }[] = [
  { id: 'overview', label: 'Overview', icon: LayoutDashboard },
  { id: 'benchmark', label: 'Ingest & Benchmark', icon: FlaskConical },
  { id: 'results', label: 'Results & Analytics', icon: BarChart3 },
  { id: 'inspector', label: 'Query Inspector', icon: SearchCheck },
];

function StatusDot({ ok, warn }: { ok: boolean; warn?: boolean }) {
  const color = ok
    ? 'bg-emerald-400 shadow-[0_0_8px_rgba(52,211,153,0.6)]'
    : warn
      ? 'bg-amber-400'
      : 'bg-rose-500';
  return <span className={`inline-block h-2 w-2 rounded-full ${color}`} />;
}

export function Sidebar({
  activePage,
  onNavigate,
  health,
  healthError,
  runs,
  selectedRunId,
  onSelectRun,
  onRefresh,
  refreshing,
}: SidebarProps) {
  const providerLabel = health?.llm_provider
    ? health.llm_provider.toUpperCase()
    : 'LLM';

  return (
    <aside className="flex h-screen w-64 shrink-0 flex-col border-r border-[#233352] bg-[#0E1628]">
      {}
      <div className="flex items-center justify-between border-b border-[#233352] px-5 py-4">
        <div className="flex items-center gap-2.5">
          <div className="flex h-8 w-8 items-center justify-center rounded-lg bg-[#2E86AB]/20 text-[#38BDF8] ring-1 ring-[#2E86AB]/50">
            <Layers className="h-4 w-4" />
          </div>
          <div>
            <div className="text-sm font-bold tracking-wider text-slate-50">
              RETRION
            </div>
            <div className="text-[11px] text-slate-400">RAG Benchmarker</div>
          </div>
        </div>
        <button
          onClick={onRefresh}
          disabled={refreshing}
          title="Refresh system status & runs"
          className="rounded-md p-1.5 text-slate-400 transition hover:bg-[#17233B] hover:text-slate-100 disabled:opacity-50"
        >
          <RefreshCw className={`h-3.5 w-3.5 ${refreshing ? 'animate-spin' : ''}`} />
        </button>
      </div>

      {}
      <nav className="space-y-1 px-3 py-4">
        {NAV_ITEMS.map((item) => {
          const Icon = item.icon;
          const active = activePage === item.id;
          return (
            <button
              key={item.id}
              onClick={() => onNavigate(item.id)}
              className={`flex w-full items-center gap-3 rounded-lg px-3 py-2.5 text-left text-sm font-medium transition ${
                active
                  ? 'bg-[#2E86AB]/20 text-[#38BDF8] ring-1 ring-[#2E86AB]/40'
                  : 'text-slate-300 hover:bg-[#17233B] hover:text-white'
              }`}
            >
              <Icon className="h-4 w-4 shrink-0" />
              <span>{item.label}</span>
            </button>
          );
        })}
      </nav>

      {}
      <div className="border-t border-[#233352] px-4 py-4">
        <label className="mb-2 block text-[11px] font-semibold uppercase tracking-wider text-slate-400">
          Active Benchmark Run
        </label>
        {runs.length > 0 ? (
          <select
            value={selectedRunId ?? ''}
            onChange={(e) => onSelectRun(e.target.value)}
            className="w-full rounded-lg border border-[#233352] bg-[#111A2E] px-2.5 py-2 font-mono text-xs text-slate-200 focus:border-[#38BDF8] focus:outline-none"
          >
            {runs.map((run) => (
              <option key={run.run_id} value={run.run_id}>
                [{run.run_id}] {run.dataset_name} ({run.num_queries}q)
              </option>
            ))}
          </select>
        ) : (
          <div className="rounded-lg border border-dashed border-[#233352] px-3 py-2 text-xs text-slate-500">
            No completed runs yet
          </div>
        )}
      </div>

      {}
      <div className="mt-auto border-t border-[#233352] px-4 py-4">
        <div className="mb-2.5 flex items-center justify-between text-[11px] font-semibold uppercase tracking-wider text-slate-400">
          <span>System Telemetry</span>
          <Activity className="h-3.5 w-3.5 text-[#38BDF8]" />
        </div>

        {healthError ? (
          <div className="rounded-lg border border-rose-500/40 bg-rose-950/30 px-3 py-2 text-xs text-rose-300">
            API Unreachable
          </div>
        ) : (
          <div className="space-y-2 text-xs">
            <div className="flex items-center justify-between text-slate-300">
              <span className="flex items-center gap-2">
                <Cpu className="h-3.5 w-3.5 text-slate-400" />
                {providerLabel}
              </span>
              <span className="flex items-center gap-1.5 font-mono text-[11px] text-slate-400">
                <StatusDot ok={Boolean(health?.llm_connected)} />
                {health?.llm_connected ? 'Online' : 'Offline'}
              </span>
            </div>
            <div className="flex items-center justify-between text-slate-300">
              <span className="flex items-center gap-2">
                <Database className="h-3.5 w-3.5 text-slate-400" />
                ChromaDB
              </span>
              <span className="flex items-center gap-1.5 font-mono text-[11px] text-slate-400">
                <StatusDot ok={Boolean(health?.chroma_connected)} />
                {health?.chroma_connected ? 'Ready' : 'Error'}
              </span>
            </div>
            <div className="flex items-center justify-between text-slate-300">
              <span className="flex items-center gap-2">
                <Layers className="h-3.5 w-3.5 text-slate-400" />
                Vector Index
              </span>
              <span className="flex items-center gap-1.5 font-mono text-[11px] text-slate-400">
                <StatusDot ok={Boolean(health?.collections_ready)} warn />
                {health?.collections_ready ? 'Indexed' : 'Empty'}
              </span>
            </div>
            {health?.llm_model && (
              <div className="mt-2 truncate rounded bg-[#111A2E] px-2 py-1 font-mono text-[11px] text-slate-400">
                model: {health.llm_model}
              </div>
            )}
          </div>
        )}
      </div>
    </aside>
  );
}
