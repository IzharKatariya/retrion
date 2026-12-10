import { useEffect, useState } from 'react';
import {
  ArrowRight,
  CheckCircle2,
  Cpu,
  Database,
  FlaskConical,
  Layers,
  ShieldCheck,
} from 'lucide-react';
import { api } from '../api/client';
import { MetricCard } from '../components/MetricCard';
import {
  STRATEGY_META,
  type HealthResponse,
  type IngestStatusResponse,
  type PageId,
  type RunSummary,
  type StrategyInfo,
} from '../types/api';

interface OverviewPageProps {
  health: HealthResponse | null;
  runs: RunSummary[];
  onNavigate: (page: PageId) => void;
  onSelectRun: (runId: string) => void;
}

export function OverviewPage({
  health,
  runs,
  onNavigate,
  onSelectRun,
}: OverviewPageProps) {
  const [ingestStatus, setIngestStatus] = useState<IngestStatusResponse | null>(
    null
  );
  const [strategies, setStrategies] = useState<StrategyInfo[]>([]);

  useEffect(() => {
    api.getIngestStatus().then(setIngestStatus).catch(() => {});
    api
      .getStrategies()
      .then((res) => setStrategies(res.strategies ?? []))
      .catch(() => {});
  }, []);

  const completedRuns = runs.filter((r) => r.status === 'completed');

  return (
    <div className="space-y-8">
      {}
      <div className="flex flex-wrap items-end justify-between gap-4 border-b border-[#233352] pb-5">
        <div>
          <span className="inline-flex items-center gap-1.5 rounded-full border border-[#2E86AB]/40 bg-[#2E86AB]/15 px-3 py-0.5 text-[11px] font-medium text-[#38BDF8]">
            <ShieldCheck className="h-3 w-3" /> Production RAG Evaluation Suite
          </span>
          <h1 className="mt-2.5 text-2xl font-bold tracking-tight text-slate-50">
            RETRION Platform Overview
          </h1>
          <p className="mt-1 max-w-2xl text-sm text-slate-400">
            Benchmark Naive, Hybrid (BM25 + Dense + RRF + MMR), HyDE, and
            Cross-Encoder RAG pipelines side by side across RAGAS faithfulness,
            TruLens groundedness, latency, and token economics.
          </p>
        </div>
        <button
          onClick={() => onNavigate('benchmark')}
          className="inline-flex items-center gap-2 rounded-lg bg-[#2E86AB] px-4 py-2.5 text-sm font-semibold text-white transition hover:bg-[#38BDF8] hover:text-slate-950"
        >
          <FlaskConical className="h-4 w-4" />
          New Benchmark
        </button>
      </div>

      {}
      <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-4">
        <MetricCard
          label="Active LLM Backend"
          value={health?.llm_provider?.toUpperCase() ?? 'OFFLINE'}
          sublabel={health?.llm_model ?? 'Awaiting API connection'}
          icon={<Cpu className="h-4 w-4" />}
          accent={health?.llm_connected ? 'teal' : 'default'}
        />
        <MetricCard
          label="Indexed Vectors"
          value={(ingestStatus?.total_vectors ?? 0).toLocaleString()}
          sublabel={
            ingestStatus?.all_ready
              ? 'All 3 chunker collections ready'
              : 'Ingest documents to start'
          }
          icon={<Database className="h-4 w-4" />}
          accent={ingestStatus?.all_ready ? 'emerald' : 'amber'}
        />
        <MetricCard
          label="Retrieval Strategies"
          value={strategies.length || 4}
          sublabel="Fixed · Semantic · Recursive chunkers"
          icon={<Layers className="h-4 w-4" />}
          accent="violet"
        />
        <MetricCard
          label="Completed Runs"
          value={completedRuns.length}
          sublabel={
            completedRuns[0]
              ? `Latest: ${completedRuns[0].run_id} (${completedRuns[0].dataset_name})`
              : 'No runs recorded yet'
          }
          icon={<CheckCircle2 className="h-4 w-4" />}
        />
      </div>

      {}
      <section>
        <h2 className="mb-3 text-sm font-semibold uppercase tracking-wider text-slate-400">
          Retrieval Pipelines Under Test
        </h2>
        <div className="grid gap-4 md:grid-cols-2">
          {strategies.map((s) => {
            const color = STRATEGY_META[s.strategy_id]?.color ?? '#38BDF8';
            return (
              <div
                key={s.strategy_id}
                className="rounded-xl border border-[#233352] bg-[#111A2E] p-5"
              >
                <div className="flex items-center justify-between">
                  <div className="flex items-center gap-2.5">
                    <span
                      className="h-2.5 w-2.5 rounded-full"
                      style={{ backgroundColor: color }}
                    />
                    <h3 className="font-semibold text-slate-100">{s.name}</h3>
                  </div>
                  <span className="rounded bg-[#17233B] px-2 py-0.5 font-mono text-[11px] text-slate-400">
                    {s.strategy_id}
                  </span>
                </div>
                <p className="mt-2.5 text-xs leading-relaxed text-slate-400">
                  {s.description}
                </p>
                <div className="mt-4 grid gap-2 rounded-lg bg-[#0E1628] p-3 text-xs">
                  <div>
                    <span className="text-slate-500">Retrieval: </span>
                    <span className="text-slate-300">{s.retrieval}</span>
                  </div>
                  <div>
                    <span className="text-slate-500">Reranking: </span>
                    <span className="text-slate-300">{s.reranking}</span>
                  </div>
                </div>
              </div>
            );
          })}
        </div>
      </section>

      {}
      <section>
        <div className="mb-3 flex items-center justify-between">
          <h2 className="text-sm font-semibold uppercase tracking-wider text-slate-400">
            Recent Benchmark Runs
          </h2>
          {runs.length > 0 && (
            <button
              onClick={() => onNavigate('results')}
              className="inline-flex items-center gap-1 text-xs font-medium text-[#38BDF8] hover:underline"
            >
              Open Analytics <ArrowRight className="h-3.5 w-3.5" />
            </button>
          )}
        </div>
        <div className="overflow-hidden rounded-xl border border-[#233352] bg-[#111A2E]">
          {runs.length === 0 ? (
            <div className="px-6 py-10 text-center text-sm text-slate-400">
              No benchmark runs yet. Head to{' '}
              <button
                onClick={() => onNavigate('benchmark')}
                className="font-medium text-[#38BDF8] hover:underline"
              >
                Ingest &amp; Benchmark
              </button>{' '}
              to evaluate your corpus.
            </div>
          ) : (
            <table className="w-full text-left text-xs">
              <thead className="border-b border-[#233352] bg-[#0E1628] text-slate-400">
                <tr>
                  <th className="px-4 py-3 font-semibold">Run ID</th>
                  <th className="px-4 py-3 font-semibold">Dataset</th>
                  <th className="px-4 py-3 font-semibold">Queries</th>
                  <th className="px-4 py-3 font-semibold">Strategies</th>
                  <th className="px-4 py-3 font-semibold">Status</th>
                  <th className="px-4 py-3 text-right font-semibold">Action</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-[#1B2A44]">
                {runs.slice(0, 8).map((run) => (
                  <tr
                    key={run.run_id}
                    className="transition hover:bg-[#152038]"
                  >
                    <td className="px-4 py-3 font-mono text-slate-200">
                      {run.run_id}
                    </td>
                    <td className="px-4 py-3 text-slate-300">
                      {run.dataset_name}
                    </td>
                    <td className="px-4 py-3 font-mono text-slate-300">
                      {run.num_queries}
                    </td>
                    <td className="px-4 py-3 text-slate-400">
                      {run.strategies.join(', ')}
                    </td>
                    <td className="px-4 py-3">
                      <span
                        className={`inline-flex rounded-full px-2 py-0.5 text-[11px] font-medium ${
                          run.status === 'completed'
                            ? 'bg-emerald-500/15 text-emerald-300'
                            : run.status === 'running'
                              ? 'bg-amber-500/15 text-amber-300'
                              : 'bg-rose-500/15 text-rose-300'
                        }`}
                      >
                        {run.status}
                      </span>
                    </td>
                    <td className="px-4 py-3 text-right">
                      <button
                        onClick={() => {
                          onSelectRun(run.run_id);
                          onNavigate('results');
                        }}
                        className="font-medium text-[#38BDF8] hover:underline"
                      >
                        View Results
                      </button>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          )}
        </div>
      </section>
    </div>
  );
}
