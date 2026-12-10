import { useEffect, useState } from 'react';
import { Award, Loader2, Trash2 } from 'lucide-react';
import { api } from '../api/client';
import {
  LatencyAccuracyScatter,
  LatencyBarChart,
  MetricGroupBarChart,
  ScoreHeatmap,
  StrategyRadarChart,
} from '../components/Charts';
import { MetricCard } from '../components/MetricCard';
import {
  STRATEGY_META,
  type BenchmarkResultsResponse,
  type ComparisonRow,
} from '../types/api';

interface ResultsPageProps {
  runId: string | null;
  onRunDeleted: () => void;
}

type ChartTab = 'overview' | 'ragas' | 'trulens' | 'latency' | 'table';

const METRIC_LABELS: Record<string, string> = {
  faithfulness: 'Faithfulness',
  answer_relevancy: 'Ans. Relevancy',
  context_precision: 'Ctx. Precision',
  context_recall: 'Ctx. Recall',
  groundedness: 'Groundedness',
  relevance: 'TruLens Rel.',
  coherence: 'Coherence',
};

export function ResultsPage({ runId, onRunDeleted }: ResultsPageProps) {
  const [data, setData] = useState<BenchmarkResultsResponse | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [tab, setTab] = useState<ChartTab>('overview');
  const [deleting, setDeleting] = useState(false);

  useEffect(() => {
    if (!runId) {
      setData(null);
      return;
    }
    setLoading(true);
    setError(null);
    api
      .getRunResults(runId)
      .then(setData)
      .catch((err) =>
        setError(err instanceof Error ? err.message : 'Failed to load results')
      )
      .finally(() => setLoading(false));
  }, [runId]);

  const handleDelete = async () => {
    if (!runId) return;
    setDeleting(true);
    try {
      await api.deleteRun(runId);
      onRunDeleted();
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Delete failed');
    } finally {
      setDeleting(false);
    }
  };

  if (!runId) {
    return (
      <div className="rounded-xl border border-dashed border-[#233352] bg-[#111A2E] p-12 text-center text-sm text-slate-400">
        Select a benchmark run in the sidebar or launch a new run to inspect
        metrics.
      </div>
    );
  }

  if (loading) {
    return (
      <div className="flex items-center justify-center py-24 text-slate-400">
        <Loader2 className="mr-2 h-5 w-5 animate-spin text-[#38BDF8]" />
        Loading run <span className="ml-1 font-mono">{runId}</span>...
      </div>
    );
  }

  if (error || !data) {
    return (
      <div className="rounded-xl border border-rose-500/40 bg-rose-950/30 p-6 text-sm text-rose-300">
        {error || 'No data found for this run.'}
      </div>
    );
  }

  const rows: ComparisonRow[] =
    data.comparison_table?.length > 0
      ? data.comparison_table
      : data.summary?.comparison_table ?? [];
  const bestPerMetric = data.summary?.best_per_metric ?? {};

  return (
    <div className="space-y-6">
      {}
      <div className="flex flex-wrap items-start justify-between gap-4 border-b border-[#233352] pb-4">
        <div>
          <div className="flex items-center gap-2.5">
            <h1 className="text-2xl font-bold tracking-tight text-slate-50">
              Benchmark Results
            </h1>
            <span className="rounded bg-[#17233B] px-2 py-0.5 font-mono text-xs text-[#38BDF8]">
              {data.run_id}
            </span>
          </div>
          <p className="mt-1 text-xs text-slate-400">
            Dataset: <strong className="text-slate-200">{data.dataset_name}</strong>{' '}
            · {data.num_queries} queries · {data.strategies.length} strategies ·{' '}
            {data.chunkers.length} chunker(s)
          </p>
        </div>
        <button
          onClick={handleDelete}
          disabled={deleting}
          className="inline-flex items-center gap-1.5 rounded-lg border border-rose-500/40 bg-rose-950/30 px-3 py-2 text-xs font-semibold text-rose-300 hover:bg-rose-950/60 disabled:opacity-40"
        >
          <Trash2 className="h-3.5 w-3.5" />
          Delete Run
        </button>
      </div>

      {}
      {Object.keys(bestPerMetric).length > 0 && (
        <section>
          <div className="mb-3 flex items-center gap-2 text-xs font-semibold uppercase tracking-wider text-slate-400">
            <Award className="h-4 w-4 text-amber-400" />
            Best Strategy per Metric
          </div>
          <div className="grid gap-3 sm:grid-cols-2 md:grid-cols-4 lg:grid-cols-7">
            {Object.entries(bestPerMetric).map(([metric, entry]) => (
              <MetricCard
                key={metric}
                label={METRIC_LABELS[metric] ?? metric}
                value={Number(entry.score ?? 0).toFixed(3)}
                sublabel={STRATEGY_META[entry.strategy]?.short ?? entry.strategy}
                accent="teal"
              />
            ))}
          </div>
        </section>
      )}

      {}
      <div className="inline-flex flex-wrap rounded-lg border border-[#233352] bg-[#0E1628] p-1">
        {(
          [
            { id: 'overview', label: 'Overview & Heatmap' },
            { id: 'ragas', label: 'RAGAS Metrics' },
            { id: 'trulens', label: 'TruLens Metrics' },
            { id: 'latency', label: 'Latency & Trade-offs' },
            { id: 'table', label: 'Full Matrix' },
          ] as const
        ).map((t) => (
          <button
            key={t.id}
            onClick={() => setTab(t.id)}
            className={`rounded-md px-3.5 py-1.5 text-xs font-semibold transition ${
              tab === t.id
                ? 'bg-[#2E86AB] text-white'
                : 'text-slate-400 hover:text-slate-100'
            }`}
          >
            {t.label}
          </button>
        ))}
      </div>

      {}
      {rows.length === 0 ? (
        <div className="rounded-xl border border-[#233352] bg-[#111A2E] p-8 text-center text-sm text-slate-400">
          No comparison rows found in this run summary.
        </div>
      ) : (
        <>
          {tab === 'overview' && (
            <div className="grid gap-6 lg:grid-cols-2">
              <div className="rounded-xl border border-[#233352] bg-[#111A2E] p-5">
                <h3 className="mb-1 text-sm font-semibold text-slate-100">
                  Multi-Metric Strategy Profile
                </h3>
                <p className="mb-4 text-xs text-slate-400">
                  Averaged across chunking strategies (higher area = stronger
                  overall quality).
                </p>
                <StrategyRadarChart rows={rows} />
              </div>
              <div className="rounded-xl border border-[#233352] bg-[#111A2E] p-5">
                <h3 className="mb-1 text-sm font-semibold text-slate-100">
                  Evaluation Score Heatmap
                </h3>
                <p className="mb-4 text-xs text-slate-400">
                  RAGAS &amp; TruLens scores across every strategy × chunker
                  combination.
                </p>
                <ScoreHeatmap rows={rows} />
              </div>
            </div>
          )}

          {tab === 'ragas' && (
            <div className="rounded-xl border border-[#233352] bg-[#111A2E] p-5">
              <h3 className="mb-4 text-sm font-semibold text-slate-100">
                RAGAS Evaluation Breakdown
              </h3>
              <MetricGroupBarChart rows={rows} mode="ragas" />
            </div>
          )}

          {tab === 'trulens' && (
            <div className="rounded-xl border border-[#233352] bg-[#111A2E] p-5">
              <h3 className="mb-4 text-sm font-semibold text-slate-100">
                TruLens RAG Triad Breakdown
              </h3>
              <MetricGroupBarChart rows={rows} mode="trulens" />
            </div>
          )}

          {tab === 'latency' && (
            <div className="grid gap-6 lg:grid-cols-2">
              <div className="rounded-xl border border-[#233352] bg-[#111A2E] p-5">
                <h3 className="mb-4 text-sm font-semibold text-slate-100">
                  Average vs. P95 Latency (ms)
                </h3>
                <LatencyBarChart rows={rows} />
              </div>
              <div className="rounded-xl border border-[#233352] bg-[#111A2E] p-5">
                <h3 className="mb-4 text-sm font-semibold text-slate-100">
                  Latency vs. Faithfulness (Bubble = Tokens)
                </h3>
                <LatencyAccuracyScatter rows={rows} />
              </div>
            </div>
          )}

          {tab === 'table' && (
            <div className="overflow-x-auto rounded-xl border border-[#233352] bg-[#111A2E]">
              <table className="w-full text-left text-xs">
                <thead className="border-b border-[#233352] bg-[#0E1628] text-slate-400">
                  <tr>
                    <th className="px-4 py-3 font-semibold">Strategy</th>
                    <th className="px-3 py-3 font-semibold">Chunker</th>
                    <th className="px-3 py-3 text-right font-semibold">Faith.</th>
                    <th className="px-3 py-3 text-right font-semibold">Ans Rel.</th>
                    <th className="px-3 py-3 text-right font-semibold">Ctx Prec.</th>
                    <th className="px-3 py-3 text-right font-semibold">Ctx Rec.</th>
                    <th className="px-3 py-3 text-right font-semibold">Ground.</th>
                    <th className="px-3 py-3 text-right font-semibold">Avg ms</th>
                    <th className="px-3 py-3 text-right font-semibold">P95 ms</th>
                    <th className="px-3 py-3 text-right font-semibold">Tokens</th>
                    <th className="px-4 py-3 text-right font-semibold">Cost ($)</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-[#1B2A44] font-mono tabular-nums">
                  {rows.map((r, i) => (
                    <tr
                      key={`${r.strategy}-${r.chunker}-${i}`}
                      className="hover:bg-[#152038]"
                    >
                      <td className="px-4 py-3 font-sans font-medium text-slate-100">
                        {STRATEGY_META[r.strategy]?.label ?? r.strategy}
                      </td>
                      <td className="px-3 py-3 text-slate-400">{r.chunker}</td>
                      <td className="px-3 py-3 text-right text-slate-200">
                        {r.faithfulness.toFixed(3)}
                      </td>
                      <td className="px-3 py-3 text-right text-slate-200">
                        {r.answer_relevancy.toFixed(3)}
                      </td>
                      <td className="px-3 py-3 text-right text-slate-200">
                        {r.context_precision.toFixed(3)}
                      </td>
                      <td className="px-3 py-3 text-right text-slate-200">
                        {r.context_recall.toFixed(3)}
                      </td>
                      <td className="px-3 py-3 text-right text-emerald-300">
                        {r.groundedness.toFixed(3)}
                      </td>
                      <td className="px-3 py-3 text-right text-slate-300">
                        {Math.round(r.avg_latency_ms).toLocaleString()}
                      </td>
                      <td className="px-3 py-3 text-right text-slate-300">
                        {Math.round(r.p95_latency_ms).toLocaleString()}
                      </td>
                      <td className="px-3 py-3 text-right text-slate-300">
                        {Math.round(r.avg_tokens).toLocaleString()}
                      </td>
                      <td className="px-4 py-3 text-right text-slate-300">
                        {Number(r.total_cost_usd ?? 0).toFixed(5)}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
        </>
      )}
    </div>
  );
}
