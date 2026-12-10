import { useEffect, useMemo, useState } from 'react';
import { ChevronDown, ChevronRight, Loader2, Search } from 'lucide-react';
import { api } from '../api/client';
import {
  CHUNKER_IDS,
  STRATEGY_IDS,
  STRATEGY_META,
  type QueryResultItem,
} from '../types/api';

interface InspectorPageProps {
  runId: string | null;
}

export function InspectorPage({ runId }: InspectorPageProps) {
  const [items, setItems] = useState<QueryResultItem[]>([]);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [strategyFilter, setStrategyFilter] = useState<string>('all');
  const [chunkerFilter, setChunkerFilter] = useState<string>('all');
  const [search, setSearch] = useState('');
  const [expandedIdx, setExpandedIdx] = useState<number | null>(0);
  const [compareMode, setCompareMode] = useState(false);
  const [selectedQuery, setSelectedQuery] = useState<string>('');

  useEffect(() => {
    if (!runId) {
      setItems([]);
      return;
    }
    setLoading(true);
    setError(null);
    api
      .getRunQueries(runId, 500)
      .then((res) => {
        const list = res.results ?? [];
        setItems(list);
        if (list[0]) setSelectedQuery(list[0].query);
      })
      .catch((err) =>
        setError(err instanceof Error ? err.message : 'Failed to load queries')
      )
      .finally(() => setLoading(false));
  }, [runId]);

  const uniqueQueries = useMemo(
    () => Array.from(new Set(items.map((i) => i.query))),
    [items]
  );

  const filtered = useMemo(() => {
    return items.filter((item) => {
      if (strategyFilter !== 'all' && item.strategy !== strategyFilter)
        return false;
      if (chunkerFilter !== 'all' && item.chunker !== chunkerFilter)
        return false;
      if (
        search.trim() &&
        !item.query.toLowerCase().includes(search.toLowerCase()) &&
        !item.answer.toLowerCase().includes(search.toLowerCase())
      ) {
        return false;
      }
      return true;
    });
  }, [items, strategyFilter, chunkerFilter, search]);

  const comparedItems = useMemo(
    () => items.filter((i) => i.query === selectedQuery),
    [items, selectedQuery]
  );

  if (!runId) {
    return (
      <div className="rounded-xl border border-dashed border-[#233352] bg-[#111A2E] p-12 text-center text-sm text-slate-400">
        Select a completed benchmark run in the sidebar to inspect individual
        queries and retrieved contexts.
      </div>
    );
  }

  if (loading) {
    return (
      <div className="flex items-center justify-center py-24 text-slate-400">
        <Loader2 className="mr-2 h-5 w-5 animate-spin text-[#38BDF8]" />
        Loading per-query records...
      </div>
    );
  }

  if (error) {
    return (
      <div className="rounded-xl border border-rose-500/40 bg-rose-950/30 p-6 text-sm text-rose-300">
        {error}
      </div>
    );
  }

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-end justify-between gap-4 border-b border-[#233352] pb-4">
        <div>
          <h1 className="text-2xl font-bold tracking-tight text-slate-50">
            Query Inspector
          </h1>
          <p className="mt-1 text-xs text-slate-400">
            Audit individual answers, retrieved chunks, and head-to-head
            strategy differences for run{' '}
            <code className="font-mono text-[#38BDF8]">{runId}</code>.
          </p>
        </div>

        <div className="inline-flex rounded-lg border border-[#233352] bg-[#0E1628] p-1 text-xs font-semibold">
          <button
            onClick={() => setCompareMode(false)}
            className={`rounded-md px-3 py-1.5 ${
              !compareMode ? 'bg-[#2E86AB] text-white' : 'text-slate-400'
            }`}
          >
            All Results ({items.length})
          </button>
          <button
            onClick={() => setCompareMode(true)}
            className={`rounded-md px-3 py-1.5 ${
              compareMode ? 'bg-[#2E86AB] text-white' : 'text-slate-400'
            }`}
          >
            Side-by-Side Diff
          </button>
        </div>
      </div>

      {compareMode ? (
        <div className="space-y-4">
          <select
            value={selectedQuery}
            onChange={(e) => setSelectedQuery(e.target.value)}
            className="w-full rounded-lg border border-[#233352] bg-[#111A2E] px-3 py-2.5 text-xs text-slate-200 focus:border-[#38BDF8] focus:outline-none"
          >
            {uniqueQueries.map((q) => (
              <option key={q} value={q}>
                {q}
              </option>
            ))}
          </select>

          <div className="grid gap-4 md:grid-cols-2">
            {comparedItems.map((item, idx) => (
              <div
                key={`${item.strategy}-${item.chunker}-${idx}`}
                className="rounded-xl border border-[#233352] bg-[#111A2E] p-5 space-y-3"
              >
                <div className="flex items-center justify-between">
                  <span className="font-semibold text-sm text-slate-100">
                    {STRATEGY_META[item.strategy]?.label ?? item.strategy}
                  </span>
                  <span className="rounded bg-[#17233B] px-2 py-0.5 font-mono text-[11px] text-slate-400">
                    {item.chunker} · {Math.round(item.latency_ms)} ms
                  </span>
                </div>
                <p className="whitespace-pre-wrap text-xs leading-relaxed text-slate-200">
                  {item.answer || 'No answer recorded.'}
                </p>
                <div className="flex flex-wrap gap-3 border-t border-[#1E2D4A] pt-3 font-mono text-[11px] text-slate-400">
                  <span>
                    Faith:{' '}
                    <strong className="text-[#38BDF8]">
                      {(item.ragas_scores?.faithfulness ?? 0).toFixed(3)}
                    </strong>
                  </span>
                  <span>
                    Ground:{' '}
                    <strong className="text-emerald-400">
                      {(item.trulens_scores?.groundedness ?? 0).toFixed(3)}
                    </strong>
                  </span>
                  <span>
                    Tokens: {item.input_tokens + item.output_tokens}
                  </span>
                  <span>Chunks: {item.contexts?.length ?? 0}</span>
                </div>
              </div>
            ))}
          </div>
        </div>
      ) : (
        <div className="space-y-4">
          {}
          <div className="flex flex-wrap gap-3">
            <div className="relative flex-1 min-w-[220px]">
              <Search className="pointer-events-none absolute left-3 top-2.5 h-3.5 w-3.5 text-slate-500" />
              <input
                type="text"
                value={search}
                onChange={(e) => setSearch(e.target.value)}
                placeholder="Search queries or answers..."
                className="w-full rounded-lg border border-[#233352] bg-[#111A2E] py-2 pl-9 pr-3 text-xs text-slate-200 focus:border-[#38BDF8] focus:outline-none"
              />
            </div>
            <select
              value={strategyFilter}
              onChange={(e) => setStrategyFilter(e.target.value)}
              className="rounded-lg border border-[#233352] bg-[#111A2E] px-3 py-2 text-xs text-slate-200"
            >
              <option value="all">All Strategies</option>
              {STRATEGY_IDS.map((s) => (
                <option key={s} value={s}>
                  {STRATEGY_META[s].label}
                </option>
              ))}
            </select>
            <select
              value={chunkerFilter}
              onChange={(e) => setChunkerFilter(e.target.value)}
              className="rounded-lg border border-[#233352] bg-[#111A2E] px-3 py-2 text-xs text-slate-200"
            >
              <option value="all">All Chunkers</option>
              {CHUNKER_IDS.map((c) => (
                <option key={c} value={c}>
                  {c}
                </option>
              ))}
            </select>
          </div>

          {}
          <div className="space-y-2.5">
            {filtered.map((item, idx) => {
              const open = expandedIdx === idx;
              return (
                <div
                  key={`${item.strategy}-${item.chunker}-${idx}`}
                  className="overflow-hidden rounded-xl border border-[#233352] bg-[#111A2E]"
                >
                  <button
                    onClick={() => setExpandedIdx(open ? null : idx)}
                    className="flex w-full items-center justify-between gap-4 px-4 py-3 text-left transition hover:bg-[#152038]"
                  >
                    <div className="flex min-w-0 items-center gap-2.5">
                      {open ? (
                        <ChevronDown className="h-4 w-4 shrink-0 text-slate-400" />
                      ) : (
                        <ChevronRight className="h-4 w-4 shrink-0 text-slate-400" />
                      )}
                      <span className="truncate text-xs font-medium text-slate-100">
                        {item.query}
                      </span>
                    </div>
                    <div className="flex shrink-0 items-center gap-2 font-mono text-[11px]">
                      <span className="rounded bg-[#17233B] px-2 py-0.5 text-[#38BDF8]">
                        {STRATEGY_META[item.strategy]?.short ?? item.strategy}
                      </span>
                      <span className="text-slate-400">{item.chunker}</span>
                      <span className="text-slate-300">
                        {Math.round(item.latency_ms)}ms
                      </span>
                    </div>
                  </button>

                  {open && (
                    <div className="space-y-4 border-t border-[#1E2D4A] bg-[#0E1628] p-4 text-xs">
                      <div>
                        <div className="mb-1 font-semibold uppercase tracking-wider text-slate-400">
                          Answer
                        </div>
                        <p className="whitespace-pre-wrap leading-relaxed text-slate-200">
                          {item.answer || 'Empty answer'}
                        </p>
                      </div>

                      {item.ground_truth && (
                        <div>
                          <div className="mb-1 font-semibold uppercase tracking-wider text-emerald-400">
                            Ground Truth
                          </div>
                          <p className="leading-relaxed text-slate-300">
                            {item.ground_truth}
                          </p>
                        </div>
                      )}

                      <div>
                        <div className="mb-2 font-semibold uppercase tracking-wider text-slate-400">
                          Retrieved Contexts ({item.contexts?.length ?? 0})
                        </div>
                        <div className="space-y-2">
                          {(item.contexts ?? []).map((ctx, cIdx) => (
                            <div
                              key={cIdx}
                              className="rounded border border-[#233352] bg-[#111A2E] p-2.5 leading-relaxed text-slate-300"
                            >
                              {ctx}
                            </div>
                          ))}
                        </div>
                      </div>
                    </div>
                  )}
                </div>
              );
            })}
          </div>
        </div>
      )}
    </div>
  );
}
