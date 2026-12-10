import { useEffect, useRef, useState } from 'react';
import {
  CheckCircle2,
  Database,
  FileUp,
  FolderOpen,
  Loader2,
  Play,
  Rocket,
  Trash2,
  Zap,
} from 'lucide-react';
import { api } from '../api/client';
import { MetricCard } from '../components/MetricCard';
import {
  CHUNKER_IDS,
  CHUNKER_META,
  STRATEGY_IDS,
  STRATEGY_META,
  type ChunkerId,
  type ChunkStatsResponse,
  type IngestStatusResponse,
  type PageId,
  type QuickQueryResponse,
  type RawFileInfo,
  type StrategyId,
} from '../types/api';

interface BenchmarkPageProps {
  onDataChanged: () => void;
  onBenchmarkComplete: (runId: string) => void;
  onNavigate: (page: PageId) => void;
}

type SubTab = 'ingest' | 'benchmark' | 'quick';

export function BenchmarkPage({
  onDataChanged,
  onBenchmarkComplete,
  onNavigate,
}: BenchmarkPageProps) {
  const [tab, setTab] = useState<SubTab>('ingest');

  const [ingestStatus, setIngestStatus] = useState<IngestStatusResponse | null>(
    null
  );
  const [rawFiles, setRawFiles] = useState<RawFileInfo[]>([]);
  const [chunkStats, setChunkStats] = useState<
    Partial<Record<ChunkerId, ChunkStatsResponse>>
  >({});
  const [selectedFiles, setSelectedFiles] = useState<File[]>([]);
  const [forceRecreate, setForceRecreate] = useState(false);
  const [batchSize, setBatchSize] = useState(64);
  const [ingestBusy, setIngestBusy] = useState(false);
  const [ingestMsg, setIngestMsg] = useState<string | null>(null);
  const [ingestErr, setIngestErr] = useState<string | null>(null);

  const [useSample, setUseSample] = useState(true);
  const [queriesText, setQueriesText] = useState('');
  const [groundTruthsText, setGroundTruthsText] = useState('');
  const [selectedStrategies, setSelectedStrategies] = useState<StrategyId[]>([
    'naive_rag',
    'hybrid_rag',
  ]);
  const [selectedChunkers, setSelectedChunkers] = useState<ChunkerId[]>([
    'recursive',
  ]);
  const [topK, setTopK] = useState(5);
  const [datasetName, setDatasetName] = useState('retrion_benchmark');
  const [evalRagas, setEvalRagas] = useState(true);
  const [evalTruLens, setEvalTruLens] = useState(true);
  const [perQueryEval, setPerQueryEval] = useState(false);
  const [activePollId, setActivePollId] = useState<string | null>(null);
  const [pollStatus, setPollStatus] = useState<string | null>(null);
  const [completedRunId, setCompletedRunId] = useState<string | null>(null);
  const [benchErr, setBenchErr] = useState<string | null>(null);
  const pollTimerRef = useRef<number | null>(null);

  const [qStrategy, setQStrategy] = useState<StrategyId>('naive_rag');
  const [qChunker, setQChunker] = useState<ChunkerId>('recursive');
  const [qTopK, setQTopK] = useState(5);
  const [qText, setQText] = useState('');
  const [qGroundTruth, setQGroundTruth] = useState('');
  const [qEvaluate, setQEvaluate] = useState(false);
  const [qBusy, setQBusy] = useState(false);
  const [qResult, setQResult] = useState<QuickQueryResponse | null>(null);
  const [qErr, setQErr] = useState<string | null>(null);

  const loadIngestData = async () => {
    try {
      const [status, files] = await Promise.all([
        api.getIngestStatus(),
        api.getRawFiles(),
      ]);
      setIngestStatus(status);
      setRawFiles(files.files ?? []);
      const statsEntries = await Promise.all(
        CHUNKER_IDS.map(async (c) => {
          try {
            return [c, await api.getChunkStats(c)] as const;
          } catch {
            return [c, undefined] as const;
          }
        })
      );
      setChunkStats(Object.fromEntries(statsEntries));
    } catch {

    }
  };

  useEffect(() => {
    void loadIngestData();
    return () => {
      if (pollTimerRef.current !== null) {
        window.clearInterval(pollTimerRef.current);
      }
    };
  }, []);

  const handleUploadIngest = async () => {
    if (selectedFiles.length === 0) return;
    setIngestBusy(true);
    setIngestErr(null);
    setIngestMsg(null);
    try {
      const res = await api.uploadAndIngest(
        selectedFiles,
        forceRecreate,
        batchSize
      );
      setIngestMsg(`${res.message} (${res.elapsed_seconds}s)`);
      setSelectedFiles([]);
      await loadIngestData();
      onDataChanged();
    } catch (err) {
      setIngestErr(err instanceof Error ? err.message : 'Upload failed');
    } finally {
      setIngestBusy(false);
    }
  };

  const handleDirectoryIngest = async () => {
    setIngestBusy(true);
    setIngestErr(null);
    setIngestMsg(null);
    try {
      const res = await api.ingestFromDirectory(forceRecreate, batchSize);
      setIngestMsg(`${res.message} (${res.elapsed_seconds}s)`);
      await loadIngestData();
      onDataChanged();
    } catch (err) {
      setIngestErr(err instanceof Error ? err.message : 'Ingest failed');
    } finally {
      setIngestBusy(false);
    }
  };

  const handleReset = async () => {
    setIngestBusy(true);
    setIngestErr(null);
    setIngestMsg(null);
    try {
      const res = await api.resetCollections();
      setIngestMsg(res.message);
      await loadIngestData();
      onDataChanged();
    } catch (err) {
      setIngestErr(err instanceof Error ? err.message : 'Reset failed');
    } finally {
      setIngestBusy(false);
    }
  };

  const toggleStrategy = (id: StrategyId) => {
    setSelectedStrategies((prev) =>
      prev.includes(id) ? prev.filter((s) => s !== id) : [...prev, id]
    );
  };

  const toggleChunker = (id: ChunkerId) => {
    setSelectedChunkers((prev) =>
      prev.includes(id) ? prev.filter((c) => c !== id) : [...prev, id]
    );
  };

  const handleLaunchBenchmark = async () => {
    const queries = queriesText
      .split('\n')
      .map((q) => q.trim())
      .filter(Boolean);
    const groundTruths = groundTruthsText
      .split('\n')
      .map((g) => g.trim())
      .filter(Boolean);

    if (!useSample && queries.length === 0) {
      setBenchErr('Enter at least one query or use the sample dataset.');
      return;
    }

    setBenchErr(null);
    setCompletedRunId(null);
    setPollStatus('starting');

    try {
      const res = await api.startBenchmark({
        queries: useSample ? [] : queries,
        ground_truths:
          !useSample && groundTruths.length > 0 ? groundTruths : null,
        strategies: selectedStrategies,
        chunkers: selectedChunkers,
        top_k: topK,
        dataset_name: datasetName.trim() || 'retrion_benchmark',
        evaluate_ragas: evalRagas,
        evaluate_trulens: evalTruLens,
        per_query_eval: perQueryEval,
        use_sample_dataset: useSample,
      });

      setActivePollId(res.run_id);
      if (pollTimerRef.current !== null) {
        window.clearInterval(pollTimerRef.current);
      }

      pollTimerRef.current = window.setInterval(async () => {
        try {
          const st = await api.getBenchmarkStatus(res.run_id);
          setPollStatus(st.status);
          if (st.status === 'completed') {
            if (pollTimerRef.current !== null) {
              window.clearInterval(pollTimerRef.current);
            }
            const actualId = st.actual_run_id || res.run_id;
            setCompletedRunId(actualId);
            setActivePollId(null);
            onBenchmarkComplete(actualId);
          } else if (st.status === 'failed') {
            if (pollTimerRef.current !== null) {
              window.clearInterval(pollTimerRef.current);
            }
            setBenchErr(st.error || 'Benchmark run failed');
            setActivePollId(null);
          }
        } catch {

        }
      }, 3000);
    } catch (err) {
      setBenchErr(err instanceof Error ? err.message : 'Failed to start run');
      setPollStatus(null);
    }
  };

  const handleQuickQuery = async () => {
    if (!qText.trim()) return;
    setQBusy(true);
    setQErr(null);
    setQResult(null);
    try {
      const res = await api.runQuickQuery({
        strategy: qStrategy,
        query: qText.trim(),
        chunker: qChunker,
        top_k: qTopK,
        ground_truth: qGroundTruth.trim() || undefined,
        evaluate: qEvaluate,
      });
      setQResult(res);
    } catch (err) {
      setQErr(err instanceof Error ? err.message : 'Query execution failed');
    } finally {
      setQBusy(false);
    }
  };

  return (
    <div className="space-y-6">
      <div className="border-b border-[#233352] pb-4">
        <h1 className="text-2xl font-bold tracking-tight text-slate-50">
          Ingest &amp; Benchmark
        </h1>
        <p className="mt-1 text-sm text-slate-400">
          Index source corpora into ChromaDB, run multi-strategy evaluations, or
          test individual queries interactively.
        </p>
      </div>

      {}
      <div className="inline-flex rounded-lg border border-[#233352] bg-[#0E1628] p-1">
        {(
          [
            { id: 'ingest', label: 'Ingest Documents', icon: Database },
            { id: 'benchmark', label: 'Run Benchmark', icon: Rocket },
            { id: 'quick', label: 'Quick Query', icon: Zap },
          ] as const
        ).map((item) => {
          const Icon = item.icon;
          const active = tab === item.id;
          return (
            <button
              key={item.id}
              onClick={() => setTab(item.id)}
              className={`inline-flex items-center gap-2 rounded-md px-4 py-2 text-xs font-semibold transition ${
                active
                  ? 'bg-[#2E86AB] text-white'
                  : 'text-slate-400 hover:text-slate-100'
              }`}
            >
              <Icon className="h-3.5 w-3.5" />
              {item.label}
            </button>
          );
        })}
      </div>

      {}
      {tab === 'ingest' && (
        <div className="space-y-6">
          <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-4">
            <MetricCard
              label="Total Vectors"
              value={(ingestStatus?.total_vectors ?? 0).toLocaleString()}
              accent={ingestStatus?.all_ready ? 'emerald' : 'amber'}
            />
            {CHUNKER_IDS.map((c) => {
              const col = ingestStatus?.collections.find((x) =>
                x.name.includes(c)
              );
              const stats = chunkStats[c];
              return (
                <MetricCard
                  key={c}
                  label={`${CHUNKER_META[c].label} Chunks`}
                  value={(col?.count ?? 0).toLocaleString()}
                  sublabel={
                    stats?.status === 'ready'
                      ? `avg ${Math.round(stats.avg_chunk_length)} chars`
                      : 'empty'
                  }
                />
              );
            })}
          </div>

          <div className="rounded-xl border border-[#233352] bg-[#111A2E] p-6 space-y-5">
            <div>
              <label className="mb-2 block text-xs font-semibold uppercase tracking-wider text-slate-400">
                Upload Corpus Files (PDF, TXT, DOCX, MD)
              </label>
              <label className="flex cursor-pointer flex-col items-center justify-center rounded-xl border border-dashed border-[#2E86AB]/60 bg-[#0E1628] px-6 py-8 text-center transition hover:border-[#38BDF8]">
                <FileUp className="h-7 w-7 text-[#38BDF8]" />
                <span className="mt-2 text-sm font-medium text-slate-200">
                  {selectedFiles.length > 0
                    ? `${selectedFiles.length} file(s) selected: ${selectedFiles.map((f) => f.name).join(', ')}`
                    : 'Click to choose files to upload and embed'}
                </span>
                <span className="mt-1 text-xs text-slate-500">
                  Embedded with BAAI/bge-large-en-v1.5 across all 3 chunkers
                </span>
                <input
                  type="file"
                  multiple
                  accept=".pdf,.txt,.docx,.md"
                  className="hidden"
                  onChange={(e) =>
                    setSelectedFiles(Array.from(e.target.files ?? []))
                  }
                />
              </label>
            </div>

            <div className="flex flex-wrap items-center gap-6 text-xs text-slate-300">
              <label className="flex items-center gap-2">
                <input
                  type="checkbox"
                  checked={forceRecreate}
                  onChange={(e) => setForceRecreate(e.target.checked)}
                  className="accent-[#38BDF8]"
                />
                Force recreate ChromaDB collections
              </label>
              <label className="flex items-center gap-2">
                <span>Batch size:</span>
                <select
                  value={batchSize}
                  onChange={(e) => setBatchSize(Number(e.target.value))}
                  className="rounded border border-[#233352] bg-[#0E1628] px-2 py-1 font-mono text-xs"
                >
                  {[16, 32, 64, 128].map((n) => (
                    <option key={n} value={n}>
                      {n}
                    </option>
                  ))}
                </select>
              </label>
            </div>

            <div className="flex flex-wrap gap-3">
              <button
                onClick={handleUploadIngest}
                disabled={ingestBusy || selectedFiles.length === 0}
                className="inline-flex items-center gap-2 rounded-lg bg-[#2E86AB] px-4 py-2 text-xs font-semibold text-white transition hover:bg-[#38BDF8] hover:text-slate-950 disabled:opacity-40"
              >
                {ingestBusy ? (
                  <Loader2 className="h-3.5 w-3.5 animate-spin" />
                ) : (
                  <FileUp className="h-3.5 w-3.5" />
                )}
                Upload &amp; Ingest
              </button>
              <button
                onClick={handleDirectoryIngest}
                disabled={ingestBusy}
                className="inline-flex items-center gap-2 rounded-lg border border-[#233352] bg-[#17233B] px-4 py-2 text-xs font-semibold text-slate-200 transition hover:border-[#38BDF8] disabled:opacity-40"
              >
                <FolderOpen className="h-3.5 w-3.5" />
                Ingest from Raw Directory ({rawFiles.length})
              </button>
              <button
                onClick={handleReset}
                disabled={ingestBusy}
                className="inline-flex items-center gap-2 rounded-lg border border-rose-500/40 bg-rose-950/30 px-4 py-2 text-xs font-semibold text-rose-300 transition hover:bg-rose-950/60 disabled:opacity-40"
              >
                <Trash2 className="h-3.5 w-3.5" />
                Reset Collections
              </button>
            </div>

            {ingestMsg && (
              <div className="rounded-lg border border-emerald-500/40 bg-emerald-950/30 px-4 py-2.5 text-xs text-emerald-300">
                {ingestMsg}
              </div>
            )}
            {ingestErr && (
              <div className="rounded-lg border border-rose-500/40 bg-rose-950/30 px-4 py-2.5 text-xs text-rose-300">
                {ingestErr}
              </div>
            )}
          </div>

          {rawFiles.length > 0 && (
            <div className="rounded-xl border border-[#233352] bg-[#111A2E] p-5">
              <h3 className="mb-3 text-xs font-semibold uppercase tracking-wider text-slate-400">
                Files in Raw Data Directory
              </h3>
              <div className="divide-y divide-[#1B2A44] text-xs">
                {rawFiles.map((f) => (
                  <div
                    key={f.path}
                    className="flex items-center justify-between py-2"
                  >
                    <span className="font-mono text-slate-200">{f.name}</span>
                    <span className="font-mono text-slate-400">
                      {(f.size_bytes / 1024).toFixed(1)} KB
                    </span>
                  </div>
                ))}
              </div>
            </div>
          )}
        </div>
      )}

      {}
      {tab === 'benchmark' && (
        <div className="rounded-xl border border-[#233352] bg-[#111A2E] p-6 space-y-6">
          <div className="flex flex-wrap items-center gap-4">
            <button
              onClick={() => setUseSample(true)}
              className={`rounded-lg border px-4 py-2 text-xs font-semibold transition ${
                useSample
                  ? 'border-[#38BDF8] bg-[#2E86AB]/20 text-[#38BDF8]'
                  : 'border-[#233352] bg-[#0E1628] text-slate-400'
              }`}
            >
              Built-in Sample Dataset (10 ML Questions)
            </button>
            <button
              onClick={() => setUseSample(false)}
              className={`rounded-lg border px-4 py-2 text-xs font-semibold transition ${
                !useSample
                  ? 'border-[#38BDF8] bg-[#2E86AB]/20 text-[#38BDF8]'
                  : 'border-[#233352] bg-[#0E1628] text-slate-400'
              }`}
            >
              Custom Queries &amp; Ground Truths
            </button>
          </div>

          {!useSample && (
            <div className="grid gap-4 md:grid-cols-2">
              <div>
                <label className="mb-1.5 block text-xs font-medium text-slate-300">
                  Queries (one per line)
                </label>
                <textarea
                  rows={5}
                  value={queriesText}
                  onChange={(e) => setQueriesText(e.target.value)}
                  placeholder="How does Hybrid RAG combine BM25 and dense retrieval?"
                  className="w-full rounded-lg border border-[#233352] bg-[#0E1628] p-3 text-xs text-slate-200 focus:border-[#38BDF8] focus:outline-none"
                />
              </div>
              <div>
                <label className="mb-1.5 block text-xs font-medium text-slate-300">
                  Ground Truths (optional, one per line — enables context recall)
                </label>
                <textarea
                  rows={5}
                  value={groundTruthsText}
                  onChange={(e) => setGroundTruthsText(e.target.value)}
                  placeholder="Hybrid RAG merges BM25 and dense vector rankings via RRF..."
                  className="w-full rounded-lg border border-[#233352] bg-[#0E1628] p-3 text-xs text-slate-200 focus:border-[#38BDF8] focus:outline-none"
                />
              </div>
            </div>
          )}

          <div className="grid gap-6 md:grid-cols-2">
            <div>
              <div className="mb-2 text-xs font-semibold uppercase tracking-wider text-slate-400">
                Retrieval Strategies
              </div>
              <div className="flex flex-wrap gap-2">
                {STRATEGY_IDS.map((id) => {
                  const active = selectedStrategies.includes(id);
                  return (
                    <button
                      key={id}
                      onClick={() => toggleStrategy(id)}
                      className={`rounded-lg border px-3 py-1.5 text-xs font-medium transition ${
                        active
                          ? 'border-[#38BDF8] bg-[#2E86AB]/20 text-slate-100'
                          : 'border-[#233352] bg-[#0E1628] text-slate-400'
                      }`}
                    >
                      {STRATEGY_META[id].label}
                    </button>
                  );
                })}
              </div>
            </div>

            <div>
              <div className="mb-2 text-xs font-semibold uppercase tracking-wider text-slate-400">
                Chunking Strategies
              </div>
              <div className="flex flex-wrap gap-2">
                {CHUNKER_IDS.map((id) => {
                  const active = selectedChunkers.includes(id);
                  return (
                    <button
                      key={id}
                      onClick={() => toggleChunker(id)}
                      className={`rounded-lg border px-3 py-1.5 text-xs font-medium transition ${
                        active
                          ? 'border-[#38BDF8] bg-[#2E86AB]/20 text-slate-100'
                          : 'border-[#233352] bg-[#0E1628] text-slate-400'
                      }`}
                    >
                      {CHUNKER_META[id].label}
                    </button>
                  );
                })}
              </div>
            </div>
          </div>

          <div className="grid gap-4 sm:grid-cols-3">
            <div>
              <label className="mb-1.5 block text-xs font-medium text-slate-400">
                Run Name
              </label>
              <input
                type="text"
                value={datasetName}
                onChange={(e) => setDatasetName(e.target.value)}
                className="w-full rounded-lg border border-[#233352] bg-[#0E1628] px-3 py-2 text-xs text-slate-200 focus:border-[#38BDF8] focus:outline-none"
              />
            </div>
            <div>
              <label className="mb-1.5 block text-xs font-medium text-slate-400">
                Top-K Chunks ({topK})
              </label>
              <input
                type="range"
                min={1}
                max={20}
                value={topK}
                onChange={(e) => setTopK(Number(e.target.value))}
                className="mt-2 w-full accent-[#38BDF8]"
              />
            </div>
            <div className="flex flex-col justify-center gap-1.5 text-xs text-slate-300">
              <label className="flex items-center gap-2">
                <input
                  type="checkbox"
                  checked={evalRagas}
                  onChange={(e) => setEvalRagas(e.target.checked)}
                  className="accent-[#38BDF8]"
                />
                Evaluate with RAGAS
              </label>
              <label className="flex items-center gap-2">
                <input
                  type="checkbox"
                  checked={evalTruLens}
                  onChange={(e) => setEvalTruLens(e.target.checked)}
                  className="accent-[#38BDF8]"
                />
                Evaluate with TruLens
              </label>
              <label className="flex items-center gap-2">
                <input
                  type="checkbox"
                  checked={perQueryEval}
                  onChange={(e) => setPerQueryEval(e.target.checked)}
                  className="accent-[#38BDF8]"
                />
                Per-query scoring (enables Inspector detail)
              </label>
            </div>
          </div>

          <button
            onClick={handleLaunchBenchmark}
            disabled={
              Boolean(activePollId) ||
              selectedStrategies.length === 0 ||
              selectedChunkers.length === 0
            }
            className="inline-flex items-center gap-2 rounded-lg bg-[#2E86AB] px-5 py-2.5 text-sm font-semibold text-white transition hover:bg-[#38BDF8] hover:text-slate-950 disabled:opacity-40"
          >
            {activePollId ? (
              <Loader2 className="h-4 w-4 animate-spin" />
            ) : (
              <Rocket className="h-4 w-4" />
            )}
            {activePollId ? `Benchmark ${pollStatus}...` : 'Launch Benchmark'}
          </button>

          {activePollId && (
            <div className="flex items-center gap-3 rounded-lg border border-sky-500/40 bg-sky-950/30 px-4 py-3 text-xs text-sky-200">
              <Loader2 className="h-4 w-4 animate-spin shrink-0" />
              <span>
                Job <code className="font-mono">{activePollId}</code> is{' '}
                <strong>{pollStatus}</strong>. Polling every 3 seconds...
              </span>
            </div>
          )}

          {completedRunId && (
            <div className="flex flex-wrap items-center justify-between gap-3 rounded-lg border border-emerald-500/40 bg-emerald-950/30 px-4 py-3 text-xs text-emerald-200">
              <span className="flex items-center gap-2">
                <CheckCircle2 className="h-4 w-4 shrink-0" />
                Benchmark complete! Run ID:{' '}
                <code className="font-mono font-semibold">{completedRunId}</code>
              </span>
              <button
                onClick={() => onNavigate('results')}
                className="rounded-md bg-emerald-500/20 px-3 py-1 font-semibold text-emerald-200 hover:bg-emerald-500/30"
              >
                Open Results
              </button>
            </div>
          )}

          {benchErr && (
            <div className="rounded-lg border border-rose-500/40 bg-rose-950/30 px-4 py-3 text-xs text-rose-300">
              {benchErr}
            </div>
          )}
        </div>
      )}

      {}
      {tab === 'quick' && (
        <div className="space-y-6">
          <div className="rounded-xl border border-[#233352] bg-[#111A2E] p-6 space-y-4">
            <div className="grid gap-4 sm:grid-cols-3">
              <div>
                <label className="mb-1 block text-xs font-medium text-slate-400">
                  Strategy
                </label>
                <select
                  value={qStrategy}
                  onChange={(e) => setQStrategy(e.target.value as StrategyId)}
                  className="w-full rounded-lg border border-[#233352] bg-[#0E1628] px-3 py-2 text-xs text-slate-200"
                >
                  {STRATEGY_IDS.map((id) => (
                    <option key={id} value={id}>
                      {STRATEGY_META[id].label}
                    </option>
                  ))}
                </select>
              </div>
              <div>
                <label className="mb-1 block text-xs font-medium text-slate-400">
                  Chunker
                </label>
                <select
                  value={qChunker}
                  onChange={(e) => setQChunker(e.target.value as ChunkerId)}
                  className="w-full rounded-lg border border-[#233352] bg-[#0E1628] px-3 py-2 text-xs text-slate-200"
                >
                  {CHUNKER_IDS.map((id) => (
                    <option key={id} value={id}>
                      {CHUNKER_META[id].label}
                    </option>
                  ))}
                </select>
              </div>
              <div>
                <label className="mb-1 block text-xs font-medium text-slate-400">
                  Top-K ({qTopK})
                </label>
                <input
                  type="range"
                  min={1}
                  max={20}
                  value={qTopK}
                  onChange={(e) => setQTopK(Number(e.target.value))}
                  className="mt-2.5 w-full accent-[#38BDF8]"
                />
              </div>
            </div>

            <div>
              <label className="mb-1 block text-xs font-medium text-slate-400">
                Query
              </label>
              <textarea
                rows={3}
                value={qText}
                onChange={(e) => setQText(e.target.value)}
                placeholder="Ask a question grounded in your ingested corpus..."
                className="w-full rounded-lg border border-[#233352] bg-[#0E1628] p-3 text-xs text-slate-200 focus:border-[#38BDF8] focus:outline-none"
              />
            </div>

            <div className="grid gap-4 sm:grid-cols-2">
              <input
                type="text"
                value={qGroundTruth}
                onChange={(e) => setQGroundTruth(e.target.value)}
                placeholder="Optional ground truth answer for RAGAS recall..."
                className="rounded-lg border border-[#233352] bg-[#0E1628] px-3 py-2 text-xs text-slate-200 focus:border-[#38BDF8] focus:outline-none"
              />
              <label className="flex items-center gap-2 text-xs text-slate-300">
                <input
                  type="checkbox"
                  checked={qEvaluate}
                  onChange={(e) => setQEvaluate(e.target.checked)}
                  className="accent-[#38BDF8]"
                />
                Run live RAGAS + TruLens scoring
              </label>
            </div>

            <button
              onClick={handleQuickQuery}
              disabled={qBusy || !qText.trim()}
              className="inline-flex items-center gap-2 rounded-lg bg-[#2E86AB] px-5 py-2 text-xs font-semibold text-white transition hover:bg-[#38BDF8] hover:text-slate-950 disabled:opacity-40"
            >
              {qBusy ? (
                <Loader2 className="h-3.5 w-3.5 animate-spin" />
              ) : (
                <Play className="h-3.5 w-3.5" />
              )}
              Run Query
            </button>

            {qErr && (
              <div className="rounded-lg border border-rose-500/40 bg-rose-950/30 px-4 py-2.5 text-xs text-rose-300">
                {qErr}
              </div>
            )}
          </div>

          {qResult && (
            <div className="space-y-4">
              <div className="rounded-xl border border-[#233352] bg-[#111A2E] p-5">
                <div className="text-xs font-semibold uppercase tracking-wider text-[#38BDF8]">
                  Generated Answer
                </div>
                <p className="mt-2 whitespace-pre-wrap text-sm leading-relaxed text-slate-100">
                  {qResult.answer || 'No answer returned.'}
                </p>
              </div>

              <div className="grid gap-3 sm:grid-cols-2 lg:grid-cols-5">
                <MetricCard
                  label="Total Latency"
                  value={`${Math.round(qResult.latency_ms)} ms`}
                />
                <MetricCard
                  label="Retrieval"
                  value={`${Math.round(qResult.retrieval_latency_ms)} ms`}
                />
                <MetricCard
                  label="Generation"
                  value={`${Math.round(qResult.generation_latency_ms)} ms`}
                />
                <MetricCard
                  label="Total Tokens"
                  value={qResult.total_tokens.toLocaleString()}
                />
                <MetricCard label="Contexts" value={qResult.num_contexts} />
              </div>

              {(qResult.ragas_scores || qResult.trulens_scores) && (
                <div className="grid gap-4 md:grid-cols-2">
                  {qResult.ragas_scores && (
                    <div className="rounded-xl border border-[#233352] bg-[#111A2E] p-4">
                      <div className="mb-3 text-xs font-semibold uppercase tracking-wider text-slate-400">
                        RAGAS Scores
                      </div>
                      <div className="grid grid-cols-2 gap-3 font-mono text-xs">
                        <div>
                          Faithfulness:{' '}
                          <span className="text-[#38BDF8]">
                            {qResult.ragas_scores.faithfulness.toFixed(3)}
                          </span>
                        </div>
                        <div>
                          Ans. Relevancy:{' '}
                          <span className="text-[#38BDF8]">
                            {qResult.ragas_scores.answer_relevancy.toFixed(3)}
                          </span>
                        </div>
                        <div>
                          Ctx. Precision:{' '}
                          <span className="text-[#38BDF8]">
                            {qResult.ragas_scores.context_precision.toFixed(3)}
                          </span>
                        </div>
                        <div>
                          Ctx. Recall:{' '}
                          <span className="text-[#38BDF8]">
                            {qResult.ragas_scores.context_recall.toFixed(3)}
                          </span>
                        </div>
                      </div>
                    </div>
                  )}
                  {qResult.trulens_scores && (
                    <div className="rounded-xl border border-[#233352] bg-[#111A2E] p-4">
                      <div className="mb-3 text-xs font-semibold uppercase tracking-wider text-slate-400">
                        TruLens Scores
                      </div>
                      <div className="grid grid-cols-3 gap-3 font-mono text-xs">
                        <div>
                          Grounded:{' '}
                          <span className="text-emerald-400">
                            {qResult.trulens_scores.groundedness.toFixed(3)}
                          </span>
                        </div>
                        <div>
                          Relevance:{' '}
                          <span className="text-emerald-400">
                            {qResult.trulens_scores.relevance.toFixed(3)}
                          </span>
                        </div>
                        <div>
                          Coherence:{' '}
                          <span className="text-emerald-400">
                            {qResult.trulens_scores.coherence.toFixed(3)}
                          </span>
                        </div>
                      </div>
                    </div>
                  )}
                </div>
              )}

              <div className="rounded-xl border border-[#233352] bg-[#111A2E] p-5">
                <div className="mb-3 text-xs font-semibold uppercase tracking-wider text-slate-400">
                  Retrieved Contexts ({qResult.contexts.length})
                </div>
                <div className="space-y-3">
                  {qResult.contexts.map((ctx, idx) => (
                    <div
                      key={idx}
                      className="rounded-lg border border-[#1E2D4A] bg-[#0E1628] p-3 text-xs leading-relaxed text-slate-300"
                    >
                      <div className="mb-1 font-mono text-[10px] font-semibold uppercase text-slate-500">
                        Chunk #{idx + 1}
                      </div>
                      {ctx}
                    </div>
                  ))}
                </div>
              </div>
            </div>
          )}
        </div>
      )}
    </div>
  );
}
