import type {
  BenchmarkLaunchResponse,
  BenchmarkResultsResponse,
  BenchmarkRunRequest,
  BenchmarkStatusResponse,
  ChunkerId,
  ChunkStatsResponse,
  HealthResponse,
  IngestResponse,
  IngestStatusResponse,
  QueryResultsResponse,
  QuickQueryResponse,
  RawFilesResponse,
  RunListResponse,
  StrategiesResponse,
  StrategyId,
} from '../types/api';

export const API_BASE = (
  import.meta.env.VITE_API_BASE_URL || '/api'
).replace(/\/+$/, '');

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const res = await fetch(`${API_BASE}${path}`, init);
  if (!res.ok) {
    let detail = `HTTP ${res.status}`;
    try {
      const body = await res.json();
      detail = body.error || body.detail || detail;
    } catch {

    }
    throw new Error(typeof detail === 'string' ? detail : JSON.stringify(detail));
  }
  if (res.status === 204) {
    return undefined as T;
  }
  return res.json() as Promise<T>;
}

export const api = {
  getHealth: () => request<HealthResponse>('/health'),

  getStrategies: () => request<StrategiesResponse>('/strategies/'),

  getIngestStatus: () => request<IngestStatusResponse>('/ingest/status'),

  getRawFiles: () => request<RawFilesResponse>('/ingest/files'),

  getChunkStats: (chunker: ChunkerId) =>
    request<ChunkStatsResponse>(`/ingest/chunk-stats/${chunker}`),

  ingestFromDirectory: (forceRecreate: boolean, batchSize: number) =>
    request<IngestResponse>('/ingest/', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        force_recreate: forceRecreate,
        batch_size: batchSize,
      }),
    }),

  uploadAndIngest: (
    files: File[],
    forceRecreate: boolean,
    batchSize: number
  ) => {
    const formData = new FormData();
    files.forEach((f) => formData.append('files', f));
    formData.append('force_recreate', String(forceRecreate));
    formData.append('batch_size', String(batchSize));
    return request<IngestResponse>('/ingest/upload', {
      method: 'POST',
      body: formData,
    });
  },

  resetCollections: () =>
    request<{ status: string; message: string }>('/ingest/reset', {
      method: 'DELETE',
    }),

  runQuickQuery: (params: {
    strategy: StrategyId;
    query: string;
    chunker: ChunkerId;
    top_k: number;
    ground_truth?: string;
    evaluate: boolean;
  }) => {
    const qs = new URLSearchParams({
      query: params.query,
      chunker: params.chunker,
      top_k: String(params.top_k),
      evaluate: String(params.evaluate),
    });
    if (params.ground_truth?.trim()) {
      qs.set('ground_truth', params.ground_truth.trim());
    }
    return request<QuickQueryResponse>(
      `/strategies/${params.strategy}/query?${qs.toString()}`,
      { method: 'POST' }
    );
  },

  startBenchmark: (payload: BenchmarkRunRequest) =>
    request<BenchmarkLaunchResponse>('/benchmark/run', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    }),

  getBenchmarkStatus: (runId: string) =>
    request<BenchmarkStatusResponse>(`/benchmark/status/${runId}`),

  listRuns: (limit = 20) =>
    request<RunListResponse>(`/benchmark/runs?limit=${limit}`),

  getRunResults: (runId: string) =>
    request<BenchmarkResultsResponse>(`/benchmark/results/${runId}`),

  getRunQueries: (runId: string, limit = 500) =>
    request<QueryResultsResponse>(
      `/benchmark/results/${runId}/queries?limit=${limit}`
    ),

  deleteRun: (runId: string) =>
    request<{ status: string; message: string }>(`/benchmark/runs/${runId}`, {
      method: 'DELETE',
    }),
};
