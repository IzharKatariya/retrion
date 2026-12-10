export type StrategyId =
  | 'naive_rag'
  | 'hybrid_rag'
  | 'hyde_rag'
  | 'cross_encoder_rag';

export type ChunkerId = 'fixed' | 'semantic' | 'recursive';

export type PageId = 'overview' | 'benchmark' | 'results' | 'inspector';

export interface HealthResponse {
  status: 'healthy' | 'degraded';
  version: string;
  llm_provider: string;
  llm_connected: boolean;
  llm_model: string;
  ollama_connected: boolean;
  ollama_model: string;
  chroma_connected: boolean;
  collections_ready: boolean;
  message: string;
}

export interface CollectionInfo {
  name: string;
  count: number;
  status: string;
  metadata: Record<string, unknown>;
}

export interface IngestStatusResponse {
  collections: CollectionInfo[];
  total_vectors: number;
  all_ready: boolean;
}

export interface RawFileInfo {
  name: string;
  path: string;
  size_bytes: number;
  extension: string;
}

export interface RawFilesResponse {
  files: RawFileInfo[];
  total: number;
  directory: string;
}

export interface ChunkStatsResponse {
  chunker: ChunkerId;
  total_chunks: number;
  avg_chunk_length: number;
  min_chunk_length: number;
  max_chunk_length: number;
  std_chunk_length: number;
  collection: string;
  status: string;
}

export interface IngestResponse {
  status: string;
  message: string;
  files_loaded: number;
  chunks_per_chunker: Record<string, number>;
  collection_stats: CollectionInfo[];
  elapsed_seconds: number;
}

export interface StrategyInfo {
  name: string;
  strategy_id: StrategyId;
  description: string;
  retrieval: string;
  reranking: string;
  llm: string;
  embedding_model: string;
  strengths: string[];
  weaknesses: string[];
}

export interface StrategiesResponse {
  strategies: StrategyInfo[];
  total: number;
}

export interface RagasScores {
  faithfulness: number;
  answer_relevancy: number;
  context_precision: number;
  context_recall: number;
}

export interface TruLensScores {
  groundedness: number;
  relevance: number;
  coherence: number;
}

export interface QuickQueryResponse {
  query: string;
  answer: string;
  strategy: StrategyId;
  chunker: ChunkerId;
  contexts: string[];
  num_contexts: number;
  latency_ms: number;
  retrieval_latency_ms: number;
  generation_latency_ms: number;
  input_tokens: number;
  output_tokens: number;
  total_tokens: number;
  cost_usd: number;
  ragas_scores: RagasScores | null;
  trulens_scores: TruLensScores | null;
  metadata: Record<string, unknown>;
}

export interface BenchmarkRunRequest {
  queries: string[];
  ground_truths?: string[] | null;
  strategies: StrategyId[];
  chunkers: ChunkerId[];
  top_k: number;
  dataset_name: string;
  evaluate_ragas: boolean;
  evaluate_trulens: boolean;
  per_query_eval: boolean;
  use_sample_dataset: boolean;
}

export interface BenchmarkLaunchResponse {
  run_id: string;
  status: string;
  message: string;
  num_queries: number;
  strategies: string[];
  chunkers: string[];
  total_combinations: number;
}

export interface BenchmarkStatusResponse {
  run_id: string;
  actual_run_id?: string;
  status: 'starting' | 'running' | 'completed' | 'failed' | string;
  error?: string;
  message?: string;
}

export interface RunSummary {
  run_id: string;
  status: 'running' | 'completed' | 'failed' | string;
  dataset_name: string;
  num_queries: number;
  strategies: string[];
  chunkers: string[];
  timestamp: string;
  completed_at?: string | null;
}

export interface RunListResponse {
  runs: RunSummary[];
  total: number;
}

export interface ComparisonRow {
  strategy: StrategyId;
  chunker: ChunkerId;
  num_queries: number;
  faithfulness: number;
  answer_relevancy: number;
  context_precision: number;
  context_recall: number;
  groundedness: number;
  relevance: number;
  coherence: number;
  avg_latency_ms: number;
  p95_latency_ms: number;
  avg_tokens: number;
  total_cost_usd: number;
}

export interface BestMetricEntry {
  strategy: StrategyId;
  score: number;
}

export interface BenchmarkResultsResponse {
  run_id: string;
  status: string;
  dataset_name: string;
  num_queries: number;
  strategies: string[];
  chunkers: string[];
  timestamp: string;
  completed_at?: string | null;
  summary: {
    run_id?: string;
    total_results?: number;
    comparison_table?: ComparisonRow[];
    best_per_metric?: Record<string, BestMetricEntry>;
    overall_cost?: Record<string, number>;
    per_strategy_costs?: Record<string, Record<string, number>>;
  };
  comparison_table: ComparisonRow[];
}

export interface QueryResultItem {
  query: string;
  answer: string;
  contexts: string[];
  ground_truth?: string | null;
  strategy: StrategyId;
  chunker: ChunkerId;
  latency_ms: number;
  retrieval_latency_ms?: number;
  generation_latency_ms?: number;
  input_tokens: number;
  output_tokens: number;
  total_tokens?: number;
  cost_usd: number;
  ragas_scores: Partial<RagasScores>;
  trulens_scores: Partial<TruLensScores>;
}

export interface QueryResultsResponse {
  run_id: string;
  total: number;
  limit: number;
  offset: number;
  results: QueryResultItem[];
}

export const STRATEGY_IDS: StrategyId[] = [
  'naive_rag',
  'hybrid_rag',
  'hyde_rag',
  'cross_encoder_rag',
];

export const CHUNKER_IDS: ChunkerId[] = ['fixed', 'semantic', 'recursive'];

export const STRATEGY_META: Record<
  StrategyId,
  { label: string; short: string; color: string }
> = {
  naive_rag: { label: 'Naive RAG', short: 'Naive', color: '#38BDF8' },
  hybrid_rag: { label: 'Hybrid RAG', short: 'Hybrid', color: '#10B981' },
  hyde_rag: { label: 'HyDE RAG', short: 'HyDE', color: '#F59E0B' },
  cross_encoder_rag: {
    label: 'Cross-Encoder RAG',
    short: 'Cross-Enc',
    color: '#A78BFA',
  },
};

export const CHUNKER_META: Record<ChunkerId, { label: string; color: string }> =
  {
    fixed: { label: 'Fixed', color: '#94A3B8' },
    semantic: { label: 'Semantic', color: '#2DD4BF' },
    recursive: { label: 'Recursive', color: '#38BDF8' },
  };
