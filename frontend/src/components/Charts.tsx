import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  Legend,
  PolarAngleAxis,
  PolarGrid,
  PolarRadiusAxis,
  Radar,
  RadarChart,
  ResponsiveContainer,
  Scatter,
  ScatterChart,
  Tooltip,
  XAxis,
  YAxis,
  ZAxis,
} from 'recharts';
import {
  STRATEGY_META,
  type ComparisonRow,
  type StrategyId,
} from '../types/api';

const TOOLTIP_STYLE = {
  backgroundColor: '#0E1628',
  border: '1px solid #233352',
  borderRadius: '8px',
  color: '#E2E8F0',
  fontSize: '12px',
};

function fmtScore(val: unknown): string {
  return typeof val === 'number' ? val.toFixed(3) : String(val ?? '0.000');
}

function fmtMs(val: unknown): string {
  return typeof val === 'number' ? `${Math.round(val).toLocaleString()} ms` : String(val ?? '');
}

function averageByStrategy(rows: ComparisonRow[]) {
  const grouped = new Map<StrategyId, ComparisonRow[]>();
  for (const row of rows) {
    const arr = grouped.get(row.strategy) ?? [];
    arr.push(row);
    grouped.set(row.strategy, arr);
  }
  const avg = (list: ComparisonRow[], key: keyof ComparisonRow) =>
    list.reduce((s, r) => s + Number(r[key] ?? 0), 0) / (list.length || 1);

  return Array.from(grouped.entries()).map(([strategy, list]) => ({
    strategy,
    label: STRATEGY_META[strategy]?.label ?? strategy,
    color: STRATEGY_META[strategy]?.color ?? '#38BDF8',
    faithfulness: Number(avg(list, 'faithfulness').toFixed(3)),
    answer_relevancy: Number(avg(list, 'answer_relevancy').toFixed(3)),
    context_precision: Number(avg(list, 'context_precision').toFixed(3)),
    context_recall: Number(avg(list, 'context_recall').toFixed(3)),
    groundedness: Number(avg(list, 'groundedness').toFixed(3)),
    relevance: Number(avg(list, 'relevance').toFixed(3)),
    coherence: Number(avg(list, 'coherence').toFixed(3)),
    avg_latency_ms: Math.round(avg(list, 'avg_latency_ms')),
    p95_latency_ms: Math.round(avg(list, 'p95_latency_ms')),
    avg_tokens: Math.round(avg(list, 'avg_tokens')),
    total_cost_usd: Number(
      list.reduce((s, r) => s + Number(r.total_cost_usd ?? 0), 0).toFixed(5)
    ),
  }));
}

export function StrategyRadarChart({ rows }: { rows: ComparisonRow[] }) {
  const strategies = averageByStrategy(rows);
  const metrics: { key: keyof (typeof strategies)[number]; label: string }[] = [
    { key: 'faithfulness', label: 'Faithfulness' },
    { key: 'answer_relevancy', label: 'Ans. Relevancy' },
    { key: 'context_precision', label: 'Ctx. Precision' },
    { key: 'context_recall', label: 'Ctx. Recall' },
    { key: 'groundedness', label: 'Groundedness' },
    { key: 'relevance', label: 'TruLens Rel.' },
    { key: 'coherence', label: 'Coherence' },
  ];

  const data = metrics.map((m) => {
    const point: Record<string, string | number> = { metric: m.label };
    for (const s of strategies) {
      point[s.strategy] = Number(s[m.key]);
    }
    return point;
  });

  return (
    <ResponsiveContainer width="100%" height={340}>
      <RadarChart data={data}>
        <PolarGrid stroke="#233352" />
        <PolarAngleAxis dataKey="metric" tick={{ fill: '#94A3B8', fontSize: 11 }} />
        <PolarRadiusAxis
          angle={30}
          domain={[0, 1]}
          tick={{ fill: '#64748B', fontSize: 10 }}
        />
        {strategies.map((s) => (
          <Radar
            key={s.strategy}
            name={s.label}
            dataKey={s.strategy}
            stroke={s.color}
            fill={s.color}
            fillOpacity={0.18}
            strokeWidth={2}
          />
        ))}
        <Legend wrapperStyle={{ fontSize: '12px' }} />
        <Tooltip contentStyle={TOOLTIP_STYLE} formatter={fmtScore} />
      </RadarChart>
    </ResponsiveContainer>
  );
}

export function MetricGroupBarChart({
  rows,
  mode,
}: {
  rows: ComparisonRow[];
  mode: 'ragas' | 'trulens';
}) {
  const strategies = averageByStrategy(rows);
  const bars =
    mode === 'ragas'
      ? [
          { key: 'faithfulness', label: 'Faithfulness', color: '#38BDF8' },
          { key: 'answer_relevancy', label: 'Ans. Relevancy', color: '#10B981' },
          { key: 'context_precision', label: 'Ctx. Precision', color: '#F59E0B' },
          { key: 'context_recall', label: 'Ctx. Recall', color: '#A78BFA' },
        ]
      : [
          { key: 'groundedness', label: 'Groundedness', color: '#10B981' },
          { key: 'relevance', label: 'Relevance', color: '#38BDF8' },
          { key: 'coherence', label: 'Coherence', color: '#F59E0B' },
        ];

  return (
    <ResponsiveContainer width="100%" height={320}>
      <BarChart data={strategies} barGap={4}>
        <CartesianGrid stroke="#1E2D4A" strokeDasharray="3 3" vertical={false} />
        <XAxis dataKey="label" tick={{ fill: '#CBD5E1', fontSize: 12 }} />
        <YAxis domain={[0, 1]} tick={{ fill: '#94A3B8', fontSize: 11 }} />
        <Tooltip contentStyle={TOOLTIP_STYLE} formatter={fmtScore} />
        <Legend wrapperStyle={{ fontSize: '12px' }} />
        {bars.map((b) => (
          <Bar
            key={b.key}
            dataKey={b.key}
            name={b.label}
            fill={b.color}
            radius={[4, 4, 0, 0]}
          />
        ))}
      </BarChart>
    </ResponsiveContainer>
  );
}

export function LatencyBarChart({ rows }: { rows: ComparisonRow[] }) {
  const strategies = averageByStrategy(rows);

  return (
    <ResponsiveContainer width="100%" height={320}>
      <BarChart data={strategies} barGap={6}>
        <CartesianGrid stroke="#1E2D4A" strokeDasharray="3 3" vertical={false} />
        <XAxis dataKey="label" tick={{ fill: '#CBD5E1', fontSize: 12 }} />
        <YAxis tick={{ fill: '#94A3B8', fontSize: 11 }} />
        <Tooltip contentStyle={TOOLTIP_STYLE} formatter={fmtMs} />
        <Legend wrapperStyle={{ fontSize: '12px' }} />
        <Bar
          dataKey="avg_latency_ms"
          name="Avg Latency (ms)"
          fill="#38BDF8"
          radius={[4, 4, 0, 0]}
        />
        <Bar
          dataKey="p95_latency_ms"
          name="P95 Latency (ms)"
          fill="#F59E0B"
          radius={[4, 4, 0, 0]}
        />
      </BarChart>
    </ResponsiveContainer>
  );
}

export function LatencyAccuracyScatter({ rows }: { rows: ComparisonRow[] }) {
  const data = rows.map((r) => ({
    name: `${STRATEGY_META[r.strategy]?.short ?? r.strategy} (${r.chunker})`,
    latency: Math.round(r.avg_latency_ms),
    faithfulness: Number(r.faithfulness.toFixed(3)),
    tokens: Math.round(r.avg_tokens),
    color: STRATEGY_META[r.strategy]?.color ?? '#38BDF8',
  }));

  return (
    <ResponsiveContainer width="100%" height={320}>
      <ScatterChart margin={{ top: 12, right: 16, bottom: 8, left: 0 }}>
        <CartesianGrid stroke="#1E2D4A" strokeDasharray="3 3" />
        <XAxis
          type="number"
          dataKey="latency"
          name="Avg Latency"
          unit="ms"
          tick={{ fill: '#94A3B8', fontSize: 11 }}
        />
        <YAxis
          type="number"
          dataKey="faithfulness"
          name="Faithfulness"
          domain={[0, 1]}
          tick={{ fill: '#94A3B8', fontSize: 11 }}
        />
        <ZAxis type="number" dataKey="tokens" range={[80, 320]} name="Avg Tokens" />
        <Tooltip
          cursor={{ strokeDasharray: '3 3', stroke: '#38BDF8' }}
          contentStyle={TOOLTIP_STYLE}
        />
        <Scatter name="Strategy / Chunker" data={data}>
          {data.map((entry, idx) => (
            <Cell key={idx} fill={entry.color} />
          ))}
        </Scatter>
      </ScatterChart>
    </ResponsiveContainer>
  );
}

export function ScoreHeatmap({ rows }: { rows: ComparisonRow[] }) {
  const cols: { key: keyof ComparisonRow; label: string }[] = [
    { key: 'faithfulness', label: 'Faith.' },
    { key: 'answer_relevancy', label: 'Ans Rel.' },
    { key: 'context_precision', label: 'Ctx Prec.' },
    { key: 'context_recall', label: 'Ctx Rec.' },
    { key: 'groundedness', label: 'Ground.' },
    { key: 'relevance', label: 'Tru Rel.' },
    { key: 'coherence', label: 'Coher.' },
  ];

  const cellStyle = (v: number) => {
    if (v >= 0.8) return 'bg-emerald-500/25 text-emerald-200 border-emerald-500/30';
    if (v >= 0.6) return 'bg-sky-500/20 text-sky-200 border-sky-500/30';
    if (v >= 0.4) return 'bg-amber-500/20 text-amber-200 border-amber-500/30';
    return 'bg-rose-500/20 text-rose-200 border-rose-500/30';
  };

  return (
    <div className="overflow-x-auto">
      <table className="w-full border-collapse text-left text-xs">
        <thead>
          <tr className="border-b border-[#233352] text-slate-400">
            <th className="py-2.5 pr-4 font-semibold">Strategy / Chunker</th>
            {cols.map((c) => (
              <th key={c.key} className="px-2 py-2.5 text-center font-semibold">
                {c.label}
              </th>
            ))}
          </tr>
        </thead>
        <tbody className="divide-y divide-[#1B2A44]">
          {rows.map((r, i) => (
            <tr key={`${r.strategy}-${r.chunker}-${i}`}>
              <td className="py-2.5 pr-4 font-medium text-slate-200">
                <span>{STRATEGY_META[r.strategy]?.label ?? r.strategy}</span>
                <span className="ml-2 rounded bg-[#17233B] px-1.5 py-0.5 font-mono text-[10px] text-slate-400">
                  {r.chunker}
                </span>
              </td>
              {cols.map((c) => {
                const v = Number(r[c.key] ?? 0);
                return (
                  <td key={c.key} className="px-1.5 py-1.5 text-center">
                    <span
                      className={`inline-block w-14 rounded border py-1 font-mono text-[11px] tabular-nums ${cellStyle(v)}`}
                    >
                      {v.toFixed(3)}
                    </span>
                  </td>
                );
              })}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}
