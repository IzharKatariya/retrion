import type { ReactNode } from 'react';

interface MetricCardProps {
  label: string;
  value: string | number;
  sublabel?: string;
  icon?: ReactNode;
  accent?: 'default' | 'teal' | 'emerald' | 'amber' | 'violet';
}

const ACCENT_RING: Record<NonNullable<MetricCardProps['accent']>, string> = {
  default: 'border-[#233352]',
  teal: 'border-[#2E86AB]/60',
  emerald: 'border-emerald-500/40',
  amber: 'border-amber-500/40',
  violet: 'border-violet-500/40',
};

export function MetricCard({
  label,
  value,
  sublabel,
  icon,
  accent = 'default',
}: MetricCardProps) {
  return (
    <div
      className={`rounded-xl border bg-[#111A2E] px-4 py-3.5 transition-colors hover:bg-[#152038] ${ACCENT_RING[accent]}`}
    >
      <div className="flex items-center justify-between gap-2">
        <span className="text-xs font-medium uppercase tracking-wider text-slate-400">
          {label}
        </span>
        {icon && <span className="text-slate-400">{icon}</span>}
      </div>
      <div className="mt-2 font-mono text-2xl font-semibold tracking-tight text-slate-50 tabular-nums">
        {value}
      </div>
      {sublabel && (
        <div className="mt-1 truncate text-xs text-slate-400">{sublabel}</div>
      )}
    </div>
  );
}
