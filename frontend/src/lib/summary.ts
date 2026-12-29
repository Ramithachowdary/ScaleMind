import type { EpisodeSummary, TraceStep } from "./types"

/** Linear-interpolated percentile (matches numpy.percentile's default). */
function percentile(sorted: number[], q: number): number {
  if (sorted.length === 0) return 0
  const position = ((sorted.length - 1) * q) / 100
  const lower = Math.floor(position)
  const upper = Math.ceil(position)
  return sorted[lower] + (sorted[upper] - sorted[lower]) * (position - lower)
}

/**
 * Episode metrics from a trace. Mirrors the Python `summarize_episode`; used in
 * demo mode, where saved traces have no precomputed summary.
 */
export function summarizeTrace(trace: TraceStep[]): EpisodeSummary {
  const n = Math.max(1, trace.length)
  const sum = (pick: (s: TraceStep) => number) => trace.reduce((acc, s) => acc + pick(s), 0)
  const demand = sum((s) => s.demand)
  const dropped = sum((s) => s.dropped)
  const latency = trace.map((s) => s.latency_ms).sort((a, b) => a - b)
  return {
    total_reward: sum((s) => s.reward),
    avg_latency_ms: sum((s) => s.latency_ms) / n,
    p95_latency_ms: percentile(latency, 95),
    sla_violation_rate: (100 * sum((s) => (s.sla_violated ? 1 : 0))) / n,
    total_cost: sum((s) => s.cost),
    avg_cpu: (100 * sum((s) => s.cpu)) / n,
    avg_instances: sum((s) => s.instances) / n,
    total_dropped: dropped,
    dropped_pct: (100 * dropped) / Math.max(1, demand),
    scaling_events: sum((s) => (s.scaled ? 1 : 0)),
  }
}
