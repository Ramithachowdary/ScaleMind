import type { MetricKey } from "./types"

export interface MetricInfo {
  key: MetricKey
  label: string
  unit: string
  decimals: number
  /** Which direction is better; "none" means the metric is informational. */
  better: "lower" | "higher" | "none"
  hint: string
}

export const METRICS: MetricInfo[] = [
  { key: "total_reward", label: "Total reward", unit: "", decimals: 1, better: "higher", hint: "Sum of per-step rewards. Closer to zero is better." },
  { key: "sla_violation_rate", label: "SLA violations", unit: "%", decimals: 1, better: "lower", hint: "Share of steps with latency above the SLA target or dropped requests." },
  { key: "avg_latency_ms", label: "Avg latency", unit: " ms", decimals: 0, better: "lower", hint: "Mean modelled response time." },
  { key: "p95_latency_ms", label: "P95 latency", unit: " ms", decimals: 0, better: "lower", hint: "95th percentile of per-step latency (the slow tail)." },
  { key: "total_cost", label: "Resource cost", unit: "", decimals: 0, better: "lower", hint: "Instance-steps paid for during the episode." },
  { key: "total_dropped", label: "Dropped requests", unit: "", decimals: 0, better: "lower", hint: "Requests lost because the queue was full." },
  { key: "scaling_events", label: "Scaling events", unit: "", decimals: 1, better: "lower", hint: "How often the instance count changed (stability)." },
  { key: "avg_cpu", label: "Avg CPU", unit: "%", decimals: 0, better: "none", hint: "Mean utilisation of the provisioned instances." },
]

export const METRIC_BY_KEY = Object.fromEntries(METRICS.map((m) => [m.key, m])) as Record<
  MetricKey,
  MetricInfo
>

export function formatMetric(info: MetricInfo, value: number): string {
  return `${formatNumber(value, info.decimals)}${info.unit}`
}

export function formatNumber(value: number, decimals = 0): string {
  return value.toLocaleString("en-US", {
    minimumFractionDigits: decimals,
    maximumFractionDigits: decimals,
  })
}

/** Signed percentage change of `value` relative to `base`. */
export function percentChange(value: number, base: number): number {
  return base === 0 ? 0 : ((value - base) / base) * 100
}

export function formatSigned(value: number, decimals = 0, suffix = "%"): string {
  const sign = value > 0 ? "+" : value < 0 ? "−" : ""
  return `${sign}${formatNumber(Math.abs(value), decimals)}${suffix}`
}
