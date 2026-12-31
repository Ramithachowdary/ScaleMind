export type PolicyName = "threshold" | "q_learning" | "fixed_4" | "fixed_8"

export interface TraceStep {
  step: number
  demand: number
  instances: number
  capacity: number
  cpu: number
  queue: number
  latency_ms: number
  dropped: number
  cost: number
  reward: number
  latency_penalty: number
  dropped_penalty: number
  cost_penalty: number
  scaling_penalty: number
  action: number
  pending: number
  trend: number
  sla_violated: boolean
  scaled: boolean
  state: number[]
  q_values: number[] | null
  explanation?: string
}

export interface Summary {
  total_reward: number
  avg_latency_ms: number
  p95_latency_ms: number
  sla_violation_rate: number
  total_cost: number
  avg_cpu: number
  avg_instances: number
  total_dropped: number
  dropped_pct: number
  scaling_events: number
}

export interface PolicyRun {
  name: PolicyName
  summary: Summary
  trace: TraceStep[]
}

export interface PatternInfo {
  id: string
  scenario: string
  label: string
  description: string
}

export interface Comparison extends PatternInfo {
  seed: number | null
  duration: number
  policies: PolicyRun[]
}

export interface CompareResponse extends Omit<Comparison, "scenario"> {
  sla_latency_ms: number
  startup_delay: number
}

type Row = Record<string, number | string>

export interface Results {
  config: Record<string, number | Record<string, number>>
  training: {
    episodes: number
    seeds: number[]
    shipped_seed: number
    epsilon_decay: number
    seed_ranges: Record<string, [number, number]>
    validation_reward: Record<string, number>
    curve: Row[]
  }
  patterns: PatternInfo[]
  comparisons: Record<string, Comparison>
  wikipedia: {
    label: string
    source_url: string
    date: string
    hours: number
    min_views: number
    max_views: number
    scaling: string
  }
  worldcup?: {
    label: string
    source_url: string
    demo_day: string
    days: { date: string; match: string }[]
    scaling: string
  }
  evaluation: {
    scenarios: string[]
    policies: string[]
    seeds_per_scenario: number
    shipped: {
      overall: Row[]
      by_scenario: Row[]
      wikipedia: Row[]
      wins_vs_threshold: Record<string, number>
      worldcup?: Row[]
      worldcup_mean?: Row[]
    }
    across_seeds: {
      q_learning_overall: Row[]
      baselines_overall: Row[]
      q_learning_by_scenario: Row[]
      baselines_by_scenario: Row[]
      q_learning_wikipedia: Row[]
      baselines_wikipedia: Row[]
      per_seed_overall: Row[]
    }
  }
}

export interface Health {
  status: "ok" | "degraded"
  model_loaded: boolean
  results_loaded: boolean
  errors: string[]
}
