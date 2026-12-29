/** Shapes shared with the FastAPI backend and the saved demo_results.json. */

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
  action: number
  latency_penalty: number
  dropped_penalty: number
  cost_penalty: number
  scaling_penalty: number
  sla_violated: boolean
  scaled: boolean
  /** Discretised (cpu, demand, queue, instances) observed before the action. */
  state: number[]
  /** Q-values [scale down, maintain, scale up]; null for rule-based controllers. */
  q_values: number[] | null
}

export interface EpisodeSummary {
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

export type MetricKey = keyof EpisodeSummary

export interface PolicyRun {
  name: string
  summary: EpisodeSummary
  trace: TraceStep[]
}

export interface SimulationResult {
  scenario: string
  seed: number
  sla_latency_ms: number
  intensity: number
  duration: number
  initial_instances: number | null
  initial_queue: number
  /** Model used by the Q-learning controller. */
  model: ModelSummary | null
  policies: PolicyRun[]
}

export interface ModelSummary {
  id: "bundled" | "trained"
  label: string
  trained_episodes: number | null
  seed: number | null
  created_at: string | null
  hyperparameters: AgentConfig | null
  benchmark: OverallRow[] | null
}

export interface SimulationLimits {
  intensity_min: number
  intensity_max: number
  duration_min: number
  duration_max: number
  duration_default: number
}

export interface RewardWeights {
  latency: number
  dropped: number
  cost: number
  scaling: number
  max_latency_penalty: number
}

export interface SimConfig {
  episode_length: number
  min_instances: number
  max_instances: number
  initial_instances: number
  capacity_per_instance: number
  queue_capacity: number
  instance_cost_per_step: number
  base_latency_ms: number
  max_cpu_for_latency: number
  backlog_delay_ms: number
  sla_latency_ms: number
  reward: RewardWeights
  cpu_bins: number[]
  demand_bins: number[]
  queue_bins: number[]
}

export interface AgentConfig {
  alpha: number
  gamma: number
  epsilon_start: number
  epsilon_min: number
  epsilon_decay: number
  seed: number | null
}

export interface CurvePoint {
  episode: number
  epsilon: number
  total_reward: number
  avg_latency_ms: number
  sla_violation_rate: number
  total_cost: number
  total_dropped: number
  scaling_events: number
}

export interface OverallRow extends EpisodeSummary {
  policy: string
}

export interface ScenarioRow extends OverallRow {
  scenario: string
}

export interface Results {
  config: SimConfig
  training: {
    episodes: number
    seed: number
    agent: AgentConfig
    intensity_range?: [number, number]
    backlog_probability?: number
    curve: CurvePoint[]
  }
  evaluation: {
    scenarios: string[]
    policies: string[]
    seeds_per_scenario: number
    trace_seed: number
    overall: OverallRow[]
    by_scenario: ScenarioRow[]
    /** Present in the bundled demo file only. */
    traces?: Record<string, Record<string, TraceStep[]>>
  }
}

export interface Meta {
  scenarios: string[]
  default_policies: string[]
  config: SimConfig
  model: {
    loaded: boolean
    id: string | null
    state_shape: number[] | null
    n_states: number | null
    n_actions: number | null
    trained_episodes: number | null
  }
  models: ModelSummary[]
  active_model: "bundled" | "trained"
  limits: SimulationLimits
  max_training_episodes: number
}

export interface TrainingResult {
  episodes: number
  seed: number
  eval_seeds: number
  duration_s: number
  curve: CurvePoint[]
  overall: OverallRow[]
  model: ModelSummary
}

export interface SimulationRequest {
  scenario: string
  seed: number
  policies: string[]
  intensity: number
  duration: number
  initial_instances: number
  initial_queue: number
}

export interface TrainingRequest {
  episodes: number
  seed: number
  eval_seeds: number
}
