import type { SimulationLimits } from "@/lib/types"

export interface Experiment {
  scenario: string
  /** Traffic multiplier applied to the seeded workload. */
  intensity: number
  seed: number
  duration: number
  initialInstances: number
  initialQueue: number
}

export const FIRST_UNSEEN_SEED = 1_000_000

/** Mirrors the backend defaults; the server's /meta limits take precedence. */
export const DEFAULT_LIMITS: SimulationLimits = {
  intensity_min: 0.5,
  intensity_max: 1.5,
  duration_min: 20,
  duration_max: 500,
  duration_default: 200,
}

export const DEFAULT_EXPERIMENT: Experiment = {
  scenario: "spike",
  intensity: 1,
  seed: FIRST_UNSEEN_SEED,
  duration: DEFAULT_LIMITS.duration_default,
  initialInstances: 2,
  initialQueue: 0,
}

export interface Preset {
  id: string
  label: string
  description: string
  values: Omit<Experiment, "seed">
}

export const PRESETS: Preset[] = [
  {
    id: "spike",
    label: "Traffic Spike",
    description: "High traffic arrives while only a few instances are running.",
    values: { scenario: "spike", intensity: 1.3, duration: 200, initialInstances: 2, initialQueue: 0 },
  },
  {
    id: "overprovisioned",
    label: "Overprovisioned",
    description: "Low traffic and a large starting fleet: idle capacity is wasted money.",
    values: { scenario: "stable", intensity: 0.5, duration: 200, initialInstances: 8, initialQueue: 0 },
  },
  {
    id: "queue",
    label: "Queue Pressure",
    description: "Steady traffic, but 800 requests are already waiting at step 0.",
    values: { scenario: "stable", intensity: 1, duration: 200, initialInstances: 3, initialQueue: 800 },
  },
  {
    id: "periodic",
    label: "Periodic Traffic",
    description: "Load rises and falls repeatedly; capacity has to follow it.",
    values: { scenario: "periodic", intensity: 1, duration: 200, initialInstances: 3, initialQueue: 0 },
  },
]

export function matchingPreset(experiment: Experiment): Preset | undefined {
  return PRESETS.find((preset) =>
    (Object.keys(preset.values) as (keyof Preset["values"])[]).every(
      (key) => preset.values[key] === experiment[key]
    )
  )
}
