export interface PolicyStyle {
  label: string
  short: string
  color: string
  description: string
}

const KNOWN: Record<string, PolicyStyle> = {
  q_learning: {
    label: "ScaleMind (Q-learning)",
    short: "ScaleMind",
    color: "#34d399",
    description: "Tabular Q-learning agent that learned from reward feedback.",
  },
  threshold: {
    label: "Threshold autoscaler",
    short: "Threshold",
    color: "#fbbf24",
    description: "Rule-based: +1 instance above 70% CPU, -1 below 30%, with a 3-step cooldown.",
  },
  fixed_8: {
    label: "Fixed · 8 instances",
    short: "Fixed 8",
    color: "#a78bfa",
    description: "Always runs the maximum (peak-sized) capacity: safe but expensive.",
  },
  fixed_4: {
    label: "Fixed · 4 instances",
    short: "Fixed 4",
    color: "#94a3b8",
    description: "Always runs a mid-sized fleet: cheap but overloaded at peaks.",
  },
}

export function getPolicy(id: string): PolicyStyle {
  const known = KNOWN[id]
  if (known) return known
  const match = /^fixed_(\d+)$/.exec(id)
  const count = match ? match[1] : "?"
  return {
    label: `Fixed · ${count} instances`,
    short: `Fixed ${count}`,
    color: "#64748b",
    description: `Always runs ${count} instances.`,
  }
}

export const DEFAULT_POLICIES = ["fixed_4", "fixed_8", "threshold", "q_learning"]

export const ACTION_LABELS = ["Scale down", "Maintain", "Scale up"] as const

export const SCENARIO_INFO: Record<string, { label: string; description: string }> = {
  stable: { label: "Stable", description: "Steady traffic with small random noise." },
  spike: { label: "Traffic spike", description: "A sudden surge that fades after a while." },
  ramp_up: { label: "Gradual ramp-up", description: "Demand climbs steadily over the period." },
  ramp_down: { label: "Gradual ramp-down", description: "Demand falls steadily; idle capacity is waste." },
  periodic: { label: "Repeating peaks", description: "Daily-style cycles of peaks and troughs." },
  random: { label: "Random walk", description: "Unpredictable, mean-reverting fluctuations." },
}

export function scenarioLabel(id: string): string {
  return SCENARIO_INFO[id]?.label ?? id
}
