import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card"
import { ACTION_LABELS, getPolicy } from "@/lib/policies"
import type { SimConfig, TraceStep } from "@/lib/types"
import { cn } from "@/lib/utils"

/** Human-readable range of discretisation level `level` given its upper `edges`. */
function levelRange(edges: number[], level: number, scale = 1, unit = ""): string {
  const low = level === 0 ? null : edges[level - 1] * scale
  const high = level >= edges.length ? null : edges[level] * scale
  const fmt = (value: number) => `${+value.toFixed(2)}${unit}`
  if (low === null && high !== null) return `< ${fmt(high)}`
  if (high === null && low !== null) return `≥ ${fmt(low)}`
  return `${fmt(low ?? 0)} – ${fmt(high ?? 0)}`
}

export function describeState(state: number[], config: SimConfig) {
  const [cpu, demand, queue, instances] = state
  return [
    { label: "CPU level", level: cpu, detail: levelRange(config.cpu_bins, cpu, 100, "%") },
    {
      label: "Traffic level",
      level: demand,
      detail: `${levelRange(config.demand_bins, demand, 100, "%")} of max capacity`,
    },
    {
      label: "Queue level",
      level: queue,
      detail: `${levelRange(config.queue_bins, queue)} steps to drain`,
    },
    { label: "Instances", level: instances, detail: String(instances + config.min_instances) },
  ]
}

const fmt = (value: number, decimals = 2) => value.toFixed(decimals).replace("-0.00", "0.00")

function Row({ label, children }: { label: string; children: React.ReactNode }) {
  return (
    <div className="flex items-baseline justify-between gap-3 py-1.5 text-sm">
      <span className="text-muted-foreground">{label}</span>
      <span className="tabular text-right font-medium">{children}</span>
    </div>
  )
}

/** Explains one controller's decision at one step, using the simulator's own numbers. */
export function DecisionInspector({
  policy,
  step,
  instancesBefore,
  config,
}: {
  policy: string
  step: TraceStep
  instancesBefore: number
  config: SimConfig
}) {
  const style = getPolicy(policy)
  const q = step.q_values
  const allZero = q !== null && q.every((value) => value === 0)
  const best = q ? Math.max(...q) : 0
  const worst = q ? Math.min(...q) : 0
  const penalties = [
    ["Latency", step.latency_penalty],
    ["Dropped requests", step.dropped_penalty],
    ["Instance cost", step.cost_penalty],
    ["Scaling change", step.scaling_penalty],
  ] as const

  return (
    <Card className="gap-3">
      <CardHeader>
        <CardTitle className="flex items-center gap-2 text-sm">
          <span className="size-2.5 rounded-full" style={{ background: style.color }} />
          Decision inspector · {style.short} · step {step.step}
        </CardTitle>
        <CardDescription className="text-xs">
          What the controller saw, what it chose, and what the simulator returned.
        </CardDescription>
      </CardHeader>
      <CardContent className="grid grid-cols-1 gap-6 md:grid-cols-2">
        <div className="space-y-5">
          <section>
            <h3 className="mb-1 text-xs font-semibold tracking-wide text-muted-foreground uppercase">
              State observed before the action
            </h3>
            <div className="divide-y rounded-lg border bg-background/40 px-3">
              {describeState(step.state, config).map((item) => (
                <Row key={item.label} label={item.label}>
                  {item.label === "Instances" ? item.detail : `${item.level} · ${item.detail}`}
                </Row>
              ))}
            </div>
          </section>

          <section>
            <h3 className="mb-1 text-xs font-semibold tracking-wide text-muted-foreground uppercase">
              Q-values (expected return)
            </h3>
            {q ? (
              <>
                <ul className="space-y-1.5">
                  {ACTION_LABELS.map((label, action) => {
                    const chosen = step.action === action
                    const width = best === worst ? 0 : ((q[action] - worst) / (best - worst)) * 100
                    return (
                      <li
                        key={label}
                        className={cn(
                          "rounded-lg border px-3 py-2",
                          chosen ? "border-primary bg-primary/10" : "bg-background/40"
                        )}
                      >
                        <div className="flex items-center justify-between text-sm">
                          <span className={cn("font-medium", chosen && "text-primary")}>
                            {label}
                            {chosen && " · selected"}
                          </span>
                          <span className="tabular font-mono">{fmt(q[action], 3)}</span>
                        </div>
                        <div className="mt-1.5 h-1 rounded-full bg-muted">
                          <div className="h-1 rounded-full bg-primary/70" style={{ width: `${width}%` }} />
                        </div>
                      </li>
                    )
                  })}
                </ul>
                <p className="mt-2 text-xs text-muted-foreground">
                  {allZero
                    ? "This state was never updated during training (all Q-values are 0), so the agent defaults to Maintain."
                    : "Values from the learned Q-table; higher means better expected long-run reward. Bars compare the three values only."}
                </p>
              </>
            ) : (
              <p className="rounded-lg border bg-background/40 px-3 py-2 text-sm text-muted-foreground">
                Not applicable: {style.short} is rule-based and has no Q-table.
              </p>
            )}
          </section>
        </div>

        <div className="space-y-5">
          <section>
            <h3 className="mb-1 text-xs font-semibold tracking-wide text-muted-foreground uppercase">
              Action and result
            </h3>
            <div className="divide-y rounded-lg border bg-background/40 px-3">
              <Row label="Selected action">{ACTION_LABELS[step.action]}</Row>
              <Row label="Instances">
                {instancesBefore} → {step.instances}
              </Row>
              <Row label="CPU">{Math.round(step.cpu * 100)}%</Row>
              <Row label="Queue">{Math.round(step.queue)} requests</Row>
              <Row label="Latency">{Math.round(step.latency_ms)} ms</Row>
              <Row label="Dropped">{Math.round(step.dropped)} requests</Row>
            </div>
          </section>

          <section>
            <h3 className="mb-1 text-xs font-semibold tracking-wide text-muted-foreground uppercase">
              Reward received
            </h3>
            <div className="divide-y rounded-lg border bg-background/40 px-3">
              {penalties.map(([label, value]) => (
                <Row key={label} label={`${label} penalty`}>
                  {value === 0 ? "0.00" : `−${fmt(value)}`}
                </Row>
              ))}
              <Row label="Reward (sum)">
                <span className="text-primary">{fmt(step.reward)}</span>
              </Row>
            </div>
          </section>
        </div>
      </CardContent>
    </Card>
  )
}
