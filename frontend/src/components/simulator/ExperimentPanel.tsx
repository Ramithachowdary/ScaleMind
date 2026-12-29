import { Loader2, Play, Shuffle } from "lucide-react"
import type { ReactNode } from "react"

import { Button } from "@/components/ui/button"
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card"
import { Input } from "@/components/ui/input"
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from "@/components/ui/select"
import { Slider } from "@/components/ui/slider"
import { DEFAULT_POLICIES, SCENARIO_INFO, getPolicy, scenarioLabel } from "@/lib/policies"
import type { SimConfig, SimulationLimits } from "@/lib/types"
import { cn } from "@/lib/utils"

import { PRESETS, matchingPreset, type Experiment, type Preset } from "./presets"

function Field({
  label,
  value,
  children,
}: {
  label: string
  value?: string
  children: ReactNode
}) {
  return (
    <div className="space-y-2">
      <div className="flex items-center justify-between text-xs">
        <span className="font-medium text-muted-foreground">{label}</span>
        {value && <span className="tabular font-mono text-foreground">{value}</span>}
      </div>
      {children}
    </div>
  )
}

function Assumption({ label, value }: { label: string; value: string }) {
  return (
    <div className="rounded-lg border bg-background/40 px-3 py-2">
      <dt className="text-[11px] text-muted-foreground">{label}</dt>
      <dd className="tabular text-sm font-medium">{value}</dd>
    </div>
  )
}

export function ExperimentPanel({
  experiment,
  onChange,
  onPreset,
  onNewSeed,
  onRun,
  loading,
  editable,
  scenarios,
  limits,
  config,
  policies,
  onTogglePolicy,
}: {
  experiment: Experiment
  onChange: (patch: Partial<Experiment>) => void
  onPreset: (preset: Preset) => void
  onNewSeed: () => void
  onRun: () => void
  loading: boolean
  /** False in demo mode: only the saved run can be replayed. */
  editable: boolean
  scenarios: string[]
  limits: SimulationLimits
  config: SimConfig
  policies: string[]
  onTogglePolicy: (name: string) => void
}) {
  const activePreset = matchingPreset(experiment)

  return (
    <Card className="gap-5">
      <CardHeader className="flex-row flex-wrap items-start justify-between gap-3">
        <div className="space-y-1">
          <CardTitle>Experiment setup</CardTitle>
          <CardDescription>
            Pick a preset or tune the workload and starting conditions. Every controller gets exactly the same
            traffic and initial backlog.
          </CardDescription>
        </div>
        <Button size="lg" onClick={onRun} disabled={loading}>
          {loading ? <Loader2 className="animate-spin" /> : <Play />}
          {editable ? "Run Experiment" : "Replay saved run"}
        </Button>
      </CardHeader>

      <CardContent className="space-y-5">
        <div className="space-y-2">
          <span className="text-xs font-medium text-muted-foreground">Presets</span>
          <div className="grid grid-cols-1 gap-2 sm:grid-cols-2 xl:grid-cols-4">
            {PRESETS.map((preset) => {
              const active = activePreset?.id === preset.id
              return (
                <button
                  key={preset.id}
                  type="button"
                  disabled={!editable}
                  aria-pressed={active}
                  onClick={() => onPreset(preset)}
                  className={cn(
                    "rounded-lg border px-3 py-2 text-left transition-colors disabled:cursor-not-allowed disabled:opacity-50",
                    active ? "border-primary bg-primary/10" : "bg-background/40 hover:bg-secondary/60"
                  )}
                >
                  <div className="text-sm font-medium">{preset.label}</div>
                  <div className="text-xs text-muted-foreground">{preset.description}</div>
                </button>
              )
            })}
          </div>
        </div>

        <div className="grid grid-cols-1 gap-x-6 gap-y-5 lg:grid-cols-2">
          <fieldset className="space-y-4">
            <legend className="mb-3 text-xs font-semibold tracking-wide text-foreground uppercase">Workload</legend>
            <Field label="Traffic scenario">
              <Select value={experiment.scenario} onValueChange={(scenario) => onChange({ scenario })}>
                <SelectTrigger aria-label="Traffic scenario" className="w-full">
                  <SelectValue />
                </SelectTrigger>
                <SelectContent>
                  {scenarios.map((id) => (
                    <SelectItem key={id} value={id}>
                      {scenarioLabel(id)}
                    </SelectItem>
                  ))}
                </SelectContent>
              </Select>
              <p className="text-xs text-muted-foreground">{SCENARIO_INFO[experiment.scenario]?.description}</p>
            </Field>
            <Field label="Traffic intensity" value={`${experiment.intensity.toFixed(2)}×`}>
              <Slider
                aria-label="Traffic intensity"
                min={limits.intensity_min}
                max={limits.intensity_max}
                step={0.05}
                value={[experiment.intensity]}
                disabled={!editable}
                onValueChange={([value]) => onChange({ intensity: Math.round(value * 100) / 100 })}
              />
            </Field>
            <Field label="Duration" value={`${experiment.duration} steps`}>
              <Slider
                aria-label="Duration"
                min={limits.duration_min}
                max={limits.duration_max}
                step={10}
                value={[experiment.duration]}
                disabled={!editable}
                onValueChange={([value]) => onChange({ duration: value })}
              />
            </Field>
            <Field label="Workload seed">
              <div className="flex gap-2">
                <Input
                  aria-label="Workload seed"
                  type="number"
                  min={0}
                  value={experiment.seed}
                  disabled={!editable}
                  onChange={(event) =>
                    onChange({ seed: Math.max(0, Math.floor(Number(event.target.value) || 0)) })
                  }
                />
                <Button type="button" variant="outline" disabled={!editable} onClick={onNewSeed}>
                  <Shuffle /> New seed
                </Button>
              </div>
              <p className="text-xs text-muted-foreground">Same seed + settings always gives the same workload.</p>
            </Field>
          </fieldset>

          <fieldset className="space-y-4">
            <legend className="mb-3 text-xs font-semibold tracking-wide text-foreground uppercase">
              Starting conditions
            </legend>
            <Field label="Starting instances" value={String(experiment.initialInstances)}>
              <Slider
                aria-label="Starting instances"
                min={config.min_instances}
                max={config.max_instances}
                step={1}
                value={[experiment.initialInstances]}
                disabled={!editable}
                onValueChange={([value]) => onChange({ initialInstances: value })}
              />
              <p className="text-xs text-muted-foreground">
                Used by Threshold and ScaleMind. Fixed controllers keep their own size.
              </p>
            </Field>
            <Field label="Initial request backlog" value={`${experiment.initialQueue} requests`}>
              <Slider
                aria-label="Initial request backlog"
                min={0}
                max={config.queue_capacity}
                step={50}
                value={[experiment.initialQueue]}
                disabled={!editable}
                onValueChange={([value]) => onChange({ initialQueue: value })}
              />
              <p className="text-xs text-muted-foreground">Requests already waiting at step 0 (limit {config.queue_capacity}).</p>
            </Field>

            <div className="space-y-2">
              <span className="text-xs font-medium text-muted-foreground">Controllers to compare</span>
              <div className="flex flex-wrap gap-2">
                {DEFAULT_POLICIES.map((name) => {
                  const policy = getPolicy(name)
                  const active = policies.includes(name)
                  return (
                    <button
                      key={name}
                      type="button"
                      aria-pressed={active}
                      onClick={() => onTogglePolicy(name)}
                      className={cn(
                        "flex items-center gap-2 rounded-full border px-3 py-1.5 text-xs font-medium transition-colors",
                        active
                          ? "border-input bg-secondary text-foreground"
                          : "border-transparent bg-muted/50 text-muted-foreground hover:text-foreground"
                      )}
                    >
                      <span
                        className="size-2.5 rounded-full"
                        style={{ background: active ? policy.color : "transparent", outline: `1.5px solid ${policy.color}` }}
                      />
                      {policy.short}
                    </button>
                  )
                })}
              </div>
            </div>
          </fieldset>
        </div>

        <div className="space-y-2">
          <span className="text-xs font-medium text-muted-foreground">
            Simulator assumptions (fixed: the agent was trained under exactly these)
          </span>
          <dl className="grid grid-cols-2 gap-2 sm:grid-cols-3 xl:grid-cols-5">
            <Assumption label="Capacity per instance" value={`${config.capacity_per_instance} req/step`} />
            <Assumption label="Instances" value={`${config.min_instances}–${config.max_instances}`} />
            <Assumption label="Queue capacity" value={`${config.queue_capacity} req`} />
            <Assumption label="SLA latency target" value={`${config.sla_latency_ms} ms`} />
            <Assumption label="Cost per instance" value={`${config.instance_cost_per_step} / step`} />
          </dl>
        </div>
      </CardContent>
    </Card>
  )
}
