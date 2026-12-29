import { useCallback, useEffect, useMemo, useRef, useState } from "react"
import { ArrowDown, ArrowUp, Cpu, FlaskConical, Info, Server } from "lucide-react"
import { Link } from "react-router-dom"

import { PolicyLegend } from "@/components/charts/chart-kit"
import { SimulationCharts } from "@/components/charts/SimulationCharts"
import { ComparisonTable } from "@/components/common/ComparisonTable"
import { PageHeader } from "@/components/common/PageHeader"
import { ResultsGate } from "@/components/common/ResultsGate"
import { DecisionInspector } from "@/components/simulator/DecisionInspector"
import { ExperimentPanel } from "@/components/simulator/ExperimentPanel"
import { PlaybackBar, type Speed } from "@/components/simulator/PlaybackBar"
import {
  DEFAULT_EXPERIMENT,
  DEFAULT_LIMITS,
  FIRST_UNSEEN_SEED,
  type Experiment,
  type Preset,
} from "@/components/simulator/presets"
import { StepMetrics } from "@/components/simulator/StepMetrics"
import { Badge } from "@/components/ui/badge"
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card"
import { Skeleton } from "@/components/ui/skeleton"
import { ApiError, NetworkError, api } from "@/lib/api"
import { ACTION_LABELS, DEFAULT_POLICIES, getPolicy, scenarioLabel } from "@/lib/policies"
import { summarizeTrace } from "@/lib/summary"
import type { ModelSummary, Results, SimulationResult } from "@/lib/types"
import { cn } from "@/lib/utils"
import { useBackend } from "@/state/backend"

const BASE_STEP_MS = 150

/** The saved evaluation run bundled with the app (demo mode and offline fallback). */
function savedRun(demo: Results, scenario: string, policies: string[]): SimulationResult {
  const traces = demo.evaluation.traces?.[scenario]
  if (!traces) throw new Error("Saved demo traces are not available for this scenario.")
  const runs = policies
    .filter((name) => traces[name])
    .map((name) => ({ name, trace: traces[name], summary: summarizeTrace(traces[name]) }))
  return {
    scenario,
    seed: demo.evaluation.trace_seed,
    sla_latency_ms: demo.config.sla_latency_ms,
    intensity: 1,
    duration: runs[0]?.trace.length ?? demo.config.episode_length,
    initial_instances: demo.config.initial_instances,
    initial_queue: 0,
    model: null,
    policies: runs,
  }
}

function ModeStrip({ live, model }: { live: boolean; model: ModelSummary | null }) {
  return (
    <div className="flex flex-wrap items-center gap-x-4 gap-y-2 rounded-xl border bg-card/60 px-4 py-2.5 text-xs">
      {live ? (
        <span className="flex items-center gap-2">
          <Badge variant="outline" className="border-primary/40 text-primary">
            <Server className="size-3" /> Backend simulation
          </Badge>
          <span className="text-muted-foreground">
            Computed by the Python simulator. This is a simulated environment, not real cloud monitoring.
          </span>
        </span>
      ) : (
        <span className="flex items-center gap-2">
          <Badge variant="outline" className="border-warning/50 text-warning">
            <FlaskConical className="size-3" /> Demo mode
          </Badge>
          <span className="text-muted-foreground">
            Replaying results saved with the app. Start the backend to run custom experiments.
          </span>
        </span>
      )}
      <span className="flex items-center gap-2 sm:ml-auto">
        <Cpu className="size-3.5 text-muted-foreground" />
        {model ? (
          <span>
            <span className="text-muted-foreground">Q-learning model:</span>{" "}
            <span className="font-medium">{model.label}</span>
            <span className="text-muted-foreground">
              {model.trained_episodes ? ` · ${model.trained_episodes.toLocaleString("en-US")} episodes` : ""}
              {model.seed !== null ? ` · seed ${model.seed}` : ""}
            </span>{" "}
            <Link to="/training" className="text-primary underline-offset-4 hover:underline">
              change
            </Link>
          </span>
        ) : (
          <span className="text-muted-foreground">Q-learning model: bundled (saved results)</span>
        )}
      </span>
    </div>
  )
}

function DecisionLog({ result, cursor, policy }: { result: SimulationResult; cursor: number; policy: string }) {
  const run = result.policies.find((p) => p.name === policy) ?? result.policies[0]
  const events = useMemo(
    () => run.trace.slice(0, cursor).filter((step) => step.scaled).slice(-12).reverse(),
    [run, cursor]
  )
  return (
    <Card className="gap-3">
      <CardHeader>
        <CardTitle className="text-sm">Scaling log · {getPolicy(run.name).short}</CardTitle>
        <CardDescription className="text-xs">
          Most recent scaling actions up to the current step (metrics shown are after the action).
        </CardDescription>
      </CardHeader>
      <CardContent>
        {events.length === 0 ? (
          <p className="py-6 text-center text-sm text-muted-foreground">No scaling actions yet.</p>
        ) : (
          <ul className="max-h-72 space-y-1.5 overflow-y-auto pr-1">
            {events.map((step) => {
              const up = step.action === 2
              return (
                <li
                  key={step.step}
                  className="flex flex-wrap items-center gap-x-3 gap-y-1 rounded-lg border bg-background/40 px-3 py-2 text-xs"
                >
                  <span className="tabular w-14 font-mono text-muted-foreground">t={step.step}</span>
                  <span className={cn("flex w-24 items-center gap-1 font-medium", up ? "text-primary" : "text-sky-400")}>
                    {up ? <ArrowUp className="size-3.5" /> : <ArrowDown className="size-3.5" />}
                    {ACTION_LABELS[step.action]}
                  </span>
                  <span className="tabular text-foreground">{step.instances} instances</span>
                  <span className="tabular text-muted-foreground">
                    CPU {Math.round(step.cpu * 100)}% · queue {Math.round(step.queue)} · {Math.round(step.latency_ms)} ms
                  </span>
                </li>
              )
            })}
          </ul>
        )}
      </CardContent>
    </Card>
  )
}

function Content({ results }: { results: Results }) {
  const { mode, demo, meta, reportOffline } = useBackend()
  const live = mode === "live"
  const limits = meta?.limits ?? DEFAULT_LIMITS
  const activeModel = meta?.models.find((m) => m.id === meta.active_model) ?? null

  const [experiment, setExperiment] = useState<Experiment>(DEFAULT_EXPERIMENT)
  const [policies, setPolicies] = useState<string[]>(DEFAULT_POLICIES)
  const [result, setResult] = useState<SimulationResult | null>(null)
  const [step, setStep] = useState(1)
  const [playing, setPlaying] = useState(false)
  const [speed, setSpeed] = useState<Speed>(1)
  const [inspected, setInspected] = useState("q_learning")
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const [notice, setNotice] = useState<string | null>(null)

  const total = result?.policies[0]?.trace.length ?? 0

  const run = useCallback(
    async (override?: Partial<Experiment>) => {
      const exp = { ...experiment, ...override }
      setLoading(true)
      setError(null)
      setNotice(null)
      try {
        let next: SimulationResult
        if (live) {
          try {
            next = await api.simulate({
              scenario: exp.scenario,
              seed: exp.seed,
              policies,
              intensity: exp.intensity,
              duration: exp.duration,
              initial_instances: exp.initialInstances,
              initial_queue: exp.initialQueue,
            })
          } catch (cause) {
            if (!(cause instanceof NetworkError) || !demo) throw cause
            reportOffline()
            setNotice("The backend became unreachable, so the saved run is shown instead (your settings were not applied).")
            next = savedRun(demo, exp.scenario, policies)
          }
        } else {
          if (!demo) throw new Error("Demo data is still loading.")
          next = savedRun(demo, exp.scenario, policies)
        }
        setResult(next)
        setStep(1)
        setPlaying(true)
      } catch (cause) {
        const message = cause instanceof Error ? cause.message : "Simulation failed."
        setError(cause instanceof ApiError && cause.status === 503 ? `${message} Train a model first.` : message)
      } finally {
        setLoading(false)
      }
    },
    [experiment, live, demo, policies, reportOffline]
  )

  // Run once on arrival so the page is never empty.
  const ranOnce = useRef(false)
  useEffect(() => {
    if (ranOnce.current || !demo) return
    ranOnce.current = true
    void run()
  }, [demo, run])

  // Playback ticker (speed changes restart the interval).
  useEffect(() => {
    if (!playing || total === 0) return
    const id = window.setInterval(() => setStep((s) => Math.min(s + 1, total)), BASE_STEP_MS / speed)
    return () => window.clearInterval(id)
  }, [playing, total, speed])
  useEffect(() => {
    if (playing && total > 0 && step >= total) setPlaying(false)
  }, [playing, step, total])

  const togglePolicy = (name: string) =>
    setPolicies((current) =>
      current.includes(name)
        ? current.length > 1
          ? current.filter((p) => p !== name)
          : current
        : DEFAULT_POLICIES.filter((p) => p === name || current.includes(p))
    )

  const change = (patch: Partial<Experiment>) => setExperiment((current) => ({ ...current, ...patch }))
  const applyPreset = (preset: Preset) => change(preset.values)
  const newSeed = () => change({ seed: FIRST_UNSEEN_SEED + Math.floor(Math.random() * 1_000_000) })

  const focus = result?.policies.find((p) => p.name === inspected) ?? result?.policies[0]
  const focusStep = focus?.trace[Math.min(step, total) - 1]
  const staleModel = live && result?.model && meta && result.model.id !== meta.active_model

  return (
    <div className="space-y-6">
      <PageHeader
        title="Simulator"
        description="An experiment lab for the autoscaler: configure the workload and starting conditions, run it, then step through every decision the agent makes and compare it with traditional autoscaling."
      />

      <ModeStrip live={live} model={result?.model ?? activeModel} />

      <ExperimentPanel
        experiment={experiment}
        onChange={change}
        onPreset={applyPreset}
        onNewSeed={newSeed}
        onRun={() => void run()}
        loading={loading}
        editable={live}
        scenarios={results.evaluation.scenarios}
        limits={limits}
        config={results.config}
        policies={policies}
        onTogglePolicy={togglePolicy}
      />

      {!live && (
        <p className="flex items-start gap-2 rounded-lg bg-muted/60 px-3 py-2 text-xs text-muted-foreground">
          <Info className="mt-0.5 size-3.5 shrink-0" />
          In demo mode only the traffic scenario can change. You are replaying the saved evaluation run (workload seed{" "}
          {results.evaluation.trace_seed.toLocaleString("en-US")}, default conditions).
        </p>
      )}
      {notice && <p className="text-xs text-warning">{notice}</p>}
      {staleModel && (
        <p className="text-xs text-warning">
          The active model changed since this run. Run the experiment again to use the new model.
        </p>
      )}
      {error && (
        <p role="alert" className="rounded-lg border border-destructive/40 bg-destructive/10 px-3 py-2 text-sm text-destructive">
          {error}
        </p>
      )}

      {loading && !result && <Skeleton className="h-72 w-full" />}
      {!result && !loading && !error && (
        <Card>
          <CardContent className="py-10 text-center text-sm text-muted-foreground">
            Choose a preset and press <strong className="text-foreground">Run Experiment</strong> to see the agent in
            action.
          </CardContent>
        </Card>
      )}

      {result && total > 0 && focus && focusStep && (
        <>
          <div className="space-y-1 text-xs text-muted-foreground">
            <div>
              <span className="font-medium text-foreground">{scenarioLabel(result.scenario)}</span> · {result.intensity.toFixed(2)}× traffic ·
              seed {result.seed.toLocaleString("en-US")} · {result.duration} steps · start{" "}
              {result.initial_instances ?? "default"} instances · backlog {Math.round(result.initial_queue)}
            </div>
          </div>

          <PlaybackBar
            step={Math.min(step, total)}
            total={total}
            playing={playing}
            speed={speed}
            onTogglePlay={() => {
              if (step >= total) setStep(1)
              setPlaying((value) => !value)
            }}
            onReset={() => {
              setPlaying(false)
              setStep(1)
            }}
            onRestart={() => {
              setStep(1)
              setPlaying(true)
            }}
            onStepBy={(delta) => {
              setPlaying(false)
              setStep((s) => Math.min(Math.max(s + delta, 1), total))
            }}
            onSeek={(value) => {
              setPlaying(false)
              setStep(value)
            }}
            onSpeed={setSpeed}
          />

          <div className="space-y-3">
            <div className="flex flex-wrap items-center gap-2">
              <span className="text-xs font-medium text-muted-foreground">Inspecting</span>
              {result.policies.map((p) => {
                const style = getPolicy(p.name)
                return (
                  <button
                    key={p.name}
                    type="button"
                    aria-pressed={focus.name === p.name}
                    onClick={() => setInspected(p.name)}
                    className={cn(
                      "flex items-center gap-2 rounded-full border px-3 py-1.5 text-xs font-medium transition-colors",
                      focus.name === p.name
                        ? "border-input bg-secondary text-foreground"
                        : "border-transparent bg-muted/50 text-muted-foreground hover:text-foreground"
                    )}
                  >
                    <span className="size-2.5 rounded-full" style={{ background: style.color }} />
                    {style.short}
                  </button>
                )
              })}
            </div>
            <StepMetrics
              step={focusStep}
              instancesBefore={focusStep.state[3] + results.config.min_instances}
              cumulativeCost={focus.trace.slice(0, Math.min(step, total)).reduce((sum, s) => sum + s.cost, 0)}
              slaMs={result.sla_latency_ms}
            />
          </div>

          <PolicyLegend policies={result.policies.map((p) => p.name)} />
          <SimulationCharts result={result} cursor={Math.min(step, total)} focus={focus.name} />

          <DecisionInspector
            policy={focus.name}
            step={focusStep}
            instancesBefore={focusStep.state[3] + results.config.min_instances}
            config={results.config}
          />

          <div className="grid grid-cols-1 gap-4 xl:grid-cols-[minmax(0,1.4fr)_minmax(0,1fr)]">
            <Card className="gap-3">
              <CardHeader>
                <CardTitle className="text-sm">Episode comparison</CardTitle>
                <CardDescription className="text-xs">
                  Full-episode totals for this exact workload and start. Best value per column is highlighted.
                </CardDescription>
              </CardHeader>
              <CardContent>
                <ComparisonTable
                  rows={result.policies.map((p) => ({ policy: p.name, summary: p.summary }))}
                  metrics={[
                    "total_cost",
                    "avg_latency_ms",
                    "p95_latency_ms",
                    "sla_violation_rate",
                    "total_dropped",
                    "avg_cpu",
                    "scaling_events",
                    "total_reward",
                  ]}
                />
              </CardContent>
            </Card>
            <DecisionLog result={result} cursor={Math.min(step, total)} policy={focus.name} />
          </div>
        </>
      )}
    </div>
  )
}

export default function Simulator() {
  return <ResultsGate>{(results) => <Content results={results} />}</ResultsGate>
}
