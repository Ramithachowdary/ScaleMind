import { useCallback, useEffect, useMemo, useRef, useState } from "react"
import { ArrowDown, ArrowUp, Info, Loader2, Pause, Play, RotateCcw, Shuffle, SkipForward } from "lucide-react"

import { PolicyLegend } from "@/components/charts/chart-kit"
import { SimulationCharts } from "@/components/charts/SimulationCharts"
import { ComparisonTable } from "@/components/common/ComparisonTable"
import { PageHeader } from "@/components/common/PageHeader"
import { ResultsGate } from "@/components/common/ResultsGate"
import { Button } from "@/components/ui/button"
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card"
import { Input } from "@/components/ui/input"
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from "@/components/ui/select"
import { Slider } from "@/components/ui/slider"
import { ApiError, NetworkError, api } from "@/lib/api"
import { ACTION_LABELS, DEFAULT_POLICIES, SCENARIO_INFO, getPolicy, scenarioLabel } from "@/lib/policies"
import { summarizeTrace } from "@/lib/summary"
import type { Results, SimulationResult } from "@/lib/types"
import { cn } from "@/lib/utils"
import { useBackend } from "@/state/backend"

const PLAYBACK_INTERVAL_MS = 35
const FIRST_UNSEEN_SEED = 1_000_000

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
    policies: runs,
  }
}

function DecisionLog({ result, cursor }: { result: SimulationResult; cursor: number }) {
  const run = result.policies.find((p) => p.name === "q_learning") ?? result.policies[0]
  const events = useMemo(
    () => run.trace.slice(0, cursor).filter((step) => step.scaled).slice(-12).reverse(),
    [run, cursor]
  )
  const policy = getPolicy(run.name)
  return (
    <Card className="gap-3">
      <CardHeader>
        <CardTitle className="text-sm">Decision log · {policy.short}</CardTitle>
        <CardDescription className="text-xs">
          Most recent scaling actions up to the current step (state shown is after the action).
        </CardDescription>
      </CardHeader>
      <CardContent>
        {events.length === 0 ? (
          <p className="py-6 text-center text-sm text-muted-foreground">No scaling actions yet.</p>
        ) : (
          <ul className="max-h-72 space-y-1.5 overflow-y-auto pr-1" aria-live="off">
            {events.map((step) => {
              const up = step.action === 2
              return (
                <li
                  key={step.step}
                  className="flex flex-wrap items-center gap-x-3 gap-y-1 rounded-lg border bg-background/40 px-3 py-2 text-xs"
                >
                  <span className="tabular w-14 font-mono text-muted-foreground">t={step.step}</span>
                  <span
                    className={cn(
                      "flex w-24 items-center gap-1 font-medium",
                      up ? "text-primary" : "text-sky-400"
                    )}
                  >
                    {up ? <ArrowUp className="size-3.5" /> : <ArrowDown className="size-3.5" />}
                    {ACTION_LABELS[step.action]}
                  </span>
                  <span className="tabular text-foreground">{step.instances} instances</span>
                  <span className="tabular text-muted-foreground">
                    CPU {Math.round(step.cpu * 100)}% · queue {Math.round(step.queue)} ·{" "}
                    {Math.round(step.latency_ms)} ms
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
  const { mode, demo, reportOffline } = useBackend()
  const [scenario, setScenario] = useState("spike")
  const [seed, setSeed] = useState(FIRST_UNSEEN_SEED)
  const [policies, setPolicies] = useState<string[]>(DEFAULT_POLICIES)
  const [result, setResult] = useState<SimulationResult | null>(null)
  const [cursor, setCursor] = useState(0)
  const [playing, setPlaying] = useState(false)
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const [notice, setNotice] = useState<string | null>(null)

  const total = result?.policies[0]?.trace.length ?? 0
  const live = mode === "live"

  const run = useCallback(
    async (overrides?: { seed?: number }) => {
      setLoading(true)
      setError(null)
      setNotice(null)
      const runSeed = overrides?.seed ?? seed
      try {
        let next: SimulationResult
        if (live) {
          try {
            next = await api.simulate({ scenario, seed: runSeed, policies })
          } catch (cause) {
            if (!(cause instanceof NetworkError) || !demo) throw cause
            reportOffline()
            setNotice("The backend became unreachable, so a saved run is shown instead.")
            next = savedRun(demo, scenario, policies)
          }
        } else {
          if (!demo) throw new Error("Demo data is still loading.")
          next = savedRun(demo, scenario, policies)
        }
        setResult(next)
        setCursor(0)
        setPlaying(true)
      } catch (cause) {
        setError(
          cause instanceof ApiError || cause instanceof Error ? cause.message : "Simulation failed."
        )
      } finally {
        setLoading(false)
      }
    },
    [live, demo, scenario, seed, policies, reportOffline]
  )

  // Run once on arrival so the page is never empty (the default scenario is a spike).
  const ranOnce = useRef(false)
  useEffect(() => {
    if (ranOnce.current || !demo) return
    ranOnce.current = true
    void run()
  }, [demo, run])

  // Playback ticker.
  useEffect(() => {
    if (!playing || total === 0) return
    const id = window.setInterval(() => setCursor((c) => Math.min(c + 1, total)), PLAYBACK_INTERVAL_MS)
    return () => window.clearInterval(id)
  }, [playing, total])
  useEffect(() => {
    if (playing && total > 0 && cursor >= total) setPlaying(false)
  }, [playing, cursor, total])

  const togglePolicy = (name: string) =>
    setPolicies((current) =>
      current.includes(name)
        ? current.length > 1
          ? current.filter((p) => p !== name)
          : current
        : DEFAULT_POLICIES.filter((p) => p === name || current.includes(p))
    )

  const newWorkload = () => {
    const next = FIRST_UNSEEN_SEED + Math.floor(Math.random() * 1_000_000)
    setSeed(next)
    void run({ seed: next })
  }

  return (
    <div className="space-y-6">
      <PageHeader
        title="Simulator"
        description="Replay a workload through each controller side by side. Watch capacity follow traffic, latency against the SLA, and the cost each choice incurs."
      />

      <Card className="gap-4">
        <CardContent className="space-y-5">
          <div className="grid grid-cols-1 gap-4 md:grid-cols-[minmax(0,240px)_minmax(0,1fr)_auto] md:items-end">
            <div className="space-y-1.5">
              <label htmlFor="scenario" className="text-xs font-medium text-muted-foreground">
                Traffic scenario
              </label>
              <Select value={scenario} onValueChange={setScenario}>
                <SelectTrigger id="scenario" className="w-full">
                  <SelectValue />
                </SelectTrigger>
                <SelectContent>
                  {results.evaluation.scenarios.map((id) => (
                    <SelectItem key={id} value={id}>
                      {scenarioLabel(id)}
                    </SelectItem>
                  ))}
                </SelectContent>
              </Select>
              <p className="text-xs text-muted-foreground">{SCENARIO_INFO[scenario]?.description}</p>
            </div>

            <div className="space-y-1.5">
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
                      onClick={() => togglePolicy(name)}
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

            <div className="flex flex-wrap items-end gap-2">
              {live && (
                <div className="space-y-1.5">
                  <label htmlFor="seed" className="text-xs font-medium text-muted-foreground">
                    Workload seed
                  </label>
                  <Input
                    id="seed"
                    type="number"
                    min={0}
                    value={seed}
                    onChange={(event) => setSeed(Math.max(0, Math.floor(Number(event.target.value) || 0)))}
                    className="w-32"
                  />
                </div>
              )}
              {live && (
                <Button variant="outline" onClick={newWorkload} disabled={loading}>
                  <Shuffle /> New workload
                </Button>
              )}
              <Button onClick={() => void run()} disabled={loading}>
                {loading ? <Loader2 className="animate-spin" /> : <Play />}
                {live ? "Run simulation" : "Replay saved run"}
              </Button>
            </div>
          </div>

          {!live && (
            <p className="flex items-start gap-2 rounded-lg bg-muted/60 px-3 py-2 text-xs text-muted-foreground">
              <Info className="mt-0.5 size-3.5 shrink-0" />
              Demo mode replays the saved evaluation run for each scenario (workload seed{" "}
              {results.evaluation.trace_seed.toLocaleString("en-US")}). Switch to Live, once the backend is up, to
              generate fresh workloads.
            </p>
          )}
          {notice && <p className="text-xs text-warning">{notice}</p>}
          {error && (
            <p role="alert" className="text-sm text-destructive">
              {error}
            </p>
          )}
        </CardContent>
      </Card>

      {result && total > 0 && (
        <>
          <div className="flex flex-wrap items-center gap-4 rounded-xl border bg-card px-4 py-3">
            <div className="flex items-center gap-2">
              <Button
                size="icon"
                variant="secondary"
                aria-label={playing ? "Pause" : "Play"}
                onClick={() => {
                  if (cursor >= total) setCursor(0)
                  setPlaying((value) => !value)
                }}
              >
                {playing ? <Pause /> : <Play />}
              </Button>
              <Button
                size="icon"
                variant="ghost"
                aria-label="Restart"
                onClick={() => {
                  setCursor(0)
                  setPlaying(true)
                }}
              >
                <RotateCcw />
              </Button>
              <Button
                size="icon"
                variant="ghost"
                aria-label="Skip to end"
                onClick={() => {
                  setPlaying(false)
                  setCursor(total)
                }}
              >
                <SkipForward />
              </Button>
            </div>
            <Slider
              aria-label="Playback position"
              className="min-w-40 flex-1"
              min={0}
              max={total}
              step={1}
              value={[cursor]}
              onValueChange={([value]) => {
                setPlaying(false)
                setCursor(value)
              }}
            />
            <div className="tabular w-28 text-right text-xs text-muted-foreground">
              Step {cursor} / {total}
            </div>
            <div className="w-full text-xs text-muted-foreground sm:w-auto">
              {scenarioLabel(result.scenario)} · seed {result.seed.toLocaleString("en-US")}
            </div>
          </div>

          <PolicyLegend policies={result.policies.map((p) => p.name)} />
          <SimulationCharts result={result} cursor={cursor} />

          <div className="grid grid-cols-1 gap-4 xl:grid-cols-[minmax(0,1.4fr)_minmax(0,1fr)]">
            <Card className="gap-3">
              <CardHeader>
                <CardTitle className="text-sm">Episode summary</CardTitle>
                <CardDescription className="text-xs">
                  Full-episode totals for this workload. Best value per column is highlighted.
                </CardDescription>
              </CardHeader>
              <CardContent>
                <ComparisonTable rows={result.policies.map((p) => ({ policy: p.name, summary: p.summary }))} />
              </CardContent>
            </Card>
            <DecisionLog result={result} cursor={cursor} />
          </div>
        </>
      )}
    </div>
  )
}

export default function Simulator() {
  return <ResultsGate>{(results) => <Content results={results} />}</ResultsGate>
}
