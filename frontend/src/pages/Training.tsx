import { useState } from "react"
import { Brain, CheckCircle2, Loader2, Timer } from "lucide-react"
import { Link } from "react-router-dom"

import { TrainingCharts } from "@/components/charts/TrainingCharts"
import { ComparisonTable } from "@/components/common/ComparisonTable"
import { PageHeader } from "@/components/common/PageHeader"
import { ResultsGate } from "@/components/common/ResultsGate"
import { Badge } from "@/components/ui/badge"
import { Button } from "@/components/ui/button"
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card"
import { Input } from "@/components/ui/input"
import { Slider } from "@/components/ui/slider"
import { Tabs, TabsContent, TabsList, TabsTrigger } from "@/components/ui/tabs"
import { ApiError, NetworkError, api } from "@/lib/api"
import { formatNumber } from "@/lib/format"
import type { AgentConfig, ModelSummary, Results, SimConfig, TrainingResult } from "@/lib/types"
import { useBackend } from "@/state/backend"

const DEFAULT_LIVE_EPISODES = 500

function stateCount(config: SimConfig): number {
  return (
    (config.cpu_bins.length + 1) *
    (config.demand_bins.length + 1) *
    (config.queue_bins.length + 1) *
    (config.max_instances - config.min_instances + 1)
  )
}

/** Episodes until epsilon decays from its start value to its floor. */
function episodesToFloor(agent: AgentConfig): number {
  return Math.ceil(Math.log(agent.epsilon_min / agent.epsilon_start) / Math.log(agent.epsilon_decay))
}

/** Activates a model for the simulator and refreshes the model list. */
function useActivateModel() {
  const { refreshMeta, reportOffline } = useBackend()
  const [pending, setPending] = useState<string | null>(null)
  const [error, setError] = useState<string | null>(null)
  const activate = async (id: ModelSummary["id"]) => {
    setPending(id)
    setError(null)
    try {
      await api.activateModel(id)
      await refreshMeta()
    } catch (cause) {
      if (cause instanceof NetworkError) reportOffline()
      setError(cause instanceof Error ? cause.message : "Could not change the active model.")
    } finally {
      setPending(null)
    }
  }
  return { activate, pending, error }
}

function ModelCard() {
  const { meta } = useBackend()
  const { activate, pending, error } = useActivateModel()
  if (!meta || meta.models.length === 0) return null
  return (
    <Card className="gap-3">
      <CardHeader>
        <CardTitle className="text-sm">Models available to the Simulator</CardTitle>
        <CardDescription className="text-xs">
          The Simulator's Q-learning controller uses the active model. The bundled model is never overwritten; a
          newly trained model is saved separately and survives backend restarts.
        </CardDescription>
      </CardHeader>
      <CardContent className="space-y-2">
        {meta.models.map((model) => {
          const active = meta.active_model === model.id
          return (
            <div
              key={model.id}
              className="flex flex-wrap items-center justify-between gap-3 rounded-lg border bg-background/40 px-3 py-2.5"
            >
              <div className="space-y-0.5">
                <div className="flex items-center gap-2 text-sm font-medium">
                  {model.label}
                  {active && <Badge className="bg-primary/15 text-primary">Active</Badge>}
                </div>
                <div className="text-xs text-muted-foreground">
                  {model.trained_episodes?.toLocaleString("en-US") ?? "?"} episodes · seed {model.seed ?? "?"}
                  {model.created_at ? ` · saved ${new Date(model.created_at).toLocaleString()}` : ""}
                </div>
              </div>
              <div className="flex items-center gap-2">
                {!active && (
                  <Button size="sm" variant="secondary" disabled={pending !== null} onClick={() => void activate(model.id)}>
                    {pending === model.id && <Loader2 className="animate-spin" />}
                    Use in Simulator
                  </Button>
                )}
                {active && (
                  <Button size="sm" variant="outline" asChild>
                    <Link to="/simulator">Open Simulator</Link>
                  </Button>
                )}
              </div>
            </div>
          )
        })}
        {error && (
          <p role="alert" className="text-xs text-destructive">
            {error}
          </p>
        )}
      </CardContent>
    </Card>
  )
}

function Stat({ label, value, hint }: { label: string; value: string; hint: string }) {
  return (
    <Card className="gap-1 px-5">
      <div className="text-xs font-medium text-muted-foreground">{label}</div>
      <div className="tabular text-2xl font-semibold tracking-tight">{value}</div>
      <div className="text-xs text-muted-foreground">{hint}</div>
    </Card>
  )
}

function Hyperparameters({ agent, episodes }: { agent: AgentConfig; episodes: number }) {
  const rows: [string, string, string][] = [
    ["Learning rate α", String(agent.alpha), "How far each update moves a Q-value toward its new target."],
    ["Discount factor γ", String(agent.gamma), "How much future reward matters compared with immediate reward."],
    ["Exploration ε (start)", String(agent.epsilon_start), "Initially every action is random."],
    ["Exploration ε (floor)", String(agent.epsilon_min), "Exploration never drops below this value during training."],
    ["ε decay per episode", String(agent.epsilon_decay), "Multiplied into ε after every episode."],
    ["Training episodes", formatNumber(episodes), "Each episode draws a random scenario, traffic scale (0.5–1.5×) and sometimes a starting backlog."],
  ]
  return (
    <Card className="gap-3">
      <CardHeader>
        <CardTitle className="text-sm">Hyperparameters</CardTitle>
        <CardDescription className="text-xs">Starting values for the saved model; not exhaustively tuned.</CardDescription>
      </CardHeader>
      <CardContent>
        <dl className="divide-y">
          {rows.map(([name, value, text]) => (
            <div key={name} className="grid grid-cols-[1fr_auto] gap-x-4 gap-y-0.5 py-2.5 sm:grid-cols-[200px_90px_1fr]">
              <dt className="text-sm font-medium">{name}</dt>
              <dd className="tabular text-right font-mono text-sm text-primary sm:text-left">{value}</dd>
              <dd className="col-span-2 text-xs text-muted-foreground sm:col-span-1">{text}</dd>
            </div>
          ))}
        </dl>
      </CardContent>
    </Card>
  )
}

function LiveTraining({ results }: { results: Results }) {
  const { mode, meta, reportOffline, refreshMeta } = useBackend()
  const max = meta?.max_training_episodes ?? 1500
  const [episodes, setEpisodes] = useState(DEFAULT_LIVE_EPISODES)
  const [seed, setSeed] = useState(7)
  const [running, setRunning] = useState(false)
  const [outcome, setOutcome] = useState<TrainingResult | null>(null)
  const [error, setError] = useState<string | null>(null)
  const live = mode === "live"
  const limit = Math.min(max, 1500)
  const chosen = Math.min(episodes, limit)

  const start = async () => {
    setRunning(true)
    setError(null)
    try {
      setOutcome(await api.train({ episodes: chosen, seed, eval_seeds: 5 }))
      await refreshMeta().catch(() => undefined)
    } catch (cause) {
      if (cause instanceof NetworkError) {
        reportOffline()
        setError("The backend became unreachable. Live training is paused until it responds.")
      } else if (cause instanceof ApiError) {
        setError(cause.message)
      } else {
        setError("Training failed.")
      }
    } finally {
      setRunning(false)
    }
  }

  const threshold = outcome?.overall.find((row) => row.policy === "threshold")
  const savedThreshold = results.evaluation.overall.find((row) => row.policy === "threshold")

  return (
    <div className="space-y-4">
      <Card className="gap-4">
        <CardHeader>
          <CardTitle className="flex items-center gap-2 text-sm">
            <Brain className="size-4 text-primary" /> Train a new agent on the server
          </CardTitle>
          <CardDescription className="text-xs">
            Starts from an empty Q-table and learns from scratch, then benchmarks against the baselines. Your saved
            model is never overwritten.
          </CardDescription>
        </CardHeader>
        <CardContent className="space-y-4">
          <div className="grid gap-5 md:grid-cols-[1fr_140px_auto] md:items-end">
            <div className="space-y-2">
              <div className="flex items-center justify-between text-xs">
                <span className="font-medium text-muted-foreground">Training episodes</span>
                <span className="tabular font-mono text-foreground">{chosen}</span>
              </div>
              <Slider
                aria-label="Training episodes"
                min={100}
                max={limit}
                step={50}
                value={[chosen]}
                disabled={!live || running}
                onValueChange={([value]) => setEpisodes(value)}
              />
            </div>
            <div className="space-y-1.5">
              <label htmlFor="train-seed" className="text-xs font-medium text-muted-foreground">
                Random seed
              </label>
              <Input
                id="train-seed"
                type="number"
                min={0}
                value={seed}
                disabled={!live || running}
                onChange={(event) => setSeed(Math.max(0, Math.floor(Number(event.target.value) || 0)))}
              />
            </div>
            <Button onClick={() => void start()} disabled={!live || running}>
              {running ? <Loader2 className="animate-spin" /> : <Brain />}
              {running ? "Training…" : "Train live"}
            </Button>
          </div>

          {!live && (
            <p className="rounded-lg bg-muted/60 px-3 py-2 text-xs text-muted-foreground">
              Live training needs the backend. It unlocks automatically when the server is reachable; until then you
              can explore the saved training run in the other tab.
            </p>
          )}
          {running && (
            <p className="flex items-center gap-2 text-xs text-muted-foreground">
              <Timer className="size-3.5" /> Training {chosen} episodes. This usually takes a few seconds, longer
              on a busy free-tier server.
            </p>
          )}
          {error && (
            <p role="alert" className="text-sm text-destructive">
              {error}
            </p>
          )}
        </CardContent>
      </Card>

      {outcome && (
        <>
          <div className="grid gap-4 sm:grid-cols-3">
            <Stat label="Episodes trained" value={formatNumber(outcome.episodes)} hint={`seed ${outcome.seed}`} />
            <Stat label="Training time" value={`${outcome.duration_s.toFixed(1)} s`} hint="on the server" />
            <Stat
              label="Benchmark"
              value={`${outcome.eval_seeds} × 6`}
              hint="unseen workloads per scenario × scenarios"
            />
          </div>
          <Card className="gap-2 border-primary/40 bg-primary/5">
            <CardHeader>
              <CardTitle className="flex items-center gap-2 text-sm">
                <CheckCircle2 className="size-4 text-primary" /> Saved as the latest trained model
              </CardTitle>
              <CardDescription className="text-xs">
                Stored separately from the bundled model, so it also survives a backend restart. Activate it in the
                list above to run custom workloads with it in the Simulator.
              </CardDescription>
            </CardHeader>
          </Card>
          <TrainingCharts curve={outcome.curve} threshold={threshold ?? savedThreshold} />
          <Card className="gap-3">
            <CardHeader>
              <CardTitle className="text-sm">How this fresh agent compares</CardTitle>
              <CardDescription className="text-xs">
                Mean per episode over all scenarios. With fewer episodes than the saved model it may be worse; that is
                expected.
              </CardDescription>
            </CardHeader>
            <CardContent>
              <ComparisonTable rows={outcome.overall.map((row) => ({ policy: row.policy, summary: row }))} />
            </CardContent>
          </Card>
        </>
      )}
    </div>
  )
}

function Content({ results }: { results: Results }) {
  const { mode } = useBackend()
  const { training, config, evaluation } = results
  const last = training.curve[training.curve.length - 1]
  const threshold = evaluation.overall.find((row) => row.policy === "threshold")
  const states = stateCount(config)
  const [tab, setTab] = useState("saved")

  return (
    <div className="space-y-6">
      <PageHeader
        title="Training"
        description="See how the agent improves with experience: starting from random decisions, it updates its Q-table after every step and gradually trusts what it has learned."
      />

      {mode === "live" && <ModelCard />}

      <Tabs value={tab} onValueChange={setTab}>
        <TabsList>
          <TabsTrigger value="saved">Bundled model</TabsTrigger>
          <TabsTrigger value="live">Live training</TabsTrigger>
        </TabsList>

        <TabsContent value="saved" className="space-y-4">
          <div className="grid gap-4 sm:grid-cols-2 xl:grid-cols-4">
            <Stat label="Episodes trained" value={formatNumber(training.episodes)} hint={`seed ${training.seed}`} />
            <Stat
              label="Q-table size"
              value={`${formatNumber(states)} × 3`}
              hint="discretised states × actions"
            />
            <Stat
              label="Final exploration ε"
              value={last ? last.epsilon.toFixed(2) : "–"}
              hint={`floor reached after ~${episodesToFloor(training.agent)} episodes`}
            />
            <Stat
              label="Final training reward"
              value={last ? formatNumber(last.total_reward, 0) : "–"}
              hint="rolling mean, while still exploring"
            />
          </div>
          <TrainingCharts curve={training.curve} threshold={threshold} />
          <p className="text-xs text-muted-foreground">
            Curves are rolling means over training episodes (with exploration noise). The dashed threshold line is that
            baseline's average on separate evaluation workloads, so it is a guide rather than an exact like-for-like
            comparison.
          </p>
          <Hyperparameters agent={training.agent} episodes={training.episodes} />
        </TabsContent>

        <TabsContent value="live">
          <LiveTraining results={results} />
        </TabsContent>
      </Tabs>
    </div>
  )
}

export default function Training() {
  return <ResultsGate>{(results) => <Content results={results} />}</ResultsGate>
}
