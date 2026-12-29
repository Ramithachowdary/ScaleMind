import { ArrowRight, CircleAlert, Cpu, DollarSign, Eye, Gauge, ShieldAlert, Sparkles, Zap } from "lucide-react"
import { Link } from "react-router-dom"

import { TradeoffScatter } from "@/components/charts/BenchmarkCharts"
import { ComparisonTable } from "@/components/common/ComparisonTable"
import { KpiCard, type Tone } from "@/components/common/KpiCard"
import { ResultsGate } from "@/components/common/ResultsGate"
import { Badge } from "@/components/ui/badge"
import { Button } from "@/components/ui/button"
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card"
import { formatNumber, formatSigned, percentChange } from "@/lib/format"
import type { OverallRow, Results } from "@/lib/types"

const LOOP = [
  { icon: Eye, title: "Observe", text: "CPU, traffic level, queue length and instance count" },
  { icon: Sparkles, title: "Decide", text: "Pick the action with the best learned Q-value (ε-greedy while training)" },
  { icon: Zap, title: "Act", text: "Scale up, scale down or maintain, within 1–8 instances" },
  { icon: Gauge, title: "Reward", text: "Penalise latency, dropped requests, cost and needless scaling" },
]

function toneFor(delta: number, better: "lower" | "higher"): Tone {
  if (delta === 0) return "neutral"
  return (better === "lower" ? delta < 0 : delta > 0) ? "good" : "bad"
}

function Kpis({ overall }: { overall: OverallRow[] }) {
  const agent = overall.find((row) => row.policy === "q_learning")
  const threshold = overall.find((row) => row.policy === "threshold")
  const peak = overall.find((row) => row.policy === "fixed_8")
  if (!agent || !threshold) return null

  const costVsThreshold = percentChange(agent.total_cost, threshold.total_cost)
  const droppedVsThreshold = percentChange(agent.total_dropped, threshold.total_dropped)
  const latencyVsThreshold = percentChange(agent.avg_latency_ms, threshold.avg_latency_ms)
  const slaGap = agent.sla_violation_rate - threshold.sla_violation_rate
  const costVsPeak = peak ? percentChange(agent.total_cost, peak.total_cost) : null

  return (
    <div className="grid gap-4 sm:grid-cols-2 xl:grid-cols-4">
      <KpiCard
        label="Cost vs threshold autoscaler"
        value={formatSigned(costVsThreshold)}
        tone={toneFor(costVsThreshold, "lower")}
        icon={DollarSign}
        detail={`${formatNumber(agent.total_cost)} vs ${formatNumber(threshold.total_cost)} instance-steps${
          costVsPeak !== null ? ` · ${formatSigned(costVsPeak)} vs peak-sized fixed` : ""
        }`}
      />
      <KpiCard
        label="Dropped requests vs threshold"
        value={formatSigned(droppedVsThreshold)}
        tone={toneFor(droppedVsThreshold, "lower")}
        icon={ShieldAlert}
        detail={`${formatNumber(agent.total_dropped)} vs ${formatNumber(threshold.total_dropped)} per episode`}
      />
      <KpiCard
        label="Avg latency vs threshold"
        value={formatSigned(latencyVsThreshold)}
        tone={toneFor(latencyVsThreshold, "lower")}
        icon={Gauge}
        detail={`${formatNumber(agent.avg_latency_ms)} ms vs ${formatNumber(threshold.avg_latency_ms)} ms`}
      />
      <KpiCard
        label="SLA violation gap vs threshold"
        value={formatSigned(slaGap, 1, " pts")}
        tone={toneFor(slaGap, "lower")}
        icon={Cpu}
        detail={`${formatNumber(agent.sla_violation_rate, 1)}% vs ${formatNumber(threshold.sla_violation_rate, 1)}% of steps`}
      />
    </div>
  )
}

function Content({ results }: { results: Results }) {
  const { overall, seeds_per_scenario, scenarios } = results.evaluation
  const agent = overall.find((row) => row.policy === "q_learning")
  const threshold = overall.find((row) => row.policy === "threshold")
  const churn =
    agent && threshold ? `${formatNumber(agent.scaling_events)} vs ${formatNumber(threshold.scaling_events)}` : null

  return (
    <div className="space-y-6">
      <Card className="relative overflow-hidden px-0">
        <div className="pointer-events-none absolute -top-24 -right-24 size-72 rounded-full bg-primary/10 blur-3xl" />
        <CardContent className="grid grid-cols-1 gap-8 lg:grid-cols-[minmax(0,1.15fr)_minmax(0,1fr)]">
          <div className="space-y-5">
            <Badge>19AI505 · Reinforcement Learning PBL</Badge>
            <h1 className="text-3xl font-semibold tracking-tight sm:text-4xl">
              An autoscaler that <span className="text-primary">learns</span> when to add or release servers.
            </h1>
            <p className="max-w-xl text-[15px] leading-relaxed text-muted-foreground">
              ScaleMind trains a tabular Q-learning agent in a simulated cloud environment. It balances latency,
              dropped requests and cost under changing traffic, then is benchmarked against fixed provisioning and a
              CPU-threshold autoscaler on {seeds_per_scenario} unseen workloads in each of {scenarios.length} traffic
              scenarios.
            </p>
            <div className="flex flex-wrap gap-3">
              <Button asChild>
                <Link to="/simulator">
                  Open the simulator <ArrowRight />
                </Link>
              </Button>
              <Button asChild variant="outline">
                <Link to="/method">How it works</Link>
              </Button>
            </div>
          </div>

          <ol className="grid gap-3 sm:grid-cols-2">
            {LOOP.map(({ icon: Icon, title, text }, index) => (
              <li key={title} className="rounded-xl border bg-background/50 p-4">
                <div className="mb-2 flex items-center gap-2 text-sm font-medium">
                  <span className="flex size-6 items-center justify-center rounded-md bg-primary/15 text-primary">
                    <Icon className="size-3.5" />
                  </span>
                  {index + 1}. {title}
                </div>
                <p className="text-xs leading-relaxed text-muted-foreground">{text}</p>
              </li>
            ))}
          </ol>
        </CardContent>
      </Card>

      <Kpis overall={overall} />

      <div className="grid grid-cols-1 gap-4 xl:grid-cols-[minmax(0,1.1fr)_minmax(0,1fr)]">
        <TradeoffScatter overall={overall} />
        <Card className="gap-3">
          <CardHeader>
            <CardTitle className="text-sm">Results at a glance</CardTitle>
            <CardDescription className="text-xs">
              Mean per episode over all scenarios and seeds. Best value in each column is highlighted.
            </CardDescription>
          </CardHeader>
          <CardContent>
            <ComparisonTable
              rows={overall.map((row) => ({ policy: row.policy, summary: row }))}
              metrics={["sla_violation_rate", "avg_latency_ms", "total_cost", "total_dropped", "scaling_events"]}
            />
          </CardContent>
        </Card>
      </div>

      <Card className="border-warning/30 bg-warning/5">
        <CardContent className="flex gap-3 text-sm">
          <CircleAlert className="mt-0.5 size-4 shrink-0 text-warning" />
          <div className="space-y-1.5 text-muted-foreground">
            <p className="font-medium text-foreground">Read these results honestly</p>
            <p>
              Compared with the rule-based baseline the agent reaches a similar cost with fewer dropped requests and
              lower average latency, but it is not better on every metric: it changes the instance count far more often
              {churn ? ` (${churn} scaling events per episode)` : ""}, and the SLA-violation rate is comparable rather
              than clearly better. Part of its advantage comes from richer inputs (queue length and traffic level)
              than the CPU-only threshold rule sees. A peak-sized fixed fleet is the most reliable, at a much higher
              cost.
            </p>
            <p>
              All numbers come from a simulator with stated assumptions (no instance start-up delay, synthetic
              traffic). See the <Link className="text-primary underline underline-offset-4" to="/method">Method</Link>{" "}
              page for details and limitations.
            </p>
          </div>
        </CardContent>
      </Card>
    </div>
  )
}

export default function Overview() {
  return <ResultsGate>{(results) => <Content results={results} />}</ResultsGate>
}
