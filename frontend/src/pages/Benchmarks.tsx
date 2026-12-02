import { useState } from "react"

import { BenchmarkBarChart } from "@/components/charts/BenchmarkCharts"
import { ComparisonTable } from "@/components/common/ComparisonTable"
import { PageHeader } from "@/components/common/PageHeader"
import { ResultsGate } from "@/components/common/ResultsGate"
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card"
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from "@/components/ui/select"
import { formatMetric, METRIC_BY_KEY, METRICS } from "@/lib/format"
import { getPolicy, scenarioLabel } from "@/lib/policies"
import type { MetricKey, Results } from "@/lib/types"

function Content({ results }: { results: Results }) {
  const { evaluation } = results
  const [metric, setMetric] = useState<MetricKey>("total_cost")
  const [detail, setDetail] = useState("overall")

  const detailRows =
    detail === "overall"
      ? evaluation.overall.map((row) => ({ policy: row.policy, summary: row }))
      : evaluation.by_scenario
          .filter((row) => row.scenario === detail)
          .map((row) => ({ policy: row.policy, summary: row }))

  return (
    <div className="space-y-6">
      <PageHeader
        title="Benchmarks"
        description={`Every controller was evaluated on ${evaluation.seeds_per_scenario} workloads per scenario that the agent never saw during training. Values are means per episode.`}
        actions={
          <div className="space-y-1.5">
            <label htmlFor="metric" className="text-xs font-medium text-muted-foreground">
              Metric
            </label>
            <Select value={metric} onValueChange={(value) => setMetric(value as MetricKey)}>
              <SelectTrigger id="metric" className="w-52">
                <SelectValue />
              </SelectTrigger>
              <SelectContent>
                {METRICS.map((info) => (
                  <SelectItem key={info.key} value={info.key}>
                    {info.label}
                  </SelectItem>
                ))}
              </SelectContent>
            </Select>
          </div>
        }
      />

      <BenchmarkBarChart
        metric={metric}
        scenarios={evaluation.scenarios}
        byScenario={evaluation.by_scenario}
        overall={evaluation.overall}
        policies={evaluation.policies}
      />

      <Card className="gap-3">
        <CardHeader className="flex-row flex-wrap items-end justify-between gap-3">
          <div className="space-y-1">
            <CardTitle className="text-sm">All metrics</CardTitle>
            <CardDescription className="text-xs">
              Best value per column is highlighted (not applicable to average CPU).
            </CardDescription>
          </div>
          <Select value={detail} onValueChange={setDetail}>
            <SelectTrigger aria-label="Scenario" className="w-52">
              <SelectValue />
            </SelectTrigger>
            <SelectContent>
              <SelectItem value="overall">Overall (all scenarios)</SelectItem>
              {evaluation.scenarios.map((id) => (
                <SelectItem key={id} value={id}>
                  {scenarioLabel(id)}
                </SelectItem>
              ))}
            </SelectContent>
          </Select>
        </CardHeader>
        <CardContent>
          <ComparisonTable
            rows={detailRows}
            metrics={[
              "total_reward",
              "sla_violation_rate",
              "avg_latency_ms",
              "p95_latency_ms",
              "total_cost",
              "total_dropped",
              "scaling_events",
              "avg_cpu",
            ]}
          />
        </CardContent>
      </Card>

      <Card className="gap-2">
        <CardHeader>
          <CardTitle className="text-sm">Reading the chart: {METRIC_BY_KEY[metric].label}</CardTitle>
          <CardDescription className="text-xs">{METRIC_BY_KEY[metric].hint}</CardDescription>
        </CardHeader>
        <CardContent className="text-sm text-muted-foreground">
          Overall,{" "}
          {evaluation.overall
            .map((row) => `${getPolicy(row.policy).short}: ${formatMetric(METRIC_BY_KEY[metric], row[metric])}`)
            .join(" · ")}
          .
        </CardContent>
      </Card>
    </div>
  )
}

export default function Benchmarks() {
  return <ResultsGate>{(results) => <Content results={results} />}</ResultsGate>
}
