import {
  Bar,
  BarChart,
  CartesianGrid,
  LabelList,
  ResponsiveContainer,
  Scatter,
  ScatterChart,
  Tooltip,
  XAxis,
  YAxis,
  ZAxis,
} from "recharts"

import { formatMetric, METRIC_BY_KEY } from "@/lib/format"
import { getPolicy, scenarioLabel } from "@/lib/policies"
import type { MetricKey, OverallRow, ScenarioRow } from "@/lib/types"

import {
  AXIS_LINE,
  AXIS_TICK,
  CURSOR_STYLE,
  ChartCard,
  ChartTooltip,
  GRID_STROKE,
} from "./chart-kit"

export function BenchmarkBarChart({
  metric,
  scenarios,
  byScenario,
  overall,
  policies,
}: {
  metric: MetricKey
  scenarios: string[]
  byScenario: ScenarioRow[]
  overall: OverallRow[]
  policies: string[]
}) {
  const info = METRIC_BY_KEY[metric]
  const data = [
    ...scenarios.map((scenario) => {
      const row: Record<string, number | string> = { group: scenarioLabel(scenario) }
      for (const entry of byScenario.filter((r) => r.scenario === scenario)) {
        row[entry.policy] = entry[metric]
      }
      return row
    }),
    (() => {
      const row: Record<string, number | string> = { group: "Overall" }
      for (const entry of overall) row[entry.policy] = entry[metric]
      return row
    })(),
  ]

  return (
    <ChartCard
      title={`${info.label} by scenario`}
      subtitle={`${info.hint} ${
        info.better === "lower" ? "Lower is better." : info.better === "higher" ? "Higher is better." : ""
      }`}
      height={340}
    >
      <ResponsiveContainer width="100%" height="100%">
        <BarChart data={data} margin={{ top: 8, right: 12, bottom: 0, left: 0 }} barCategoryGap="18%">
          <CartesianGrid stroke={GRID_STROKE} vertical={false} />
          <XAxis dataKey="group" tick={AXIS_TICK} axisLine={AXIS_LINE} tickLine={false} tickMargin={8} />
          <YAxis tick={AXIS_TICK} axisLine={false} tickLine={false} width={56} />
          <Tooltip
            cursor={{ fill: "rgb(255 255 255 / 0.04)" }}
            isAnimationActive={false}
            content={<ChartTooltip formatValue={(value) => formatMetric(info, value)} />}
          />
          {policies.map((id) => (
            <Bar
              key={id}
              dataKey={id}
              name={getPolicy(id).short}
              fill={getPolicy(id).color}
              radius={[3, 3, 0, 0]}
              isAnimationActive={false}
            />
          ))}
        </BarChart>
      </ResponsiveContainer>
    </ChartCard>
  )
}

/** Cost (x) vs SLA violations (y): bottom-left is the ideal corner. */
export function TradeoffScatter({ overall }: { overall: OverallRow[] }) {
  return (
    <ChartCard
      title="Cost vs reliability trade-off"
      subtitle="Each dot is a controller (mean over all scenarios). The ideal is the bottom-left corner: cheap and reliable."
      height={320}
    >
      <ResponsiveContainer width="100%" height="100%">
        <ScatterChart margin={{ top: 16, right: 28, bottom: 16, left: 0 }}>
          <CartesianGrid stroke={GRID_STROKE} />
          <XAxis
            type="number"
            dataKey="cost"
            name="Cost"
            domain={["dataMin - 150", "dataMax + 150"]}
            tick={AXIS_TICK}
            axisLine={AXIS_LINE}
            tickLine={false}
            tickFormatter={(value: number) => Math.round(value).toString()}
            label={{ value: "Resource cost →", position: "insideBottom", offset: -8, fill: "#8b9bb8", fontSize: 11 }}
          />
          <YAxis
            type="number"
            dataKey="sla"
            name="SLA violations"
            domain={[0, "dataMax + 6"]}
            tick={AXIS_TICK}
            axisLine={false}
            tickLine={false}
            width={48}
            tickFormatter={(value: number) => `${Math.round(value)}%`}
          />
          <ZAxis range={[170, 170]} />
          <Tooltip
            cursor={CURSOR_STYLE}
            isAnimationActive={false}
            content={
              <ChartTooltip
                formatValue={(value, name) =>
                  name === "Cost" ? Math.round(value).toLocaleString("en-US") : `${value.toFixed(1)}%`
                }
              />
            }
          />
          {overall.map((row) => {
            const policy = getPolicy(row.policy)
            return (
              <Scatter
                key={row.policy}
                name={policy.short}
                data={[{ cost: row.total_cost, sla: row.sla_violation_rate, label: policy.short }]}
                fill={policy.color}
                isAnimationActive={false}
              >
                <LabelList dataKey="label" position="top" fill="#cbd5e1" fontSize={11} offset={10} />
              </Scatter>
            )
          })}
        </ScatterChart>
      </ResponsiveContainer>
    </ChartCard>
  )
}
