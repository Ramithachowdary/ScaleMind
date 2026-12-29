import { useMemo } from "react"
import {
  Area,
  CartesianGrid,
  ComposedChart,
  Line,
  LineChart,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts"

import { getPolicy } from "@/lib/policies"
import type { SimulationResult } from "@/lib/types"

import {
  AXIS_LINE,
  AXIS_TICK,
  CURSOR_STYLE,
  ChartCard,
  ChartTooltip,
  GRID_STROKE,
} from "./chart-kit"

type Row = Record<string, number | null>

const LATENCY_AXIS_MAX = 1000
const DEMAND_COLOR = "#38bdf8"

function buildRows(result: SimulationResult): Row[] {
  const reference = result.policies[0]
  if (!reference) return []
  const cumulativeCost: Record<string, number> = {}
  return reference.trace.map((reference_step, index) => {
    const row: Row = { step: reference_step.step, demand: reference_step.demand }
    for (const run of result.policies) {
      const step = run.trace[index]
      cumulativeCost[run.name] = (cumulativeCost[run.name] ?? 0) + step.cost
      row[`${run.name}:capacity`] = step.capacity
      row[`${run.name}:latency`] = step.latency_ms
      row[`${run.name}:queue`] = step.queue
      row[`${run.name}:cost`] = cumulativeCost[run.name]
      // Capacity right after a scaling decision, for the decision markers.
      row[`${run.name}:mark`] = step.scaled ? step.capacity : null
    }
    return row
  })
}

export function SimulationCharts({
  result,
  cursor,
  focus,
}: {
  result: SimulationResult
  /** Controller whose scaling decisions are marked on the capacity chart. */
  focus: string
  /** Number of steps revealed so far (for playback). */
  cursor: number
}) {
  const rows = useMemo(() => buildRows(result), [result])
  const visible = useMemo(() => rows.slice(0, cursor), [rows, cursor])
  const total = rows.length

  const xAxis = (
    <XAxis
      dataKey="step"
      type="number"
      domain={[1, Math.max(total, 2)]}
      allowDataOverflow
      tick={AXIS_TICK}
      axisLine={AXIS_LINE}
      tickLine={false}
      tickMargin={6}
    />
  )
  const yAxis = (width = 48) => (
    <YAxis tick={AXIS_TICK} axisLine={false} tickLine={false} width={width} />
  )
  const grid = <CartesianGrid stroke={GRID_STROKE} vertical={false} />
  const tooltip = (formatValue?: (value: number, name: string) => string) => (
    <Tooltip
      cursor={CURSOR_STYLE}
      isAnimationActive={false}
      content={<ChartTooltip labelPrefix="Step " formatValue={formatValue} />}
    />
  )

  const lines = (metric: "capacity" | "latency" | "queue" | "cost", stepped = false) =>
    result.policies.map((run) => {
      const policy = getPolicy(run.name)
      const highlight = run.name === "q_learning"
      return (
        <Line
          key={run.name}
          type={stepped ? "stepAfter" : "monotone"}
          dataKey={`${run.name}:${metric}`}
          name={policy.short}
          stroke={policy.color}
          strokeWidth={highlight ? 2.6 : 1.8}
          strokeOpacity={highlight ? 1 : 0.85}
          dot={false}
          isAnimationActive={false}
        />
      )
    })

  const sla = result.sla_latency_ms

  return (
    <div className="grid gap-4 xl:grid-cols-2">
      <ChartCard
        title="Traffic vs provisioned capacity"
        subtitle="Requests per step. Capacity should sit just above the blue traffic area; dots mark scaling decisions of the inspected controller."
      >
        <ResponsiveContainer width="100%" height="100%">
          <ComposedChart data={visible} margin={{ top: 8, right: 12, bottom: 0, left: 0 }}>
            {grid}
            {xAxis}
            {yAxis()}
            {tooltip((value) => `${Math.round(value)} req`)}
            <Area
              type="monotone"
              dataKey="demand"
              name="Traffic"
              stroke={DEMAND_COLOR}
              fill={DEMAND_COLOR}
              fillOpacity={0.14}
              strokeWidth={1.5}
              isAnimationActive={false}
            />
            {lines("capacity", true)}
            <Line
              dataKey={`${focus}:mark`}
              name="Scaling decision"
              stroke="none"
              dot={{ r: 3.5, fill: getPolicy(focus).color, stroke: "#080d19", strokeWidth: 1 }}
              activeDot={false}
              legendType="none"
              isAnimationActive={false}
            />
          </ComposedChart>
        </ResponsiveContainer>
      </ChartCard>

      <ChartCard
        title="Latency vs SLA target"
        subtitle={`Modelled response time. Dashed line = ${sla} ms SLA; axis clipped at ${LATENCY_AXIS_MAX} ms.`}
      >
        <ResponsiveContainer width="100%" height="100%">
          <LineChart data={visible} margin={{ top: 8, right: 12, bottom: 0, left: 0 }}>
            {grid}
            {xAxis}
            <YAxis
              tick={AXIS_TICK}
              axisLine={false}
              tickLine={false}
              width={48}
              domain={[0, LATENCY_AXIS_MAX]}
              allowDataOverflow
            />
            {tooltip((value) => `${Math.round(value)} ms`)}
            <ReferenceLine
              y={sla}
              stroke="#f87171"
              strokeDasharray="5 4"
              label={{ value: "SLA", fill: "#f87171", fontSize: 11, position: "insideTopRight" }}
            />
            {lines("latency")}
          </LineChart>
        </ResponsiveContainer>
      </ChartCard>

      <ChartCard title="Request queue" subtitle="Backlog waiting for capacity. Growth here is what hurts latency.">
        <ResponsiveContainer width="100%" height="100%">
          <LineChart data={visible} margin={{ top: 8, right: 12, bottom: 0, left: 0 }}>
            {grid}
            {xAxis}
            {yAxis()}
            {tooltip((value) => `${Math.round(value)} req`)}
            {lines("queue")}
          </LineChart>
        </ResponsiveContainer>
      </ChartCard>

      <ChartCard title="Cumulative cost" subtitle="Instance-steps paid so far. Lower is cheaper.">
        <ResponsiveContainer width="100%" height="100%">
          <LineChart data={visible} margin={{ top: 8, right: 12, bottom: 0, left: 0 }}>
            {grid}
            {xAxis}
            {yAxis(52)}
            {tooltip((value) => Math.round(value).toLocaleString("en-US"))}
            {lines("cost")}
          </LineChart>
        </ResponsiveContainer>
      </ChartCard>
    </div>
  )
}
