import {
  Area,
  AreaChart,
  CartesianGrid,
  Line,
  LineChart,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts"

import { getPolicy } from "@/lib/policies"
import type { CurvePoint, MetricKey, OverallRow } from "@/lib/types"

import {
  AXIS_LINE,
  AXIS_TICK,
  CURSOR_STYLE,
  ChartCard,
  ChartTooltip,
  GRID_STROKE,
} from "./chart-kit"

const AGENT_COLOR = getPolicy("q_learning").color

function MetricChart({
  curve,
  dataKey,
  title,
  subtitle,
  baseline,
  decimals = 1,
  unit = "",
}: {
  curve: CurvePoint[]
  dataKey: MetricKey | "epsilon"
  title: string
  subtitle: string
  baseline?: OverallRow
  decimals?: number
  unit?: string
}) {
  const reference =
    baseline && dataKey !== "epsilon" ? (baseline[dataKey as MetricKey] as number) : undefined
  return (
    <ChartCard title={title} subtitle={subtitle} height={230}>
      <ResponsiveContainer width="100%" height="100%">
        <LineChart data={curve} margin={{ top: 8, right: 12, bottom: 0, left: 0 }}>
          <CartesianGrid stroke={GRID_STROKE} vertical={false} />
          <XAxis
            dataKey="episode"
            type="number"
            domain={["dataMin", "dataMax"]}
            tick={AXIS_TICK}
            axisLine={AXIS_LINE}
            tickLine={false}
            tickMargin={6}
          />
          <YAxis tick={AXIS_TICK} axisLine={false} tickLine={false} width={50} />
          <Tooltip
            cursor={CURSOR_STYLE}
            isAnimationActive={false}
            content={
              <ChartTooltip
                labelPrefix="Episode "
                formatValue={(value) => `${value.toFixed(decimals)}${unit}`}
              />
            }
          />
          {reference !== undefined && (
            <ReferenceLine
              y={reference}
              stroke={getPolicy("threshold").color}
              strokeDasharray="5 4"
              label={{
                value: "Threshold",
                fill: getPolicy("threshold").color,
                fontSize: 11,
                position: "insideTopRight",
              }}
            />
          )}
          <Line
            type="monotone"
            dataKey={dataKey}
            name={title}
            stroke={AGENT_COLOR}
            strokeWidth={2.2}
            dot={false}
            isAnimationActive={false}
          />
        </LineChart>
      </ResponsiveContainer>
    </ChartCard>
  )
}

export function TrainingCharts({
  curve,
  threshold,
}: {
  curve: CurvePoint[]
  /** Threshold-autoscaler benchmark, drawn as a dashed reference line. */
  threshold?: OverallRow
}) {
  return (
    <div className="grid gap-4 xl:grid-cols-2">
      <MetricChart
        curve={curve}
        dataKey="total_reward"
        title="Reward per episode"
        subtitle="Rolling mean while exploring. Rising means the agent is learning."
        baseline={threshold}
      />
      <MetricChart
        curve={curve}
        dataKey="sla_violation_rate"
        title="SLA violations (%)"
        subtitle="Share of steps over the latency target. Falling is better."
        baseline={threshold}
        unit="%"
      />
      <MetricChart
        curve={curve}
        dataKey="total_dropped"
        title="Dropped requests per episode"
        subtitle="Lost traffic. The agent learns to avoid overload."
        baseline={threshold}
        decimals={0}
      />
      <ChartCard
        title="Exploration rate (ε)"
        subtitle="Starts at 1.0 (all random) and decays as the agent trusts what it learned."
        height={230}
      >
        <ResponsiveContainer width="100%" height="100%">
          <AreaChart data={curve} margin={{ top: 8, right: 12, bottom: 0, left: 0 }}>
            <CartesianGrid stroke={GRID_STROKE} vertical={false} />
            <XAxis
              dataKey="episode"
              type="number"
              domain={["dataMin", "dataMax"]}
              tick={AXIS_TICK}
              axisLine={AXIS_LINE}
              tickLine={false}
              tickMargin={6}
            />
            <YAxis tick={AXIS_TICK} axisLine={false} tickLine={false} width={50} domain={[0, 1]} />
            <Tooltip
              cursor={CURSOR_STYLE}
              isAnimationActive={false}
              content={<ChartTooltip labelPrefix="Episode " formatValue={(value) => value.toFixed(3)} />}
            />
            <Area
              type="monotone"
              dataKey="epsilon"
              name="ε"
              stroke="#38bdf8"
              fill="#38bdf8"
              fillOpacity={0.15}
              strokeWidth={2}
              isAnimationActive={false}
            />
          </AreaChart>
        </ResponsiveContainer>
      </ChartCard>
    </div>
  )
}
