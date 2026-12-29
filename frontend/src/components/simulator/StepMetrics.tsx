import { Card } from "@/components/ui/card"
import { formatNumber } from "@/lib/format"
import type { TraceStep } from "@/lib/types"
import { cn } from "@/lib/utils"

function MetricCard({
  label,
  value,
  detail,
  alert = false,
}: {
  label: string
  value: string
  detail?: string
  alert?: boolean
}) {
  return (
    <Card className="gap-1 px-4 py-4">
      <div className="text-xs font-medium text-muted-foreground">{label}</div>
      <div className={cn("tabular text-2xl font-semibold tracking-tight", alert && "text-warning")}>{value}</div>
      <div className="min-h-4 text-xs text-muted-foreground">{detail}</div>
    </Card>
  )
}

/** Metrics of the environment at the current playback step (all computed by the simulator). */
export function StepMetrics({
  step,
  instancesBefore,
  cumulativeCost,
  slaMs,
}: {
  step: TraceStep
  instancesBefore: number
  cumulativeCost: number
  slaMs: number
}) {
  const delta = step.instances - instancesBefore
  const overSla = step.latency_ms > slaMs
  return (
    <div className="grid grid-cols-2 gap-3 md:grid-cols-3 xl:grid-cols-6">
      <MetricCard label="Incoming requests" value={formatNumber(step.demand)} detail="this step" />
      <MetricCard
        label="Active instances"
        value={String(step.instances)}
        detail={delta === 0 ? "unchanged" : `${delta > 0 ? "+" : "−"}${Math.abs(delta)} this step`}
      />
      <MetricCard
        label="CPU utilization"
        value={`${Math.round(step.cpu * 100)}%`}
        detail={`${formatNumber(step.capacity)} req capacity`}
      />
      <MetricCard
        label="Queue length"
        value={formatNumber(step.queue)}
        detail={step.dropped > 0 ? `${formatNumber(step.dropped)} dropped` : "none dropped"}
        alert={step.dropped > 0}
      />
      <MetricCard
        label="Response time"
        value={`${formatNumber(step.latency_ms)} ms`}
        detail={overSla ? `above ${slaMs} ms SLA` : `within ${slaMs} ms SLA`}
        alert={overSla}
      />
      <MetricCard
        label="Resource cost"
        value={formatNumber(step.cost)}
        detail={`${formatNumber(cumulativeCost)} cumulative`}
      />
    </div>
  )
}
