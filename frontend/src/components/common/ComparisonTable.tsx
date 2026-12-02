import { Table, TableBody, TableCell, TableHead, TableHeader, TableRow } from "@/components/ui/table"
import { Tooltip, TooltipContent, TooltipTrigger } from "@/components/ui/tooltip"
import { formatMetric, METRIC_BY_KEY } from "@/lib/format"
import { getPolicy } from "@/lib/policies"
import type { EpisodeSummary, MetricKey } from "@/lib/types"
import { cn } from "@/lib/utils"

export interface ComparisonRow {
  policy: string
  summary: EpisodeSummary
}

const DEFAULT_METRICS: MetricKey[] = [
  "sla_violation_rate",
  "avg_latency_ms",
  "p95_latency_ms",
  "total_cost",
  "total_dropped",
  "scaling_events",
  "total_reward",
]

/** Policies x metrics. The best value in each column is highlighted. */
export function ComparisonTable({
  rows,
  metrics = DEFAULT_METRICS,
}: {
  rows: ComparisonRow[]
  metrics?: MetricKey[]
}) {
  const best = new Map<MetricKey, number>()
  for (const key of metrics) {
    const info = METRIC_BY_KEY[key]
    if (info.better === "none" || rows.length < 2) continue
    const values = rows.map((row) => row.summary[key])
    best.set(key, info.better === "lower" ? Math.min(...values) : Math.max(...values))
  }

  return (
    <Table>
      <TableHeader>
        <TableRow className="hover:bg-transparent">
          <TableHead>Controller</TableHead>
          {metrics.map((key) => (
            <TableHead key={key} className="text-right">
              <Tooltip>
                <TooltipTrigger className="cursor-help underline decoration-dotted underline-offset-4">
                  {METRIC_BY_KEY[key].label}
                </TooltipTrigger>
                <TooltipContent>{METRIC_BY_KEY[key].hint}</TooltipContent>
              </Tooltip>
            </TableHead>
          ))}
        </TableRow>
      </TableHeader>
      <TableBody>
        {rows.map((row) => {
          const policy = getPolicy(row.policy)
          return (
            <TableRow key={row.policy}>
              <TableCell>
                <span className="flex items-center gap-2 font-medium">
                  <span className="size-2.5 rounded-full" style={{ background: policy.color }} />
                  {policy.label}
                </span>
              </TableCell>
              {metrics.map((key) => {
                const info = METRIC_BY_KEY[key]
                const value = row.summary[key]
                const isBest = best.get(key) === value
                return (
                  <TableCell
                    key={key}
                    className={cn(
                      "tabular text-right",
                      isBest ? "font-semibold text-primary" : "text-muted-foreground"
                    )}
                  >
                    {formatMetric(info, value)}
                  </TableCell>
                )
              })}
            </TableRow>
          )
        })}
      </TableBody>
    </Table>
  )
}
