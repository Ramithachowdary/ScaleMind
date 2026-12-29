import type { ReactNode } from "react"

import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card"
import { getPolicy } from "@/lib/policies"

export const AXIS_TICK = { fill: "#8b9bb8", fontSize: 11 }
export const GRID_STROKE = "#1b2744"
export const AXIS_LINE = { stroke: "#24324f" }
export const CURSOR_STYLE = { stroke: "#334468", strokeDasharray: "3 3" }

export function ChartCard({
  title,
  subtitle,
  children,
  height = 260,
  action,
}: {
  title: string
  subtitle?: string
  children: ReactNode
  height?: number
  action?: ReactNode
}) {
  return (
    <Card className="gap-3">
      <CardHeader className="flex-row items-start justify-between gap-3">
        <div className="space-y-1">
          <CardTitle className="text-sm">{title}</CardTitle>
          {subtitle && <CardDescription className="text-xs">{subtitle}</CardDescription>}
        </div>
        {action}
      </CardHeader>
      <CardContent>
        <div style={{ height }} className="w-full">
          {children}
        </div>
      </CardContent>
    </Card>
  )
}

interface TooltipEntry {
  name?: string | number
  value?: unknown
  color?: string
  dataKey?: string | number
}

/** Dark tooltip shared by all charts. */
export function ChartTooltip({
  active,
  payload,
  label,
  labelPrefix,
  formatValue,
}: {
  active?: boolean
  payload?: ReadonlyArray<TooltipEntry>
  label?: string | number
  labelPrefix?: string
  formatValue?: (value: number, name: string) => string
}) {
  if (!active || !payload || payload.length === 0) return null
  return (
    <div className="rounded-lg border bg-popover/95 px-3 py-2 text-xs shadow-lg backdrop-blur">
      {label !== undefined && (
        <div className="mb-1.5 font-medium text-foreground">
          {labelPrefix}
          {label}
        </div>
      )}
      <div className="space-y-1">
        {payload.filter((entry) => entry.value != null).map((entry) => {
          const value = typeof entry.value === "number" ? entry.value : Number(entry.value)
          const name = String(entry.name ?? entry.dataKey ?? "")
          return (
            <div key={`${entry.dataKey}-${name}`} className="flex items-center justify-between gap-6">
              <span className="flex items-center gap-1.5 text-muted-foreground">
                <span className="size-2 rounded-full" style={{ background: entry.color }} />
                {name}
              </span>
              <span className="tabular font-medium text-foreground">
                {Number.isFinite(value)
                  ? formatValue
                    ? formatValue(value, name)
                    : value.toLocaleString("en-US", { maximumFractionDigits: 1 })
                  : "–"}
              </span>
            </div>
          )
        })}
      </div>
    </div>
  )
}

export function PolicyLegend({ policies }: { policies: string[] }) {
  return (
    <div className="flex flex-wrap items-center gap-x-5 gap-y-2 text-xs">
      {policies.map((id) => {
        const policy = getPolicy(id)
        return (
          <span key={id} className="flex items-center gap-2 text-muted-foreground">
            <span className="h-0.5 w-5 rounded-full" style={{ background: policy.color }} />
            {policy.label}
          </span>
        )
      })}
    </div>
  )
}
