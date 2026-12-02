import type { LucideIcon } from "lucide-react"

import { Card } from "@/components/ui/card"
import { cn } from "@/lib/utils"

export type Tone = "good" | "bad" | "neutral"

const TONE_CLASS: Record<Tone, string> = {
  good: "text-primary",
  bad: "text-warning",
  neutral: "text-foreground",
}

export function KpiCard({
  label,
  value,
  detail,
  tone = "neutral",
  icon: Icon,
}: {
  label: string
  value: string
  detail: string
  tone?: Tone
  icon: LucideIcon
}) {
  return (
    <Card className="gap-2 px-5">
      <div className="flex items-center justify-between text-xs font-medium text-muted-foreground">
        {label}
        <Icon className="size-4" />
      </div>
      <div className={cn("tabular text-3xl font-semibold tracking-tight", TONE_CLASS[tone])}>{value}</div>
      <div className="text-xs text-muted-foreground">{detail}</div>
    </Card>
  )
}
