import { Loader2, RefreshCw, Wifi, WifiOff } from "lucide-react"

import { Badge } from "@/components/ui/badge"
import { Button } from "@/components/ui/button"
import { Tooltip, TooltipContent, TooltipTrigger } from "@/components/ui/tooltip"
import { API_URL } from "@/lib/api"
import { cn } from "@/lib/utils"
import { useBackend } from "@/state/backend"

/** Small pill showing whether the UI is running on live or saved data. */
export function StatusPill() {
  const { status, mode } = useBackend()
  if (mode === "live") {
    return (
      <Badge>
        <span className="size-1.5 rounded-full bg-primary" /> Live backend
      </Badge>
    )
  }
  if (status === "online") {
    return (
      <Badge variant="secondary">
        <span className="size-1.5 rounded-full bg-muted-foreground" /> Demo (backend paused)
      </Badge>
    )
  }
  if (status === "checking") {
    return (
      <Badge variant="secondary">
        <Loader2 className="animate-spin" /> Connecting
      </Badge>
    )
  }
  return (
    <Badge variant="warning">
      <span className="size-1.5 rounded-full bg-warning" /> Demo data
    </Badge>
  )
}

/** Demo / Live segmented toggle. Live is only selectable once the API is reachable. */
export function ModeToggle() {
  const { status, mode, setPreferLive } = useBackend()
  const online = status === "online"
  return (
    <div
      role="group"
      aria-label="Data source"
      className="inline-flex rounded-lg bg-muted p-[3px] text-sm"
    >
      <button
        type="button"
        aria-pressed={mode === "demo"}
        onClick={() => setPreferLive(false)}
        className={cn(
          "rounded-md px-3 py-1 font-medium transition-colors",
          mode === "demo" ? "bg-secondary text-foreground shadow-sm" : "text-muted-foreground hover:text-foreground"
        )}
      >
        Demo
      </button>
      <Tooltip>
        <TooltipTrigger asChild>
          <span>
            <button
              type="button"
              aria-pressed={mode === "live"}
              disabled={!online}
              onClick={() => setPreferLive(true)}
              className={cn(
                "rounded-md px-3 py-1 font-medium transition-colors disabled:cursor-not-allowed disabled:opacity-50",
                mode === "live" ? "bg-secondary text-foreground shadow-sm" : "text-muted-foreground hover:text-foreground"
              )}
            >
              Live
            </button>
          </span>
        </TooltipTrigger>
        {!online && <TooltipContent>Backend not reachable yet. It will unlock automatically.</TooltipContent>}
      </Tooltip>
    </div>
  )
}

/** Banner explaining cold starts / offline backend while demo data is shown. */
export function ConnectionBanner() {
  const { status, secondsWaiting, retryNow } = useBackend()
  if (status === "online") return null

  const starting = secondsWaiting < 75
  return (
    <div
      role="status"
      className="mb-6 flex flex-wrap items-center gap-3 rounded-xl border border-warning/30 bg-warning/10 px-4 py-3 text-sm"
    >
      {status === "checking" ? (
        <Loader2 className="size-4 animate-spin text-warning" />
      ) : (
        <WifiOff className="size-4 text-warning" />
      )}
      <div className="min-w-0 flex-1">
        <span className="font-medium text-warning">
          {status === "checking"
            ? "Connecting to the live backend…"
            : starting
              ? "Backend is starting up"
              : "Backend not reachable"}
        </span>
        <span className="text-muted-foreground">
          {" "}
          — showing saved demo results. {starting ? "Free-tier servers can take up to a minute to wake. " : ""}
          Live mode unlocks automatically when <code className="font-mono text-xs">{API_URL}</code> responds.
          {status === "waking" && secondsWaiting > 0 ? ` (${secondsWaiting}s)` : ""}
        </span>
      </div>
      <Button size="sm" variant="outline" onClick={retryNow}>
        <RefreshCw /> Retry now
      </Button>
    </div>
  )
}

export function ConnectionHint() {
  const { mode } = useBackend()
  return (
    <div className="flex items-center gap-2 text-xs text-muted-foreground">
      {mode === "live" ? <Wifi className="size-3.5 text-primary" /> : <WifiOff className="size-3.5" />}
      <span className="truncate">{mode === "live" ? API_URL : "Saved results"}</span>
    </div>
  )
}
