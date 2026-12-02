import type { ReactNode } from "react"

import { Skeleton } from "@/components/ui/skeleton"
import type { Results } from "@/lib/types"
import { useBackend } from "@/state/backend"

/** Renders children once results are available; skeleton or error otherwise. */
export function ResultsGate({ children }: { children: (results: Results) => ReactNode }) {
  const { results, loadError } = useBackend()
  if (results) return <>{children(results)}</>
  if (loadError) {
    return (
      <div className="rounded-xl border border-destructive/30 bg-destructive/10 p-6 text-sm text-destructive">
        {loadError} Try reloading the page.
      </div>
    )
  }
  return (
    <div className="space-y-4" aria-busy="true">
      <Skeleton className="h-28 w-full" />
      <div className="grid gap-4 md:grid-cols-4">
        {Array.from({ length: 4 }, (_, i) => (
          <Skeleton key={i} className="h-28" />
        ))}
      </div>
      <Skeleton className="h-80 w-full" />
    </div>
  )
}
