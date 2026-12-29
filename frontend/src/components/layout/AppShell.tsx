import { Activity, BarChart3, BookOpen, Brain, LayoutDashboard } from "lucide-react"
import { Suspense } from "react"
import { NavLink, Outlet } from "react-router-dom"

import { Skeleton } from "@/components/ui/skeleton"
import { TooltipProvider } from "@/components/ui/tooltip"
import { cn } from "@/lib/utils"

import { Logo } from "./Logo"
import { ConnectionBanner, ConnectionHint, ModeToggle, StatusPill } from "./StatusControls"

const NAV = [
  { to: "/", label: "Overview", icon: LayoutDashboard, end: true },
  { to: "/simulator", label: "Simulator", icon: Activity, end: false },
  { to: "/training", label: "Training", icon: Brain, end: false },
  { to: "/benchmarks", label: "Benchmarks", icon: BarChart3, end: false },
  { to: "/method", label: "Method", icon: BookOpen, end: false },
]

function NavItems({ orientation }: { orientation: "vertical" | "horizontal" }) {
  return (
    <nav className={cn("flex gap-1", orientation === "vertical" ? "flex-col" : "overflow-x-auto")}>
      {NAV.map(({ to, label, icon: Icon, end }) => (
        <NavLink
          key={to}
          to={to}
          end={end}
          className={({ isActive }) =>
            cn(
              "flex items-center gap-2.5 rounded-lg px-3 py-2 text-sm font-medium whitespace-nowrap transition-colors",
              isActive
                ? "bg-secondary text-foreground"
                : "text-muted-foreground hover:bg-secondary/60 hover:text-foreground"
            )
          }
        >
          <Icon className="size-4" />
          {label}
        </NavLink>
      ))}
    </nav>
  )
}

export function AppShell() {
  return (
    <TooltipProvider>
      <div className="min-h-screen lg:grid lg:grid-cols-[240px_1fr]">
        <aside className="sticky top-0 hidden h-screen flex-col justify-between border-r bg-background/60 p-4 backdrop-blur lg:flex">
          <div className="space-y-8">
            <Logo />
            <NavItems orientation="vertical" />
          </div>
          <div className="space-y-3 rounded-lg border bg-card/60 p-3">
            <StatusPill />
            <ConnectionHint />
          </div>
        </aside>

        <div className="min-w-0">
          <header className="sticky top-0 z-30 border-b bg-background/80 backdrop-blur">
            <div className="flex items-center justify-between gap-3 px-4 py-3 sm:px-6">
              <div className="lg:hidden">
                <Logo />
              </div>
              <div className="hidden text-sm text-muted-foreground lg:block">
                Reinforcement learning for adaptive cloud autoscaling
              </div>
              <div className="flex items-center gap-3">
                <div className="hidden sm:block lg:hidden">
                  <StatusPill />
                </div>
                <ModeToggle />
              </div>
            </div>
            <div className="border-t px-3 py-2 lg:hidden">
              <NavItems orientation="horizontal" />
            </div>
          </header>

          <main className="mx-auto w-full max-w-7xl px-4 py-6 sm:px-6 lg:py-8">
            <ConnectionBanner />
            <Suspense fallback={<Skeleton className="h-64 w-full" />}>
              <Outlet />
            </Suspense>
          </main>

          <footer className="mx-auto max-w-7xl px-4 pb-8 text-xs text-muted-foreground sm:px-6">
            ScaleMind RL · 19AI505 Reinforcement Learning · simulation-based study; results depend on the
            simulator's assumptions.
          </footer>
        </div>
      </div>
    </TooltipProvider>
  )
}
