import { useCallback, useEffect, useMemo, useRef, useState } from "react"

import { CompareChartLegend, LatencyChart, ServersChart } from "@/components/CompareChart"
import { LogoMark } from "@/components/layout/Logo"
import { api, loadBundledResults } from "@/lib/api"
import type { Comparison, PolicyRun, Results, Summary } from "@/lib/types"

type Mode = "checking" | "live" | "demo"

const PATTERN_ORDER = ["spike", "periodic", "ramp_up", "wikipedia", "worldcup", "ramp_down", "stable", "random"]

function fmt(value: number, digits = 0): string {
  return value.toLocaleString("en-US", { maximumFractionDigits: digits, minimumFractionDigits: digits })
}

function run(comparison: Comparison, name: string): PolicyRun {
  const found = comparison.policies.find((p) => p.name === name)
  if (!found) throw new Error(`Missing policy ${name}`)
  return found
}

interface Verdict {
  title: string
  rule: string
  rl: string
  winner: "rule" | "rl" | "tie"
  note: string
}

function verdicts(rule: Summary, rl: Summary): Verdict[] {
  const pick = (a: number, b: number, tolerance = 1e-9): Verdict["winner"] =>
    Math.abs(a - b) <= tolerance ? "tie" : a < b ? "rule" : "rl"
  const pct = (a: number, b: number) => (a === 0 ? "" : `${fmt(Math.abs((b - a) / a) * 100, 0)}%`)
  const faster = pick(rule.avg_latency_ms, rl.avg_latency_ms)
  const drops = pick(rule.total_dropped, rl.total_dropped, 0.5)
  const cost = pick(rule.total_cost, rl.total_cost, 0.5)
  const sla = pick(rule.sla_violation_rate, rl.sla_violation_rate, 0.05)
  return [
    {
      title: "Faster responses",
      rule: `${fmt(rule.avg_latency_ms)} ms`,
      rl: `${fmt(rl.avg_latency_ms)} ms`,
      winner: faster,
      note:
        faster === "tie"
          ? "Same average response time."
          : faster === "rl"
            ? `ScaleMind is ${pct(rule.avg_latency_ms, rl.avg_latency_ms)} faster on average. P95: ${fmt(rl.p95_latency_ms)} vs ${fmt(rule.p95_latency_ms)} ms.`
            : `The rule is ${pct(rl.avg_latency_ms, rule.avg_latency_ms)} faster on average. P95: ${fmt(rule.p95_latency_ms)} vs ${fmt(rl.p95_latency_ms)} ms.`,
    },
    {
      title: "Fewer dropped requests",
      rule: fmt(rule.total_dropped),
      rl: fmt(rl.total_dropped),
      winner: drops,
      note:
        drops === "tie"
          ? "Both dropped about the same number of requests."
          : drops === "rl"
            ? "ScaleMind kept more requests from being dropped."
            : "The rule dropped fewer requests here.",
    },
    {
      title: "Lower server cost",
      rule: fmt(rule.total_cost),
      rl: fmt(rl.total_cost),
      winner: cost,
      note:
        cost === "tie"
          ? "Same server cost."
          : cost === "rl"
            ? "ScaleMind used fewer server-steps."
            : "The rule spent less on servers here.",
    },
    {
      title: "Fewer SLA misses",
      rule: `${fmt(rule.sla_violation_rate, 1)}%`,
      rl: `${fmt(rl.sla_violation_rate, 1)}%`,
      winner: sla,
      note:
        sla === "tie"
          ? "Same share of steps above the SLA."
          : sla === "rl"
            ? "ScaleMind stayed within the SLA more often."
            : "The rule stayed within the SLA more often here.",
    },
  ]
}

function WinnerTag({ winner, side }: { winner: Verdict["winner"]; side: "rule" | "rl" }) {
  if (winner !== side) return null
  return (
    <span className="rounded-full bg-primary/15 px-2 py-0.5 text-[11px] font-semibold text-primary">
      Better
    </span>
  )
}

export default function App() {
  const [results, setResults] = useState<Results | null>(null)
  const [mode, setMode] = useState<Mode>("checking")
  const [modeNote, setModeNote] = useState("Checking for the backend")
  const [pattern, setPattern] = useState("spike")
  const [comparison, setComparison] = useState<Comparison | null>(null)
  const [cursor, setCursor] = useState(1)
  const [playing, setPlaying] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const [liveRunFailed, setLiveRunFailed] = useState(false)
  const [loading, setLoading] = useState(false)
  const [customText, setCustomText] = useState("100, 100, 650, 650, 200, 200")
  const [customError, setCustomError] = useState<string | null>(null)
  const timer = useRef<number | null>(null)

  // Load bundled results first so the page is never empty, then try the backend.
  useEffect(() => {
    let cancelled = false
    loadBundledResults()
      .then(async (bundled) => {
        if (cancelled) return
        setResults(bundled)
        try {
          const health = await api.health()
          if (health.status !== "ok" || !health.results_loaded) {
            throw new Error(health.errors.join(" ") || "Backend is degraded")
          }
          const live = await api.results()
          if (cancelled) return
          setResults(live)
          setMode("live")
          setModeNote("Connected to the backend")
        } catch {
          if (cancelled) return
          setMode("demo")
          setModeNote("Backend offline, showing saved results")
        }
      })
      .catch((e: Error) => setError(e.message))
    return () => {
      cancelled = true
    }
  }, [])

  // Load the comparison for the chosen pattern.
  useEffect(() => {
    if (!results || pattern === "custom") return
    let cancelled = false
    const saved = results.comparisons[pattern]
    setComparison(saved ?? null)
    setCursor(saved ? saved.duration : 1)
    setPlaying(false)
    setLiveRunFailed(false)
    if (mode !== "live") return
    setLoading(true)
    api
      .compare(pattern, saved?.seed ?? undefined)
      .then((live) => {
        if (cancelled) return
        setComparison({ ...live, scenario: pattern })
        setCursor(live.duration)
        setLiveRunFailed(false)
      })
      .catch(() => {
        if (!cancelled) {
          setLiveRunFailed(true)
          setModeNote("Live run failed, showing saved results")
        }
      })
      .finally(() => {
        if (!cancelled) setLoading(false)
      })
    return () => {
      cancelled = true
    }
  }, [results, pattern, mode])

  const total = comparison?.duration ?? 0

  useEffect(() => {
    if (!playing || !comparison) return
    timer.current = window.setInterval(() => {
      setCursor((c) => {
        if (c >= comparison.duration) {
          setPlaying(false)
          return c
        }
        return c + 1
      })
    }, 60)
    return () => {
      if (timer.current) window.clearInterval(timer.current)
    }
  }, [playing, comparison])

  const play = useCallback(() => {
    if (!comparison) return
    if (cursor >= comparison.duration) setCursor(1)
    setPlaying((p) => !p)
  }, [comparison, cursor])

  // Run both policies live on brand-new random traffic the model has never seen.
  const newTraffic = useCallback(() => {
    if (mode !== "live") return
    const seed = 900_000_000 + Math.floor(Math.random() * 1_000_000_000)
    setPlaying(false)
    setLoading(true)
    setLiveRunFailed(false)
    api
      .compare(pattern, seed)
      .then((live) => {
        setComparison({ ...live, scenario: pattern })
        setCursor(1)
        setPlaying(true)
      })
      .catch(() => {
        setLiveRunFailed(true)
        setModeNote("Live run failed, showing saved results")
      })
      .finally(() => setLoading(false))
  }, [mode, pattern])

  // Run both policies live on traffic numbers typed by the user.
  const runCustom = useCallback(() => {
    if (mode !== "live") return
    const values = customText.split(/[\s,]+/).filter(Boolean).map(Number)
    if (values.length < 2 || values.length > 200 || values.some((v) => !Number.isFinite(v) || v < 0 || v > 2000)) {
      setCustomError("Enter 2 to 200 numbers between 0 and 2000, separated by commas.")
      return
    }
    setCustomError(null)
    setPattern("custom")
    setPlaying(false)
    setLoading(true)
    api
      .compareCustom(values)
      .then((live) => {
        setComparison({ ...live, scenario: "custom" })
        setCursor(1)
        setPlaying(true)
      })
      .catch((e: Error) => setCustomError(e.message))
      .finally(() => setLoading(false))
  }, [mode, customText])

  const rule = comparison ? run(comparison, "threshold") : null
  const rl = comparison ? run(comparison, "q_learning") : null
  const cards = useMemo(() => (rule && rl ? verdicts(rule.summary, rl.summary) : []), [rule, rl])
  const stepIndex = Math.max(0, Math.min(cursor, total) - 1)
  const rlStep = rl?.trace[stepIndex]
  const ruleStep = rule?.trace[stepIndex]
  const sla = Number(results?.config.sla_latency_ms ?? 250)
  const delay = Number(results?.config.startup_delay ?? 2)

  const patterns = useMemo(() => {
    if (!results) return []
    return [...results.patterns].sort(
      (a, b) => PATTERN_ORDER.indexOf(a.id) - PATTERN_ORDER.indexOf(b.id)
    )
  }, [results])

  if (error) {
    return <main className="p-10 text-center text-destructive">{error}</main>
  }

  return (
    <div className="min-h-screen">
      <header className="border-b border-border/70 bg-background/70 backdrop-blur">
        <div className="mx-auto flex max-w-6xl flex-wrap items-center justify-between gap-3 px-4 py-4 sm:px-6">
          <div className="flex items-center gap-3">
            <LogoMark className="size-9" />
            <div>
              <div className="text-lg font-semibold tracking-tight">ScaleMind</div>
              <div className="text-xs text-muted-foreground">Rules react late. RL learns to scale early.</div>
            </div>
          </div>
          <nav className="flex items-center gap-4 text-sm text-muted-foreground">
            <a href="#compare" className="hover:text-foreground">Compare</a>
            <a href="#how" className="hover:text-foreground">How it works</a>
            <a href="#results" className="hover:text-foreground">Results</a>
            <span
              data-testid="mode-badge"
              title={modeNote}
              className={`inline-flex items-center gap-1.5 rounded-full border px-2.5 py-1 text-xs ${
                mode === "live" && !liveRunFailed
                  ? "border-primary/40 text-primary"
                  : "border-border text-muted-foreground"
              }`}
            >
              <span className={`size-1.5 rounded-full ${mode === "live" && !liveRunFailed ? "bg-primary" : "bg-muted-foreground"}`} />
              {mode === "live" && !liveRunFailed ? "Live backend" : mode === "demo" || liveRunFailed ? "Demo mode" : "Connecting"}
            </span>
          </nav>
        </div>
      </header>

      <main className="mx-auto max-w-6xl space-y-10 px-4 py-8 sm:px-6">
        <section className="space-y-3">
          <h1 className="max-w-3xl text-3xl font-semibold tracking-tight sm:text-4xl">
            An autoscaling advisor that learns to add servers before the rush.
          </h1>
          <p className="max-w-3xl text-muted-foreground">
            New servers take {delay} steps to start. A CPU rule waits until servers are already busy.
            ScaleMind learns from trial and reward to scale early. Pick a traffic pattern and compare them.
          </p>
        </section>

        <section id="compare" className="space-y-5">
          <div className="flex flex-wrap gap-2" role="tablist" aria-label="Traffic pattern">
            {patterns.map((p) => (
              <button
                key={p.id}
                role="tab"
                aria-selected={pattern === p.id}
                onClick={() => setPattern(p.id)}
                className={`rounded-full border px-3.5 py-1.5 text-sm transition ${
                  pattern === p.id
                    ? "border-primary bg-primary/15 text-foreground"
                    : "border-border bg-card text-muted-foreground hover:text-foreground"
                }`}
              >
                {p.label}
              </button>
            ))}
          </div>

          {mode === "live" && (
            <div className="flex flex-wrap items-center gap-2 rounded-2xl border border-border bg-card p-3" data-testid="custom-traffic">
              <label htmlFor="custom-traffic" className="text-sm font-medium">Custom traffic</label>
              <input
                id="custom-traffic"
                value={customText}
                onChange={(e) => setCustomText(e.target.value)}
                placeholder="Requests per step, e.g. 100, 100, 650, 650, 200"
                className="min-w-[16rem] flex-1 rounded-lg border border-border bg-background px-3 py-2 text-sm"
              />
              <button
                onClick={runCustom}
                disabled={loading}
                className="rounded-lg bg-primary px-4 py-2 text-sm font-semibold text-primary-foreground hover:bg-primary/90 disabled:opacity-50"
              >
                Run on my traffic
              </button>
              <p className="w-full text-xs text-muted-foreground">
                Type requests per step (0 to 2000; 8 servers handle 800). Each number is held for an equal part of the 200-step run.
              </p>
              {customError && <p className="w-full text-xs text-destructive">{customError}</p>}
            </div>
          )}

          {comparison && rule && rl && (
            <>
              <div className="rounded-2xl border border-border bg-card p-4 sm:p-5">
                <div className="mb-3 flex flex-wrap items-start justify-between gap-3">
                  <div>
                    <h2 className="text-lg font-semibold">{comparison.label}</h2>
                    <p className="text-sm text-muted-foreground">
                      {comparison.description}{" "}
                      {comparison.seed !== null ? `Unseen test traffic, seed ${comparison.seed}.` : comparison.scenario === "custom" ? "" : "Recorded real traffic."}
                      {loading ? " Updating from backend..." : ""}
                    </p>
                  </div>
                  <div className="flex items-center gap-2">
                    {mode === "live" && !liveRunFailed && comparison.seed !== null && (
                      <button
                        data-testid="new-traffic"
                        onClick={newTraffic}
                        disabled={loading}
                        className="rounded-lg border border-primary px-3 py-2 text-sm font-semibold text-primary hover:bg-primary/10 disabled:opacity-50"
                      >
                        {loading ? "Testing..." : "Test on new traffic"}
                      </button>
                    )}
                    <button
                      onClick={play}
                      className="rounded-lg bg-primary px-4 py-2 text-sm font-semibold text-primary-foreground hover:bg-primary/90"
                    >
                      {playing ? "Pause" : cursor >= total ? "Replay" : "Play"}
                    </button>
                    <button
                      onClick={() => {
                        setPlaying(false)
                        setCursor(total)
                      }}
                      className="rounded-lg border border-border px-3 py-2 text-sm hover:bg-accent"
                    >
                      Show all
                    </button>
                  </div>
                </div>

                <CompareChartLegend />
                <h3 className="mt-2 text-sm font-medium text-muted-foreground">Servers over time</h3>
                <ServersChart rule={rule} rl={rl} cursor={cursor} onSeek={(s) => { setPlaying(false); setCursor(s) }} />
                <p className="mt-1 text-center text-xs text-muted-foreground">Figure 1. Running servers (solid) and servers requested but still starting (dashed), with traffic shaded behind. Click the chart to jump to a step.</p>

                <h3 className="mt-4 text-sm font-medium text-muted-foreground">Response time</h3>
                <LatencyChart rule={rule} rl={rl} cursor={cursor} sla={sla} onSeek={(s) => { setPlaying(false); setCursor(s) }} />
                <p className="mt-1 text-center text-xs text-muted-foreground">Figure 2. Response time per step. Values above 1500 ms are drawn at the top.</p>

                <div className="mt-3 flex items-center gap-3">
                  <label htmlFor="step" className="text-xs text-muted-foreground">Step</label>
                  <input
                    id="step"
                    type="range"
                    min={1}
                    max={total}
                    value={Math.min(cursor, total)}
                    onChange={(e) => {
                      setPlaying(false)
                      setCursor(Number(e.target.value))
                    }}
                    className="w-full accent-emerald-400"
                  />
                  <span className="tabular w-16 text-right text-sm">{Math.min(cursor, total)} / {total}</span>
                </div>
              </div>

              <div className="grid gap-3 sm:grid-cols-2 lg:grid-cols-4">
                {cards.map((card) => (
                  <div key={card.title} className="rounded-2xl border border-border bg-card p-4">
                    <div className="text-sm font-medium text-muted-foreground">{card.title}</div>
                    <div className="mt-3 grid grid-cols-2 gap-2">
                      <div>
                        <div className="text-xs text-amber-300">Rule</div>
                        <div className="tabular text-xl font-semibold">{card.rule}</div>
                        <WinnerTag winner={card.winner} side="rule" />
                      </div>
                      <div>
                        <div className="text-xs text-emerald-300">ScaleMind</div>
                        <div className="tabular text-xl font-semibold">{card.rl}</div>
                        <WinnerTag winner={card.winner} side="rl" />
                      </div>
                    </div>
                    <p className="mt-3 text-xs text-muted-foreground">{card.note}</p>
                  </div>
                ))}
              </div>
              <p className="text-xs text-muted-foreground">
                Verdict cards describe this one run (reward: rule {fmt(rule.summary.total_reward, 1)}, ScaleMind {fmt(rl.summary.total_reward, 1)}). The results table below averages many runs.
              </p>

              <div className="grid gap-4 lg:grid-cols-[1.4fr_1fr]">
                <div className="rounded-2xl border border-border bg-card p-5">
                  <h2 className="text-lg font-semibold">Why did RL do that?</h2>
                  <p className="mt-1 text-sm text-muted-foreground">Step {stepIndex + 1}</p>
                  <p className="mt-3 text-base leading-relaxed" data-testid="explanation">
                    {rlStep?.explanation ?? "No explanation recorded for this step."}
                  </p>
                  {rlStep && ruleStep && (
                    <dl className="mt-4 grid grid-cols-2 gap-3 text-sm sm:grid-cols-4">
                      <div><dt className="text-xs text-muted-foreground">Traffic</dt><dd className="tabular font-medium">{fmt(rlStep.demand)}</dd></div>
                      <div><dt className="text-xs text-muted-foreground">Rule servers</dt><dd className="tabular font-medium">{ruleStep.instances}{ruleStep.pending ? ` +${ruleStep.pending} starting` : ""}</dd></div>
                      <div><dt className="text-xs text-muted-foreground">ScaleMind servers</dt><dd className="tabular font-medium">{rlStep.instances}{rlStep.pending ? ` +${rlStep.pending} starting` : ""}</dd></div>
                      <div><dt className="text-xs text-muted-foreground">Latency rule / RL</dt><dd className="tabular font-medium">{fmt(ruleStep.latency_ms)} / {fmt(rlStep.latency_ms)} ms</dd></div>
                    </dl>
                  )}
                </div>
                <div className="rounded-2xl border border-border bg-card p-5">
                  <h2 className="text-lg font-semibold">This run</h2>
                  <table className="mt-3 w-full text-sm">
                    <thead className="text-xs text-muted-foreground">
                      <tr><th className="py-1 text-left font-medium">Metric</th><th className="text-right font-medium">Rule</th><th className="text-right font-medium">ScaleMind</th></tr>
                    </thead>
                    <tbody className="tabular">
                      {[
                        ["Reward", rule.summary.total_reward, rl.summary.total_reward, 1],
                        ["Avg latency (ms)", rule.summary.avg_latency_ms, rl.summary.avg_latency_ms, 0],
                        ["P95 latency (ms)", rule.summary.p95_latency_ms, rl.summary.p95_latency_ms, 0],
                        ["Dropped requests", rule.summary.total_dropped, rl.summary.total_dropped, 0],
                        ["Server cost", rule.summary.total_cost, rl.summary.total_cost, 0],
                        ["Scaling actions", rule.summary.scaling_events, rl.summary.scaling_events, 0],
                      ].map(([label, a, b, d]) => (
                        <tr key={String(label)} className="border-t border-border/60">
                          <td className="py-1.5">{label}</td>
                          <td className="text-right">{fmt(Number(a), Number(d))}</td>
                          <td className="text-right">{fmt(Number(b), Number(d))}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </div>
            </>
          )}
        </section>

        <section id="how" className="space-y-4">
          <h2 className="text-2xl font-semibold tracking-tight">How it works</h2>
          <div className="grid gap-4 md:grid-cols-3">
            {[
              ["1", "Watches traffic", `Each step it sees CPU, traffic level, waiting requests, server count, whether traffic is rising or falling, and how many servers are still starting.`],
              ["2", "Learns by trial and reward", "It tries scaling decisions in a simulator and keeps the ones that lead to low latency, few drops and low cost. The learned values live in a table, so every decision can be inspected."],
              ["3", "Scales early", `Because a new server takes ${delay} steps to start, it learns to request servers when traffic starts rising, not after servers are overloaded.`],
            ].map(([n, title, text]) => (
              <div key={n} className="rounded-2xl border border-border bg-card p-5">
                <div className="flex size-8 items-center justify-center rounded-full bg-primary/15 text-sm font-semibold text-primary">{n}</div>
                <h3 className="mt-3 font-semibold">{title}</h3>
                <p className="mt-1 text-sm text-muted-foreground">{text}</p>
              </div>
            ))}
          </div>
          <div className="rounded-2xl border border-border bg-card p-5 text-sm text-muted-foreground">
            <p><span className="font-medium text-foreground">Where the model is:</span> the learned table is <code className="break-all">model/artifacts/q_table.npz</code>. The learning code is <code className="break-all">model/scalemind/agent/q_learning.py</code>, and the simulator is <code className="break-all">model/scalemind/environment/cloud_environment.py</code>.</p>
            {results && (
              <p className="mt-2">
                Shipped model: training seed {results.training.shipped_seed}, chosen by validation reward from seeds {results.training.seeds.join(", ")}. Trained for {fmt(results.training.episodes)} episodes.
              </p>
            )}
          </div>
        </section>

        {results && <ResultsSection results={results} />}

        <footer className="border-t border-border/70 pt-6 pb-10 text-xs text-muted-foreground">
          ScaleMind. Built by Ramitha Chowdary S.
          {mode === "demo" ? " Demo mode: saved results bundled with the app." : ""}
        </footer>
      </main>
    </div>
  )
}

function ResultsSection({ results }: { results: Results }) {
  const ev = results.evaluation
  const rows: { label: string; key: string }[] = [
    ...ev.scenarios.map((s) => ({ label: labelFor(results, s), key: s })),
    { label: "All synthetic scenarios", key: "all" },
    { label: "Real Wikipedia day", key: "wikipedia" },
    { label: "World Cup 1998 (3 real match days)", key: "worldcup" },
  ]
  const shipped = (policy: string, key: string) =>
    key === "all"
      ? ev.shipped.overall.find((r) => r.policy === policy)
      : key === "wikipedia"
        ? ev.shipped.wikipedia.find((r) => r.policy === policy)
        : key === "worldcup"
          ? ev.shipped.worldcup_mean?.find((r) => r.policy === policy)
          : ev.shipped.by_scenario.find((r) => r.policy === policy && r.scenario === key)
  const avg = (key: string) =>
    key === "worldcup"
      ? undefined
      : key === "all"
        ? ev.across_seeds.q_learning_overall[0]
        : key === "wikipedia"
          ? ev.across_seeds.q_learning_wikipedia[0]
          : ev.across_seeds.q_learning_by_scenario.find((r) => r.scenario === key)

  return (
    <section id="results" className="space-y-4">
      <h2 className="text-2xl font-semibold tracking-tight">Results</h2>
      <p className="max-w-3xl text-sm text-muted-foreground">
        Mean reward on held-out traffic ({ev.seeds_per_scenario} unseen seeds per synthetic scenario). Higher is better.
        The ScaleMind column is the shipped model (training seed {results.training.shipped_seed}), the one the app runs.
        The smaller line under it is the average across {results.training.seeds.length} training runs, shown as mean ± std.
        The baselines do not learn, so they have no training-seed variation.
        The World Cup row is the shipped model on three real match days.
      </p>
      <div className="max-w-full overflow-x-auto rounded-2xl border border-border bg-card">
        <p className="px-4 pt-4 text-sm font-medium">Table 1. Reward by traffic pattern</p>
        <table className="mt-2 w-full min-w-[640px] text-sm" data-testid="results-table">
          <thead className="text-xs text-muted-foreground">
            <tr>
              <th className="px-4 py-2 text-left font-medium">Traffic</th>
              <th className="px-4 py-2 text-right font-medium">Fixed 4</th>
              <th className="px-4 py-2 text-right font-medium">Fixed 8</th>
              <th className="px-4 py-2 text-right font-medium">Rule</th>
              <th className="px-4 py-2 text-right font-medium">ScaleMind (shipped model)</th>
              <th className="px-4 py-2 text-left font-medium">Better of rule / ScaleMind</th>
            </tr>
          </thead>
          <tbody className="tabular">
            {rows.map(({ label, key }) => {
              const qr = shipped("q_learning", key)
              const thr = shipped("threshold", key)
              const f4 = shipped("fixed_4", key)
              const f8 = shipped("fixed_8", key)
              if (!qr || !thr) return null
              const qm = Number(qr.total_reward)
              const tm = Number(thr.total_reward)
              const better = Math.abs(qm - tm) < 0.05 ? "Tie" : qm > tm ? "ScaleMind" : "Rule"
              const a = avg(key)
              return (
                <tr key={key} className="border-t border-border/60">
                  <td className="px-4 py-2">{label}</td>
                  <td className="px-4 py-2 text-right">{fmt(Number(f4?.total_reward), 1)}</td>
                  <td className="px-4 py-2 text-right">{fmt(Number(f8?.total_reward), 1)}</td>
                  <td className="px-4 py-2 text-right">{fmt(tm, 1)}</td>
                  <td className="px-4 py-2 text-right">
                    <div className={better === "ScaleMind" ? "font-semibold text-primary" : "font-semibold"}>{fmt(qm, 1)}</div>
                    {a && (
                      <div className="text-[11px] text-muted-foreground">
                        {results.training.seeds.length} training runs avg {fmt(Number(a.total_reward_mean), 1)} ± {fmt(Number(a.total_reward_std), 1)}
                      </div>
                    )}
                  </td>
                  <td className={`px-4 py-2 ${better === "ScaleMind" ? "text-primary" : better === "Rule" ? "text-amber-300" : ""}`}>{better}</td>
                </tr>
              )
            })}
          </tbody>
        </table>
      </div>
      <div>
        <div className="rounded-2xl border border-border bg-card p-5">
          <h3 className="font-semibold">Real data</h3>
          <p className="mt-2 text-sm text-muted-foreground">
            {results.wikipedia.label}: English Wikipedia hourly page views on {results.wikipedia.date}, {results.wikipedia.hours} hours.
            {" "}{results.wikipedia.scaling} Used only for testing, never for training.
          </p>
          <a className="mt-2 inline-block break-all text-xs text-primary underline" href={results.wikipedia.source_url} target="_blank" rel="noreferrer">
            {results.wikipedia.source_url}
          </a>
          {results.worldcup && (
            <>
              <p className="mt-3 text-sm text-muted-foreground">
                World Cup 1998: requests to the FIFA World Cup 1998 website on {results.worldcup.days.map((d) => d.date).join(", ")}.
                {" "}{results.worldcup.scaling} Used only for testing, never for training.
              </p>
              <a className="mt-2 inline-block break-all text-xs text-primary underline" href={results.worldcup.source_url} target="_blank" rel="noreferrer">
                {results.worldcup.source_url}
              </a>
            </>
          )}
        </div>
      </div>
    </section>
  )
}

function labelFor(results: Results, scenario: string): string {
  return results.patterns.find((p) => p.scenario === scenario)?.label ?? scenario
}
