import { useMemo } from "react"

import type { PolicyRun } from "@/lib/types"

const W = 920
const PAD = { left: 52, right: 56, top: 16, bottom: 34 }

export const COLORS = {
  demand: "#38bdf8",
  rule: "#fbbf24",
  rl: "#34d399",
  grid: "#1b2744",
  text: "#8b9bb8",
}

interface Props {
  rule: PolicyRun
  rl: PolicyRun
  cursor: number
  sla: number
  onSeek: (step: number) => void
}

function niceMax(value: number): number {
  if (value <= 0) return 1
  const magnitude = 10 ** Math.floor(Math.log10(value))
  return Math.ceil(value / magnitude) * magnitude
}

/** Servers over time for the rule and ScaleMind, with traffic behind them. */
export function ServersChart({ rule, rl, cursor, onSeek }: Omit<Props, "sla">) {
  const n = rule.trace.length
  const height = 300
  const innerW = W - PAD.left - PAD.right
  const innerH = height - PAD.top - PAD.bottom
  const maxServers = 8
  const maxDemand = useMemo(
    () => niceMax(Math.max(...rule.trace.map((s) => s.demand)) * 1.05),
    [rule]
  )
  const x = (i: number) => PAD.left + (n <= 1 ? 0 : (i / (n - 1)) * innerW)
  const yServers = (v: number) => PAD.top + innerH - (v / maxServers) * innerH
  const yDemand = (v: number) => PAD.top + innerH - (v / maxDemand) * innerH

  const demandArea =
    `M ${x(0)} ${yDemand(0)} ` +
    rule.trace.map((s, i) => `L ${x(i)} ${yDemand(s.demand)}`).join(" ") +
    ` L ${x(n - 1)} ${yDemand(0)} Z`

  const stepLine = (run: PolicyRun, pick: (s: PolicyRun["trace"][number]) => number) =>
    run.trace
      .map((s, i) => {
        const y = yServers(pick(s))
        if (i === 0) return "M " + x(0) + " " + y
        const prev = yServers(pick(run.trace[i - 1]))
        return `L ${x(i)} ${prev} L ${x(i)} ${y}`
      })
      .join(" ")

  const shown = Math.max(1, Math.min(cursor, n))
  const clipId = "servers-clip"

  const seek = (event: React.MouseEvent<SVGSVGElement>) => {
    const rect = event.currentTarget.getBoundingClientRect()
    const px = ((event.clientX - rect.left) / rect.width) * W
    const i = Math.round(((px - PAD.left) / innerW) * (n - 1))
    onSeek(Math.max(1, Math.min(n, i + 1)))
  }

  return (
    <svg
      viewBox={`0 0 ${W} ${height}`}
      className="h-auto w-full cursor-crosshair select-none"
      role="img"
      aria-label="Servers over time for the rule and ScaleMind, with traffic"
      onClick={seek}
    >
      <defs>
        <clipPath id={clipId}>
          <rect x={0} y={0} width={x(shown - 1) + 2} height={height} />
        </clipPath>
        <linearGradient id="demand-fill" x1="0" y1="0" x2="0" y2="1">
          <stop offset="0" stopColor={COLORS.demand} stopOpacity="0.28" />
          <stop offset="1" stopColor={COLORS.demand} stopOpacity="0.03" />
        </linearGradient>
      </defs>
      {[0, 2, 4, 6, 8].map((v) => (
        <g key={v}>
          <line x1={PAD.left} x2={W - PAD.right} y1={yServers(v)} y2={yServers(v)} stroke={COLORS.grid} />
          <text x={PAD.left - 10} y={yServers(v) + 4} textAnchor="end" fontSize="12" fill={COLORS.text}>
            {v}
          </text>
        </g>
      ))}
      {[0, 0.25, 0.5, 0.75, 1].map((f) => (
        <text key={`d${f}`} x={W - PAD.right + 8} y={yDemand(maxDemand * f) + 4} textAnchor="start" fontSize="11" fill={COLORS.demand} opacity="0.85">
          {Math.round(maxDemand * f)}
        </text>
      ))}
      <text x={W - 8} y={PAD.top + innerH / 2} fontSize="11" fill={COLORS.demand} transform={`rotate(90 ${W - 8} ${PAD.top + innerH / 2})`} textAnchor="middle">
        requests
      </text>
      <text x={14} y={PAD.top + innerH / 2} fontSize="12" fill={COLORS.text} transform={`rotate(-90 14 ${PAD.top + innerH / 2})`} textAnchor="middle">
        servers
      </text>
      {[0, 0.25, 0.5, 0.75, 1].map((f) => (
        <text key={f} x={x((n - 1) * f)} y={height - 12} textAnchor="middle" fontSize="12" fill={COLORS.text}>
          {Math.round((n - 1) * f) + 1}
        </text>
      ))}
      <g clipPath={`url(#${clipId})`}>
        <path d={demandArea} fill="url(#demand-fill)" />
        <path d={stepLine(rule, (s) => s.instances + s.pending)} stroke={COLORS.rule} strokeWidth={1.2} strokeDasharray="3 4" fill="none" opacity={0.7} />
        <path d={stepLine(rl, (s) => s.instances + s.pending)} stroke={COLORS.rl} strokeWidth={1.2} strokeDasharray="3 4" fill="none" opacity={0.7} />
        <path d={stepLine(rule, (s) => s.instances)} stroke={COLORS.rule} strokeWidth={2.4} fill="none" />
        <path d={stepLine(rl, (s) => s.instances)} stroke={COLORS.rl} strokeWidth={2.8} fill="none" />
      </g>
      <line x1={x(shown - 1)} x2={x(shown - 1)} y1={PAD.top} y2={PAD.top + innerH} stroke="#e6edf7" strokeOpacity={0.5} />
    </svg>
  )
}

/** Response time over time for both controllers, with the SLA line. */
export function LatencyChart({ rule, rl, cursor, sla, onSeek }: Props) {
  const n = rule.trace.length
  const height = 210
  const innerW = W - PAD.left - PAD.right
  const innerH = height - PAD.top - PAD.bottom
  const cap = 1500
  const x = (i: number) => PAD.left + (n <= 1 ? 0 : (i / (n - 1)) * innerW)
  const y = (v: number) => PAD.top + innerH - (Math.min(v, cap) / cap) * innerH
  const line = (run: PolicyRun) =>
    run.trace.map((s, i) => `${i === 0 ? "M" : "L"} ${x(i)} ${y(s.latency_ms)}`).join(" ")
  const shown = Math.max(1, Math.min(cursor, n))
  const seek = (event: React.MouseEvent<SVGSVGElement>) => {
    const rect = event.currentTarget.getBoundingClientRect()
    const px = ((event.clientX - rect.left) / rect.width) * W
    const i = Math.round(((px - PAD.left) / innerW) * (n - 1))
    onSeek(Math.max(1, Math.min(n, i + 1)))
  }
  return (
    <svg
      viewBox={`0 0 ${W} ${height}`}
      className="h-auto w-full cursor-crosshair select-none"
      role="img"
      aria-label="Response time over time for the rule and ScaleMind"
      onClick={seek}
    >
      <defs>
        <clipPath id="latency-clip">
          <rect x={0} y={0} width={x(shown - 1) + 2} height={height} />
        </clipPath>
      </defs>
      {[0, 500, 1000, 1500].map((v) => (
        <g key={v}>
          <line x1={PAD.left} x2={W - PAD.right} y1={y(v)} y2={y(v)} stroke={COLORS.grid} />
          <text x={PAD.left - 10} y={y(v) + 4} textAnchor="end" fontSize="12" fill={COLORS.text}>
            {v === cap ? "1500+" : v}
          </text>
        </g>
      ))}
      <line x1={PAD.left} x2={W - PAD.right} y1={y(sla)} y2={y(sla)} stroke="#f87171" strokeDasharray="5 5" />
      <text x={W - PAD.right + 8} y={y(sla) + 4} fontSize="11" fill="#f87171">
        SLA
      </text>
      <text x={14} y={PAD.top + innerH / 2} fontSize="12" fill={COLORS.text} transform={`rotate(-90 14 ${PAD.top + innerH / 2})`} textAnchor="middle">
        latency (ms)
      </text>
      {[0, 0.25, 0.5, 0.75, 1].map((f) => (
        <text key={f} x={x((n - 1) * f)} y={height - 12} textAnchor="middle" fontSize="12" fill={COLORS.text}>
          {Math.round((n - 1) * f) + 1}
        </text>
      ))}
      <g clipPath="url(#latency-clip)">
        <path d={line(rule)} stroke={COLORS.rule} strokeWidth={2} fill="none" />
        <path d={line(rl)} stroke={COLORS.rl} strokeWidth={2.4} fill="none" />
      </g>
      <line x1={x(shown - 1)} x2={x(shown - 1)} y1={PAD.top} y2={PAD.top + innerH} stroke="#e6edf7" strokeOpacity={0.5} />
    </svg>
  )
}

export function CompareChartLegend() {
  const items: [string, string, boolean][] = [
    ["Traffic (requests per step, right scale)", COLORS.demand, false],
    ["Rule: CPU threshold", COLORS.rule, false],
    ["ScaleMind: learned policy", COLORS.rl, false],
    ["Running + starting servers", COLORS.text, true],
  ]
  return (
    <div className="flex flex-wrap gap-x-5 gap-y-1 text-xs text-muted-foreground">
      {items.map(([label, color, dashed]) => (
        <span key={label} className="inline-flex items-center gap-1.5">
          <span
            className="inline-block h-0.5 w-5"
            style={dashed ? { borderTop: `2px dashed ${color}` } : { background: color }}
          />
          {label}
        </span>
      ))}
    </div>
  )
}
