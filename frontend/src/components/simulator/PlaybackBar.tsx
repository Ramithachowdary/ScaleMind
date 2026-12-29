import { ChevronLeft, ChevronRight, Pause, Play, RotateCcw, SkipBack } from "lucide-react"

import { Button } from "@/components/ui/button"
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from "@/components/ui/select"
import { Slider } from "@/components/ui/slider"

export const SPEEDS = [0.5, 1, 2, 4] as const
export type Speed = (typeof SPEEDS)[number]

export function PlaybackBar({
  step,
  total,
  playing,
  speed,
  onTogglePlay,
  onReset,
  onRestart,
  onStepBy,
  onSeek,
  onSpeed,
}: {
  /** Current step, 1-based. */
  step: number
  total: number
  playing: boolean
  speed: Speed
  onTogglePlay: () => void
  onReset: () => void
  onRestart: () => void
  onStepBy: (delta: number) => void
  onSeek: (step: number) => void
  onSpeed: (speed: Speed) => void
}) {
  return (
    <div className="flex flex-wrap items-center gap-x-4 gap-y-3 rounded-xl border bg-card px-4 py-3">
      <div className="flex items-center gap-1">
        <Button size="icon" variant="secondary" aria-label={playing ? "Pause" : "Play"} onClick={onTogglePlay}>
          {playing ? <Pause /> : <Play />}
        </Button>
        <Button size="icon" variant="ghost" aria-label="Previous step" disabled={step <= 1} onClick={() => onStepBy(-1)}>
          <ChevronLeft />
        </Button>
        <Button size="icon" variant="ghost" aria-label="Next step" disabled={step >= total} onClick={() => onStepBy(1)}>
          <ChevronRight />
        </Button>
        <Button size="icon" variant="ghost" aria-label="Reset to first step" onClick={onReset}>
          <SkipBack />
        </Button>
        <Button size="icon" variant="ghost" aria-label="Restart playback" onClick={onRestart}>
          <RotateCcw />
        </Button>
      </div>
      <Slider
        aria-label="Timeline"
        className="min-w-40 flex-1"
        min={1}
        max={total}
        step={1}
        value={[step]}
        onValueChange={([value]) => onSeek(value)}
      />
      <div className="tabular w-28 text-right text-xs text-muted-foreground">
        Step {step} / {total}
      </div>
      <Select value={String(speed)} onValueChange={(value) => onSpeed(Number(value) as Speed)}>
        <SelectTrigger aria-label="Playback speed" className="w-24">
          <SelectValue />
        </SelectTrigger>
        <SelectContent>
          {SPEEDS.map((value) => (
            <SelectItem key={value} value={String(value)}>
              {value}×
            </SelectItem>
          ))}
        </SelectContent>
      </Select>
    </div>
  )
}
