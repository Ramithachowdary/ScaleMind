import {
  createContext,
  useCallback,
  useContext,
  useEffect,
  useMemo,
  useState,
  type ReactNode,
} from "react"

import { ApiError, NetworkError, api } from "@/lib/api"
import type { Meta, Results } from "@/lib/types"

/**
 * Connection + data state.
 *
 * The bundled demo results load immediately, so the UI is useful from the first
 * paint. In the background we poll the API's /health endpoint (free hosting can
 * take ~a minute to cold-start); once it answers, live mode becomes available
 * and results come from the server.
 */

export type ConnectionStatus = "checking" | "waking" | "online"
export type DataMode = "live" | "demo"

interface BackendValue {
  status: ConnectionStatus
  mode: DataMode
  preferLive: boolean
  setPreferLive: (value: boolean) => void
  /** Results for the active mode (live from the API, otherwise bundled demo). */
  results: Results | null
  /** Bundled demo results (always includes per-step traces). */
  demo: Results | null
  meta: Meta | null
  /** Re-fetch /meta (e.g. after training or activating a model). */
  refreshMeta: () => Promise<void>
  secondsWaiting: number
  retryNow: () => void
  reportOffline: () => void
  loadError: string | null
}

const BackendContext = createContext<BackendValue | null>(null)

const PREFERENCE_KEY = "scalemind.mode"
const FAST_RETRY_MS = 4000
const SLOW_RETRY_MS = 20000
const FAST_ATTEMPTS = 15

function readPreference(): boolean {
  try {
    return localStorage.getItem(PREFERENCE_KEY) !== "demo"
  } catch {
    return true
  }
}

export function BackendProvider({ children }: { children: ReactNode }) {
  const [demo, setDemo] = useState<Results | null>(null)
  const [live, setLive] = useState<Results | null>(null)
  const [meta, setMeta] = useState<Meta | null>(null)
  const [status, setStatus] = useState<ConnectionStatus>("checking")
  const [pollKey, setPollKey] = useState(0)
  const [preferLive, setPreferLiveState] = useState(readPreference)
  const [waitingSince, setWaitingSince] = useState<number | null>(null)
  const [now, setNow] = useState(() => Date.now())
  const [loadError, setLoadError] = useState<string | null>(null)

  // Bundled demo results: always available, no backend needed.
  useEffect(() => {
    let cancelled = false
    fetch(`${import.meta.env.BASE_URL}demo/demo_results.json`)
      .then((response) => {
        if (!response.ok) throw new Error(`HTTP ${response.status}`)
        return response.json() as Promise<Results>
      })
      .then((data) => {
        if (!cancelled) setDemo(data)
      })
      .catch(() => {
        if (!cancelled) setLoadError("Could not load the bundled demo results.")
      })
    return () => {
      cancelled = true
    }
  }, [])

  // Poll /health until the backend answers (handles free-tier cold starts).
  useEffect(() => {
    let cancelled = false
    let timer: number | undefined
    let attempt = 0

    const check = async () => {
      try {
        await api.health()
        if (cancelled) return
        setStatus("online")
        setWaitingSince(null)
      } catch {
        if (cancelled) return
        attempt += 1
        setStatus("waking")
        setWaitingSince((since) => since ?? Date.now())
        timer = window.setTimeout(check, attempt < FAST_ATTEMPTS ? FAST_RETRY_MS : SLOW_RETRY_MS)
      }
    }
    void check()
    return () => {
      cancelled = true
      window.clearTimeout(timer)
    }
  }, [pollKey])

  // Tick once a second while waiting so the banner can show elapsed time.
  useEffect(() => {
    if (waitingSince === null) return
    const id = window.setInterval(() => setNow(Date.now()), 1000)
    return () => window.clearInterval(id)
  }, [waitingSince])

  const reportOffline = useCallback(() => {
    setStatus("waking")
    setLive(null)
    setWaitingSince((since) => since ?? Date.now())
    setPollKey((key) => key + 1)
  }, [])

  const retryNow = useCallback(() => {
    setStatus("checking")
    setPollKey((key) => key + 1)
  }, [])

  // Fetch live meta + results once the backend is reachable.
  useEffect(() => {
    if (status !== "online" || !preferLive || live) return
    let cancelled = false
    Promise.all([api.meta(), api.results()])
      .then(([metaData, resultsData]) => {
        if (cancelled) return
        setMeta(metaData)
        setLive(resultsData)
      })
      .catch((error: unknown) => {
        if (cancelled) return
        if (error instanceof NetworkError) reportOffline()
        else if (error instanceof ApiError && error.status === 404) {
          // Server is up but has no saved results: keep showing the demo data.
          api.meta().then(setMeta).catch(() => undefined)
        }
      })
    return () => {
      cancelled = true
    }
  }, [status, preferLive, live, reportOffline])

  const refreshMeta = useCallback(async () => {
    try {
      setMeta(await api.meta())
    } catch (error) {
      if (error instanceof NetworkError) reportOffline()
      throw error
    }
  }, [reportOffline])

  const setPreferLive = useCallback((value: boolean) => {
    setPreferLiveState(value)
    try {
      localStorage.setItem(PREFERENCE_KEY, value ? "live" : "demo")
    } catch {
      /* storage unavailable: preference lasts for this session only */
    }
  }, [])

  const mode: DataMode = status === "online" && preferLive ? "live" : "demo"
  const secondsWaiting = waitingSince === null ? 0 : Math.round((now - waitingSince) / 1000)

  const value = useMemo<BackendValue>(
    () => ({
      status,
      mode,
      preferLive,
      setPreferLive,
      results: mode === "live" && live ? live : demo,
      demo,
      meta,
      refreshMeta,
      secondsWaiting,
      retryNow,
      reportOffline,
      loadError,
    }),
    [status, mode, preferLive, setPreferLive, live, demo, meta, refreshMeta, secondsWaiting, retryNow, reportOffline, loadError]
  )

  return <BackendContext.Provider value={value}>{children}</BackendContext.Provider>
}

// eslint-disable-next-line react-refresh/only-export-components
export function useBackend(): BackendValue {
  const value = useContext(BackendContext)
  if (!value) throw new Error("useBackend must be used inside <BackendProvider>.")
  return value
}
