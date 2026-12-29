import type {
  Meta,
  ModelSummary,
  Results,
  SimulationRequest,
  SimulationResult,
  TrainingRequest,
  TrainingResult,
} from "./types"

export const API_URL: string = (
  (import.meta.env.VITE_API_URL as string | undefined) ?? "http://localhost:8000"
).replace(/\/$/, "")

/** The server answered, but with an error status. */
export class ApiError extends Error {
  status: number

  constructor(status: number, message: string) {
    super(message)
    this.name = "ApiError"
    this.status = status
  }
}

/** The server could not be reached (offline, cold-starting, CORS, timeout). */
export class NetworkError extends Error {
  constructor(message: string) {
    super(message)
    this.name = "NetworkError"
  }
}

async function request<T>(path: string, init?: RequestInit, timeoutMs = 15000): Promise<T> {
  const controller = new AbortController()
  const timer = setTimeout(() => controller.abort(), timeoutMs)
  let response: Response
  try {
    response = await fetch(`${API_URL}${path}`, { ...init, signal: controller.signal })
  } catch {
    throw new NetworkError(`Could not reach the ScaleMind API at ${API_URL}.`)
  } finally {
    clearTimeout(timer)
  }
  if (!response.ok) {
    let detail = response.statusText
    try {
      const body = (await response.json()) as { detail?: unknown }
      if (typeof body.detail === "string") detail = body.detail
      else if (Array.isArray(body.detail)) detail = "Invalid request."
    } catch {
      /* keep statusText */
    }
    throw new ApiError(response.status, detail)
  }
  return (await response.json()) as T
}

function send<T>(method: "POST" | "PUT", path: string, body: unknown, timeoutMs?: number): Promise<T> {
  return request<T>(
    path,
    { method, headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) },
    timeoutMs
  )
}

const post = <T>(path: string, body: unknown, timeoutMs?: number) => send<T>("POST", path, body, timeoutMs)

export const api = {
  health: () => request<{ status: string; model_loaded: boolean }>("/health", undefined, 5000),
  meta: () => request<Meta>("/api/v1/meta"),
  results: () => request<Results>("/api/v1/results"),
  simulate: (body: SimulationRequest) => post<SimulationResult>("/api/v1/simulations", body),
  train: (body: TrainingRequest) => post<TrainingResult>("/api/v1/training", body, 180000),
  activateModel: (model: ModelSummary["id"]) =>
    send<ModelSummary>("PUT", "/api/v1/models/active", { model }),
}
