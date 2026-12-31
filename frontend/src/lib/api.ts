import type { CompareResponse, Health, Results } from "./types"

export const API_URL: string = (
  (import.meta.env.VITE_API_URL as string | undefined) ?? "http://localhost:8000"
).replace(/\/$/, "")

async function request<T>(path: string, init?: RequestInit, timeoutMs = 10000): Promise<T> {
  const controller = new AbortController()
  const timer = setTimeout(() => controller.abort(), timeoutMs)
  let response: Response
  try {
    response = await fetch(`${API_URL}${path}`, { ...init, signal: controller.signal })
  } catch {
    throw new Error(`Could not reach the ScaleMind API at ${API_URL}.`)
  } finally {
    clearTimeout(timer)
  }
  if (!response.ok) {
    let detail = response.statusText
    try {
      const body = (await response.json()) as { detail?: unknown }
      if (typeof body.detail === "string") detail = body.detail
    } catch {
      /* keep statusText */
    }
    throw new Error(detail)
  }
  return (await response.json()) as T
}

export const api = {
  health: () => request<Health>("/health", undefined, 4000),
  results: () => request<Results>("/api/v1/demo"),
  compare: (pattern: string, seed?: number) =>
    request<CompareResponse>("/api/v1/compare", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        pattern,
        ...(seed !== undefined ? { seed } : {}),
        policies: ["threshold", "q_learning", "fixed_4", "fixed_8"],
      }),
    }),
  compareCustom: (traffic: number[]) =>
    request<CompareResponse>("/api/v1/compare", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        pattern: "custom",
        traffic,
        policies: ["threshold", "q_learning", "fixed_4", "fixed_8"],
      }),
    }),
}

export async function loadBundledResults(): Promise<Results> {
  const response = await fetch(`${import.meta.env.BASE_URL}demo/demo_results.json`)
  if (!response.ok) throw new Error(`Bundled results failed to load (HTTP ${response.status}).`)
  return (await response.json()) as Results
}
