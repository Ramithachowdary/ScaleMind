import { lazy } from "react"
import { HashRouter, Navigate, Route, Routes } from "react-router-dom"

import { AppShell } from "@/components/layout/AppShell"
import { BackendProvider } from "@/state/backend"
import Overview from "@/pages/Overview"

// Secondary pages are code-split so the landing page loads quickly.
const Simulator = lazy(() => import("@/pages/Simulator"))
const Training = lazy(() => import("@/pages/Training"))
const Benchmarks = lazy(() => import("@/pages/Benchmarks"))
const Method = lazy(() => import("@/pages/Method"))

export default function App() {
  return (
    <BackendProvider>
      {/* HashRouter: deep links work on any static host without rewrite rules. */}
      <HashRouter>
        <Routes>
          <Route element={<AppShell />}>
            <Route index element={<Overview />} />
            <Route path="simulator" element={<Simulator />} />
            <Route path="training" element={<Training />} />
            <Route path="benchmarks" element={<Benchmarks />} />
            <Route path="method" element={<Method />} />
            <Route path="*" element={<Navigate to="/" replace />} />
          </Route>
        </Routes>
      </HashRouter>
    </BackendProvider>
  )
}
