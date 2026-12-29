// Copies the saved evaluation results into the frontend so demo mode works without a backend.
// Run after retraining: npm run sync-demo
import { copyFileSync, mkdirSync } from "node:fs"
import { dirname, resolve } from "node:path"
import { fileURLToPath } from "node:url"

const root = resolve(dirname(fileURLToPath(import.meta.url)), "..", "..")
const source = resolve(root, "model", "artifacts", "results", "demo_results.json")
const target = resolve(root, "frontend", "public", "demo", "demo_results.json")

mkdirSync(dirname(target), { recursive: true })
copyFileSync(source, target)
console.log(`Copied ${source} -> ${target}`)
