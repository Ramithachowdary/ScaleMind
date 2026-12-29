# ScaleMind RL

**Reinforcement Learning for Adaptive Cloud Autoscaling and Resource Optimization**

A tabular Q-learning agent learns when to scale a simulated cloud application up, down, or hold. It balances latency, SLA violations, dropped requests and instance cost under changing traffic, and is benchmarked against fixed provisioning and a CPU-threshold autoscaler on workloads it never saw during training. A React dashboard lets you replay workloads, watch the agent learn, and train a new agent live.

> Course project: 19AI505 Reinforcement Learning (Tech Society PBL).

---

## Contents

1. [Problem statement](#problem-statement)
2. [Why reinforcement learning](#why-reinforcement-learning)
3. [Features](#features)
4. [Architecture](#architecture)
5. [Repository structure](#repository-structure)
6. [Tech stack and why](#tech-stack-and-why)
7. [RL formulation](#rl-formulation)
8. [Algorithm and hyperparameters](#algorithm-and-hyperparameters)
9. [Simulator](#simulator)
10. [Baselines and evaluation](#baselines-and-evaluation)
11. [Results](#results)
12. [REST API](#rest-api)
13. [Dashboard](#dashboard)
14. [Demo mode and cold starts](#demo-mode-and-cold-starts)
15. [Getting started](#getting-started)
16. [Tests](#tests)
17. [Deployment](#deployment)
18. [Configuration](#configuration)
19. [Limitations and future work](#limitations-and-future-work)

---

## Problem statement

Cloud applications face traffic that rises, spikes and falls. Static provisioning has two failure modes:

- **Under-provisioning** causes long queues, slow responses (SLA violations) and dropped requests.
- **Over-provisioning** wastes money on idle instances.

Rule-based autoscalers (for example "add a server above 70% CPU") react to a single signal and need hand-tuned thresholds. The goal of this project is to learn a scaling policy from experience that makes a better trade-off between performance and cost, and to measure honestly whether it does.

## Why reinforcement learning

Scaling is a **sequential decision problem with delayed consequences**: adding an instance costs money now and pays off when a spike arrives; removing one saves money until traffic returns. There is no labelled "correct action" per situation, only a reward signal (low latency, no drops, low cost). That is the setting RL is built for. Supervised learning would need labelled optimal decisions; RL learns them by interacting with a simulator.

## Features

- **RL engine from scratch**: Gymnasium cloud simulator, six workload scenarios, handwritten tabular Q-learning (no RL library).
- **Fair benchmarking**: fixed-4, fixed-8 and threshold baselines on identical, unseen workloads (training and evaluation seeds are disjoint).
- **FastAPI service**: health, metadata, saved results, on-demand simulation and on-demand training.
- **Dashboard** (React + TypeScript): overview, side-by-side simulator with playback, training curves, benchmark explorer, and a method page that documents the design.
- **Live training**: train a fresh agent from the browser and compare it with the baselines.
- **Demo mode**: the dashboard works with no backend using bundled saved results, and switches to live automatically when the backend becomes reachable (built for free-tier cold starts).
- **No database**: trained model (`.npz`) and results (JSON/CSV) are plain files.
- **Tested**: 60 model tests, 17 API tests, strict TypeScript build.

## Architecture

```text
┌──────────────────────┐  HTTP/JSON   ┌──────────────────────┐  import   ┌───────────────────────┐
│ frontend             │ ───────────► │ backend              │ ────────► │ model (scalemind)     │
│ React + Vite + TS    │              │ FastAPI              │           │ Simulator, Q-learning │
│ static hosting       │ ◄─────────── │ loads model + results│ ◄──────── │ baselines, evaluation │
└──────────┬───────────┘              └──────────────────────┘           └───────────┬───────────┘
           │ fallback when API is asleep/offline                                     │ writes
           ▼                                                                         ▼
  public/demo/demo_results.json  ◄──── npm run sync-demo ────  model/artifacts/ (q_table.npz, results)
```

Design rules:

- **Dependencies point one way**: `frontend → backend → model`. The RL code has no web code and can be used from a notebook or CLI.
- **The backend is thin**: it loads the trained model once at startup and wraps model functions in HTTP endpoints.
- **The frontend is independent**: it only knows the API's JSON, and can be hosted statically anywhere.
- **Offline-first UI**: saved results ship with the frontend, so the app is never empty.

## Repository structure

```text
ScaleMind/
├── model/                        The RL system. Pure Python, no web code.
│   ├── scalemind/
│   │   ├── environment/          config.py, workload_generator.py, cloud_environment.py
│   │   ├── agent/                q_learning.py (agent, config, policy wrapper)
│   │   ├── baselines/            fixed.py, threshold_autoscaler.py
│   │   ├── training/             train_agent, evaluate_agent, run_experiment (CLI)
│   │   ├── utils/                metrics.py, serialization.py
│   │   └── policy.py             Interface shared by every controller
│   ├── tests/                    Mirrors the package layout (60 tests)
│   ├── artifacts/                q_table.npz and results/ (demo_results.json, CSVs)
│   └── pyproject.toml
├── backend/                      FastAPI service
│   ├── app/
│   │   ├── main.py               App factory, lifespan, CORS, GZip
│   │   ├── config.py             Environment-driven settings
│   │   ├── context.py            Loaded model + results
│   │   ├── schemas.py            Pydantic request/response models
│   │   ├── routers/              health, meta, results, simulations, training
│   │   └── services/             simulation.py, training.py
│   ├── tests/                    API tests (17 tests)
│   ├── Dockerfile
│   └── pyproject.toml
├── frontend/                     React + Vite + TypeScript dashboard
│   ├── public/demo/              demo_results.json (bundled saved results)
│   ├── scripts/sync-demo.mjs     Copies model results into public/demo
│   └── src/
│       ├── pages/                Overview, Simulator, Training, Benchmarks, Method
│       ├── components/           ui/ (shadcn-style), charts/, layout/, common/
│       ├── state/backend.tsx     Connection status, demo/live mode, cold-start polling
│       └── lib/                  api client, types, formatting, policy styles
├── render.yaml                   Backend deployment blueprint (Render, free plan)
└── README.md
```

## Tech stack and why

| Layer | Choice | Why |
| --- | --- | --- |
| RL engine | Python, NumPy, Pandas | Standard for RL; NumPy for the Q-table, Pandas for result tables and CSVs |
| Environment API | Gymnasium | The standard RL interface (`reset`/`step`, spaces, `check_env`) |
| Algorithm | Handwritten tabular Q-learning | Small discrete state space; fully transparent and explainable, which matters for a course project |
| Backend | FastAPI, Uvicorn, Pydantic v2 | Typed, fast, automatic OpenAPI docs at `/docs`, easy to host |
| Frontend | React 19, Vite, TypeScript | Fast dev/build, static output, strict types |
| Styling | Tailwind CSS v4 + shadcn-style components (Radix primitives) | Consistent professional look without a heavy UI framework |
| Charts | Recharts | Declarative charts that fit React |
| Persistence | Files (`.npz`, JSON, CSV) | No genuine need for a database; keeps hosting free and simple |
| Hosting | Static frontend + free container backend | Zero cost; cold starts handled by demo mode |

## RL formulation

**State** (discretised to 640 states = 4 × 5 × 4 × 8):

| Component | Bins |
| --- | --- |
| CPU utilisation | 4 levels (edges 0.4, 0.7, 0.9) |
| Traffic level (demand / max capacity) | 5 levels |
| Queue backlog | 4 levels |
| Instance count | 8 values (1–8) |

**Actions**: `0` scale down (−1), `1` hold, `2` scale up (+1), clipped to 1–8 instances.

**Reward** per step (negative weighted penalties):

```text
reward = -( 1.0 · latency_penalty
          + 10.0 · dropped_requests / demand
          + 1.0 · instances / max_instances
          + 0.6 · [instance count changed] )

latency_penalty = min(5, max(0, (latency − 250 ms) / 250 ms))
```

The scaling-churn weight was raised from 0.1 to 0.6 after early agents changed the fleet size far too often; poorly balanced weights teach the wrong behaviour.

**Episodes**: 200 steps per workload. Episodes end by truncation, not termination, so the learner still bootstraps from the final state.

## Algorithm and hyperparameters

```text
Q(s, a) ← Q(s, a) + α · ( r + γ · max_a' Q(s', a') − Q(s, a) )
```

| Parameter | Value |
| --- | --- |
| Learning rate α | 0.1 |
| Discount γ | 0.95 |
| Exploration ε | 1.0 → 0.05 (× 0.995 per episode) |
| Training episodes | 3000 |
| Training workloads | random scenario, traffic scale 0.5–1.5×, random start fleet, backlog in 25% of episodes |

- **ε-greedy exploration** with decay; training episodes start from a random instance count, a random traffic scale (0.5–1.5×) and, in 25% of episodes, an initial backlog, so the agent is not tuned to a single demand level.
- **Tie-breaking**: never-visited states default to *hold*, a safe fallback.
- **Reproducibility**: all workloads and agents are seeded.

## Simulator

A deliberately simple, documented model (not a measurement of any real cloud):

- Each instance processes 100 requests per step; the queue holds up to 1000 requests and anything beyond is **dropped**.
- CPU = processed / capacity. Latency = `50 ms / (1 − CPU)` (capped near saturation) + a backlog delay of 500 ms per step-worth of queue.
- A step violates the **SLA** if latency exceeds 250 ms or any request is dropped.
- Cost is 1 unit per instance per step.
- Scaling takes effect immediately (no provisioning delay, a stated limitation).
- **Six workload scenarios**: stable, traffic spike, gradual ramp-up, gradual ramp-down, repeating peaks, random walk, each with seeded random parameters.

## Baselines and evaluation

| Controller | Behaviour |
| --- | --- |
| Fixed 4 | Static mid-size fleet |
| Fixed 8 | Static peak-size fleet (the "never fail" ceiling, and expensive) |
| Threshold | +1 instance above 70% CPU, −1 below 30%, 3-step cooldown (like common cloud rules) |
| ScaleMind (Q-learning) | Learned policy |

**Protocol**: 20 unseen workloads × 6 scenarios = 120 episodes per controller. Training seeds are below 1,000,000 and evaluation seeds start at 1,000,000, so evaluation workloads are never seen in training. Every controller runs on identical workloads. Metrics are means per episode.

## Results

Overall means across all scenarios (3000 training episodes, default conditions: 200 steps, 1.0× traffic, 2 starting instances, empty queue):

| Controller | Total reward | Avg latency | SLA violations | Cost | Dropped | Scaling events |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Fixed 4 | −509.5 | 742 ms | 41.7% | **800** | 4,848 | **0.0** |
| Fixed 8 | −200.9 | 94 ms | **1.8%** | 1,600 | **0** | **0.0** |
| Threshold | −196.5 | 190 ms | **6.8%** | 1,116 | 352 | 12.4 |
| **ScaleMind (Q-learning)** | **−189.5** | 158 ms | 8.0% | 1,114 | 71 | 43.5 |

**Honest reading**:

- Best reward overall. At about the same cost as the threshold autoscaler it drops ~80% fewer requests and has ~17% lower average latency; it is ~30% cheaper than peak-size fixed provisioning.
- It is **not better on every metric**: SLA violations are slightly worse than the threshold baseline, and it changes the fleet size about three to four times as often (some of that flapping is visible in the Simulator's decision inspector).
- The agent observes queue and traffic level while the threshold baseline sees only CPU, so part of the gap reflects richer inputs, not only learning.
- Everything is measured in a simulator with the assumptions above.

Raw outputs live in `model/artifacts/results/` (`evaluation_summary.csv`, `evaluation_episodes.csv`, `training_history.csv`, `demo_results.json`).

## REST API

Interactive docs: `http://localhost:8000/docs`.

| Method | Path | Purpose |
| --- | --- | --- |
| GET | `/health` | Liveness and whether model/results are loaded (used for cold-start polling) |
| GET | `/api/v1/meta` | Scenarios, policies, simulator config, active model, available models, experiment limits |
| GET | `/api/v1/results` | Saved evaluation summary and training curve (no traces) |
| POST | `/api/v1/simulations` | Run chosen policies on one workload (`scenario`, `seed`, `intensity` 0.5–1.5, `duration` 20–500, `initial_instances` 1–8, `initial_queue` 0–1000); returns per-step traces (state, Q-values, reward breakdown) and summaries |
| POST | `/api/v1/training` | Train a fresh agent (bounded episodes), benchmark it, **save it as the latest trained model**, return curve and results |
| GET | `/api/v1/models` | Bundled model and latest trained model |
| PUT | `/api/v1/models/active` | Choose which model the simulator's Q-learning controller uses (`bundled` or `trained`) |

Trained models are stored as files under `model/artifacts/trained/` (`trained_model.npz`, `trained_model.json` with episodes, seed, hyperparameters and simulator config, and `active.json`). The bundled `q_table.npz` is never overwritten, and a saved model is ignored on startup if it was trained under a different simulator configuration.

Error handling: invalid input returns `422`, a missing model returns `503`, and a second concurrent training request returns `429` (training is serialised so a free server cannot be overloaded).

## Dashboard

| Page | What it shows |
| --- | --- |
| Overview | Headline results versus the threshold baseline, cost-versus-reliability scatter, results table |
| Simulator | Experiment lab (see below) |
| Training | Model list (bundled / trained, which is active), curves from the bundled model, hyperparameters, live training that saves a new model |
| Benchmarks | Metric selector with per-scenario bars; full metrics table by scenario |
| Method | Problem, MDP, reward, algorithm, simulator assumptions, baselines, limitations |

### Simulator workflow

1. **Choose a preset** (Traffic Spike, Overprovisioned, Queue Pressure, Periodic Traffic) or set the controls yourself: scenario, traffic intensity (0.5–1.5×), duration, workload seed, starting instances (1–8) and initial request backlog (0–queue limit). Simulator assumptions (capacity per instance, instance range, queue capacity, SLA target, cost per instance) are shown read-only: the agent was trained under exactly these.
2. **Run Experiment.** Every selected controller gets the same workload, duration and initial backlog. Threshold and ScaleMind start from the chosen instance count; Fixed-N keeps its own size. All metrics are computed by the Python simulator.
3. **Play back** with play/pause, previous/next step, reset, restart, a timeline slider and 0.5×/1×/2×/4× speed. Metric cards show incoming requests, instances, CPU, queue, response time and cost at the current step.
4. **Inspect decisions** for any controller at the current step: the discretised state observed, the three Q-values from the actual Q-table (scale down / maintain / scale up, not probabilities), the selected action, resulting instances, CPU, queue and latency, and the reward split into latency, dropped, cost and scaling penalties. Rule-based controllers show "Not applicable" for Q-values.
5. **Compare** the episode: total cost, average and P95 latency, SLA violations, dropped requests, average CPU, scaling events, total reward.

The header strip shows **Demo mode** (saved results, only the scenario can change) or **Backend simulation** (computed by the Python simulator; still a simulation, not real cloud monitoring), plus which Q-learning model is in use.

**Training to simulation**: Training → *Train live* → the new model is saved and listed → *Use in Simulator* → run custom workloads on the Simulator page with that model → compare with Fixed and Threshold.

The UI is responsive (desktop sidebar, mobile top navigation) and dark-themed.

## Demo mode and cold starts

Free-tier backends sleep when idle and can take up to a minute to wake. The dashboard handles this explicitly:

1. It loads bundled `demo_results.json` immediately, so the first paint is never blocked on the network.
2. In the background it polls `/health` (every 4 s, then every 20 s) and shows a banner while the server wakes.
3. When the backend responds it switches to **Live** automatically. You can also toggle Demo/Live manually (stored in `localStorage`).
4. If the API becomes unreachable mid-session, the app falls back to saved results instead of showing an error.

After retraining, refresh the bundled copy with `npm run sync-demo`.

## Getting started

Prerequisites: Python 3.10+, Node.js 20+.

### 1. Python environment (model + backend)

```powershell
python -m venv .venv
.\.venv\Scripts\python -m pip install -e "model[dev]" -e "backend[dev]"
```

### 2. (Optional) Retrain and re-export results

```powershell
.\.venv\Scripts\python -m scalemind.training.run_experiment            # ~3000 episodes, writes model/artifacts/
cd frontend; npm run sync-demo; cd ..                                   # refresh the dashboard's demo data
```

### 3. Run the backend

```powershell
cd backend
..\.venv\Scripts\python -m uvicorn app.main:app --port 8000
```

### 4. Run the frontend

```powershell
cd frontend
npm install
npm run dev          # http://localhost:5173
```

Open `http://localhost:5173`. With the backend running the header shows **Live backend**; without it, **Demo data**.

## Tests

```powershell
.\.venv\Scripts\python -m pytest model       # 60 passed
.\.venv\Scripts\python -m pytest backend     # 17 passed
cd frontend; npm run build                   # strict TypeScript check + production build
```

What is covered:

- **Model**: workload generator determinism, intensity scaling, initial backlog, custom duration, Gymnasium `check_env`, reward and queue mechanics, Q-learning updates, save/load, baselines, train/evaluate pipelines, metrics, serialisation.
- **Backend**: every endpoint, experiment parameters (intensity, duration, start instances, backlog) reaching every controller identically, Q-values and reward breakdown in traces, model persistence/activation/restart reload, incompatible-model rejection, validation errors (422), missing model (503), concurrent training guard (429), CORS, and a consistency test that a live simulation reproduces the saved demo trace for the same seed.
- **Frontend**: strict `tsc` type-check and production build, plus manual end-to-end checks in demo and live modes.

## Deployment

**Backend (Render, free plan)**: `render.yaml` builds `backend/Dockerfile` from the repo root. Set `SCALEMIND_CORS_ORIGINS` to your frontend's origin. The free plan sleeps when idle; the dashboard's demo mode covers the wake-up time.

```powershell
docker build -f backend/Dockerfile -t scalemind-api .
docker run -p 8000:8000 -e SCALEMIND_CORS_ORIGINS=http://localhost:5173 scalemind-api
```

**Frontend (any static host: Vercel, Netlify, Cloudflare Pages, GitHub Pages)**: root directory `frontend`, build command `npm run build`, output `dist`. Set `VITE_API_URL` to the deployed API URL at build time. Routing uses `HashRouter` and relative asset paths, so no rewrite rules are needed.

## Configuration

| Variable | Where | Default | Purpose |
| --- | --- | --- | --- |
| `VITE_API_URL` | frontend (build time) | `http://localhost:8000` | API base URL |
| `SCALEMIND_CORS_ORIGINS` | backend | `http://localhost:5173,http://127.0.0.1:5173` | Comma-separated allowed origins |
| `SCALEMIND_ARTIFACTS_DIR` | backend | `model/artifacts` | Where `q_table.npz` and results are loaded from |
| `SCALEMIND_MODELS_DIR` | backend | `model/artifacts/trained` | Where trained models and the active choice are stored |
| `SCALEMIND_MAX_TRAINING_EPISODES` | backend | `1500` | Cap for live training requests |

## Limitations and future work

- It is a simulation: no instance start-up delay, warm-up, multi-tier services or real traffic traces.
- Reward weights and bin edges were tuned lightly; other choices shift the trade-offs.
- The learned policy scales more often than the rule-based baseline; a larger churn penalty or hysteresis could reduce this.
- The threshold baseline sees only CPU; a baseline using queue length would be a stricter comparison.
- Future work: provisioning delay, DQN or SARSA variants, replaying real traffic traces, multiple seeds for confidence intervals on training.
