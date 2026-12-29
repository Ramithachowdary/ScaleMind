# ScaleMind

**Rules react late. RL learns to scale early.**

ScaleMind is an autoscaling advisor. It learns, with reinforcement learning, when to add or remove servers for a cloud application, and it shows that learned policy side by side with the CPU-threshold rule that most autoscalers use. New servers take time to start, so a rule that waits until servers are already busy reacts late. ScaleMind learns to request servers when traffic starts rising.

The project has three parts: a Python simulation and Q-learning engine, a small FastAPI service, and a one-page React app that runs live against the API or offline from saved results.

---

## The problem

Traffic changes. Too few servers means slow responses, SLA misses and dropped requests. Too many servers wastes money. Real servers also need time to boot, so the moment to add capacity is before the rush, not after it.

A threshold rule ("add a server when CPU is above 70%, remove one below 30%") only looks at current CPU. It cannot see that traffic is rising, and it cannot account for servers that are still starting. Reinforcement learning can learn both from experience, because the reward tells it which sequences of decisions worked.

## Features

- **Rule vs RL comparison**: pick a traffic pattern and watch the threshold rule and ScaleMind run on exactly the same traffic.
- **Realistic startup delay**: a requested server serves traffic only after 2 steps. Scale-down is immediate. Every controller faces the same delay.
- **Traffic trend signal**: the agent sees whether traffic is falling, flat or rising, plus how many servers are still starting.
- **Plain-language explanations**: every ScaleMind decision comes with a sentence such as "Traffic rising, CPU 62% on 4 servers. ScaleMind requested a server early, because a new server takes 2 steps to start."
- **Verdict cards**: faster responses, fewer dropped requests, lower server cost and fewer SLA misses, with the winner marked for that run.
- **Real traffic**: one day of English Wikipedia page views, used only for testing.
- **Honest evaluation**: 5 training seeds, model chosen on validation workloads, results on held-out test workloads, reported as mean ± std.
- **Offline demo mode**: the app works without the backend using bundled results, and labels itself "Demo mode" or "Live backend" correctly.
- **Explainable model**: tabular Q-learning written from scratch, so every decision is a lookup in a table.

## How it works

1. **Watches traffic.** Each step the agent observes CPU, traffic level, queued requests, running servers, the traffic trend and the number of servers still starting.
2. **Learns by trial and reward.** It explores scaling decisions in the simulator. Decisions that lead to low latency, few dropped requests and low cost get higher Q-values.
3. **Scales early.** Because a new server takes 2 steps to start, the learned policy requests servers when traffic starts rising instead of waiting for CPU to cross a threshold.

### Reinforcement learning setup

| Part | Definition |
| --- | --- |
| State | (CPU level: 4, traffic level: 5, queue level: 4, running servers: 8, trend: 3, starting servers: 3) = 5,760 states |
| Actions | scale down (-1), maintain, scale up (+1); fleet size stays between 1 and 8 |
| Startup delay | a scale-up request becomes a starting server and joins the fleet 2 steps later; scaling down cancels a starting server first, otherwise removes a running one |
| Trend | falling, flat or rising, from the relative change in demand since the previous step (threshold 8%) |
| Reward | -(latency penalty + 10 x dropped share + cost + 0.6 x scaling action) |
| Cost | running and starting servers are both billed |
| Algorithm | tabular Q-learning, alpha 0.1, gamma 0.95, epsilon from 1.0 to 0.05 with decay 0.9997 per episode, 30,000 episodes |

The reward weights are unchanged from the previous version. The scaling penalty discourages flapping; it is small compared with the latency and drop penalties, so ScaleMind still changes the fleet more often than the rule (see Limitations).

### Baselines

- **Rule**: CPU threshold autoscaler, scale up above 70% CPU, scale down below 30%, 3-step cooldown.
- **Fixed 4** and **Fixed 8**: static fleets.

## Results

All numbers come from the committed artifacts, produced by `python -m scalemind.training.run_experiment`.

Protocol: 5 agents trained with seeds 0 to 4. Each is scored on validation workloads (seeds 500,000 to 500,019 per scenario). The agent with the best validation reward (seed 3) is shipped. Final numbers use held-out test workloads (seeds 1,000,000 to 1,000,019 per scenario, 20 per scenario) and one real Wikipedia day. Training workloads use seeds below 400,000, so the three ranges do not overlap.

Reward is higher (closer to zero) when better.

### Overall, synthetic scenarios (shipped model, mean over 120 test episodes)

| Policy | Reward | Avg latency (ms) | P95 latency (ms) | SLA misses | Cost | Dropped requests | Scaling actions |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Fixed 4 | -509.46 | 742.18 | 1796.11 | 41.68% | 800.00 | 4848.12 | 0.00 |
| Fixed 8 | -200.93 | 94.18 | 172.61 | 1.77% | 1600.00 | 0.00 | 0.00 |
| Rule (threshold) | -217.02 | 221.80 | 1038.73 | 9.61% | 1116.04 | 604.14 | 12.48 |
| ScaleMind (shipped) | -190.14 | 161.91 | 474.70 | 8.43% | 1188.28 | 146.83 | 19.70 |
| ScaleMind (5 training seeds, mean ± std) | -196.57 ± 6.17 | 164.88 ± 4.18 | 516.97 ± 46.85 | 8.25% ± 0.48 | 1211.36 ± 42.34 | 196.39 ± 96.07 | 21.58 ± 7.33 |

### Per scenario (reward)

| Traffic | Fixed 4 | Fixed 8 | Rule | ScaleMind shipped | ScaleMind 5 seeds (mean ± std) | Better of rule / ScaleMind |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| Flat traffic (stable) | -107.03 | -200.00 | -144.20 | -166.44 | -171.12 ± 6.95 | Rule |
| Traffic spike | -366.14 | -202.88 | -232.14 | -177.42 | -185.81 ± 14.91 | ScaleMind |
| Gradual rise (ramp up) | -676.67 | -201.04 | -144.07 | -166.59 | -169.47 ± 5.10 | Rule |
| Gradual fall (ramp down) | -788.87 | -200.74 | -325.25 | -238.26 | -243.57 ± 11.06 | ScaleMind |
| Daily wave (periodic) | -727.98 | -200.84 | -245.79 | -200.50 | -215.51 ± 13.09 | ScaleMind |
| Unpredictable (random) | -390.05 | -200.07 | -210.65 | -191.64 | -193.91 ± 3.86 | ScaleMind |
| Real Wikipedia day | -1436.94 | -205.61 | -336.57 | -240.95 | -339.21 ± 112.52 | ScaleMind for the shipped model; about tied across seeds |

Head to head, the shipped model beats the rule on reward in 76 of 120 test episodes: spike 20/20, gradual fall 20/20, daily wave 17/20, unpredictable 16/20, flat traffic 3/20, gradual rise 0/20.

### Real Wikipedia day

| Policy | Reward | Avg latency (ms) | P95 latency (ms) | SLA misses | Cost | Dropped requests |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Fixed 4 | -1436.94 | 2007.96 | 2250.00 | 100.0% | 800 | 22881.7 |
| Fixed 8 | -205.61 | 166.61 | 299.11 | 19.5% | 1600 | 0.0 |
| Rule | -336.57 | 374.75 | 2000.00 | 31.0% | 1540 | 1302.8 |
| ScaleMind (shipped) | -240.95 | 290.57 | 810.87 | 32.5% | 1403 | 26.5 |
| ScaleMind (5 seeds, mean ± std) | -339.21 ± 112.52 | 467.92 ± 244.38 | 2215.85 ± 2172.67 | 38.3% ± 7.0 | 1393.6 ± 42.3 | 2136.9 ± 3697.2 |

The shipped model beats the rule on the Wikipedia day, with far fewer dropped requests (26.5 vs 1302.8) and lower latency. Across the 5 training seeds the result is mixed: seeds 0, 2 and 3 beat the rule, seeds 1 and 4 lose to it, and the average (-339.21) is about the same as the rule (-336.57). Fixed 8 scores -205.61 on this day, better than both, by always running the maximum fleet at a higher cost.

### Compared with the previous version

| Version | Environment | ScaleMind reward | Rule reward | ScaleMind lead |
| --- | --- | ---: | ---: | ---: |
| Review 1 (a5e1776) | instant scaling, 1 training seed | -170.48 | -196.46 | 25.98 |
| Previous main (1185934) | instant scaling, 1 training seed | -189.50 | -196.46 | 6.96 |
| This version, shipped model | 2-step startup delay, trend signal, chosen by validation | -190.14 | -217.02 | 26.88 |
| This version, 5 training seeds | same | -196.57 ± 6.17 | -217.02 | 20.45 |

The environments differ, so absolute rewards are not directly comparable across versions. The fairest comparison within each version is ScaleMind against the rule in the same environment. In the previous main version ScaleMind had a worse SLA miss rate than the rule (7.98% vs 6.83%). In this version the shipped model has a slightly better SLA miss rate (8.43% vs 9.61%), and the 5-seed average is 8.25%.

## What's new since Review 1

- **Server startup delay**: new servers take 2 steps to start, so reacting late is punished the way it is in a real cloud.
- **Traffic trend signal**: the agent sees if traffic is rising or falling, so it can scale ahead of a rush.
- **Real Wikipedia day**: a real traffic trace is used as a held-out test, answering the question of real data.
- **5 training seeds with validation-based model selection**: results no longer depend on one lucky seed.
- **Plain-language explanations**: every ScaleMind decision is explained in one sentence.
- **One-page product UI**: pattern picker, side-by-side playback, verdict cards, results table and limitations.
- **Simpler codebase**: live training, experiment controls, extra pages and unused components were removed.
- **Robust backend**: a corrupt model or results file no longer stops the server, and preview port 4173 is allowed by CORS.
- **Project hygiene**: README for all operating systems, MIT license, author credit and GitHub Actions CI.

## Architecture

```text
frontend (React + Vite + TS)  --HTTP/JSON-->  backend (FastAPI)  --imports-->  model (scalemind)
        |                                         |
        +-- demo mode: public/demo/demo_results.json <--+-- model/artifacts (q_table.npz, results)
```

## Project structure

```text
ScaleMind/
├── model/
│   ├── scalemind/
│   │   ├── environment/      simulator: startup delay, trend signal, workloads
│   │   ├── agent/            tabular Q-learning (the model code)
│   │   ├── baselines/        fixed fleets and the CPU threshold rule
│   │   ├── data/             Wikipedia page views (raw JSON) and loader
│   │   ├── training/         train, evaluate, run_experiment (single command)
│   │   ├── explain.py        plain-language explanations
│   │   └── utils/            metrics and trace serialization
│   ├── artifacts/            q_table.npz (the trained model) and results/
│   └── tests/
├── backend/                  FastAPI: health, meta, results, demo, compare
├── frontend/                 React app, one page
├── docs/                     EXPERIMENTS.md, WHATS_NEW.md
├── .github/workflows/ci.yml
├── LICENSE
└── README.md
```

**Where the model is:** the trained table is `model/artifacts/q_table.npz`. The Q-learning code is `model/scalemind/agent/q_learning.py`.

## Quickstart

Requirements: Python 3.10 or newer, Node.js 20 or newer.

### macOS / Linux

```bash
git clone -b feature/rl-core https://github.com/Ramithachowdary/ScaleMind.git
cd ScaleMind
python3 -m venv .venv
source .venv/bin/activate
pip install -e "./model[dev]" -e "./backend[dev]"

# backend, terminal 1
cd backend
uvicorn app.main:app --reload --port 8000

# frontend, terminal 2
cd frontend
npm install
npm run dev
```

### Windows (PowerShell)

```powershell
git clone -b feature/rl-core https://github.com/Ramithachowdary/ScaleMind.git
cd ScaleMind
py -m venv .venv
.venv\Scripts\Activate.ps1
pip install -e ".\model[dev]" -e ".\backend[dev]"

# backend, terminal 1
cd backend
uvicorn app.main:app --reload --port 8000

# frontend, terminal 2
cd frontend
npm install
npm run dev
```

Open http://localhost:5173. The app shows "Live backend" when the API is reachable and "Demo mode" when it is not. Demo mode also works by running only the frontend.

### Retrain and evaluate

```bash
cd model
python -m scalemind.training.run_experiment
cd ../frontend
npm run sync-demo
```

This trains seeds 0 to 4, selects the model on validation workloads, evaluates on the test workloads and the Wikipedia day, and rewrites `model/artifacts`. It takes about 10 minutes on a laptop CPU.

### Tests

```bash
cd model && python -m pytest -q
cd ../backend && python -m pytest -q
cd ../frontend && npm run build
```

## API

| Method | Path | Purpose |
| --- | --- | --- |
| GET | /health | status ("ok" or "degraded"), whether the model and results loaded, and any load errors |
| GET | /api/v1/meta | traffic patterns, simulator settings, model info |
| GET | /api/v1/results | saved evaluation results without per-step traces |
| GET | /api/v1/demo | saved results including the per-step comparisons |
| POST | /api/v1/compare | run policies on one pattern: `{"pattern": "spike", "seed": 1000000, "policies": ["threshold", "q_learning"]}` |

Patterns: `spike`, `periodic`, `ramp_up`, `ramp_down`, `stable`, `random`, `wikipedia`. Policies: `threshold`, `q_learning`, `fixed_4`, `fixed_8`.

CORS allows http://localhost:5173, http://127.0.0.1:5173, http://localhost:4173 and http://127.0.0.1:4173 by default. Override with `SCALEMIND_CORS_ORIGINS`.

## Data source

Real traffic: Wikimedia REST API, page views of English Wikipedia, all access, user agents, hourly, 1 December 2026 (UTC).
https://wikimedia.org/api/rest_v1/metrics/pageviews/aggregate/en.wikipedia/all-access/user/hourly/2026120100/2026120123

The raw response is stored in `model/scalemind/data/wikipedia_pageviews_2026-12-01.json`. The 24 hourly counts are linearly interpolated to 200 steps. The busiest hour is mapped to the simulator peak demand (680 requests per step), and every hour is scaled by the same factor, so the shape is preserved. The trace is never used for training.

## Limitations

- The simulator is simplified: one service, identical servers, no network or multi-tier effects.
- On flat traffic and gradual rise the rule scores better. There is little to anticipate, and ScaleMind tends to keep more servers and change them more often.
- ScaleMind changes the fleet more often than the rule (19.70 vs 12.48 actions per episode for the shipped model).
- ScaleMind spends more on servers than the rule (1188 vs 1116 per episode) in exchange for lower latency and fewer dropped requests.
- The Wikipedia result depends on the training seed: the shipped model wins, but the 5-seed average is about the same as the rule.
- The Wikipedia trace is a page-view shape rescaled to the simulator, not a measured cloud workload.
- Results depend on reward weights, which are design choices.

## Roadmap

- SARSA and DQN variants of the agent.
- Short-term traffic forecasting as an extra input.
- A Kubernetes Horizontal Pod Autoscaler comparison on a real cluster.
- More real traces, including several days and other sites.

## License

MIT License. Copyright (c) 2026 Ramitha Chowdary S.

---

Author: Ramitha Chowdary S.
