# What's new in ScaleMind

## What's new since Review 1

| Addition | Why it matters |
| --- | --- |
| Server startup delay (2 steps) | Real servers take time to boot, so a rule that reacts late is penalised. |
| Traffic trend in the state (falling, flat, rising) | Lets the agent scale before the rush instead of after CPU is high. |
| Starting-server count in the state | The agent knows capacity is already on the way and avoids over-ordering. |
| Real Wikipedia day | Tests the policy on real traffic it never trained on. |
| 5 training seeds, validation-based selection | Shows the result is not a single lucky seed. |
| Plain-language explanations | Makes each RL decision easy to explain in a viva. |
| One-page product UI with verdict cards | Easier to present: pick traffic, press play, read the verdict. |
| Simpler codebase | Fewer pages, endpoints and controls to explain. |
| Bug fixes | Corrupt files no longer stop the server, CORS allows preview, labels are accurate. |
| README, license, CI | The repository is complete and checks itself on GitHub. |

## Every change

### Model
- `environment/cloud_environment.py`: startup delay with a boot queue, immediate scale-down that cancels starting servers first, billing of starting servers, trend classification, new observation of 6 values, validation of custom workloads, initial CPU includes queued requests.
- `environment/config.py`: `startup_delay`, `trend_threshold`, larger state shape, corrected comment about the scaling penalty.
- `data/wikipedia.py` and raw JSON: real trace loader and documented scaling.
- `explain.py`: explanations for each learned decision.
- `training/train_agent.py`: training workload seeds limited to below 400,000.
- `training/evaluate_agent.py`: test seeds fixed at 1,000,000+, custom workload support, explanations recorded for the learned policy.
- `training/run_experiment.py`: trains seeds 0 to 4, selects on validation, evaluates test and Wikipedia, writes seed summary and dashboard comparisons.
- New artifacts: retrained model and results, `seed_summary.csv`.

### Backend
- New `POST /api/v1/compare` and `GET /api/v1/demo`.
- Removed live training, model switching and the old simulations endpoint.
- Corrupt or incompatible model and malformed results are reported instead of crashing startup.
- CORS default includes ports 5173 and 4173.

### Frontend
- Replaced five pages with one page: pattern chips, playback, charts, verdict cards, explanation panel, how it works, results, limitations.
- Accurate Live backend / Demo mode label.
- Removed unused components and dependencies.

### Repository
- README rewritten, LICENSE (MIT), GitHub Actions CI, docs.
