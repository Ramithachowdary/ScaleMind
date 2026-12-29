# Experiments log

What was tried while building this version, and why the shipped settings were chosen. Reward is the mean over the 120 held-out test episodes (6 scenarios x 20 seeds) unless stated otherwise. Higher is better.

## Settings tried

| Run | Startup delay | Episodes | Epsilon decay | Training seeds | ScaleMind reward | Rule reward | Notes |
| --- | ---: | ---: | ---: | --- | --- | --- | --- |
| A | 2 | 3,000 | 0.995 | 0, 1 | -284.13, -219.32 | -217.02 | Too few episodes for the larger state space; worse than the rule. |
| B | 1 | 3,000 | 0.995 | 0, 1 | -208.79, -217.88 | -206.02 | Delay 1, still undertrained. |
| C | 2 | 15,000 | 0.995 | 0, 1 | -202.44, -202.28 | -217.02 | Longer training fixes most of the gap. |
| D | 2 | 30,000 | 0.995 | 0 to 4 | -195.49, -203.20, -199.98, -203.20, -194.13 | -217.02 | All 5 seeds beat the rule. |
| E | 2 | 30,000 | 0.9997 | 0 to 4 | -190.73, -194.65, -208.92, -198.20, -199.45 | -217.02 | Slower exploration decay. Best validation scores. Chosen. |
| F | 2 | 50,000 | 0.9998 | 0 to 3 (partial) | -193.68, -192.67, -197.59, -189.83 | -217.02 | No clear gain over E; one seed lost badly on the Wikipedia day (-405.1). Stopped. |

Runs A to F used training workload seeds below 1,000,000, which could overlap the validation range. The final pipeline restricts training workload seeds to below 400,000, so its numbers differ slightly from run E.

## Final pipeline

| Training seed | Validation reward | Test reward | Wikipedia day reward |
| ---: | ---: | ---: | ---: |
| 0 | -202.05 | -196.04 | -274.4 |
| 1 | -214.57 | -204.98 | -496.1 |
| 2 | -200.96 | -200.25 | -264.3 |
| 3 | -192.07 | -190.14 | -241.0 |
| 4 | -196.25 | -191.42 | -420.3 |

Test reward is the mean over the 120 synthetic test episodes. Rule on the Wikipedia day: -336.6. Seed 3 had the best validation reward and is shipped. The choice was made on validation only; the Wikipedia day was not used to choose the model.

## Other decisions

- Startup delay 2 was kept because it is the realistic case the story is about, and with enough training ScaleMind beats the rule overall.
- Reward weights were not changed.
- The trend threshold (8% change per step) and the booting-server count (0, 1, 2+) were chosen to keep the state space at 5,760 states.
- Initial CPU now includes queued requests, so a backlog present at the start is visible to every controller before the first decision.
