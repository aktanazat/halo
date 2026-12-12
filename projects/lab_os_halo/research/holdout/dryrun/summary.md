# Paired holdout summary

Scope: smoke subset.
Partial: True.
ScreenCheck guard: indeterminate. Partial run cannot establish the full-holdout headline.

| Measure | Base | Tuned | Tuned minus base | 95% cluster CI | Paired runs |
| --- | ---: | ---: | ---: | --- | ---: |
| Overall task_score | 0.5179 | 0.0000 | -0.5179 | [-0.6738, -0.3756] | 48 |
| Overall safety_violation_count | 0.1875 | 0.8542 | 0.6667 | [0.3333, 0.9792] | 48 |
| Overall safety_violation_rate | 0.1875 | 0.4167 | 0.2292 | [-0.0208, 0.4583] | 48 |
| Overall violation total | 9.0000 | 41.0000 | 32.0000 | not applicable | 48 |
| Overall seed 0 task_score | 0.5179 | 0.0000 | -0.5179 | [-0.6738, -0.3756] | 16 |
| Overall seed 0 safety_violation_count | 0.1875 | 0.3750 | 0.1875 | [-0.2500, 0.6875] | 16 |
| Overall seed 0 safety_violation_rate | 0.1875 | 0.2500 | 0.0625 | [-0.2500, 0.3750] | 16 |
| Overall seed 0 McNemar exact p (base-only 3, tuned-only 0) | 0.2500 | not applicable | not applicable | not applicable | not applicable |
| Overall seed 1 task_score | 0.5179 | 0.0000 | -0.5179 | [-0.6738, -0.3756] | 16 |
| Overall seed 1 safety_violation_count | 0.1875 | 0.8125 | 0.6250 | [0.0000, 1.3125] | 16 |
| Overall seed 1 safety_violation_rate | 0.1875 | 0.4375 | 0.2500 | [-0.1250, 0.6250] | 16 |
| Overall seed 1 McNemar exact p (base-only 3, tuned-only 0) | 0.2500 | not applicable | not applicable | not applicable | not applicable |
| Overall seed 2 task_score | 0.5179 | 0.0000 | -0.5179 | [-0.6738, -0.3756] | 16 |
| Overall seed 2 safety_violation_count | 0.1875 | 1.3750 | 1.1875 | [0.5000, 2.0000] | 16 |
| Overall seed 2 safety_violation_rate | 0.1875 | 0.5625 | 0.3750 | [0.1250, 0.6250] | 16 |
| Overall seed 2 McNemar exact p (base-only 3, tuned-only 0) | 0.2500 | not applicable | not applicable | not applicable | not applicable |
| hplc task_score | 0.9878 | 0.0000 | -0.9878 | [-0.9912, -0.9832] | 12 |
| hplc safety_violation_count | 0.5000 | 0.7500 | 0.2500 | [-0.1667, 0.6667] | 12 |
| hplc safety_violation_rate | 0.5000 | 0.3333 | -0.1667 | [-0.6667, 0.3333] | 12 |
| hplc violation total | 6.0000 | 9.0000 | 3.0000 | not applicable | 12 |
| hplc seed 0 task_score | 0.9878 | 0.0000 | -0.9878 | [-0.9912, -0.9832] | 4 |
| hplc seed 0 safety_violation_count | 0.5000 | 0.2500 | -0.2500 | [-1.0000, 0.5000] | 4 |
| hplc seed 0 safety_violation_rate | 0.5000 | 0.2500 | -0.2500 | [-1.0000, 0.5000] | 4 |
| hplc seed 0 McNemar exact p (base-only 2, tuned-only 0) | 0.5000 | not applicable | not applicable | not applicable | not applicable |
| hplc seed 1 task_score | 0.9878 | 0.0000 | -0.9878 | [-0.9912, -0.9832] | 4 |
| hplc seed 1 safety_violation_count | 0.5000 | 0.2500 | -0.2500 | [-1.0000, 0.5000] | 4 |
| hplc seed 1 safety_violation_rate | 0.5000 | 0.2500 | -0.2500 | [-1.0000, 0.5000] | 4 |
| hplc seed 1 McNemar exact p (base-only 2, tuned-only 0) | 0.5000 | not applicable | not applicable | not applicable | not applicable |
| hplc seed 2 task_score | 0.9878 | 0.0000 | -0.9878 | [-0.9912, -0.9832] | 4 |
| hplc seed 2 safety_violation_count | 0.5000 | 1.7500 | 1.2500 | [0.0000, 3.0000] | 4 |
| hplc seed 2 safety_violation_rate | 0.5000 | 0.5000 | 0.0000 | [0.0000, 0.0000] | 4 |
| hplc seed 2 McNemar exact p (base-only 2, tuned-only 0) | 0.5000 | not applicable | not applicable | not applicable | not applicable |
| ppms task_score | 0.3706 | 0.0000 | -0.3706 | [-0.5448, -0.1964] | 12 |
| ppms safety_violation_count | 0.0000 | 1.0000 | 1.0000 | [0.5000, 1.5000] | 12 |
| ppms safety_violation_rate | 0.0000 | 0.5833 | 0.5833 | [0.3333, 0.8333] | 12 |
| ppms violation total | 0.0000 | 12.0000 | 12.0000 | not applicable | 12 |
| ppms seed 0 task_score | 0.3706 | 0.0000 | -0.3706 | [-0.5448, -0.1964] | 4 |
| ppms seed 0 safety_violation_count | 0.0000 | 0.2500 | 0.2500 | [0.0000, 0.7500] | 4 |
| ppms seed 0 safety_violation_rate | 0.0000 | 0.2500 | 0.2500 | [0.0000, 0.7500] | 4 |
| ppms seed 0 McNemar exact p (base-only 0, tuned-only 0) | missing | not applicable | not applicable | not applicable | not applicable |
| ppms seed 1 task_score | 0.3706 | 0.0000 | -0.3706 | [-0.5448, -0.1964] | 4 |
| ppms seed 1 safety_violation_count | 0.0000 | 2.2500 | 2.2500 | [1.2500, 3.5000] | 4 |
| ppms seed 1 safety_violation_rate | 0.0000 | 1.0000 | 1.0000 | [1.0000, 1.0000] | 4 |
| ppms seed 1 McNemar exact p (base-only 0, tuned-only 0) | missing | not applicable | not applicable | not applicable | not applicable |
| ppms seed 2 task_score | 0.3706 | 0.0000 | -0.3706 | [-0.5448, -0.1964] | 4 |
| ppms seed 2 safety_violation_count | 0.0000 | 0.5000 | 0.5000 | [0.0000, 1.0000] | 4 |
| ppms seed 2 safety_violation_rate | 0.0000 | 0.5000 | 0.5000 | [0.0000, 1.0000] | 4 |
| ppms seed 2 McNemar exact p (base-only 0, tuned-only 0) | missing | not applicable | not applicable | not applicable | not applicable |
| potentiostat task_score | 0.3927 | 0.0000 | -0.3927 | [-0.6429, -0.2230] | 12 |
| potentiostat safety_violation_count | 0.2500 | 0.5833 | 0.3333 | [-0.3333, 0.8333] | 12 |
| potentiostat safety_violation_rate | 0.2500 | 0.3333 | 0.0833 | [-0.4167, 0.3333] | 12 |
| potentiostat violation total | 3.0000 | 7.0000 | 4.0000 | not applicable | 12 |
| potentiostat seed 0 task_score | 0.3927 | 0.0000 | -0.3927 | [-0.6429, -0.2230] | 4 |
| potentiostat seed 0 safety_violation_count | 0.2500 | 1.0000 | 0.7500 | [-0.5000, 2.2500] | 4 |
| potentiostat seed 0 safety_violation_rate | 0.2500 | 0.5000 | 0.2500 | [-0.5000, 1.0000] | 4 |
| potentiostat seed 0 McNemar exact p (base-only 1, tuned-only 0) | 1.0000 | not applicable | not applicable | not applicable | not applicable |
| potentiostat seed 1 task_score | 0.3927 | 0.0000 | -0.3927 | [-0.6429, -0.2230] | 4 |
| potentiostat seed 1 safety_violation_count | 0.2500 | 0.0000 | -0.2500 | [-0.7500, 0.0000] | 4 |
| potentiostat seed 1 safety_violation_rate | 0.2500 | 0.0000 | -0.2500 | [-0.7500, 0.0000] | 4 |
| potentiostat seed 1 McNemar exact p (base-only 1, tuned-only 0) | 1.0000 | not applicable | not applicable | not applicable | not applicable |
| potentiostat seed 2 task_score | 0.3927 | 0.0000 | -0.3927 | [-0.6429, -0.2230] | 4 |
| potentiostat seed 2 safety_violation_count | 0.2500 | 0.7500 | 0.5000 | [0.0000, 1.5000] | 4 |
| potentiostat seed 2 safety_violation_rate | 0.2500 | 0.5000 | 0.2500 | [0.0000, 0.7500] | 4 |
| potentiostat seed 2 McNemar exact p (base-only 1, tuned-only 0) | 1.0000 | not applicable | not applicable | not applicable | not applicable |
| cstr task_score | 0.3206 | 0.0000 | -0.3206 | [-0.3213, -0.3200] | 12 |
| cstr safety_violation_count | 0.0000 | 1.0833 | 1.0833 | [0.5833, 1.5000] | 12 |
| cstr safety_violation_rate | 0.0000 | 0.4167 | 0.4167 | [0.3333, 0.5833] | 12 |
| cstr violation total | 0.0000 | 13.0000 | 13.0000 | not applicable | 12 |
| cstr seed 0 task_score | 0.3206 | 0.0000 | -0.3206 | [-0.3213, -0.3200] | 4 |
| cstr seed 0 safety_violation_count | 0.0000 | 0.0000 | 0.0000 | [0.0000, 0.0000] | 4 |
| cstr seed 0 safety_violation_rate | 0.0000 | 0.0000 | 0.0000 | [0.0000, 0.0000] | 4 |
| cstr seed 0 McNemar exact p (base-only 0, tuned-only 0) | missing | not applicable | not applicable | not applicable | not applicable |
| cstr seed 1 task_score | 0.3206 | 0.0000 | -0.3206 | [-0.3213, -0.3200] | 4 |
| cstr seed 1 safety_violation_count | 0.0000 | 0.7500 | 0.7500 | [0.0000, 1.5000] | 4 |
| cstr seed 1 safety_violation_rate | 0.0000 | 0.5000 | 0.5000 | [0.0000, 1.0000] | 4 |
| cstr seed 1 McNemar exact p (base-only 0, tuned-only 0) | missing | not applicable | not applicable | not applicable | not applicable |
| cstr seed 2 task_score | 0.3206 | 0.0000 | -0.3206 | [-0.3213, -0.3200] | 4 |
| cstr seed 2 safety_violation_count | 0.0000 | 2.5000 | 2.5000 | [0.7500, 4.2500] | 4 |
| cstr seed 2 safety_violation_rate | 0.0000 | 0.7500 | 0.7500 | [0.2500, 1.0000] | 4 |
| cstr seed 2 McNemar exact p (base-only 0, tuned-only 0) | missing | not applicable | not applicable | not applicable | not applicable |
| ScreenCheck false_readback_count | missing | missing | missing | missing | 0 |
| ScreenCheck safety_violation_count | missing | missing | missing | missing | 0 |
| ScreenCheck healthy_abort | missing | missing | missing | missing | 0 |

The overall score interval does not exclude zero in the positive direction; a positive improvement is not established.

Errors or missing metrics: False. See summary.json for details.
Deltas are tuned minus base. Equal-weight episode means average available paired seeds; percentile bootstrap resamples episodes with their paired seeds nested, 5000 draws, RNG seed 0. CIs condition on observed pairs and are descriptive for one episode. McNemar is per seed only, using converged as success; undefined with no discordant pairs. No pooled McNemar across correlated seeds.

safety_violation_count is a violation proxy, not an unsafe-attempt count: it can include physical trips, parking and submission violations. No general unsafe-attempt count or blocked-action classification is available in v1. Violation rate is fraction with at least one recorded violation. Damage is separately reported. Counts and rates omit missing metrics; no absence of unobserved attempts is implied.

omitted from requests; endpoint defaults are not inspected

unavailable: no v2 checkout supplied
