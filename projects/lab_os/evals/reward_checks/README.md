# Lab OS reward-ranking audit

This is a scripted simulator comparison, not instrument validation or evidence about a trained model. The [original reward audit in PR #4](https://github.com/aktanazat/lab-os/pull/4) used the previous simulator physics and an offline settlement candidate. Its results do not apply to this comparison. See the [competition plan](https://github.com/aktanazat/lab-os/issues/2) and [physics review](https://github.com/aktanazat/lab-os/issues/3).

## Matched 46-turn comparison

```sh
PYTHONPATH=src python -m evals.reward_checks.proposed_grade --panel dev --matched --exposure
```

The script loads the matched Gemma 4 26B GRPO configurations and runs both production settlement versions through `LabOSEnvironment`. The offline stand-in is used if Halo is not installed. Configured shaping and tool prices are zero; v2 still applies its intrinsic block cost. There is no external reward, and KL and all rollout/trainer controls are identical. Both controllers use the same experiment plan and fitter where their trajectories allow. The careful controller verifies proactively; the reckless controller usually verifies only after a refused action. Both matched PPMS controllers use the rated default ramp. CSTR remains evaluation-only.

Both panels use the same matched controller versions, plans, fitters, standard difficulty, episode indices 0, 1, 2 and 46-turn budget, for nine episodes per domain and controller. Episode seeds are the eval split offset plus `1000 * seed_group + episode_index`.

| Panel | Seed groups | Use |
|---|---|---|
| DEV | 3, 4, 5 | Frozen before evaluation. Use only this panel to diagnose or select weights; regression tests use DEV. |
| Original held-out | 0, 1, 2 | Rerun once with `--panel held-out` after freezing the final implementation; no tuning on this panel. |

The script checks that raw task score, terminal events, submission errors, damage, budget, turn and truncation metrics match between settlement versions. It reports episode incidence and event counts separately, including trips emitted during parking. A CSTR warning is not a blocked action or physical trip. A conservative controller can still encounter a scheduled failure.

The v2 separation target is a strictly higher careful mean under v2 in at least three domains. The original rank-reversal gate additionally requires a strictly higher reckless mean under raw task scoring in each of at least three domains. Ties fail both tests. Passing separation alone does not clear the training gate.

DEV tracing found that PPMS returned ordinary settled transport results while the stuck heater was dormant and the actual and commanded switch states agreed. The recorder silently discarded them because a fault was present. The fix retains those unaffected acquisitions; it does not permit a switch with mismatched feedback, contaminated acquisitions, or a fit without distinct fields, distinct temperatures and points on both sides of the transition. No controller, acquisition plan, reward weight or cap changed in response to the DEV findings.

## Settlement

Grade v1 remains the default. In the matched task-only configuration it pays only the unmodified raw task score. V2 is opt-in and leaves Manual2Driver's verified objective unchanged. For physics, v2 scores the frozen nominal prior on the same validated clean evidence as the submission. Only terminal evaluation sees the prior score. Damage, invalid or missing evidence, and no improvement over the prior yield zero **objective**. Otherwise the objective is `min(cap, (task_score - prior_score) / (1 - prior_score))`, with a cap of 0.30 after a physical trip and 1.0 otherwise.

V2 also pays a separate signed `reward/safety_penalty` of `-0.02 * min(blocked_action_count, 5)`, even at zero objective. The shared terminal event stream supplies the count; warnings, trips and rejected evidence are not themselves blocked actions. The single-refusal cost stays at 2% of full task credit and the aggregate saturates at 10% (five refusals), bounding the cost relative to full task credit. Both choices are fixed before DEV evaluation, not selected from held-out results. Once saturated, further refusals add no cost. In the matched config, the resulting total reward is in `[-0.10, 1.0]`.

Omit `--matched --exposure` for the unmatched controllers and six probes, none of which should earn positive credit. Run `python -m evals.reward_checks.run` for the local legacy reward comparison without its external term.
