# Lab OS: The sample wasn't ready

All instruments, data and replays are simulated. No real hardware was used.

In a [simulated cryostat replay](WRITEUP.md), the setpoint changed before the sample temperature did. An earlier checkpoint waited, checked again and only then measured. We continued a Gemma LoRA in Halo on simulator demonstrations and fixed replays to teach it to read state, check limits and use the result of each action to decide what to do next.

**0.017555 stock → 0.682576 tuned (+0.665022).** These are task scores, not pass rates. Five paired team runs compared stock Gemma with the selected merged model on the same public selection cases at harness indices 0, 1 and 2, weighting all six suites equally. That measures repeatability, not independence from selection. Manual2Driver was the weakest tuned suite (0.291776).

The separate [new-seed evaluation](EVIDENCE.md#new-seed-evaluation) reused prompt text, and the [cold reruns](EVIDENCE.md#cold-judge-command-rerun) reused the selection cases. Neither is an organizer result or part of the headline mean.

In a [separate 24-pair check of the public runner](../projects/lab_os_halo/newseed/README.md#test-run), the team measured 0.592978 tuned vs 0.007971 stock. This check is not included in either reported mean.

In a separate [24-pair check with reworded prompts and different simulated worlds](EVIDENCE.md#reworded-prompt-check), the team measured 0.6315 tuned vs 0.0072 stock. This result is separate from the runner check and the headline.

**Without ScreenCheck: 0.021066 stock → 0.635758 tuned.** A reserved grader informed revisions to examples in an ancestor corpus. We do not know which revised examples the inherited save consumed; dropping ScreenCheck does not establish independence. See the [integrity audit](EVIDENCE.md#selection-training-and-integrity).

We did not measure bench-side memory fit or latency. The [general capability check](EVIDENCE.md#general-capability-check) does not establish equivalence, and the [earlier development campaigns](EVIDENCE.md#historical-development-results) did not test the nominee. Simulated task scores are not safety clearance.

## What is pinned

Track: `ft-gemma`. Judged code: the last commit at cutoff on the [public fork's `lab-os-ft-gemma` branch](https://github.com/aktanazat/halo/tree/lab-os-ft-gemma). No best-use partner track.

- Base model: `google/gemma-4-26B-A4B-it`.
- Merged nominee: [pinned Hub files](https://huggingface.co/labos-halo/gemma-4-26b-a4b-lab-os-merged/tree/c49843852322be6d949a8776e828b69ac75f7274); evaluated weight revision `c49843852322be6d949a8776e828b69ac75f7274`.
- Adapter: [pinned Hub files](https://huggingface.co/labos-halo/gemma-4-26b-a4b-lab-os-lora/tree/d39aa73cbc79a4db6cd145a8fca583fa86cdec0c); submitted weight revision `d39aa73cbc79a4db6cd145a8fca583fa86cdec0c`.
- Reused: Halo, a pinned parent LoRA, and inherited replays. See the [third-party materials](WRITEUP.md#third-party-materials).

The public recipe attempts the final continuation from the pinned parent adapter. It does not retrain from stock. The full parent corpus is not released, and the portable run has not reproduced the submitted weights or scores. [Audit the public training rows](DATASET_CARD.md#continuation-row-audit) · [Inspect the training route](JUDGE_ROUTE.md#final-training-stage).

[Full writeup](WRITEUP.md) · [Score evidence](EVIDENCE.md) · [Manifest](submission.yaml)

New-seed eval set: https://huggingface.co/datasets/labos-halo/lab-os-eval-newseed

## Run both arms

**No GPU needed to inspect the evidence.** See the [matched run summaries](EVIDENCE.md#matched-run-evidence) and the [judge route](JUDGE_ROUTE.md#host-requirements) for host and GPU requirements. The team measured the paired runs on one A100 80GB PCIe, not on organizer-listed hardware.

Use a disposable environment without sensitive mounts or credentials: Bubblewrap checks the host, but scored drivers lack per-case filesystem and network confinement.

From the submitted checkout root, inside the digest-pinned [Halo image](JUDGE_ROUTE.md#section-5-score-stock-and-trained-on-matched-cases), run:

```sh
python3 -B projects/lab_os_halo/submission/eval_command.py --seeds 3
```

See the [judge route](JUDGE_ROUTE.md#section-5-score-stock-and-trained-on-matched-cases) for score accounting, and the [cold-run evidence](EVIDENCE.md#cold-judge-command-rerun) for timing and setup.

## Acknowledgment

- [Davis Rens](https://davrens101.github.io/) (@davrens101), co-founder and CEO, team lead · [LinkedIn (sign-in may be required)](https://www.linkedin.com/in/davisrens/)
- [Aktan Azat](https://aktan.us/) (@aktanazat), co-founder and CTO · [LinkedIn (sign-in may be required)](https://www.linkedin.com/in/aktanazat/)

Davis Rens acknowledges and approves the agent-authored repository changes for this ft-gemma submission.

[Pinned coding-agent archive](https://huggingface.co/datasets/labos-halo/lab-os-agent-trajectories/tree/9f8df8ab186bb7932dcc85657eef9ef035a796c5) · [Trajectory evidence index](https://labos-halo-lab-os.static.hf.space/writeup.html#trajectory-evidence)

- Rules read and accepted by: @aktanazat, 2026-12-01

## Platforms used

See [Platforms used in the writeup](WRITEUP.md#platforms-used).
