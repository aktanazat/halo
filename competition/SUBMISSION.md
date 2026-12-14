# Lab OS: The sample wasn't ready

All instruments, data and replays are simulated. No real hardware was used.

The [simulated cryostat](https://labos-halo-lab-os.static.hf.space/demos.html#ppms-readback) accepted a target of 11.615 K. Its sample still read 7.0 K. In that TRAIN replay, an earlier checkpoint waited, checked again and only then measured. For Halo, we tuned open Gemma 4 to make decisions like that across six separate simulated jobs. It has 26B total parameters, about 4B active per token. We did not measure bench-side memory fit or latency.

**0.017555 stock → 0.682576 tuned (+0.665022).** These are simulated task scores from 0 to 1, not pass rates. Five paired team runs (two rehearsals and three public-tree reruns) reused the same 72 public selection cases per arm (indices 0 to 2) across six equally weighted suites. Manual2Driver was weakest (0.291776 tuned).

[New-seed evaluation](EVIDENCE.md#new-seed-evaluation): **0.676065 tuned vs 0.007507 stock** on 72 simulated pairs, +0.668558 (paired bootstrap 95% CI [+0.623843, +0.709865]). Separate team run, not an organizer result. 36/72 cases share their exact initial user text with released training and 60/72 with selection; 0 world-seed matches against the 345 attested training rows; seeds unavailable for the 257 predecessor rows. 0/72 full tuples match the 216 selection tuples.

Two cold runs of the judge command reused the same selection indices 0 to 2: **0.683172 tuned vs 0.019602 stock** ([9775e646 receipt](https://github.com/aktanazat/halo/blob/d9b1afe0c5d9cba2460413b2a8c8de8c43780a9a/competition/results/COLD-JUDGE-RERUN.json)) and **0.680139 tuned vs 0.015453 stock** ([861c7d46 receipt](https://github.com/aktanazat/halo/blob/d9b1afe0c5d9cba2460413b2a8c8de8c43780a9a/competition/results/COLD-JUDGE-RERUN-861c7d46.json)). Both are team results outside the five-run mean and spread.

Without ScreenCheck: **0.021066 → 0.635758**. A reserved grader informed revisions used to build examples in an ancestor corpus. [We don't know which examples the model saw or where the final replay rows came from.](EVIDENCE.md#selection-training-and-integrity) Omitting ScreenCheck doesn't establish independence.

In [earlier development campaigns](WRITEUP.md#what-the-result-does-not-establish), a script passed more visits than an earlier adapter. No arm finished either campaign, neither of which tested the nominee. Task scores are not safety clearance.

On [2,641 separate capability items](EVIDENCE.md#general-capability-check), the largest observed drop was 0.4 percentage points. All six paired 95% intervals included zero, which does not establish equivalence.

## What is pinned

`ft-gemma` · [Public fork branch](https://github.com/aktanazat/halo/tree/lab-os-ft-gemma) (last commit at cutoff). No best-use partner track.

- Base: `google/gemma-4-26B-A4B-it@4d7ae4984b7db7de8f8457170b3f1a419ee76d52`.
- Merged nominee: [public model card](https://huggingface.co/labos-halo/gemma-4-26b-a4b-lab-os-merged); evaluated weight revision `c49843852322be6d949a8776e828b69ac75f7274`.
- Adapter: [public model card](https://huggingface.co/labos-halo/gemma-4-26b-a4b-lab-os-lora); submitted weight revision `d39aa73cbc79a4db6cd145a8fca583fa86cdec0c`.
- [Training data audit](DATASET_CARD.md#continuation-row-audit): 602 published continuation rows, 135 distinct rows through update 10, and what the release leaves out.

We submitted update 10 of a planned 50-update continuation from a pinned parent LoRA. [Writeup and six exhibits](WRITEUP.md) · [Score evidence](EVIDENCE.md)

## Run both arms

**No GPU needed to inspect the evidence.** Read the [five paired summaries](EVIDENCE.md#matched-run-evidence), including the [third rerun](results/PUBLIC-TREE-RERUN-3.json): 144 outcomes at `f78609b8`, not the final checkout. The two cold-run receipts above give counts and summary scores, not case-level outputs.

Use a disposable environment without sensitive mounts or credentials. Bubblewrap checks the host only; scored drivers run without per-case filesystem or network confinement. Require 24 scores per arm and index (0 to 2), four per suite. Keep scored model errors. Reject missing scores, infrastructure failures, `jail_unavailable` or `jail_unavailable.txt`, even at exit 0.

The [route](JUDGE_ROUTE.md#host-requirements) needs one 80 GB GPU. The command needs the submitted checkout and downloads one hash-locked SciPy wheel into a temporary import directory. It changes no image package, `pyproject.toml` or `uv.lock`.

From the submitted checkout root, inside the digest-pinned [Halo image](JUDGE_ROUTE.md#section-5-score-stock-and-trained-on-matched-cases), run:

```sh
python3 -B projects/lab_os_halo/submission/eval_command.py --seeds 3
```

The 40m 50s run timed the scoring command, with anonymous downloads, from a clean checkout at 9775e646. That run returned 144 numeric outcomes on one A100; its setup was not timed separately.

The [second cold-run receipt](https://github.com/aktanazat/halo/blob/d9b1afe0c5d9cba2460413b2a8c8de8c43780a9a/competition/results/COLD-JUDGE-RERUN-861c7d46.json) records 144/144 numeric outcomes, including six scored stock failures, from checkout `861c7d46`. The literal command took 43m 7s including anonymous downloads. The setup bounds are 8m 22s to 16m 55s from job and phase clocks, not a single measured interval. The setup bounds end at the initial stock scored call; later downloads and model startups fall inside the evaluation bounds. The command installed SciPy 1.17.1 once into the temporary import directory; apt supplied Bubblewrap, uidmap and util-linux on the cold run host.

[Training command and placement plan](JUDGE_ROUTE.md#final-training-stage) · [Model card](MODEL_CARD.md) · [Manifest](submission.yaml). Placement match is not training reproduction. Watch the [submitted-model recording](https://labos-halo-lab-os.static.hf.space/reproduce.html#console-live) of one TRAIN session or the [earlier replays](https://labos-halo-lab-os.static.hf.space/demos.html#recorded).

## Acknowledgment

Made by [Aktan Azat](https://www.linkedin.com/in/aktanazat/) and [Davis Rens](https://www.linkedin.com/in/davisrens/).

Davis Rens and Aktan Azat met at Rigetti Computing in summer 2025, working on dilution refrigerators and fab telemetry, respectively. Davis's previous company, SuperMatics, was acquired in November 2026. Now he and Aktan build Verulam together. [Verulam](https://verulam.aktan.us/) is a brand-agnostic control layer for the instruments labs already own. The plan starts with electron microscopes and gives operators four choices: Witness, Suggest, Confirm or Operate. Off means off. Aktan is Verulam's co-founder and CTO.

Team lead: @davrens101

Davis Rens acknowledges and approves the agent-authored repository changes for this ft-gemma submission.

The [pinned coding-agent archive](https://huggingface.co/datasets/labos-halo/lab-os-agent-trajectories/tree/9f8df8ab186bb7932dcc85657eef9ef035a796c5) has 67 session segments, 3,943 call/result pairs and 38 dialogue excerpts. [Trajectory evidence index](https://labos-halo-lab-os.static.hf.space/writeup.html#trajectory-evidence): find two recorded edit pairs and the separately documented decision to discard an incomplete run.

- Rules read and accepted by: @aktanazat, 2026-12-01

## Platforms used

Azure ML and Blob: final training, evaluation and artifact custody. Hugging Face: models, data and site. Google Cloud: earlier training and storage. Mac: input checks. GitHub: code and evidence. Claude and Codex in omp: development. OpenAI and OpenRouter: earlier comparisons (30 cases per scored model). RunPod: pilots, no optimizer update. Lovable: prototype. Modal: verification. Baseten: teacher pilot. White Circle: policy checks.
