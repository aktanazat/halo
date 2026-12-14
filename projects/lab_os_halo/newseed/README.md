# Judge-selected simulation seeds

All instruments, data and replays are simulated. No real hardware was used.

Clone this submission. From its root, inside the pinned
judge image on one 80 GB GPU, run:

```sh
python3 -B projects/lab_os_halo/newseed/run_newseed.py --outer-seed N
python3 -B projects/lab_os_halo/newseed/run_newseed.py --outer-seed N --outer-seed M
```

Replace `N` and `M` with distinct integers from 0 through 9999. The
image is `public.ecr.aws/whitecircle/halo@sha256:d52223b873a9e58f281591b1fb1f149d8fd5a75da2ed44ddb6cf18c729f930db`.
Use the same host setup as the [frozen submission launcher](../submission/eval_command.sh):
working Bubblewrap, the namespace and subordinate UID/GID mappings it needs,
and sufficient disk space for both pinned model snapshots and run artifacts.
Allow anonymous access to the same model and wheel downloads as the frozen
launcher. This script adds no dependencies. A successful no-network Bubblewrap
preflight is required; it is not evidence of per-case network isolation.

To check the schedule without a GPU, use an environment that already has the
frozen harness's Python dependencies:

```sh
python3 -B projects/lab_os_halo/newseed/run_newseed.py --outer-seed N --preflight
```

This builds the stock and tuned rosters separately with the frozen harness,
checks that all 24 case identities match, and checks the frozen writer's replay
layout. The root `replay/index.json` indexes the run; only suite-level replay
JSONs are scored cases. This check does not download or start a model, run any
episodes, or produce scores.

Each outer seed schedules four eval episodes in each of six suites. For each
seed the script runs the frozen stock and tuned arms sequentially on the same
24 cases, checks their case identities, briefings and ScreenCheck initial
frames, and retains frozen model-failure outcomes in the denominator. It prints
stock and tuned means and their difference by suite and across the six equally
weighted suites only if all scheduled cases match.

`eval-runs/<UTC timestamp>/receipt.json` records the schedule, source and model
pins, completed grades and coverage, and the aggregate. `--out PATH` selects
an unused directory under an existing parent. Evidence for each arm stays in
that directory. A failed or interrupted run is not a complete evaluation:
check the receipt status and arm logs. Only a `matched` receipt has aggregate
scores.

This option changes simulation world seeds. Initial prompt text can still match
released training or model selection prompts. These are judge-selected runs,
not a replacement for the submission's fixed evaluation.

## Test run

Team test run of this script, outer seed 6751, 24 matched pairs: 0.592978 tuned vs 0.007971 stock (+0.585007). One seed block, no interval. Overlap with released training and selection text was not audited for this seed. It is separate from the 72-pair new-seed evaluation and the five-run headline.

| Suite | Stock mean | Tuned mean | Paired gain |
| --- | ---: | ---: | ---: |
| CSTR | 0.000000 | 0.804175 | +0.804175 |
| HPLC | 0.047828 | 0.758807 | +0.710979 |
| Manual2Driver | 0.000000 | 0.262060 | +0.262060 |
| Potentiostat | 0.000000 | 0.507459 | +0.507459 |
| PPMS | 0.000000 | 0.475366 | +0.475366 |
| ScreenCheck | 0.000000 | 0.750000 | +0.750000 |
