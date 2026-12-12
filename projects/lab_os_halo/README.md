# Lab OS

Lab OS is a White Circle Halo `ft-gemma` entry that teaches Gemma 4 26B-A4B to operate simulated lab instruments. The model reads instrument state, checks interlocks, acts, then reads back what happened before it recovers or stops.

All instruments, data and replays are simulated. No real hardware was used.

We continued a LoRA adapter on Gemma 4 26B-A4B-it using simulated instrument tasks; the selected checkpoint is `prod-unioni-lr4e6-b23b4596aa-u10`. On two team runs of the judge command, the tuned model scored 0.685207 against 0.016430 for stock, on matched cases. Each score averages case scores within each of six suites and weights the suites equally; it is not a visit pass rate. These are team results, not judge scores. Manual2Driver was the weakest suite at 0.313611. The writeup has the per-run scores and training details.

Three later public-tree reruns gave paired differences of 0.646892, 0.655473 and 0.685190, separate from the two-run headline. Part of model selection used the same harness seeds as the headline runs.

Earlier checkpoints trained without CSTR episodes; later CSTR work uses separate TRAIN cases. A quarantined Manual2Driver grading-path exposure and a dependency probe that surfaced imports and strings but no seeds or episodes are documented in the writeup, with the evaluation limits.

- [Submission](../../competition/SUBMISSION.md) and [manifest](../../competition/submission.yaml): pins, results and what is still pending.
- [Writeup](../../competition/WRITEUP.md): matched results, methods, failures and provenance.
- [Replay site](https://labos-halo-lab-os.static.hf.space/): recorded evidence, no live model call.
- [Reproduce](REPRODUCE.md): public CPU checks. Model evaluation is in the [judge route](../../competition/JUDGE_ROUTE.md).

Team lead: @aktanazat
