# Lab OS

Lab OS is a White Circle Halo `ft-gemma` entry that teaches Gemma 4 26B-A4B to operate simulated lab instruments. The model reads instrument state, checks interlocks, acts, then reads back what happened before it recovers or stops.

All instruments, data and replays are simulated. No real hardware was used.

We continued a LoRA adapter on Gemma 4 26B-A4B-it using simulated instrument tasks. Across five complete team executions of the literal judge-route command (two team rehearsals and three public-tree reruns), tuned scored 0.682576 against 0.017555 stock, mean paired difference +0.665022 across six equally weighted simulated suites. All five runs reuse the same public cases at harness indices 0 to 2 that we used for checkpoint selection. They measure repeatability on those cases, not performance on fresh judge cases. These are not official judge scores.

Without ScreenCheck the same five runs scored 0.635758 tuned against 0.021066 stock (+0.614693). An ancestor corpus included ScreenCheck behavior informed by a reserved grader; exact per-save exposure is unknown. See the [evidence appendix](../../competition/EVIDENCE.md).

Earlier checkpoints trained without CSTR episodes; later CSTR work uses separate TRAIN cases. A quarantined Manual2Driver grading-path exposure and a dependency probe that surfaced imports and strings but no seeds or episodes are documented in the [dataset integrity record](../../competition/DATASET_CARD.md#integrity-record-and-open-limits).

- [Submission](../../competition/SUBMISSION.md) and [manifest](../../competition/submission.yaml): pins, results and what is still pending.
- [Writeup](../../competition/WRITEUP.md): matched results, methods and limits. [Evidence](../../competition/EVIDENCE.md) gives details.
- [Replay site](https://labos-halo-lab-os.static.hf.space/): recorded evidence, no live model call.
- [Reproduce](REPRODUCE.md): public CPU checks. Model evaluation is in the [judge route](../../competition/JUDGE_ROUTE.md).

Team lead: @aktanazat
