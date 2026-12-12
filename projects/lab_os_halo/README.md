# Lab OS

Lab OS is a White Circle Halo `ft-gemma` entry that teaches Gemma 4 26B-A4B to operate simulated lab instruments. The model reads instrument state, checks interlocks, acts, then reads back what happened before it recovers or stops.

All instruments, data and replays are simulated. No real hardware was used.

**Nominee: `prod-unioni-lr4e6-b23b4596aa-u10`**, the u10 save of an RLPush union-I run, continued from the previous nominee `prod-a3ba75011e82-u50`, which stays on record as its predecessor. On two complete runs of the literal judge-route command (three seeds, submitted harness) it averaged 0.685207 against 0.016430 for the paired stock arm. These are team-run results, not judge scores. Manual2Driver is the weakest suite at 0.313611. The writeup has the per-run and per-suite scores.

Two later public-tree runs gave paired differences of 0.646892 and 0.655473; part of model selection used the same harness seeds as the headline runs.

Earlier checkpoints trained without CSTR episodes; later CSTR work uses separate TRAIN cases. A quarantined Manual2Driver grading-path exposure and a dependency probe that surfaced imports and strings but no seeds or episodes are documented in the writeup, with the evaluation limits.

- [Submission](../../competition/SUBMISSION.md) and [manifest](../../competition/submission.yaml): pins, results and what is still pending.
- [Writeup](../../competition/WRITEUP.md): matched results, methods, failures and provenance.
- [Replay site](site/): recorded evidence, no live model call.
- [Reproduce](REPRODUCE.md): public CPU checks. Model evaluation is in the [judge route](../../competition/JUDGE_ROUTE.md).

Team lead: @aktanazat
