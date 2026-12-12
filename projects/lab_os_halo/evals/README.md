# evals

Evaluation harnesses for the Halo submission. `halo/` is the judged route: `eval_command.py`, the simulator source pin and the ScreenCheck diagnostic. `modal/` and `runpod/` run the matched base and adapter comparisons on rented GPUs, `regression/` holds the offline MMLU-Pro pre-check. Each subfolder carries its own tests.

All instruments, data and replays are simulated. No real hardware was used.
