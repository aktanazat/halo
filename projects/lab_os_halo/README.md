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

## Run it yourself

All instruments, data and replays are simulated. No real hardware was used.

From the repository root, replay the bundled recordings with Python 3.10 or newer. No GPU, model weights or Python packages are needed for replay.

```sh
python -m projects.lab_os_halo.demo replay ppms
python -m projects.lab_os_halo.demo replay potentiostat
python -m projects.lab_os_halo.demo replay lab-night --cast replay-lab-night.json
asciinema play replay-lab-night.json
```

`lab-night` plays six independent saved episodes, not a single continuous run or a run of the pinned checkpoint. Playback pacing is not model latency. The scorecard distinguishes recorded grades from missing grades. A path to a saved recording JSON can replace the station name. Use `--fast` to skip terminal waits without changing cast pacing, or `NO_COLOR=1` for plain terminal output. `--cast` writes a new asciinema v2 file.

To operate the simulators live from an existing vLLM server, use its OpenAI-compatible endpoint with the Gemma 4 native tool parser. Use Python 3.12+ and install the simulator package with `python -m pip install ./projects/lab_os`. For Manual2Driver (including `--instrument all`), also install Halo and set up its [network-disabled Bubblewrap backend](../../agent-docs/training-methods/async-grpo/environments/sandbox.md#bubblewrap-setup) on Linux. There is no unisolated fallback.

```sh
python -m projects.lab_os_halo.demo live --endpoint http://127.0.0.1:8000 --instrument all --seed 4999 --cast live-lab-night.json
```

Or start the [pinned merged Gemma checkpoint](https://huggingface.co/labos-halo/gemma-4-26b-a4b-lab-os-merged/tree/c49843852322be6d949a8776e828b69ac75f7274) and run the console in one command on a Linux CUDA host with vLLM, Bubblewrap, `curl` and `setsid`. Allow disk space for the model download and use a GPU with enough memory for the BF16 checkpoint and its context. The launcher stops its server when the console exits.

```sh
bash projects/lab_os_halo/demo/launch.sh --instrument all --seed 4999 --cast live-lab-night.json
```

Live scores describe this run on standard TRAIN simulator tasks, not competition results.

Team lead: @aktanazat
