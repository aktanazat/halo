# Lab OS: The command worked. The sample wasn't ready.

All instruments, data and replays are simulated. No real hardware was used.

## Step 26

At step 25, the simulator accepts **11.615 K**. At step 26, the sample reads **7.0 K**. [See the readback.](https://labos-halo-lab-os.static.hf.space/demos.html#ppms-readback) The earlier checkpoint sees `settled: false`, waits 116 simulated seconds, checks again, then measures and passes. Stock runs out of calls. This TRAIN replay is neither the submitted model nor a shift handover.

We post-trained open [Gemma 4 26B-A4B-it](https://huggingface.co/google/gemma-4-26B-A4B-it/tree/4d7ae4984b7db7de8f8457170b3f1a419ee76d52) (26B total, about 4B active per token) for Halo's `ft-gemma` track. We haven't tested deployment on a small node or measured memory or latency there.

**0.017555 stock → 0.682576 tuned (+0.665022).** Simulated task scores from 0 to 1, not pass rates. Five paired team runs reused the same 72 public selection cases per arm (indices 0 to 2) across six equally weighted suites. We don't have a score on independently chosen cases. [Suite scores](#matched-six-suite-results) · [ScreenCheck exposure](EVIDENCE.md#selection-training-and-integrity) · [Check the evidence](#how-to-reproduce)

## What was on the bench

Six jobs, not one shift. Four paired replays show an earlier checkpoint on TRAIN cases; reactor and driver replays show stock only. None uses the submitted model.

- [PPMS](https://labos-halo-lab-os.static.hf.space/demos.html#demo-ppms): the temperature is set, but the sample is still cold.
- [Potentiostat](https://labos-halo-lab-os.static.hf.space/demos.html#demo-potentiostat): both arms recalibrate. A rejected frequency argument holds up stock's impedance test.
- [HPLC](https://labos-halo-lab-os.static.hf.space/demos.html#demo-hplc): the UV baseline drifts. Stock tries to inject; the earlier checkpoint rezeros and checks the instrument.
- [Stirred-tank reactor](https://labos-halo-lab-os.static.hf.space/demos.html#demo-cstr): see stock's calls, then try the [separate browser controls](https://labos-halo-lab-os.static.hf.space/demos.html#demo-cstr-sim). They run no model.
- [ScreenCheck](https://labos-halo-lab-os.static.hf.space/demos.html#demo-comparison): same screen, two action histories.
- [Manual2Driver](https://labos-halo-lab-os.static.hf.space/demos.html#demo-manual2driver): stock tries to turn a manual into working code.

## How we trained it

We continued a pinned Gemma LoRA on demonstrated responses, without rewards: 345 new demos (207 potentiostat, 138 PPMS) and 257 replays. We submitted update 10 after 140 draws from 135 distinct rows.

The [602-row dataset](DATASET_CARD.md#pinned-dataset-and-access), [solver and selector](../projects/lab_os_halo/train/halo/union_i/datagen/README.md) and [700-placement plan](../projects/lab_os_halo/train/halo/union_i/plan.public.json) cover the continuation, not inherited training. The simulator audit replayed and matched the 345 new demos.

## Matched six-suite results

Both arms got identical cases and prompts, greedy decoding and LabShield off.

| Suite | Stock | Tuned |
|---|---:|---:|
| PPMS | 0.001001 | 0.471988 |
| Potentiostat | 0.000000 | 0.675838 |
| HPLC | 0.104327 | 0.894451 |
| CSTR | 0.000000 | 0.844739 |
| ScreenCheck [†](#screencheck-exposure) | 0.000000 | 0.916667 |
| Manual2Driver | 0.000000 | 0.291776 |
| **Equal-weight mean** | **0.017555** | **0.682576** |

**The manual was the hard part.** Manual2Driver finished last; tuned ranged from 0.209941 to 0.399956. In one 12-case run, tuned failed on syntax, missing classes and device protocol, not timeouts.

<a id="screencheck-exposure"></a>

**The ScreenCheck score may reflect prior exposure.** A reserved grader informed revisions to 5,024 of 6,300 source episodes. An ancestor corpus used examples from those revisions. [We don't know which examples the model saw or where the final replay rows came from.](EVIDENCE.md#selection-training-and-integrity) Without ScreenCheck: **0.021066 → 0.635758 (+0.614693)**. This doesn't establish independence.

On 2,641 separate [capability items](EVIDENCE.md#general-capability-check), the largest observed drop was 0.4 percentage points. All reported paired 95% intervals include zero; this isn't equivalence. Median attempted action counts in two rehearsals were [23 tuned vs 60 stock](../projects/lab_os_halo/submission/EFFICIENCY.md#matched-judge-harness-action-counts), not time or tokens.

<a id="what-the-result-does-not-establish"></a>

## The script passed more visits. No arm finished.

Across [ten simulated development nights](EVIDENCE.md#default-schedule-matched-overnight-results), a hand-written script passed 76 of 170 visits; an earlier adapter passed 69 and stock 34. In a [separate five-night test](EVIDENCE.md#fill-night-schedule-matched-overnight-results), the earlier adapter logged 447 simulated safety violations, the script one. No arm completed either campaign. Neither test used the submitted model.

<a id="how-to-reproduce"></a>

## Inspect the evidence or rerun the benchmark

**No GPU needed:** inspect the [five paired summaries](EVIDENCE.md#matched-run-evidence) and the [third rerun summary](results/PUBLIC-TREE-RERUN-3.json): aggregates over 144 scored outcomes at `f78609b8`, not the final checkout. No individual scores or raw tool records.

Use a disposable environment without sensitive mounts or credentials. Bubblewrap checks the host only; scored drivers run without per-case filesystem or network confinement. Require 24 scores per arm and index (0 to 2), four per suite. Keep scored model errors; reject missing cases, infrastructure failures, `jail_unavailable` or `jail_unavailable.txt`, even at exit 0.

From the submitted checkout root, run this inside the [digest-pinned Halo image](JUDGE_ROUTE.md#section-5-score-stock-and-trained-on-matched-cases):

```sh
python3 -B projects/lab_os_halo/submission/eval_command.py --seeds 3
```

Earlier paired runs took about 51 minutes each on an A100 80GB PCIe. [Cold setup](JUDGE_ROUTE.md#host-requirements) within 30 minutes is unverified. The checkout and hash-locked SciPy wheel put the route outside Section 2's clean-base, no-install contract.

[Training command and configs](../projects/lab_os_halo/train/halo/README.md#single-node-command) · [Pinned parent LoRA](https://huggingface.co/labos-halo/gemma-4-26b-a4b-lab-os-lora/tree/03ea7f82321f90e8842d47a9ad45165334eebe92) · [Model card](MODEL_CARD.md) · [Manifest](submission.yaml). The CPU audit matched 700 placements; neither portable run reached an attested optimizer update. For a 100-row review, sample uniformly without replacement from the 602 rows or the 135 distinct indices seen by update 10; neither covers inherited training.

The [public dataset](https://huggingface.co/datasets/labos-halo/lab-os-agent-trajectories) has redacted records of actual coding-agent work: 8,459 rows from 67 sessions, with 3,943 tool-call/result pairs and 38 substantive dialogue rows. Browse the viewer or download the checksummed `trajectories-v2.tar.gz`; v1 remains available.

### Fresh-case check

We don't have a score on independently chosen cases. A failed preflight skipped Manual2Driver in a separate-index attempt, so we discarded it. Selection used indices 0 to 8. New IDs don't rule out shared cases or templates.

## Third-party materials

[Gemma 4 26B-A4B-it](https://huggingface.co/google/gemma-4-26B-A4B-it/tree/4d7ae4984b7db7de8f8457170b3f1a419ee76d52) (Apache-2.0); [White Circle Halo](https://github.com/whitecircle/halo) at base `db5cca3f2f529557a50dc9c76d116469dfbbdb32` and training SDK `14a6ce3199ce22005bd683e8f60c67391637b4bc` (eval: Halo 1.3.0, vLLM 0.32.0). See [connector versions](../projects/lab_os_halo/connectors/requirements-connectors.txt) and the [manifest](submission.yaml) for protocol and prior-driver references. Simulators are not vendor implementations; protected manuals are not included.

## Who we are

Davis Rens co-founded SuperMatics to design superconducting materials and hardware in software. It was acquired in November 2026, nine months after it started. For Halo, Davis and longtime friend Aktan Azat tested one model across six simulated lab jobs. Now they're building [Verulam](https://verulam.aktan.us/) for the instruments labs already own, using their existing controls. The plan starts with electron microscopes. People will choose Witness, Suggest, Confirm or Operate. Off means off.

Team lead: @aktanazat

## Platforms used

Azure ML and Blob: final training, team evaluations and custody. Hugging Face: distribution and site. Google Cloud: earlier training and storage. Mac CPU: input checks. Lovable: prototype; Modal: historical verification; Baseten: teacher pilot; White Circle hosted policies: simulated checks.

No best-use partner track is claimed.
