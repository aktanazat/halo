# Judge route: rerun stock against the tuned model

All instruments, data and replays are simulated. No real hardware was used.

One literal command scores stock Gemma and the tuned model on the same cases. No extra arguments or environment variables are needed with the image and host prerequisites below. One paired run takes about 51 minutes on one A100 80GB PCIe.

## Final training stage

The original command was `python -B rl_guest.py launch.json ${{outputs.native}}` in an Azure ML guest, with trainer seed `6530000` and data seed `6530001`. `finetune.recipe` points to the byte-identical Halo YAML; its neighboring `recipe.json` records the applied overrides and immutable inputs. The private launch envelope and provider admission and custody code are not shipped. The separate [single-node command](../projects/lab_os_halo/train/halo/README.md#single-node-command) runs on one A100 80 GB using the pinned Halo training image and the custom continuation trainer, with no installation inside the image.

Union-I completion-only LoRA supervised fine-tuning restores the weights of the public R1v3 u50 LoRA, not its optimizer, scheduler, RNG or update counter. The job uses fixed simulator-solver demonstrations and replayed trajectories in a fresh 50-update schedule with 14 placements per update and learning rate `4e-6`. The historical job completed all 50 updates; the selected artifact is `step-10-adapter.tar`. The historical guest reached custody of that save in about 36 minutes from start and finished in about 2 hours 44 minutes. Those are historical timings, not replay measurements.

The [pinned dataset revision](https://huggingface.co/datasets/labos-halo/lab-os-train/tree/e7150ff672e5524162f986b6e2c86b0b5232818f) is public and retains all 602 rows. A local CPU audit using the pinned Halo preprocessing code found byte-identical model-facing tensors and equal shifted supervised-token counts at all 700 scheduled placements. This does not show that gradients, weights or scores match. The [portable launcher](../projects/lab_os_halo/train/halo/README.md#inputs) uses the pinned redacted dataset, not the sealed mix, and checks all placements against the shipped plan before starting training. No training replay or result within noise is claimed. This is final-stage continuation from the pinned adapter, not a recipe from stock weights.

## Section 5: score stock and trained on matched cases

From the submitted checkout root, inside `public.ecr.aws/whitecircle/halo@sha256:d52223b873a9e58f281591b1fb1f149d8fd5a75da2ed44ddb6cf18c729f930db` (tag `vllm-0.32.0-1.3.0`, vLLM 0.32.0), run the literal `finetune.eval_command` once:

```
python3 -B projects/lab_os_halo/submission/eval_command.py --seeds 3
```

No other arguments or environment variables are needed. Run it in the submitted checkout: the harness (`projects/lab_os/evals/serve_eval.py` and the Lab OS code it imports) is submission code and does not exist at the Halo base. The wrapper pins stock Gemma and runs both arms at public harness indices `0`, `1` and `2` for the submitted command. These are not raw TRAIN episode keys or independently selected organizer items.

| Optional override | Behavior |
|---|---|
| `VLLM_MODEL` and `VLLM_REVISION` | Set both to override the merged Hub model ID and its full revision. Otherwise the wrapper uses `finetune.checkpoint` at `extra.merged_revision`. Do not pass stock, an adapter, a local path or an endpoint. |
| `LABOS_EVAL_OUT` | An unused directory under an existing writable parent. Default: `eval-runs/<UTC timestamp>` under the checkout root, one directory per model and seed. |
| `VLLM_TP` | Positive tensor-parallel size, default `1`, used for both models. |

The wrapper rejects `LABOS_PRIVATE_MERGE_DIR`. For a cold qualification, use a fresh writable Hub cache and a credential-free environment. Uncached model files require outbound access to Hugging Face, and the hash-locked SciPy wheel requires access to PyPI.

### What the evaluator does

- **Setup.** Local inference with eight workers, four cases per suite, greedy decoding, top-p 1.0, repetition penalty 1.0. The command needs the submitted checkout and downloads one hash-locked SciPy wheel from PyPI into a temporary import directory. It changes no image package, `pyproject.toml` or `uv.lock`.
- **Seeds.** `--seeds N` is a positive count, and both arms run at harness indices `0` through `N-1`. The evaluator derives the episode keys; the wrapper checks that `(suite, harness index, episode index, episode_seed)` matches between stock and tuned. The command accepts no index list and no raw episode keys.
- **Time.** The shell launcher for each model and seed has a 7,190-second timeout, including cold setup and model download, with a 10-second kill grace. This is a wrapper timeout, not an overall deadline for the paired command. `run.minutes` reports observed wall time for a paired rehearsal. A paired run of three seeds took about 51 minutes in our rehearsals.
- **Output.** Each invocation needs a scorer summary and finite case scores: 24 (four each for HPLC, PPMS, potentiostat, CSTR, Manual2Driver and ScreenCheck) when the jail preflight passes, and 20 (the same without Manual2Driver) when it fails. `receipt.json` records case-identity digests, launch settings, exit codes and timings. The aggregate exists only if every pair matches for the cases that ran: cases average within each suite, then repeats, then the six suites are weighted equally.

Timing from an earlier rehearsal, not the nominee: the u100 adapter on one NVIDIA RTX PRO 6000 Blackwell Server Edition (tensor parallelism `1`, cache-seeded, not a Hub revision). Stock took **655.080 s**, u100 **524.475 s**, the paired command **1,180.070 s**. This rehearsal used cached weights and did not measure training. Source: private terminal receipt.

### Host requirements

The host needs Bubblewrap (`bwrap`), util-linux (`unshare`), uidmap (`newuidmap`, `newgidmap`) and a root process with subordinate UID and GID ranges of at least two IDs in `/etc/subuid` and `/etc/subgid`. The container must allow the needed namespaces, an unmasked procfs source for a private `/proc`, and a writable local temporary filesystem that permits ownership changes. The wrapper checks all of this in a preflight (`jail_preflight` in `eval_command.sh`). It installs no sandbox tools and escalates nothing, and a failed preflight does not stop the run.

Use a disposable environment without sensitive mounts or credentials. The 40m 50s run timed the scoring command, with anonymous downloads, from a fresh clone at 9775e646. That [anonymous cold run](EVIDENCE.md#cold-judge-command-rerun) returned 144 numeric outcomes on one A100; its setup was not timed separately.

A second timed cold run from fork checkout `861c7d46` scored 0.680139 tuned vs 0.015453 stock (+0.664686), with 144/144 numeric outcomes, including six scored stock failures. The [receipt](https://github.com/aktanazat/halo/blob/d9b1afe0c5d9cba2460413b2a8c8de8c43780a9a/competition/results/COLD-JUDGE-RERUN-861c7d46.json) records scored-path comparisons with the earlier public checkouts `9775e646` and `717871eb`. The literal command took 43m 7s including anonymous downloads. The setup bounds are 8m 22s to 16m 55s from job and phase clocks, not a single measured interval. The setup bounds end at the initial stock scored call; later downloads and model startups fall inside the evaluation bounds. The command installed SciPy 1.17.1 once into the temporary import directory; apt supplied Bubblewrap, uidmap and util-linux on the cold run host.

<a id="manual2driver-and-the-jail-read-the-preflight-line"></a>

### Manual2Driver: preflight is not per-case confinement

**Bubblewrap checks the host setup only.** During scoring, model-written drivers run as subprocesses inside the judge container without per-case filesystem or network confinement. A failed Bubblewrap preflight can omit the suite even when the command exits 0. Check the preflight and each arm directory for `jail_unavailable.txt`. Exit status and the receipt's `matched` status indicate matched cases, not Section 3 eligibility. The wrapper leaves `eligible_for_section_3` false in every mode.

The separate live console requires network-disabled Bubblewrap for Manual2Driver and has no unisolated fallback. The isolated training-time path is separate from both.

- **Preflight passes.** The log message `Manual2Driver sandbox preflight: isolated Bubblewrap, network disabled` describes the host check. It does not describe how the driver runs during scoring, and the log does not report a per-case confinement backend.
- **Preflight fails** (`Manual2Driver jail_unavailable: <error>` on stderr, `jail_unavailable.txt` written). Only the five other suites run. `eval_command.py` records Manual2Driver as `jail_unavailable` with 0 episodes and score 0, averages that zero into the six-suite mean for both arms, and exits 0 if the five-suite identities match. In a team rerun at separate harness indices, this preflight failed with `Permission denied` in all six arms. Manual2Driver ran no episodes, so we discarded the run.

In the 12 literal Manual2Driver episodes of one nominee run, no failure was an infrastructure or timeout error: all were syntax, missing-class or device-protocol errors. A `driver_grading_error` status alone does not show an infrastructure failure, because a model's invalid checker produces the same status. Classify any transport, mount or harness failure before accepting a score.

## Interpreting Section 3

- Section 3 reports the equal-weight mean of six suites from five complete team runs of the literal judged command. To compare a rerun, check for three matched pairs at indices 0, 1 and 2 and `episodes: 4` for every suite in each arm of each pair. Reject `jail_unavailable`, missing cases and infrastructure failures. Keep scored model failures in the denominator. The Manual2Driver execution caveat above still applies.
- Core-5, TRAIN and shielded results do not substitute for it. The verified TRAIN panel interface covers five suites through a separate runner and does not show TRAIN routing through this command. Manual2Driver has its own isolated TRAIN interface; that isolation is a training-time property.
- Do not pass a raw TRAIN key as the harness seed, and do not run the Core-5 route as a six-suite proof. Keep protected cases and transcripts private, and diagnostic scores out of Section 3.
- **Training and evaluation are separate.** `run.command` and `finetune.eval_command` are the same evaluation command above. `finetune.command` records the original training guest command, not a command for this checkout. See the [final training stage](#final-training-stage) and the [dataset card](DATASET_CARD.md#pinned-dataset-and-access).

## Judge step: general capability check

For the organizer’s general check, use matched items and decoding for the pinned stock and merged models. The team ran the following check on 2,641 items per arm on one A100 with vLLM 0.32.0. The organizers did not score this check, and it is not part of the Section 3 lab score. See the [evidence appendix](EVIDENCE.md#general-capability-check) and [machine-readable receipt](results/retention.json).

| Metric | Paired items | Stock | Tuned | Tuned minus stock (pp) | Paired bootstrap 95% CI (pp) |
|---|---:|---:|---:|---:|---:|
| MMLU exact | 1,000 | 81.600% | 83.100% | +1.500 | [0.000, +2.900] |
| IFEval strict prompt | 541 | 89.094% | 89.279% | +0.185 | [−1.479, +1.848] |
| IFEval loose prompt | 541 | 90.943% | 90.573% | −0.370 | [−2.218, +1.294] |
| GSM8K exact | 500 | 96.200% | 95.800% | −0.400 | [−1.400, +0.600] |
| BFCL simple | 400 | 91.750% | 93.250% | +1.500 | [0.000, +3.250] |
| BFCL multiple | 200 | 87.000% | 89.500% | +2.500 | [−0.500, +5.500] |

MMLU is not MMLU-Pro. The BFCL check measures strict native-call correctness on the pinned simple and multiple subsets; it does not report BFCL's full benchmark aggregate. IFEval strict and loose score the same 541 prompts.

Across these subsets, the largest observed drop was 0.400 percentage points. All six 95% paired bootstrap intervals included zero, at the lower bound for MMLU and BFCL simple and inside the other four. These intervals do not establish equivalence.

## The judge image

On 2026-12-11 we queried the public registry read-only, without Docker, an account or a pull. The manifest for the digest above returned HTTP 200 as `application/vnd.docker.distribution.manifest.v2+json`, its SHA-256 equals the digest, and the tag `vllm-0.32.0-1.3.0` resolves to the same bytes. It lists 60 layers (9,476,505,167 compressed bytes) and the config blob `sha256:1e15df4b1d0296e0e7076f5edd7a77a1e95c98a348ffedd92e4d43da25feebab` (linux/amd64, created 2026-11-30, label `vLLM 0.32.0 (cu13) with NCCL weight transfer + routed-experts capture + tool calling`), whose SHA-256 also matches. This team-reported registry check shows the pinned digest exists and can be read anonymously. It does not verify the headline scores; the evidence appendix gives aggregates and receipt hashes, not the underlying receipts.

## Status

- **Nominee.** `prod-unioni-lr4e6-b23b4596aa-u10`. The merged model `labos-halo/gemma-4-26b-a4b-lab-os-merged` is public at revision `c49843852322be6d949a8776e828b69ac75f7274`, the adapter `labos-halo/gemma-4-26b-a4b-lab-os-lora` at `d39aa73cbc79a4db6cd145a8fca583fa86cdec0c`, on base `google/gemma-4-26B-A4B-it` at `4d7ae4984b7db7de8f8457170b3f1a419ee76d52`. A private merge-manifest digest is not a Hub revision.
- **Score.** Across five complete runs of the literal eval command, the six-suite mean was 0.682576 versus 0.017555 for stock, a paired gain of 0.665022. The team measured these scores. The two earlier team rehearsals used the candidate merge revision; the three public-tree runs used the [published revision with matching model weights](MODEL_CARD.md). See the [evidence appendix](EVIDENCE.md#matched-run-evidence) for individual runs and the [writeup](WRITEUP.md#what-the-result-does-not-establish) for exposure and selection limits. All five runs reuse the same public cases at harness indices 0 to 2 that we used for checkpoint selection. They measure repeatability on those cases, not performance on fresh judge cases.
- **Third public-tree rerun.** The [summary](results/PUBLIC-TREE-RERUN-3.json) records the team run at `f78609b8`, not a new measurement on the final submission. It recorded all 144 planned outcomes, with six stock model failures scored zero.
- **Run fields.** Section 2 `run.*` summarizes the team's judge-image timings (receipts not included): one A100 80GB PCIe, about 51 minutes for one paired run, measured on Azure ML, not judge hardware.
- **Cold-load scope.** The [aggregate-only JSON](results/COLD-JUDGE-RERUN.json) records the separate sixth team run. It reused the same selection cases and did not verify per-case confinement. Earlier training-time Manual2Driver isolation checks used a separately provisioned path and do not apply to scoring.

What the repository includes and leaves out:

- **Included:** the Lab OS harness (`projects/lab_os`, which provides `lab_os` and `evals`). The judged command imports it.
- **Stubbed:** the powder-diffraction environment is replaced by a stub that raises. Its data banks and the vendor wheel are not included, and none of the six scored suites uses it.
- **Not included:** the internal notes and the proposal. The full environment, including the replaced one, is in the private team repository, with access on request.
- **Pinned separately:** the 602-row dataset; see its [access status, revision and rights](DATASET_CARD.md#pinned-dataset-and-access).
