# Judge route: rerun stock against the tuned model

All instruments, data and replays are simulated. No real hardware was used.

One literal command scores stock Gemma and the tuned model on the same cases. It needs no other input, and one paired run takes about 51 minutes on one A100 80GB PCIe.

## Section 5: score stock and trained on matched cases

From the submitted checkout root, inside `public.ecr.aws/whitecircle/halo@sha256:d52223b873a9e58f281591b1fb1f149d8fd5a75da2ed44ddb6cf18c729f930db` (tag `vllm-0.32.0-1.3.0`, vLLM 0.32.0), run the literal `finetune.eval_command` once:

```
python3 -B projects/lab_os_halo/submission/eval_command.py --seeds 3
```

No other arguments or environment variables are needed. Run it in the submitted checkout: the harness (`projects/lab_os/evals/serve_eval.py` and the Lab OS code it imports) is submission code and does not exist at the Halo base. The wrapper pins stock Gemma and runs stock and the merged model on the official harness seeds `0`, `1` and `2` (harness indices, not raw TRAIN episode keys).

| Optional override | Behavior |
|---|---|
| `VLLM_MODEL` and `VLLM_REVISION` | Set both to override the merged Hub model ID and its full revision. Otherwise the wrapper uses `finetune.checkpoint` at `extra.merged_revision`. Do not pass stock, an adapter, a local path or an endpoint. |
| `LABOS_EVAL_OUT` | An unused directory under an existing writable parent. Default: `eval-runs/<UTC timestamp>` under the checkout root, one directory per model and seed. |
| `VLLM_TP` | Positive tensor-parallel size, default `1`, used for both models. |

The wrapper rejects `LABOS_PRIVATE_MERGE_DIR`. For a cold qualification, use a fresh Hub cache and a credential-free environment.

### What the evaluator does

- **Setup.** Local inference with eight workers, four cases per suite, greedy decoding, top-p 1.0, repetition penalty 1.0. A hash-locked SciPy wheel goes into a temporary import directory; image packages are untouched.
- **Seeds.** `--seeds N` is a positive count, and both arms run at harness indices `0` through `N-1`. The evaluator derives the episode keys; the wrapper checks that `(suite, harness index, episode index, episode_seed)` matches between stock and tuned. The command accepts no index list and no raw episode keys.
- **Time.** The wrapper caps each model and seed invocation at 7,190 s, cold setup and model download included. A paired run of three seeds took about 51 minutes in our rehearsals.
- **Output.** Each invocation needs a scorer summary and finite case scores: 24 (four each for HPLC, PPMS, potentiostat, CSTR, Manual2Driver and ScreenCheck) when the jail preflight passes, and 20 (the same without Manual2Driver) when it fails. `receipt.json` records case-identity digests, launch settings, exit codes and timings. The aggregate exists only if every pair matches: cases average within each suite, then repeats, then the six suites are weighted equally.

Timing from an earlier rehearsal, not the nominee: the u100 adapter on one NVIDIA RTX PRO 6000 Blackwell Server Edition (tensor parallelism `1`, cache-seeded, not a Hub revision). Stock took **655.080 s**, u100 **524.475 s**, the paired command **1,180.070 s**. Cold anonymous Hub timing was not measured, and none of this is training time. Source: private terminal receipt.

### Host requirements

The host needs Bubblewrap (`bwrap`), util-linux (`unshare`), uidmap (`newuidmap`, `newgidmap`) and a root process with subordinate UID and GID ranges of at least two IDs in `/etc/subuid` and `/etc/subgid`. The container must allow the needed namespaces, an unmasked procfs source for a private `/proc`, and a writable local temporary filesystem that permits ownership changes. The wrapper checks all of this in a preflight (`jail_preflight` in `eval_command.sh`). It installs no sandbox tools and escalates nothing, and a failed preflight does not stop the run.

### Manual2Driver and the jail: read the preflight line

**A missing jail can skip Manual2Driver and still exit 0.** Before accepting an aggregate, read the preflight line in the run log and look for `jail_unavailable.txt` in the output directory. This is evaluator-side behavior and we did not change it.

- **Preflight passes** (`Manual2Driver sandbox preflight: isolated Bubblewrap, network disabled`). Manual2Driver drivers still run as local `python -I` subprocesses in the judge container: 20 seconds per case, no filesystem or network jail. In this repository the path is `projects/lab_os_halo/submission/eval_command.sh` (lines 91-99), `projects/lab_os/evals/serve_eval.py` (265-273, default `evals.run_baselines`), `projects/lab_os/evals/run_baselines.py` (269, `LabTask` with no `fuzz_runner`), `projects/lab_os/src/lab_os/halo_env.py` (314 and 333, which forward `None`), `projects/lab_os/src/lab_os/drivers/env.py` (91-92 and 223, which forward the unset runner) and `projects/lab_os/src/lab_os/drivers/chaos_fuzzer.py` (460-471 and 510-518, `SubprocessRunner`: isolated Python `-I`, not a filesystem or network jail). `LAB_OS_REQUIRE_ISOLATED_SANDBOX` belongs to a separate path, `halo_env.py` 828-831 and 895-917, which this route does not take. The preflight shows the host can build the jail, not that cases ran in it, and the log records no per-case backend.
- **Preflight fails** (`Manual2Driver jail_unavailable: <error>` on stderr, `jail_unavailable.txt` written). Only the five other suites run. `eval_command.py` records Manual2Driver as `jail_unavailable` with 0 episodes and score 0, averages that zero into the six-suite mean for both arms, and exits 0 if the five-suite identities match.

In the 12 literal Manual2Driver episodes of one nominee run, no failure was an infrastructure or timeout error: all were syntax, missing-class or device-protocol errors. A `driver_grading_error` status alone does not show an infrastructure failure, because a model's invalid checker produces the same status. Classify any transport, mount or harness failure before accepting a score.

## Interpreting Section 3

- Section 3 reports the equal-weight mean of six suites from two complete team runs of the literal judged command, each using three harness seeds. The Manual2Driver preflight and execution caveat above applies to these scores.
- Core-5, TRAIN and shielded results do not substitute for it. The verified TRAIN panel interface covers five suites through a separate runner and does not show TRAIN routing through this command. Manual2Driver has its own isolated TRAIN interface; that isolation is a training-time property.
- Do not pass a raw TRAIN key as the harness seed, and do not run the Core-5 route as a six-suite proof. Keep protected cases and transcripts private, and diagnostic scores out of Section 3.
- **Training replay is not claimed.** `run.command` and `finetune.eval_command` are both the judged eval command above, which scores both arms in one job. `finetune.command` downloads the pinned dataset revision, stages its released rows with `projects/lab_os_halo/train/halo/stage_train.py`, and runs the Halo SFT launcher `projects/lab_os_halo/train/halo/launch.sh` with its pinned config. The dataset is private until release, and the run needs the Halo image and 2 GPUs. The nominee itself was trained as an RL continuation in a private Azure ML job (`aml_guest.py` and `launch.json` are not in this tree), so the command is a different recipe and not a clean-checkout replay. Section 2 asks for a clean single-node command on the public image that installs nothing, downloads only public inputs, passes `--report_to=none` and also runs on the Halo base (`db5cca3f2f529557a50dc9c76d116469dfbbdb32`, whose only training entry point is `scripts/training/sft.py`). We do not have a training command that meets this. The historical continuation used eight H100s and the draft config two GPUs, and neither establishes a replay. The trainer seed of the earlier development adapter (B100) and the loaded training image digest were not recorded, and we do not infer them. A real replay needs the exact parent and continuation recipe and the ordered optimizer inputs, including the initialization checkpoint, and must record GPU type and count, image digest, seed and wall time.

## The judge image

On 2026-12-11 we queried the public registry read-only, without Docker, an account or a pull. The manifest for the digest above returned HTTP 200 as `application/vnd.docker.distribution.manifest.v2+json`, its SHA-256 equals the digest, and the tag `vllm-0.32.0-1.3.0` resolves to the same bytes. It lists 60 layers (9,476,505,167 compressed bytes) and the config blob `sha256:1e15df4b1d0296e0e7076f5edd7a77a1e95c98a348ffedd92e4d43da25feebab` (linux/amd64, created 2026-11-30, label `vLLM 0.32.0 (cu13) with NCCL weight transfer + routed-experts capture + tool calling`), whose SHA-256 also matches. This shows the pinned digest exists and can be read anonymously. It does not replace the run receipts in the writeup.

## Status

- **Nominee.** `prod-unioni-lr4e6-b23b4596aa-u10`. The merged model `labos-halo/gemma-4-26b-a4b-lab-os-merged` is public at revision `c49843852322be6d949a8776e828b69ac75f7274`, the adapter `labos-halo/gemma-4-26b-a4b-lab-os-lora` at `d39aa73cbc79a4db6cd145a8fca583fa86cdec0c`, on base `google/gemma-4-26B-A4B-it` at `4d7ae4984b7db7de8f8457170b3f1a419ee76d52`. A private merge-manifest digest is not a Hub revision.
- **Score.** Two runs of the literal command on the official image gave a six-suite mean of 0.685207 against 0.016430 for the paired stock arms (runs 0.680897 and 0.689517, three harness seeds each). These are team rehearsals, not an official score.
- **Run fields.** Section 2 `run.*` comes from the judge-image receipts: one A100 80GB PCIe, about 51 minutes for one paired run, measured on Azure ML.
- **Cold-load scope.** A full anonymous cold load was not verified. Historical jobs established the image identity and that isolated Manual2Driver can run on a compatible GCP guest, using separately provisioned isolation and private model staging, not the anonymous command above. The pinned stock shard accepted an anonymous HEAD request.

What the repository includes and leaves out:

- **Included:** the Lab OS harness (`projects/lab_os`, which provides `lab_os` and `evals`). The judged command imports it.
- **Stubbed:** the powder-diffraction environment is replaced by a stub that raises. Its data banks and the vendor wheel are not included, and none of the six scored suites uses it.
- **Not included:** the internal notes and the proposal. The full environment, including the replaced one, is in the private team repository, with access on request.
- **Published separately:** the 602 training rows, at [`labos-halo/lab-os-train`](https://huggingface.co/datasets/labos-halo/lab-os-train/tree/e7150ff672e5524162f986b6e2c86b0b5232818f) revision `e7150ff672e5524162f986b6e2c86b0b5232818f`. The rights and overlap limits are in `competition/DATASET_CARD.md`.
