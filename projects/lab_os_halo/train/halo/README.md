# Halo SFT launcher

All instruments, data and replays are simulated. No real hardware was used.

This directory holds the Halo supervised fine-tuning launcher. The shipped checkpoint did not come from it. The checkpoint came from the RL continuation described in `competition/submission.yaml` (union-I, learning rate 4e-6, save u10). The launcher is the closest training entry that ships in this repository. Running it is a different recipe (SFT on the released rows) and not a replay of the submitted checkpoint.

| File | What it does |
|---|---|
| `launch.sh` | Runs one Halo SFT job inside the official Halo image. It checks the config hash, the Halo source hash and the training-file hash, runs the Halo trainer, and writes run metadata next to the checkpoints. It refuses any CLI override of the config. |
| `sft_labos.yaml` | The pinned training config. It names the training file and the output directory. `launch.sh` requires its hash. |
| `stage_train.py` | Writes the 602 released rows of the training dataset to the file path `launch.sh` reads, checks the digest of those rows, and prints the SHA-256 of the staged file. |

## Inputs

- The training dataset `labos-halo/lab-os-train` at revision `e7150ff672e5524162f986b6e2c86b0b5232818f`. It is private until release, so `hf download` needs a login with access before then.
- The Halo image, with the Halo source staged and `HALO_SOURCE_ROOT` pointing at it. `halo_source.py` lists the pinned source files and their hashes.
- Two GPUs (`HALO_WORLD_SIZE=2`).
- `HALO_CONFIG`, `HALO_CONFIG_SHA256`, `HALO_WORLD_SIZE` and `HALO_RUN_KIND` in the environment. The `finetune.command` field of `competition/submission.yaml` shows the full invocation, including the dataset download and the staging step.

## Scope

- `stage_train.py` writes each released row once. The recorded training schedule had 700 slots, with 98 rows seen twice. The staged file does not repeat them.
- Nothing here is part of the judged route. The judged route is `projects/lab_os_halo/submission/eval_command.py`.
- The other files in this directory (`smoke.sh`, `parity.py`, `preflight.py`, `merge_export.py`, `publish_adapter.py` and the `c1_*` scripts) are the supporting tooling and checks from the same preparation. They are not needed to read or run the judged route.
