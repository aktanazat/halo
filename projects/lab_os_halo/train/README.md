# train

Training reproduction. `halo/` configures and launches the Halo LoRA run (`sft_labos.yaml` is the pinned recipe, `launch.sh` the entry point) with preflight and export checks. `sft/` builds and audits the SFT data (see its README), and `rollouts/` samples teacher trajectories for it.

All instruments, data and replays are simulated. No real hardware was used.
