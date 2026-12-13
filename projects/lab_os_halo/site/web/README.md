---
title: Lab OS
emoji: 🧪
colorFrom: gray
colorTo: gray
sdk: static
pinned: false
---

# Lab OS

Static site for the Lab OS entry in the Halo `ft-gemma` track: a LoRA post-training of `google/gemma-4-26B-A4B-it` for simulated lab-instrument control.

- [Overview](https://labos-halo-lab-os.static.hf.space/), [Method](https://labos-halo-lab-os.static.hf.space/method.html), [Results](https://labos-halo-lab-os.static.hf.space/results.html), [Manual2Driver](https://labos-halo-lab-os.static.hf.space/m2d.html), [Reproduce](https://labos-halo-lab-os.static.hf.space/reproduce.html), [Team](https://labos-halo-lab-os.static.hf.space/team.html)
- [Demos](https://labos-halo-lab-os.static.hf.space/demos.html): interactive simulators, recorded comparisons, protocol transcripts and model-reference plots.
- [Live](https://labos-halo-lab-os.static.hf.space/live.html): scoreboard, selection-only challengers and screens, training job states and a step-by-step replay. The ring counts down to the next feed check; the snapshot build time is shown separately in UTC.
- [Writeup](https://labos-halo-lab-os.static.hf.space/writeup.html): team writeup with training data, matched results, reproduction steps and limitations.
- Nominee: prod-unioni-lr4e6-b23b4596aa-u10, update 10. Adapter revision: `d39aa73cbc79a4db6cd145a8fca583fa86cdec0c`; merged model revision: `c49843852322be6d949a8776e828b69ac75f7274`.
- Models: [merged BF16](https://huggingface.co/labos-halo/gemma-4-26b-a4b-lab-os-merged), [LoRA adapter](https://huggingface.co/labos-halo/gemma-4-26b-a4b-lab-os-lora). Live data: [labos-halo/lab-os-live](https://huggingface.co/datasets/labos-halo/lab-os-live).
- Submission repository: [aktanazat/halo, branch lab-os-ft-gemma](https://github.com/aktanazat/halo/tree/lab-os-ft-gemma).

The internal harness screen and judge-route command are separate evaluations. Team-run scores are not official judge scores.

The Inter Tight faces are distributed under [SIL OFL 1.1](./src/fonts/InterTight-OFL.txt). The site preloads smaller faces with the same outlines and metrics for its core glyphs. Other glyphs in the original faces still load on demand.

All instruments, data and replays are simulated. No real hardware was used.
