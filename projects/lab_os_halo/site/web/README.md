---
title: Lab OS
emoji: 🧪
colorFrom: gray
colorTo: gray
sdk: static
pinned: false
---

# Lab OS

All instruments, data and replays are simulated. No real hardware was used.

The static submission site presents the Halo `ft-gemma` entry: one tuned Gemma 4 model evaluated on six simulated lab jobs.

- Overview shows the earlier-checkpoint PPMS readback and links to the paired team scores.
- Demos shows fixed simulator recordings and two genuine vendor-software clips using an emulated instrument. The vendor clips were not scored.
- Live separates the Hugging Face status feed and earlier-checkpoint TRAIN replays from the submitted-model recording linked on Reproduce. Playback does not run a model.
- Method, Results and Writeup describe training, paired team scores on reused public selection cases, and their limits. Manual2Driver describes the driver suite; Reproduce explains how to watch without a GPU or rerun both arms.
- Team lead: @davrens101. [Submission repository](https://github.com/aktanazat/halo/tree/lab-os-ft-gemma).

Build locally with `npm ci` and `npm run build`. Vite builds all nine routes into `dist/`. Use `npm run preview` for the production build. Serve the complete output as static files; only the Live page contacts the Hugging Face feed.
