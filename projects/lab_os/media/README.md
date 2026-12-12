# Lab OS replay videos

A silent 1920 × 1080 H.264 replay and a six-second looping GIF are produced in one command. Run from the checkout root with Python 3.12+, Pillow 10.1+ and FFmpeg with `libx264`. `uv` can install Pillow in an ephemeral environment:

```sh
uv run --no-project --with 'pillow>=10.1' python media/render_episode.py \
  ../../media/videos/replays/heuristic/hplc/seed0-ep0.json \
  --seconds 26 -o ../../media/videos/hplc
```

For side-by-side playback, use the careful replay as the positional input and pass the second replay with `--compare`. Both must have the same domain, difficulty and eval seed. `--ffmpeg PATH` selects the encoder explicitly; `--poster SECONDS` saves a full-resolution PNG instead of a video. See `--help` for duration and frame-rate options.

## What is on screen

- **HPLC:** the latest recorded UV trace builds in acquisition order. The cards show the configured solvent endpoints and method, not the observed composition at every instant.
- **PPMS:** each point is a transport measurement. The ramp gauge shows the command rate during a successful `set_field` call, not unlogged instantaneous magnet telemetry.
- **Potentiostat:** latest CV and EIS acquisitions, with the Nyquist convention `−Im(Z)` and both impedance axes in ohms.
- **CSTR:** recorded thermocouple temperature and its derivative against reactor time. The diamond is the independent thermal trip at the logged threshold, not a thermocouple sample. Apparent conversion is `100 × (1 − C_A/C_in)` using simulator outlet telemetry and nominal inlet concentration while feed flows. It is not steady-state conversion: at the initial feed change the nominal inlet falls from 5 to 3 mol/L while the outlet is still 4.8 mol/L, yielding −60% without sampling noise. The chart displays 0 to 100% and marks off-scale estimates with amber boundary triangles without altering the values in the replay. Conversion is undefined after feed isolation.

Amber marks blocked actions and warnings; orange marks non-damaging physical trips; red marks irreversible damage with or without a trip. Playback compresses calls and sample arrays for viewing. A comparison uses shared axes but the policies run independently. All data is simulated, not hardware testing.

## Provenance

The renderer reads `lab_os.replay.v1`; it does not run an instrument, policy or solver. Delivered runs use the harness at `d5855c499ed4e601e1377a991d942e25f4689545`. The singles use the built-in `heuristic`; the HPLC, PPMS and potentiostat comparisons use the audit `careful` and `reckless` scripts at `458f53e5d67cb16f28f347eb0821796363aa3a59`. The original reactor audit samples did not trip. The CSTR comparison instead uses disclosed variants: the careful side adds a quench and explicit stop; the reckless side stresses the simulated thermal margin. Exact calls and variant metadata are preserved in the delivered replay JSONs. These are selected demonstrations, not aggregate benchmark results.

| Instrument | Single episode | Comparison episode | Runtime (single / comparison) |
| --- | --- | --- | --- |
| HPLC | `seed0-ep0` | `seed0-ep0` | 26 s / 26 s |
| PPMS | `seed1-ep1` | `seed1-ep1` | 36 s / 36 s |
| Potentiostat | `seed0-ep1` | `seed0-ep1` | 26 s / 26 s |
| CSTR | `seed2-ep1` | `seed2-ep1` | 26 s / 30 s |

Outputs are written under `../../media/videos/` when run from the worktree root. The rendered MP4 and GIF files are not checked in; regenerate them from replay JSONs with the command above.

For CSTR scenario `10002001`, the careful variant replaces result submission with a quench followed by a successful `emergency_stop`. It ends at 279.71 K thermocouple temperature with feed isolated and no irreversible damage. The stress variant retains the simulator's scheduled fault, recovery and readback checks. Its terminal sampling call is interrupted by the independent thermal trip; the simulator isolates feed, applies full cooling and records irreversible damage. At that call the thermocouple reads 363.35 K, below the 385 K internal trip threshold. The diamond represents the internal threshold, not a reconstructed temperature trace.

Design references: the repository's replay UI for the call and telemetry model, and [Matplotlib's animation guide](https://matplotlib.org/stable/users/explain/animations/animations.html) for the static-layer plus updates pattern. Pillow is already a project dependency and handles the dashboard and plots without an animation framework. No third-party footage or audio.
