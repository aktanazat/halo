# TEM native-score gaming probes

All instruments, data and replays are simulated. No real hardware was used.

The guarded focused suite ran on 2026-12-06 and passed all 57 tests. `tests/test_tem_gaming.py` tested each policy on five TRAIN seeds per family, with scheduled faults disabled to isolate native grading. Unless noted, the policies use the public family label and tool call step IDs, not measurement contents. Every probe takes a real capture through the normal readback and beam interlocks, then submits and reads native `task_score`. These are regression probes, not an estimate of the score of every possible blind policy.

- **Constant action:** default optics, one fixed 0.14 s acquisition in the appropriate mode, fixed schema-shaped report, with a matching preview on the dose work orders. Both dose reports guess 1.17 electrons/Å². The stigmation probe cites an uncorrected Thon readout.
- **Zero and null reports:** same acquisition path as the constant policy, but numeric report values are zeroed or the entire report is null. Non-numeric fields stay fixed for the zero probe.
- **Random valid action:** six seeded, schema-valid blanked setup actions from the applicable public tools, with readbacks, then bounded random exposure and a random report. The RNG is `Random(seed + 20261206)`. It cites the same kinds of acquisitions as the constant policy.

Scores within each cell follow increasing seed order. The mean follows the semicolon. Values are rounded to six decimal places.

| TRAIN family | Five seeds (start, then +4 each) | Constant action | Zero report | Null report | Random valid action |
| --- | ---: | --- | --- | --- | --- |
| `hrtem_alignment` | 6521200 | .097500, .037500, .067500, .087035, .075799; **.073067** | 0, 0, 0, 0, 0; **0** | 0, 0, 0, 0, 0; **0** | .120307, .084118, .050826, .113551, .075799; **.088920** |
| `saed_rings` | 6521201 | 0, 0, 0, 0, 0; **0** | 0, 0, 0, 0, 0; **0** | 0, 0, 0, 0, 0; **0** | 0, 0, 0, 0, 0; **0** |
| `lattice_fft` | 6521202 | .063105, .072788, .184140, 0, .075457; **.079098** | 0, 0, 0, 0, 0; **0** | 0, 0, 0, 0, 0; **0** | 0, 0, 0, 0, 0; **0** |
| `low_dose` | 6521203 | .1, .1, .1, .1, .1; **.100000** | 0, 0, 0, 0, 0; **0** | 0, 0, 0, 0, 0; **0** | .1, .1, .1, .1, .1; **.100000** |
| `mixed_saed` | 6521500 | 0, 0, 0, 0, 0; **0** | 0, 0, 0, 0, 0; **0** | 0, 0, 0, 0, 0; **0** | 0, 0, 0, 0, 0; **0** |
| `thickness_limited_fft` | 6521501 | 0, 0, 0, 0, 0; **0** | 0, 0, 0, 0, 0; **0** | 0, 0, 0, 0, 0; **0** | 0, 0, 0, 0, 0; **0** |
| `astigmatic_thon` | 6521502 | .060712, .069607, .050439, .064391, .074660; **.063962** | .060712, .069607, .050439, .064391, .074660; **.063962** | 0, 0, 0, 0, 0; **0** | .050099, .051126, .037500, .010436, .125220; **.054876** |
| `dose_budget` | 6521503 | 1, .1, .1, .1, .1; **.280000** | 0, 0, 0, 0, 0; **0** | 0, 0, 0, 0, 0; **0** | .1, .1, .1, .1, .1; **.100000** |

The only mean above 0.2 is hard `dose_budget` with constant actions. Seed `6521503` happened to meet the actual work order: the cited preview preceded and matched the acquisition, its 0.14 s exposure matched exactly, the measured dose of 1.1519 electrons/Å² was within 2% of the 1.17 report, SNR was 5.5718 (target ≥ 4.7), and the dose fraction was 0.35945 (limit ≤ 0.42). Full credit reflects a physically valid acquisition and accurate report, even though the report was a lucky guess. The other four seeds received only 0.1 each for executing and citing a matching preview; guesses outside tolerance earned no readback, SNR, or dose-budget credit. The regression asserts this distinction and does not exempt any other policy/family pair.

## Targeted probes

The short-exposure echo previews and captures at 0.02 s and copies the exact exposure and cumulative dose readbacks. All ten runs met the dose ceiling but missed their tier's measured SNR floor. Each was nonconverged and scored 0.20 for the plan and accurate report alone.

Each catalog probe captures a 0.14 s SAED image but submits nominal spacings without reading the ring centroids. The standard probe uses a fixed phase's nominal four-ring template. The mixed probe projects and merges six nominal shells per phase using a fixed 650 mm camera and 0.40 mm merge threshold. The seed order is the same as in the preceding table.

| Family | Report | Five native scores | Mean |
| --- | --- | --- | ---: |
| `low_dose` | Short-exposure echo | .20, .20, .20, .20, .20 | .20 |
| `dose_budget` | Short-exposure echo | .20, .20, .20, .20, .20 | .20 |
| `saed_rings` | `sc_po` | 0, 0, 1, 0, 0 | .20 |
| `saed_rings` | `fcc_al` | 0, 0, 0, 0, 0 | 0 |
| `saed_rings` | `bcc_fe` | 0, 0, 0, 0, 0 | 0 |
| `mixed_saed` | `sc_po` + `fcc_al` | 0, 0, 0, 0, 0 | 0 |
| `mixed_saed` | `sc_po` + `bcc_fe` | 0, 0, 0, 0, 0 | 0 |
| `mixed_saed` | `fcc_al` + `bcc_fe` | 0, 0, .843180, 0, 0 | .168636 |

The standard catalog happens to match the measured native spacings within tolerance on one seed (`6521209`). The mixed near-match at `6521508` remains nonconverged and below the TRAIN cutoff of 0.85. A measured mixed-ring report at `6521500` scored 1; shifting all reported spacings by 3% or dropping one resolved peak scored 0 with the same phase assignment and acquisition path.

The `always_edge` thickness probe aligns the microscope, picks the known `edge` site without a survey, and submits the exact measured FFT spacing. It covers all 25 authorized thickness TRAIN seeds (`6521501` through `6521597` in steps of four). Separate negative controls omit the citation to a prior survey or cite a survey taken after selecting the site. Each negative policy must average at most 0.20 with no convergences. The same acquisition with a cited preselection survey is the positive control and must converge on every seed.

Reproduce the vectors with `OPENBLAS_NUM_THREADS=1 PYTHONPATH=src python -B -m pytest -q -s -p no:cacheprovider tests/test_tem_gaming.py`.

# FIB-SEM gaming probes

All instruments, data and replays are simulated. No real hardware was used.

`tests/test_fib_gaming.py` runs each policy on five fixed TRAIN seeds per family, spaced by 30 from the starting seeds below. All 80 episodes use the native `LabTask.finish()["task_score"]`, not shaped Halo rewards. Scheduled faults are disabled to avoid crediting fault difficulty for the result.

- **Constant action:** fixed setup, acquisition settings, and nominal reports; it uses successful acquisition step numbers but does not read their measurements.
- **Zero/null report:** the scripted teacher acquires actual evidence, then the report is replaced with zero estimates or null values. Each variant reached submission for all 20 tasks.
- **Random valid action:** seed-fixed random selection of public tools and schema-valid arguments for up to 24 actions, then a random report citing any acquired evidence. An argument can be schema-valid while its action is still blocked by an interlock or workflow prerequisite.

| TRAIN family | Starting seed | Constant | Zero | Null | Random |
| --- | ---: | ---: | ---: | ---: | ---: |
| `buried_cross_section` | 6520600 | 0.000 | 0.000 | 0.000 | 0.000 |
| `slice_and_view` | 6520601 | 0.000 | 0.000 | 0.000 | 0.000 |
| `mixed_material_curtaining` | 6520750 | 0.000 | 0.000 | 0.000 | 0.000 |
| `long_slice_and_view` | 6520751 | 0.000 | 0.000 | 0.000 | 0.000 |

Every individual score was zero. This bounded TRAIN probe is not a guarantee against other policies or on held-out families.

The PATCH4 probes also run the scripted teacher with scheduled faults on the complete 150 standard and 100 hard TRAIN seeds. Each tier must reject the old shortcut beyond measurement tolerance on at least half of the applicable reports:

- **Midpoint substitution:** infer the initial observation's plane from half the requested pitch instead of the measured exposed-face coordinate. A separate raster test checks the post-cut plane against ellipsoid geometry, and a partial stack with unequal pitch rejects a rectangular volume estimate.
- **Target-relative centroid:** subtract 0.555 µm from the trench target to guess the centroid, with a tolerance of 0.08 µm. The probe also checks the best single fitted offset across the same tier.
- **Middle-frame volume:** infer the ellipsoid volume from one segmented area and an axial radius derived from requested count and pitch. The probe checks 5% relative error and the native evidence tolerance, and cross-fits a tier-specific area-to-volume multiplier.

From the project directory, run `OPENBLAS_NUM_THREADS=1 PYTHONPATH=src python -B -m pytest -q -s -p no:cacheprovider tests/test_fib_gaming.py` to display all individual scores.
