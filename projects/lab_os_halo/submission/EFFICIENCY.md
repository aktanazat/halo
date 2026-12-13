# Efficiency measurements

All instruments, data and replays are simulated. No real hardware was used.

| Measurement | Baseline | Measured change |
|---|---:|---:|
| Offline SciPy install wall time, median | 17.666 s | 2.946 s |
| Offline SciPy install child CPU time, median | 17.734 s | 2.986 s |
| SciPy installs per six-launch evaluation plan | 6 | 1 |
| Mobile Overview Lighthouse transfer | 89,481 bytes | 81,500 bytes |

**Evaluator setup.** Three repetitions per arm used the same Linux CPython 3.12 host and a hash-pinned local wheel (`02ae3b274fde71c5e92ac4d54bc06c42d80e399fec704383dcd99b301df37458`). The cache-only change retains all six launches in their original order. Both arms produced the same installed-content SHA-256 (`58a34784e076891594e89ca42170748a9f981e459d6644fcc10dfdbf55d24edb`). This comparison measures dependency setup, not full evaluation wall time or GPU score equivalence.

**Replay site.** Lighthouse 13.8.0 medians from three loopback runs per page and form factor compare the measured replay-site build with Space revision `c020ecf389314b3e171cf69d4cf31d8dcf38b4c7`. All 16 comparable page and form-factor pairs transferred 7,934 to 12,670 fewer bytes; Lighthouse performance scores were unchanged in those pairs. Demos had no comparable baseline. Request counts and total blocking time did not uniformly fall. This is a build benchmark, not a measurement of hosted traffic or later site revisions.

## Matched judge-harness action counts

The tuned arm recorded fewer tool or GUI-action attempts per case overall, though not in every suite. We compared 144 paired run-case observations across two [team rehearsals](../../../competition/EVIDENCE.md#matched-run-evidence). Both arms ran the same 72 distinct selection cases twice on harness indices 0 to 2. These were reused cases, not a fresh evaluation or a judge result. The rehearsals ran the candidate merge whose weight files matched the submitted revision byte for byte; the comparison does not establish identical serving behavior on a different route. This page reports aggregate counts, not the team rehearsals’ full action traces. The three public-tree reruns did not retain the traces needed for this analysis.

| Recorded per case | Stock median | Tuned median | Paired median difference | 95% bootstrap interval |
|---|---:|---:|---:|---:|
| Tool or GUI-action attempts | 60 | 23 | −33 | [−35, −33] |
| Attempts with `observation.ok: false` | 54.5 | 0 | −51.5 | [−54.5, −35.5] |

An attempt is one [replay step](../../lab_os/evals/run_baselines.py), including malformed proposals recorded without dispatch. An `ok: false` step is a recorded rejection or failure, not a grade or safety outcome. We included scored model failures. The paired difference is the median of tuned minus stock on each matched case in each run. For each of 10,000 draws (seed 42), we resampled case identities with replacement within each suite, keeping both rehearsals and both arms together for each sampled identity. These intervals describe the measured case mix. On these cases, the paired median difference was positive in Manual2Driver (+8 attempts) and PPMS (+8.5 attempts).

These records do not establish a difference in tokens, model turns, successfully dispatched tool calls, or model latency. The available launcher clocks include setup, and stock always ran before tuned.

The three public reruns took 48.1 to 49.7 minutes for the full command; in the earlier team rehearsals, logged downloads accounted for about 7.7 to 7.9 minutes per rehearsal and server startup for about four minutes across the six arms, while the logs cannot separate model inference from simulator time.
