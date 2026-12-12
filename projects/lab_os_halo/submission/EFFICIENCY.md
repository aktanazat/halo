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
