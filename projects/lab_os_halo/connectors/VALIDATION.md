# Simulator validation against reference models

All instruments, data and replays are simulated. No real hardware was used.

Four comparisons check whether the simulators reproduce the behavior expected from their mathematical models. The references use separate numerical implementations or analytical expressions; they are not experimental data. Each comparison below is limited to the stated signals, cases and assumptions.

| Simulator and reference | Observed difference | Acceptance limit | Cases |
|---|---|---|---|
| CSTR vs Cantera | Reactor temperature: 0.00382 mK max; lagged sensor: 1.20 mK max | 0.20 mK; 2.0 mK | 162 public samples across four runs |
| CSTR vs Cantera | Equilibrium temperature: 8.90e-8 K max; warning time: 0.00254 ms difference | 1e-4 K; 20 ms | 215 matched roots; one warning and quench scenario |
| HPLC vs retention and van Deemter plate theory | Fitted retention: 0.00418 s max; plate count: 0.206% max; peak area: 0.0704% max | 0.06 s; 2%; 1% | Three peaks per method across four methods |
| Cyclic voltammetry vs Randles-Sevcik and finite differences | Reversible peak-current error: 1.78% max; whole-trace RMSE: 1.38% of reference peak max | 4%; 1.5% | 65 traces across 18 cells, including non-reversible cases |
| Cyclic voltammetry vs Nicholson | Simulator peak-separation error: 9.07 mV max | One sampling step plus 4 mV | Near-symmetric charge transfer |
| Impedance spectra vs Randles circuit fit via impedance.py | Four fitted parameters: 1.24% or less; complex fit RMS: 0.262% max | 2% for series resistance, 3% for other parameters; 0.5% RMS | Six spectra, 28 frequencies each |
| Impedance spectra vs linear Kramers-Kronig check | RMS residual: 0.237% max; analytic noise-free input: 0.156% max | 0.5%; 0.25% | Same six spectra and matched reference inputs |

**Where they differ.** The CSTR lagged sensor is more sensitive to integration resolution than the reactor temperature. The HPLC reference and simulator share a peak-shape family, and the plate count depends on how extra-column variance and gradient compression are handled. The CV simulator used a coarser time grid: peak potentials differed by up to 4.70 mV, and a simple ohmic correction underpredicted shifts by up to 6.55 mV. The impedance fit recovers parameters of the expected circuit; the small residual is not evidence that the circuit is unique.

### Methods and reproducibility

- [Stirred tank and chromatography](validation/README_cstr_hplc.md): reactor and thermocouple traces, equilibrium branches, chromatograms, fitted widths and calibration. Case-level data: [CSTR](validation/results/cstr_cantera.json), [HPLC](validation/results/hplc_platetheory.json).
- [Electrochemistry](validation/README_cv_eis.md): peak-current scaling, Nicholson curve, iR effects, finite-difference trace comparison, Nyquist and Bode figures. Case-level data: [CV](validation/results/cv_randles_sevcik.json), [EIS](validation/results/eis_randles.json).

The linked reports give individual tolerances, assumptions and commands to regenerate each figure and JSON report. These are separate from the byte-equivalence tests that exercise the protocol connectors.
