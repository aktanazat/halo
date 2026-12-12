# Potentiostat simulation checks

All instruments, data and replays are simulated. No real hardware was used.

- **Cyclic voltammetry (CV):** The peak current followed the expected square-root dependence on scan rate and diffusion. Across 65 traces on 18 cells, the worst whole-trace error against an independently written finite-difference solver was 1.38% of peak current. Peak potentials differed by up to 4.70 mV on a 5.56 to 6.67 mV sampling grid.
- **Electrochemical impedance spectroscopy (EIS):** The open-source `impedance.py` package recovered all four expected circuit parameters to within 1.24% across six cells. The worst linear Kramers-Kronig consistency residual was 0.24% of impedance magnitude.
- **Scope:** The reference methods and simulator use the same physical model family. These checks test the implementation, not agreement with experiments or real instruments.

## Cyclic voltammetry

The public `run_cv` tool returned simulated triangular sweeps from 0.01 to 1.0 V/s. The Randles-Sevcik comparison used the faradaic anodic peak after subtracting the double-layer current. Its reversible prediction is `0.4463 n F A C sqrt(n F v D / (RT))`. The diffusion check used eight fast-kinetics cells at a fixed scan rate; area, concentration, temperature and electron count are fixed and were not varied.

| Check | Observed | Tolerance |
| --- | ---: | ---: |
| Randles-Sevcik peak-current error, ψ ≥ 5 | 1.78% max | 4% |
| Scan-rate exponent, simulator / reference | 0.4988 / 0.4984 | 0.5 ± 0.03; mutual difference ≤ 0.01 |
| Diffusion exponent, simulator / reference | 0.5026 / 0.5010 | Simulator: 0.5 ± 0.04 |
| Whole-trace RMSE, raw / half-sample-aligned | 1.38% / 0.69% max | 1.5% / 1.0% |
| Peak current / peak potential error vs. reference | 1.60% / 4.70 mV max | 2% / half a sampling step + 3 mV |
| Peak separation at highest ψ, after estimated iR correction | 65.27 mV vs. 56.99 mV reversible limit | One sampling step + 3 mV |
| Nicholson peak-separation error, simulator / reference | 9.07 / 4.67 mV max | One sampling step + 4 mV / 6 mV |
| Cathodic-to-anodic ratio, switching-current corrected | 1.007 to 1.022 | 1 ± 0.04 |
| Peak midpoint vs. formal potential, ψ ≥ 5 | 0.69 mV max | 4 mV |
| Separation shift upon removing 85% iR compensation | 6.72 to 33.97 mV | Within 3 mV of finite difference; within one sampling step + 1.5 mV of the ohmic estimate |
| Peak change on refining the finite-difference time and space grids | 0.012% max | 0.5% |

The Nicholson (1965) working-curve comparison used near-symmetric transfer coefficients. The corrected simulator separation ranged from 65.73 to 215.51 mV as ψ ranged from 0.106 to 27.29. The most reversible cell at the slowest sweep, in a separate rate series, approached but did not reach the reversible limit.

The finite-difference solver uses an expanding spatial grid and implicit Euler time steps, with Butler-Volmer flux solved at the interface. It shares no solver code with the simulator and is implemented here with NumPy and SciPy rather than a dedicated voltammetry package. The comparison uses 16 reference time steps per simulator interval, and the whole-trace RMSE is normalized by the reference faradaic peak magnitude.

**Where the results differ:** The simulator integrates diffusion history with piecewise-constant flux on its coarser time grid. Peak separation averaged 0.87 sample steps wider than the reference; evaluating the reference half a sample earlier reduced the median trace error from 1.05% to 0.44%. That diagnostic does not replace the raw comparison. The finite switching window and seeded current noise affect peak estimates; the reversible limit does not include either.

The simple ohmic estimate, `ΔR × (i_pa + |i_pc|)` using the average total peak currents across the compensation settings, underpredicted the simulated shift by up to 6.55 mV and the finite-difference shift by up to 7.04 mV. The largest relative error against the reference shift was 26.1% (limit 30%). The drop also alters the effective waveform during the sweep, so translating the peaks by their respective ohmic drops is approximate.

Figures: [CV traces and residuals](figures/cv_overlay.svg), [peak-current scaling](figures/cv_randles_sevcik.svg), [Nicholson curve](figures/cv_nicholson.svg), [iR compensation](figures/cv_ir_shift.svg).

## Electrochemical impedance spectroscopy

Each public `run_eis` call provided 28 frequencies from 0.5 Hz to 100 kHz at 5 mV excitation. `impedance.py` 1.7.1 fit both components with modulus weighting using `R0-p(R1-W1,C1)`. Initial guesses came only from the spectra. The expected series resistance and capacitance came from the cell snapshot. At equal species concentrations `c` and diffusivities `D`, the analytic expectations are `Rct = RT/(n²F²Ak0c)` and `Aw = 2RT/(n²F²Ac sqrt(2D))`, with `Z_W = Aw(1-j)/sqrt(2 pi f)`.

| Check on six spectra | Worst observed | Tolerance |
| --- | ---: | ---: |
| Series resistance error | 0.132% | 2% |
| Charge-transfer resistance error | 1.23% | 3% |
| Warburg coefficient error | 0.073% | 3% |
| Double-layer capacitance error | 0.975% | 3% |
| Complex RMS residual, fitted / analytic Randles spectrum | 0.262% / 0.268% | 0.5% each |
| Linear Kramers-Kronig residual, simulator / noise-free analytic input | 0.237% / 0.156% | 0.5% / 0.25% |

**Where the results differ:** The simulator adds seeded noise to both impedance components. `impedance.validation.linKK` fits both components over the finite measurement band with `c=0.85`, at most 20 RC terms, and the optional series capacitor for low-frequency behavior. The noise-free analytic input still has a residual because this finite RC basis approximates a diffusion impedance; the extra capacitor is part of the consistency check, not the fitted physical circuit. The residual is the RMS complex error normalized pointwise by `|Z|`; a small value is not proof of a unique circuit or of experimental validity.

Figures: [Nyquist spectra](figures/eis_nyquist.svg), [Bode spectrum](figures/eis_bode.svg), [parameter errors](figures/eis_params.svg), [consistency residuals](figures/eis_kk_residual.svg).

## Reproduce

With `lab_os` and `connectors` on the Python path, run `python -m connectors.validation.cv_randles_sevcik` and `python -m connectors.validation.eis_randles`. Both commands write SVG and PNG figures and JSON reports with case-level metrics, thresholds, pass flags and software versions: [CV results](results/cv_randles_sevcik.json) and [EIS results](results/eis_randles.json).
