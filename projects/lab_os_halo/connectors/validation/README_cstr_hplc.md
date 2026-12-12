# Stirred-tank and chromatography validation

All instruments, data and replays are simulated. No real hardware was used.

The stirred-tank simulator and a Cantera reactor network agree on the outlet response to feed and cooling changes, the thermal warning time, and the cold and hot steady branches. Across 162 samples from the public simulator in four runs, the modeled reactor temperature differed by at most 0.00382 mK. The lagged thermocouple had a larger 1.20 mK difference; tighter integration of the simulator's own equations reproduced the Cantera cold-start sensor trace within 0.000118 mK. The warning and quench are a separate public-tool case, not an ignition test on the hot branch.

The HPLC simulator agreed with separate retention and width calculations for three peaks under four methods at 0.62, 0.85 and 1.08 mL/min. The gradients covered elution before, during and after the programmed ramp. Centers fitted to simulated UV traces were within 0.0042 s of the calculated retention times. Peak area stayed linear over eight isocratic injections at four concentrations (2 to 12 uM).

These are implementation checks, not experimental validation. The simulator and the references share the same theory families. The comparisons check units, integration, jacket limits, retention, and peak shape for the cases studied.

## Metrics

The tables use the worst value across the indicated cases. Per-case absolute, relative and RMS errors, method settings, versions and all pass flags are in the linked JSON. Relative CSTR errors use the absolute Cantera value at each sample as the denominator.

| CSTR vs Cantera 3.2.0 | Result | Acceptance limit |
| --- | ---: | ---: |
| Public reactor temperature, max absolute | 0.00382 mK | 0.20 mK |
| Public thermocouple, max absolute / RMSE | 1.20 / 0.487 mK | 2.0 / 1.0 mK |
| Public outlet A, max absolute | 2.66e-8 mol/L | 2e-5 mol/L |
| Public jacket heat, max absolute | 0.000227 W | 0.02 W |
| Three cold equilibria, max temperature / conversion difference | 1.02e-9 K / 1.93e-11 | 1e-4 K / 1e-5 |
| Final public sample vs cold equilibrium, max temperature / outlet A difference | 0.0201 mK / 2.49e-5 mol/L | 2.0 mK / 2e-4 mol/L |
| Public thermal warning time | 0.00254 ms difference | 20 ms |
| Equilibrium temperatures over 121 coolant settings, 215 matched roots | 8.90e-8 K | 1e-4 K |
| Ignition and extinction coolant temperatures, max difference | 1.13e-8 K | 1e-4 K |
| Tool-free integrations across both stable branches and both jacket limits, max temperature difference | 0.00860 mK | 0.20 mK |

| HPLC vs retention and plate theory | Result | Acceptance limit |
| --- | ---: | ---: |
| Closed-form retention vs quadrature, max absolute | 8.88e-16 min | 1e-8 min |
| Fitted retention vs theory, max absolute | 0.00418 s | 0.06 s |
| Fitted plate count, max relative | 0.206% | 2% |
| Fitted peak area, max relative | 0.0704% | 1% |
| Resolution, theory vs internal simulator value | 1.78e-15 absolute | 1e-8 absolute |
| Resolution from fitted widths, max relative | 0.0493% | 1% |
| Area calibration, worst slope error / absolute intercept | 0.0177% / 0.00133 mAU min | 1% / 0.02 mAU min |
| Area calibration, lowest R² | 0.999998 | At least 0.999 |
| Predicted UV trace vs public trace, worst RMSE | 0.0577 mAU | 0.075 mAU |

## Tolerances

- **CSTR:** The public simulator uses RK45 (relative tolerance 2e-6); Cantera uses CVODES (1e-10). The public limits leave room for the faster sensor time scale and finite settling time. The numerical comparison of the heat balances uses tighter limits than the public sensor comparison. The warning-time limit is one independent Cantera sampling bracket (20 ms); the reported difference is interpolated, not an event clock with microsecond precision. The steady curves use bracketed roots and bounded fold searches.
- **HPLC:** The formula-to-quadrature and model-resolution limits allow floating-point roundoff. The fitted limits allow the 0.01 min sample spacing and 0.06 mAU simulated noise; continuous fitting can estimate a peak center between sample times. The wider plate-count tolerance accounts for the sensitivity of width-based inference, especially after removing extra-column variance.

## Where they differ and why

- **Reactor balances:** The simulator uses constant density and volumetric heat capacity. Cantera uses an ideal condensed phase with an explicit inert solvent and equal species molar volumes, molar masses and heat capacities. The rate and heat of reaction are matched using the seeded parameters for one irreversible reaction. The lagged sensor is a tiny thermal reactor with negligible heat back-action. A wall callback implements the simulator's one-sided 4500 W jacket limit, including its zero-removal case; a stock linear wall alone does not do this.
- **Thermal operating limits:** Only fault-free public operation is tested. For a fixed 70% jacket duty, the equilibrium folds are at coolant temperatures of 295.623 K (ignition) and 283.825 K (extinction). At 290 K coolant, the tank equilibria are 320.661, 348.465 and 379.423 K; the outer two are locally stable by linearizing the simulator equations at those roots. Not all nearby hot roots are stable. The public warning can stop a run before reaching the upper branch, so the hot-branch and jacket-limit traces use a read-only call to the simulator balance, not the tool interface. This does not test fault behavior or protection at a real plant.
- **Retention and dispersion:** The Snyder linear-solvent-strength comparison uses `ln(k) = ln(kw) - S phi`, a dwell-delayed solvent ramp and a travelling-gradient clock. The integral of `1/k` up to `t_R - t_0` equals `t_0`. Independently, geometry and flow give the interstitial velocity; `H = A + B/u + C u` gives `N = L/H`. The column time width is `t_R/sqrt(N)` for an isocratic run. The simulator's gradient approximation substitutes the local `t_0(1 + k_exit)` for elapsed retention time before adding 0.008 min extra-column width in quadrature. Using the isocratic formula for the later gradient peaks would overestimate plate count roughly twofold.
- **Peak shape and resolution:** The fits estimate retention centers, widths, areas and a linear baseline from the public trace. The Gaussian and exponentially modified Gaussian components share a center and width; the tail fraction and decay time are fixed at the simulator's settings. The area and resolution claims apply to the separated peaks tested, not crowded peaks or other tail laws. Resolution uses the Gaussian/EMG mixture variance and center separations rather than apex separations; the simulator's recorded value is read from its injection evidence.

## Reproduce

From an environment with the simulator and `connectors` importable, run:

```sh
python -m connectors.validation.cstr_cantera
python -m connectors.validation.hplc_platetheory
```

These regenerate [CSTR metrics](results/cstr_cantera.json), [HPLC metrics](results/hplc_platetheory.json), and the SVG/PNG figures. See the [CSTR transients](figures/cstr_outlet_transients.svg), [thermocouple residuals](figures/cstr_thermocouple_residuals.svg), [steady branches](figures/cstr_steady_branches.svg), [UV chromatograms](figures/hplc_chromatograms.svg), and [plate count and area checks](figures/hplc_plate_count_and_area.svg).
