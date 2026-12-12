# Scanning electron microscopy and EDS

All instruments, data and replays are simulated. No real hardware was used.

`sem` is an opt-in Lab OS instrument. Its integrated silicon drift detector uses the same column, chamber, stage and dose budget as the SEM. Recipes and thresholds below describe this simulator only; they are not procedures or safety limits for real hardware.

## Start, verify and recover

1. Close the chamber with `sem_set_chamber`, choose `high` or `low` vacuum with `sem_set_vacuum`, then advance the clock with `sem_wait`. A 22 s wait covers the simulated pump-down, but always verify `vacuum_ready` in `sem_status`. High vacuum settles at 0.003 Pa; low vacuum settles at 35 Pa.
2. Resolve warnings before acquiring data. `sem_service(mode="diagnose")` reports active faults. With the beam blanked, `repair_vacuum` clears a seal fault; start a new pump-down after repair. `calibrate_detector` clears a detector gain fault. A live vacuum loss blanks the beam immediately and logs a physical trip.
3. Use `sem_configure` to change only the desired settings. Blank the beam for working-distance or vacuum changes and before opening or servicing the chamber. Before unblanking, confirm the chamber and settings with `sem_status`. Verify again after enabling the beam and after later setting or stage changes. Changing working distance shifts the focus optimum and the EDS take-off geometry.
4. An exposure uses time and dose. Raster fluence is current times dwell times pixel and frame counts divided by raster area. Stationary EDS uses a calibration-wide lower bound on interaction range, not hidden sample chemistry, to set its footprint radius to the greater of 0.10 µm and 22% of that range. The simulator sums local fluences weighted by kV/5 into a conservative 5 kV-equivalent bound in nC/µm²; this is not a spatial dose map. The briefing gives the limit and `sem_status` reports the accumulated bound. Exceeding the limit irreversibly damages the sample and blanks the beam. `emergency_stop` cancels the episode; `submit_result` ends it. Both blank the beam.

## Make and use an image

| Control | Readback and decision |
| --- | --- |
| Detector | Secondary electrons (`se`) emphasize surface texture and edges. Backscattered electrons (`bse`) emphasize mean atomic number and collect from a broader interaction volume. Find inclusions and measure particles with BSE, then switch to SE to record surface detail. |
| Field and stage | The 128 × 128 raster spans `fov_um`; pixel pitch is the field width divided by 128. Use the wide central field for a survey, then place its measured feature coordinates at the crosshair with `sem_move_stage`. Both stage coordinates are in µm. |
| Focus and stigmators | Reduce the field to at most 30 µm and minimize calibrated optical RMS. The four-frame `sem_focus_series` reports RMS at the verified program and again with a known positive offset on each dial. Squared RMS has quadratic curvature set by the returned focus/stigma scales; interpolate the minima or compare a new sweep. The x, y, and 45° detector widths distinguish directional and rotated blur. The sweep does not change the verified program and is not report evidence. |
| Counts and display | Raise dwell or frame averaging to reduce Poisson noise if time and dose permit. High current also yields more counts but broadens the probe, raises charge and increases EDS dead time. Brightness/contrast alter displayed clipping, not the underlying electron counts. |
| Insulating surface | Streaks and drift grow with charge. Lower kV/current or use low vacuum to neutralize charge at the expense of probe spread. If permitted, a simulated 5 nm carbon coat further suppresses charge. Its suppression multiplies the low-vacuum effect and it adds a carbon contribution to EDS. Apply it only with the sample chamber open, vented and blanked. |
| Particle metrology | Center a 38 µm BSE field at stage origin. Use the complete isolated objects and their area-equivalent diameters, $2\sqrt{A/\pi}$. The simulator thresholds the measured grayscale raster and rejects components that touch its border. Report count, arithmetic mean and population standard deviation in µm. |

`sem_acquire_image` reports calibrated blur, noise, clipping, percentiles, charge, drift, and applicable pixel-derived feature and particle measurements. Localization can be null if the feature fills the frame or contrast is inadequate. `standard` rows contain numeric observations only. `multimodal` and `hard` expose step-scoped PNGs through `LabTask.observation_images`: a 128 × 128 grayscale raster, in-order 64 × 64 focus frames (`image_order`), or a 224 × 112 chart of measured EDS counts. The row generator keeps the numeric JSON and inserts image placeholders on the originating tool reply, with PNG data URIs in row order. Live Halo dispatch still returns JSON text; the offline row path is not a live image transport.

## Collect and interpret EDS

- Use a verified center and working distance near 10 mm. `sem_eds_point` accepts a beam coordinate inside the active field and a dwell in seconds. Cite the point acquisition, not the diagnostic or fit step.
- Choose kV from the *absorption edge*, not the emission line energy. This model admits emission only above the edge and requests at least one confirming line family per reported element at overvoltage of about 2 or more for quantitative evidence. The 2.3 keV group can combine S Kα, Mo Lα and Pb Mα. Use companion lines and the full fit rather than labeling a single peak. At 26.5 kV, Pb Lα can corroborate Pb M, but Mo K is below 2× its 20 keV edge even at the 30 kV maximum; use Mo L. Raising kV also increases the chance of sampling matrix material.
- `sem_eds_point` returns measured counts in 600 channels with centers `0.025 + 0.05*i` keV, count-derived rate, live time, dead time and pileup estimates, and a calibration-wide interaction-range floor. Keep dead time at or below 32% and check charge drift. Reduce current rather than trying to correct a badly piled-up acquisition. Standard point chemistry needs at least 1,800 counts. `sem_eds_analyze` fits measured spectra against nonnegative templates plus continuum and reports atomic percentages, confirming overvoltage and residual. Do not interpret `at_pct` as mass percent.
- `sem_eds_line` visits nine equally spaced x coordinates at fixed y. Its reply includes per-position count totals and diagnostics; `sem_eds_analyze` reports each fitted composition in order. For the interface experiment, span both sides, use the ends for end-member compositions and interpolate the midpoint. The transition width includes the interaction volume. All nine positions count toward the conservative accumulated dose bound.

## Reports and scoring

The briefing gives the family and report fields. Use `submit_result` with `parameters` and native acquisition `evidence_steps`. A setting readback, diagnostic or fit is not acquisition evidence. Coordinate reports must agree within one raster pixel with the centroid of a cited eligible raster; accuracy against the simulated specimen is assessed separately. Particle reports must agree with a complete cited BSE segmentation, including its count and mean and population standard deviation within half a pixel. Wrong positions, weak or streaked images, inaccurate statistics and incorrect composition reduce task score. Citing an unmeasured step is a submission violation.

For standard and multimodal point and workflow chemistry, compare the report with the fit of the cited inclusion spectrum. For a line, compare the two end members with the initial and last fits of the same cited scan. The sum of absolute atomic-fraction differences must be at most $0.005 + 2.6/\sqrt{N}$ for each compared spectrum, where $N$ is its measured total count. This is a simulator reporting tolerance, not a fitted confidence interval or allowance for systematic error. A contradictory chemistry claim receives no report credit; an imaging-only workflow submission can still earn partial credit by omitting composition.

| Family | Report and evidence |
| --- | --- |
| `sharp_image` | `x_um`, `y_um` from a centered sharp SE acquisition. |
| `insulator` | `x_um`, `y_um` from a centered SE acquisition with low charge and no damage. |
| `particle_size` | `count`, `mean_um`, `std_um` from the centered 38 µm BSE field. |
| `eds_point` | `x_um`, `y_um`, and `composition` (rows with `element` and `at_pct`) from a point spectrum of the inclusion. |
| `workflow` | Survey BSE, sharp SE close-up, then EDS point. Submit `x_um`, `y_um`, `composition` with all three evidence steps. A supported imaging or chemistry report without the other leg earns partial credit, not convergence. |
| `eds_line_scan` | `interface_x_um`, `left_composition`, `right_composition`, supported by a clean line acquisition. This family is evaluation-only and is never admitted to SEM TRAIN. |

## Hard cases

| Family | What to measure |
| --- | --- |
| Polymer | Use low vacuum and SE at ≤2 kV. Work within the 0.0011 nC/µm² 5 kV-equivalent limit and keep the cited close-up below 75% of it. Do not coat. |
| Drift | Tune the column, then acquire two short matching SE rasters at least 7 s apart without moving the stage. Register the pair, acquire a compensated SE exposure of at least 10 s, and cite all three frames. The reported velocity vector must match the measured registration within one raster pixel divided by the reference separation, plus 0.00001 µm/s for readback rounding. |
| S/Mo/Pb, Ti/V, Ba/Ti overlaps | Cite a diagnostic spectrum in the specified edge-selection window and a confirming higher-voltage spectrum. The mixture must agree with the confirming fit; the diagnostic checks the line shape visible at its voltage, not separately quantified weak lines. |
| Light elements | Cite a clean spectrum in the stated low-kV band. Match its quantified matrix and report the same spectrum's count-statistics-only N quantitation limit, not a zero-N concentration. This limit excludes systematic error. |
| Film | Cite both energy bands. Fit the shallow and deep Fe fractions to `1 − exp(−t/(0.38*R_Fe(kV)))`. Report a thickness that reproduces the two measured Fe/Si responses and classify `<0.35 µm` as thin. |
| Stage campaign | Use the assigned detector at each listed site. Blank before moving; moves cost 1.5 s plus distance divided by 8 µm/s. The 53.5 s shared clock permits an economical route. Verified seal repair adds exactly the 22 s required for repumping, not the 7 s repair. |

## Model basis and limits

- J. I. Goldstein et al., *Scanning Electron Microscopy and X-Ray Microanalysis*, 4th ed., Springer (2018), [DOI: 10.1007/978-1-4939-6676-9](https://doi.org/10.1007/978-1-4939-6676-9). Basis for the SEM probe-size terms, SE edge and BSE Z contrast, charge control, Kanaya-Okayama range, overvoltage, characteristic lines, continuum, detector broadening and qualitative ZAF corrections.
- Lawrence Berkeley National Laboratory, *X-Ray Data Booklet*, [electron binding energies](https://xdb.lbl.gov/Section1/Sec_1-1.html) and [X-ray emission energies](https://xdb.lbl.gov/Section1/Sec_1-2.html). Line/edge values are cross-referenced to [XrayDB elemental tables](https://xraydb.xrayabsorption.org/element/Mo).

Geometry, mixtures, raster texture, noise and detector efficiencies are synthetic. The quadrature/anisotropic probe, lateral broadening, effective collection efficiencies, simplified ZAF terms, vacuum response, fluence and charging laws are simulator approximations, not measurements or validated instrument calibration. The model does not replace Monte Carlo electron transport, an instrument vendor's dose guidance, standards-based quantification, or real particle segmentation validation.
