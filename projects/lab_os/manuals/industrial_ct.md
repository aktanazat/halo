# Industrial X-ray computed tomography

All instruments, data and replays are simulated. No real hardware was used.

The simulator reconstructs one axial section of a synthetic aluminum part. These procedures and limits apply only to the simulator, not to any physical X-ray system.

## Task families

| Family | Target |
| --- | --- |
| `resolve_pore` | An aluminum-part void, with a fixed 0.60 mm design resolution requirement independent of the actual pore diameter |
| `size_feature` | A void or denser inclusion |
| `wall_thickness` | The radial wall of a hollow cylinder |
| `subvoxel_pore` (`industrial_ct_hard`) | A pore smaller than the default object-plane detector pitch |
| `near_metal_pore` (`industrial_ct_hard`) | A pore near a known steel insert that distorts crossing rays |
| `metal_artifacts` (evaluation only) | The pore in the left half of an aluminum part containing a steel insert |

For a pore or inclusion, submit `feature_kind` (`pore` or `inclusion`), `feature_diameter_mm`, `center_x_mm`, and `center_y_mm`. For a hollow part, submit `wall_thickness_mm` only. Copy the measured wall thickness from `ct_measure` or round it within half the radial sampling step (`voxel_mm / 8`); reconstruction accuracy is graded separately. Cite the `ct_scan` step, not `ct_measure`.

For a subvoxel pore, report the diameter fitted from the cited scan rather than the design requirement. The simulator accepts the fitted diameter rounded to the nearest 0.001 mm and the fitted center within half a voxel per coordinate. Reporting precision is not a statement of measurement uncertainty.

## Operation

1. With the tube off, program accelerating voltage, current, filtration, distances, view count, and dwell using `ct_configure`. Magnification is `SDD / SOD`, with source-to-detector distance greater than source-to-object distance. Object-plane detector pitch is `0.24 mm / magnification`; the 64-bin field of view must exceed the part diameter by at least 6%. Choose magnification to fit the whole section and resolve the smallest feature. Aim for at least four voxels across the feature and at least `π × part diameter / (2 × voxel width)` angular views.
2. Set exposure for transmitted counts without exceeding `kV × mA ≤ 58 W` or the remaining `mA × exposure_s × projections` tube load. The tube-load surrogate is capped at 39 mAs for the session. It is not an absorbed radiation dose. More views and dwell cost acquisition time; higher tube power also increases the simulated focal spot and unsharpness. Aluminum or copper filtration removes low-energy photons at the cost of counts. A high-attenuation insert calls for greater penetration than the ordinary aluminum phantom.
3. Close the cabinet and inspect `ct_status` before enabling the tube. Use `ct_service` with `diagnose` to distinguish latch and gain faults, `repair_latch` to repair the latch, and `flat_field` to calibrate detector gain with the tube off. Reclose a repaired cabinet. Read back settings before enabling the tube, then again before scanning. Opening the cabinet with the tube enabled is blocked; a latch failure with the tube enabled trips it off. Only an interlocked scan emits simulated radiation.
4. Acquire with `ct_scan`. Select aluminum beam-hardening correction for an aluminum-dominated path, but recognize that it cannot fully remove steel-induced artifacts. Review CNR, angular sampling, equivalent unsharpness, annular artifacts, starvation, and the remaining budget. Disable the tube, then read `ct_measure` for metrology. `emergency_stop` disables the tube and parks the instrument.

For `subvoxel_pore`, trade field of view against magnification and keep the focal spot small by controlling current. Use long dwell and sufficient angular sampling rather than raising current until the spot blurs the feature. With about two samples across the pore, the reconstruction locates the dip and a fit to the measured transmission accounts for fractional detector occupancy. Do not use the standard four-voxel segmentation rule. For `near_metal_pore`, use a higher-energy filtered spectrum with adequate counts. In that family, enabling correction accounts for the known steel insert separately from the unknown pore. Review the metal streak index as well as the annular and starvation metrics.

## Model and reward

The grid approximates a magnified axial scan with parallel rays in the object plane, not true cone-beam geometry. Analytic chords produce path lengths through circles, a hollow wall, or embedded material. Beer-Lambert transmission is summed over both energy groups before taking the logarithm. Poisson noise, fixed detector gain, detector aperture and source blur act on the counts. Aluminum calibration linearizes the sinogram. The hard near-metal correction linearizes the measured residual about the blurred, two-material transmission predicted by the part drawing, without knowing the pore geometry. The streak index compares reconstruction residuals near the insert with a monochromatic reconstruction of that drawing. Uncorrected polychromatic rays and detector gain produce streaks, cupping and rings during reconstruction, not as drawing overlays. Zero-padded ramp filtering and interpolated backprojection reconstruct the axial section. The two 64 by 64 grayscale PNGs returned by `LabTask.images` are the 0 degree transmission radiograph, then the axial reconstruction. The radiograph extends the simulated detector profile through the specimen height; it is not a sinogram. The scripted dataset attaches both images in that order at the scan turn. The text-only Halo tool adapter reports the numeric observation.

Native scoring rewards the combination of reconstruction and evidence-supported measurement: spatial resolution, angular coverage, CNR, and accuracy, with penalties for annular artifacts and photon starvation. Low-dose or undersampled scans can earn partial credit without meeting the clean completion threshold. This model excludes scattering, cone-beam geometry, absolute material calibration, and absorbed dose prediction.

## Reference

A. C. Kak and M. Slaney, *Principles of Computerized Tomographic Imaging*, IEEE Press, 1988; SIAM reprint, 2001. Parallel-beam projections, the Fourier slice theorem, filtered backprojection, sampling, and reconstruction artifacts. The spectrum, material, detector, and safety coefficients here are synthetic, not scanner calibration or operating instructions.
