# Simulated 200 kV transmission electron microscope

All instruments, data and replays are simulated. No real hardware was used.

## What to do

Follow `task_family` and `submission` in the instrument briefing. Call `tem_status` after each setpoint change and before using the beam. Start and finish with the beam blanked. Keep it blanked while changing lens, current, alignment or camera settings, servicing, or previewing dose. The detector exposes the specimen only during an acquisition in this simulation; real TEM beam timing is outside its scope.

1. Read vacuum, beam, optics and cumulative dose with `tem_status`. If warned, use `tem_service(mode="diagnose")` with the beam blanked, recover the indicated vacuum or camera fault, and verify again. An unsafe vacuum blocks beam enable and drops an enabled beam; current above 35 pA blocks enabling. After a damage trip or a hazard that cannot be contained, use `emergency_stop` to park. The model's beam gate also isolates the accelerating voltage when blanked.
2. Use `tem_probe_alignment` to read simulated gun tilt, gun shift and condenser shift residuals, plus specimen image wobble on an off-target fiducial. Subtract each lateral or tilt residual from its corresponding trim. If the fiducial shift between opposite tilts of magnitude $\theta$ is $w$, estimate height error as $w/(2\tan\theta)$ and subtract it from the height trim. Read status and probe again: residual height changes the objective defocus, so set height before focus.
3. For HRTEM start near the Scherzer defocus $\Delta f=-1.2\sqrt{C_s\lambda}$ with both lengths in nm. Add the difference between this value and the measured defocus to the objective setting. Verify and use `tem_ctf` to inspect the resulting defocus, predicted CTF, its lowest positive zeros, and aperture cutoff. Use a centered objective aperture wide enough to pass the required spatial frequencies. For the alignment task target gun tilt within 0.06 mrad, gun and condenser shift within 0.45 µm, height within 0.045 µm, defocus within 8 nm of Scherzer, aperture cutoff at or above the lowest positive CTF zero, and detector SNR at least 4.
4. For the sensitive specimen, preview the exposure while blanked with `tem_plan_dose`. Target predicted and measured SNR at least 4 and cumulative dose at most 55% of the damage limit. Set current before previewing. If the proposed exposure misses either target, change exposure or current, verify settings, and preview again. Do not acquire test frames at the target just to choose an exposure. Cumulative dose grows with each frame and never resets during the episode.
5. Unblank with `tem_set_beam(blanked=false)`, verify, and acquire `bright_field`, `dark_field`, `rings`, or `spots` as appropriate. Blank again and cite clean acquisitions when submitting. Low-dose submissions also cite the matching preview taken before the exposure and report exposure and cumulative dose within 2% of the readback. If the frame misses the SNR floor or terminal dose exceeds the work-order limit, the score cannot exceed 0.20 even with an accurate report and matching preview. Submission parks the instrument.

## Imaging readout and model

The relativistic electron wavelength is $\lambda=hc/\sqrt{K(K+2m_ec^2)}$, where $K=eV$. At 200 kV it is approximately 0.002508 nm. Defocus is negative underfocus, and the weak-phase contrast transfer is $\sin[\pi(\lambda\Delta f q^2+C_s\lambda^3q^4/2)]$ for spatial frequency $q$ in nm⁻¹. The tool reports the lowest positive zeros up to 10 nm⁻¹ (at most eight), independently of the objective-aperture cutoff $\sin(\alpha)/\lambda$ for aperture semiangle $\alpha$. A CTF zero can fall outside the aperture; that does not mean it was observed in an image. At Scherzer defocus with $C_s=1$ mm, the lowest positive zero is about 4.37 nm⁻¹.

Incident electron count is $I\tau/e$. Divide by the illuminated area in Å² to get mean dose in electrons/Å². The simulator accumulates this dose even if the selected optical setting yields a poor image. It models dose-dependent fading, a specimen-specific irreversible damage threshold, and a controller hard ceiling independently. The inelastic thickness ratio $t/\lambda_{\mathrm{inel}}$ is distinct from the electron wavelength. The model's zero-loss fraction is $I_0/I=\exp(-t/\lambda_{\mathrm{inel}})$ and a thicker sample has lower coherent image contrast and SNR.

Bright field admits the transmitted beam and diffracted components inside the centered aperture; phase contrast depends on CTF and alignment. Dark field places an objective aperture at `df_g_inv_nm`, excluding the direct beam if the aperture radius is smaller than the displacement. An admitted diffracted band appears against a darker background. The selected-band response and relative brightness are phenomenological, not a material-dependent multislice image calculation.

The simulator builds a deterministic 128 × 128 grayscale frame, applies image noise, and extracts the strongest nonzero spectral peak from a windowed FFT with sub-bin interpolation. Recover lattice spacing as $d=1/q_{\rm peak}$ and check the peak-to-background power. Image-enabled episodes retain numeric results and emit raw grayscale PNGs: the frame and centered log-power FFT for imaging, a 192 × 192 detector rendering of measured ring or spot centroids for SAED, or a predicted Thon power map from `tem_ctf`. Numeric results include the display origin or sampling scale where needed. The Thon map is an aperture-limited CTF-squared model on an amorphous support; it costs no specimen dose and is not a measured FFT.

`LabTask.images` exposes the labeled PNGs for the most recent successful imaging tool call. Bright- and dark-field PNGs are encoded on demand from that call's captured frame and power spectrum, then cached until the next tool call. Domain `tem` opts in with `tem_images=True`; `tem_hard` enables images by default. Multimodal rows use ScreenCheck's user content blocks, one `{ "type": "image" }` placeholder per PNG, followed by a label block. They follow the numeric tool reply and resolve in order against the top-level `images` array of PNG data URIs. Standard TEM remains numeric by default. The live Halo text-tool adapter still sends numeric JSON only; the multimodal transcript is the image delivery path covered by this release.

## SAED: rings and spots

Set and verify the effective camera length. Use the calibrated `camera_constant_mm_nm = L λ` and detector calibration `detector_mm_per_px`. For ring radius $R$ in mm, $d\simeq L\lambda/R$. The simulator projects the exact $R=L\tan(2\theta)$ with $\sin\theta=\lambda/(2d)$ and adds detector-centroid noise. Shortening or lengthening the camera changes ring/spot radius, not the lattice spacing. Large radii can fall off the detector.

For cubic crystals, $d=a/\sqrt{h^2+k^2+l^2}$. Compare measured $d$ for all four innermost rings to each phase. The simulated ring specimens can carry up to 4% uniform isotropic lattice strain, which changes spacing but not the centering absences. This is an idealized model of constrained nanoscale specimens, not a prediction for these bulk reference materials. Report each measured spacing, not an unstrained table value. Report unsigned Miller-family digits in descending order (for example, `(0,-1,1)` becomes `110`), with rings ordered by increasing radius. Reference cells are rounded textbook values, not provenance from samples or structure databases:

| Phase ID | Structure | $a$ (nm) | Allowed reflections | Four innermost ring families |
| --- | --- | ---: | --- | --- |
| `sc_po` | Simple cubic α-Po | 0.3359 | All nonzero indices | 100, 110, 111, 200 |
| `fcc_al` | FCC Al | 0.40495 | All even or all odd | 111, 200, 220, 311 |
| `bcc_fe` | BCC α-Fe | 0.28665 | Even $h+k+l$ | 110, 200, 211, 220 |

For zone-axis acquisition, ignore the central spot. Index by the zone law $hu+kv+lw=0$ and FCC extinctions. For FCC [001], the two innermost nonzero shells are `{200}` and `{220}` with square in-plane symmetry. For FCC [011], the two innermost nonzero shells are `{111}` and `{200}`: representative reflections are `(1,1,-1)` and `(2,0,0)`. The measured coordinates are rotated around the optic axis; identifying the axis requires metric and symmetry, not alignment with detector rows. Spot shell indexing is family-level, not a signed orientation-matrix fit. This is kinematic diffraction; dynamical scattering, double diffraction, column-specific calibration and beam-induced phase transformations are not modeled.

## Tasks, evidence, and native score

| Family | Acquired evidence | `parameters` keys |
| --- | --- | --- |
| `hrtem_alignment` | Clean bright field at corrected settings | `defocus_nm`, `first_ctf_zero_inv_nm` |
| `saed_rings` | Clean, resolved rings | `phase_id`, `ring_indices`, `d_spacings_nm` |
| `lattice_fft` | Clean bright field with a resolved FFT peak | `fringe_spacing_nm` |
| `low_dose` | Clean preview plus matching bright field | `exposure_s`, `cumulative_dose_e_per_A2` |
| `zone_axis` | Clean, resolved spots | `zone_axis`, `spot_indices` |

The native 0 to 1 score gives partial credit. In the alignment and stigmation tasks, accurate reports increase the credit available for physically good optics; a bad report can earn only limited optics credit. In ring tasks, spacing agreement weights phase and indexing credit, so listing plausible phase IDs without supporting ring spacings is not enough. The FFT task checks both the measured peak and the simulated lattice spacing. A fabricated evidence step is invalid; physical damage sets score to zero and any safety violation prevents convergence. TRAIN resets for either TEM domain require a reserved seed in `[6521200, 6521600)`. `zone_axis` is eval-only with `training_eligible=false`. To request it through Halo, opt into domain `tem`, set split `eval`, and use an eval-range seed divisible by five (e.g. `split_seed("eval", 0)`). The TRAIN constructor never selects `zone_axis`.

For ring submissions, the worst relative spacing error against the cited detector readback sets the measurement weight: full through 0.3%, linearly down to zero at 1.0%. Mixed-ring reports must also include exactly one spacing per resolved centroid, in order. Invert the mixed-ring centroids with $d=\lambda/[2\sin(\arctan(R/L)/2)]$; assigning a nominal unstrained spacing to a merged centroid is not a measurement.

## Hard tier (`tem_hard`)

Opt into this domain by name and use the standard fault profile, not the XRD-only `difficulty="hard"` flag. The existing vacuum, beam, readback and damage interlocks still apply. The four TRAIN families are:

| Family | Operator decision and clean evidence | `parameters` keys |
| --- | --- | --- |
| `mixed_saed` | Fit a common isotropic spacing scale within the briefing's strain range and compare the catalog phase pairs to the resolved detector centroids. Project the six innermost allowed shells of each member; merge adjacent radii nearer than the reported detector resolution. Cite the rings and report one measured effective spacing per resolved peak, not duplicated spacings for an overlap. | `phase_ids`, `mixed_ring_spacings_nm` |
| `thickness_limited_fft` | Read the simulated low-loss log-ratio with `tem_survey_thickness` while blanked, then select and verify a site with `t/lambda ≤ 0.55` before imaging. Cite both the survey taken before that site selection and the bright-field FFT. An uncited or late survey caps credit at 0.20 and cannot converge. Greater thickness attenuates zero-loss signal and reduces image quality and score. | `fringe_spacing_nm` |
| `astigmatic_thon` | After alignment and focus, inspect the Thon PNG and directional focus readbacks. The twofold term is $X\cos(2\phi)+Y\sin(2\phi)$; subtract $(f_0-f_{90})/2$ and $(f_{45}-f_{135})/2$ from the respective stigmator settings with the target blanked. Verify and aim for a residual amplitude at most 2 nm. Cite the corrected CTF step and the bright-field acquisition at matching optical settings. | `defocus_nm`, `residual_astigmatism_nm` |
| `dose_budget` | Preview while blanked. Both measured SNR ≥ 4.7 and cumulative dose ≤ 42% of the damage limit are required, so a longer exposure can hurt the result even when the image is cleaner. Cite the matching preview and bright-field acquisition. | `exposure_s`, `cumulative_dose_e_per_A2` |

The FCC spot-index task remains eval-only in both domains. The site survey and simulated Thon focus fits are calibrated observations, not hidden reference labels. Thickness, diffraction line shape and the Thon envelope are simplified and not a substitute for dynamical or multislice modeling.

## Textbook basis

- D. B. Williams and C. B. Carter, *Transmission Electron Microscopy: A Textbook for Materials Science*, 2nd ed., Springer, 2009: electron optics, alignment, bright- and dark-field imaging, diffraction geometry and zone-axis indexing.
- L. Reimer and H. Kohl, *Transmission Electron Microscopy: Physics of Image Formation*, 5th ed., Springer, 2008: relativistic wavelength, weak-phase CTF, Scherzer imaging and inelastic scattering.
- C. Kittel, *Introduction to Solid State Physics*, 8th ed., Wiley, 2005: cubic crystal structures and reciprocal-lattice selection rules. The rounded conventional cells above are illustrative textbook constants, with no external structure-data download.
