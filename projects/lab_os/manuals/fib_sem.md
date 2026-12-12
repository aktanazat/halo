# Dual-beam FIB-SEM

All instruments, data and replays are simulated. No real hardware was used.

The simulator models a Ga-ion column for milling and an electron column for SEM readout. The specimen is synthetic silicon, aluminum, or copper. These procedures apply only to the simulator, not to any physical instrument.

## Task families

| Family | Submit parameters | Evidence |
| --- | --- | --- |
| `buried_cross_section` | `depth_um`, `segmented_defect_depth_um` | Clean `fib_inspect` after the last cut |
| `slice_and_view` | `slice_count`, `median_pitch_nm`, `volume_um3` | All `fib_slice_and_view` steps |
| `mixed_material_curtaining` (`fib_sem_hard`) | `depth_um`, `segmented_defect_depth_um` | Clean `fib_inspect` after the last cut |
| `long_slice_and_view` (`fib_sem_hard`) | `slice_count`, `median_pitch_nm`, `volume_um3` | All `fib_slice_and_view` steps, within registration tolerance |
| `tem_lamella` (evaluation only) | `thickness_nm` | Clean `fib_inspect` after the last cut |

## Operation

1. Close the chamber with `fib_set_chamber`, pump with `fib_pump`, and read back using `fib_status`. Beam operations require pressure at or below `5e-5 mbar`. Set eucentric height to `0 mm` and stage tilt to `52°`, then read back. Stage tilt above `45°` at an absolute height above `0.3 mm` trips the clearance interlock.
2. Check the stage and vacuum again before milling. `fib_service` diagnoses `stage_drift` and `vacuum_leak`. Realign the stage if the fiducial has drifted. After resealing, pump again and read back the pressure. A beam operation with unverified setpoints or an unresolved fault cannot yield clean evidence.
3. Apply a protective Pt cap with `fib_deposit_pt` at no more than `0.5 nA` and at least `15 kV`. A thicker cap suppresses material-dependent curtaining, but excessive Pt obscures the section and consumes time. Program coarse milling at `2` to `12 nA` and at least `15 kV`; leave stock for finishing.
4. Inspect the amount removed and recalibrate the approximate rate. Fine mill at no more than `0.5 nA`, then remove enough stock to clear the damaged layer with a clean pass at no more than `0.2 nA` and `8 kV`. Read back after each beam or geometry change. Deep trench overrun and lamella perforation are irreversible in the episode. Realign if drift has accumulated before acquiring evidence.
5. For a cross-section, mill to the requested target depth, then `fib_inspect` to measure the defect center. The work order specifies where to finish the trench, not where the defect lies. For a serial stack, prepare the front face at the requested depth, set the requested pitch, and acquire the requested number of slices at no more than `0.5 nA` and `15 kV`. Each frame images the newly exposed face at `face_z_um`, measured relative to the initial pore-free face. Sum `(previous_area + current_area) / 2 * pitch_nm / 1000` for each interval, starting with `previous_area = 0`, and report the observed median pitch. The pore's axial extent is sampled independently of the requested count and pitch; a single frame does not determine volume. For a lamella, thinning acts on both faces; leave at least 200 nm after roughing and finish at 55 to less than 100 nm. `emergency_stop` blanks the beam without venting the chamber.

Every acquired serial slice must be cited, including any extra slice taken. A new milling pass invalidates inspections of the previous face. On a lamella, use successive `fib_inspect` raster measurements to estimate the removal rate and remaining foil; status and milling readback do not report exact thickness or per-face removal.

For the mixed silicon/copper cross-section, differential sputter yields make vertical curtains stronger. Use a thicker Pt cap and leave additional finishing stock for the low-kV clean, while still meeting target depth. The hard serial program needs 12 to 14 slices. Thermal and mechanical drift accumulates with each slice's elapsed time. Watch `drift_nm` in every acquisition, realign before the next slice would leave tolerance, and read back after realignment. An already misregistered image cannot be repaired by realigning the next slice.

## Model and reward

The normal-volume sputter-yield surrogate, in cubic micrometers per nanocoulomb at 30 kV, appears in the briefing by material. The speed scales with current, `(kV/30)^0.65`, and the cosine of tilt mismatch; dividing by pattern area gives depth per second. A small seed-fixed multiplier stands in for local sputter-yield variation. Finishing attenuates redeposition and curtaining; the damage rind depends on ion energy and is removed only when enough material is milled away. The native grade requires agreement with cited evidence and rewards target geometry and image quality. Under-depth, wrong pitch, residual damage or drift can earn partial credit, but do not qualify clean completion.

The section and serial measurements come from seeded 64 by 64 grayscale images of circular or ellipsoidal voids. Hard images add vertical sputter-yield bands and bright local redeposition. The lamella uses an exponential transmission surrogate and seeded detector noise. Each successful acquisition exposes one PNG alongside its numeric tool observation through `LabTask.images`; the scripted dataset attaches it at the acquisition turn. The text-only Halo tool adapter reports the numeric observation. This model does not simulate ion trajectories, specimen-specific sputter cross sections, electron charging, or quantitative microscopy at the instrument's physical resolution.

## References

- L. A. Giannuzzi and F. A. Stevie (eds.), *Introduction to Focused Ion Beams: Instrumentation, Theory, Techniques and Practice*, Springer, 2005. Dual-beam geometry, milling and redeposition, protective layers, and TEM lamella preparation.
- J. I. Goldstein et al., *Scanning Electron Microscopy and X-Ray Microanalysis*, 4th ed., Springer, 2018. SEM image formation and contrast.

The simulator coefficients and interlock thresholds are synthetic, not instrument calibration or operating instructions.
