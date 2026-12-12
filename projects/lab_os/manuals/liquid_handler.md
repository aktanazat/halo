# Simulated liquid-handling robot

All instruments, data and replays are simulated. No real hardware was used.

## Task and deck

Prepare the requested aqueous dye/buffer mixtures. The briefing lists the randomized locations of the red-dye, blue-dye and buffer stocks (`A1`,`A3`) and the target component volumes for requested outputs (`B1`,`B3`). Each output can hold up to 200 µL. Products in unrequested wells reduce the score.

| Pipette | Valid aspiration, dispense or mix stroke |
|---|---:|
| P20 | 2 to 20 µL |
| P300 | 20 to 300 µL |

## Operating sequence

1. Read the deck. Pick a clean tip for each reagent transfer, selecting a pipette within its working range. The total held volume must not exceed the pipette maximum, even when each aspiration is individually valid.
2. Aspirate the specified dye from its stock; dispense to the designated output; discard the tip. Aspirate and dispense buffer with a new P300 tip. Tips remember liquid contact even after they empty. Reuse is permitted only if the tip has no residue foreign to the next contact. In particular, do not take a tip which touched a mixed product back to stock. Discarding a loaded tip sends its liquid to waste.
3. With the now-empty buffer tip, mix the well using roughly 70% of the well volume per stroke for four cycles. Repeat the sequence for each requested well. When a tip or deck fault appears, discard the tip before service, diagnose and repair the fault, and verify deck status before resuming. Use `emergency_stop` if you cannot continue safely.
4. With no tip installed, inspect output. Submit one row per requested well under `parameters.wells` with `well`, `volume_uL`, and `dye_fraction` as measured, and cite the inspection step in `evidence_steps`. Plate changes invalidate older evidence. Native score compares actual component volumes against the recipes, discounts inadequate mixing and penalizes stray output volume. Submission parks the robot.

This is a volume- and contact-accounting model for inert aqueous dyes. It does not model viscosity, aerosol generation, tip wetting volumes or vendor-specific commands.
