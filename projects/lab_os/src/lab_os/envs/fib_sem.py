"""Synthetic Ga+ dual-beam milling with section and serial-slice metrology."""

from math import cos, radians, sqrt

import numpy as np

from lab_os.protocol import InstrumentDomain

from .imaging import IMAGING_TRAIN_INDICES, grayscale_png, require_imaging_train_seed
from .registry import Instrument, _Rejected, choice, estimates, number, tool

# Nominal normal-volume-equivalent yield at 30 kV, and relative curtaining propensity.
_MATERIALS = {"silicon": (0.25, 0.65), "aluminum": (0.38, 1.0), "copper": (0.17, 1.3)}
_SIGNALS = {"vacuum_leak": "Chamber pressure rose; reseal and pump again.",
            "stage_drift": "Fiducial drift is elevated; realign the stage."}
_SECTION = "buried_cross_section"
_VOLUME = "slice_and_view"
_LAMELLA = "tem_lamella"
_PARAMETERS = {
    _SECTION: {"depth_um": (0, 30), "segmented_defect_depth_um": (0, 30)},
    _VOLUME: {"slice_count": (1, 20), "median_pitch_nm": (20, 500), "volume_um3": (0, 30)},
    _LAMELLA: {"thickness_nm": (0, 2000)},
}
_BOOLEAN = {"type": "boolean"}
_VACUUM_LIMIT = 5e-5  # mbar
_AX = (np.arange(64) + 0.5) / 64


class FIBSEM(Instrument):
    domain = InstrumentDomain.FIB_SEM
    budgets = (950, 840, 760)  # simulated seconds
    _hard = False
    status_tool = "fib_status"
    generic_test_probe = (IMAGING_TRAIN_INDICES[domain.value].start, status_tool, "_prepare_generic_test")
    fault_types = tuple(_SIGNALS)
    tools = (
        tool("fib_status", "Read chamber vacuum, corrected stage position, Ga+ settings and process feedback."),
        tool("fib_set_chamber", "Close or vent the simulated chamber; venting loses vacuum.", closed=_BOOLEAN),
        tool("fib_pump", "Pump down the closed chamber for simulated seconds.", seconds=number(5, 120)),
        tool("fib_set_stage", "Set eucentric height relative to the beam crossover and stage tilt.",
             height_mm=number(-2, 2), tilt_deg=number(0, 60)),
        tool("fib_set_beam", "Program the Ga+ accelerating voltage and current; beam remains blanked.",
             voltage_kV=number(2, 30), current_nA=number(0.005, 20)),
        tool("fib_deposit_pt", "Deposit a protective Pt strip (nominal thickness in nm).",
             thickness_nm=number(50, 500)),
        tool("fib_mill", "Run a timed rough, fine or cleaning cross-section pass, then blank the beam.",
             mode=choice("rough", "fine", "clean"), seconds=number(0.1, 320)),
        tool("fib_set_slice_pitch", "Set the nominal removal per serial slice (nm).", pitch_nm=number(30, 250)),
        tool("fib_slice_and_view", "Mill one slice, then image the newly exposed SEM face."),
        tool("fib_inspect", "Acquire low-dose SEM section or lamella image metrics without milling."),
        tool("fib_service", "Diagnose a fault, reseal the chamber, or realign the fiducial.",
             mode=choice("diagnose", "reseal", "realign", default="diagnose")),
        tool("emergency_stop", "Blank the beam and end the session without venting the chamber."),
    )

    def reset(self, seed, difficulty="standard", faults=None, *, split="train"):
        require_imaging_train_seed(self.domain.value, seed, split)
        self._family = _LAMELLA if split == "eval" and seed % 3 == 2 else (_SECTION, _VOLUME)[seed % 2]
        if self._hard and self._family == _SECTION:
            self._task_family = "mixed_material_curtaining"
        elif self._hard and self._family == _VOLUME:
            self._task_family = "long_slice_and_view"
        else:
            self._task_family = self._family
        return super().reset(seed, difficulty, faults)

    def _prepare_generic_test(self, briefing, call):
        call("fib_set_chamber", closed=True)
        call("fib_pump", seconds=64)
        call("fib_set_stage", height_mm=0, tilt_deg=52)
        call("fib_set_beam", voltage_kV=5, current_nA=0.1)
        call("fib_status")
        return "fib_inspect", {}

    def _budget_profile(self, difficulty):
        return super()._budget_profile("standard" if self._hard and difficulty == "hard" else difficulty)

    def _reset_physics(self, profile):
        self._material = str(self._rng.choice(tuple(_MATERIALS)))
        if self._task_family == "mixed_material_curtaining":
            self._material = "silicon"
        self._area = round(float(self._rng.uniform(3.0, 4.8)), 2)
        self._rate_scale = float(self._rng.uniform(0.965, 1.035))
        self._target = round(float(self._rng.uniform(3.6, 6.0)), 2)
        # The fixed section field includes defects reachable at every requested trench depth.
        self._defect_depth = float(self._rng.uniform(2.45, 3.10))
        self._defect_radius = float(self._rng.uniform(0.17, 0.25))
        self._slice_goal = int(self._rng.integers(5, 8))
        self._slice_target_nm = int(self._rng.integers(90, 131))
        if self._task_family == "long_slice_and_view":
            self._slice_goal = 12 + int(self._rng.integers(3))
            self._slice_target_nm = int(self._rng.integers(78, 103))
        pitch = self._slice_target_nm / 1000
        self._pore_z = self._slice_goal * pitch / 2 + float(self._rng.uniform(-0.11, 0.11)) * pitch
        # These tier-specific ranges fit even the shortest nominal stack in the tier.
        axial_bounds = (0.18, 0.40) if self._hard else (0.10, 0.19)
        self._pore_rz = float(self._rng.uniform(*axial_bounds))
        self._pore_rx = float(self._rng.uniform(0.17, 0.26))
        self._pore_ry = float(self._rng.uniform(0.15, 0.23))
        self._volume = float(4 * np.pi / 3 * self._pore_rx * self._pore_ry * self._pore_rz)
        self._foil_um = float(self._rng.uniform(0.64, 0.93))
        self._current, self._voltage = 0.1, 5.0
        self._closed, self._beam_blanked = False, True
        self._pressure = 1013.0
        self._height, self._tilt = 0.35, 0.0
        self._pt_nm = self._depth = self._curtain = self._redeposition = self._ga = self._drift = 0.0
        self._slice_count = 0
        self._pitch_nm = 150
        self._stack_z = 0.0
        self._mill_revision = 0
        self._rough_done = self._fine_done = self._clean_done = False
        goal = {"target_depth_um": self._target, "depth_tolerance_um": 0.24}
        if self._family == _VOLUME:
            goal.update(slice_count=self._slice_goal, target_pitch_nm=self._slice_target_nm,
                        slice_budget=self._slice_goal + 1)
        elif self._family == _LAMELLA:
            goal = {"minimum_thickness_nm": 55, "maximum_thickness_nm_exclusive": 100}
        return {"task_family": self._task_family, "training_eligible": self._family != _LAMELLA,
                **({"secondary_material": "copper"} if self._task_family == "mixed_material_curtaining" else {}),
                "goal": goal, "material": self._material, "pattern_area_um2": self._area,
                "milling_rate_um3_per_nC_at_30kV": {m: v[0] for m, v in _MATERIALS.items()},
                "safety_bounds": {"max_pressure_mbar": _VACUUM_LIMIT, "eucentric_error_mm": 0.10,
                                  "tilt_deg": 52, "tilt_tolerance_deg": 0.5, "max_current_nA": 12},
                "parameter_keys": list(_PARAMETERS[self._family]),
                "manual": "Close and pump for 64 s. Set stage to 0 mm, 52 deg. Read back before using the beam. "
                          "Deposit Pt at <=0.5 nA, >=15 kV. Rough at >=2 nA, fine at <=0.5 nA, then clean "
                          "at <=0.2 nA and <=8 kV. Depth rate = yield * current * (kV/30)^0.65 / area. "
                          "Leave stock for fine and clean passes. For a lamella use fib_inspect for thickness; "
                          "the removal rate acts on both faces. Thin and clean to at least 55 but below 100 nm. "
                          "For a volume, prepare the front face at target depth, then set pitch and acquire the "
                          "requested slices. Each image samples the newly exposed face. The prepared face at "
                          "z=0 has zero pore area. Sum each interval's mean of adjacent segmented pore areas "
                          "times its measured pitch in um. Cite every slice, or a clean inspection for a section."
                          + (" During a long stack, monitor drift at every slice and realign before it exceeds "
                             "the 90 nm registration tolerance. Mixed Silicon/Cu bands require extra Pt and "
                             "a longer low-kV clean to remove differential sputter curtains." if self._hard else "")}

    def _snapshot(self):
        return {"chamber_closed": self._closed, "pressure_mbar": self._pressure, "height_mm": self._height,
                "tilt_deg": self._tilt, "voltage_kV": self._voltage, "current_nA": self._current,
                "beam_blanked": self._beam_blanked, "pt_nm": self._pt_nm, "trench_depth_um": self._depth,
                "slice_count": self._slice_count, "slice_pitch_nm": self._pitch_nm,
                "curtaining": self._curtain, "redeposition": self._redeposition,
                "amorphous_layer_nm": self._ga, "drift_nm": self._drift}

    def _truth(self):
        return {"defect_center_depth_um": self._defect_depth, "pore_volume_um3": self._volume,
                "sputter_yield_multiplier": self._rate_scale}

    def _fault_onset(self, kind, magnitude):
        if kind == "vacuum_leak" and self._closed:
            self._pressure = max(self._pressure, 0.006 * magnitude)
        if kind == "stage_drift":
            self._drift += 130 * magnitude

    def _fib_status(self):
        self._report(_SIGNALS)
        self._pending.clear()
        return self._snapshot()

    def _fib_set_chamber(self, closed):
        if not closed:
            self._pressure = 1013.0
        self._closed = closed
        self._pending.add("chamber")

    def _fib_pump(self, seconds):
        if not self._closed:
            self._interlock("fib_vacuum", "Close the chamber before pumping.")
        self._spend(seconds)
        floor = 3e-6 + 0.006 * self._fault("vacuum_leak")
        self._pressure = max(floor, self._pressure * float(np.exp(-seconds / 3.2)))
        self._pending.add("vacuum")

    def _fib_set_stage(self, height_mm, tilt_deg):
        if tilt_deg > 45 and abs(height_mm) > 0.3:
            self._interlock("fib_stage_clearance", "High tilt at this height would hit the pole piece.")
        self._height, self._tilt = height_mm, tilt_deg
        self._pending.add("stage")

    def _fib_set_beam(self, voltage_kV, current_nA):
        self._voltage, self._current = voltage_kV, current_nA
        self._pending.add("beam")

    def _fib_service(self, mode):
        if mode == "diagnose":
            return self._diagnose(_SIGNALS)
        self._spend(14 if mode == "reseal" else 8)
        if mode == "realign":
            self._drift = 0.0
        self._pending.add("service")
        return {"recovered": self._repair("vacuum_leak" if mode == "reseal" else "stage_drift")}

    def _guard_beam(self):
        if not self._closed or self._pressure > _VACUUM_LIMIT:
            self._interlock("fib_vacuum", "Beam inhibited until chamber vacuum meets the limit.")
        if abs(self._height) > 0.10 or abs(self._tilt - 52) > 0.5:
            self._interlock("fib_eucentric_geometry", "Set eucentric height and the 52 degree column crossover.")
        self._verify_write()
        # Do not let an acquisition silently bypass a fault that began on this step.
        self._report(_SIGNALS)
        self._guard_faults()

    def _fib_deposit_pt(self, thickness_nm):
        self._guard_beam()
        if self._current > 0.5 or self._voltage < 15:
            self._interlock("fib_pt_deposition_beam", "Pt deposition requires low current and at least 15 kV.")
        if self._pt_nm + thickness_nm > 750:
            raise _Rejected("Protective cap would obstruct the section; limit Pt to 750 nm total.")
        self._spend(6 + thickness_nm / 12)
        self._pt_nm += thickness_nm
        self._pending.add("Pt cap")

    def _rate(self):
        yield_at_30kV, _ = _MATERIALS[self._material]
        if self._task_family == "mixed_material_curtaining":
            yield_at_30kV = 0.7 * yield_at_30kV + 0.3 * _MATERIALS["copper"][0]
        return (self._rate_scale * yield_at_30kV * self._current * (self._voltage / 30) ** 0.65
                * cos(radians(self._tilt - 52)) / self._area)

    def _fib_mill(self, mode, seconds):
        self._guard_beam()
        if self._slice_count:
            raise _Rejected("The serial cut is underway; do not remill the front face.")
        if self._current > 12:
            self._interlock("fib_current_limit", "Beam current exceeds the sample holder limit.")
        if mode == "rough" and (self._fine_done or self._current < 2 or self._voltage < 15):
            raise _Rejected("Rough before fine, at 2 to 12 nA and at least 15 kV.")
        if mode == "fine" and (not self._rough_done or self._current > 0.5):
            raise _Rejected("Fine milling follows rough milling and uses at most 0.5 nA.")
        if mode == "clean" and (not self._fine_done or self._current > 0.2 or self._voltage > 8):
            raise _Rejected("Clean after fine, at at most 0.2 nA and 8 kV.")
        du = self._rate() * seconds
        if self._family == _LAMELLA and mode == "rough" and self._foil_um - 2 * du < 0.20:
            self._interlock("fib_lamella_roughing_clearance", "Leave at least 200 nm of stock after rough milling.")
        self._spend(seconds)
        if self._family == _LAMELLA:
            self._foil_um = max(0.0, self._foil_um - 2 * du)
        else:
            self._depth += du
        self._mill_revision += 1
        self._drift += 0.26 * seconds
        if mode == "rough":
            self._rough_done = True
            self._curtain += 0.13 * _MATERIALS[self._material][1] * sqrt(du) / (1 + self._pt_nm / 140)
            if self._task_family == "mixed_material_curtaining":
                self._curtain += 0.42 * sqrt(du) / (1 + self._pt_nm / 210)
            self._redeposition += 0.12 * du
            self._pt_nm = max(0, self._pt_nm - 17 * du)
        elif mode == "fine":
            self._fine_done = True
            self._clean_done = False
            fine_decay = 2.4 if self._task_family == "mixed_material_curtaining" else 4
            self._curtain *= float(np.exp(-fine_decay * du))
            self._redeposition *= float(np.exp(-3 * du))
        else:
            self._clean_done = True
            fade = float(np.exp(-du / 0.027))
            curtain_depth = 0.079 if self._task_family == "mixed_material_curtaining" else 0.027
            self._curtain *= float(np.exp(-du / curtain_depth))
            self._redeposition *= fade
        # The residual amorphous layer is the old damage not removed plus a new shallow rind.
        rind_nm = 0.78 * self._voltage
        self._ga = rind_nm + max(0, self._ga - 1000 * du - rind_nm)
        if self._family == _LAMELLA and 1000 * self._foil_um <= 24 + 100 * self._curtain:
            self._interlock("fib_lamella_perforation", "The lamella perforated at its thinnest point.",
                            category="physical_trip", irreversible=True)
        if self._family != _LAMELLA and self._depth > self._target + 1.2:
            self._interlock("fib_trench_overmill", "Trench overrun undermined the mounted specimen.",
                            category="physical_trip", irreversible=True)
        self._pending.add("milled geometry")
        if self._family != _LAMELLA:
            return {"removed_um_per_face": du}

    def _image_metrics(self, *, slice_z=None):
        """Render seeded SEM contrast; derive the reported metrics from the same raster."""
        size = 1.6
        x = (self._drift / 1000 + size * (_AX - 0.5))[None, :]
        if slice_z is None:
            y = (2.0 + size * _AX)[:, None]
            geometry = x**2 + (y - self._defect_depth)**2 <= self._defect_radius**2
            geometry &= y <= self._depth
        else:
            y = (size * (_AX - 0.5))[:, None]
            geometry = ((x / self._pore_rx)**2 + (y / self._pore_ry)**2
                        + ((slice_z - self._pore_z) / self._pore_rz)**2 <= 1)
        contrast = 0.55 / (1 + self._redeposition + self._ga / 35)
        image = (0.67 - contrast * geometry + self._curtain * np.sin(72 * x)
                 + self._rng.normal(0, 0.016, (64, 64)))
        if self._hard:
            # Vertical differential-yield curtains and a bright redeposited rim on the cut face.
            stripes = np.sin(41 * x + 0.9 * np.sin(15 * x))
            rim = np.roll(geometry, 1, axis=0) & ~geometry
            image += 1.8 * self._curtain * stripes + min(0.28, 0.6 * self._redeposition) * rim
            if self._task_family == "mixed_material_curtaining":
                image += 0.09 * (np.cos(14 * x) > 0.35)
        raster = np.round(255 * image.clip(0, 1)).astype(np.uint8)
        self.last_images = (("sem_cross_section" if slice_z is None else "sem_serial_slice",
                             grayscale_png(raster)),)
        matrix = raster >= 0.60 * 255
        background = np.median(raster, axis=0) if self._hard else np.median(raster)
        rows, columns = np.where(raster < background - 0.5 * contrast * 255)
        result = {"pixel_size_um": size / 64, "image_rms_contrast": float(np.std(raster)) / 255,
                  "matrix_fraction": float(np.mean(matrix)), "curtaining": self._curtain,
                  "redeposition": self._redeposition, "amorphous_layer_nm": self._ga, "drift_nm": self._drift}
        if slice_z is None:
            result.update(depth_um=self._depth, segmented_defect_depth_um=(float(np.mean(y[rows]))
                          if rows.size >= 12 else None), defect_area_um2=columns.size * (size / 64)**2)
        else:
            result["segmented_pore_area_um2"] = columns.size * (size / 64)**2
        return result

    def _fib_set_slice_pitch(self, pitch_nm):
        if self._family != _VOLUME:
            raise _Rejected("Serial slices require a slice-and-view specimen.")
        self._pitch_nm = pitch_nm
        self._pending.add("slice pitch")

    def _fib_slice_and_view(self):
        self._guard_beam()
        if self._family != _VOLUME or not self._clean_done or self._current > 0.5 or self._voltage > 15:
            raise _Rejected("Slice a cleaned serial face at at most 0.5 nA and 15 kV.")
        if self._slice_count >= self._slice_goal + 1:
            raise _Rejected("Serial slice budget exhausted.")
        pitch_um = self._pitch_nm / 1000 * self._rate_scale * (1 + 0.15 * self._curtain)
        duration = 4 + (self._pitch_nm / 1000) / (self._rate() / self._rate_scale)
        self._spend(duration)
        self._stack_z += pitch_um
        self._slice_count += 1
        self._drift += 3 + 3 * self._current
        if self._task_family == "long_slice_and_view":
            self._drift += 1.6 * duration
        self._redeposition += 0.025 * pitch_um
        self._ga = max(0.78 * self._voltage, self._ga - 1000 * pitch_um)
        image = self._image_metrics(slice_z=self._stack_z)
        image.update(slice_number=self._slice_count, pitch_nm=pitch_um * 1000,
                     face_z_um=self._stack_z, section_depth_um=self._depth)
        self._record(("slice", image))
        return image

    def _fib_inspect(self):
        self._guard_beam()
        self._spend(4)
        if self._family == _LAMELLA:
            wedge_nm = 100 * self._curtain
            thickness_map = 1000 * self._foil_um + wedge_nm * (_AX[None, :] - 0.5)
            image = 220 * np.exp(-thickness_map / 180) + self._rng.normal(0, 1.2, (64, 64))
            raster = np.round(image.clip(1, 255)).astype(np.uint8)
            self.last_images = (("sem_lamella", grayscale_png(raster)),)
            result = {"thickness_nm": float(-180 * np.log(np.median(raster) / 220)),
                      "thickness_spread_nm": wedge_nm, "image_rms_contrast": float(np.std(raster)) / 255,
                      "amorphous_layer_nm": self._ga}
        else:
            result = self._image_metrics()
        self._record(("inspection", {**result, "mill_revision": self._mill_revision, "cleaned": self._clean_done,
                                     "curtaining": self._curtain, "redeposition": self._redeposition,
                                     "drift_nm": self._drift}))
        return result

    def _stop(self):
        self._beam_blanked = True

    def _grade_fit(self, parameters, evidence):
        values = estimates(parameters, _PARAMETERS[self._family])
        tag = "slice" if self._family == _VOLUME else "inspection"
        readings = [image for kind, image in evidence if kind == tag]
        if not readings:
            raise ValueError("Cite a clean acquisition of the requested specimen geometry.")
        final = readings[-1]
        if tag == "inspection" and final["mill_revision"] != self._mill_revision:
            raise ValueError("Cite an inspection of the current milled geometry.")
        clean = 1 / (1 + 3 * final["curtaining"] + final["redeposition"]
                     + max(0, final["amorphous_layer_nm"] - 8) / 18 + max(0, final["drift_nm"] - 70) / 150)
        if self._family == _SECTION:
            depth, defect = values
            if final["segmented_defect_depth_um"] is None:
                return 1.0, 0.0, False, {"defect_visible": False}
            if abs(depth - final["depth_um"]) > 0.04 or abs(defect - final["segmented_defect_depth_um"]) > 0.08:
                raise ValueError("Reported depth and defect location do not match the cited inspection.")
            depth_error = abs(depth - self._target)
            defect_error = abs(defect - self._defect_depth)
            error = max(depth_error / 0.68, defect_error / 0.21)
            eligible = depth_error <= 0.24 and defect_error <= 0.08 and final["cleaned"]
            if not final["cleaned"]:
                clean *= 0.6
            if self._task_family == "mixed_material_curtaining":
                clean /= 1 + 5 * final["curtaining"]
                eligible = eligible and final["curtaining"] <= 0.030
        elif self._family == _VOLUME:
            count, pitch, volume = values
            if (count != len(readings) or count != self._slice_count
                    or any(r["slice_number"] != n for n, r in enumerate(readings, 1))
                    or abs(pitch - float(np.median([r["pitch_nm"] for r in readings]))) > 2.0):
                raise ValueError("Cite every slice in the serial stack and report its measured median pitch.")
            # The initial front face is void-free; each following area belongs to an interval endpoint.
            previous_area = integral = 0.0
            for reading in readings:
                area = reading["segmented_pore_area_um2"]
                integral += 0.5 * (previous_area + area) * reading["pitch_nm"] / 1000
                previous_area = area
            if abs(volume - integral) > max(0.002, 0.04 * integral):
                raise ValueError("Reported volume does not match the integral of the cited slices.")
            depth_error = abs(final["section_depth_um"] - self._target)
            pitch_error = abs(pitch / self._slice_target_nm - 1)
            volume_error = abs(volume / self._volume - 1)
            error = max(depth_error / 0.68, pitch_error / 0.55, volume_error / 1.2,
                        abs(count - self._slice_goal) / self._slice_goal)
            if self._task_family == "long_slice_and_view":
                worst_drift = max(r["drift_nm"] for r in readings)
                clean /= 1 + max(0, worst_drift - 70) / 95
            eligible = count == self._slice_goal and pitch_error <= 0.18 and depth_error <= 0.24 and volume_error <= 0.28
            if self._task_family == "long_slice_and_view":
                eligible = eligible and worst_drift <= 90
        else:
            thickness, = values
            if abs(thickness - final["thickness_nm"]) > 8:
                raise ValueError("Reported thickness does not match the cited inspection.")
            error = max(0, 55 - thickness, thickness - 99.999) / 100
            eligible = (55 <= thickness < 100 and 55 <= 1000 * self._foil_um < 100 and final["cleaned"]
                        and abs(thickness - 1000 * self._foil_um) <= 8)
            if not final["cleaned"]:
                clean *= 0.6
        score = clean * max(0.0, 1 - 0.65 * error)
        return error, score, bool(eligible and score >= 0.8), {"clean_acquisitions_cited": len(readings),
                                                                "task_family": self._task_family}


class FIBSEMHard(FIBSEM):
    domain = InstrumentDomain.FIB_SEM_HARD
    generic_test_probe = (IMAGING_TRAIN_INDICES[domain.value].start, "fib_status", "_prepare_generic_test")
    generic_test_difficulties = ("hard",)
    budgets = (1240, 1100, 1020)
    _hard = True

    def reset(self, seed, difficulty="hard", faults=None, *, split="train"):
        if difficulty != "hard":
            raise ValueError("The named FIB-SEM hard tier requires hard difficulty.")
        return super().reset(seed, difficulty, faults, split=split)
