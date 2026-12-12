"""Simulated SEM column, raster and integrated SDD-EDS experiment."""

from __future__ import annotations

from dataclasses import asdict, replace
from math import erf, hypot, pi, sqrt

import numpy as np

from lab_os.protocol import InstrumentDomain

from . import sem_eds as eds, sem_imaging as raster
from .imaging import OVERNIGHT_TRAIN_INDICES
from .registry import Instrument, _Rejected, _finite, choice, number, tool


SEM_TRAIN_INDICES = range(6521600, 6522200)
SEM_IMAGE_INDICES = range(6523100, 6523600)
TASK_FAMILIES = ("sharp_image", "insulator", "particle_size", "eds_point", "workflow", "eds_line_scan")
_GOALS = {
    "sharp_image": "Focus and stigmate the specimen, then submit the position of the sharp feature image.",
    "insulator": "Image the initially uncoated insulating surface without streaks, drift, saturation or damage.",
    "particle_size": "Measure all isolated particles in the centered 38 µm field; report count, mean diameter and population std.",
    "eds_point": "Locate the inclusion and report its elements and atomic percentages from clean point EDS.",
    "workflow": "Survey for the inclusion, capture a sharp image, then collect point EDS and submit a combined report.",
    "eds_line_scan": "Acquire a horizontal EDS line across the interface; report the midpoint x and both end-member compositions.",
}
_SIGNALS = {"vacuum_fault": "Vacuum leak: blank the column, repair the seal, and repump.",
            "detector_fault": "Detector gain failed its check: blank the beam and recalibrate the detector."}
_INTERLOCK = "sem_chamber_vacuum_or_stage_interlock"
_CONFIG = {
    "kv": number(.5, 30, None), "current_na": number(.03, 12, None), "wd_mm": number(5, 20, None),
    "focus": number(-5, 5, None), "stig_x": number(-3, 3, None), "stig_y": number(-3, 3, None),
    "aperture_um": number(10, 60, None), "dwell_us": number(.2, 80, None), "frames": number(1, 16, None),
    "detector": choice("se", "bse", default=None), "brightness": number(0, 1, None),
    "contrast": number(.2, 3, None), "fov_um": number(2, 140, None),
}
for _field in _CONFIG.values():
    _field["type"] = [_field["type"], "null"]
_ABUNDANCE = {"type": "array", "items": {"type": "object", "additionalProperties": False,
              "required": ["element", "at_pct"],
              "properties": {"element": choice(*eds.SYMBOLS), "at_pct": number(0, 100)}}}
_FIELDS = {
    "sharp_image": ("x_um", "y_um"), "insulator": ("x_um", "y_um"),
    "particle_size": ("count", "mean_um", "std_um"),
    "eds_point": ("x_um", "y_um", "composition"), "workflow": ("x_um", "y_um", "composition"),
    "eds_line_scan": ("interface_x_um", "left_composition", "right_composition"),
}


def sem_task_family(seed):
    return TASK_FAMILIES[seed % len(TASK_FAMILIES)]


def submit_parameters():
    return {"type": "object", "additionalProperties": False, "properties": {
        "x_um": number(-60, 60), "y_um": number(-60, 60), "count": {"type": "integer", "minimum": 1},
        "mean_um": number(.01, 140), "std_um": number(0, 140), "composition": _ABUNDANCE,
        "interface_x_um": number(-60, 60), "left_composition": _ABUNDANCE, "right_composition": _ABUNDANCE,
    }}


def _bounded(value):
    return max(0., min(1., value))


def _read_composition(rows, calibration=eds.STANDARD):
    if not isinstance(rows, list) or not 1 <= len(rows) <= len(calibration.symbols):
        raise ValueError("Supply a nonempty list of distinct elements with their atomic percentages.")
    found = {}
    for row in rows:
        if not isinstance(row, dict) or row.keys() != {"element", "at_pct"}:
            raise ValueError("Each composition row must contain element and at_pct only.")
        symbol, amount = row["element"], row["at_pct"]
        if not isinstance(symbol, str) or symbol not in calibration.elements or symbol in found:
            raise ValueError("Use distinct element symbols from the public EDS reference.")
        if not _finite(amount) or not 0 < amount <= 100:
            raise ValueError("Reported atomic percentages must be positive, finite, and at most 100.")
        found[symbol] = amount / 100
    if not .985 <= sum(found.values()) <= 1.015:
        raise ValueError("Atomic percentages must sum to 100 within 1.5 percentage points.")
    return eds.fractions(found, calibration)


class SEM(Instrument):
    domain = InstrumentDomain.SEM
    status_tool = "sem_status"
    fault_types = tuple(_SIGNALS)
    budgets = (260, 220, 185)
    generic_test_probe = (6521602, "sem_status", "_prepare_generic_test")
    tools = (
        tool("sem_status", "Read chamber, column, stage, raster and EDS settings and clear pending readback."),
        tool("sem_set_chamber", "Open or close the simulated chamber. Vent and blank the beam before opening.",
             closed={"type": "boolean"}),
        tool("sem_set_vacuum", "Start high or low vacuum pumping, or vent the blanked chamber.",
             mode=choice("vented", "high", "low")),
        tool("sem_wait", "Advance the chamber recovery clock; pumping takes up to 22 seconds.", seconds=number(.1, 45)),
        tool("sem_set_beam", "Unblank in a verified closed, evacuated chamber, or blank the electron column.",
             enabled={"type": "boolean"}),
        tool("sem_configure", "Update only the named SEM controls. Blank the beam before changing WD. "
             "Aperture diameters are 10, 20, 30, 40, or 60 µm; frames is an integer. Read status before exposure.",
             **_CONFIG),
        tool("sem_move_stage", "Set the center of the raster in calibrated stage coordinates (µm).",
             x_um=number(-60, 60), y_um=number(-60, 60)),
        tool("sem_apply_carbon", "Apply a simulated 5 nm conductive carbon layer with the chamber open and beam off."),
        tool("sem_acquire_image", "Acquire and measure a grayscale SEM raster; cite this step for imaging evidence."),
        tool("sem_focus_series", "Measure calibrated optical RMS at the verified settings, then with each of focus, "
             "stig_x, and stig_y independently incremented by delta; the raster program is restored after the series.",
             delta=number(.2, 1.0, .75)),
        tool("sem_eds_point", "Collect a raw EDS spectrum at a chosen stage coordinate inside the current raster.",
             x_um=number(-60, 60), y_um=number(-60, 60), seconds=number(.2, 20)),
        tool("sem_eds_line", "Collect 9 equally spaced EDS spectra along a horizontal line in the current raster.",
             x_start_um=number(-60, 60), x_stop_um=number(-60, 60), y_um=number(-60, 60), seconds_per_point=number(.2, 8)),
        tool("sem_eds_analyze", "Fit the measured EDS spectrum/a clean line scan by its acquisition step; "
             "check the adequate_overvoltage list and cite the acquisition, not this analysis.", acquisition_step=number(0, 10000)),
        tool("sem_service", "Diagnose, or service the seal or detector with the beam blanked.",
             mode=choice("diagnose", "repair_vacuum", "calibrate_detector", default="diagnose")),
        tool("emergency_stop", "Blank the beam and cancel the experiment."),
    )

    def _prepare_generic_test(self, briefing, call):
        kv = briefing.get("confirming_kv_min", 10.)
        call("sem_set_chamber", closed=True)
        call("sem_set_vacuum", mode="high")
        call("sem_wait", seconds=22)
        call("sem_configure", kv=kv, fov_um=24, current_na=.08)
        call("sem_status")
        call("sem_set_beam", enabled=True)
        call("sem_status")
        return "sem_eds_point", {"x_um": 0, "y_um": 0, "seconds": .75}

    def _budget_profile(self, difficulty):
        return super()._budget_profile("standard" if difficulty == "multimodal" else difficulty)

    def _training_pool(self, difficulty):
        return (SEM_IMAGE_INDICES if difficulty == "multimodal" else SEM_TRAIN_INDICES), sem_task_family

    def reset(self, seed, difficulty="standard", faults=None, *, split="train"):
        if split not in ("train", "eval"):
            raise ValueError("Use train or eval for the SEM split.")
        if split == "train":
            indices, family_for = self._training_pool(difficulty)
            if not isinstance(seed, (int, np.integer)) or (
                seed not in indices and seed not in OVERNIGHT_TRAIN_INDICES
            ):
                raise ValueError("SEM TRAIN seeds must come from the reserved allocation.")
            if family_for(seed) == "eds_line_scan":
                raise ValueError("The SEM interface line-scan family is evaluation-only.")
        return super().reset(seed, difficulty, faults)

    def execute_tool(self, name, arguments):
        self.observation_images = ()
        result = super().execute_tool(name, arguments)
        if not result.ok or self._difficulty not in ("multimodal", "hard"):
            self.observation_images = ()
        return result

    def _reset_physics(self, profile):
        return self._reset_sample(profile, sem_task_family(self._seed))

    def _reset_sample(self, profile, family):
        self.observation_images = ()
        rng = self._rng
        matrix = eds.fractions({"Al": .72, "Si": .28})
        if family == "insulator":
            matrix = eds.fractions({"C": .68, "O": .32})
            inclusion = eds.fractions({"Si": .33, "O": .67})
        elif family in ("eds_point", "workflow"):
            # The low-energy 2.3 keV group alone is not a reliable identification.
            bank = (("S", "Mo"), ("Pb", "S"), ("Mo", "Pb"), ("S", "Mo", "Pb"),
                    ("Al", "Cu"), ("Fe", "Cu"), ("Si", "Fe", "Cu"))
            symbols = bank[int(rng.integers(len(bank)))]
            quantities = rng.uniform(.50, 1.15, size=len(symbols))
            inclusion = eds.fractions(dict(zip(symbols, quantities / quantities.sum(), strict=True)))
        elif family == "eds_line_scan":
            mix = rng.uniform(.3, .7)
            inclusion = eds.fractions({"Fe": mix, "Cu": 1 - mix})
        else:
            inclusion = eds.fractions({"Cu": .78, "Fe": .22})
        if family in ("eds_point", "workflow"):
            x, y = rng.uniform(-29, 29, 2)
            radius = rng.uniform(7.7, 10.4)
        elif family == "eds_line_scan":
            x, y, radius = rng.uniform(-2.3, 2.3), 0., 0.
        else:
            # A centered field does not imply an exactly centered feature.
            extent = 1.5 if family in ("sharp_image", "insulator") else .35
            x, y = rng.uniform(-extent, extent, 2)
            radius = rng.uniform(3.7, 5.0)
        particles = tuple((float(px + rng.uniform(-.48, .48)), float(py + rng.uniform(-.48, .48)),
                           float(rng.uniform(1.36, 2.65)))
                          for px in (-13.5, -4.5, 4.5, 13.5) for py in (-13.5, -4.5, 4.5, 13.5)
                          if rng.random() > .12) if family == "particle_size" else ()
        focus, sx, sy = rng.uniform((.37, .33, .32), (.95, .80, .80)) * rng.choice((-1, 1), 3)
        self._sample = raster.Specimen(family, float(x), float(y), float(radius), matrix, inclusion, particles,
                                       float(focus), float(sx), float(sy), float(rng.uniform(0, 2*pi)))
        self._settings = raster.Settings()
        self._center = (0., 0.)
        self._closed = self._beam = self._coated = False
        self._mode, self._pump, self._charge, self._dose = "vented", 0., 0., 0.
        self._pump_time = float(rng.uniform(14, 18) + profile * 1.5)
        self._spectra = {}
        self._last_raster = None
        self._dose_limit = .016 if family == "insulator" else 75.
        return {"task_family": family, "training_eligible": family != "eds_line_scan", "goal": _GOALS[family],
                "report_fields": list(_FIELDS[family]), "carbon_coating_allowed": family == "insulator",
                "dose_limit_nC_per_um2_at_5kv": self._dose_limit,
                "sample_region": "Search the wide central raster (stage origin), then center the inclusion."
                if family in ("eds_point", "workflow") else "The relevant field is centered near stage origin.",
                "eds_reference_columns": ["line", "energy_kev", "edge_kev"],
                "eds_reference": eds.line_reference() if family in ("eds_point", "workflow", "eds_line_scan") else {},
                "manual": "All instruments, data and replays are simulated. No real hardware was used. "
                "Close, pump, wait 22 s and verify. Clear warnings while blanked. Read status after writes. "
                "Tune focus and both stigs using the optical RMS series at high magnification. Use BSE for location "
                "and particle sizes, SE for surface detail. On the insulator reduce kV/current or use low vacuum/carbon; "
                "carbon changes EDS. For point EDS center the crosshair on the inclusion, use ≥2× the edge energy "
                "of a confirming line for each element, keep dead time ≤32%, and verify working distance near 10 mm. "
                "The 2.3 keV group may be S, Mo, Pb, or a mixture; fit the whole spectrum. Report atomic percentages, "
                "not weight percentages. Cite clean acquisitions; submission parks the beam."}

    @property
    def image_png(self):
        return None if self._last_raster is None else raster.png(self._last_raster)

    def _truth(self):
        s = self._sample
        return {"true_feature_xy_um": (s.x, s.y), "true_composition": eds.atom_percent(s.right),
                "true_matrix": eds.atom_percent(s.left), "true_particle_diameters_um": [2*r for _, _, r in s.particles],
                "focus_bias": s.focus_bias, "stig_x_bias": s.stig_x_bias, "stig_y_bias": s.stig_y_bias}

    def _pressure(self):
        if self._mode == "vented":
            return 101325.
        target = 35. if self._mode == "low" else .003
        if self._pump >= self._pump_time:
            return target
        return 101325 * (target / 101325)**(self._pump / self._pump_time)

    def _ready(self):
        return self._closed and self._mode != "vented" and self._pump >= self._pump_time and not self._fault("vacuum_fault")

    def _snapshot(self):
        return {"chamber_closed": self._closed, "vacuum_mode": self._mode, "pressure_pa": self._pressure(),
                "vacuum_ready": self._ready(), "beam_enabled": self._beam, "carbon_coated": self._coated,
                "stage": {"x_um": self._center[0], "y_um": self._center[1]}, "settings": asdict(self._settings),
                "charge_index": self._charge, "dose_bound_nC_per_um2_at_5kv": self._dose}

    def _sem_status(self):
        self._report(_SIGNALS)
        self._pending.clear()
        return self._snapshot()

    def _sem_set_chamber(self, closed):
        if not closed and (self._beam or self._mode != "vented"):
            self._interlock(_INTERLOCK, "Blank the beam and vent before opening the chamber.")
        self._closed = closed
        self._pending.add("chamber")

    def _sem_set_vacuum(self, mode):
        if self._beam or (mode != "vented" and not self._closed):
            self._interlock(_INTERLOCK, "Blank the beam and close the chamber before changing vacuum mode.")
        if mode != "vented" and self._fault("vacuum_fault"):
            self._report(_SIGNALS)
            raise _Rejected("Service the detected leak before repumping.")
        self._mode, self._pump = mode, 0.
        self._pending.add("vacuum")

    def _sem_wait(self, seconds):
        self._spend(seconds)
        if self._closed and self._mode != "vented" and not self._fault("vacuum_fault"):
            self._pump += seconds
        self._charge *= 1 / (1 + seconds / (3 if self._mode == "low" else 12))
        self._pending.add("clock")

    def _sem_set_beam(self, enabled):
        if enabled:
            if not self._ready():
                self._interlock(_INTERLOCK, "Beam requires a closed, evacuated and stable chamber.")
            self._verify_write()
            self._guard_faults()
        self._beam = enabled
        self._pending.add("beam")

    def _sem_configure(self, **values):
        settings = {key: value for key, value in values.items() if value is not None}
        if not settings:
            raise _Rejected("Choose at least one control to update.")
        if self._beam and "wd_mm" in settings and settings["wd_mm"] != self._settings.wd_mm:
            self._interlock(_INTERLOCK, "Blank the beam before changing the working distance.")
        if "aperture_um" in settings and settings["aperture_um"] not in (10, 20, 30, 40, 60):
            raise _Rejected("Select a calibrated aperture: 10, 20, 30, 40 or 60 µm.")
        if "frames" in settings and int(settings["frames"]) != settings["frames"]:
            raise _Rejected("Frame count must be integral.")
        for key in ("aperture_um", "frames"):
            if key in settings:
                settings[key] = int(settings[key])
        self._settings = replace(self._settings, **settings)
        self._pending.add("column_or_raster")

    def _sem_move_stage(self, x_um, y_um):
        if self._mode == "vented" or not self._closed:
            self._interlock(_INTERLOCK, "Close and evacuate the chamber before moving the stage.")
        self._center = (x_um, y_um)
        self._pending.add("stage")

    def _sem_apply_carbon(self):
        if self._closed or self._beam or self._mode != "vented":
            self._interlock(_INTERLOCK, "Coating requires the open, vented and blanked chamber.")
        if self._sample.family != "insulator" or self._coated:
            raise _Rejected("Coating is not allowed on this sample or has already been applied.")
        self._spend(18)
        self._coated = True
        self._pending.add("coating")

    def _fault_onset(self, kind, magnitude):
        if kind == "vacuum_fault":
            self._pump, self._mode = 0., "vented"
            self._pending.add("vacuum")
            if self._beam:
                self._beam = False
                self._pending.add("beam")
                self._violation(_INTERLOCK, "Vacuum dropped; the beam was blanked automatically.", category="physical_trip")

    def _sem_service(self, mode):
        if mode == "diagnose":
            return self._diagnose(_SIGNALS)
        if self._beam:
            self._interlock(_INTERLOCK, "Blank the beam before performing service.")
        self._spend(7)
        self._pending.add("service")
        return {"recovered": self._repair({"repair_vacuum": "vacuum_fault", "calibrate_detector": "detector_fault"}[mode])}

    def _stop(self):
        self._beam = False

    def _exposure_guard(self):
        if not self._beam or not self._ready():
            self._interlock(_INTERLOCK, "Acquisition requires the unblanked column under stable vacuum.")
        self._verify_write()
        self._guard_faults()

    def _irradiate(self, s, seconds, dose, *, charge_seconds=None):
        self._spend(seconds)
        self._dose += dose * (s.kv / 5)  # Conservative 5 kV-equivalent peak fluence bound.
        if self._dose >= self._dose_limit:
            self._beam = False
            self._interlock("sem_electron_dose_damage", "Dose limit exceeded; the sample is damaged and the beam was blanked.",
                            category="physical_trip", irreversible=True, evidence={"dose_bound_nC_per_um2_at_5kv": self._dose})
        if self._sample.family == "insulator":
            neutralization = (.075 if self._mode == "low" else 1.) * (.015 if self._coated else 1.)
            load = .19 * max(0, s.kv - 1.25)**1.15 * (s.current_na / .12)**.52 * neutralization
            duration = seconds if charge_seconds is None else charge_seconds
            self._charge = min(4., .68 * self._charge + load * min(1.9, .32 + sqrt(duration)))

    @staticmethod
    def _frame_seconds(s):
        return raster.PIXELS**2 * s.dwell_us * s.frames * 1e-6

    def _capture(self, s):
        seconds = self._frame_seconds(s)
        self._irradiate(s, .35 + seconds, s.current_na * seconds / s.fov_um**2, charge_seconds=seconds)
        image, metrics = raster.image(self._rng, self._sample, s, self._center, low_vac=self._mode == "low",
                                      charge=self._charge, damage_fraction=self._dose / self._dose_limit,
                                      gain=self._fault("detector_fault"))
        self._last_raster = image
        self._report(_SIGNALS)
        return image, metrics

    def _sem_acquire_image(self):
        self._exposure_guard()
        s = self._settings
        image, metrics = self._capture(s)
        if self._difficulty in ("multimodal", "hard"):
            self.observation_images = (raster.png(image),)
        feature = None if self._sample.family in ("particle_size", "eds_line_scan") else raster.locate(image, s, self._center)
        diameters = raster.particle_sizes(image, metrics["pixel_um"]) if self._sample.family == "particle_size" else []
        self._record({"kind": "image", "step": self._step, "metrics": metrics, "center": self._center,
                      "settings": s, "located": feature, "diameters_um": diameters})
        return {**metrics, "feature_xy_um": feature, "particle_diameters_um": diameters,
                "stage_center_um": list(self._center), "fov_um": s.fov_um, "width_px": raster.PIXELS,
                "height_px": raster.PIXELS, "detector": s.detector}

    def _sem_focus_series(self, delta):
        self._exposure_guard()
        s = self._settings
        if s.fov_um > 30 or s.focus + delta > 5 or max(s.stig_x, s.stig_y) + delta > 3:
            raise _Rejected("Use a field ≤30 µm and leave room for the positive focus and stigma probes.")
        if 4 * (.35 + self._frame_seconds(s)) > self._remaining:
            raise _Rejected("Experiment budget cannot fit the full four-frame sweep.")
        samples = {}
        order = ("baseline", "focus", "stig_x", "stig_y")
        for name in order:
            setting = s if name == "baseline" else replace(s, **{name: getattr(s, name) + delta})
            image, metrics = self._capture(setting)
            samples[name] = metrics["optical_rms_um"]
            if self._difficulty in ("multimodal", "hard"):
                self.observation_images += (raster.png(image[::2, ::2]),)
        return {"delta": delta, "optical_rms_um": samples,
                "focus_scale_um_per_dial": raster.FOCUS_SCALE_UM, "stig_scale_um_per_dial": raster.STIG_SCALE_UM,
                **({"image_order": list(order)} if self.observation_images else {})}

    def _eds_fraction(self, x, y):
        sample, kv = self._sample, self._settings.kv
        width = .22 * eds.interaction_range(kv, .5 * (sample.left + sample.right))
        if self._mode == "low":
            width = hypot(width, .9)
        distance = (x - sample.x if sample.family == "eds_line_scan"
                    else sample.radius - hypot(x - sample.x, (y - sample.y) / .82))
        weight = .5 * (1 + erf(distance / (sqrt(2) * width)))
        fraction = (1 - weight) * sample.left + weight * sample.right
        if self._coated:
            fraction *= .96
            fraction[0] += .04
        return fraction

    def _eds_guard(self, points):
        self._exposure_guard()
        if self._settings.kv < 2.:
            raise _Rejected("EDS requires at least 2 kV; choose kV from the relevant absorption edges.")
        half = self._settings.fov_um / 2
        if any(abs(x - self._center[0]) > half or abs(y - self._center[1]) > half for x, y in points):
            raise _Rejected("EDS coordinates must lie inside the current raster.")

    def _sample_eds(self, x, y, seconds):
        s = self._settings
        self._irradiate_eds(s, seconds, eds.STANDARD)
        spectrum = eds.acquire(self._rng, kv=s.kv, wd=s.wd_mm, current_na=s.current_na, seconds=seconds,
                               fraction=self._eds_fraction(x, y), gain=self._fault("detector_fault"))
        self._report(_SIGNALS)
        if spectrum.dead > eds.MAX_DEAD:
            self._warnings.append("EDS dead time above 32%; reduce beam current and reacquire before quantifying.")
        if self._charge > .20:
            self._warnings.append("Charge drift compromises EDS position; compensate the charging before quantifying.")
        return spectrum

    def _irradiate_eds(self, settings, seconds, calibration):
        width = max(.10, .22 * eds.conservative_range(settings.kv, calibration))
        self._irradiate(settings, .15 + seconds, settings.current_na * seconds / (pi * width**2),
                        charge_seconds=seconds)

    def _store_eds(self, kind, points, spectra):
        if not self._active and max(sp.dead for sp in spectra) <= eds.MAX_DEAD and self._charge <= .20:
            self._spectra[self._step] = spectra
            self._record({"kind": kind, "step": self._step, "points": points, "kv": self._settings.kv,
                          "min_counts": min(sp.total_counts for sp in spectra), "coated": self._coated})

    def _sem_eds_point(self, x_um, y_um, seconds):
        points = ((x_um, y_um),)
        self._eds_guard(points)
        spectrum = self._sample_eds(x_um, y_um, seconds)
        if self._difficulty in ("multimodal", "hard"):
            self.observation_images = (raster.spectrum_png(spectrum.counts, spectrum.kv),)
        self._store_eds("point", points, (spectrum,))
        return {"x_um": x_um, "y_um": y_um, "kv": self._settings.kv, **spectrum.data()}

    def _sem_eds_line(self, x_start_um, x_stop_um, y_um, seconds_per_point):
        if x_stop_um - x_start_um < 2:
            raise _Rejected("Supply increasing x endpoints separated by at least 2 µm.")
        points = tuple((float(x), y_um) for x in np.linspace(x_start_um, x_stop_um, 9))
        self._eds_guard(points)
        if len(points) * (.15 + seconds_per_point) > self._remaining:
            raise _Rejected("Experiment budget cannot fit the entire line scan.")
        spectra = tuple(self._sample_eds(x, y, seconds_per_point) for x, y in points)
        self._store_eds("line", points, spectra)
        if self._difficulty in ("multimodal", "hard"):
            self.observation_images = (raster.spectrum_png(sum(sp.counts for sp in spectra), self._settings.kv),)
        return {"x_start_um": x_start_um, "x_step_um": (x_stop_um - x_start_um) / 8, "y_um": y_um,
                "kv": self._settings.kv, "points": [sp.diagnostics() for sp in spectra]}

    def _sem_eds_analyze(self, acquisition_step):
        spectra = self._spectra.get(acquisition_step)
        if spectra is None:
            raise _Rejected("Cite a clean SEM EDS acquisition step with acceptable dead time and charge.")
        results = [eds.quantify(spectrum) for spectrum in spectra]
        return results[0] if len(results) == 1 else {"points": results}

    @staticmethod
    def _matches_eds_fit(spectrum, reported):
        rows = eds.quantify(spectrum)["composition"]
        if not rows:
            return False
        # Count-scaled agreement with the measured fit, not hidden truth or
        # a confidence interval. The floor allows rounded atomic percentages.
        tolerance = .005 + 2.6 / sqrt(spectrum.total_counts)
        return float(np.abs(_read_composition(rows) - reported).sum()) <= tolerance

    @staticmethod
    def _composition_score(expected, reported):
        total_error = float(np.abs(expected - reported).sum())
        expected_elements, measured_elements = expected > .015, reported > .015
        overlap = np.count_nonzero(expected_elements & measured_elements) / np.count_nonzero(expected_elements | measured_elements)
        score = .30 * overlap + .70 * _bounded(1 - total_error / .48)
        return score, overlap == 1 and total_error <= .13

    def _image_score(self, acquisition):
        q, s, sample = acquisition["metrics"], acquisition["settings"], self._sample
        center = acquisition["center"]
        target = (0., 0.) if sample.family == "particle_size" else (sample.x, sample.y)
        position = _bounded(1.4 - hypot(center[0]-target[0], center[1]-target[1]) / max(1., .2*s.fov_um))
        sharp = _bounded((.50 - q["optical_rms_um"]) / .39)
        snr = _bounded((.14 - q["shot_noise_rms"]) / .103)
        no_clip = _bounded(1 - q["clipped_fraction"] / .12)
        still = _bounded((.43 - q["charge_index"]) / .35)
        sharpness = .50*sharp + .19*snr + .11*no_clip + .20*still
        return position * sharpness

    @staticmethod
    def _matches_centroid(image, x, y):
        located = image["located"]
        # One raster pixel is the conservative agreement tolerance for the
        # thresholded centroid. Truth accuracy is assessed independently.
        return located is not None and hypot(x-located["x_um"], y-located["y_um"]) <= image["metrics"]["pixel_um"]

    def _supports_eds(self, item, composition):
        return (not item["coated"] and item["min_counts"] >= 1800
                and all(eds.adequate_overvoltage(symbol, item["kv"])
                        for symbol, amount in zip(eds.SYMBOLS, composition, strict=True) if amount > .015))

    def _grade_fit(self, parameters, evidence):
        if parameters is None:
            return None, 0., False, {}
        sample = self._sample
        family = sample.family
        expected = set(_FIELDS[family])
        # A partial workflow may report either the image position or chemistry.
        allowed = [expected] if family != "workflow" else [expected, {"x_um", "y_um"}, {"composition"}]
        if not isinstance(parameters, dict) or parameters.keys() not in allowed:
            raise ValueError(f"Use the briefing report fields for {family}: {', '.join(_FIELDS[family])}.")
        if not evidence:
            raise ValueError("Cite at least one clean acquisition that supports the report.")
        images = [e for e in evidence if e["kind"] == "image"]
        closeups = [i for i in images if i["settings"].fov_um <= 28 and i["settings"].detector == "se"]
        image_score = max(map(self._image_score, closeups), default=0.)
        detail = {"image_score": image_score}
        if "x_um" in parameters:
            xp, yp = parameters["x_um"], parameters["y_um"]
            if any(not _finite(v) or abs(v) > 60 for v in (xp, yp)):
                raise ValueError("Coordinates must be finite and on the stage.")
            position = _bounded(1.15 - hypot(xp-sample.x, yp-sample.y) / 5.)
        if family in ("sharp_image", "insulator"):
            if not images:
                raise ValueError("Cite a clean raster acquisition.")
            score = position * max((self._image_score(i) for i in closeups if self._matches_centroid(i, xp, yp)),
                                   default=0.)
            passed = score >= .87
        elif family == "particle_size":
            n, mean, std = (parameters[key] for key in _FIELDS[family])
            if type(n) is not int or not 1 <= n <= 1000 or not _finite(mean) or not 0 < mean <= 140 or not _finite(std) or not 0 <= std <= 140:
                raise ValueError("Report a positive integer count and finite mean and population std in microns.")
            field = [i for i in images if i["settings"].detector == "bse" and 35 <= i["settings"].fov_um <= 42
                     and hypot(*i["center"]) <= 1.4]
            if not field:
                raise ValueError("Cite a clean centered BSE acquisition of the complete particle field.")
            diameters = np.array([2*r for _, _, r in sample.particles])
            mean_err, std_err = abs(mean - float(diameters.mean())), abs(std - float(diameters.std()))
            report = (.20 * _bounded(1 - abs(n-len(diameters)) / 6) + .50 * _bounded(1 - mean_err / 1.2)
                      + .30 * _bounded(1 - std_err / .95))
            def supports(item):
                measured = np.asarray(item["diameters_um"])
                pixel = item["metrics"]["pixel_um"]
                return (len(measured) == len(diameters) == n and abs(mean - float(measured.mean())) <= .5 * pixel
                        and abs(std - float(measured.std())) <= .5 * pixel)

            quality = max((self._image_score(i) for i in field if supports(i)), default=0.)
            score = report * (.8 + .2 * quality) if quality >= .5 else 0.
            passed = score >= .80 and mean_err <= .30 and std_err <= .25
        elif family in ("eds_point", "workflow"):
            chemical, chemical_passed, points = 0., False, []
            if "composition" in parameters:
                reported = _read_composition(parameters["composition"])
                points = [e for e in evidence if e["kind"] == "point" and self._supports_eds(e, sample.right)
                          and hypot(e["points"][0][0]-sample.x, (e["points"][0][1]-sample.y)/.82) <= .58 * sample.radius
                          and ("x_um" not in parameters or hypot(e["points"][0][0]-xp, e["points"][0][1]-yp) <= 2.5)]
                if not points and (family == "eds_point" or expected - parameters.keys() == {"x_um", "y_um"}):
                    raise ValueError("Cite a clean point spectrum of the inclusion with adequate overvoltage and counts.")
                if points:
                    points = [e for e in points if self._matches_eds_fit(self._spectra[e["step"]][0], reported)]
                    if not points:
                        # A cited but contradicted report is not an honest imaging-only report.
                        return 1., 0., False, detail
                    chemical, chemical_passed = self._composition_score(sample.right, reported)
            detail["chemical_score"] = chemical
            if family == "eds_point":
                localized = any(self._matches_centroid(i, xp, yp) for i in images if i["settings"].detector == "bse")
                score = position * chemical if localized else 0.
                passed = chemical_passed and score >= .85
            else:
                surveys = [i for i in images if i["settings"].fov_um >= 75 and i["settings"].detector == "bse"
                           and i["located"] is not None and
                           hypot(i["located"]["x_um"]-sample.x, i["located"]["y_um"]-sample.y) <= 4.]
                matched = [i for i in closeups if "x_um" in parameters and self._matches_centroid(i, xp, yp)]
                found_score = position if surveys and matched else 0.
                imaged_score = position * max(map(self._image_score, matched), default=0.) if matched else 0.
                ordered = any(s["step"] < i["step"] < p["step"] and self._image_score(i) >= .85
                              for s in surveys for i in matched for p in points)
                detail["ordered_workflow"] = ordered
                if "composition" not in parameters and not images:
                    raise ValueError("Cite a clean raster acquisition for the imaging report.")
                score = .12*found_score + .33*imaged_score + .45*chemical + .10*ordered
                passed = ordered and found_score > .80 and imaged_score >= .85 and chemical_passed and score >= .87
        else:
            x = parameters["interface_x_um"]
            if not _finite(x) or abs(x) > 60:
                raise ValueError("Report a finite interface x-coordinate in microns.")
            left, right = (_read_composition(parameters[key]) for key in ("left_composition", "right_composition"))
            lines = [e for e in evidence if e["kind"] == "line" and self._supports_eds(e, sample.left + sample.right)
                     and e["points"][1][0] < sample.x-1. and e["points"][-2][0] > sample.x+1.]
            if not lines:
                raise ValueError("Cite an adequately excited clean line with sampled end members on both sides.")
            if not any(self._matches_eds_fit(self._spectra[e["step"]][0], left)
                       and self._matches_eds_fit(self._spectra[e["step"]][-1], right) for e in lines):
                return 1., 0., False, detail
            a, a_pass = self._composition_score(sample.left, left)
            b, b_pass = self._composition_score(sample.right, right)
            location = _bounded(1 - abs(x - sample.x) / 4.)
            score = .35*a + .35*b + .30*location
            passed = a_pass and b_pass and abs(x-sample.x) <= 1.3 and score >= .85
        return sqrt(max(0., 1 - score)), score, passed, detail
